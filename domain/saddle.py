from __future__ import annotations
from domain.agent import Agent, AgentIdentity, AgentConfig, ReasoningEffort
from domain.context import Context
from domain.session import Session
from domain.tool import AgentTool, ToolSpec
from dataclasses import dataclass, field, asdict
from domain.tool import ToolCall, ToolUsageReport, ToolCallResult
from domain.providers import ProviderResponse
from domain.message import Message, ModelResponse
from domain.tokens import TokenUsage
from log import log_trajectory, write_log
from datetime import datetime, UTC
from time import perf_counter
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp import MCPError
from pathlib import Path
from domain.plan import AgentPlan, PlanStep
from domain.message import UserMessage


_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "gpt-6.3-astra": 1_050_000,
    "gpt-6.2-astra": 1_050_000,
    "gpt-6.1-sol": 1_050_000,
    "gpt-6.1-terra": 1_050_000,
    "gpt-5.6-terra": 1_050_000,
    "gpt-6-luna": 1_050_000,
    "gpt-5.4-mini-2026-03-17": 400_000,
    "claude-opus-5": 1_000_000,
    "claude-sonnet-5": 1_000_000,
    "claude-opus-4-6": 1_000_000,
    "claude-opus-4-5-20251101": 200_000,
    "gemini-4-neon": 1_000_000,
    "gemini-helium": 1_000_000,
    "gemini-3.8-flash": 1_048_576,
}

_CONTEXT_WINDOW_CAPACITY_LIMIT_PERCENT = 0.8

_RUN_SUBAGENT_TOOL = AgentTool(
    spec=ToolSpec(
        name="run_subagent",
        desc=(
            "Run a subagent on a separate, self-contained subtask and get its final answer. "
            "It has the same file tools, but does not see this conversation, so the task must "
            "include everything it needs: the goal, file paths and what to return."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Full description of the subtask",
                }
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    )
)

_CREATE_PLAN_TOOL = AgentTool(
    spec=ToolSpec(
        name="create_plan",
        desc=(
            "Create a step by step plan for a task that needs several steps. "
            "The planner does not see this conversation. The plan is then shown to you "
            "in <plan> tags. Calling it again replaces the current plan."
        ),
        parameters={
            "type": "object",
            "properties": {
                "user_input": {
                    "type": "string",
                    "description": "Full description of the task to plan, with file paths",
                }
            },
            "required": ["user_input"],
            "additionalProperties": False,
        },
    )
)

_UPDATE_PLAN_TOOL = AgentTool(
    spec=ToolSpec(
        name="update_plan",
        desc=(
            "Change the status of one step of the current plan. Set a step to in_progress "
            "before you start it and to completed as soon as it is done."
        ),
        parameters={
            "type": "object",
            "properties": {
                "step": {
                    "type": "integer",
                    "description": "Step number from the plan, starting at 1",
                },
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "completed"],
                },
            },
            "required": ["step", "status"],
            "additionalProperties": False,
        },
    )
)

_LOCAL_TOOLS = [_RUN_SUBAGENT_TOOL, _CREATE_PLAN_TOOL, _UPDATE_PLAN_TOOL]


@dataclass
class Saddle:
    agent: Agent
    session: Session | None = None
    tools: list[AgentTool] = field(default_factory=list)
    summarizer: Agent | None = None

    mcp_client: Client | None = None

    def __post_init__(self):
        if self.session is None:
            capacity = _MODEL_CONTEXT_LIMITS[self.agent.identity.model]
            self.session = Session(
                agent=self.agent.identity,
                session_status="active",
                context=Context(model_window_size=capacity),
            )
        if self.agent.identity.parent_agent_id is None:
            self.tools = [*self.tools, *_LOCAL_TOOLS]
        self.tools_by_name = {t.spec.name: t for t in self.tools} if self.tools else {}
        if self.summarizer is None:
            context_summary_prompt = (
                Path(__file__).resolve().parent
                / "prompt_templates"
                / "context_summary.txt"
            ).read_text(encoding="utf-8")
            self.summarizer = Agent(
                AgentIdentity(name="summarizer", model=self.agent.identity.model),
                provider=self.agent.provider,
                system_prompt=context_summary_prompt,
            )

    async def run_subagent(self, task: str, call_id: str) -> str:
        subagent = Agent(
            AgentIdentity(
                name="subagent",
                model=self.agent.identity.model,
                parent_agent_id=self.agent.identity.id,
            ),
            provider=self.agent.provider,
            system_prompt=self.agent.system_prompt,
            max_iterations=self.agent.max_iterations,
            config=self.agent.config,
        )
        saddle = Saddle(
            agent=subagent,
            tools=[t for t in self.tools if t not in _LOCAL_TOOLS],
            mcp_client=self.mcp_client,
        )
        self.session.subagent_sessions[call_id] = saddle.session
        try:
            return await saddle.execute_task(task)
        finally:
            self.session.token_usage += saddle.session.token_usage

    async def _call_local_tool(self, call: ToolCall) -> ToolCallResult:
        start = perf_counter()
        output, error = "", None
        try:
            if call.name == "create_plan":
                if await self.create_plan(**call.args):
                    output = "Plan created"
                else:
                    error = "Planner returned no plan"
            elif call.name == "update_plan":
                output = await self.update_plan(**call.args)
            else:
                output = await self.run_subagent(**call.args, call_id=call.call_id)
                if not output:
                    error = "Subagent finished without an answer"
        except Exception as e:
            error = f"{call.name} error: {e}"
        return ToolCallResult(
            tool_call=call,
            output=output,
            success=error is None,
            error_msg=error,
            retry_count=0,
            latency=perf_counter() - start,
            used_at=datetime.now(UTC),
        )

    async def create_plan(self, user_input: str):

        plan_prompt = (
            Path(__file__).resolve().parent / "prompt_templates" / "plan.txt"
        ).read_text(encoding="utf-8")

        planning_agent = Agent(
            AgentIdentity(
                name="planner",
                model=self.agent.identity.model,
                parent_agent_id=self.agent.identity.id,
            ),
            provider=self.agent.provider,
            system_prompt=plan_prompt,
            config=AgentConfig(
                reasoning_effort=ReasoningEffort.HIGH, max_output_tokens=16_000
            ),
            output_schema=AgentPlan,
        )

        context = Context()
        context.history.user_messages.append(
            UserMessage(
                session_id=self.session.id,
                role="user",
                content=user_input,
                sent_at=datetime.now(UTC),
            )
        )

        response = await planning_agent.provider.invoke(planning_agent, context)
        if response.token_usage:
            self.session.token_usage += response.token_usage

        self.session.context.plan = response.parsed_output
        return response.parsed_output

    async def update_plan(self, step: int, status: str) -> str:
        plan = self.session.context.plan
        if plan is None or not 1 <= step <= len(plan.steps):
            raise ValueError(f"There is no step {step} in the current plan")
        content = plan.steps[step - 1].content
        plan.steps[step - 1] = PlanStep(content=content, status=status)
        return f"Step {step} is now {status}"

    async def call_tool(self, call: ToolCall) -> ToolCallResult:
        tool = self.tools_by_name.get(call.name, None)
        if tool in _LOCAL_TOOLS:
            return await self._call_local_tool(call)
        if tool is not None:
            start = perf_counter()
            output, success, error = "", False, None
            attempts = 0
            images: list[dict[str, str]] = []

            for attempt in range(tool.max_retries + 1):
                attempts = attempt
                try:
                    result = await self.mcp_client.call_tool(tool.spec.name, call.args)

                    text_output = []
                    for b in result.content:
                        if b.type == "text":
                            text_output.append(b.text)
                        if b.type == "image":
                            images.append({"mime_type": b.mime_type, "data": b.data})
                    output = "\n".join(text_output)

                    success = True
                    break
                except ToolError as te:
                    error = f"Tool call error: {te}"
                    break
                except MCPError as me:
                    error = f"Mcp Error: {me}"
                except RuntimeError as re:
                    error = f"Runtime error: {re}"
                    break

            return ToolCallResult(
                tool_call=call,
                output=output,
                images=images,
                success=success,
                error_msg=error,
                retry_count=attempts,
                latency=perf_counter() - start,
                used_at=datetime.now(UTC),
            )
        else:
            return ToolCallResult(
                tool_call=call,
                output="",
                success=False,
                error_msg=f"Tool {call.name} does not exist. Available tools: {', '.join(self.tools_by_name)}",
                retry_count=0,
                latency=0.0,
                used_at=datetime.now(UTC),
            )

    async def _compress_context(self):

        ctx = self.session.context
        summary: ProviderResponse = await self.summarizer.provider.invoke(
            self.summarizer, self.session.context
        )
        if not summary.text_output:
            return
        ctx.previous_context_summary = summary.text_output
        ctx.tool_call_history.clear()
        ctx.current_context_size = 0
        if summary.token_usage:
            self.session.token_usage += summary.token_usage

    @property
    def _needs_compression(self):
        ctx = self.session.context
        limit = ctx.model_window_size * _CONTEXT_WINDOW_CAPACITY_LIMIT_PERCENT
        if self.agent.config.max_input_tokens:
            limit = min(limit, self.agent.config.max_input_tokens)
        return ctx.current_context_size >= limit

    @property
    def _token_limit_reached(self):
        limit = self.agent.config.max_total_tokens
        usage = self.session.token_usage
        return bool(limit) and usage.input_tokens + usage.output_tokens >= limit

    async def execute_task(self, usr_input: str) -> str:

        session_id = self.session.id

        await write_log(
            session_id=session_id, content=f"TEST ON MODEL: {self.agent.identity.model}"
        )

        await write_log(
            session_id=session_id,
            content=f"Session created at time: {self.session.created_at} VS current time: {datetime.now(UTC)}",
        )
        await write_log(
            session_id=session_id,
            content=f"Session status BEFORE response: {self.session.session_status}",
        )
        self.session.context.history.user_messages.append(
            Message(
                session_id=session_id,
                role="user",
                content=usr_input,
                sent_at=datetime.now(UTC),
            )
        )

        status = "completed"
        start = perf_counter()
        try:
            for _ in range(self.agent.max_iterations):
                if self._needs_compression:
                    await self._compress_context()

                response: ProviderResponse = await self.agent.provider.invoke(
                    self.agent, self.session.context, tools=self.tools
                )

                self.session.context.history.model_responses.append(
                    ModelResponse(
                        session_id=session_id,
                        role="agent",
                        content=response.text_output,
                        response=response,
                        sent_at=datetime.now(UTC),
                    )
                )
                if response.token_usage:
                    self.session.token_usage += response.token_usage
                    self.session.context.current_context_size = (
                        response.token_usage.input_tokens
                    )

                if not response.function_calls:
                    break
                if self._token_limit_reached:
                    status = "token_limit_reached"
                    break
                for call in response.function_calls:
                    result: ToolCallResult = await self.call_tool(call)
                    self.session.context.tool_call_history.append(result)
                    usage = ToolUsageReport(
                        agent=self.agent.identity, call_result=result
                    )
                    self.session.tool_usages.append(usage)
                    await write_log(session_id=session_id, content=usage)
            self.session.session_status = status
        finally:
            if self.agent.identity.parent_agent_id is None:
                log_trajectory(self.session)

        latency = perf_counter() - start

        self.session.updated_at = datetime.now(UTC)
        await write_log(
            session_id=session_id,
            content=f"Session time UPDATE: {self.session.updated_at} VS current time: {datetime.now(UTC)}",
        )
        await write_log(
            session_id=session_id,
            content=f"Session status AFTER response: {self.session.session_status}",
        )

        usage_report = UsageReport(
            model=self.agent.identity.model,
            usage=response.token_usage or TokenUsage(),
            latency=latency,
        )

        await write_log(session_id=session_id, content=usage_report.dump_to_str)

        context_str = str(asdict(self.session.context))
        await write_log(
            session_id=session_id, content=f"Context after update: {context_str}"
        )
        return response.text_output


@dataclass
class UsageReport:
    model: str
    usage: TokenUsage
    latency: float

    @property
    def dump_to_str(self) -> str:
        return (
            f"{self.model.upper()} USAGE==========\n"
            f"Input tokens: {self.usage.input_tokens}\n"
            f"Output tokens: {self.usage.output_tokens}\n"
            f"Cache read tokens: {self.usage.cache_read_tokens}\n"
            f"Cache write tokens: {self.usage.cache_write_tokens}\n"
            f"Reasoning tokens: {self.usage.reasoning_tokens}\n"
            f"Latency: {self.latency}"
        )
