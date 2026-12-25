from __future__ import annotations
from domain.agent import Agent, AgentIdentity
from domain.context import Context
from domain.session import Session
from domain.tool import AgentTool
from dataclasses import dataclass, field, asdict
from domain.tool import ToolCall, ToolUsageReport, ToolCallResult
from domain.providers import ProviderResponse
from domain.message import Message, ModelResponse
from domain.tokens import TokenUsage
from log import write_log
from datetime import datetime, UTC
from time import perf_counter
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp import MCPError
from pathlib import Path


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

    async def run_subagent(self):
        raise NotImplementedError()

    async def create_plan(self):
        raise NotImplementedError()

    async def update_plan(self):
        raise NotImplementedError()

    async def call_tool(self, call: ToolCall) -> ToolCallResult:
        tool = self.tools_by_name.get(call.name, None)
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

    async def execute_task(self, usr_input: str):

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
                await write_log(
                    session_id=session_id,
                    content=ToolUsageReport(
                        agent=self.agent.identity, call_result=result
                    ),
                )

        latency = perf_counter() - start

        self.session.session_status = status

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
