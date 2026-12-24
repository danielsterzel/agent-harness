from __future__ import annotations
from domain.agent import Agent
from domain.context import Context
from domain.session import Session
from domain.tool import AgentTool
from dataclasses import dataclass, field, asdict
from domain.tool import ToolCall, ToolUsageReport, ToolCallResult
from domain.providers import Provider
from domain.message import Message
from domain.tokens import TokenUsage
from log import write_log
from datetime import datetime, UTC
from time import perf_counter
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp import MCPError
import json

_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "gpt-6.3-astra": 1_050_000,
    "gpt-6.2-astra": 1_050_000,
    "gpt-6.1-sol": 1_050_000,
    "gpt-6.1-terra": 1_050_000,
    "gpt-5.6-terra": 1_050_000,
    "gpt-6-luna": 1_050_000,
    "gpt-5.4-mini-2026-03-17": 400_000,
    "anthropic/claude-opus-5": 1_000_000,
    "anthropic/claude-sonnet-5": 1_000_000,
    "anthropic/claude-opus-4-6": 1_000_000,
    "anthropic/claude-opus-4-5-20251101": 200_000,
    "gemini-4-neon": 1_000_000,
    "gemini-helium": 1_000_000,
    "gemini-3.8-flash": 1_048_576,
}


@dataclass
class Saddle:
    agent: Agent
    session: Session | None = None
    tools: list[AgentTool] = field(default_factory=list)

    mcp_client: Client | None = None

    def __post_init__(self):
        if self.session is None:
            self.session = Session(agent=self.agent.identity, session_status="active")
        self.tools_by_name = {t.spec.name: t for t in self.tools} if self.tools else {}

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
            Message(session_id=session_id, content=usr_input, sent_at=datetime.now(UTC))
        )

        start = perf_counter()
        for _ in range(self.agent.max_iterations):
            response = await self.agent.provider.invoke(
                self.agent, self.session.context, tools=self.tools
            )
            if not response.function_calls:
                break
            for call in response.function_calls:
                result: ToolCallResult = await self.call_tool(call)
                #  impl context revamp if near the end
                self.session.context.tool_call_history.append(result)

        latency = perf_counter() - start

        self.session.session_status = "completed"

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

        self.session.context.history.model_responses.append(
            Message(
                session_id=session_id,
                content=response.text_output,
                sent_at=datetime.now(UTC),
            )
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
