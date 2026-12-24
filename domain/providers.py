from __future__ import annotations
from typing import TYPE_CHECKING, Protocol
from domain.context import Context
from dataclasses import dataclass, field
from openai import AsyncOpenAI
from openai.types.responses import Response, ParsedResponse
from pydantic import BaseModel
from anthropic import AsyncAnthropic
from google import genai
from domain.settings import settings
from domain.tool import AgentTool
from domain.context_management import format_context
from domain.tokens import TokenUsage
import json

if TYPE_CHECKING:
    from domain.agent import Agent, AgentIdentity


class Provider(Protocol):
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...


@dataclass
class OpenAIProvider:
    client: AsyncOpenAI = field(
        default_factory=lambda: AsyncOpenAI(api_key=settings.openai_api_key)
    )

    async def invoke(
        self, agent: Agent, context: Context, **kwargs
    ) -> ProviderResponse:

        additional_input = kwargs.get("input", "")

        tools: list[AgentTool] = kwargs.get("tools", [])
        if tools:
            tools = [
                {
                    "type": "function",
                    "name": t.spec.name,
                    "description": t.spec.desc,
                    "parameters": t.spec.parameters,
                    "strict": False,
                }
                for t in tools
            ]

        params = {
            "model": agent.identity.model,
            "instructions": agent.system_prompt,
            "temperature": agent.temperature,
            "max_output_tokens": agent.max_output_tokens,
            "reasoning": {"effort": agent.reasoning_effort},
            "input": additional_input + format_context(context),
            "tools": tools,
        }

        response = None

        if agent.output_schema is not None:
            response: ParsedResponse = await self.client.responses.parse(
                **params, text_format=agent.output_schema
            )
        else:
            response: Response = await self.client.responses.create(**params)

        error = (
            response.error.message
            if response.error
            else response.incomplete_details.reason
            if response.incomplete_details
            else None
        )

        status = ResponseStatus(response.status)
        if error == "content_filter":
            status = ResponseStatus.REFUSED

        function_calls: list[ToolCall] = []
        reasoning_content = ""
        for output_block in response.output:
            if output_block.type == "function_call":
                function_calls.append(
                    ToolCall(
                        call_id=output_block.call_id,
                        name=output_block.name,
                        args=json.loads(output_block.arguments),
                    )
                )
            if output_block.type == "reasoning":
                reasoning_content += "\n".join(s.text for s in output_block.summary)
            if output_block.type == "message":
                for content in output_block.content:
                    if content.type == "refusal":
                        status, error = ResponseStatus.REFUSED, content.refusal

        token_usage = None
        if response.usage:
            token_usage = TokenUsage(
                input_tokens=response.usage.input_tokens,
                cache_read_tokens=response.usage.input_tokens_details.cached_tokens,
                cache_write_tokens=response.usage.input_tokens_details.cache_write_tokens,
                output_tokens=response.usage.output_tokens,
                reasoning_tokens=response.usage.output_tokens_details.reasoning_tokens,
            )

        response = ProviderResponse(
            agent_identity=agent.identity,
            text_output=response.output_text,
            token_usage=token_usage,
            status=status,
            error_msg=error,
            parsed_output=response.output_parsed if agent.output_schema else None,
            function_calls=function_calls,
            reasoning_content=reasoning_content,
        )
        return response


@dataclass
class GeminiProvider:
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...

    # thinking_config=types.ThinkingConfig(thinking_level="high")


@dataclass
class ClaudeProvider:
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...

    # output_config = {effort: high}


from enum import StrEnum


class ResponseStatus(StrEnum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    REFUSED = "refused"
    FAILED = "failed"


from domain.tool import ToolCall


@dataclass
class ProviderResponse:
    agent_identity: AgentIdentity
    text_output: str
    status: ResponseStatus
    error_msg: str | None = None
    token_usage: TokenUsage | None = None

    parsed_output: BaseModel | None = None
    function_calls: list[ToolCall] = field(default_factory=list)
    reasoning_content: str | None = None
