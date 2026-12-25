from __future__ import annotations
from typing import TYPE_CHECKING, Protocol
from domain.context import Context
from dataclasses import dataclass, field
from openai import AsyncOpenAI
from openai.types.responses import Response, ParsedResponse
from pydantic import BaseModel
from anthropic import AsyncAnthropic
from google import genai
from google.genai import types
from secrets import token_hex
from domain.settings import settings
from domain.tool import AgentTool
from domain.context_management import format_context
from domain.tokens import TokenUsage
from domain.efforts import MODEL_EFFORTS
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
            "temperature": agent.config.temperature,
            "max_output_tokens": agent.config.max_output_tokens,
            "reasoning": {"effort": agent.config.reasoning_effort},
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

        # TODO: response status mapping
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
    client: genai.Client = field(
        default_factory=lambda: genai.Client(api_key=settings.gemini_api_key)
    )

    async def invoke(
        self, agent: Agent, context: Context, **kwargs
    ) -> ProviderResponse:

        additional_input = kwargs.get("input", "")

        tools: list[AgentTool] = kwargs.get("tools", [])
        if tools:
            tools = [
                {
                    "name": t.spec.name,
                    "description": t.spec.desc,
                    "parameters_json_schema": t.spec.parameters,
                }
                for t in tools
            ]

        config = {
            "system_instruction": agent.system_prompt,
            "temperature": agent.config.temperature,
            "max_output_tokens": agent.config.max_output_tokens,
        }
        if tools:
            config["tools"] = [{"function_declarations": tools}]
        effort = agent.config.reasoning_effort
        if effort == "max":
            supported = MODEL_EFFORTS.get(agent.identity.model, ())
            effort = "xhigh" if "xhigh" in supported else "high"
        if effort:
            config["thinking_config"] = {
                "thinking_level": effort,
                "include_thoughts": True,
            }
        if agent.output_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = agent.output_schema

        response = await self.client.aio.models.generate_content(
            model=agent.identity.model,
            contents=additional_input + format_context(context),
            config=types.GenerateContentConfig(**config),
        )

        # TODO: response status mapping
        status = ResponseStatus.COMPLETED

        function_calls: list[ToolCall] = []
        text_output = ""
        reasoning_content = ""
        for part in response.parts or []:
            if part.function_call and status == ResponseStatus.COMPLETED:
                function_calls.append(
                    ToolCall(
                        call_id=part.function_call.id or token_hex(8),
                        name=part.function_call.name,
                        args=part.function_call.args or {},
                    )
                )
            if part.text and part.thought:
                reasoning_content += part.text
            elif part.text:
                text_output += part.text

        token_usage = None
        if response.usage_metadata:
            usage = response.usage_metadata
            token_usage = TokenUsage(
                input_tokens=usage.prompt_token_count or 0,
                cache_read_tokens=usage.cached_content_token_count or 0,
                output_tokens=(usage.candidates_token_count or 0)
                + (usage.thoughts_token_count or 0),
                reasoning_tokens=usage.thoughts_token_count or 0,
            )

        return ProviderResponse(
            agent_identity=agent.identity,
            text_output=text_output,
            token_usage=token_usage,
            status=status,
            parsed_output=response.parsed if agent.output_schema else None,
            function_calls=function_calls,
            reasoning_content=reasoning_content,
        )


@dataclass
class ClaudeProvider:
    client: AsyncAnthropic = field(
        default_factory=lambda: AsyncAnthropic(api_key=settings.claude_api_key)
    )

    async def invoke(
        self, agent: Agent, context: Context, **kwargs
    ) -> ProviderResponse:

        additional_input = kwargs.get("input", "")

        tools: list[AgentTool] = kwargs.get("tools", [])
        if tools:
            tools = [
                {
                    "name": t.spec.name,
                    "description": t.spec.desc,
                    "input_schema": t.spec.parameters,
                }
                for t in tools
            ]

        params = {
            "model": agent.identity.model,
            "system": agent.system_prompt,
            "max_tokens": agent.config.max_output_tokens or 16_000,
            "messages": [
                {"role": "user", "content": additional_input + format_context(context)}
            ],
            "tools": tools,
        }
        if agent.config.reasoning_effort:
            params["thinking"] = {"type": "adaptive", "display": "summarized"}
            params["output_config"] = {"effort": agent.config.reasoning_effort}

        if agent.output_schema is not None:
            response = await self.client.messages.parse(
                **params, output_format=agent.output_schema
            )
        else:
            response = await self.client.messages.create(**params)

        # TODO: response status mapping
        status = ResponseStatus.COMPLETED

        function_calls: list[ToolCall] = []
        text_output = ""
        reasoning_content = ""
        for block in response.content:
            if block.type == "tool_use" and status == ResponseStatus.COMPLETED:
                function_calls.append(
                    ToolCall(call_id=block.id, name=block.name, args=block.input)
                )
            if block.type == "thinking":
                reasoning_content += block.thinking
            if block.type == "text":
                text_output += block.text

        usage = response.usage
        cache_read = usage.cache_read_input_tokens or 0
        cache_write = usage.cache_creation_input_tokens or 0
        details = usage.output_tokens_details
        token_usage = TokenUsage(
            input_tokens=usage.input_tokens + cache_read + cache_write,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            output_tokens=usage.output_tokens,
            reasoning_tokens=details.thinking_tokens if details else 0,
        )

        return ProviderResponse(
            agent_identity=agent.identity,
            text_output=text_output,
            token_usage=token_usage,
            status=status,
            parsed_output=response.parsed_output if agent.output_schema else None,
            function_calls=function_calls,
            reasoning_content=reasoning_content,
        )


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
