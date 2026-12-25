from __future__ import annotations
from typing import TYPE_CHECKING, Protocol
from domain.context import Context
from dataclasses import dataclass, field
from openai import AsyncOpenAI
from openai.types.responses import (
    Response,
    ParsedResponse,
    ResponseInputImageContentParam,
    ResponseInputParam,
)
from openai.types.responses.response_input_param import FunctionCallOutput
from pydantic import BaseModel
from anthropic import AsyncAnthropic
from anthropic.types import ImageBlockParam, MessageParam, ToolResultBlockParam
from google import genai
from google.genai import types
from secrets import token_hex
from domain.settings import settings
from domain.tool import AgentTool, ToolCallResult
from domain.tokens import TokenUsage
from domain.efforts import MODEL_EFFORTS
from domain.history import History
from domain.message import UserMessage, ModelResponse, Reasoning
import base64
import json

if TYPE_CHECKING:
    from domain.agent import Agent, AgentIdentity


class Provider(Protocol):
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...
    def _format_tool_call_result(tool_call: ToolCall): ...
    def _format_history_messages(history: History): ...
    def _format_binary_file(): ...
    def _format_context(self, context: Context): ...


@dataclass
class OpenAIProvider:
    client: AsyncOpenAI = field(
        default_factory=lambda: AsyncOpenAI(api_key=settings.openai_api_key)
    )

    def _format_image(self, image: dict[str, str]) -> ResponseInputImageContentParam:
        return {
            "type": "input_image",
            "detail": "auto",
            "image_url": f"data:{image['mime_type']};base64,{image['data']}",
        }

    def _format_tool_call_result(self, result: ToolCallResult) -> FunctionCallOutput:
        text = result.output if result.success else result.error_msg
        return {
            "type": "function_call_output",
            "call_id": result.tool_call.call_id,
            "output": [
                {"type": "input_text", "text": str(text or "(no output)")},
                *[self._format_image(image) for image in result.images or []],
            ],
        }

    def _format_history_messages(
        self, history: History, tool_results: list[ToolCallResult]
    ) -> ResponseInputParam:
        results = {r.tool_call.call_id: r for r in tool_results}
        messages = sorted(
            [*history.user_messages, *history.model_responses], key=lambda m: m.sent_at
        )
        items: ResponseInputParam = []
        for message in messages:
            if message.role == "user":
                items.append({"role": "user", "content": message.content})
                continue
            calls = message.response.function_calls
            if any(call.call_id not in results for call in calls):
                continue
            if not message.content and not calls:
                continue
            for r in message.response.reasoning_content:
                if r.id and r.signature:
                    items.append(
                        {
                            "type": "reasoning",
                            "id": r.id,
                            "summary": [{"type": "summary_text", "text": r.text}]
                            if r.text
                            else [],
                            "encrypted_content": r.signature,
                        }
                    )
            if message.content:
                items.append({"role": "assistant", "content": message.content})
            for call in calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": json.dumps(call.args),
                    }
                )
            for call in calls:
                items.append(self._format_tool_call_result(results[call.call_id]))
        return items

    def _format_context(self, context: Context) -> ResponseInputParam:
        items = self._format_history_messages(
            context.history, context.tool_call_history
        )
        if context.previous_context_summary:
            summary = f"This session continues an earlier one. Summary of the work so far:\n<previous_summary>\n{context.previous_context_summary}\n</previous_summary>"
            items.insert(0, {"role": "user", "content": summary})
        if context.plan:
            items.append({"role": "user", "content": context.plan.to_text()})
        return items

    async def invoke(
        self, agent: Agent, context: Context, **kwargs
    ) -> ProviderResponse:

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
            "input": self._format_context(context),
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
        reasoning_content: list[Reasoning] = []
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
                reasoning_content.append(
                    Reasoning(
                        text="\n".join(s.text for s in output_block.summary),
                        signature=output_block.encrypted_content,
                        id=output_block.id,
                    )
                )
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

    def _format_image(self, image: dict[str, str]) -> types.FunctionResponsePart:
        return types.FunctionResponsePart(
            inline_data=types.FunctionResponseBlob(
                mime_type=image["mime_type"], data=base64.b64decode(image["data"])
            )
        )

    def _format_tool_call_result(self, result: ToolCallResult) -> types.Part:
        text = result.output if result.success else result.error_msg
        return types.Part(
            function_response=types.FunctionResponse(
                id=result.tool_call.call_id,
                name=result.tool_call.name,
                response={
                    "output" if result.success else "error": str(text or "(no output)")
                },
                parts=[self._format_image(image) for image in result.images or []]
                or None,
            )
        )

    def _format_history_messages(
        self, history: History, tool_results: list[ToolCallResult]
    ) -> list[types.Content]:
        results = {r.tool_call.call_id: r for r in tool_results}
        messages = sorted(
            [*history.user_messages, *history.model_responses], key=lambda m: m.sent_at
        )
        contents: list[types.Content] = []
        for message in messages:
            if message.role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part(text=message.content)])
                )
                continue
            calls = message.response.function_calls
            if any(call.call_id not in results for call in calls):
                continue
            parts: list[types.Part] = []
            if message.content:
                parts.append(types.Part(text=message.content))
            for call in calls:
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=call.call_id, name=call.name, args=call.args
                        ),
                        thought_signature=base64.b64decode(call.signature)
                        if call.signature
                        else None,
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))
            if calls:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            self._format_tool_call_result(results[call.call_id])
                            for call in calls
                        ],
                    )
                )
        return contents

    def _format_context(self, context: Context) -> list[types.Content]:
        contents = self._format_history_messages(
            context.history, context.tool_call_history
        )
        if context.previous_context_summary:
            summary = f"This session continues an earlier one. Summary of the work so far:\n<previous_summary>\n{context.previous_context_summary}\n</previous_summary>"
            contents.insert(
                0, types.Content(role="user", parts=[types.Part(text=summary)])
            )
        if context.plan:
            contents.append(
                types.Content(
                    role="user", parts=[types.Part(text=context.plan.to_text())]
                )
            )
        return contents

    async def invoke(
        self, agent: Agent, context: Context, **kwargs
    ) -> ProviderResponse:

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
            contents=self._format_context(context),
            config=types.GenerateContentConfig(**config),
        )

        # TODO: response status mapping
        status = ResponseStatus.COMPLETED

        function_calls: list[ToolCall] = []
        text_output = ""
        reasoning_content: list[Reasoning] = []
        for part in response.parts or []:
            if part.function_call and status == ResponseStatus.COMPLETED:
                function_calls.append(
                    ToolCall(
                        call_id=part.function_call.id or token_hex(8),
                        name=part.function_call.name,
                        args=part.function_call.args or {},
                        signature=base64.b64encode(part.thought_signature).decode()
                        if part.thought_signature
                        else None,
                    )
                )
            if part.text and part.thought:
                reasoning_content.append(Reasoning(text=part.text))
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

    def _format_image(self, image: dict[str, str]) -> ImageBlockParam:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image["mime_type"],
                "data": image["data"],
            },
        }

    def _format_tool_call_result(self, result: ToolCallResult) -> ToolResultBlockParam:
        text = result.output if result.success else result.error_msg
        return {
            "type": "tool_result",
            "tool_use_id": result.tool_call.call_id,
            "is_error": not result.success,
            "content": [
                {"type": "text", "text": str(text or "(no output)")},
                *[self._format_image(image) for image in result.images or []],
            ],
        }

    def _format_history_messages(
        self, history: History, tool_results: list[ToolCallResult]
    ) -> list[MessageParam]:
        results = {r.tool_call.call_id: r for r in tool_results}
        messages = sorted(
            [*history.user_messages, *history.model_responses], key=lambda m: m.sent_at
        )
        formatted: list[MessageParam] = []
        for message in messages:
            if message.role == "user":
                formatted.append({"role": "user", "content": message.content})
                continue
            calls = message.response.function_calls
            if any(call.call_id not in results for call in calls):
                continue
            if not message.content and not calls:
                continue
            blocks = [
                {"type": "thinking", "thinking": r.text, "signature": r.signature}
                for r in message.response.reasoning_content
                if r.signature
            ]
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            for call in calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.call_id,
                        "name": call.name,
                        "input": call.args,
                    }
                )
            formatted.append({"role": "assistant", "content": blocks})
            if calls:
                formatted.append(
                    {
                        "role": "user",
                        "content": [
                            self._format_tool_call_result(results[call.call_id])
                            for call in calls
                        ],
                    }
                )
        return formatted

    def _format_context(self, context: Context) -> list[MessageParam]:
        messages = self._format_history_messages(
            context.history, context.tool_call_history
        )
        if context.previous_context_summary:
            summary = f"This session continues an earlier one. Summary of the work so far:\n<previous_summary>\n{context.previous_context_summary}\n</previous_summary>"
            messages.insert(0, {"role": "user", "content": summary})
        if context.plan:
            messages.append({"role": "user", "content": context.plan.to_text()})
        return messages

    async def invoke(
        self, agent: Agent, context: Context, **kwargs
    ) -> ProviderResponse:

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
            "messages": self._format_context(context),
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
        reasoning_content: list[Reasoning] = []
        for block in response.content:
            if block.type == "tool_use" and status == ResponseStatus.COMPLETED:
                function_calls.append(
                    ToolCall(call_id=block.id, name=block.name, args=block.input)
                )
            if block.type == "thinking":
                reasoning_content.append(
                    Reasoning(text=block.thinking, signature=block.signature)
                )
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
    reasoning_content: list[Reasoning] = field(default_factory=list)
