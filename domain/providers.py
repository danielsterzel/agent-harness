from __future__ import annotations
from typing import TYPE_CHECKING, Protocol
from domain.context import Context
from dataclasses import dataclass, field
from openai import AsyncOpenAI
from openai.types.responses import Response
from pydantic import BaseModel
from anthropic import AsyncAnthropic
from google import genai
from domain.settings import settings
from domain.context_management import format_context

if TYPE_CHECKING:
    from domain.agent import Agent


class Provider(Protocol):
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...

@dataclass
class OpenAIProvider:
    client: AsyncOpenAI = field(default_factory=lambda: AsyncOpenAI(api_key=settings.openai_api_key))

    async def invoke(self, agent: Agent, context: Context, **kwargs) -> Response:

        additional_input = kwargs.get("input", "")
        params = {"model": agent.identity.model,
                  "instructions": agent.system_prompt,
                  "temperature": agent.temperature,
                  "max_output_tokens": agent.max_output_tokens,
                  "reasoning": {"effort": agent.reasoning_effort},
                  "input": additional_input + format_context(context)}

        if agent.output_schema is not None:
            response = await self.client.responses.parse(
                **params,
                text_format=agent.output_schema
            )
            
            return response
        
        response = await self.client.responses.create(**params)
        
        return response

@dataclass
class GeminiProvider:
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...
    # thinking_config=types.ThinkingConfig(thinking_level="high")

@dataclass
class ClaudeProvider:
    async def invoke(self, agent: Agent, context: Context, **kwargs): ...
    # output_config = {effort: high}
