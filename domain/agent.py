from __future__ import annotations
from dataclasses import dataclass, field
from domain.rand_id import rand_id
from pydantic import BaseModel
from domain.providers import Provider

type AgentOutput = str | BaseModel


@dataclass
class Agent:

    identity: AgentIdentity
    provider: Provider
    system_prompt: str

    max_iterations: int = 3

    sub_agents: list[AgentIdentity] = field(default_factory=list)

    temperature: float | None = None

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None

    reasoning_effort: str | None = None

    output_schema: type[BaseModel] | None = None


@dataclass(frozen=True)
class AgentIdentity:
    name: str | None
    model: str

    parent_agent_id: str | None = None
    id: str = rand_id()
