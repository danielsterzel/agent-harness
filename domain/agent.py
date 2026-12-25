from __future__ import annotations
from dataclasses import dataclass, field
from domain.rand_id import rand_id
from pydantic import BaseModel
from domain.providers import Provider
from domain.efforts import MODEL_EFFORTS
from enum import StrEnum

type AgentOutput = str | BaseModel


class ReasoningEffort(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


@dataclass
class AgentConfig:
    max_output_tokens: int | None = None
    max_input_tokens: int | None = None
    max_total_tokens: int | None = None
    reasoning_effort: ReasoningEffort | None = None
    temperature: float | None = None


@dataclass
class Agent:
    identity: AgentIdentity
    provider: Provider
    system_prompt: str

    max_iterations: int = 20

    sub_agents: list[AgentIdentity] = field(default_factory=list)
    config: AgentConfig = field(default_factory=AgentConfig)

    output_schema: type[BaseModel] | None = None

    def __post_init__(self):
        effort = self.config.reasoning_effort
        available = MODEL_EFFORTS.get(self.identity.model)
        if effort and available and effort not in available:
            raise ValueError(
                f"{self.identity.model} does not support effort '{effort}'. Available: {sorted(available)}"
            )


@dataclass(frozen=True)
class AgentIdentity:
    name: str | None
    model: str

    parent_agent_id: str | None = None
    id: str = rand_id()
