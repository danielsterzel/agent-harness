from __future__ import annotations
from dataclasses import dataclass, field, asdict
from domain.rand_id import rand_id
from domain.tool import ToolSpec, ToolCallResult
from enum import StrEnum
from typing import Any
from domain.history import History
from domain.plan import AgentPlan


@dataclass
class Context:
    history: History = field(default_factory=lambda: History())

    tool_call_history: list[ToolCallResult] = field(default_factory=list)
    previous_context_summary: str | None = None
    plan: AgentPlan | None = None

    model_window_size: int = 200_000
    current_context_size: int = 0

    additional_sources: list[Source] = field(default_factory=list)

    id: str = rand_id()

    @property
    def dump_to_str(self) -> str:
        return str(asdict(self))


@dataclass
class Source:
    source_type: SourceType
    content: str | bytes
    mime_type: str
    source_uri: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = rand_id()


class SourceType(StrEnum):
    FILE = "file"
    WEB = "web"
