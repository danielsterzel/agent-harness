from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from domain.rand_id import rand_id
from typing import TYPE_CHECKING, Any, TypedDict
from pydantic import BaseModel

if TYPE_CHECKING:
    from domain.agent import AgentIdentity

type ToolOutput = str | BaseModel | None


@dataclass
class AgentTool:
    spec: ToolSpec
    max_retries: int = 3
    id: str = rand_id()


@dataclass
class ToolCall:
    """Raport of a tool call"""

    call_id: str
    name: str
    args: dict[str, Any]
    signature: str | None = None  # Gemini thought_signature, base64


@dataclass(kw_only=True)
class ToolCallResult:
    tool_call: ToolCall
    output: ToolOutput
    success: bool
    error_msg: str | None = None
    images: list[dict[str, str]] | None = None
    retry_count: int = 3

    latency: float
    used_at: datetime


@dataclass
class ToolUsageReport:
    agent: AgentIdentity
    call_result: ToolCallResult


@dataclass
class ToolSpec:
    name: str
    desc: str
    parameters: dict[str, Any]

    @property
    def summary(self) -> str:
        return f"{self.name}: {self.desc}"


@dataclass
class ToolHistoryEntry(TypedDict):
    tool: ToolSpec | str
    result: ToolCallResult
