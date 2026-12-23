from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from domain.rand_id import rand_id
from typing import TYPE_CHECKING, Any, TypedDict
from pydantic import BaseModel

if TYPE_CHECKING:
    from domain.agent import AgentIdentity

type ToolOutput = str | BaseModel


@dataclass
class AgentTool:
    spec: ToolSpec
    max_retries: int = 3

    id: str = rand_id()


@dataclass
class ToolCall:
    tool_spec: ToolSpec
    args = dict[str, Any]

    id: int = rand_id()


@dataclass(kw_only=True)
class ToolCallResult:
    tool_call_id: str
    output: ToolOutput
    success: bool
    error_msg: str | None = None

    token_usage: int
    retry_count: int = 3

    latency: float
    used_at: datetime


@dataclass
class ToolUsageReport:
    agent: AgentIdentity
    tool: ToolSpec
    call_result: ToolCallResult


@dataclass
class ToolSpec:
    name: str
    desc: str
    parameters: dict[str, ToolParam]

    @property
    def summary(self) -> str:
        return f"{self.name}: {self.desc}"


@dataclass
class ToolHistoryEntry(TypedDict):
    tool: ToolSpec | str
    result: ToolCallResult


@dataclass
class ToolParam:
    name: str
    param_type: str
    desc: str
    required: bool
