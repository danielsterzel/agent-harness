from __future__ import annotations
from dataclasses import dataclass
from domain.rand_id import rand_id
from datetime import datetime
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from domain.providers import ProviderResponse
    from domain.tool import ToolCall, ToolCallResult


@dataclass(kw_only=True)
class Message:
    id: str = rand_id()
    session_id: str

    role: Literal["user", "agent", "tool"]
    content: str

    sent_at: datetime


class UserMessage(Message): ...


@dataclass
class Reasoning:
    text: str
    signature: str | None = None
    id: str | None = None


type Block = str | Reasoning | ToolCall | ToolCallResult


@dataclass(kw_only=True)
class ModelResponse(Message):
    response: ProviderResponse | None = None
