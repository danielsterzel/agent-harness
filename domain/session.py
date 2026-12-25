from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, UTC
from domain.context import Context
from domain.history import History
from domain.tool import ToolUsageReport
from domain.agent import AgentIdentity
from enum import StrEnum
from domain.rand_id import rand_id
from domain.tokens import TokenUsage


@dataclass(kw_only=True)
class Session:
    id: str = rand_id()
    agent: AgentIdentity

    token_usage: TokenUsage = field(default_factory=TokenUsage)
    tool_usages: list[ToolUsageReport] = field(default_factory=list)
    subagent_sessions: dict[str, Session] = field(default_factory=dict)

    context: Context = field(default_factory=lambda: Context())

    session_status: SessionStatus

    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class SessionStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    PENDING = "pending"
    TOKEN_LIMIT_REACHED = "token_limit_reached"
