from dataclasses import dataclass
from domain.rand_id import rand_id
from datetime import datetime


@dataclass(kw_only=True)
class Message:
    id: str = rand_id()
    session_id: str

    content: str

    sent_at: datetime


class UserMessage(Message): ...


class ModelResponse(Message): ...
