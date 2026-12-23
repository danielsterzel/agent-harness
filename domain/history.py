from dataclasses import dataclass, field, asdict
from domain.message import UserMessage, ModelResponse


@dataclass
class History:
    user_messages: list[UserMessage] = field(default_factory=list)
    model_responses: list[ModelResponse] = field(default_factory=list)

    @property
    def dump_to_str(self) ->str:
        return f'{asdict(self.user_messages)}\n{asdict(self.model_responses)}' 
