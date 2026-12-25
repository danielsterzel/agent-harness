from pydantic import BaseModel
from typing import Literal


class PlanStep(BaseModel):
    content: str
    status: Literal["pending", "in_progress", "completed"]


class AgentPlan(BaseModel):
    steps: list[PlanStep]
    plan_overview: str

    def to_text(self) -> str:
        steps = "\n".join(
            f"{i}. [{s.status}] {s.content}" for i, s in enumerate(self.steps, 1)
        )
        return f"<plan>\n{self.plan_overview}\n{steps}\n</plan>"
