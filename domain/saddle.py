from __future__ import annotations
from domain.agent import Agent
from domain.context import Context
from domain.session import Session
from domain.tool import AgentTool
from dataclasses import dataclass, field, asdict
from domain.tool import ToolUsageReport
from domain.providers import Provider
from domain.message import Message
from log import write_log
from datetime import datetime, UTC
from time import perf_counter

@dataclass
class Saddle:
    agent: Agent
    session: Session | None = None
    tools: list[AgentTool] = field(default_factory=list)
    
    mcp_client: None = None

    def __post_init__(self):
        if self.session is None:
            self.session = Session(agent=self.agent.identity, session_status="active")

    async def execute_task(self, usr_input: str):

        session_id = self.session.id

        await write_log(session_id=session_id, content=f"TEST ON MODEL: {self.agent.identity.model}")

        await write_log(session_id=session_id, content=f"Session created at time: {self.session.created_at} VS current time: {datetime.now(UTC)}")
        await write_log(session_id=session_id, content=f'Session status BEFORE response: {self.session.session_status}')
        self.session.context.history.user_messages.append(Message(session_id=session_id, content=usr_input, sent_at=datetime.now(UTC)))

        start = perf_counter()
        response = await self.agent.provider.invoke(self.agent, self.session.context)
        latency = perf_counter() - start

        self.session.session_status = "completed"

        self.session.updated_at = datetime.now(UTC)
        await write_log(session_id=session_id, content=f"Session time UPDATE: {self.session.updated_at} VS current time: {datetime.now(UTC)}")
        await write_log(session_id=session_id, content=f'Session status AFTER response: {self.session.session_status}')

        usage = UsageReportMock(model=self.agent.identity.model, input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens, latency=latency)

        self.session.context.history.model_responses.append(Message(session_id=session_id, content=response.output_text, sent_at=datetime.fromtimestamp(response.created_at, UTC)))
        await write_log(session_id=session_id, content=usage.dump_to_str)

        context_str = str(asdict(self.session.context))
        await write_log(session_id=session_id, content=f"Context after update: {context_str}")

        
@dataclass
class UsageReportMock:
    model: str
    input_tokens: int
    output_tokens: int
    latency: float
    @property
    def dump_to_str(self)->str:
        return f'{self.model.upper()}USAGE==========\nInput tokens: {self.input_tokens}\nOutput tokens: {self.output_tokens}\nLatency:{self.latency}'