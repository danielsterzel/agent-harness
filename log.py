from pathlib import Path
from typing import Any, Literal
from dataclasses import is_dataclass, asdict, dataclass
from asyncio import Queue, to_thread
from domain.message import ModelResponse
from domain.tool import ToolUsageReport
from domain.session import Session
from domain.event import Event
from harbor.models import trajectories as atif
import traceback
import json

LOG_DIR_PATH = Path(__file__).resolve().parent / "logs"

EVENTS_JSONL_PATH = LOG_DIR_PATH / "events.jsonl"
USAGE = LOG_DIR_PATH / "usage.jsonl"
TRAJECTORY_PATH = LOG_DIR_PATH / "trajectory.json"
INITIAL_TESTS = LOG_DIR_PATH / "initial_tests.log"


@dataclass
class LogEntry:
    log_type: Literal["info", "warn", "err"]
    log_file: Path | str
    content: ToolUsageReport | str | Event

    @property
    def dump_to_str(self) -> str:
        if self.log_file == USAGE:
            return self.content
        return f"{self.log_type.upper()}: {self.content}"


queue: Queue[LogEntry] = Queue()


def _dump_event(event: Event):
    if not is_dataclass(event):
        trace = traceback.format_stack()
        error_msg = LogEntry(
            log_type="err",
            log_file=EVENTS_JSONL_PATH,
            content=f"Tried dumping: {type(event).__name__}\n{trace}",
        )
        queue.put(error_msg)

        return

    dumped = "\n".join(f"{key}: {value}" for key, value in asdict(event).items())
    return dumped


def _prep_usage_format(usage: ToolUsageReport) -> LogEntry:

    data = {"type": "tool", **asdict(usage)}

    result = data["call_result"]
    del result["output"], result["images"]

    call = result["tool_call"]
    call["args"] = {key: str(val)[:200] for key, val in call["args"].items()}
    log_type = "info" if usage.call_result.success else "err"
    content = json.dumps(data, default=str, ensure_ascii=False)
    return LogEntry(log_type, log_file=USAGE, content=content)


async def write_log(session_id: str, content: ToolUsageReport | Event | str):

    # prefix = f'SESSION ID: {session_id}. '

    if type(content) == ToolUsageReport:
        format_ = _prep_usage_format(content)

    elif type(content) == Event:
        format_ = LogEntry(
            log_type="info", log_file=EVENTS_JSONL_PATH, content=_dump_event(content)
        )
    elif type(content) == str:
        format_ = LogEntry(log_type="info", log_file=INITIAL_TESTS, content=content)

    else:
        raise TypeError("Write log given incorrect type")

    queue.put_nowait(format_)


def _write(entry: LogEntry):
    with open(entry.log_file, "a") as f:
        f.write(entry.dump_to_str + "\n")


def _agent_step(step_id: int, message: ModelResponse, session: Session) -> atif.Step:
    response = message.response
    results = {
        usage.call_result.tool_call.call_id: usage.call_result
        for usage in session.tool_usages
    }
    tool_calls, observations = [], []
    for call in response.function_calls:
        tool_calls.append(
            atif.ToolCall(
                tool_call_id=call.call_id, function_name=call.name, arguments=call.args
            )
        )
        result = results.get(call.call_id)
        if result is None:
            continue
        subagent = session.subagent_sessions.get(call.call_id)
        observations.append(
            atif.ObservationResult(
                source_call_id=call.call_id,
                content=str(result.output if result.success else result.error_msg),
                subagent_trajectory_ref=[
                    atif.SubagentTrajectoryRef(trajectory_id=subagent.id)
                ]
                if subagent
                else None,
                extra={"success": result.success, "images": len(result.images or [])},
            )
        )

    usage = response.token_usage
    return atif.Step(
        step_id=step_id,
        timestamp=message.sent_at.isoformat(),
        source="agent",
        message=message.content or "",
        reasoning_content="\n".join(r.text for r in response.reasoning_content) or None,
        tool_calls=tool_calls or None,
        observation=atif.Observation(results=observations) if observations else None,
        metrics=atif.Metrics(
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            cached_tokens=usage.cache_read_tokens,
        )
        if usage
        else None,
    )


def build_trajectory(session: Session) -> atif.Trajectory:
    history = session.context.history
    messages = sorted(
        [*history.user_messages, *history.model_responses], key=lambda m: m.sent_at
    )
    steps = [
        atif.Step(
            step_id=i,
            timestamp=message.sent_at.isoformat(),
            source="user",
            message=message.content,
        )
        if message.role == "user"
        else _agent_step(i, message, session)
        for i, message in enumerate(messages, 1)
    ]
    subagents = [build_trajectory(s) for s in session.subagent_sessions.values()]
    return atif.Trajectory(
        session_id=session.id,
        trajectory_id=session.id,
        agent=atif.Agent(
            name=session.agent.name or "agent",
            version="0.1.0",
            model_name=session.agent.model,
        ),
        steps=steps,
        notes="Total tokens include subagents, the planner and context summaries.",
        final_metrics=atif.FinalMetrics(
            total_prompt_tokens=session.token_usage.input_tokens,
            total_completion_tokens=session.token_usage.output_tokens,
            total_cached_tokens=session.token_usage.cache_read_tokens,
            total_steps=len(steps),
        ),
        extra={"status": str(session.session_status)},
        subagent_trajectories=subagents or None,
    )


def log_trajectory(session: Session, path: Path = TRAJECTORY_PATH):
    trajectory = build_trajectory(session).to_json_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(trajectory, indent=2, ensure_ascii=False), encoding="utf-8"
    )


async def log_service():
    while True:
        entry = await queue.get()

        try:
            await to_thread(_write, entry)
        except Exception as e:
            ...
        finally:
            queue.task_done()
