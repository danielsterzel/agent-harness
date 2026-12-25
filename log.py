from pathlib import Path
from typing import Any, Literal
from dataclasses import is_dataclass, asdict, dataclass
from asyncio import Queue, to_thread
from domain.tool import ToolUsageReport
from domain.session import Session
from domain.event import Event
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


def log_trajectory(trajectory):
    raise NotImplementedError("log traj is not implemented yet")


async def log_service():
    while True:
        entry = await queue.get()

        try:
            await to_thread(_write, entry)
        except Exception as e:
            ...
        finally:
            queue.task_done()
