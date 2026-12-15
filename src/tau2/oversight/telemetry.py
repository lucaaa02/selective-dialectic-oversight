import json
import os

from pathlib import Path
from datetime import datetime, timezone
from contextvars import ContextVar
from contextlib import contextmanager


def log_action(simulation_id: str, event: dict):
    directory = Path(
        os.getenv("OVERSIGHT_LOG_DIR", "results/oversight")
    )

    directory.mkdir(parents=True, exist_ok=True)

    path = directory / f"{simulation_id}.jsonl"

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "simulation_id": simulation_id,
        **event,
    }

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


_current_llm_calls = ContextVar(
    "oversight_llm_calls",
    default=None,
)


@contextmanager
def collect_llm_calls():
    calls = []
    token = _current_llm_calls.set(calls)

    try:
        yield calls
    finally:
        _current_llm_calls.reset(token)


def record_llm_call(event: dict):
    calls = _current_llm_calls.get()

    if calls is not None:
        calls.append(event)
