"""Task journals, with explicit recovery of interrupted final writes."""

import fcntl
import json
import os
import time
from contextlib import contextmanager

TERMINAL_STATUSES = frozenset(
    {"completed", "execution_failed", "risk_blocked", "guard_error", "runtime_error"}
)


def read_jsonl(path, *, recover=False):
    """Only the journal writer may repair a final line interrupted during append."""
    if not path.exists():
        return []
    rows = []
    with path.open("r+b" if recover else "rb") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                if not recover or line.endswith(b"\n"):
                    raise ValueError(f"Invalid JSONL record: {path}, line {number}") from exc
                path.with_name(f"{path.name}.{time.time_ns()}.partial").write_bytes(line)
                stream.truncate(stream.tell() - len(line))
                break
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object: {path}, line {number}")
            rows.append(row)
            if recover and not line.endswith(b"\n"):
                stream.write(b"\n")
    return rows


def terminal_results(rows, indices):
    allowed = set(indices)
    results = {}
    for row in rows:
        index, status = row.get("index"), row.get("status")
        if type(index) is not int or index not in allowed:
            raise ValueError("Result index does not belong to its shard")
        if status != "interrupted" and status not in TERMINAL_STATUSES:
            raise ValueError(f"Unknown result status for index {index}: {status}")
        if index in results:
            raise ValueError(f"Duplicate attempt after terminal result: {index}")
        if status in TERMINAL_STATUSES:
            results[index] = row
    return results


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def run_lock(directory, name=".run.lock"):
    """Prevent two workers from modifying the same result journal and memory."""
    with (directory / name).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run directory already has an active worker: {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def checkpoint_program_memory(directory, index, seeds):
    """Restore the memory length from the start of an interrupted task."""
    memory = directory / "memory.json"
    mark = directory / "program_checkpoint.json"
    entries = json.loads(memory.read_text()) if memory.exists() else seeds

    if mark.exists():
        saved = json.loads(mark.read_text())
        if saved["index"] == index:
            boundary = saved["length"]
            if len(entries) > boundary:
                atomic_json(directory / f"memory.{index}.{time.time_ns()}.previous.json", entries)
                atomic_json(memory, entries[:boundary])
            return
    atomic_json(mark, {"index": index, "length": len(entries)})


def append_json(path, data):
    with path.open("a") as stream:
        stream.write(json.dumps(data, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
