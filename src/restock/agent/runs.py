"""A run: the episodes of one policy on one task file, kept on disk.

The file is JSON lines. The first line describes the run, every other line is
one episode with the conversation, the tool calls, the answer and its score.
Reports are computed from these files, so a table can be rebuilt, and a
failure looked at, without running the model again.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from restock.agent.episode import EpisodeResult, Reference
from restock.tasks.task import Task

MAX_ANSWER_BYTES = 20_000
"""Answers above this size are left out of the record; their size is kept."""

GROUPS = ("changed", "removed", "deprecated", "untouched")
"""Task groups of a report, in the order they are shown.

``changed``, ``deprecated`` and ``untouched`` say what the later release does to
the coordinates a task uses. ``removed`` are the changed tasks for which the
release evaluated on no longer offers the data at all.
"""


@dataclass
class Run:
    meta: dict[str, Any]
    episodes: list[dict[str, Any]] = field(default_factory=list)


def episode_record(
    task: Task, group: str, reference: Reference, result: EpisodeResult
) -> dict[str, Any]:
    """Everything worth keeping about one episode, as plain JSON values."""
    answer = result.answer
    size = len(json.dumps(answer, ensure_ascii=False)) if answer is not None else 0
    return {
        "task": task.id,
        "group": group,
        "reference": "unavailable" if reference.unavailable else "answer",
        "query": result.query,
        "abstained": result.abstained,
        "match": str(result.match),
        "correct": result.correct,
        "reward": result.reward,
        "error": result.error,
        "read_tokens": result.read_tokens,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "turns": result.turns,
        "tool_calls": [asdict(call) for call in result.tool_calls],
        "seconds": round(result.seconds, 3),
        "answer": answer if size <= MAX_ANSWER_BYTES else None,
        "answer_bytes": size,
        "transcript": list(result.transcript),
    }


def write_run(path: Path, run: Run) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(json.dumps({"meta": run.meta}, ensure_ascii=False) + "\n")
        for episode in run.episodes:
            file.write(json.dumps(episode, ensure_ascii=False) + "\n")


def read_run(path: Path) -> Run:
    with path.open(encoding="utf-8") as file:
        first = json.loads(file.readline())
        if "meta" not in first:
            raise ValueError(f"{path} does not start with the description of a run")
        return Run(first["meta"], [json.loads(line) for line in file if line.strip()])


def file_hash(path: Path) -> str:
    """SHA-256 of a file, to tell whether two runs used the same tasks."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
