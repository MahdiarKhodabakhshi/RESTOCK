"""Tables computed from recorded runs.

Accuracy is given with a 95% interval from a bootstrap over tasks. Two runs on
the same tasks are compared task by task, which is far more sensitive than
comparing their two accuracies: most tasks are answered alike by both, and only
the ones that differ carry information.
"""

from collections.abc import Sequence
from math import comb
from random import Random
from typing import Any

from restock.agent.runs import GROUPS, Run

ALL = "all"
RESAMPLES = 1000


def summarise(run: Run, *, resamples: int = RESAMPLES, seed: int = 0) -> list[str]:
    """Accuracy, cost and turns of one run, per task group and over all tasks."""
    lines = [describe(run.meta), ""]
    lines.append(
        f"{'group':<11}{'n':>6}  {'correct':>7}  {'95% interval':<15}{'exact':>7}"
        f"{'read':>8}{'prompt':>8}{'turns':>7}"
    )
    rng = Random(seed)
    for name, episodes in grouped(run.episodes):
        correct = [float(episode["correct"]) for episode in episodes]
        low, high = interval(correct, resamples, rng)
        exact = mean([float(episode["match"] == "exact") for episode in episodes])
        lines.append(
            f"{name:<11}{len(episodes):>6}  {mean(correct):>7.3f}  "
            f"{f'[{low:.3f}, {high:.3f}]':<15}{exact:>7.3f}"
            f"{mean(column(episodes, 'read_tokens')):>8.0f}"
            f"{mean(column(episodes, 'prompt_tokens')):>8.0f}"
            f"{mean(column(episodes, 'turns')):>7.2f}"
        )
    return lines


def compare(first: Run, second: Run, *, resamples: int = RESAMPLES, seed: int = 0) -> list[str]:
    """Differences between two runs on the tasks both of them answered.

    Per group: both accuracies, their difference with a 95% interval, how many
    tasks only one of the runs got right, and the exact McNemar p-value of
    those two counts being equal by chance.
    """
    by_task = {episode["task"]: episode for episode in second.episodes}
    pairs = [
        (episode, by_task[episode["task"]])
        for episode in first.episodes
        if episode["task"] in by_task
    ]
    lines = [
        "first:  " + describe(first.meta),
        "second: " + describe(second.meta),
        f"tasks in both: {len(pairs)}",
        "",
        f"{'group':<11}{'n':>6}{'first':>8}{'second':>8}  {'difference':>10}  "
        f"{'95% interval':<17}{'only 1st':>9}{'only 2nd':>9}{'p':>8}",
    ]
    rng = Random(seed)
    for name, rows in grouped([a | {"_other": b} for a, b in pairs]):
        ours = [float(row["correct"]) for row in rows]
        theirs = [float(row["_other"]["correct"]) for row in rows]
        differences = [b - a for a, b in zip(ours, theirs, strict=True)]
        low, high = interval(differences, resamples, rng)
        only_first = sum(1 for d in differences if d < 0)
        only_second = sum(1 for d in differences if d > 0)
        lines.append(
            f"{name:<11}{len(rows):>6}{mean(ours):>8.3f}{mean(theirs):>8.3f}  "
            f"{mean(differences):>+10.3f}  {f'[{low:+.3f}, {high:+.3f}]':<17}"
            f"{only_first:>9}{only_second:>9}{mcnemar(only_first, only_second):>8.3f}"
        )
    return lines


def describe(meta: dict[str, Any]) -> str:
    """One line that says which policy ran on which tasks."""
    parts = [
        f"policy={meta.get('policy')}",
        f"model={meta.get('model')}",
        f"release={meta.get('served') or meta.get('release')}",
        f"tasks={meta.get('tasks')}",
        f"sha256={str(meta.get('tasks_sha256', ''))[:12]}",
        f"tokenizer={meta.get('tokenizer')}",
    ]
    return "  ".join(parts)


def grouped(episodes: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Episodes per group in report order, then all of them, empty groups left out."""
    names = [*GROUPS, *sorted({episode["group"] for episode in episodes} - set(GROUPS))]
    found = [(name, [e for e in episodes if e["group"] == name]) for name in names]
    return [(name, rows) for name, rows in found if rows] + [(ALL, list(episodes))]


def column(episodes: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [float(episode.get(key) or 0) for episode in episodes]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def interval(
    values: Sequence[float], resamples: int, rng: Random, *, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of ``values``."""
    if not values:
        return 0.0, 0.0
    size = len(values)
    means = sorted(sum(rng.choices(values, k=size)) / size for _ in range(resamples))
    tail = (1 - level) / 2
    return means[int(tail * resamples)], means[min(resamples - 1, int((1 - tail) * resamples))]


def mcnemar(only_first: int, only_second: int) -> float:
    """Exact two-sided p-value that the two counts of disagreements are equal."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    smaller = min(only_first, only_second)
    tail = sum(comb(total, k) for k in range(smaller + 1)) / 2**total
    return min(1.0, 2 * tail)
