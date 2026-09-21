"""Episode reward: get the answer right, and read as little schema as that takes."""

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

MIN_ANSWER_CHARS = 8
"""Length of the distinct values below which an answer can be matched by chance."""


@dataclass(frozen=True)
class RewardConfig:
    read_budget: int = 4000
    """Tokens of schema read at which the cost stops growing."""
    cost_weight: float = 0.3
    """Share of the reward a correct answer loses when it uses the whole budget."""
    call_tokens: int = 20
    """Tokens charged for a tool call on top of what it returned, for the extra round trip."""

    def __post_init__(self) -> None:
        if self.read_budget <= 0:
            raise ValueError("read_budget must be positive")
        if not 0 <= self.cost_weight < 1:
            raise ValueError("cost_weight must be in [0, 1)")
        if self.call_tokens < 0:
            raise ValueError("call_tokens must not be negative")


def cost(read_tokens: int, calls: int, config: RewardConfig = RewardConfig()) -> int:
    """What an episode is charged for: the tokens its tools returned and a fee per call.

    A tool call is another round trip to the model even when it returns one
    word, so a policy that asks many small questions is not free.
    """
    return read_tokens + calls * config.call_tokens


def reward(correct: bool, read_tokens: int, config: RewardConfig = RewardConfig()) -> float:
    """Reward for one episode.

    Reading only discounts a correct answer and the discount is below one, so a
    correct answer after reading always beats a wrong answer from memory. A
    wrong answer scores zero however little was read, which removes the
    incentive to stop reading altogether.
    """
    if not correct:
        return 0.0
    used = min(max(read_tokens, 0) / config.read_budget, 1.0)
    return 1.0 - config.cost_weight * used


def results_match(expected: Any, actual: Any, *, ordered: bool = False) -> bool:
    """Compare two GraphQL response payloads.

    Lists are compared as multisets unless ``ordered`` is set, since most tasks
    do not ask for a sort order and the server is then free to pick one.
    """
    # Compared as JSON text so that `true` and `1` stay different values.
    return _sort_key(_canonical(expected, ordered)) == _sort_key(_canonical(actual, ordered))


class Match(StrEnum):
    """How an answer agrees with the reference."""

    EXACT = "exact"
    """The same response, keys included."""
    VALUES = "values"
    """The same values, under other keys or behind another wrapper."""
    NONE = "none"


def grade(expected: Any, actual: Any) -> Match:
    """Decide whether ``actual`` answers what ``expected`` answers.

    Response keys are chosen by the query, not by the request: an alias, a
    renamed field or a lookup through a list instead of by ID all change the
    keys and leave the information the same. Such an answer counts, unless the
    reference is so small that another field could return it by accident.
    """
    if results_match(expected, actual):
        return Match.EXACT
    if informative(expected) and values_match(expected, actual):
        return Match.VALUES
    return Match.NONE


def values_match(expected: Any, actual: Any) -> bool:
    """Compare two payloads by their values and grouping, ignoring object keys.

    The values of one record stay together, so two records that swap a value do
    not match. A wrapper around a single item, such as the edges and node
    around one record, is not a level of grouping and is ignored.
    """
    return _sort_key(_grouping(expected)) == _sort_key(_grouping(actual))


def leaf_values(data: Any) -> list[str]:
    """The values of an answer without their keys and nesting, nulls left out."""
    found: list[str] = []
    stack = [data]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
        elif value is not None:
            found.append(json.dumps(value))
    return sorted(found)


def informative(answer: Any) -> bool:
    """Whether an answer is large enough that a wrong query is unlikely to return it.

    Once keys are ignored only the values tell a right field from a wrong one,
    and a lone flag or count cannot.
    """
    values = {value for value in leaf_values(answer) if value not in ("true", "false")}
    return sum(len(value) for value in values) >= MIN_ANSWER_CHARS


def _grouping(value: Any) -> Any:
    if isinstance(value, dict):
        items = [_grouping(item) for item in value.values()]
    elif isinstance(value, list):
        items = [_grouping(item) for item in value]
    elif isinstance(value, float) and value.is_integer():
        return int(value)
    else:
        return value
    if len(items) == 1:
        return items[0]
    return sorted(items, key=_sort_key)


def _canonical(value: Any, ordered: bool) -> Any:
    if isinstance(value, dict):
        return {key: _canonical(item, ordered) for key, item in value.items()}
    if isinstance(value, list):
        items = [_canonical(item, ordered) for item in value]
        return items if ordered else sorted(items, key=_sort_key)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _sort_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)
