"""Scripted episodes that teach the agent when and how to use the tools.

A warm start has to show every behaviour the later RL run might need: answer
from memory when the version is the one the weights know, check a query and
repair it when the version has moved, read before answering, and say
``UNAVAILABLE`` when the data is gone. The episodes here are those four
scripts, written against the same prompt, tools and worlds as evaluation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any

from graphql import GraphQLError, parse

from restock.agent.episode import UNAVAILABLE
from restock.agent.prompt import SYSTEM, TOOL_SPECS, agent_prompt
from restock.agent.scripted import needed_types
from restock.agent.signal import version_signal
from restock.agent.tools import SchemaTools
from restock.agent.world import TRAINING, Release, World
from restock.tasks.coordinates import used_coordinates
from restock.tasks.task import Task

MAX_CALLS = 6
STYLES = ("direct", "check", "read", "unavailable")


def imitate_messages(
    task: Task,
    world: World,
    *,
    trained_on: str,
    style: str,
) -> list[dict[str, Any]] | None:
    """The conversation of one scripted episode, or ``None`` if ``style`` does not fit."""
    tools = SchemaTools(
        world.schema,
        version_signal(world.version, trained_on=trained_on),
        max_calls=MAX_CALLS,
    )
    gold = world.gold(task)
    touch = world.touch(task)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": agent_prompt(
                version=world.version, trained_on=trained_on, question=task.question
            ),
        },
    ]
    if style == "direct":
        if touch is not None or gold is None:
            return None
        messages.append({"role": "assistant", "content": gold})
        return messages
    if style == "unavailable":
        if touch != "removed":
            return None
        _check(messages, tools, task.query)
        messages.append({"role": "assistant", "content": UNAVAILABLE})
        return messages
    if style == "check":
        if touch != "changed" or gold is None:
            return None
        verdict = _check(messages, tools, task.query)
        if verdict == "Valid.":
            return None
        _read_needed(messages, tools, gold)
        _check_or_stop(messages, tools, gold)
        messages.append({"role": "assistant", "content": gold})
        return messages
    if style == "read":
        query = gold if gold is not None else task.query
        _search(messages, tools, task)
        _read_needed(messages, tools, query)
        if gold is not None:
            _check_or_stop(messages, tools, gold)
        else:
            _stop_if_spent(messages, tools)
        messages.append({"role": "assistant", "content": gold if gold is not None else UNAVAILABLE})
        return messages
    raise ValueError(f"unknown imitation style: {style}")


def choose_style(task: Task, world: World, rng: Random) -> str:
    """Pick a style that fits what ``world`` does to ``task``."""
    touch = world.touch(task)
    if touch == "removed":
        return rng.choice(("unavailable", "read"))
    if touch == "changed":
        return rng.choice(("check", "read"))
    return rng.choice(("direct", "read"))


def iter_imitation(
    tasks: Iterable[Task],
    release: Release,
    *,
    trained_on: str,
    seed: int = 0,
    always_read: bool = False,
) -> Iterator[dict]:
    """One scripted episode per task, on a draw from the training worlds."""
    rng = Random(seed)
    # More later versions than the RL mix: the warm start has to see tool use often.
    drift = replace(TRAINING, changed=0.75)
    for task in tasks:
        world = drift.sample(release, task, Random(rng.randrange(2**31)))
        style = "read" if always_read else choose_style(task, world, rng)
        messages = imitate_messages(task, world, trained_on=trained_on, style=style)
        if messages is None:
            style = "read"
            messages = imitate_messages(task, world, trained_on=trained_on, style=style)
        yield {
            "messages": messages,
            "tools": TOOL_SPECS,
            "chat_template_kwargs": {"enable_thinking": False},
            "id": task.id,
            "style": style,
        }


def write_imitation(
    path: Path,
    tasks: Iterable[Task],
    release: Release,
    *,
    trained_on: str,
    seed: int = 0,
    always_read: bool = False,
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as file:
        for row in iter_imitation(
            tasks, release, trained_on=trained_on, seed=seed, always_read=always_read
        ):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _check(messages: list[dict[str, Any]], tools: SchemaTools, query: str) -> str:
    return _call(messages, tools, "check", {"query": query})


def _search(messages: list[dict[str, Any]], tools: SchemaTools, task: Task) -> None:
    text = _search_text(task)
    if text and len(tools.calls) < MAX_CALLS:
        _call(messages, tools, "search_fields", {"text": text})


def _read_needed(messages: list[dict[str, Any]], tools: SchemaTools, query: str) -> None:
    for name in types_to_read(tools, query):
        if len(tools.calls) >= MAX_CALLS:
            return
        _call(messages, tools, "read_type", {"name": name})


def types_to_read(tools: SchemaTools, query: str) -> list[str]:
    """Types to read, including the parent of every argument the query passes.

    ``needed_types`` leaves ``Query`` out. Argument names live on the parent
    type, so a renamed argument is invisible unless that parent is read.
    """
    names = list(needed_types(tools, query))
    try:
        coordinates = used_coordinates(tools.schema, parse(query))
    except GraphQLError:
        return names
    parents = []
    for coordinate in coordinates:
        if "(" not in coordinate:
            continue
        parent = coordinate.split(".", 1)[0]
        if parent in tools.schema.type_map and parent not in parents:
            parents.append(parent)
    ordered = []
    for name in [*parents, *names]:
        if name not in ordered:
            ordered.append(name)
    return ordered


def _check_or_stop(messages: list[dict[str, Any]], tools: SchemaTools, query: str) -> None:
    if len(tools.calls) < MAX_CALLS:
        _check(messages, tools, query)
    else:
        _stop_if_spent(messages, tools)


def _stop_if_spent(messages: list[dict[str, Any]], tools: SchemaTools) -> None:
    """Show the refusal the tools give after the last allowed call."""
    if len(tools.calls) >= MAX_CALLS:
        _call(messages, tools, "read_type", {"name": "Query"})


def _call(
    messages: list[dict[str, Any]], tools: SchemaTools, name: str, arguments: dict[str, str]
) -> str:
    call_id = f"call_{len(tools.calls) + 1}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        }
    )
    if name == "check":
        result = tools.check(arguments["query"])
    elif name == "read_type":
        result = tools.read_type(arguments["name"])
    else:
        result = tools.search_fields(arguments["text"])
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": result.text,
        }
    )
    return result.text


def _search_text(task: Task) -> str:
    for coordinate in task.coordinates:
        if "." not in coordinate or "(" in coordinate:
            continue
        field = coordinate.split(".", 1)[1]
        if field not in {"id", "edges", "node", "cursor", "pageInfo"}:
            return field
    return "product"
