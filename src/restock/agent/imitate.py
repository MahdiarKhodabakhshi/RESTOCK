"""Scripted episodes that teach the agent when and how to use the tools.

A warm start has to show every behaviour the later RL run might need: answer
from memory, check a query and repair it where the version has moved, read
before writing, and say ``UNAVAILABLE`` when the data is gone. The episodes
here are written against the same prompt, tools and worlds as evaluation.

A script knows the world it is in and the model does not, so a script only does
what its conversation justifies. It writes a new name after a tool result has
shown that name. When a check fails it reads the types the errors point at. It
gives a request up after it has read those types and found nothing to use
instead. And it answers with a query only after a check has passed it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any

from graphql import (
    FieldNode,
    GraphQLSchema,
    TypeInfo,
    TypeInfoVisitor,
    Visitor,
    is_object_type,
    is_scalar_type,
    parse,
    visit,
)

from restock.agent.episode import UNAVAILABLE
from restock.agent.prompt import SYSTEM, TOOL_SPECS, agent_prompt
from restock.agent.signal import version_signal
from restock.agent.tools import NO_CALLS_LEFT, VALID, SchemaTools
from restock.agent.world import TRAINING, Release, World
from restock.schema.mutate import (
    EnumToString,
    Mutation,
    Rename,
    RenameArgument,
    RenameEnumValue,
    RenameInputField,
    rename_query_fields,
)
from restock.tasks.check import normalise
from restock.tasks.task import Task

MAX_CALLS = 6
READS_FIRST = 2
"""Types the read style looks up before it writes a query.

With the search before them that is three calls. The other three are the check
of the query and, if it fails, one read and a second check.
"""
STYLES = ("direct", "check", "read")

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTED = re.compile(r"'([^']*)'")
_NOT_FOUND = "Type not found"
_WANTS_STRING = "String cannot represent a non string value"


def imitate_messages(
    task: Task,
    world: World,
    *,
    trained_on: str,
    style: str,
) -> list[dict[str, Any]] | None:
    """The conversation of one scripted episode, or ``None`` if ``style`` does not fit.

    ``direct`` answers from memory and fits a task the world left alone.
    ``check`` validates the query from memory and repairs it. ``read`` searches
    for the entry point and reads types first. Both fit any task, as long as
    six calls are enough to reach the answer in this world.
    """
    script = _Script(task, world, trained_on)
    if style == "direct":
        answer = world.gold(task) if world.touch(task) is None else None
    elif style == "check":
        answer = script.settle()
    elif style == "read":
        script.search(entry_point(task.query))
        for name in types_first(world.release.schema, task.query)[:READS_FIRST]:
            script.read(name)
        answer = script.settle()
    else:
        raise ValueError(f"unknown imitation style: {style}")
    if answer is None:
        return None
    script.messages.append({"role": "assistant", "content": answer})
    return script.messages


def choose_style(task: Task, world: World, rng: Random) -> str:
    """Pick a style that fits what ``world`` does to ``task``.

    On the version the weights know, a check has nothing to find. On a later
    one that left the task alone, all three styles end in the same answer.
    """
    if world.touch(task) is not None:
        return rng.choice(("check", "read"))
    if world.version == world.release.version:
        return rng.choice(("direct", "read"))
    return rng.choice(("direct", "check", "read"))


def iter_imitation(
    tasks: Iterable[Task],
    release: Release,
    *,
    trained_on: str,
    seed: int = 0,
    always_read: bool = False,
) -> Iterator[dict]:
    """One scripted episode per task, on a draw from the training worlds.

    A task is left out when no style reaches its answer within six calls in
    the world that was drawn for it.
    """
    rng = Random(seed)
    # More later versions than the RL mix: the warm start has to see tool use often.
    drift = replace(TRAINING, changed=0.75)
    for task in tasks:
        world = drift.sample(release, task, Random(rng.randrange(2**31)))
        if always_read:
            styles = ("read",)
        else:
            first = choose_style(task, world, rng)
            styles = (first, *(style for style in ("read", "check") if style != first))
        for style in styles:
            messages = imitate_messages(task, world, trained_on=trained_on, style=style)
            if messages is not None:
                break
        else:
            continue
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


def entry_point(query: str) -> str:
    """The first field a query asks the API for, which is what a reader searches for."""
    for selection in parse(query).definitions[0].selection_set.selections:
        if isinstance(selection, FieldNode):
            return selection.name.value
    return ""


def types_first(schema: GraphQLSchema, query: str) -> list[str]:
    """The object types a query selects fields from, in the order it reaches them.

    The root type and the types that only page a list are left out. The root
    lists every entry point of the API and is several times larger than any
    other type, and a connection or an edge says nothing about the data.
    """
    type_info = TypeInfo(schema)
    root = schema.query_type.name if schema.query_type else "Query"
    names: list[str] = []

    class Collect(Visitor):
        def enter_field(self, node: FieldNode, *_):
            parent = type_info.get_parent_type()
            if parent is None or parent.name == root or parent.name in names:
                return
            if is_object_type(parent) and not _pages(parent):
                names.append(parent.name)

    visit(parse(query), TypeInfoVisitor(type_info, Collect()))
    return names


def _pages(type_: Any) -> bool:
    """A connection or an edge: the types a paged list is wrapped in."""
    fields = type_.fields
    return ("edges" in fields and "pageInfo" in fields) or ("node" in fields and "cursor" in fields)


class _Script:
    """A scripted episode while it is written: the conversation and what the tools have shown."""

    def __init__(self, task: Task, world: World, trained_on: str):
        self.task = task
        self.world = world
        self.tools = SchemaTools(
            world.schema,
            version_signal(world.version, trained_on=trained_on),
            max_calls=MAX_CALLS,
        )
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": agent_prompt(
                    version=world.version, trained_on=trained_on, question=task.question
                ),
            },
        ]
        self.read_types: dict[str, set[str]] = {}
        """The names in the definition of every type that was read."""
        self.found: dict[str, set[str]] = {}
        """The fields a search listed, by type."""
        self.hinted: set[str] = set()
        """The names the errors of a check put in quotes, suggestions included."""
        self.gone = False
        """A type the query relies on does not exist on this version."""
        self.wants_string = False
        """A check said that a value has to be a string."""

    # -- the tools ---------------------------------------------------------------------

    def search(self, text: str) -> str | None:
        result = self._call("search_fields", {"text": text})
        for line in (result or "").splitlines():
            coordinate = line.split(":", 1)[0]
            if "." in coordinate:
                type_name, field = coordinate.split(".", 1)
                self.found.setdefault(type_name, set()).add(field)
        return result

    def read(self, name: str) -> str | None:
        result = self._call("read_type", {"name": name})
        if result is None:
            return None
        if result.startswith(_NOT_FOUND):
            self.gone = True
            self.read_types[name] = set()
        else:
            self.read_types[name] = set(_NAME.findall(result))
        return result

    def check(self, query: str) -> str | None:
        result = self._call("check", {"query": query})
        if result is None:
            return None
        for quoted in _QUOTED.findall(result):
            self.hinted.update(_NAME.findall(quoted))
        if _WANTS_STRING in result:
            self.wants_string = True
        return result

    def _call(self, name: str, arguments: dict[str, str]) -> str | None:
        """Make a call and return what it gave, or ``None`` when no call is left."""
        if len(self.tools.calls) >= MAX_CALLS:
            return None
        call_id = f"call_{len(self.tools.calls) + 1}"
        self.messages.append(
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
            result = self.tools.check(arguments["query"])
        elif name == "read_type":
            result = self.tools.read_type(arguments["name"])
        else:
            result = self.tools.search_fields(arguments["text"])
        assert result.text != NO_CALLS_LEFT
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": result.text,
            }
        )
        return result.text

    # -- what the conversation justifies -----------------------------------------------

    def shown(self, mutation: Mutation) -> bool:
        """Whether a tool result has shown what ``mutation`` makes a query write."""
        if isinstance(mutation, EnumToString):
            return self.wants_string
        if not isinstance(mutation, Rename | RenameArgument | RenameInputField | RenameEnumValue):
            return False
        owner = mutation.type_name
        if mutation.new_name in self.hinted or mutation.new_name in self.read_types.get(owner, ()):
            return True
        return isinstance(mutation, Rename) and mutation.new_name in self.found.get(owner, ())

    def draft(self) -> str:
        """The query from memory, with every change the tools have shown so far."""
        shown = [mutation for mutation in self.world.mutations if self.shown(mutation)]
        return rename_query_fields(self.task.query, self.world.release.schema, shown)

    def named(self, verdict: str) -> list[str]:
        """The types the errors of a check point at, in the order they mention them."""
        names: list[str] = []
        for quoted in _QUOTED.findall(verdict):
            for name in _NAME.findall(quoted):
                type_ = self.world.schema.type_map.get(name)
                if type_ is None or is_scalar_type(type_) or name.startswith("__"):
                    continue
                if name not in names:
                    names.append(name)
        return names

    def settle(self) -> str | None:
        """Check the query, repair it from what the tools show, and return the answer.

        ``None`` when six calls do not get there.
        """
        gold = self.world.gold(self.task)
        draft = self.draft()
        verdict = self.check(draft)
        while verdict is not None:
            if verdict == VALID:
                same = gold is not None and normalise(draft) == normalise(gold)
                return draft if same else None
            repaired = self.draft()
            if repaired != draft:
                draft = repaired
                verdict = self.check(draft)
                continue
            unread = [name for name in self.named(verdict) if name not in self.read_types]
            if self.gone or not unread:
                # What the query needs is not on this version: a type it uses is missing,
                # or every type the errors point at has been read and offers no other name.
                return UNAVAILABLE if gold is None else None
            for name in unread:
                if self.read(name) is None:
                    return None
        return None
