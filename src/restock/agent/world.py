"""The API as one episode sees it.

A world is a schema, a version label and the store behind them. On a real
release the schema is the served one and queries go to the store as they are.
In a simulated version the schema has changed the way schemas change between
releases: the tools show the changed schema, and a query written for it is
translated back before the store runs it. Either way an episode uses the same
tools, the same way of running an answer and the same scoring.

``Drift`` is a distribution over worlds. Its numbers come from the history of
the API: how many releases break anything at all, how many things a release
breaks when it does, and how much it only adds.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from random import Random

from graphql import (
    DocumentNode,
    GraphQLError,
    GraphQLSchema,
    build_ast_schema,
    is_enum_type,
    is_input_object_type,
    parse,
    validate,
)

from restock.agent.episode import Reference
from restock.saleor.client import Result, SaleorClient
from restock.schema.mutate import (
    Alias,
    Candidates,
    EnumToString,
    InvalidQuery,
    Mutation,
    Remove,
    RemoveArgument,
    RemoveEnumValue,
    RemoveInputField,
    RemoveType,
    Rename,
    RenameArgument,
    RenameEnumValue,
    RenameInputField,
    apply_mutations,
    candidates,
    rename_query_fields,
    rename_response_keys,
    rewrite_query,
)
from restock.schema.names import HELD_OUT_STYLES, TRAIN_STYLES, new_name
from restock.tasks.check import normalise
from restock.tasks.task import Task

# Query-side breaking changes and added fields of the nine Saleor releases 3.15 to 3.23,
# each against the release before it (`restock diff`, `restock drift`).
BREAKING_PER_RELEASE = (16, 0, 1, 2, 0, 0, 1, 0, 29)
ADDED_PER_RELEASE = (24, 1, 8, 7, 15, 32, 25, 22, 13)

# What each family of change targets, as an attribute of ``Candidates``.
FAMILIES = {
    "rename_field": "fields",
    "remove_field": "fields",
    "remove_type": "types",
    "rename_input": "inputs",
    "remove_input": "inputs",
    "enum_to_string": "enums",
    "rename_argument": "arguments",
    "remove_argument": "arguments",
    "rename_value": "values",
    "remove_value": "values",
}


@dataclass(frozen=True)
class Release:
    """A release that is being served: its version and its schema, parsed once."""

    version: str
    document: DocumentNode = field(repr=False)
    schema: GraphQLSchema = field(repr=False)

    @classmethod
    def from_sdl(cls, version: str, sdl: str) -> "Release":
        document = parse(sdl)
        return cls(version, document, build_ast_schema(document))

    @cached_property
    def candidates(self) -> Candidates:
        """What a simulated version may change."""
        return candidates(self.schema)

    @cached_property
    def mutable(self) -> frozenset[tuple[str, str]]:
        """The (type, field) pairs a simulated version may change."""
        return frozenset(self.candidates.fields)


@dataclass(frozen=True)
class World:
    version: str
    """What the agent is told it is talking to."""
    schema: GraphQLSchema = field(repr=False)
    """What the tools show and what a query has to be valid on."""
    release: Release = field(repr=False)
    """The release that answers."""
    mutations: tuple[Mutation, ...] = ()
    """How ``schema`` differs from the schema of ``release``."""
    _touched: dict[str, tuple[str | None, str | None]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def api(self, client: SaleorClient) -> "SaleorClient | SimulatedApi":
        """The store, speaking this world's version of the API."""
        return SimulatedApi(client, self) if self.mutations else client

    def touch(self, task: Task) -> str | None:
        """What this world does to a task: ``removed``, ``changed`` or nothing.

        ``removed`` means the reference query needs something this version no
        longer has. ``changed`` means it has to be written differently here.
        """
        return self._effect(task)[0]

    def gold(self, task: Task) -> str | None:
        """The reference query as this version wants it, or ``None`` if it cannot be asked."""
        return self._effect(task)[1]

    def reference(self, task: Task, reference: Reference) -> Reference:
        """The reference of a task in this world, given its reference on the release.

        A renamed field answers under its new name, so the reference answer is
        keyed the way this world's server would key it. Where something the
        task needs is gone, saying so becomes a correct answer.
        """
        touch = self.touch(task)
        if touch == "removed":
            return Reference(reference.answer, unavailable=True)
        if touch == "changed" and reference.answer is not None:
            answer = rename_response_keys(
                reference.answer, task.query, self.release.schema, self.mutations
            )
            return Reference(answer, reference.unavailable)
        return reference

    def _effect(self, task: Task) -> tuple[str | None, str | None]:
        if not self.mutations:
            return None, task.query
        if task.id not in self._touched:
            translated = rename_query_fields(task.query, self.release.schema, self.mutations)
            if validate(self.schema, parse(translated)):
                effect = ("removed", None)
            elif normalise(translated) != normalise(task.query):
                effect = ("changed", translated)
            else:
                effect = (None, translated)
            self._touched[task.id] = effect
        return self._touched[task.id]


class SimulatedApi:
    """A store that answers in a simulated version of the API.

    A query has to be valid on the world's schema, as it would have to be on a
    server running that version. It is then translated to the real names and
    run, and the response comes back under the names the query used.
    """

    def __init__(self, client: SaleorClient, world: World):
        self.client = client
        self.world = world

    def execute(self, query: str) -> Result:
        world = self.world
        try:
            real = rewrite_query(query, world.schema, world.mutations, world.release.schema)
        except InvalidQuery as error:
            return Result(None, [{"message": item.message} for item in error.errors])
        except GraphQLError as error:
            return Result(None, [{"message": error.message}])
        return self.client.execute(real)


def unchanged(release: Release, version: str | None = None) -> World:
    """The release as it is, optionally under another version label."""
    return World(version or release.version, release.schema, release)


def mutated(release: Release, mutations: Sequence[Mutation], version: str) -> World:
    """A simulated version of ``release`` with ``mutations`` applied to its schema."""
    if not mutations:
        return unchanged(release, version)
    schema = build_ast_schema(apply_mutations(release.document, mutations), assume_valid=True)
    return World(version, schema, release, tuple(mutations))


@dataclass(frozen=True)
class Drift:
    """A distribution over the versions a task is asked on."""

    families: Mapping[str, float]
    """Kinds of breaking change and how often each is drawn."""
    styles: tuple[str, ...] = TRAIN_STYLES
    """Styles of the new names."""
    changed: float = 0.5
    """Share of episodes on a later version. The rest are on the release itself."""
    on_task: float = 0.5
    """Of the later versions that break something, the share that breaks the task."""
    max_span: int = 3
    """How many releases ahead a later version can be."""

    def sample(self, release: Release, task: Task, rng: Random) -> World:
        """Draw the version a task is asked on.

        A later version is one to ``max_span`` releases ahead, and each of those
        releases breaks and adds as many things as one of the real releases did.
        Most real releases break nothing, so most later versions do not either.
        """
        if rng.random() >= self.changed:
            return unchanged(release)
        span = rng.randint(1, self.max_span)
        breaking = sum(rng.choice(BREAKING_PER_RELEASE) for _ in range(span))
        added = sum(rng.choice(ADDED_PER_RELEASE) for _ in range(span))
        hits = 0
        if breaking and rng.random() < self.on_task:
            hits = min(breaking, 1 if rng.random() < 0.7 else 2)
        return self.world(
            release,
            task,
            rng,
            version=later_version(release.version, span, rng),
            breaking=breaking,
            added=added,
            on_task=hits,
        )

    def world(
        self,
        release: Release,
        task: Task | None,
        rng: Random,
        *,
        version: str,
        breaking: int,
        added: int = 0,
        on_task: int = 0,
    ) -> World:
        """A version with exactly the given number of changes.

        ``on_task`` of the ``breaking`` changes fall on what the reference query
        of ``task`` uses, as far as it uses that many things that can change.
        The others, and all ``added`` fields, stay off the task.
        """
        builder = _Builder(release, rng, self.styles)
        own = task_targets(task, release) if task is not None else _no_targets()
        families = list(self.families)
        weights = [self.families[family] for family in families]

        for _ in range(on_task):
            # A task does not use every kind of thing; take a family it has something for.
            usable = [f for f in families if builder.available(f, getattr(own, FAMILIES[f]))]
            if not usable:
                break
            family = rng.choices(usable, [self.families[f] for f in usable])[0]
            builder.add(family, getattr(own, FAMILIES[family]))

        for _ in range(breaking - len(builder.mutations)):
            # If nothing is left for the family that was drawn, another one takes its place.
            first = rng.choices(families, weights)[0]
            for family in [first, *rng.sample(families, len(families))]:
                pool = getattr(release.candidates, FAMILIES[family])
                if builder.add(family, pool, avoid=getattr(own, FAMILIES[family])):
                    break
        for _ in range(added):
            builder.add("alias_field", release.candidates.fields)
        return mutated(release, builder.mutations, version)


TRAINING = Drift(
    families={
        "rename_field": 0.30,
        "remove_field": 0.25,
        "remove_type": 0.10,
        "rename_input": 0.10,
        "remove_input": 0.10,
        "enum_to_string": 0.15,
    }
)
"""The kinds of change real releases have made, with names in the training styles."""

HELD_OUT = Drift(
    families={
        "rename_argument": 0.25,
        "remove_argument": 0.15,
        "rename_value": 0.20,
        "remove_value": 0.10,
        "rename_field": 0.20,
        "rename_input": 0.10,
    },
    styles=HELD_OUT_STYLES,
)
"""Kinds of change and styles of name that ``TRAINING`` never produces."""

# The simulated test: version sets of increasing disturbance, drawn from ``HELD_OUT``.
# (breaking changes, added fields, breaking changes on the task)
TEST_SETS = {
    "quiet": (0, 20, 0),
    "few": (2, 10, 1),
    "burst": (25, 20, 1),
}


def held_out_world(release: Release, task: Task, name: str, seed: int = 0) -> World:
    """The version a task is asked on in one of the sets of the simulated test."""
    breaking, added, on_task = TEST_SETS[name]
    rng = Random(f"{name}:{seed}:{task.id}")
    version = later_version(release.version, 1 + rng.randrange(3), rng)
    return HELD_OUT.world(
        release, task, rng, version=version, breaking=breaking, added=added, on_task=on_task
    )


def later_version(version: str, span: int, rng: Random) -> str:
    """A version number ``span`` minor releases after ``version``."""
    major, minor = version.split(".")[:2]
    return f"{major}.{int(minor) + span}.{rng.randrange(60)}"


def task_targets(task: Task, release: Release) -> Candidates:
    """The things the reference query of a task uses that a mutation can target."""
    schema, pool = release.schema, release.candidates
    fields, arguments, inputs, values, types, enums = [], [], [], [], [], []
    for coordinate in task.coordinates:
        type_name, _, member = coordinate.partition(".")
        type_ = schema.type_map.get(type_name)
        if not member or type_ is None:
            continue
        if "(" in member:
            name, argument = member.rstrip(":)").split("(")
            arguments.append((type_name, name, argument))
        elif is_input_object_type(type_):
            inputs.append((type_name, member))
        elif is_enum_type(type_):
            values.append((type_name, member))
            enums.append(type_name)
        else:
            fields.append((type_name, member))
            types.append(type_name)

    def known(found: list, allowed: tuple) -> tuple:
        allowed = set(allowed)
        return tuple(sorted({item for item in found if item in allowed}))

    return Candidates(
        fields=known(fields, pool.fields),
        types=known(types, pool.types),
        arguments=known(arguments, pool.arguments),
        inputs=known(inputs, pool.inputs),
        enums=known(enums, pool.enums),
        values=known(values, pool.values),
    )


def task_fields(task: Task) -> frozenset[tuple[str, str]]:
    """The (type, member) pairs among the coordinates of a task."""
    pairs = set()
    for coordinate in task.coordinates:
        if "." in coordinate and "(" not in coordinate:
            type_name, name = coordinate.split(".", 1)
            pairs.add((type_name, name))
    return frozenset(pairs)


def _no_targets() -> Candidates:
    return Candidates((), (), (), (), (), ())


class _Builder:
    """Collects the mutations of one version and keeps them from colliding."""

    def __init__(self, release: Release, rng: Random, styles: Sequence[str]):
        self.release = release
        self.rng = rng
        self.styles = tuple(styles)
        self.mutations: list[Mutation] = []
        self.used: set[tuple] = set()
        """Targets that already have a mutation."""
        self.names: dict[tuple, set[str]] = {}
        """Names given out so far, per place where names must be distinct."""
        self.left: dict[tuple, int] = {}
        """How many members a type still has, so that none ends up empty."""

    def available(self, family: str, pool: Sequence) -> bool:
        return any(self._allowed(family, target) for target in pool)

    def add(self, family: str, pool: Sequence, avoid: Sequence = ()) -> bool:
        """Add one mutation of ``family`` on a target from ``pool``. False if none is left."""
        avoid = set(avoid)
        for _ in range(20):
            if not pool:
                return False
            target = pool[self.rng.randrange(len(pool))]
            if target not in avoid and self._allowed(family, target):
                self.mutations.append(self._make(family, target))
                return True
        remaining = [t for t in pool if t not in avoid and self._allowed(family, t)]
        if not remaining:
            return False
        self.mutations.append(self._make(family, self.rng.choice(remaining)))
        return True

    def _allowed(self, family: str, target) -> bool:
        kind = FAMILIES.get(family, "fields")
        if (kind, target) in self.used:
            return False
        if kind == "values" and ("enums", target[0]) in self.used:
            return False
        if kind == "enums" and any(k == "values" and t[0] == target for k, t in self.used):
            return False
        if family.startswith("remove") and kind in ("fields", "inputs", "values"):
            return self._members(kind, target[0]) > 1
        return True

    def _members(self, kind: str, owner: str) -> int:
        key = (kind, owner)
        if key not in self.left:
            type_ = self.release.schema.type_map[owner]
            self.left[key] = len(type_.values if kind == "values" else type_.fields)
        return self.left[key]

    def _make(self, family: str, target) -> Mutation:
        kind = FAMILIES.get(family, "fields")
        self.used.add((kind, target))
        if family.startswith("remove") and kind in ("fields", "inputs", "values"):
            self.left[(kind, target[0])] = self._members(kind, target[0]) - 1
        if family == "remove_field":
            return Remove(*target)
        if family == "remove_type":
            return RemoveType(target)
        if family == "remove_input":
            return RemoveInputField(*target)
        if family == "remove_argument":
            return RemoveArgument(*target)
        if family == "remove_value":
            return RemoveEnumValue(*target)
        if family == "enum_to_string":
            return EnumToString(target)
        if family == "rename_field":
            return Rename(*target, self._name(target[1], ("fields", target[0])))
        if family == "alias_field":
            return Alias(*target, self._name(target[1], ("fields", target[0])))
        if family == "rename_input":
            return RenameInputField(*target, self._name(target[1], ("inputs", target[0])))
        if family == "rename_argument":
            return RenameArgument(*target, self._name(target[2], ("arguments", *target[:2])))
        if family == "rename_value":
            return RenameEnumValue(*target, self._name(target[1], ("values", target[0])))
        raise ValueError(f"unknown family of change: {family}")

    def _name(self, old: str, place: tuple) -> str:
        """A new name that nothing in the same place has, before or after the changes."""
        if place not in self.names:
            owner = self.release.schema.type_map[place[1]]
            if place[0] == "arguments":
                existing = set(owner.fields[place[2]].args)
            elif place[0] == "values":
                existing = set(owner.values)
            else:
                existing = set(owner.fields)
            self.names[place] = existing
        name = new_name(old, self.rng.choice(self.styles), self.rng, self.names[place])
        self.names[place].add(name)
        return name


__all__ = [
    "HELD_OUT",
    "TEST_SETS",
    "TRAINING",
    "Drift",
    "Release",
    "Remove",
    "Rename",
    "SimulatedApi",
    "World",
    "held_out_world",
    "later_version",
    "mutated",
    "task_fields",
    "task_targets",
    "unchanged",
]
