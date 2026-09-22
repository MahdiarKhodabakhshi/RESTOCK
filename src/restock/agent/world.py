"""The API as one episode sees it.

A world is a schema, a version label and the store behind them. On a real
release the schema is the served one and queries go to the store as they are.
In a simulated version some fields are renamed or removed: the tools show the
changed schema, and a query written for it is translated back before the store
runs it. Either way an episode uses the same tools, the same way of running an
answer and the same scoring.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from random import Random

from graphql import DocumentNode, GraphQLError, GraphQLSchema, build_ast_schema, parse

from restock.agent.episode import Reference
from restock.saleor.client import Result, SaleorClient
from restock.schema.mutate import (
    InvalidQuery,
    Mutation,
    Remove,
    Rename,
    apply_mutations,
    mutable_fields,
    rename_query_fields,
    rename_response_keys,
    rewrite_query,
    sample_mutations,
)
from restock.tasks.task import Task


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
    def mutable(self) -> frozenset[tuple[str, str]]:
        """The (type, field) pairs a simulated version may change."""
        return frozenset(mutable_fields(self.schema))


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

    def api(self, client: SaleorClient) -> "SaleorClient | SimulatedApi":
        """The store, speaking this world's version of the API."""
        return SimulatedApi(client, self) if self.mutations else client

    def touch(self, task: Task) -> str | None:
        """What this world does to the fields of a task: ``removed``, ``changed`` or nothing."""
        used = task_fields(task)
        hit = [
            mutation for mutation in self.mutations if (mutation.type_name, mutation.field) in used
        ]
        if any(isinstance(mutation, Remove) for mutation in hit):
            return "removed"
        return "changed" if hit else None

    def reference(self, task: Task, reference: Reference) -> Reference:
        """The reference of a task in this world, given its reference on the release.

        A renamed field answers under its new name, so the reference answer is
        keyed the way this world's server would key it. Where a field the task
        needs is gone, saying so becomes a correct answer.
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

    def gold(self, task: Task) -> str | None:
        """The reference query in this world's names, or ``None`` if a field it needs is gone."""
        if self.touch(task) == "removed":
            return None
        return rename_query_fields(task.query, self.release.schema, self.mutations)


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
        try:
            real = rewrite_query(query, self.world.schema, self.world.mutations)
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


def sample_world(
    release: Release,
    rng: Random,
    *,
    version: str,
    renames: int = 0,
    removals: int = 0,
    task: Task | None = None,
    renames_on_task: int = 0,
    removals_on_task: int = 0,
) -> World:
    """Draw a simulated version.

    ``renames`` and ``removals`` fall anywhere on the query side. The
    ``on_task`` counts fall on fields the reference query of ``task`` uses, as
    far as it has that many fields that can change.
    """
    mutations: list[Mutation] = []
    if task is not None and (renames_on_task or removals_on_task):
        own = sorted(task_fields(task) & release.mutable)
        rng.shuffle(own)
        picked = own[: renames_on_task + removals_on_task]
        if picked:
            mutations += sample_mutations(
                release.schema,
                rng,
                renames=min(renames_on_task, len(picked)),
                removals=max(0, len(picked) - renames_on_task),
                among=picked,
            )
    taken = {(mutation.type_name, mutation.field) for mutation in mutations}
    if renames or removals:
        # Changes elsewhere stay off the task's fields, so that the counts above are exact.
        free = sorted(release.mutable - taken - (task_fields(task) if task else frozenset()))
        mutations += sample_mutations(
            release.schema, rng, renames=renames, removals=removals, among=free
        )
    return mutated(release, mutations, version)


def task_fields(task: Task) -> frozenset[tuple[str, str]]:
    """The (type, field) pairs among the coordinates of a task."""
    pairs = set()
    for coordinate in task.coordinates:
        if "." in coordinate and "(" not in coordinate:
            type_name, name = coordinate.split(".", 1)
            pairs.add((type_name, name))
    return frozenset(pairs)


__all__ = [
    "Release",
    "Remove",
    "Rename",
    "SimulatedApi",
    "World",
    "mutated",
    "sample_world",
    "task_fields",
    "unchanged",
]
