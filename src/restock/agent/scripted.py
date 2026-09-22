"""Policies that follow a script instead of a model.

They place a learned policy between a floor and a ceiling, and they exercise
the tools, the simulated API and the scoring without a GPU.
"""

from collections.abc import Callable

from graphql import GraphQLError, parse

from restock.agent.episode import UNAVAILABLE
from restock.agent.model import Session, Student
from restock.agent.tools import SchemaTools
from restock.tasks.coordinates import used_coordinates


class Oracle:
    """Reads exactly the types the reference query uses, then gives the reference query.

    No model can read less and still have seen everything it needs, so the
    tokens this policy is charged are the floor for a policy that always reads,
    and its accuracy shows how much of the references the environment itself
    reproduces.
    """

    name = "oracle"

    def __init__(self, gold: Callable[[str], str | None]):
        self.gold = gold
        """Maps a request to its reference query in the world of the episode, or ``None``
        when that world does not offer the data."""

    def answer(self, student: Student | Session, tools: SchemaTools, question: str) -> str | None:
        query = self.gold(question)
        if query is None:
            return UNAVAILABLE
        for name in needed_types(tools, query):
            tools.read_type(name)
        return query


def needed_types(tools: SchemaTools, query: str) -> list[str]:
    """Names of the types a query relies on, the root type left out.

    The root type lists every entry point of the API and is several times
    larger than any other type; a reader finds the one field it needs there by
    searching.
    """
    try:
        coordinates = used_coordinates(tools.schema, parse(query))
    except GraphQLError:
        return []
    root = tools.schema.query_type.name if tools.schema.query_type else "Query"
    names = {coordinate.split(".", 1)[0] for coordinate in coordinates}
    return sorted(name for name in names - {root} if name in tools.schema.type_map)
