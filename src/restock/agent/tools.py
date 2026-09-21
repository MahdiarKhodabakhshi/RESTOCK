"""Schema tools with cumulative token accounting.

An episode starts with a ``SchemaTools`` bound to the schema the agent may see
(real or mutated). ``read_type``, ``search_fields`` and ``check`` return text
and add its token count to ``read_tokens``. The version signal lives on the
same object so baselines share one handle, but reading it does not charge the
budget.
"""

from dataclasses import dataclass, field

from graphql import (
    GraphQLError,
    GraphQLNamedType,
    GraphQLSchema,
    is_specified_scalar_type,
    parse,
    validate,
)

from restock.agent.render import render_type
from restock.agent.signal import VersionSignal
from restock.agent.tokens import TokenCounter, count_tokens
from restock.schema.diff import reachable_types

VALID = "Valid."
NO_CALLS_LEFT = "No tool calls left. Answer now."


@dataclass(frozen=True)
class ToolResult:
    """Text a tool returned and how many tokens it cost."""

    text: str
    tokens: int


@dataclass(frozen=True)
class ToolCall:
    """One use of a tool during an episode."""

    tool: str
    argument: str
    tokens: int


@dataclass
class SchemaTools:
    """Look up types and search fields on one schema, counting every read."""

    schema: GraphQLSchema
    signal: VersionSignal
    count_tokens: TokenCounter = field(default=count_tokens, repr=False)
    max_calls: int | None = None
    """Calls after which the tools refuse, or ``None`` for no limit."""
    calls: list[ToolCall] = field(default_factory=list, init=False, repr=False)
    """Every charged call of this episode, in order."""
    _read_tokens: int = field(default=0, init=False, repr=False)
    _query_side: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._query_side = reachable_types(self.schema, self.schema.query_type)

    @property
    def read_tokens(self) -> int:
        return self._read_tokens

    def version_signal(self) -> str:
        """Prompt text for the API version. Not counted as a schema read."""
        return self.signal.text()

    def read_type(self, name: str) -> ToolResult:
        """Return the compact SDL for a named type and charge its tokens."""
        if self._spent():
            return self._charge(NO_CALLS_LEFT, "read_type", name)
        type_ = self._named(name)
        if type_ is None:
            return self._charge(f"Type not found: {name}", "read_type", name)
        return self._charge(render_type(type_), "read_type", name)

    def search_fields(self, query: str, *, limit: int = 40) -> ToolResult:
        """Find query-side fields whose type or field name contains ``query``.

        Matches are listed as ``Type.field: ReturnType`` lines. An empty query
        returns nothing so callers cannot dump the whole schema by accident.
        """
        needle = query.strip()
        if self._spent():
            return self._charge(NO_CALLS_LEFT, "search_fields", needle)
        if not needle:
            return self._charge("No matches.", "search_fields", query)
        needle_lower = needle.lower()
        root_hits: list[str] = []
        other_hits: list[str] = []
        query_name = self.schema.query_type.name if self.schema.query_type else "Query"
        for type_name in sorted(self._query_side):
            type_ = self.schema.type_map[type_name]
            fields = getattr(type_, "fields", None)
            if not fields:
                continue
            for field_name, gql_field in fields.items():
                if needle_lower not in type_name.lower() and needle_lower not in field_name.lower():
                    continue
                line = f"{type_name}.{field_name}: {gql_field.type}"
                if type_name == query_name:
                    root_hits.append(line)
                else:
                    other_hits.append(line)
        hits = (root_hits + other_hits)[:limit]
        if not hits:
            return self._charge(f"No fields matching {needle!r}.", "search_fields", needle)
        return self._charge("\n".join(hits), "search_fields", needle)

    def check(self, query: str) -> ToolResult:
        """Say whether ``query`` is valid on this schema, and why not if it is not.

        Nothing is executed. The messages are those of the GraphQL validation
        rules, which name the field or argument at fault and often the nearest
        existing name.
        """
        if self._spent():
            return self._charge(NO_CALLS_LEFT, "check", query)
        try:
            errors = validate(self.schema, parse(query))
        except GraphQLError as error:
            return self._charge(error.message, "check", query)
        verdict = "\n".join(error.message for error in errors) or VALID
        return self._charge(verdict, "check", query)

    def read_query_side(self) -> ToolResult:
        """Return compact SDL for every type reachable from ``Query``.

        Used by the always-read baseline: the whole query side is charged up
        front so the model does not choose what to look up.
        """
        parts = []
        for name in sorted(self._query_side):
            type_ = self._named(name)
            if type_ is not None:
                parts.append(render_type(type_))
        if not parts:
            return self._charge("No query-side types.", "read_query_side")
        return self._charge("\n\n".join(parts), "read_query_side")

    def _named(self, name: str) -> GraphQLNamedType | None:
        type_ = self.schema.type_map.get(name)
        if type_ is None or name.startswith("__") or is_specified_scalar_type(type_):
            return None
        return type_

    def observe(self, text: str) -> ToolResult:
        """Charge arbitrary tool text (errors, unknown tools)."""
        return self._charge(text, "observe")

    def _spent(self) -> bool:
        return self.max_calls is not None and len(self.calls) >= self.max_calls

    def _charge(self, text: str, tool: str, argument: str = "") -> ToolResult:
        tokens = self.count_tokens(text)
        self._read_tokens += tokens
        self.calls.append(ToolCall(tool, argument, tokens))
        return ToolResult(text=text, tokens=tokens)
