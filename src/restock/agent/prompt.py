"""Prompts for the GraphQL-writing baselines."""

from typing import Any

from restock.tasks.teacher import parse_query

SYSTEM = (
    "You write one GraphQL query that answers a request about a Saleor store. "
    "The query is executed against the Saleor API; you do not invent data."
)

QUERY_INSTRUCTIONS = """\
The query
- is a single read-only operation that starts with { and ends with }, without a name, \
variables, fragment definitions or directives;
- uses only fields, arguments and enum values that the schema you were given allows;
- passes `first` (20 at most) to every connection it reads;
- selects the fields the request asks for and no others.

Answer with the query and nothing else."""

MEMORISED = """\
{signal}

Request: {question}

Write the GraphQL query that answers the request from what you know of the Saleor API.
{instructions}"""

ALWAYS_READ = """\
{signal}

Saleor schema (query side):

```graphql
{schema}
```

Request: {question}

Write the GraphQL query that answers the request. The schema block is the only
API that exists for this request: every type, field and argument name must appear
in it exactly as written. Do not reuse names from memory that are absent above.
{instructions}"""

AGENT = """\
API version: {version}
{knowledge}
Request: {question}

Write the GraphQL query that answers the request. Where you are sure of the API, write it
from memory. Where you are not, use the tools first: `search_fields` finds fields by name,
`read_type` shows the definition of a type, and `check` says whether a query is valid on
this version. Every call costs, so make one only when it can change your answer.

The query
- is a single read-only operation that starts with {{ and ends with }}, without a name, \
variables, fragment definitions or directives;
- uses only fields, arguments and enum values that this version of the API has;
- passes `first` (20 at most) to every connection it reads;
- selects the fields the request asks for and no others.

Answer with the query and nothing else. If this version of the API does not offer what the
request asks for, answer with the single word UNAVAILABLE."""

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check",
            "description": (
                "Say whether a GraphQL query is valid on this version of the API, without "
                "running it. Gives Valid. or the errors, which name what is wrong."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The query to validate."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_type",
            "description": (
                "Show the definition of one type of the API on this version: "
                "its fields with their arguments and types."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the type, for example Product.",
                    }
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_fields",
            "description": (
                "Find fields of the API whose type or field name contains a text. "
                "Gives up to 40 matches, one per line, as Type.field: ReturnType."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Part of a name, for example checkout.",
                    }
                },
                "required": ["text"],
            },
        },
    },
]
"""The tools of an episode, as a chat template or an OpenAI-compatible server takes them.

The training environment exposes the same three tools as methods, and their
docstrings have to give exactly these descriptions: the model should see one
prompt in training and in evaluation. For the same reason they are listed in
alphabetical order, which is the order the trainer finds the methods in.
"""


def agent_prompt(*, version: str, trained_on: str | None, question: str) -> str:
    """The request as an episode opens: the version, what the model knows, what is asked."""
    knowledge = f"What you know of the API is from version {trained_on}.\n" if trained_on else ""
    return AGENT.format(version=version, knowledge=knowledge, question=question)


def memorised_prompt(*, signal: str, question: str) -> str:
    return MEMORISED.format(signal=signal, question=question, instructions=QUERY_INSTRUCTIONS)


def always_read_prompt(*, signal: str, schema: str, question: str) -> str:
    return ALWAYS_READ.format(
        signal=signal, schema=schema, question=question, instructions=QUERY_INSTRUCTIONS
    )


__all__ = [
    "SYSTEM",
    "TOOL_SPECS",
    "agent_prompt",
    "always_read_prompt",
    "memorised_prompt",
    "parse_query",
]
