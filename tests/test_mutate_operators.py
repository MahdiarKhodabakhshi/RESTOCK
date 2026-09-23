"""Every kind of change a simulated version can make, and queries in both directions."""

import pytest
from graphql import build_ast_schema, graphql_sync, parse, print_schema, validate

from restock.schema.mutate import (
    Alias,
    EnumToString,
    InvalidQuery,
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
from restock.tasks.check import normalise

SDL = """
type Query {
  products(
    first: Int, filter: ProductFilter, sortBy: ProductOrder, channel: String
  ): ProductConnection
  product(id: ID, slug: String): Product
  downloads(first: Int): DownloadConnection
  shop: Shop!
  search(text: String!): [Result!]!
}

type ProductConnection { edges: [ProductEdge!]!, totalCount: Int }
type ProductEdge { node: Product!, cursor: String! }
type DownloadConnection { edges: [DownloadEdge!]!, totalCount: Int }
type DownloadEdge { node: Download!, cursor: String! }

interface Node { id: ID! }

type Product implements Node {
  id: ID!
  name: String!
  slug: String!
  kind: ProductKind!
  download: Download
  price(currency: Currency = USD): Float
  thumbnail(size: Int, format: ImageFormat): String
}

type Download implements Node { id: ID!, url: String!, product: Product }
type Shop { name: String!, featured: Download, currencies: [Currency!]! }
union Result = Product | Download

input ProductFilter { search: String, kind: ProductKind, kinds: [ProductKind!], price: PriceRange }
input PriceRange { gte: Float, lte: Float }
input ProductOrder { field: ProductOrderField!, direction: Direction! }

enum ProductOrderField { NAME PRICE }
enum Direction { ASC DESC }
enum ProductKind { PHYSICAL DIGITAL }
enum Currency { USD PLN }
enum ImageFormat { ORIGINAL WEBP }
"""

DOCUMENT = parse(SDL)
REAL = build_ast_schema(DOCUMENT)

TEE = {
    "id": "P1",
    "name": "Alpine Tee",
    "slug": "alpine-tee",
    "kind": "PHYSICAL",
    "download": {"id": "D1", "url": "https://files.test/tee.zip", "product": None},
    "price": 19.5,
    "thumbnail": "https://img.test/tee.webp",
}
ROOT = {
    "products": {"edges": [{"node": TEE, "cursor": "c0"}], "totalCount": 1},
    "product": TEE,
    "downloads": {"edges": [{"node": TEE["download"], "cursor": "c0"}], "totalCount": 1},
    "shop": {"name": "Sample shop", "featured": TEE["download"], "currencies": ["USD", "PLN"]},
    "search": [],
}


def world(*mutations):
    return build_ast_schema(apply_mutations(DOCUMENT, mutations))


def fields(schema, type_name: str) -> list[str]:
    return list(schema.type_map[type_name].fields)


def run(query: str):
    """Execute a query on the real schema; arguments do not change the canned data."""
    result = graphql_sync(REAL, query, root_value=ROOT)
    assert result.errors is None, result.errors
    return result.data


# -- what can change ---------------------------------------------------------------------


def test_candidates_list_what_each_kind_of_change_can_target():
    found = candidates(REAL)

    assert ("Product", "name") in found.fields
    assert ("Query", "products") in found.fields
    # Declared by the interface, so it cannot change on one type alone.
    assert ("Product", "id") not in found.fields
    # How a list is paged is the same in every release.
    assert ("ProductConnection", "totalCount") in found.fields
    assert ("ProductConnection", "edges") not in found.fields
    assert ("ProductEdge", "node") not in found.fields

    assert ("Query", "products", "filter") in found.arguments
    assert ("Product", "price", "currency") in found.arguments
    # Renaming how every list is paged would change the whole API at once.
    assert not [a for a in found.arguments if a[2] in ("first", "last", "after", "before")]

    assert ("ProductFilter", "kinds") in found.inputs
    assert ("PriceRange", "gte") in found.inputs


def test_only_enums_that_go_into_a_query_can_lose_or_rename_a_value():
    found = candidates(REAL)
    enums = {enum for enum, _ in found.values}

    assert enums == {"ProductOrderField", "Direction", "ImageFormat"}
    # ProductKind comes back in responses, and the store still holds the old values.
    assert "ProductKind" not in enums
    # A value of Currency is the default of an argument.
    assert "Currency" not in enums
    assert set(found.enums) == {
        "ProductOrderField",
        "Direction",
        "ImageFormat",
        "ProductKind",
        "Currency",
    }


def test_removable_types_leave_out_roots_and_list_wrappers():
    assert set(candidates(REAL).types) == {"Product", "Download", "Shop"}


# -- the mutated schema ------------------------------------------------------------------


def test_an_alias_adds_a_second_name_and_keeps_the_first():
    schema = world(Alias("Product", "name", "title"))

    assert fields(schema, "Product")[:3] == ["id", "name", "title"]
    assert str(schema.type_map["Product"].fields["title"].type) == "String!"


def test_an_argument_can_be_renamed_or_removed():
    schema = world(
        RenameArgument("Query", "products", "filter", "where"),
        RemoveArgument("Query", "products", "channel"),
        RenameArgument("Product", "thumbnail", "size", "width"),
    )

    assert list(schema.query_type.fields["products"].args) == ["first", "where", "sortBy"]
    assert list(schema.type_map["Product"].fields["thumbnail"].args) == ["width", "format"]
    assert list(REAL.query_type.fields["products"].args) == [
        "first",
        "filter",
        "sortBy",
        "channel",
    ]


def test_an_input_field_can_be_renamed_or_removed():
    schema = world(
        RenameInputField("ProductFilter", "search", "text"),
        RemoveInputField("PriceRange", "lte"),
    )

    assert fields(schema, "ProductFilter") == ["text", "kind", "kinds", "price"]
    assert fields(schema, "PriceRange") == ["gte"]


def test_an_enum_value_can_be_renamed_or_removed():
    schema = world(
        RenameEnumValue("ProductOrderField", "NAME", "TITLE"),
        RemoveEnumValue("Direction", "DESC"),
    )

    assert list(schema.type_map["ProductOrderField"].values) == ["TITLE", "PRICE"]
    assert list(schema.type_map["Direction"].values) == ["ASC"]


def test_an_enum_that_becomes_a_string_is_replaced_everywhere():
    schema = world(EnumToString("ProductKind"), EnumToString("Currency"))

    assert "ProductKind" not in schema.type_map
    assert str(schema.type_map["Product"].fields["kind"].type) == "String!"
    assert str(schema.type_map["ProductFilter"].fields["kind"].type) == "String"
    assert str(schema.type_map["ProductFilter"].fields["kinds"].type) == "[String!]"
    assert str(schema.type_map["Shop"].fields["currencies"].type) == "[String!]!"
    # The default was an enum value and has to be a string now.
    price = schema.type_map["Product"].fields["price"]
    assert str(price.args["currency"].type) == "String"
    assert 'price(currency: String = "USD")' in print_schema(schema)


def test_removing_a_type_removes_what_cannot_exist_without_it():
    schema = world(RemoveType("Download"))

    for gone in ("Download", "DownloadEdge", "DownloadConnection"):
        assert gone not in schema.type_map
    assert "downloads" not in schema.query_type.fields
    assert "download" not in schema.type_map["Product"].fields
    assert fields(schema, "Shop") == ["name", "currencies"]
    assert [member.name for member in schema.type_map["Result"].types] == ["Product"]
    assert "Product" in schema.type_map and "ProductConnection" in schema.type_map


def test_changes_of_every_kind_combine_into_a_valid_schema():
    schema = world(
        Rename("Product", "name", "title"),
        Remove("Product", "slug"),
        Alias("Shop", "name", "label"),
        RemoveType("Download"),
        RenameArgument("Query", "products", "filter", "where"),
        RenameInputField("ProductFilter", "search", "text"),
        RenameEnumValue("Direction", "ASC", "UP"),
        EnumToString("ProductKind"),
    )

    # Building with validation on: nothing refers to something that is gone.
    assert fields(schema, "Product") == ["id", "title", "kind", "price", "thumbnail"]
    assert (
        validate(schema, parse('{ shop { label } products(where: { text: "x" }) { totalCount } }'))
        == []
    )


@pytest.mark.parametrize(
    "mutation",
    [
        Rename("Product", "missing", "x"),
        Alias("Missing", "name", "x"),
        RenameArgument("Query", "products", "missing", "x"),
        RemoveArgument("Query", "missing", "filter"),
        RenameInputField("ProductFilter", "missing", "x"),
        RemoveInputField("Missing", "search"),
        RenameEnumValue("Direction", "SIDEWAYS", "X"),
        RemoveEnumValue("Missing", "ASC"),
        EnumToString("Missing"),
        RemoveType("Missing"),
    ],
)
def test_a_mutation_has_to_name_something_that_exists(mutation):
    with pytest.raises(KeyError, match="nothing to change"):
        apply_mutations(DOCUMENT, [mutation])


# -- queries in both directions ----------------------------------------------------------

REFERENCE = """
{
  products(
    first: 5
    filter: { search: "tee", kinds: [PHYSICAL, DIGITAL], price: { gte: 5.0 } }
    sortBy: { field: NAME, direction: ASC }
  ) {
    edges { node { name kind price(currency: PLN) thumbnail(size: 64, format: WEBP) } }
  }
}
"""

CASES = [
    ([Rename("Product", "name", "title")], "node { title kind", None),
    ([RenameArgument("Query", "products", "filter", "where")], "where: { search:", None),
    ([RenameArgument("Product", "thumbnail", "format", "encoding")], "encoding: WEBP", None),
    ([RenameInputField("ProductFilter", "search", "text")], 'filter: { text: "tee"', None),
    ([RenameInputField("PriceRange", "gte", "atLeast")], "price: { atLeast: 5.0 }", None),
    ([RenameEnumValue("ProductOrderField", "NAME", "TITLE")], "field: TITLE", None),
    ([RenameEnumValue("ImageFormat", "WEBP", "WEB_P")], "format: WEB_P", None),
    ([EnumToString("ProductKind")], 'kinds: ["PHYSICAL", "DIGITAL"]', None),
    ([EnumToString("Currency")], 'price(currency: "PLN")', None),
    ([EnumToString("Direction")], 'direction: "ASC"', None),
    ([Alias("Product", "name", "title")], None, None),
    ([Remove("Product", "slug")], None, None),
    ([Remove("Product", "kind")], None, "Cannot query field 'kind' on type 'Product'."),
    ([RemoveArgument("Query", "products", "sortBy")], None, "Unknown argument 'sortBy'"),
    ([RemoveInputField("ProductFilter", "kinds")], None, "unknown field 'kinds'"),
    (
        [RemoveEnumValue("Direction", "ASC")],
        None,
        "Value 'ASC' does not exist in 'Direction' enum.",
    ),
    ([RemoveType("Product")], None, "Cannot query field 'products' on type 'Query'."),
]


@pytest.mark.parametrize(("mutations", "expected", "error"), CASES)
def test_the_reference_query_in_the_names_of_a_version(mutations, expected, error):
    schema = world(*mutations)
    translated = rename_query_fields(REFERENCE, REAL, mutations)
    flat = " ".join(translated.split())
    problems = [problem.message for problem in validate(schema, parse(translated))]

    if error is not None:
        # What a version removed cannot be translated; the query stays invalid there.
        assert any(error in problem for problem in problems), problems
        return
    assert problems == []
    if expected is None:
        assert normalise(translated) == normalise(REFERENCE)
    else:
        assert expected in flat


@pytest.mark.parametrize(("mutations", "expected", "error"), CASES)
def test_a_query_written_for_a_version_runs_on_the_real_server(mutations, expected, error):
    if error is not None:
        return
    schema = world(*mutations)
    for_version = rename_query_fields(REFERENCE, REAL, mutations)

    for_server = rewrite_query(for_version, schema, mutations, REAL)

    assert validate(REAL, parse(for_server)) == []
    answer = rename_response_keys(run(REFERENCE), REFERENCE, REAL, mutations)
    assert run(for_server) == answer


def test_the_old_way_of_writing_it_is_rejected_by_the_version():
    for mutations, expected, error in CASES:
        if expected is None or error is not None:
            continue
        with pytest.raises(InvalidQuery):
            rewrite_query(REFERENCE, world(*mutations), mutations, REAL)


def test_an_alias_answers_like_the_field_it_names():
    mutations = [Alias("Product", "name", "title")]
    schema = world(*mutations)

    for_server = rewrite_query('{ product(slug: "alpine-tee") { title name } }', schema, mutations)

    assert run(for_server) == {"product": {"title": "Alpine Tee", "name": "Alpine Tee"}}


def test_a_renamed_argument_of_a_renamed_field():
    mutations = [
        Rename("Query", "products", "catalogue"),
        RenameArgument("Query", "products", "filter", "where"),
    ]
    schema = world(*mutations)
    query = '{ catalogue(first: 2, where: { search: "tee" }) { totalCount } }'

    for_server = rewrite_query(query, schema, mutations)

    assert " ".join(for_server.split()) == (
        '{ catalogue: products(first: 2, filter: { search: "tee" }) { totalCount } }'
    )
    assert run(for_server) == {"catalogue": {"totalCount": 1}}
    translated = rename_query_fields(
        '{ products(first: 2, filter: { search: "tee" }) { totalCount } }', REAL, mutations
    )
    assert normalise(translated) == normalise(query)


def test_undoing_a_string_for_an_enum_needs_the_real_schema():
    mutations = [EnumToString("ProductKind")]
    query = '{ products(filter: { kind: "DIGITAL" }) { totalCount } }'

    with pytest.raises(ValueError, match="real schema"):
        rewrite_query(query, world(*mutations), mutations)

    for_server = rewrite_query(query, world(*mutations), mutations, REAL)
    assert "kind: DIGITAL" in for_server


def test_only_the_places_of_the_dropped_enum_turn_strings_into_enum_values():
    mutations = [EnumToString("ProductKind")]
    query = (
        '{ products(channel: "PHYSICAL", filter: { search: "DIGITAL", kind: "DIGITAL" }) '
        "{ totalCount } }"
    )

    for_server = " ".join(rewrite_query(query, world(*mutations), mutations, REAL).split())

    assert 'channel: "PHYSICAL"' in for_server
    assert 'search: "DIGITAL", kind: DIGITAL' in for_server
