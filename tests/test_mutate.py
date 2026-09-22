from random import Random

import pytest
from graphql import build_ast_schema, graphql_sync, parse

from restock.schema.diff import ChangeKind, diff_schemas
from restock.schema.mutate import (
    InvalidQuery,
    Remove,
    Rename,
    apply_mutations,
    mutable_fields,
    rename_query_fields,
    rename_response_keys,
    rewrite_query,
    sample_mutations,
)

SDL = """
type Query {
  product(id: ID!): Product
  node(id: ID!): Node
}

type Mutation {
  productDelete(id: ID!): Product
}

interface Node { id: ID! }

type Product implements Node {
  id: ID!
  name: String!
  slug: String
  price: Money
  variants: [Variant!]
}

type Variant implements Node {
  id: ID!
  sku: String
  price: Money
}

type Money { amount: Float!, currency: String! }
type Token { value: String }
"""

DOCUMENT = parse(SDL)
BASE = build_ast_schema(DOCUMENT)

DATA = {
    "product": {
        "id": "p1",
        "name": "Mug",
        "slug": "mug",
        "price": {"amount": 12.5, "currency": "USD"},
        "variants": [{"id": "v1", "sku": "MUG-S", "price": {"amount": 12.5, "currency": "USD"}}],
    }
}

MUTATIONS = [
    Rename("Product", "variants", "variantsData"),
    Rename("Variant", "sku", "skuValue"),
    Rename("Money", "amount", "amountInfo"),
    Remove("Product", "slug"),
]
MUTATED = build_ast_schema(apply_mutations(DOCUMENT, MUTATIONS))


def test_mutable_fields_skip_interface_fields_and_the_mutation_side():
    fields = mutable_fields(BASE)

    assert ("Product", "name") in fields
    assert ("Query", "product") in fields
    assert ("Product", "id") not in fields
    assert not {type_name for type_name, _ in fields} & {"Node", "Mutation", "Token"}


def test_apply_mutations_changes_only_the_named_fields():
    changes = {(c.kind, c.coordinate) for c in diff_schemas(BASE, MUTATED)}

    assert changes == {
        (ChangeKind.FIELD_REMOVED, "Product.variants"),
        (ChangeKind.FIELD_ADDED, "Product.variantsData"),
        (ChangeKind.FIELD_REMOVED, "Variant.sku"),
        (ChangeKind.FIELD_ADDED, "Variant.skuValue"),
        (ChangeKind.FIELD_REMOVED, "Money.amount"),
        (ChangeKind.FIELD_ADDED, "Money.amountInfo"),
        (ChangeKind.FIELD_REMOVED, "Product.slug"),
    }
    assert diff_schemas(BASE, build_ast_schema(DOCUMENT)) == []


@pytest.mark.parametrize(
    "mutation", [Remove("Product", "missing"), Rename("Missing", "name", "title")]
)
def test_apply_mutations_rejects_unknown_targets(mutation):
    with pytest.raises(KeyError, match="[Mm]issing"):
        apply_mutations(DOCUMENT, [mutation])


@pytest.mark.parametrize("seed", range(20))
def test_sampled_mutations_produce_exactly_the_declared_changes(seed):
    mutations = sample_mutations(BASE, Random(seed), renames=3, removals=2)

    mutated = build_ast_schema(apply_mutations(DOCUMENT, mutations))

    expected = set()
    for mutation in mutations:
        expected.add((ChangeKind.FIELD_REMOVED, f"{mutation.type_name}.{mutation.field}"))
        if isinstance(mutation, Rename):
            expected.add((ChangeKind.FIELD_ADDED, f"{mutation.type_name}.{mutation.new_name}"))
    assert {(c.kind, c.coordinate) for c in diff_schemas(BASE, mutated)} == expected
    assert len({(m.type_name, m.field) for m in mutations}) == 5


def test_sample_mutations_never_empties_a_type():
    with pytest.raises(ValueError, match="too few"):
        sample_mutations(BASE, Random(0), removals=len(mutable_fields(BASE)))


def test_rewritten_query_runs_on_the_real_schema_with_the_requested_keys():
    query = """
    query ($id: ID!) {
      product(id: $id) {
        name
        price { amountInfo currency }
        items: variantsData { ...variant }
      }
    }
    fragment variant on Variant { skuValue price { amountInfo } }
    """

    result = graphql_sync(
        BASE, rewrite_query(query, MUTATED, MUTATIONS), DATA, variable_values={"id": "p1"}
    )

    assert result.errors is None
    assert result.data == {
        "product": {
            "name": "Mug",
            "price": {"amountInfo": 12.5, "currency": "USD"},
            "items": [{"skuValue": "MUG-S", "price": {"amountInfo": 12.5}}],
        }
    }


def test_untouched_query_is_unchanged_in_meaning():
    query = "{ product(id: 1) { name price { currency } } }"

    rewritten = rewrite_query(query, MUTATED, MUTATIONS)

    assert parse(rewritten, no_location=True) == parse(query, no_location=True)


@pytest.mark.parametrize(
    "stale_query",
    [
        "{ product(id: 1) { slug } }",
        "{ product(id: 1) { variants { id } } }",
        "{ product(id: 1) { price { amount } } }",
    ],
)
def test_query_using_the_old_schema_is_rejected(stale_query):
    with pytest.raises(InvalidQuery, match="Cannot query field"):
        rewrite_query(stale_query, MUTATED, MUTATIONS)


def test_rename_query_fields_matches_the_mutated_schema():
    from restock.schema.mutate import rename_query_fields

    document = parse(SDL)
    schema = build_ast_schema(document)
    mutations = [Rename("Product", "name", "nameValue")]
    renamed = rename_query_fields('{ product(id: "1") { name } }', schema, mutations)
    assert "nameValue" in renamed
    mutated = build_ast_schema(apply_mutations(document, mutations))
    assert "name" in rewrite_query(renamed, mutated, mutations)


def test_a_response_is_keyed_by_the_new_names_of_the_fields_that_were_selected():
    real = build_ast_schema(parse(SDL))
    mutations = [Rename("Product", "name", "title"), Rename("Money", "amount", "value")]
    query = '{ product(id: "1") { name label: name slug price { amount currency } } }'
    data = {
        "product": {
            "name": "Mug",
            "label": "Mug",
            "slug": "mug",
            "price": {"amount": 8.0, "currency": "USD"},
        }
    }

    assert rename_response_keys(data, query, real, mutations) == {
        "product": {
            "title": "Mug",
            "label": "Mug",
            "slug": "mug",
            "price": {"value": 8.0, "currency": "USD"},
        }
    }
    assert data["product"]["name"] == "Mug"


def test_response_keys_follow_the_type_a_field_is_selected_on():
    real = build_ast_schema(parse(SDL))
    query = '{ product(id: "1") { name variants { sku price { amount } } price { amount } } }'
    data = {
        "product": {
            "name": "Mug",
            "variants": [{"sku": "M-1", "price": {"amount": 9.0}}, {"sku": "M-2", "price": None}],
            "price": {"amount": 8.0},
        }
    }

    renamed = rename_response_keys(data, query, real, [Rename("Variant", "sku", "code")])

    assert renamed["product"]["name"] == "Mug"
    assert renamed["product"]["variants"] == [
        {"code": "M-1", "price": {"amount": 9.0}},
        {"code": "M-2", "price": None},
    ]


def test_response_keys_inside_an_inline_fragment():
    real = build_ast_schema(parse(SDL))
    query = '{ node(id: "1") { id ... on Product { name } } }'
    data = {"node": {"id": "1", "name": "Mug"}}

    renamed = rename_response_keys(data, query, real, [Rename("Product", "name", "title")])

    assert renamed == {"node": {"id": "1", "title": "Mug"}}


def test_a_response_is_left_alone_without_renames():
    real = build_ast_schema(parse(SDL))
    data = {"product": {"name": "Mug"}}

    assert rename_response_keys(data, "{ product { name } }", real, []) is data
    assert (
        rename_response_keys(data, "{ product { name } }", real, [Remove("Product", "slug")])
        is data
    )
    assert (
        rename_response_keys(None, "{ product { name } }", real, [Rename("Product", "name", "t")])
        is None
    )


def test_the_renamed_response_is_what_the_mutated_server_returns():
    document = parse(SDL)
    real = build_ast_schema(document)
    mutations = [Rename("Product", "name", "title"), Rename("Money", "amount", "value")]
    mutated = build_ast_schema(apply_mutations(document, mutations))
    root = {"product": {"name": "Mug", "title": "Mug", "price": {"amount": 8.0, "value": 8.0}}}
    query = '{ product(id: "1") { name price { amount } } }'

    on_real = graphql_sync(real, query, root_value=root).data
    on_mutated = graphql_sync(mutated, rename_query_fields(query, real, mutations), root_value=root)

    assert on_mutated.errors is None
    assert rename_response_keys(on_real, query, real, mutations) == on_mutated.data
