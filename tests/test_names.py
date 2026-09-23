from random import Random

import pytest

from restock.schema.names import HELD_OUT_STYLES, TRAIN_STYLES, join, new_name, split


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("name", ["name"]),
        ("quantityAvailable", ["quantity", "available"]),
        ("seoTitle", ["seo", "title"]),
        ("isShippingRequired", ["is", "shipping", "required"]),
        ("URLValidDays", ["url", "valid", "days"]),
        ("address2", ["address", "2"]),
        ("CREATED_AT", ["created", "at"]),
        ("ASC", ["asc"]),
    ],
)
def test_split_and_join_keep_the_case_of_a_name(name, words):
    assert split(name) == words
    if name != "URLValidDays":
        assert join(words, upper=name.isupper()) == name


@pytest.mark.parametrize("style", [*TRAIN_STYLES, *HELD_OUT_STYLES])
@pytest.mark.parametrize("name", ["name", "quantityAvailable", "PRODUCT_CREATED", "ASC"])
def test_a_new_name_differs_and_keeps_the_case(style, name):
    for seed in range(20):
        result = new_name(name, style, Random(seed))

        assert result != name
        assert result.isupper() == name.isupper()
        assert result.replace("_", "").isalnum()
        if not name.isupper():
            assert result[0].islower() and "_" not in result


def test_styles_give_names_of_their_kind():
    rng = Random(0)
    assert new_name("mount", "suffix", rng) in {
        "mountValue", "mountInfo", "mountData", "mountDetails",
        "mountEntry", "mountItem", "mountField", "mountRecord",
    }  # fmt: skip
    assert new_name("mount", "prefix", rng) in {
        "currentMount", "primaryMount", "mainMount", "baseMount", "fullMount", "rawMount",
    }  # fmt: skip
    assert new_name("productName", "synonym", rng) in {
        "articleName", "goodName", "productTitle", "productLabel",
    }  # fmt: skip
    assert new_name("quantityAvailable", "reorder", rng) == "availableQuantity"
    assert new_name("mount", "reorder", rng) in {"mountRef", "mountSpec", "mountText", "mountKind"}
    assert new_name("mount", "generation", rng) in {"mountV2", "mountNext", "mountNew"}
    assert new_name("CREATED_AT", "reorder", rng) == "AT_CREATED"
    assert new_name("PRICE", "synonym", rng) in {"COST", "RATE"}


def test_a_new_name_is_a_valid_graphql_name():
    # Moving the number to the front would not give a name.
    for seed in range(20):
        result = new_name("streetAddress1", "reorder", Random(seed))
        assert result[0].isalpha()
        assert result in {"address1Street", "streetAddress1Ref", "streetAddress1Spec",
                          "streetAddress1Text", "streetAddress1Kind"}  # fmt: skip


def test_a_name_without_a_known_word_gets_a_suffix_in_the_synonym_style():
    assert new_name("sku", "synonym", Random(0)).startswith("sku")


def test_taken_names_are_avoided():
    taken = {"mountV2", "mountNext"}
    assert new_name("mount", "generation", Random(0), taken) == "mountNew"
    taken.add("mountNew")
    assert new_name("mount", "generation", Random(0), taken) == "mountAlt"
    taken.add("mountAlt")
    assert new_name("mount", "generation", Random(0), taken) == "mountAlt2"


def test_the_training_styles_never_give_a_name_of_the_held_out_styles():
    names = ["name", "mount", "target", "quantityAvailable", "isActive", "createdAt"]
    trained = {
        new_name(name, style, Random(seed))
        for name in names
        for style in TRAIN_STYLES
        for seed in range(60)
    }
    held_out = {
        new_name(name, style, Random(seed))
        for name in names
        for style in HELD_OUT_STYLES
        for seed in range(60)
    }
    assert not trained & held_out


def test_a_new_name_depends_only_on_the_seed():
    assert new_name("createdAt", "synonym", Random(5)) == new_name(
        "createdAt", "synonym", Random(5)
    )


def test_an_unknown_style_is_an_error():
    with pytest.raises(ValueError, match="unknown name style"):
        new_name("name", "leetspeak", Random(0))
