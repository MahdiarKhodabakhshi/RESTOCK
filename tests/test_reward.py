import pytest

from restock.reward import (
    Match,
    RewardConfig,
    cost,
    grade,
    informative,
    leaf_values,
    results_match,
    reward,
    values_match,
)

CONFIG = RewardConfig(read_budget=1000, cost_weight=0.4)


def test_correct_answer_from_memory_gets_full_reward():
    assert reward(True, 0, CONFIG) == 1.0


def test_reading_discounts_a_correct_answer_up_to_the_budget():
    assert reward(True, 500, CONFIG) == pytest.approx(0.8)
    assert reward(True, 1000, CONFIG) == pytest.approx(0.6)
    assert reward(True, 50_000, CONFIG) == pytest.approx(0.6)


@pytest.mark.parametrize("read_tokens", [0, 500, 50_000])
def test_wrong_answer_scores_zero_whatever_was_read(read_tokens):
    assert reward(False, read_tokens, CONFIG) == 0.0


def test_correct_after_reading_beats_wrong_from_memory():
    assert reward(True, 50_000, CONFIG) > reward(False, 0, CONFIG)


def test_cost_adds_a_fee_for_every_tool_call():
    assert cost(300, 0, CONFIG) == 300
    assert cost(300, 4, CONFIG) == 380
    assert cost(0, 2, RewardConfig(call_tokens=0)) == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"read_budget": 0}, {"cost_weight": 1.0}, {"cost_weight": -0.1}, {"call_tokens": -1}],
)
def test_config_rejects_values_that_break_the_ordering(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)


def test_results_match_ignores_list_and_key_order():
    expected = {"products": [{"name": "Mug", "price": 12.0}, {"name": "Cap", "price": 8.5}]}
    actual = {"products": [{"price": 8.5, "name": "Cap"}, {"price": 12, "name": "Mug"}]}

    assert results_match(expected, actual)
    assert not results_match(expected, actual, ordered=True)


def test_results_match_keeps_duplicates_and_nulls_distinct():
    assert not results_match({"tags": ["a", "a", "b"]}, {"tags": ["a", "b", "b"]})
    assert not results_match({"product": None}, {"product": {}})
    assert not results_match({"count": 1}, {"count": "1"})
    assert not results_match({"count": 1}, {"count": True})


def test_results_match_requires_the_same_keys():
    assert not results_match({"product": {"name": "Mug"}}, {"product": {"title": "Mug"}})
    assert not results_match({"product": {"name": "Mug"}}, {"product": {"name": "Mug", "id": 1}})


RECORD = {"appExtension": {"label": "Sync stock", "mount": "PRODUCT_OVERVIEW_MORE_ACTIONS"}}


def test_grade_is_exact_for_the_same_response():
    assert grade(RECORD, {"appExtension": dict(reversed(RECORD["appExtension"].items()))}) is (
        Match.EXACT
    )


def test_grade_accepts_the_same_values_under_other_keys():
    renamed = {
        "appExtension": {"label": "Sync stock", "mountName": "PRODUCT_OVERVIEW_MORE_ACTIONS"}
    }
    aliased = {"extension": {"title": "Sync stock", "where": "PRODUCT_OVERVIEW_MORE_ACTIONS"}}

    assert grade(RECORD, renamed) is Match.VALUES
    assert grade(RECORD, aliased) is Match.VALUES


def test_grade_rejects_other_values_and_other_selections():
    other = {"appExtension": {"label": "Sync stock", "mount": "NAVIGATION_CATALOG"}}
    more = {"appExtension": {**RECORD["appExtension"], "id": "QXBw"}}
    less = {"appExtension": {"label": "Sync stock"}}

    assert grade(RECORD, other) is Match.NONE
    assert grade(RECORD, more) is Match.NONE
    assert grade(RECORD, less) is Match.NONE
    assert grade(RECORD, None) is Match.NONE


def test_a_lookup_through_a_list_gives_the_same_answer_as_one_by_id():
    by_id = {"productVariant": {"name": "M", "sku": "RS-0002-M"}}
    by_list = {"productVariants": {"edges": [{"node": {"name": "M", "sku": "RS-0002-M"}}]}}

    assert grade(by_id, by_list) is Match.VALUES


def test_values_of_one_record_stay_together():
    expected = {"products": [{"name": "Mug", "stock": 4}, {"name": "Cap", "stock": 9}]}
    swapped = {"items": [{"title": "Mug", "left": 9}, {"title": "Cap", "left": 4}]}
    reordered = {"items": [{"left": 9, "title": "Cap"}, {"left": 4, "title": "Mug"}]}

    assert not values_match(expected, swapped)
    assert values_match(expected, reordered)


def test_values_keep_their_type_and_count():
    assert not values_match({"codes": ["10", "20"]}, {"codes": [10, 20]})
    assert not values_match({"tags": ["a", "a", "b"]}, {"tags": ["a", "b", "b"]})
    assert values_match({"price": {"amount": 12.0}}, {"cost": {"value": 12}})


def test_a_small_answer_has_to_match_exactly():
    # A count or a flag is returned by many fields; only the key says which one was meant.
    assert grade({"appExtensions": {"totalCount": 7}}, {"apps": {"totalCount": 7}}) is Match.NONE
    assert grade({"shop": {"trackInventory": True}}, {"shop": {"chargeTaxes": True}}) is Match.NONE
    assert grade({"appExtensions": {"totalCount": 7}}, {"appExtensions": {"totalCount": 7}}) is (
        Match.EXACT
    )


def test_leaf_values_ignore_keys_shape_and_nulls():
    assert leaf_values({"a": {"b": [1, "x", None]}, "c": True}) == ['"x"', "1", "true"]
    assert leaf_values({"a": 1}) != leaf_values({"a": "1"})
    assert leaf_values(None) == []


def test_informative():
    assert informative({"product": {"variants": [{"sku": "RS-0001-S"}]}})
    assert informative({"orders": [{"number": "101"}, {"number": "102"}, {"number": "103"}]})
    assert not informative({"shop": {"automaticFulfillment": True}})
    assert not informative({"products": {"totalCount": 60}})
    assert not informative({"a": True, "b": False, "c": None})
    # Repeating a value adds nothing.
    assert not informative({"lines": [{"quantity": 2}, {"quantity": 2}, {"quantity": 2}]})
