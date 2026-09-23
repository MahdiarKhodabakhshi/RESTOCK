from collections import Counter
from dataclasses import replace
from random import Random

import pytest
from conftest import SHOP_DATA, SHOP_SDL, store_client

from restock.agent.episode import Reference
from restock.agent.world import (
    ADDED_PER_RELEASE,
    BREAKING_PER_RELEASE,
    HELD_OUT,
    TEST_SETS,
    TRAINING,
    Release,
    Remove,
    Rename,
    SimulatedApi,
    held_out_world,
    later_version,
    mutated,
    task_fields,
    task_targets,
    unchanged,
)
from restock.reward import Match, grade
from restock.schema.mutate import (
    Alias,
    EnumToString,
    RemoveArgument,
    RemoveEnumValue,
    RemoveInputField,
    RemoveType,
    RenameArgument,
    RenameEnumValue,
    RenameInputField,
)
from restock.tasks.check import normalise
from restock.tasks.focus import Focus
from restock.tasks.task import Task

QUERY = '{ product(slug: "alpine-tee") { name variants { sku stock } } }'
ANSWER = {"product": {"name": "Alpine Tee", "variants": [{"sku": "RS-0001-S", "stock": 4}]}}
LIST_QUERY = (
    '{ products(first: 5, filter: { search: "tee", price: { gte: 5.0 } }, '
    "sortBy: { field: NAME, direction: ASC }) { edges { node { name slug } } } }"
)
LIST_ANSWER = {
    "products": {
        "edges": [
            {"node": {"name": "Alpine Tee", "slug": "alpine-tee"}},
            {"node": {"name": "Harbour Mug", "slug": "harbour-mug"}},
        ]
    }
}


@pytest.fixture(scope="module")
def release() -> Release:
    return Release.from_sdl("1.4.2", SHOP_SDL)


@pytest.fixture
def client(release):
    return store_client(release.schema, SHOP_DATA)


def task(query: str = QUERY, coordinates=None, answer=ANSWER, task_id: str = "t1") -> Task:
    if coordinates is None:
        coordinates = [
            "Query.product",
            "Query.product(slug:)",
            "Product.name",
            "Product.variants",
            "Variant.sku",
            "Variant.stock",
        ]
    return Task(task_id, "request", query, answer, Focus("product", ()), coordinates)


def list_task() -> Task:
    coordinates = [
        "Query.products",
        "Query.products(first:)",
        "Query.products(filter:)",
        "Query.products(sortBy:)",
        "ProductFilter.search",
        "ProductFilter.price",
        "PriceRange.gte",
        "ProductOrder.field",
        "ProductOrder.direction",
        "ProductOrderField.NAME",
        "Direction.ASC",
        "ProductConnection.edges",
        "ProductEdge.node",
        "Product.name",
        "Product.slug",
    ]
    return task(LIST_QUERY, coordinates, LIST_ANSWER, "t2")


def test_task_fields_are_the_type_and_field_pairs():
    assert task_fields(task()) == {
        ("Query", "product"),
        ("Product", "name"),
        ("Product", "variants"),
        ("Variant", "sku"),
        ("Variant", "stock"),
    }


def test_an_unchanged_world_is_the_release_itself(release, client):
    world = unchanged(release)

    assert (world.version, world.schema, world.mutations) == ("1.4.2", release.schema, ())
    assert world.api(client) is client
    assert world.touch(task()) is None
    assert world.gold(task()) == QUERY
    assert world.reference(task(), Reference(ANSWER)) == Reference(ANSWER)
    assert unchanged(release, "1.5.0").version == "1.5.0"
    assert mutated(release, [], "1.5.0").schema is release.schema


def test_a_rename_shows_in_the_schema_and_in_the_reference_query(release):
    world = mutated(release, [Rename("Variant", "sku", "code")], "2.0")

    assert "code" in world.schema.type_map["Variant"].fields
    assert "sku" not in world.schema.type_map["Variant"].fields
    assert "sku" in release.schema.type_map["Variant"].fields
    assert world.touch(task()) == "changed"
    assert "variants {\n      code\n      stock" in world.gold(task())
    # The reference answer is keyed the way a server of this version would key it.
    assert world.reference(task(), Reference(ANSWER)) == Reference(
        {"product": {"name": "Alpine Tee", "variants": [{"code": "RS-0001-S", "stock": 4}]}}
    )


def test_a_removal_makes_abstaining_a_correct_answer(release):
    world = mutated(release, [Remove("Variant", "stock")], "2.0")

    assert world.touch(task()) == "removed"
    assert world.gold(task()) is None
    assert world.reference(task(), Reference(ANSWER)) == Reference(ANSWER, unavailable=True)


def test_changes_elsewhere_leave_a_task_alone(release):
    world = mutated(release, [Rename("Category", "name", "title"), Remove("Shop", "name")], "2.0")

    assert world.touch(task()) is None
    assert normalise(world.gold(task())) == normalise(QUERY)


@pytest.mark.parametrize(
    ("mutation", "touch"),
    [
        (Alias("Product", "name", "title"), None),
        (RemoveType("Variant"), "removed"),
        (RemoveType("Category"), None),
        (RenameArgument("Query", "product", "slug", "handle"), "changed"),
        (RemoveArgument("Query", "product", "slug"), "removed"),
        (RemoveArgument("Query", "product", "id"), None),
        (RenameInputField("ProductFilter", "search", "text"), None),
        (EnumToString("OrderStatus"), None),
    ],
)
def test_what_a_change_does_to_a_lookup(release, mutation, touch):
    world = mutated(release, [mutation], "2.0")
    assert world.touch(task()) == touch
    assert (world.gold(task()) is None) == (touch == "removed")


@pytest.mark.parametrize(
    ("mutation", "touch", "fragment"),
    [
        (RenameInputField("ProductFilter", "search", "text"), "changed", 'filter: { text: "tee"'),
        (RemoveInputField("PriceRange", "gte"), "removed", None),
        (RemoveInputField("PriceRange", "lte"), None, None),
        (RenameEnumValue("ProductOrderField", "NAME", "TITLE"), "changed", "field: TITLE"),
        (RemoveEnumValue("Direction", "ASC"), "removed", None),
        (RemoveEnumValue("Direction", "DESC"), None, None),
        (EnumToString("Direction"), "changed", 'direction: "ASC"'),
        (RenameArgument("Query", "products", "sortBy", "orderBy"), "changed", "orderBy: {"),
        (RemoveType("Product"), "removed", None),
    ],
)
def test_what_a_change_does_to_a_filtered_list(release, client, mutation, touch, fragment):
    world = mutated(release, [mutation], "2.0")
    subject = list_task()

    assert world.touch(subject) == touch
    if touch == "removed":
        assert world.gold(subject) is None
        assert world.reference(subject, Reference(LIST_ANSWER)).unavailable
        return
    gold = world.gold(subject)
    if fragment is not None:
        assert fragment in " ".join(gold.split())
    # Asked the way this version wants it, the store gives the reference answer.
    result = world.api(client).execute(gold)
    assert result.ok, result.messages
    assert result.data == LIST_ANSWER


def test_the_simulated_api_answers_under_the_names_of_its_version(release, client):
    world = mutated(release, [Rename("Variant", "sku", "code")], "2.0")
    api = world.api(client)
    assert isinstance(api, SimulatedApi)

    result = api.execute('{ product(slug: "alpine-tee") { name variants { code stock } } }')

    assert result.ok
    assert result.data == {
        "product": {"name": "Alpine Tee", "variants": [{"code": "RS-0001-S", "stock": 4}]}
    }


def test_the_simulated_api_rejects_what_its_version_does_not_have(release, client):
    world = mutated(
        release,
        [Rename("Variant", "sku", "code"), Remove("Product", "slug"), EnumToString("Direction")],
        "2.0",
    )
    api = world.api(client)

    old_name = api.execute(QUERY)
    removed = api.execute('{ product(slug: "alpine-tee") { slug } }')
    enum_literal = api.execute(LIST_QUERY.replace("name slug", "name"))
    broken = api.execute("{ product(slug: ")

    assert not old_name.ok
    assert old_name.messages == ["Cannot query field 'sku' on type 'Variant'."]
    assert removed.messages == ["Cannot query field 'slug' on type 'Product'."]
    assert enum_literal.messages == ["String cannot represent a non string value: ASC"]
    assert not broken.ok and broken.messages[0].startswith("Syntax Error")


def test_what_a_task_uses_that_can_change(release):
    own = task_targets(list_task(), release)

    assert own.fields == (("Product", "name"), ("Product", "slug"), ("Query", "products"))
    assert own.arguments == (("Query", "products", "filter"), ("Query", "products", "sortBy"))
    assert ("ProductFilter", "search") in own.inputs and ("PriceRange", "gte") in own.inputs
    assert own.values == (("Direction", "ASC"), ("ProductOrderField", "NAME"))
    assert own.enums == ("Direction", "ProductOrderField")
    assert own.types == ("Product",)


def test_later_version_is_ahead_by_the_span():
    assert later_version("3.20.119", 2, Random(0)).startswith("3.22.")
    assert later_version("1.4", 1, Random(0)).startswith("1.5.")


def test_a_version_has_exactly_the_changes_asked_for(release):
    for seed in range(30):
        world = TRAINING.world(
            release, task(), Random(seed), version="1.6.0", breaking=4, added=3, on_task=1
        )
        added = [m for m in world.mutations if isinstance(m, Alias)]

        assert len(world.mutations) == 7
        assert len(added) == 3
        assert world.touch(task()) in ("changed", "removed")
        assert world.version == "1.6.0"


def test_changes_that_are_not_for_the_task_stay_off_it(release):
    for seed in range(30):
        world = TRAINING.world(
            release, list_task(), Random(seed), version="1.6.0", breaking=5, added=4
        )
        assert len(world.mutations) == 9
        assert world.touch(list_task()) is None
        assert normalise(world.gold(list_task())) == normalise(LIST_QUERY)


def test_a_version_that_only_adds_breaks_nothing(release, client):
    world = TRAINING.world(release, task(), Random(1), version="1.6.0", breaking=0, added=6)

    assert all(isinstance(m, Alias) for m in world.mutations) and len(world.mutations) == 6
    assert world.touch(task()) is None
    assert world.api(client).execute(QUERY).data == ANSWER


def test_training_and_held_out_versions_change_different_kinds_of_things(release):
    def kinds(drift, seeds) -> Counter:
        found = Counter()
        for seed in seeds:
            world = drift.world(
                release, list_task(), Random(seed), version="1.6.0", breaking=6, on_task=2
            )
            found.update(type(m).__name__ for m in world.mutations)
        return found

    trained, held_out = kinds(TRAINING, range(60)), kinds(HELD_OUT, range(60))

    assert set(trained) == {
        "Rename", "Remove", "RemoveType", "RenameInputField", "RemoveInputField", "EnumToString",
    }  # fmt: skip
    assert {"RenameArgument", "RemoveArgument", "RenameEnumValue", "RemoveEnumValue"} <= set(
        held_out
    )
    assert not {"Remove", "RemoveType", "RemoveInputField", "EnumToString"} & set(held_out)


def test_new_names_come_from_the_styles_of_the_drift(release):
    def names(drift) -> set[str]:
        found = set()
        for seed in range(40):
            world = drift.world(release, task(), Random(seed), version="1.6.0", breaking=3)
            found.update(m.new_name for m in world.mutations if isinstance(m, Rename))
        return found

    assert names(TRAINING) and names(HELD_OUT)
    assert not names(TRAINING) & names(HELD_OUT)


def test_sampling_follows_the_history_of_releases(release):
    drift = replace(TRAINING, changed=0.5, on_task=0.5)
    worlds = [drift.sample(release, task(), Random(seed)) for seed in range(600)]

    known = [w for w in worlds if w.version == "1.4.2"]
    later = [w for w in worlds if w.version != "1.4.2"]
    breaking = [[m for m in w.mutations if not isinstance(m, Alias)] for w in later]
    touched = [w for w in later if w.touch(task())]

    assert 240 < len(known) < 360
    assert all(not w.mutations for w in known)
    # Most real releases break nothing, so a good share of later versions does not either.
    quiet = sum(1 for changes in breaking if not changes)
    assert 0.1 < quiet / len(later) < 0.45
    assert max(len(changes) for changes in breaking) > 20
    # One to three releases ahead.
    assert {int(w.version.split(".")[1]) for w in later} == {5, 6, 7}
    assert 0.2 < len(touched) / len(later) < 0.6
    assert {w.touch(task()) for w in touched} == {"changed", "removed"}


def test_a_drift_that_never_changes_gives_the_release(release):
    drift = replace(TRAINING, changed=0.0)
    assert all(drift.sample(release, task(), Random(s)).version == "1.4.2" for s in range(40))


def test_sampling_depends_only_on_the_seed(release):
    first = TRAINING.sample(release, task(), Random(11))
    second = TRAINING.sample(release, task(), Random(11))

    assert (first.version, first.mutations) == (second.version, second.mutations)


def test_the_history_that_sampling_uses():
    assert len(BREAKING_PER_RELEASE) == len(ADDED_PER_RELEASE) == 9
    assert sum(1 for count in BREAKING_PER_RELEASE if count == 0) == 4


def test_the_sets_of_the_simulated_test(release):
    subject = list_task()
    quiet = held_out_world(release, subject, "quiet")
    few = held_out_world(release, subject, "few")
    burst = held_out_world(release, subject, "burst")

    assert set(TEST_SETS) == {"quiet", "few", "burst"}
    assert quiet.touch(subject) is None and all(isinstance(m, Alias) for m in quiet.mutations)
    assert few.touch(subject) in ("changed", "removed")
    assert sum(not isinstance(m, Alias) for m in few.mutations) == 2
    assert burst.touch(subject) in ("changed", "removed")
    assert sum(not isinstance(m, Alias) for m in burst.mutations) > 10
    for world in (quiet, few, burst):
        assert world.version != release.version
    # The same task gets the same version every time the test is run.
    again = held_out_world(release, subject, "few")
    assert (again.version, again.mutations) == (few.version, few.mutations)
    assert held_out_world(release, subject, "few", seed=1).mutations != few.mutations


def test_a_reference_query_asked_in_any_sampled_version_gives_the_reference_answer(release, client):
    """The property the whole simulation rests on."""
    checked = Counter()
    for drift in (TRAINING, HELD_OUT):
        for subject in (task(), list_task()):
            for seed in range(60):
                world = drift.world(
                    release,
                    subject,
                    Random(seed),
                    version="1.6.0",
                    breaking=3,
                    added=2,
                    on_task=seed % 3,
                )
                touch = world.touch(subject)
                checked[touch] += 1
                if touch == "removed":
                    assert world.gold(subject) is None
                    continue
                expected = world.reference(subject, Reference(subject.answer))
                result = world.api(client).execute(world.gold(subject))

                assert result.ok, (world.mutations, result.messages)
                assert grade(expected.answer, result.data) is Match.EXACT, world.mutations
                if touch == "changed":
                    # Written the old way, the query is rejected by this version.
                    assert not world.api(client).execute(subject.query).ok or (
                        normalise(world.gold(subject)) == normalise(subject.query)
                    )
    assert checked["changed"] > 30 and checked["removed"] > 10 and checked[None] > 30
