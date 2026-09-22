from random import Random

import pytest
from conftest import SHOP_DATA, SHOP_SDL, store_client

from restock.agent.episode import Reference
from restock.agent.world import (
    Release,
    Remove,
    Rename,
    SimulatedApi,
    mutated,
    sample_world,
    task_fields,
    unchanged,
)
from restock.tasks.check import normalise
from restock.tasks.focus import Focus
from restock.tasks.task import Task

QUERY = '{ product(slug: "alpine-tee") { name variants { sku stock } } }'
ANSWER = {"product": {"name": "Alpine Tee", "variants": [{"sku": "RS-0001-S", "stock": 4}]}}


@pytest.fixture(scope="module")
def release() -> Release:
    return Release.from_sdl("1.0", SHOP_SDL)


@pytest.fixture
def client(release):
    return store_client(release.schema, SHOP_DATA)


def task(query: str = QUERY, coordinates=None) -> Task:
    if coordinates is None:
        coordinates = [
            "Query.product",
            "Query.product(slug:)",
            "Product.name",
            "Product.variants",
            "Variant.sku",
            "Variant.stock",
        ]
    return Task("t1", "request", query, ANSWER, Focus("product", ()), coordinates)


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

    assert (world.version, world.schema, world.mutations) == ("1.0", release.schema, ())
    assert world.api(client) is client
    assert world.touch(task()) is None
    assert world.gold(task()) == QUERY
    assert world.reference(task(), Reference(ANSWER)) == Reference(ANSWER)
    assert unchanged(release, "1.1").version == "1.1"
    assert mutated(release, [], "1.1").schema is release.schema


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
    world = mutated(release, [Rename("Variant", "sku", "code"), Remove("Product", "slug")], "2.0")
    api = world.api(client)

    old_name = api.execute(QUERY)
    removed = api.execute('{ product(slug: "alpine-tee") { slug } }')
    broken = api.execute("{ product(slug: ")

    assert not old_name.ok
    assert old_name.messages == ["Cannot query field 'sku' on type 'Variant'."]
    assert removed.messages == ["Cannot query field 'slug' on type 'Product'."]
    assert not broken.ok and broken.messages[0].startswith("Syntax Error")


def test_sampled_changes_land_on_the_task_when_asked_to(release):
    for seed in range(20):
        world = sample_world(
            release, Random(seed), version="2.0", task=task(), renames_on_task=2, renames=3
        )
        on_task = [m for m in world.mutations if (m.type_name, m.field) in task_fields(task())]

        assert len(world.mutations) == 5
        assert len(on_task) == 2 and all(isinstance(m, Rename) for m in on_task)
        assert world.touch(task()) == "changed"


def test_sampled_changes_stay_off_the_task_otherwise(release):
    for seed in range(20):
        world = sample_world(
            release, Random(seed), version="2.0", task=task(), renames=4, removals=2
        )
        assert len(world.mutations) == 6
        assert world.touch(task()) is None


def test_sampled_removal_on_the_task(release):
    world = sample_world(release, Random(0), version="2.0", task=task(), removals_on_task=1)

    assert [type(m) for m in world.mutations] == [Remove]
    assert world.touch(task()) == "removed"


def test_a_task_with_no_field_that_can_change_gets_an_unchanged_schema(release):
    # Fields declared by an interface cannot be changed on one type alone.
    only_id = task('{ product(slug: "alpine-tee") { id } }', ["Product.id"])
    world = sample_world(release, Random(0), version="2.0", task=only_id, renames_on_task=2)

    assert world.mutations == ()
    assert world.version == "2.0"


def test_sampling_depends_only_on_the_seed(release):
    def draw(seed: int):
        return sample_world(
            release, Random(seed), version="2.0", task=task(), renames_on_task=1, renames=2
        ).mutations

    assert draw(3) == draw(3)
    assert draw(3) != draw(4)


def test_a_reference_query_written_into_a_world_returns_the_reference_answer(release, client):
    from restock.reward import Match, grade

    for seed in range(30):
        world = sample_world(
            release, Random(seed), version="2.0", task=task(), renames_on_task=2, renames=2
        )
        result = world.api(client).execute(world.gold(task()))

        assert result.ok, result.messages
        assert grade(ANSWER, result.data) is not Match.NONE
