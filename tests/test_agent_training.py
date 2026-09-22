import inspect

import pytest
from conftest import SHOP_DATA, SHOP_SDL, store_client

from restock.agent.prompt import SYSTEM, TOOL_SPECS
from restock.agent.tools import NO_CALLS_LEFT, VALID
from restock.agent.training import Rollout, Setup, drifting, final_text, rewards, rows
from restock.agent.world import Release, Remove, Rename, mutated, unchanged
from restock.reward import RewardConfig
from restock.tasks.focus import Focus
from restock.tasks.task import Task

QUERY = '{ product(slug: "alpine-tee") { name variants { sku stock } } }'
ANSWER = {"product": {"name": "Alpine Tee", "variants": [{"sku": "RS-0001-S", "stock": 4}]}}
TASK = Task(
    "t1",
    "Name and variants of alpine-tee?",
    QUERY,
    ANSWER,
    Focus("product", ()),
    ["Query.product", "Product.name", "Product.variants", "Variant.sku", "Variant.stock"],
)


@pytest.fixture(scope="module")
def release() -> Release:
    return Release.from_sdl("1.0", SHOP_SDL)


def setup(release, world=None, **options) -> Setup:
    world = world or unchanged(release)
    return Setup(
        tasks={TASK.id: TASK},
        client=store_client(release.schema, SHOP_DATA),
        world_of=lambda task, seed: world,
        trained_on="1.0",
        config=RewardConfig(read_budget=1000, cost_weight=0.5, call_tokens=10),
        **options,
    )


def started(setup: Setup) -> Rollout:
    rollout = Rollout(setup)
    rollout.reset(prompt=[], task_id="t1", world_seed=7)
    return rollout


def test_the_tools_of_a_rollout_are_the_tools_of_the_prompt():
    """The model has to be shown the same tools in training and in evaluation."""
    public = [
        name
        for name, _ in inspect.getmembers(Rollout, predicate=inspect.isfunction)
        if not name.startswith("_") and name != "reset"
    ]
    specs = {spec["function"]["name"]: spec["function"] for spec in TOOL_SPECS}
    # Same tools in the same order: the trainer lists the methods alphabetically.
    assert public == list(specs)

    for name in public:
        method = getattr(Rollout, name)
        description, arguments = method.__doc__.split("Args:")
        assert " ".join(description.split()) == specs[name]["description"]
        parameters = specs[name]["parameters"]
        documented = dict(line.strip().split(": ", 1) for line in arguments.strip().splitlines())
        assert documented == {
            key: value["description"] for key, value in parameters["properties"].items()
        }
        signature = [p for p in inspect.signature(method).parameters if p != "self"]
        assert signature == parameters["required"] == list(parameters["properties"])
        assert method.__annotations__ == dict.fromkeys(signature, str)


def test_reset_returns_the_request_for_the_world_of_the_row(release):
    seeds = []

    def world_of(task, seed):
        seeds.append(seed)
        return mutated(release, [Rename("Variant", "sku", "code")], "1.7.3")

    rollout = Rollout(setup(release))
    rollout._setup.world_of = world_of

    request = rollout.reset(prompt=[], task_id="t1", world_seed=41)

    assert seeds == [41]
    assert request.startswith(
        "API version: 1.7.3\nWhat you know of the API is from version 1.0.\n\n"
        "Request: Name and variants of alpine-tee?\n"
    )


def test_the_tools_answer_for_the_schema_of_the_world(release):
    world = mutated(release, [Rename("Variant", "sku", "code")], "1.7.3")
    rollout = started(setup(release, world))

    assert "Variant.code: String" in rollout.search_fields("code")
    assert "  code: String" in rollout.read_type("Variant")
    assert rollout.check(QUERY) == "Cannot query field 'sku' on type 'Variant'."
    assert rollout.check(world.gold(TASK)) == VALID
    assert [call.tool for call in rollout._tools.calls] == [
        "search_fields",
        "read_type",
        "check",
        "check",
    ]


def test_the_tools_refuse_after_the_limit(release):
    rollout = started(setup(release, max_calls=1))
    rollout.read_type("Product")
    assert rollout.search_fields("stock") == NO_CALLS_LEFT


def test_a_correct_answer_from_memory_gets_the_full_reward(release):
    rollout = started(setup(release))
    assert rollout._score(QUERY) == 1.0


def test_reading_and_calling_cost_part_of_the_reward(release):
    rollout = started(setup(release))
    read = len(rollout.read_type("Variant").split())
    rollout.check(QUERY)

    value = rollout._score(f"```graphql\n{QUERY}\n```")

    charged = rollout._tools.read_tokens + 2 * 10
    assert rollout._tools.read_tokens > read / 2
    assert value == pytest.approx(1 - 0.5 * charged / 1000)
    assert 0.9 < value < 1.0


def test_a_stale_answer_scores_zero_and_the_right_names_score_one(release):
    world = mutated(release, [Rename("Variant", "sku", "code")], "1.7.3")

    stale = started(setup(release, world))
    current = started(setup(release, world))

    assert stale._score(QUERY) == 0.0
    assert current._score(world.gold(TASK)) == 1.0


def test_abstaining_is_rewarded_where_the_data_was_removed(release):
    world = mutated(release, [Remove("Variant", "stock")], "1.7.3")

    assert started(setup(release, world))._score("UNAVAILABLE") == 1.0
    assert started(setup(release))._score("UNAVAILABLE") == 0.0
    assert started(setup(release, world))._score(QUERY) == 0.0


def test_reasoning_before_the_answer_is_ignored(release):
    rollout = started(setup(release))
    assert rollout._score(f"<think>\nthe sku field...\n</think>\n\n{QUERY}") == 1.0
    assert started(setup(release))._score("I am not sure.") == 0.0


def test_every_scored_rollout_is_logged(release):
    records = []
    world = mutated(release, [Rename("Variant", "sku", "code")], "1.7.3")
    rollout = started(setup(release, world, log=records.append))
    rollout.read_type("Variant")

    rollout._score(QUERY)

    (record,) = records
    assert record["task"] == "t1"
    assert (record["version"], record["touch"]) == ("1.7.3", "changed")
    assert record["calls"] == [["read_type", "Variant", rollout._tools.read_tokens]]
    assert record["query"] == QUERY
    assert record["match"] == "none" and record["reward"] == 0.0
    assert record["error"] == "Cannot query field 'sku' on type 'Variant'."
    assert record["messages"] == []


def test_the_log_keeps_the_conversation_with_long_tool_results_cut(release):
    records = []
    rollout = started(setup(release, log=records.append))
    completion = [
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function"}]},
        {"role": "tool", "name": "read_type", "content": "x" * 1000},
        {"role": "tool", "name": "check", "content": "Valid."},
        {"role": "assistant", "content": QUERY},
    ]

    assert rewards([completion], [rollout]) == [1.0]

    logged = records[0]["messages"]
    assert [message["role"] for message in logged] == ["assistant", "tool", "tool", "assistant"]
    assert logged[1]["content"] == "x" * 400 + "..."
    assert logged[2]["content"] == "Valid."
    assert logged[3]["content"] == QUERY
    assert completion[1]["content"] == "x" * 1000


def test_rewards_scores_each_rollout_by_its_last_message(release):
    first, second = started(setup(release)), started(setup(release))
    completions = [
        [
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function"}]},
            {"role": "tool", "name": "read_type", "content": "type Variant { ... }"},
            {"role": "assistant", "content": QUERY},
        ],
        [{"role": "assistant", "content": '{ product(slug: "alpine-tee") { slug } }'}],
    ]

    assert rewards(completions, [first, second], prompts=[], trainer_state=None) == [1.0, 0.0]


def test_final_text():
    assert final_text("plain text") == "plain text"
    assert (
        final_text([{"role": "assistant", "content": "a"}, {"role": "tool", "content": "b"}]) == "a"
    )
    assert final_text([{"content": "no role"}]) == "no role"
    assert final_text([]) == ""
    assert final_text(None) == ""


def test_rows_pair_each_task_with_a_world_seed():
    tasks = [TASK, Task("t2", "q", QUERY, ANSWER, Focus("product", ()), [])]

    first, second = rows(tasks, seed=3), rows(tasks, seed=3)

    assert first == second
    assert [row["task_id"] for row in first] == ["t1", "t2"]
    assert first[0]["world_seed"] != first[1]["world_seed"]
    assert first[0]["prompt"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": ""},
    ]
    assert rows(tasks, seed=4) != first


def test_drifting_mixes_the_known_release_with_later_versions(release):
    world_of = drifting(release, changed=0.5, on_task=0.5)
    worlds = [world_of(TASK, seed) for seed in range(400)]

    known = [world for world in worlds if world.version == "1.0"]
    later = [world for world in worlds if world.version != "1.0"]
    touched = [world for world in later if world.touch(TASK)]

    assert all(not world.mutations for world in known)
    assert 150 < len(known) < 250
    assert 60 < len(touched) < 140
    assert any(world.touch(TASK) == "removed" for world in touched)
    assert any(world.touch(TASK) == "changed" for world in touched)
    # A later version always carries a later version number, changed or not.
    assert all(int(world.version.split(".")[1]) > 0 for world in later)
    assert world_of(TASK, 5).mutations == world_of(TASK, 5).mutations


def test_drifting_can_be_switched_off(release):
    world_of = drifting(release, changed=0.0)
    assert all(world_of(TASK, seed).version == "1.0" for seed in range(50))
