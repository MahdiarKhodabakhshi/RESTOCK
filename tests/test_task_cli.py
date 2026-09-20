from pathlib import Path

import pytest

from restock.cli import build_parser
from restock.tasks import cli
from restock.tasks.focus import Focus
from restock.tasks.split import assign_splits
from restock.tasks.task import Task, read_tasks, write_tasks


def tasks(count: int = 200) -> list[Task]:
    return [
        Task(
            id=str(number),
            question=f"Request number {number}",
            query=f"{{ shop {{ field{number} }} }}",
            answer={},
            focus=Focus("shop", ()),
            coordinates=[],
            broken=["Shop.name"] if number % 5 == 0 else [],
        )
        for number in range(count)
    ]


@pytest.fixture
def task_dir(tmp_path, monkeypatch) -> Path:
    """A task directory that has been split into train and test."""
    monkeypatch.setattr(cli, "_stats", lambda args: 0)
    items = tasks()
    assign_splits(items)
    write_tasks(tmp_path / "tasks.jsonl", items)
    for split in ("train", "test"):
        write_tasks(tmp_path / f"{split}.jsonl", [t for t in items if t.split == split])
    return tmp_path


def run(task_dir: Path, *arguments: str) -> int:
    args = build_parser().parse_args(["tasks", "--out", str(task_dir), *arguments])
    return args.run(args)


def test_dev_moves_training_tasks_and_leaves_the_test_file_alone(task_dir):
    test_bytes = (task_dir / "test.jsonl").read_bytes()
    train_before = {t.id for t in read_tasks(task_dir / "train.jsonl")}

    assert run(task_dir, "dev", "--size", "30") == 0

    dev = {t.id for t in read_tasks(task_dir / "dev.jsonl")}
    train = {t.id for t in read_tasks(task_dir / "train.jsonl")}
    assert (task_dir / "test.jsonl").read_bytes() == test_bytes
    assert 25 <= len(dev) <= 35
    assert dev | train == train_before and not dev & train
    splits = {t.id: t.split for t in read_tasks(task_dir / "tasks.jsonl")}
    assert all(splits[task_id] == "dev" for task_id in dev)


def test_split_refuses_to_replace_a_test_set(task_dir, capsys):
    test_bytes = (task_dir / "test.jsonl").read_bytes()

    assert run(task_dir, "split", "--seed", "7") == 1

    assert "pass --force" in capsys.readouterr().out
    assert (task_dir / "test.jsonl").read_bytes() == test_bytes


def test_a_forced_split_replaces_the_test_set_and_drops_the_development_set(task_dir):
    run(task_dir, "dev", "--size", "30")
    test_before = {t.id for t in read_tasks(task_dir / "test.jsonl")}

    assert run(task_dir, "split", "--seed", "7", "--force") == 0

    assert {t.id for t in read_tasks(task_dir / "test.jsonl")} != test_before
    assert not (task_dir / "dev.jsonl").exists()
    assert all(t.split in ("train", "test") for t in read_tasks(task_dir / "tasks.jsonl"))
