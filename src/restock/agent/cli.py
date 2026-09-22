"""The ``restock eval``, ``restock report`` and ``restock sft`` commands."""

import argparse
from dataclasses import asdict
from datetime import datetime
from functools import cache
from pathlib import Path
from random import Random

from graphql import build_schema

from restock.agent.episode import DEFAULT_REWARD
from restock.agent.evaluate import evaluate, reference_query
from restock.agent.model import Student
from restock.agent.policies import Agent, AlwaysRead, MemorisedOnly
from restock.agent.report import compare, summarise
from restock.agent.runs import Run, file_hash, read_run, write_run
from restock.agent.scripted import Oracle
from restock.agent.sft import write_always_read_sft, write_sft
from restock.agent.tokens import REGEX, counter
from restock.agent.world import Release, World, sample_world, unchanged
from restock.saleor.client import SaleorClient
from restock.saleor.runtime import Runtime, api_url
from restock.schema.diff import diff_schemas
from restock.schema.fetch import fetch_schema, load_schema
from restock.tasks.cli import served_version
from restock.tasks.task import read_tasks

POLICIES = {
    "agent": Agent,
    "always_read": AlwaysRead,
    "memorised": MemorisedOnly,
}
SCRIPTED = ("oracle",)
# These baselines are given the list of breaking changes since the version they were
# trained on. The agent is told the version only.
LISTS_CHANGES = ("always_read", "memorised")


def add_commands(commands: argparse._SubParsersAction) -> None:
    eval_cmd = commands.add_parser("eval", help="score a baseline on a task set")
    eval_cmd.add_argument("tasks", type=Path, help="JSONL task file")
    eval_cmd.add_argument(
        "--policy", choices=sorted([*POLICIES, *SCRIPTED]), required=True, help="policy to run"
    )
    eval_cmd.add_argument("--release", required=True, help="running Saleor release, e.g. 3.20")
    eval_cmd.add_argument("--trained-on", default=None, help="release the weights memorised")
    eval_cmd.add_argument("--base", default="3.20", help="release the tasks were written on")
    eval_cmd.add_argument(
        "--student",
        nargs="+",
        metavar="URL",
        default=None,
        help="OpenAI-compatible base URL(s) for the student; scripted policies need none",
    )
    eval_cmd.add_argument("--model", default="student", help="served model name")
    eval_cmd.add_argument("--data", type=Path, default=Path("data"), help="runtime directory")
    eval_cmd.add_argument("--limit", type=int, default=None, help="evaluate at most N tasks")
    eval_cmd.add_argument("--workers", type=int, default=16, help="episodes run at once")
    eval_cmd.add_argument(
        "--max-calls", type=int, default=6, help="tool calls after which the tools refuse"
    )
    world = eval_cmd.add_argument_group(
        "simulated version",
        "Change the schema the policy sees, per task, while the store keeps serving the "
        "release. Without these options the release is evaluated as it is.",
    )
    world.add_argument("--renames-on-task", type=int, default=0, help="fields of the task renamed")
    world.add_argument("--removals-on-task", type=int, default=0, help="fields of the task removed")
    world.add_argument("--renames", type=int, default=0, help="other fields renamed")
    world.add_argument("--removals", type=int, default=0, help="other fields removed")
    world.add_argument("--world-seed", type=int, default=0)
    world.add_argument(
        "--world-version", default="simulated", help="version the policy is told it is talking to"
    )
    eval_cmd.add_argument(
        "--out",
        type=Path,
        default=None,
        help="file the episodes are written to (default: data/runs/MODEL_POLICY_RELEASE.jsonl)",
    )
    eval_cmd.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3-8B",
        help=f"tokenizer that counts what was read: a model id, a path, or {REGEX!r}",
    )
    eval_cmd.set_defaults(run=_eval)

    report = commands.add_parser("report", help="summarise a recorded run, or compare two")
    report.add_argument("run_file", type=Path, metavar="RUN", help="file written by `restock eval`")
    report.add_argument(
        "--against", type=Path, default=None, metavar="RUN", help="second run on the same tasks"
    )
    report.set_defaults(run=_report)

    sft = commands.add_parser("sft", help="write supervised chat examples for a baseline")
    sft.add_argument("tasks", type=Path, help="JSONL task file")
    sft.add_argument("--out", type=Path, required=True, help="output chat JSONL")
    sft.add_argument("--version", default="3.20", help="API version the examples claim to target")
    sft.add_argument(
        "--with-schema",
        action="store_true",
        help="always-read examples: include a keyword schema slice in each prompt",
    )
    sft.add_argument(
        "--schema-version",
        default=None,
        help="schema tag to load for --with-schema (default: --version as X.Y.0)",
    )
    sft.set_defaults(run=_sft)


def _eval(args: argparse.Namespace) -> int:
    client = SaleorClient(api_url(args.release), Runtime(args.data).token(), timeout=120)
    version = served_version(client)
    fetch_schema(version, args.root)
    served = Release.from_sdl(version, load_schema(version, args.root))

    changes = ()
    if args.trained_on and args.policy in LISTS_CHANGES:
        fetch_schema(args.trained_on, args.root)
        old = build_schema(load_schema(args.trained_on, args.root))
        changes = tuple(diff_schemas(old, served.schema))

    tasks = read_tasks(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    simulated = any((args.renames, args.removals, args.renames_on_task, args.removals_on_task))
    if simulated and args.release != args.base:
        raise SystemExit("simulated versions are built on the release the tasks were written on")

    @cache
    def world(task_id: str) -> World:
        if not simulated:
            return unchanged(served)
        return sample_world(
            served,
            Random(f"{args.world_seed}:{task_id}"),
            version=args.world_version,
            renames=args.renames,
            removals=args.removals,
            task=by_id[task_id],
            renames_on_task=args.renames_on_task,
            removals_on_task=args.removals_on_task,
        )

    by_id = {task.id: task for task in tasks}
    by_question = {task.question: task for task in tasks}

    def gold(question: str) -> str | None:
        task = by_question[question]
        if simulated:
            return world(task.id).gold(task)
        return reference_query(task, args.release, base=args.base)

    if args.policy in SCRIPTED:
        policy = Oracle(gold)
        args.model = "scripted"
        # A scripted policy never calls the model.
        student = Student(["http://unused.invalid/v1"], args.model)
    elif args.student:
        policy = POLICIES[args.policy]()
        student = Student(args.student, args.model)
    else:
        raise SystemExit(f"--student is required for the {args.policy} policy")
    meta = {
        "policy": policy.name,
        "model": args.model,
        "release": args.release,
        "served": version,
        "base": args.base,
        "trained_on": args.trained_on,
        "tasks": args.tasks.name,
        "tasks_sha256": file_hash(args.tasks),
        "limit": args.limit,
        "tokenizer": args.tokenizer,
        "max_calls": args.max_calls,
        "world": {
            "version": args.world_version,
            "seed": args.world_seed,
            "renames": args.renames,
            "removals": args.removals,
            "renames_on_task": args.renames_on_task,
            "removals_on_task": args.removals_on_task,
        }
        if simulated
        else None,
        "reward": asdict(DEFAULT_REWARD),
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        episodes = evaluate(
            policy,
            student,
            client,
            tasks,
            world_of=lambda task: world(task.id),
            release=args.release,
            base=args.base,
            trained_on=args.trained_on,
            changes=changes,
            counter=counter(args.tokenizer),
            max_calls=args.max_calls,
            workers=args.workers,
            log=lambda message: print(message, flush=True),
        )
    finally:
        student.close()
        client.close()

    run = Run(meta, episodes)
    label = f"{args.release}-{args.world_version}" if simulated else args.release
    out = args.out or args.data / "runs" / f"{args.model}_{policy.name}_{label}.jsonl"
    write_run(out, run)
    print("\n".join(summarise(run)))
    print(f"\n{len(episodes)} episodes -> {out}")
    return 0


def _report(args: argparse.Namespace) -> int:
    run = read_run(args.run_file)
    if args.against is None:
        print("\n".join(summarise(run)))
    else:
        print("\n".join(compare(run, read_run(args.against))))
    return 0


def _sft(args: argparse.Namespace) -> int:
    tasks = read_tasks(args.tasks)
    if args.with_schema:
        tag = args.schema_version or (
            args.version if args.version.count(".") >= 2 else f"{args.version}.0"
        )
        fetch_schema(tag, args.root)
        sdl = load_schema(tag, args.root)
        schema = build_schema(sdl)
        count = write_always_read_sft(
            args.out, tasks, schema, version=args.version, sdl=sdl, mutate_prob=0.5
        )
    else:
        count = write_sft(args.out, tasks, version=args.version)
    print(f"{count} examples -> {args.out}")
    return 0
