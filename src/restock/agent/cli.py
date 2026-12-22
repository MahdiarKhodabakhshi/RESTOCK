"""The ``restock eval``, ``restock report`` and ``restock sft`` commands."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
from functools import cache
from pathlib import Path
from random import Random

from graphql import build_schema

from restock.agent.episode import DEFAULT_REWARD
from restock.agent.evaluate import evaluate, reference_query
from restock.agent.imitate import write_imitation
from restock.agent.model import Student
from restock.agent.policies import Agent, AlwaysRead, MemorisedOnly
from restock.agent.report import compare, summarise
from restock.agent.rules import (
    TOOL_CALL,
    NeverRead,
    ReadIfTouched,
    ReadOnNewVersion,
    RetryOnRejection,
    without_tools,
)
from restock.agent.runs import Run, file_hash, read_run, write_run
from restock.agent.scripted import Oracle
from restock.agent.sft import write_always_read_sft, write_sft
from restock.agent.tokens import REGEX, counter, token_id
from restock.agent.world import (
    TEST_SETS,
    TRAINING,
    Release,
    World,
    held_out_world,
    unchanged,
)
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
# The agent's model with the decision when to use the tools made by a rule.
RULES = {
    "never_read": NeverRead,
    "new_version": ReadOnNewVersion,
    "retry": RetryOnRejection,
    "touched": ReadIfTouched,
}
SCRIPTED = ("oracle",)
TRAINING_SET = "training"
# These baselines are given the list of breaking changes since the version they were
# trained on. The agent is told the version only.
LISTS_CHANGES = ("always_read", "memorised")


def add_commands(commands: argparse._SubParsersAction) -> None:
    eval_cmd = commands.add_parser("eval", help="score a baseline on a task set")
    eval_cmd.add_argument("tasks", type=Path, help="JSONL task file")
    eval_cmd.add_argument(
        "--policy",
        choices=sorted([*POLICIES, *RULES, *SCRIPTED]),
        required=True,
        help="policy to run",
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
    eval_cmd.add_argument(
        "--simulate",
        choices=[*sorted(TEST_SETS), TRAINING_SET],
        default=None,
        help="ask each task on a simulated later version, while the store keeps serving the "
        "release: one of the sets of the simulated test, or a draw from the versions used in "
        "training",
    )
    eval_cmd.add_argument("--world-seed", type=int, default=0, help="seed of the simulated set")
    eval_cmd.add_argument(
        "--out",
        type=Path,
        default=None,
        help="file the episodes are written to (default: data/runs/MODEL_POLICY_RELEASE.jsonl)",
    )
    eval_cmd.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3-8B",
        help=f"tokenizer that counts what was read: a model id, a path, or {REGEX!r}. "
        "The rules take the token that opens a tool call from it",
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
        "--recite",
        action="store_true",
        help="memorised examples: also write recitation of every query-side type and field",
    )
    sft.add_argument(
        "--imitate",
        action="store_true",
        help="scripted tool-calling episodes on training-style simulated versions",
    )
    sft.add_argument(
        "--always-read",
        action="store_true",
        help="with --imitate, every episode searches and reads before it answers",
    )
    sft.add_argument("--seed", type=int, default=0, help="seed of the imitated worlds")
    sft.add_argument(
        "--schema-version",
        default=None,
        help="schema tag for --with-schema, --recite or --imitate (default: --version as X.Y.0)",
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

    simulated = args.simulate is not None
    if simulated and args.release != args.base:
        raise SystemExit("simulated versions are built on the release the tasks were written on")

    @cache
    def world(task_id: str) -> World:
        if not simulated:
            return unchanged(served)
        if args.simulate == TRAINING_SET:
            rng = Random(f"{args.world_seed}:{task_id}")
            return replace(TRAINING, changed=1.0).sample(served, by_id[task_id], rng)
        return held_out_world(served, by_id[task_id], args.simulate, args.world_seed)

    by_id = {task.id: task for task in tasks}
    by_question = {task.question: task for task in tasks}

    def gold(question: str) -> str | None:
        task = by_question[question]
        if simulated:
            return world(task.id).gold(task)
        return reference_query(task, args.release, base=args.base)

    def touched(question: str) -> bool:
        task = by_question[question]
        if simulated:
            return world(task.id).touch(task) is not None
        later = task.later.get(args.release)
        return args.release != args.base and later is not None and later.status != "same"

    if args.policy in SCRIPTED:
        policy = Oracle(gold)
        args.model = "scripted"
        # A scripted policy never calls the model.
        student = Student(["http://unused.invalid/v1"], args.model)
    elif args.student:
        policy = _policy(args, touched)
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
        "world": {"set": args.simulate, "seed": args.world_seed} if simulated else None,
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
    label = f"{args.release}-{args.simulate}" if simulated else args.release
    out = args.out or args.data / "runs" / f"{args.model}_{policy.name}_{label}.jsonl"
    write_run(out, run)
    print("\n".join(summarise(run)))
    print(f"\n{len(episodes)} episodes -> {out}")
    return 0


def _policy(args: argparse.Namespace, touched):
    """The policy named on the command line."""
    if args.policy not in RULES:
        return POLICIES[args.policy]()
    try:
        no_tools = without_tools(token_id(args.tokenizer, TOOL_CALL))
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"a rule needs the tokenizer of the student: {error}") from error
    if args.policy == "touched":
        return ReadIfTouched(no_tools, touched)
    return RULES[args.policy](no_tools)


def _report(args: argparse.Namespace) -> int:
    run = read_run(args.run_file)
    if args.against is None:
        print("\n".join(summarise(run)))
    else:
        print("\n".join(compare(run, read_run(args.against))))
    return 0


def _sft(args: argparse.Namespace) -> int:
    tasks = read_tasks(args.tasks)
    schema = None
    sdl = None
    if args.with_schema or args.recite or args.imitate:
        tag = args.schema_version or (
            args.version if args.version.count(".") >= 2 else f"{args.version}.0"
        )
        fetch_schema(tag, args.root)
        sdl = load_schema(tag, args.root)
        schema = build_schema(sdl)
    if args.imitate:
        release = Release.from_sdl(tag, sdl)
        count = write_imitation(
            args.out,
            tasks,
            release,
            trained_on=args.version,
            seed=args.seed,
            always_read=args.always_read,
        )
    elif args.with_schema:
        count = write_always_read_sft(
            args.out, tasks, schema, version=args.version, sdl=sdl, mutate_prob=0.5
        )
    else:
        count = write_sft(
            args.out, tasks, version=args.version, schema=schema if args.recite else None
        )
    print(f"{count} examples -> {args.out}")
    return 0
