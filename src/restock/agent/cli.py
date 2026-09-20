"""The ``restock eval``, ``restock report`` and ``restock sft`` commands."""

import argparse
from datetime import datetime
from pathlib import Path

from graphql import build_schema

from restock.agent.episode import DEFAULT_REWARD
from restock.agent.evaluate import evaluate
from restock.agent.model import Student
from restock.agent.policies import AlwaysRead, Efficiency, MemorisedOnly, Selective
from restock.agent.report import compare, summarise
from restock.agent.runs import Run, file_hash, read_run, write_run
from restock.agent.sft import write_always_read_sft, write_sft
from restock.agent.tokens import REGEX, counter
from restock.saleor.client import SaleorClient
from restock.saleor.runtime import Runtime, api_url
from restock.schema.diff import diff_schemas
from restock.schema.fetch import fetch_schema, load_schema
from restock.tasks.cli import served_version
from restock.tasks.task import read_tasks

POLICIES = {
    "always_read": AlwaysRead,
    "efficiency": Efficiency,
    "memorised": MemorisedOnly,
    "selective": Selective,
}


def add_commands(commands: argparse._SubParsersAction) -> None:
    eval_cmd = commands.add_parser("eval", help="score a baseline on a task set")
    eval_cmd.add_argument("tasks", type=Path, help="JSONL task file")
    eval_cmd.add_argument(
        "--policy", choices=sorted(POLICIES), required=True, help="baseline to run"
    )
    eval_cmd.add_argument("--release", required=True, help="running Saleor release, e.g. 3.20")
    eval_cmd.add_argument("--trained-on", default=None, help="release the weights memorised")
    eval_cmd.add_argument("--base", default="3.20", help="release the tasks were written on")
    eval_cmd.add_argument(
        "--student",
        nargs="+",
        metavar="URL",
        required=True,
        help="OpenAI-compatible base URL(s) for the student",
    )
    eval_cmd.add_argument("--model", default="student", help="served model name")
    eval_cmd.add_argument("--data", type=Path, default=Path("data"), help="runtime directory")
    eval_cmd.add_argument("--limit", type=int, default=None, help="evaluate at most N tasks")
    eval_cmd.add_argument("--workers", type=int, default=16, help="episodes run at once")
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
    schema = build_schema(load_schema(version, args.root))

    changes = ()
    if args.trained_on:
        fetch_schema(args.trained_on, args.root)
        old = build_schema(load_schema(args.trained_on, args.root))
        changes = tuple(diff_schemas(old, schema))

    tasks = read_tasks(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    policy = POLICIES[args.policy]()
    student = Student(args.student, args.model)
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
        "reward": {
            "read_budget": DEFAULT_REWARD.read_budget,
            "cost_weight": DEFAULT_REWARD.cost_weight,
        },
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        episodes = evaluate(
            policy,
            student,
            schema,
            client,
            tasks,
            release=args.release,
            base=args.base,
            trained_on=args.trained_on,
            changes=changes,
            signal_version=version,
            counter=counter(args.tokenizer),
            workers=args.workers,
            log=lambda message: print(message, flush=True),
        )
    finally:
        student.close()
        client.close()

    run = Run(meta, episodes)
    out = args.out or args.data / "runs" / f"{args.model}_{policy.name}_{args.release}.jsonl"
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
