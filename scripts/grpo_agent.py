#!/usr/bin/env python3
"""GRPO on the agent episode: search, read and check tools, reward with a cost for reading.

Every rollout is an episode of ``restock.agent.training.Rollout``: the model
gets a request and the version it is talking to, may call the tools, and
answers with a query. The store runs the query and the reward is
``restock.reward.reward``. With ``--changed 0`` every episode is on the release
the model knows; above that, a share of the episodes is on a simulated later
version.

    sbatch scripts/grpo_agent.sh --model data/models/memorised-3.20/merged
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from transformers.utils import get_json_schema
from trl import GRPOConfig, GRPOTrainer

from restock.agent.prompt import TOOL_SPECS
from restock.agent.tokens import tokenizer_counter
from restock.agent.training import Rollout, Setup, drifting, rewards, rows
from restock.agent.world import TRAINING, Release
from restock.reward import RewardConfig
from restock.saleor.client import SaleorClient
from restock.saleor.runtime import Runtime, api_url
from restock.schema.fetch import load_schema
from restock.tasks.cli import served_version
from restock.tasks.task import read_tasks

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/train.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--out", type=Path, default=Path("data/models/agent"))
    parser.add_argument("--release", default="3.20")
    parser.add_argument("--trained-on", default="3.20", help="version the model is told it knows")
    parser.add_argument("--changed", type=float, default=0.0, help="share of later versions")
    parser.add_argument(
        "--on-task",
        type=float,
        default=0.5,
        help="share of the later versions with a breaking change in which one hits the task",
    )
    parser.add_argument("--limit", type=int, default=None, help="use at most N tasks")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-completion", type=int, default=3072)
    parser.add_argument("--max-calls", type=int, default=6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--merge", action="store_true", help="also save merged weights for serving")
    parser.add_argument("--data", type=Path, default=Path("data"))
    return parser.parse_args()


def check_tool_parity(rollout: Rollout) -> None:
    """Stop if the model would be shown other tools in training than in evaluation."""
    for spec in TOOL_SPECS:
        name = spec["function"]["name"]
        derived = get_json_schema(getattr(rollout, name))
        if derived != spec:
            raise SystemExit(
                f"tool {name!r} differs between training and evaluation:\n"
                f"  training:   {json.dumps(derived)}\n  evaluation: {json.dumps(spec)}"
            )


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    client = SaleorClient(api_url(args.release), Runtime(args.data).token(), timeout=120)
    served = served_version(client)
    release = Release.from_sdl(served, load_schema(served))

    tasks = read_tasks(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rollouts = (args.out / "rollouts.jsonl").open("a", encoding="utf-8")

    def log(record: dict) -> None:
        rollouts.write(json.dumps(record, ensure_ascii=False) + "\n")
        rollouts.flush()

    setup = Setup(
        tasks={task.id: task for task in tasks},
        client=client,
        world_of=drifting(release, replace(TRAINING, changed=args.changed, on_task=args.on_task)),
        trained_on=args.trained_on,
        counter=tokenizer_counter(args.model),
        config=RewardConfig(),
        max_calls=args.max_calls,
        log=log,
    )
    check_tool_parity(Rollout(setup))

    config = GRPOConfig(
        output_dir=str(args.out / "checkpoints"),
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=args.batch_size,
        # One optimiser step per request: all of its rollouts, and only those.
        gradient_accumulation_steps=args.num_generations // args.batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion,
        max_tool_calling_iterations=args.max_calls,
        max_steps=args.max_steps,
        temperature=args.temperature,
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=1,
        save_steps=100,
        bf16=True,
        report_to=[],
        seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=rewards,
        args=config,
        train_dataset=Dataset.from_list(rows(tasks, seed=args.seed)),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS,
        ),
        environment_factory=lambda: Rollout(setup),
    )
    trainer.train()

    adapter = args.out / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    print(f"adapter -> {adapter}")
    if args.merge:
        merged = args.out / "merged"
        trainer.model.merge_and_unload().save_pretrained(str(merged))
        tokenizer.save_pretrained(str(merged))
        print(f"merged  -> {merged}")
    rollouts.close()
    client.close()


if __name__ == "__main__":
    main()
