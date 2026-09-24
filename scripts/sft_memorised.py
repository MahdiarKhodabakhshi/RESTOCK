#!/usr/bin/env python3
"""LoRA SFT of Qwen3-8B on the memorised-only chat examples.

Run under Slurm (GPU watchdog kills non-Slurm GPU work):

    sbatch scripts/sft_memorised.sh
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sft/memorised_3.20.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--out", type=Path, default=Path("data/models/memorised-3.20"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--assistant-only",
        action="store_true",
        help="train only on assistant turns, including tool calls",
    )
    return parser.parse_args()


def merge_epoch_checkpoints(base: str, out: Path, tokenizer) -> None:
    """Merge each epoch checkpoint into ``out/epoch-N/merged``."""
    checkpoints = sorted(
        (out / "checkpoints").glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[1]),
    )
    if not checkpoints:
        return
    for epoch, checkpoint in enumerate(checkpoints, start=1):
        target = out / f"epoch-{epoch}" / "merged"
        model = AutoModelForCausalLM.from_pretrained(
            base, dtype="bfloat16", attn_implementation="sdpa", trust_remote_code=True
        )
        merged = PeftModel.from_pretrained(model, str(checkpoint)).merge_and_unload()
        merged.save_pretrained(str(target))
        tokenizer.save_pretrained(str(target))
        print(f"epoch {epoch} -> {target}")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype="bfloat16",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )

    dataset = load_dataset("json", data_files=str(args.data), split="train")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        logging_steps=10,
        save_strategy="epoch",
        bf16=True,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=not args.assistant_only,
        assistant_only_loss=args.assistant_only,
        dataset_kwargs={"skip_prepare_dataset": False},
        report_to=[],
        seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()

    adapter = args.out / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))

    # Merge for vLLM serving without runtime LoRA.
    merged = trainer.model.merge_and_unload()
    merged_dir = args.out / "merged"
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"adapter -> {adapter}")
    print(f"merged  -> {merged_dir}")

    # One merged copy per epoch, so the development split can choose the epoch.
    del trainer, model, merged
    gc.collect()
    torch.cuda.empty_cache()
    merge_epoch_checkpoints(args.model, args.out, tokenizer)


if __name__ == "__main__":
    main()
