"""QLoRA fine-tuning with TRL's SFTTrainer (completion-only loss)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .config import PipelineConfig, load_config, setup_logging
from .data import load_training_records

logger = logging.getLogger(__name__)


def _plot_loss_curve(log_history: list[dict], out_path: Path) -> None:
    """Plot train (and eval) loss over steps."""
    train = [(e["step"], e["loss"]) for e in log_history if "loss" in e]
    eval = [(e["step"], e["eval_loss"]) for e in log_history if "eval_loss" in e]

    fig, ax = plt.subplots(figsize=(7, 4))
    if train:
        steps, losses = zip(*train, strict=False)
        ax.plot(steps, losses, label="train loss", linewidth=1.5)
    if eval:
        steps, losses = zip(*eval, strict=False)
        ax.plot(steps, losses, label="eval loss", linewidth=1.5, marker="o")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Training / evaluation loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(cfg: PipelineConfig) -> Path:
    """Run QLoRA training; save the adapter and reports.

    Returns:
        The adapter directory ``outputs/<run_name>/adapter``.
    """
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    from .modeling import load_model_and_tokenizer

    set_seed(cfg.seed)
    start = time.perf_counter()

    train_records = load_training_records(cfg.train_file)
    val_records = load_training_records(cfg.val_file)
    logger.info(
        "Loaded %d train / %d val prompt-completion records", len(train_records), len(val_records)
    )

    model, tokenizer = load_model_and_tokenizer(cfg, for_training=True)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()

    # transformers 5.x only accepts warmup_steps, so derive it from the ratio.
    effective_batch = cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps
    if cfg.max_steps > 0:
        total_steps = cfg.max_steps
    else:
        total_steps = math.ceil(len(train_records) / effective_batch) * max(
            1, round(cfg.num_train_epochs)
        )
    warmup_steps = int(cfg.warmup_ratio * total_steps)

    sft_config = SFTConfig(
        output_dir=str(cfg.outputs_dir / "sft"),
        # Data: conversational prompt-completion records, loss on the completion only.
        max_length=cfg.max_length,
        packing=False,
        completion_only_loss=True,
        # Schedule.
        max_steps=cfg.max_steps,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=warmup_steps,
        # Logging / eval / saving: log and eval periodically, save nothing mid-run.
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="no",
        report_to=cfg.report_to,
        seed=cfg.seed,
        # Memory: gradient checkpointing, right-sized precision.
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        use_cache=False,
        bf16=bf16,
        fp16=cuda and not bf16,
        dataloader_num_workers=cfg.num_workers,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=Dataset.from_list(train_records),
        eval_dataset=Dataset.from_list(val_records),
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    logger.info(
        "Trainable parameters: %s (%.2f%% of %s)",
        f"{trainable:,}",
        100 * trainable / total,
        f"{total:,}",
    )

    trainer.train()

    # Save only the final adapter + tokenizer.
    cfg.adapter_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(cfg.adapter_path))
    tokenizer.save_pretrained(str(cfg.adapter_path))
    logger.info("Saved adapter -> %s", cfg.adapter_path)

    runtime = time.perf_counter() - start
    log_history = trainer.state.log_history

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.reports_dir / "log_history.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_history, f, indent=2)

    _plot_loss_curve(log_history, cfg.reports_dir / "loss_curve.png")

    train_losses = [e["loss"] for e in log_history if "loss" in e]
    eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]
    summary = {
        "run_name": cfg.run_name,
        "model_name": cfg.model_name,
        "runtime_seconds": round(runtime, 1),
        "peak_gpu_memory_allocated_mb": (
            round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0
        ),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": round(100 * trainable / total, 4),
        "steps": trainer.state.global_step,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_eval_loss": eval_losses[-1] if eval_losses else None,
        "hyperparameters": {
            "n_train": len(train_records),
            "n_val": len(val_records),
            "max_steps": cfg.max_steps,
            "num_train_epochs": cfg.num_train_epochs,
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "learning_rate": cfg.learning_rate,
            "lr_scheduler_type": cfg.lr_scheduler_type,
            "warmup_ratio": cfg.warmup_ratio,
            "warmup_steps": warmup_steps,
            "max_length": cfg.max_length,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "load_in_4bit": cfg.load_in_4bit,
            "seed": cfg.seed,
        },
    }
    summary_path = cfg.reports_dir / "train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Wrote %s, %s and %s", log_path.name, "loss_curve.png", summary_path.name)
    return cfg.adapter_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning (TRL SFTTrainer)")
    parser.add_argument("--config", required=True, type=Path, help="Path to configs/<name>.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
