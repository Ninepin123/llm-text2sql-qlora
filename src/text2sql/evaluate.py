"""Generation-based evaluation of the base vs fine-tuned model on the test set."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import PipelineConfig, load_config, setup_logging
from .data import build_prompt_messages, load_jsonl
from .sql_eval import exact_match, execution_match, extract_sql, is_executable, score_predictions

logger = logging.getLogger(__name__)

SAMPLE_ROWS = 50  # rows of predictions kept in the committable reports/ sample


def generate_predictions(
    cfg: PipelineConfig, rows: list[dict[str, Any]], adapter_path: Path | None
) -> list[str]:
    """Batched greedy generation of SQL for each row's prompt.

    Args:
        cfg: Pipeline config (``eval_batch_size``, ``eval_max_new_tokens``).
        rows: Rows with ``question`` and ``context``.
        adapter_path: Optional LoRA adapter directory (None = base model).

    Returns:
        Raw model outputs (one string per row).
    """
    import torch
    from transformers import set_seed

    from .modeling import load_model_and_tokenizer

    set_seed(cfg.seed)
    adapter_arg = str(adapter_path) if adapter_path else None
    model, tokenizer = load_model_and_tokenizer(cfg, adapter_path=adapter_arg)
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(
            build_prompt_messages(row["question"], row["context"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]

    outputs: list[str] = []
    for start in tqdm(range(0, len(prompts), cfg.eval_batch_size), desc="generate", unit="batch"):
        batch = prompts[start : start + cfg.eval_batch_size]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=cfg.eval_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[:, encoded["input_ids"].shape[1]:]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return outputs


def run(cfg: PipelineConfig, variant: str = "base", limit: int | None = None) -> Path:
    """Evaluate one variant and write metrics + predictions.

    Args:
        cfg: Pipeline config.
        variant: ``"base"`` for the raw model, ``"finetuned"`` for
            ``outputs/<run_name>/adapter``.
        limit: Optional number of test rows to evaluate.

    Returns:
        Path to the written metrics JSON in ``reports/<run_name>/``.
    """
    rows = load_jsonl(cfg.test_file)
    if limit is not None:
        rows = rows[:limit]
    logger.info("Evaluating variant=%s on %d test rows", variant, len(rows))

    adapter_path = cfg.adapter_path if variant == "finetuned" else None
    raw_outputs = generate_predictions(cfg, rows, adapter_path)

    predictions: list[dict[str, Any]] = []
    for row, raw in zip(rows, raw_outputs, strict=False):
        pred = extract_sql(raw)
        predictions.append(
            {
                "question": row["question"],
                "context": row["context"],
                "gold": row["answer"],
                "pred": pred,
                "exact": exact_match(pred, row["answer"]),
                "executable": is_executable(pred, row["context"]),
                "exec_match": execution_match(pred, row["answer"], row["context"]),
            }
        )

    metrics = score_predictions(predictions)
    metrics["variant"] = variant
    metrics["model_name"] = cfg.model_name
    metrics["adapter"] = f"outputs/{cfg.run_name}/adapter" if adapter_path else None
    logger.info(
        "variant=%s exact=%.3f executable=%.3f execution_acc=%.3f",
        variant,
        metrics["exact_match"],
        metrics["executable"],
        metrics["execution_accuracy"],
    )

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.reports_dir / f"metrics_{variant}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Full predictions are a large artifact -> outputs/; first rows -> reports/.
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
    full_path = cfg.outputs_dir / f"predictions_{variant}.jsonl"
    with open(full_path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    sample_path = cfg.reports_dir / f"predictions_{variant}.jsonl"
    with open(sample_path, "w", encoding="utf-8") as f:
        for p in predictions[:SAMPLE_ROWS]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    logger.info("Wrote %s, %s and %s", metrics_path, full_path, sample_path)
    return metrics_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Evaluate base vs fine-tuned model")
    parser.add_argument("--config", required=True, type=Path, help="Path to configs/<name>.yaml")
    parser.add_argument("--variant", choices=["base", "finetuned"], default="base")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows")
    args = parser.parse_args()
    run(load_config(args.config), variant=args.variant, limit=args.limit)


if __name__ == "__main__":
    main()
