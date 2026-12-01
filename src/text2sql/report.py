"""Assemble reports/<run_name>/results.md comparing base vs fine-tuned model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .config import PipelineConfig, load_config, setup_logging
from .data import load_jsonl

logger = logging.getLogger(__name__)

METRIC_KEYS = [
    ("exact_match", "Exact match"),
    ("executable", "Executable"),
    ("execution_accuracy", "Execution accuracy"),
]
MAX_EXAMPLES = 5


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_cell(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.3f}"
    return str(value)


def _plot_comparison(base: dict[str, Any], finetuned: dict[str, Any], out_path: Path) -> None:
    labels = [label for _, label in METRIC_KEYS]
    base_vals = [base.get(key, 0.0) for key, _ in METRIC_KEYS]
    ft_vals = [finetuned.get(key, 0.0) for key, _ in METRIC_KEYS]

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - width / 2 for i in x], base_vals, width, label="base")
    ax.bar([i + width / 2 for i in x], ft_vals, width, label="fine-tuned")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate")
    ax.set_title("Base vs fine-tuned")
    for i, (b, f) in enumerate(zip(base_vals, ft_vals, strict=False)):
        ax.text(i - width / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=9)
        ax.text(i + width / 2, f + 0.02, f"{f:.2f}", ha="center", fontsize=9)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _improvement_examples(cfg: PipelineConfig) -> list[dict[str, Any]]:
    """Examples where the base model was wrong and the fine-tuned model is right."""
    base_path = cfg.outputs_dir / "predictions_base.jsonl"
    ft_path = cfg.outputs_dir / "predictions_finetuned.jsonl"
    if not base_path.exists() or not ft_path.exists():
        return []
    base_rows = load_jsonl(base_path)
    ft_rows = load_jsonl(ft_path)

    examples: list[dict[str, Any]] = []
    for base, finetuned in zip(base_rows, ft_rows, strict=False):
        if len(examples) >= MAX_EXAMPLES:
            break

        def ok(row: dict[str, Any]) -> bool:
            if row.get("exec_match") is not None:
                return bool(row["exec_match"])
            return bool(row.get("exact"))

        base_right = ok(base)
        ft_right = ok(finetuned)
        if base_right or not ft_right:
            continue
        examples.append(
            {
                "question": finetuned["question"],
                "gold": finetuned["gold"],
                "base_pred": base["pred"],
                "finetuned_pred": finetuned["pred"],
            }
        )
    return examples


def run(cfg: PipelineConfig) -> Path:
    """Write ``reports/<run_name>/results.md`` plus ``metrics_comparison.png``."""
    base = _read_json(cfg.reports_dir / "metrics_base.json")
    finetuned = _read_json(cfg.reports_dir / "metrics_finetuned.json")
    summary = _read_json(cfg.reports_dir / "train_summary.json")
    if base is None or finetuned is None:
        raise FileNotFoundError(
            f"Missing metrics files in {cfg.reports_dir}; run the evaluation steps first."
        )

    chart_path = cfg.reports_dir / "metrics_comparison.png"
    _plot_comparison(base, finetuned, chart_path)

    lines: list[str] = []
    lines.append(f"# Results: {cfg.run_name}")
    lines.append("")
    lines.append(f"- Model: `{cfg.model_name}` (QLoRA adapter `outputs/{cfg.run_name}/adapter`)")
    test_path = f"data/processed/{cfg.run_name}/test.jsonl"
    lines.append(f"- Test set: {finetuned.get('n', '?')} examples from `{test_path}`")
    lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append("| Metric | base | fine-tuned | Δ |")
    lines.append("|---|---|---|---|")
    for key, label in METRIC_KEYS:
        b = base.get(key)
        f = finetuned.get(key)
        delta = (f - b) if isinstance(b, (int, float)) and isinstance(f, (int, float)) else None
        delta_str = f"{delta:+.3f}" if delta is not None else "-"
        lines.append(f"| {label} | {_fmt_cell(b)} | {_fmt_cell(f)} | {delta_str} |")
    lines.append("")
    lines.append("![metrics comparison](metrics_comparison.png)")
    lines.append("")

    if summary:
        lines.append("## Training summary")
        lines.append("")
        hyper = summary.get("hyperparameters", {})
        lines.append(
            f"- Runtime: {summary.get('runtime_seconds', '?')} s, "
            f"peak GPU memory: {summary.get('peak_gpu_memory_allocated_mb', '?')} MB"
        )
        lines.append(
            f"- Trainable parameters: {summary.get('trainable_parameters', '?'):,}"
            f" ({summary.get('trainable_percent', '?')}%)"
            if isinstance(summary.get("trainable_parameters"), int)
            else "- Trainable parameters: n/a"
        )
        lines.append(
            f"- LoRA: r={hyper.get('lora_r')}, alpha={hyper.get('lora_alpha')}, "
            f"dropout={hyper.get('lora_dropout')}; lr={hyper.get('learning_rate')}, "
            f"epochs={hyper.get('num_train_epochs')}, max_steps={hyper.get('max_steps')}"
        )
        lines.append(f"- Final train loss: {summary.get('final_train_loss')}, "
                     f"final eval loss: {summary.get('final_eval_loss')}")
        lines.append("")
        lines.append("![loss curve](loss_curve.png)")
        lines.append("")

    examples = _improvement_examples(cfg)
    if examples:
        lines.append("## Examples the fine-tuned model fixed")
        lines.append("")
        for i, ex in enumerate(examples, 1):
            lines.append(f"**{i}. {ex['question']}**")
            lines.append("")
            lines.append(f"- gold: `{ex['gold']}`")
            lines.append(f"- base: `{ex['base_pred'] or '(empty)'}`")
            lines.append(f"- fine-tuned: `{ex['finetuned_pred'] or '(empty)'}`")
            lines.append("")

    out_path = cfg.reports_dir / "results.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Wrote %s and %s", out_path, chart_path)
    return out_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Generate the results.md comparison report")
    parser.add_argument("--config", required=True, type=Path, help="Path to configs/<name>.yaml")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
