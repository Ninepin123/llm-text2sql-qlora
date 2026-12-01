"""End-to-end orchestrator: data -> eval base -> train -> eval finetuned -> report.

Each step is skipped when its outputs already exist, unless ``--force`` is
passed. Use ``--steps`` to run a subset, e.g. ``--steps data,train``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import PipelineConfig, load_config, setup_logging

logger = logging.getLogger(__name__)

STEP_ORDER = ["data", "eval_base", "train", "eval_finetuned", "report"]


def _step_done(cfg: PipelineConfig, step: str) -> bool:
    """Whether a step's outputs already exist."""
    checks = {
        "data": [cfg.train_file, cfg.val_file, cfg.test_file],
        "eval_base": [cfg.reports_dir / "metrics_base.json"],
        "train": [cfg.adapter_path / "adapter_config.json"],
        "eval_finetuned": [cfg.reports_dir / "metrics_finetuned.json"],
        "report": [cfg.reports_dir / "results.md"],
    }
    return all(p.exists() for p in checks[step])


def _clean(cfg: PipelineConfig, step: str) -> None:
    """Remove a step's marker outputs so it re-runs."""
    removals = {
        "data": [cfg.train_file, cfg.val_file, cfg.test_file],
        "eval_base": [cfg.reports_dir / "metrics_base.json"],
        "train": [cfg.adapter_path],
        "eval_finetuned": [cfg.reports_dir / "metrics_finetuned.json"],
        "report": [cfg.reports_dir / "results.md"],
    }
    for path in removals[step]:
        if path.is_dir():
            for child in sorted(path.rglob("*"), reverse=True):
                child.unlink(missing_ok=True)
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def run_pipeline(cfg: PipelineConfig, steps: list[str] | None = None, force: bool = False) -> None:
    """Run the requested steps in order, skipping completed ones."""
    steps = steps or list(STEP_ORDER)
    unknown = sorted(set(steps) - set(STEP_ORDER))
    if unknown:
        raise ValueError(f"Unknown steps {unknown}; available: {STEP_ORDER}")

    for step in STEP_ORDER:
        if step not in steps:
            continue
        if _step_done(cfg, step) and not force:
            logger.info("[skip] %s (outputs already exist; use --force to re-run)", step)
            continue
        if step == "eval_finetuned" and not cfg.adapter_path.exists():
            raise FileNotFoundError(
                f"Adapter {cfg.adapter_path} not found - run the 'train' step first."
            )
        if force:
            _clean(cfg, step)
        logger.info("[run ] %s", step)
        _run_step(cfg, step)
        logger.info("[done] %s", step)


def _run_step(cfg: PipelineConfig, step: str) -> None:
    """Execute one step (heavy modules imported only when actually needed)."""
    if step == "data":
        from .data import prepare_splits

        prepare_splits(cfg)
    elif step in {"eval_base", "eval_finetuned"}:
        from .evaluate import run as run_eval

        run_eval(cfg, variant="base" if step == "eval_base" else "finetuned")
    elif step == "train":
        from .train import run as run_train

        run_train(cfg)
    elif step == "report":
        from .report import run as run_report

        run_report(cfg)
    else:  # pragma: no cover - guarded by validation above
        raise ValueError(f"Unknown step: {step}")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run the full text2sql pipeline")
    parser.add_argument("--config", required=True, type=Path, help="Path to configs/<name>.yaml")
    parser.add_argument(
        "--steps",
        default=None,
        help=f"Comma-separated subset of {','.join(STEP_ORDER)} (default: all)",
    )
    parser.add_argument("--force", action="store_true", help="Re-run steps even if outputs exist")
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(",")] if args.steps else None
    run_pipeline(load_config(args.config), steps=steps, force=args.force)


if __name__ == "__main__":
    main()
