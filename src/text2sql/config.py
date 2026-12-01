"""Typed configuration for the text2sql pipeline.

Configs live in ``configs/*.yaml`` and are loaded into a :class:`PipelineConfig`
dataclass. Unknown keys raise a ``ValueError`` so typos fail loudly.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging() -> None:
    """Configure concise root logging for CLI entry points."""
    logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)


@dataclass(frozen=True)
class PipelineConfig:
    """All knobs for one experiment run.

    Attributes:
        run_name: Sub-directory name under ``outputs/`` and ``reports/``.
        model_name: HF model id of the base instruct model.
        dataset_name: HF dataset id with a single ``train`` split.
        seed: Global seed for data splits and training.
        load_in_4bit: Quantize the base model with NF4 (QLoRA) when CUDA is available.
        n_train: Number of training rows kept after carving out val/test.
        n_val: Number of validation rows.
        n_test: Number of test rows.
        max_steps: Training steps; ``-1`` means use ``num_train_epochs`` instead.
        num_train_epochs: Epochs (ignored when ``max_steps >= 0``).
        per_device_train_batch_size: Micro batch size.
        gradient_accumulation_steps: Gradient accumulation.
        learning_rate: Peak learning rate for the LoRA parameters.
        lr_scheduler_type: LR scheduler name (transformers naming).
        warmup_ratio: Fraction of steps used for warmup.
        logging_steps: Steps between training log entries.
        eval_steps: Steps between validation-set evaluations.
        max_length: Max tokenized sequence length for SFT.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha.
        lora_dropout: LoRA dropout.
        eval_batch_size: Batch size for generation-based evaluation.
        eval_max_new_tokens: Generation budget for evaluation.
        num_workers: DataLoader workers (keep 0 on Windows).
        report_to: Tracker backend ("none", "tensorboard" or "wandb").
    """

    run_name: str
    model_name: str
    load_in_4bit: bool = True
    dataset_name: str = "b-mc2/sql-create-context"
    seed: int = 42

    n_train: int = 200
    n_val: int = 20
    n_test: int = 20

    max_steps: int = -1
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    eval_steps: int = 100
    max_length: int = 512

    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05

    eval_batch_size: int = 8
    eval_max_new_tokens: int = 128
    num_workers: int = 0
    report_to: str = "none"

    # ---------------------------------------------------------------- paths --
    @property
    def outputs_dir(self) -> Path:
        return REPO_ROOT / "outputs" / self.run_name

    @property
    def reports_dir(self) -> Path:
        return REPO_ROOT / "reports" / self.run_name

    @property
    def adapter_path(self) -> Path:
        return self.outputs_dir / "adapter"

    @property
    def merged_path(self) -> Path:
        return self.outputs_dir / "merged"

    @property
    def processed_dir(self) -> Path:
        # Per-run directory: smoke and local runs use different split sizes, and the
        # pipeline skips steps whose outputs exist, so a shared path would silently
        # reuse the wrong splits.
        return REPO_ROOT / "data" / "processed" / self.run_name

    @property
    def train_file(self) -> Path:
        return self.processed_dir / "train.jsonl"

    @property
    def val_file(self) -> Path:
        return self.processed_dir / "val.jsonl"

    @property
    def test_file(self) -> Path:
        return self.processed_dir / "test.jsonl"

    def to_dict(self) -> dict:
        """Return the config as a plain dict (safe to JSON-serialize)."""
        return asdict(self)


def load_config(path: str | Path) -> PipelineConfig:
    """Load a YAML config file into a :class:`PipelineConfig`.

    Unknown keys raise ``ValueError``; missing keys fall back to dataclass defaults.

    Args:
        path: Path to a YAML file such as ``configs/local.yaml``.

    Returns:
        The validated config.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}: {path}")

    known = {f.name for f in fields(PipelineConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {unknown}. Known keys: {sorted(known)}")

    cfg = PipelineConfig(**raw)
    if not cfg.run_name or not cfg.model_name:
        raise ValueError(f"'run_name' and 'model_name' are required: {path}")
    if min(cfg.n_train, cfg.n_val, cfg.n_test) <= 0:
        raise ValueError(f"n_train/n_val/n_test must be positive: {path}")
    if cfg.max_steps == 0 or cfg.max_steps < -1:
        raise ValueError(f"max_steps must be -1 (use epochs) or a positive number: {path}")
    return cfg
