"""Dataset preparation and the single source of truth for prompts.

The prompt built here is used verbatim by training, evaluation and the Gradio
app, so the model sees exactly the same format at every stage.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

from .config import PipelineConfig, load_config, setup_logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a database schema and a question, "
    "write one SQLite query that answers the question. Reply with the SQL query only."
)


def build_prompt_messages(question: str, context: str) -> list[dict[str, str]]:
    """Build the chat messages used for every text2sql interaction.

    Args:
        question: The natural-language question.
        context: One or more ``CREATE TABLE`` statements describing the schema.

    Returns:
        A list of ``{"role": ..., "content": ...}`` message dicts (system + user).
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"### Schema\n{context}\n\n### Question\n{question}"},
    ]


def to_prompt_completion(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw dataset row to TRL's conversational prompt-completion format.

    The loss is computed on the assistant completion only (see ``train.py``).

    Args:
        row: A dict with ``question``, ``context`` and ``answer`` keys.

    Returns:
        ``{"prompt": [system, user], "completion": [assistant]}``.
    """
    return {
        "prompt": build_prompt_messages(row["question"], row["context"]),
        "completion": [{"role": "assistant", "content": row["answer"]}],
    }


def split_rows(
    rows: list[dict[str, Any]], n_test: int, n_val: int, n_train: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rows into (train, val, test).

    The list is shuffled once with ``random.Random(seed)``; the first ``n_test``
    rows become the test set, the next ``n_val`` rows the validation set and the
    first ``n_train`` rows of the remainder the training set.

    Args:
        rows: Rows to split (not mutated).
        n_test: Test set size.
        n_val: Validation set size.
        n_train: Training set size (capped at what remains).
        seed: Shuffle seed.

    Returns:
        ``(train, val, test)`` as new lists of dicts.
    """
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)

    test = shuffled[:n_test]
    val = shuffled[n_test : n_test + n_val]
    rest = shuffled[n_test + n_val :]
    train = rest[: min(n_train, len(rest))]

    if len(train) < n_train:
        logger.warning("Requested %d train rows but only %d available", n_train, len(train))
    return train, val, test


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write rows as UTF-8 JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read rows from a UTF-8 JSONL file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare_splits(cfg: PipelineConfig) -> dict[str, Path]:
    """Download the dataset, split it, write ``data/processed/<run_name>/{train,val,test}.jsonl``.

    Args:
        cfg: Pipeline config.

    Returns:
        Mapping of split name to written file path.
    """
    # Imported lazily so tests can import this module without `datasets`.
    from datasets import load_dataset

    logger.info("Loading dataset %s", cfg.dataset_name)
    ds = load_dataset(cfg.dataset_name, split="train")
    rows = [dict(r) for r in ds]
    logger.info("Dataset loaded: %d rows, columns=%s", len(rows), sorted(rows[0]))

    train, val, test = split_rows(rows, cfg.n_test, cfg.n_val, cfg.n_train, cfg.seed)

    paths = {
        "train": save_jsonl(train, cfg.train_file),
        "val": save_jsonl(val, cfg.val_file),
        "test": save_jsonl(test, cfg.test_file),
    }
    for _name, split in paths.items():
        logger.info("Wrote %s rows -> %s", len(load_jsonl(split)), split)
    return paths


def load_training_records(path: str | Path) -> list[dict[str, Any]]:
    """Load a processed split and map it to TRL prompt-completion records."""
    return [to_prompt_completion(row) for row in load_jsonl(path)]


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Write deterministic train/val/test splits")
    parser.add_argument("--config", required=True, type=Path, help="Path to configs/<name>.yaml")
    args = parser.parse_args()
    prepare_splits(load_config(args.config))


if __name__ == "__main__":
    main()
