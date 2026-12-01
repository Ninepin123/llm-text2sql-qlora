"""text2sql: QLoRA fine-tuning of small instruct LLMs for Text-to-SQL."""

from __future__ import annotations

from .data import build_prompt_messages, to_prompt_completion

__version__ = "0.1.0"

__all__ = ["build_prompt_messages", "to_prompt_completion", "__version__"]
