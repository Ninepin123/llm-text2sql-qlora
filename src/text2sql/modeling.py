"""Model loading: quantized base model, chat tokenizer, optional LoRA adapter."""

from __future__ import annotations

import logging

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import PipelineConfig

logger = logging.getLogger(__name__)


def resolve_compute_dtype() -> torch.dtype:
    """Pick the compute dtype for the current device.

    bf16 on Ampere+ GPUs, fp16 on older GPUs (e.g. T4), float32 on CPU.
    """
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model_and_tokenizer(
    cfg: PipelineConfig,
    adapter_path: str | None = None,
    for_training: bool = False,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load the base model (optionally 4-bit NF4) and its chat tokenizer.

    Args:
        cfg: Pipeline config (``model_name``, ``load_in_4bit``).
        adapter_path: Optional LoRA adapter directory to attach on top.
        for_training: ``True`` prepares for SFT (padding right, cache off);
            ``False`` prepares for generation (padding left).

    Returns:
        ``(model, tokenizer)`` with the model on the best available device.
    """
    compute_dtype = resolve_compute_dtype()
    use_4bit = cfg.load_in_4bit and torch.cuda.is_available()
    logger.info(
        "Loading %s (dtype=%s, 4bit=%s, adapter=%s)",
        cfg.model_name,
        compute_dtype,
        use_4bit,
        adapter_path,
    )

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        dtype=compute_dtype,
        quantization_config=quantization_config,
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" if for_training else "left"

    if adapter_path is not None:
        logger.info("Attaching LoRA adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)

    if for_training:
        model.config.use_cache = False
    else:
        model.config.use_cache = True
    return model, tokenizer
