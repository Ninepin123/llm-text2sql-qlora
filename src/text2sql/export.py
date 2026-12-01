"""Merge the LoRA adapter into the base model and prepare local deployments.

Writes ``outputs/<run_name>/merged`` (fp16), an Ollama ``Modelfile`` template,
and prints the llama.cpp GGUF conversion commands (without running them).
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch

from .config import PipelineConfig, load_config, setup_logging

logger = logging.getLogger(__name__)

GGUF_INSTRUCTIONS = """To convert the merged model to GGUF and quantize for Ollama / llama.cpp:

    # 1. Get llama.cpp and convert (adjust paths to your clone)
    git clone https://github.com/ggml-org/llama.cpp
    python llama.cpp/convert_hf_to_gguf.py {merged_dir} --outfile {model_name}.gguf --outtype q8_0

    # 2. (optional) quantize further
    llama.cpp/llama-quantize {model_name}.gguf {model_name}-q4_k_m.gguf q4_k_m

    # 3. Import into Ollama (uses the Modelfile written next to the merged model)
    ollama create {model_tag} -f {modelfile_path}
    ollama run {model_tag}
"""


def _write_modelfile(cfg: PipelineConfig) -> Path:
    """Write an Ollama Modelfile next to the merged model."""
    path = cfg.merged_path / "Modelfile"
    cfg.merged_path.mkdir(parents=True, exist_ok=True)
    model_tag = f"text2sql-{cfg.run_name}"
    content = (
        f"# Ollama Modelfile for {cfg.run_name} (run from this directory:\n"
        f"#   ollama create {model_tag} -f Modelfile)\n"
        "FROM .\n"
        'TEMPLATE """{{ .System }}\n\n'
        "### Schema\n{{ if .Prompt }}{{ .Prompt }}{{ end }}\n\n"
        '### Question\n"""\n'
        "PARAMETER temperature 0\n"
        'PARAMETER stop "<|im_end|>"\n'
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def run(cfg: PipelineConfig, push_to_hub: str | None = None) -> Path:
    """Merge the adapter into the fp16 base model and save it.

    Args:
        cfg: Pipeline config; the adapter must exist at ``outputs/<run_name>/adapter``.
        push_to_hub: Optional HF repo id; requires ``HF_TOKEN`` in the environment.

    Returns:
        The merged model directory ``outputs/<run_name>/merged``.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not cfg.adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found: {cfg.adapter_path}. Train first.")

    logger.info("Loading base model %s in fp16 (no quantization)", cfg.model_name)
    device_map = "auto" if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa",
        device_map=device_map,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    logger.info("Merging adapter from %s", cfg.adapter_path)
    model = PeftModel.from_pretrained(model, str(cfg.adapter_path))
    model = model.merge_and_unload()

    cfg.merged_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(cfg.merged_path))
    tokenizer.save_pretrained(str(cfg.merged_path))
    logger.info("Saved merged model -> %s", cfg.merged_path)

    modelfile = _write_modelfile(cfg)
    logger.info("Wrote Ollama Modelfile -> %s", modelfile)

    if push_to_hub:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("--push-to-hub requires the HF_TOKEN environment variable")
        logger.info("Pushing merged model to the HF Hub as %s", push_to_hub)
        model.push_to_hub(push_to_hub, token=token)
        tokenizer.push_to_hub(push_to_hub, token=token)

    print(
        GGUF_INSTRUCTIONS.format(
            merged_dir=cfg.merged_path,
            model_name=cfg.run_name,
            model_tag=f"text2sql-{cfg.run_name}",
            modelfile_path=modelfile,
        )
    )
    return cfg.merged_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Merge the LoRA adapter for deployment")
    parser.add_argument("--config", required=True, type=Path, help="Path to configs/<name>.yaml")
    parser.add_argument(
        "--push-to-hub",
        default=None,
        metavar="REPO_ID",
        help="HF repo id to push the merged model (requires HF_TOKEN)",
    )
    args = parser.parse_args()
    run(load_config(args.config), push_to_hub=args.push_to_hub)


if __name__ == "__main__":
    main()
