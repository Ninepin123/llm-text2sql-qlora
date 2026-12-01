"""Gradio demo: schema + question -> SQL -> result table on a synthetic sample DB.

Run from the repo root:

    python app/app.py [--base Qwen/Qwen2.5-0.5B-Instruct] [--adapter outputs/<run>/adapter]

The model is loaded lazily on the first click so the UI opens instantly.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(REPO_ROOT / "src"))

from text2sql.config import PipelineConfig, setup_logging  # noqa: E402
from text2sql.data import build_prompt_messages  # noqa: E402
from text2sql.sql_eval import (  # noqa: E402
    build_schema_db,
    extract_literals,
    extract_sql,
    fill_synthetic_rows,
)

logger = logging.getLogger(__name__)

EXAMPLE_SCHEMA = (
    "CREATE TABLE department (\n"
    "    name VARCHAR,\n"
    "    creation VARCHAR,\n"
    "    budget_in_billions VARCHAR,\n"
    "    num_employees INTEGER\n"
    ");\n"
    "CREATE TABLE head (\n"
    "    name VARCHAR,\n"
    "    born_state VARCHAR,\n"
    "    age VARCHAR\n"
    ");"
)
EXAMPLE_QUESTION = "List the name and age of each head ordered by age."

MAX_RESULT_ROWS = 20
MAX_RESULT_COLS = 8

_STATE: dict[str, object] = {"model": None, "tokenizer": None}


def _load_model(base: str, adapter: str | None):
    """Load the model once; cached in ``_STATE``."""
    if _STATE["model"] is None:
        import torch

        from text2sql.modeling import load_model_and_tokenizer

        cfg = PipelineConfig(run_name="app", model_name=base)
        model, tokenizer = load_model_and_tokenizer(
            cfg, adapter_path=adapter if adapter else None, for_training=False
        )
        if torch.cuda.is_available():
            model = model.to("cuda")
        model.eval()
        _STATE["model"], _STATE["tokenizer"] = model, tokenizer
    return _STATE["model"], _STATE["tokenizer"]


def predict(
    schema: str, question: str, base: str, adapter: str | None
) -> tuple[str, list[list[str]]]:
    """Generate SQL for the question and run it on a synthetic sample database."""
    import torch

    model, tokenizer = _load_model(base, adapter)
    prompt = tokenizer.apply_chat_template(
        build_prompt_messages(question, schema), tokenize=False, add_generation_prompt=True
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0, encoded["input_ids"].shape[1]:]
    sql = extract_sql(tokenizer.decode(new_tokens, skip_special_tokens=True))

    if not sql:
        return "(the model returned no SQL)", []

    try:
        conn = build_schema_db(schema)
        fill_synthetic_rows(
            conn,
            schema,
            literals=extract_literals(sql),
            rows_per_table=30,
            rng=random.Random(0),
        )
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []][:MAX_RESULT_COLS]
        fetched = cursor.fetchall()[:MAX_RESULT_ROWS]
        rows = [[str(v) for v in row[:MAX_RESULT_COLS]] for row in fetched]
    except Exception as exc:  # noqa: BLE001 - surface any SQL/db error to the UI
        return sql, [[f"(execution failed: {exc})"]]

    table: list[list[str]] = ([columns] if columns else []) + rows
    return sql, table


def build_demo(base: str, adapter: str | None):
    """Build the Gradio interface."""
    import gradio as gr

    with gr.Blocks(title="text2sql QLoRA demo") as demo:
        gr.Markdown("# Text-to-SQL demo\nSchema + question -> SQL, run on a synthetic sample DB.")
        with gr.Row():
            schema_box = gr.Textbox(
                label="Schema (CREATE TABLE statements)", value=EXAMPLE_SCHEMA, lines=10
            )
            question_box = gr.Textbox(label="Question", value=EXAMPLE_QUESTION, lines=2)
        btn = gr.Button("Generate SQL", variant="primary")
        sql_box = gr.Textbox(label="Generated SQL", lines=3, interactive=False)
        result_table = gr.Dataframe(label="Result on synthetic sample data (30 rows/table)")
        btn.click(
            predict,
            inputs=[schema_box, question_box, gr.State(base), gr.State(adapter)],
            outputs=[sql_box, result_table],
        )
    return demo


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Text-to-SQL Gradio demo")
    parser.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct", help="Base model id")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(args.base, args.adapter)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
