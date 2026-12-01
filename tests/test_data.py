"""Tests for prompt building and deterministic data splits."""

from __future__ import annotations

from text2sql.data import (
    SYSTEM_PROMPT,
    build_prompt_messages,
    load_jsonl,
    save_jsonl,
    split_rows,
    to_prompt_completion,
)


def _fake_rows(n: int = 100) -> list[dict]:
    return [
        {"question": f"q{i}", "context": f"CREATE TABLE t{i} (a TEXT)", "answer": f"SELECT {i}"}
        for i in range(n)
    ]


class TestBuildPromptMessages:
    def test_roles_and_content(self):
        messages = build_prompt_messages("How many heads?", "CREATE TABLE head (age INTEGER)")
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPT
        assert messages[1]["content"] == (
            "### Schema\nCREATE TABLE head (age INTEGER)\n\n### Question\nHow many heads?"
        )

    def test_system_prompt_is_instruction_only(self):
        assert "SQL query only" in SYSTEM_PROMPT

    def test_to_prompt_completion(self):
        record = to_prompt_completion(
            {"question": "q", "context": "CREATE TABLE t (a TEXT)", "answer": "SELECT a FROM t"}
        )
        assert record["prompt"][0]["role"] == "system"
        assert record["prompt"][1]["role"] == "user"
        assert record["completion"] == [{"role": "assistant", "content": "SELECT a FROM t"}]


class TestSplitRows:
    def test_sizes(self):
        train, val, test = split_rows(_fake_rows(100), n_test=20, n_val=10, n_train=50, seed=42)
        assert (len(train), len(val), len(test)) == (50, 10, 20)

    def test_deterministic(self):
        rows = _fake_rows(100)
        first = split_rows(rows, n_test=20, n_val=10, n_train=50, seed=42)
        second = split_rows(rows, n_test=20, n_val=10, n_train=50, seed=42)
        assert first == second

    def test_disjoint_and_complete(self):
        rows = _fake_rows(60)
        train, val, test = split_rows(rows, n_test=10, n_val=10, n_train=40, seed=7)
        keys = (
            [r["question"] for r in train]
            + [r["question"] for r in val]
            + [r["question"] for r in test]
        )
        assert len(keys) == len(set(keys)) == 60

    def test_input_not_mutated(self):
        rows = _fake_rows(10)
        original = [r["question"] for r in rows]
        split_rows(rows, n_test=2, n_val=2, n_train=6, seed=1)
        assert [r["question"] for r in rows] == original

    def test_train_capped_at_remainder(self):
        train, val, test = split_rows(_fake_rows(30), n_test=10, n_val=10, n_train=100, seed=0)
        assert len(train) == 10

    def test_jsonl_roundtrip(self, tmp_path):
        rows = _fake_rows(3)
        path = save_jsonl(rows, tmp_path / "nested" / "rows.jsonl")
        assert path.exists()
        assert load_jsonl(path) == rows
