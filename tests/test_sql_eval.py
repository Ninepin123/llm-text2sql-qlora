"""Tests for the pure-Python SQL evaluation metrics (offline, no torch)."""

from __future__ import annotations

import random

from text2sql.sql_eval import (
    build_schema_db,
    exact_match,
    execution_match,
    extract_literals,
    extract_sql,
    fill_synthetic_rows,
    is_executable,
    normalize_sql,
    score_predictions,
)

CONTEXT = "CREATE TABLE t (a VARCHAR, b INTEGER);"
CONTEXT_MULTI = (
    "CREATE TABLE head (name VARCHAR, born_state VARCHAR, age INTEGER);"
    "CREATE TABLE department (name VARCHAR, creation VARCHAR, budget_in_billions VARCHAR);"
)


class TestExtractSql:
    def test_plain_sql_unchanged(self):
        assert extract_sql("SELECT a FROM t") == "SELECT a FROM t"

    def test_strips_fenced_sql(self):
        assert extract_sql("```sql\nSELECT a FROM t;\n```") == "SELECT a FROM t"

    def test_strips_bare_fence(self):
        assert extract_sql("```\nSELECT a FROM t\n```") == "SELECT a FROM t"

    def test_strips_sql_label(self):
        assert extract_sql("SQL: SELECT a FROM t") == "SELECT a FROM t"
        assert extract_sql("sql: SELECT a FROM t") == "SELECT a FROM t"

    def test_keeps_only_first_statement(self):
        assert extract_sql("SELECT 1; SELECT 2;") == "SELECT 1"

    def test_semicolon_inside_quotes_is_kept(self):
        assert extract_sql("SELECT a FROM t WHERE a = 'x;y'") == "SELECT a FROM t WHERE a = 'x;y'"

    def test_empty(self):
        assert extract_sql("") == ""
        assert extract_sql("   ") == ""


class TestNormalizeSql:
    def test_quote_style_equivalence(self):
        assert normalize_sql('SELECT a FROM t WHERE a = "x"') == normalize_sql(
            "SELECT a FROM t WHERE a = 'x'"
        )

    def test_whitespace_and_case(self):
        assert normalize_sql("SELECT   COUNT(*)\nFROM t WHERE a='x'") == normalize_sql(
            "select count(*) from t where a = 'x'"
        )

    def test_trailing_semicolon_dropped(self):
        assert normalize_sql("SELECT a FROM t;") == normalize_sql("SELECT a FROM t")

    def test_different_sql_is_different(self):
        assert normalize_sql("SELECT a FROM t") != normalize_sql("SELECT b FROM t")

    def test_unparseable_falls_back(self):
        assert normalize_sql("SELECT oops FROM ((( t") != ""
        assert normalize_sql("SELECT oops FROM ((( t").startswith("select oops")


class TestExactMatch:
    def test_matches_despite_formatting(self):
        assert exact_match(
            'select count(*) from t where a = "x"', "SELECT COUNT(*) FROM t WHERE a='x'"
        )

    def test_mismatch(self):
        assert not exact_match("SELECT a FROM t", "SELECT b FROM t")

    def test_empty_pred_never_matches(self):
        assert not exact_match("", "SELECT a FROM t")


class TestSchemaDb:
    def test_multiple_tables_created(self):
        conn = build_schema_db(CONTEXT_MULTI)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"head", "department"} <= tables

    def test_fill_synthetic_rows_counts(self):
        conn = build_schema_db(CONTEXT_MULTI)
        fill_synthetic_rows(
            conn, CONTEXT_MULTI, literals=["john", 30], rows_per_table=10, rng=random.Random(0)
        )
        n_head = conn.execute("SELECT COUNT(*) FROM head").fetchone()[0]
        n_dept = conn.execute("SELECT COUNT(*) FROM department").fetchone()[0]
        assert n_head > 0 and n_dept > 0

    def test_fill_uses_literals(self):
        conn = build_schema_db(CONTEXT)
        rng = random.Random(0)
        fill_synthetic_rows(conn, CONTEXT, literals=["target"], rows_per_table=30, rng=rng)
        hits = conn.execute("SELECT COUNT(*) FROM t WHERE a = 'target'").fetchone()[0]
        assert hits > 0  # p ~0.5 per row -> virtually certain with 30 rows


class TestExecutable:
    def test_valid_query(self):
        assert is_executable("SELECT a FROM t WHERE b = 1", CONTEXT)

    def test_syntax_error(self):
        assert not is_executable("SELEC oops", CONTEXT)

    def test_missing_table(self):
        assert not is_executable("SELECT a FROM nope", CONTEXT)

    def test_missing_column(self):
        assert not is_executable("SELECT zzz FROM t", CONTEXT)

    def test_empty_pred(self):
        assert not is_executable("", CONTEXT)


class TestExecutionMatch:
    def test_equivalent_queries_match(self):
        pred = 'SELECT COUNT(*) FROM t WHERE a = "x"'
        gold = "select count(*) from t where a = 'x'"
        assert execution_match(pred, gold, CONTEXT) is True

    def test_semantically_different_queries_differ(self):
        pred = "SELECT name FROM head"
        gold = "SELECT COUNT(*) FROM head"
        assert execution_match(pred, gold, CONTEXT_MULTI) is False

    def test_pred_error_returns_false(self):
        pred = "SELECT * FROM missing_table"
        gold = "SELECT a FROM t"
        assert execution_match(pred, gold, CONTEXT) is False

    def test_gold_error_returns_none(self):
        pred = "SELECT a FROM t"
        gold = "SELECT * FROM missing_table"
        assert execution_match(pred, gold, CONTEXT) is None

    def test_empty_gold_result_falls_back_to_exact_match(self):
        gold = "SELECT a FROM t WHERE 1 = 2"
        # Identical pred -> exact match fallback returns True.
        assert execution_match("SELECT a FROM t WHERE 1 = 2", gold, CONTEXT) is True
        # Different pred -> fallback returns False.
        assert execution_match("SELECT a FROM t", gold, CONTEXT) is False

    def test_order_by_respected(self):
        conn_gold = "CREATE TABLE t (a INTEGER);"
        gold = "SELECT a FROM t ORDER BY a DESC"
        pred = "SELECT a FROM t ORDER BY a ASC"
        assert execution_match(pred, gold, conn_gold) is False

    def test_literals_extracted(self):
        assert "x" in extract_literals("SELECT a FROM t WHERE a = 'x'", 'b = "y"')
        assert "56" in extract_literals("WHERE age > 56")


class TestScorePredictions:
    def test_counts_and_rates(self):
        rows = [
            {"context": CONTEXT, "gold": "SELECT a FROM t", "pred": "select a from  t"},
            {"context": CONTEXT, "gold": "SELECT a FROM t", "pred": "SELECT nope FROM t"},
            {
                "context": CONTEXT,
                "gold": "SELECT * FROM missing_table",
                "pred": "SELECT a FROM t",
            },
        ]
        metrics = score_predictions(rows)
        assert metrics["n"] == 3
        assert metrics["counts"]["n_exact"] == 1
        assert metrics["counts"]["n_executable"] == 2
        assert metrics["counts"]["n_gold_errors"] == 1
        assert metrics["counts"]["n_execution_valid"] == 2
        assert metrics["execution_accuracy"] == 0.5
        assert metrics["exact_match"] == 1 / 3

    def test_empty(self):
        metrics = score_predictions([])
        assert metrics["n"] == 0


def test_literal_case_is_significant_for_exact_match():
    """SQLite text '=' is case-sensitive, so literal case must matter."""
    gold = 'SELECT status FROM t WHERE city = "Vestal"'
    assert not exact_match('SELECT status FROM t WHERE city = "vestal"', gold)
    assert exact_match("select STATUS from T where CITY = 'Vestal'", gold)


def test_literal_case_mismatch_fails_execution_match():
    ctx = "CREATE TABLE t (status VARCHAR, city VARCHAR)"
    gold = 'SELECT status FROM t WHERE city = "Vestal"'
    assert execution_match('SELECT status FROM t WHERE city = "vestal"', gold, ctx) is False


def test_invalid_schema_is_excluded_not_crashing():
    """Some dataset schemas are not valid SQLite; they must be skipped, not crash."""
    ctx = "CREATE TABLE table_name_59 (MIN VARCHAR, year VARCHAR, $25___1_4_oz VARCHAR)"
    gold = "SELECT MIN FROM table_name_59 WHERE year = 1997"
    assert execution_match(gold, gold, ctx) is None
    assert is_executable(gold, ctx) is False
