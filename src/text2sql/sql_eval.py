"""Text-to-SQL metrics: exact match, executability and execution accuracy.

Pure Python (``sqlite3`` + ``sqlglot``) with no torch dependency, so it runs
anywhere and is fast enough to score thousands of predictions. The execution
match builds synthetic databases per the test-suite approach of Zhong et al.
(2020), "Semantic Evaluation for Text-to-SQL with Distilled Test Suites".
"""

from __future__ import annotations

import random
import re
import sqlite3
from collections import Counter
from typing import Any

import sqlglot

# --------------------------------------------------------------------------- #
# Statement / literal helpers
# --------------------------------------------------------------------------- #

_FENCE_RE = re.compile(r"```(?:sql)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_SQL_LABEL_RE = re.compile(r"^\s*sql\s*:\s*", re.IGNORECASE)
_STRING_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")
_WORD_POOL = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "blue", "green", "red", "white",
    "john", "mary", "smith", "lee", "chen", "wang", "north", "south", "east", "west",
]


def _split_top_level(text: str, sep: str = ";") -> list[str]:
    """Split ``text`` on ``sep`` occurrences that are outside any quotes."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in {"'", '"', "`"}:
            quote = ch
            buf.append(ch)
        elif ch == sep:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def extract_sql(text: str) -> str:
    """Extract a single SQL statement from raw model output.

    Strips markdown code fences (```` ``` ```` / ```` ```sql ````) and a leading
    ``SQL:`` label, then keeps only the first statement (text up to the first
    ``;`` outside quotes).

    Args:
        text: Raw model output.

    Returns:
        The extracted SQL statement, stripped of whitespace (may be empty).
    """
    if not text:
        return ""
    text = text.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1)
    text = _SQL_LABEL_RE.sub("", text.strip(), count=1)
    statements = _split_top_level(text, sep=";")
    return statements[0].strip() if statements else ""


_QUOTED_RE = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")


def _lower_outside_literals(sql: str) -> str:
    """Lowercase keywords/identifiers but keep quoted literal contents verbatim.

    Quoted literals are re-emitted with single quotes so ``'x'`` and ``"x"``
    compare equal. Literal case is preserved because SQLite's ``=`` on text is
    case-sensitive: ``WHERE city = 'vestal'`` and ``WHERE city = 'Vestal'``
    return different rows and must not count as an exact match.
    """
    parts: list[str] = []
    last = 0
    for match in _QUOTED_RE.finditer(sql):
        parts.append(sql[last : match.start()].lower())
        parts.append("'" + match.group(0)[1:-1] + "'")
        last = match.end()
    parts.append(sql[last:].lower())
    return "".join(parts)


def normalize_sql(sql: str) -> str:
    """Canonicalize a SQL string so trivial formatting differences vanish.

    Transpiles SQLite -> SQLite with sqlglot (keyword casing, spacing, quoting
    of identifiers), lowercases everything except the contents of quoted
    literals, collapses whitespace, drops the trailing ``;`` and treats
    ``'x'`` and ``"x"`` string literals as equal (SQLite accepts both for
    string literals). Falls back to plain text normalization when the SQL
    cannot be parsed.

    Args:
        sql: A SQL string.

    Returns:
        The normalized SQL string.
    """
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        return ""
    try:
        transpiled = sqlglot.transpile(text, read="sqlite", write="sqlite")[0]
    except Exception:
        transpiled = re.sub(r"\s+", " ", text)
    normalized = re.sub(r"\s+", " ", transpiled.strip().rstrip(";").strip())
    return _lower_outside_literals(normalized)


def exact_match(pred: str, gold: str) -> bool:
    """Exact match after normalization (keyword case, whitespace, quote style).

    The case of string literals is significant, mirroring SQLite semantics.
    """
    return bool(pred) and normalize_sql(pred) == normalize_sql(gold)


def extract_literals(*queries: str) -> list[str]:
    """Collect quoted strings and numbers appearing in the given queries."""
    literals: list[str] = []
    seen: set[str] = set()
    for query in queries:
        if not query:
            continue
        for m in _STRING_RE.finditer(query):
            value = m.group(1) if m.group(1) is not None else m.group(2)
            if value and value not in seen:
                seen.add(value)
                literals.append(value)
        for m in _NUMBER_RE.finditer(query):
            value = m.group(1)
            if value not in seen:
                seen.add(value)
                literals.append(value)
    return literals


def _strip_strings(sql: str) -> str:
    """Remove quoted string literals so keyword scans do not match data."""
    return _STRING_RE.sub("''", sql or "")


def _has_order_by(sql: str) -> bool:
    return "order by" in _strip_strings(sql).lower()


# --------------------------------------------------------------------------- #
# Schema databases
# --------------------------------------------------------------------------- #

def build_schema_db(context: str) -> sqlite3.Connection:
    """Build an in-memory SQLite database from ``CREATE TABLE`` statements.

    Args:
        context: One or more ``CREATE TABLE`` statements (the dataset's
            ``context`` column).

    Returns:
        An open :class:`sqlite3.Connection` with the tables created.
    """
    conn = sqlite3.connect(":memory:")
    for stmt in _split_top_level(context, sep=";"):
        if stmt:
            conn.execute(stmt)
    return conn


def is_executable(pred: str, context: str) -> bool:
    """Whether ``pred`` runs without error against the schema (empty tables)."""
    if not pred:
        return False
    try:
        conn = build_schema_db(context)
        conn.execute(pred)
        return True
    except sqlite3.Error:
        return False


# --------------------------------------------------------------------------- #
# Synthetic row filling (test-suite style)
# --------------------------------------------------------------------------- #

_CREATE_RE = re.compile(
    r"create\s+table\s+(?:if\s+not\s+exists\s+)?[\"'`\[]?(\w+)[\"'`\]]?\s*\(", re.IGNORECASE
)
_CONSTRAINT_KEYWORDS = {"primary", "foreign", "unique", "constraint", "check", "key"}


def _balanced_body(stmt: str) -> str:
    """Return the top-level parenthesized body of a CREATE TABLE statement."""
    start = stmt.find("(")
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(stmt)):
        if stmt[i] == "(":
            depth += 1
        elif stmt[i] == ")":
            depth -= 1
            if depth == 0:
                return stmt[start + 1 : i]
    return stmt[start + 1 :]


def _parse_columns(body: str) -> list[tuple[str, str]]:
    """Parse ``(name, type)`` pairs from a CREATE TABLE column list."""
    columns: list[tuple[str, str]] = []
    for part in _split_top_level(body, sep=","):
        tokens = part.split()
        if not tokens:
            continue
        first = tokens[0].strip("\"'`[]")
        if first.lower() in _CONSTRAINT_KEYWORDS:
            continue
        col_type = " ".join(tokens[1:]).lower() if len(tokens) > 1 else ""
        columns.append((first, col_type))
    return columns


def _sql_literal(value: Any) -> str:
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _random_value(col_type: str, rng: random.Random) -> Any:
    if "int" in col_type:
        return rng.randrange(0, 1000)
    if any(t in col_type for t in ("real", "floa", "doub", "dec", "num")):
        return round(rng.uniform(0, 1000), 2)
    return rng.choice(_WORD_POOL)


def _literal_for_column(literal: Any, col_type: str) -> Any | None:
    """Adapt a pooled literal to a column type, or None if it cannot fit."""
    text = str(literal)
    if "int" in col_type:
        try:
            return int(float(text)) if "." not in text else None
        except ValueError:
            return None
    if any(t in col_type for t in ("real", "floa", "doub", "dec", "num")):
        try:
            return float(text)
        except ValueError:
            return None
    return text


def fill_synthetic_rows(
    conn: sqlite3.Connection,
    context: str,
    literals: list[str],
    rows_per_table: int = 30,
    rng: random.Random | None = None,
) -> None:
    """Fill every table of ``conn`` with synthetic rows.

    Each cell value is drawn from ``literals`` (the string/number literals found
    in the predicted and gold queries) with probability ~0.5 so ``WHERE``
    clauses actually match, otherwise a random value suited to the column type.
    Rows that violate constraints (e.g. PK collisions) are retried and skipped.

    Args:
        conn: Connection created by :func:`build_schema_db`.
        context: The original schema text (to find tables and columns).
        literals: Candidate literal values (strings and numbers).
        rows_per_table: Rows to insert per table.
        rng: Random generator; a fresh one seeded 0 is used when omitted.
    """
    rng = rng or random.Random(0)
    for stmt in _split_top_level(context, sep=";"):
        match = _CREATE_RE.search(stmt)
        if not match:
            continue
        table = match.group(1)
        columns = _parse_columns(_balanced_body(stmt))
        if not columns:
            continue
        names = [name for name, _ in columns]

        for _ in range(rows_per_table):
            values: list[Any] = []
            for _, col_type in columns:
                if literals and rng.random() < 0.5:
                    literal = rng.choice(literals)
                    value = _literal_for_column(literal, col_type)
                    if value is None:
                        value = _random_value(col_type, rng)
                else:
                    value = _random_value(col_type, rng)
                values.append(value)

            placeholders = ", ".join("?" for _ in values)
            try:
                conn.execute(
                    f"INSERT INTO {table} ({', '.join(names)}) VALUES ({placeholders})", values
                )
            except sqlite3.Error:
                # Constraint violation (e.g. PK collision) - retry once, then skip.
                retry = [_random_value(t, rng) for _, t in columns]
                try:
                    conn.execute(
                        f"INSERT INTO {table} ({', '.join(names)}) VALUES ({placeholders})", retry
                    )
                except sqlite3.Error:
                    continue


def _run_query(conn: sqlite3.Connection, sql: str) -> list[tuple[Any, ...]]:
    cursor = conn.execute(sql)
    rows = cursor.fetchall()
    cursor.close()
    return [tuple(row) for row in rows]


def _normalize_result_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{float(value):.6f}"
    return str(value)


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[str, ...]]:
    return [tuple(_normalize_result_value(v) for v in row) for row in rows]


def _compare_results(
    pred_rows: list[tuple[Any, ...]], gold_rows: list[tuple[Any, ...]], gold_sql: str
) -> bool:
    if _has_order_by(gold_sql):
        return _normalize_rows(pred_rows) == _normalize_rows(gold_rows)
    return Counter(_normalize_rows(pred_rows)) == Counter(_normalize_rows(gold_rows))


def execution_match(
    pred: str,
    gold: str,
    context: str,
    n_trials: int = 3,
    rows_per_table: int = 30,
    seed: int = 0,
) -> bool | None:
    """Test-suite-style execution accuracy.

    Builds ``n_trials`` synthetic databases and compares the results of ``pred``
    and ``gold`` on the *same* database within each trial, as multisets of rows
    (ordered lists when the gold query has ``ORDER BY``).

    Args:
        pred: Predicted SQL (already extracted).
        gold: Gold SQL.
        context: Schema ``CREATE TABLE`` statements.
        n_trials: Number of synthetic databases.
        rows_per_table: Synthetic rows per table per trial.
        seed: Seed for the synthetic-data generator.

    Returns:
        ``True`` when pred and gold agree in every valid trial; ``False`` when
        they disagree or ``pred`` raises; ``None`` when the gold query itself
        errors in every trial. When the gold result is empty in every trial the
        comparison is uninformative, so :func:`exact_match` is used instead.
    """
    rng = random.Random(seed)
    literals = extract_literals(pred, gold)

    valid_trials = 0
    all_match = True
    any_nonempty_gold = False

    for _ in range(n_trials):
        try:
            conn = build_schema_db(context)
        except sqlite3.Error:
            # A few dataset schemas are not valid SQLite (e.g. a column named
            # ``$25___1_4_oz``); such rows cannot be scored by execution, so they are
            # excluded from the denominator exactly like gold-query errors.
            return None
        fill_synthetic_rows(conn, context, literals, rows_per_table=rows_per_table, rng=rng)
        try:
            gold_rows = _run_query(conn, gold)
        except sqlite3.Error:
            continue
        valid_trials += 1
        any_nonempty_gold = any_nonempty_gold or len(gold_rows) > 0
        try:
            pred_rows = _run_query(conn, pred)
        except sqlite3.Error:
            all_match = False
            continue
        if not _compare_results(pred_rows, gold_rows, gold):
            all_match = False

    if valid_trials == 0:
        return None
    if not any_nonempty_gold:
        return exact_match(pred, gold)
    return all_match


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def score_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Score prediction rows (``question``/``context``/``gold``/``pred`` keys).

    Args:
        rows: One dict per example with at least ``context``, ``gold`` and ``pred``.

    Returns:
        Metrics dict: rates (``exact_match``, ``executable``, ``execution_accuracy``)
        and raw ``counts``. The execution accuracy denominator excludes examples
        whose *gold* query errors (scored ``None``).
    """
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "exact_match": 0.0,
            "executable": 0.0,
            "execution_accuracy": 0.0,
            "counts": {
                "n": 0,
                "n_exact": 0,
                "n_executable": 0,
                "n_execution_valid": 0,
                "n_execution_match": 0,
                "n_gold_errors": 0,
            },
        }

    n_exact = n_executable = n_exec_valid = n_exec_match = n_gold_errors = 0
    for row in rows:
        gold, pred, context = row["gold"], row["pred"], row["context"]
        if exact_match(pred, gold):
            n_exact += 1
        if is_executable(pred, context):
            n_executable += 1
        verdict = execution_match(pred, gold, context)
        if verdict is None:
            n_gold_errors += 1
        else:
            n_exec_valid += 1
            if verdict:
                n_exec_match += 1

    return {
        "n": n,
        "exact_match": n_exact / n,
        "executable": n_executable / n,
        "execution_accuracy": (n_exec_match / n_exec_valid) if n_exec_valid else 0.0,
        "counts": {
            "n": n,
            "n_exact": n_exact,
            "n_executable": n_executable,
            "n_execution_valid": n_exec_valid,
            "n_execution_match": n_exec_match,
            "n_gold_errors": n_gold_errors,
        },
    }
