"""Schema-aware Text-to-SQL assistant for any SQLAlchemy database.

    question -> generate SQL (schema in prompt) -> validate -> controlled execution -> answer
                      ^                              |                |
                      +------- repair with error ----+----------------+   (max_attempts)

Validation (sqlglot, in the database's own dialect): single read-only SELECT, known tables and
columns only, no file/system functions, LIMIT enforced.
Controlled execution: read-only connection where the driver supports it (SQLite `mode=ro`,
PostgreSQL `default_transaction_read_only`), statement timeout, row cap, and the
transaction is always rolled back.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import sqlglot
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError
from sqlglot.optimizer.qualify import qualify

from common.llm import text_of

DIALECTS = {"sqlite": "sqlite", "postgresql": "postgres", "mysql": "mysql", "duckdb": "duckdb",
            "bigquery": "bigquery", "snowflake": "snowflake", "mssql": "tsql"}
FORBIDDEN_FUNCS = {"load_extension", "readfile", "writefile", "pg_read_file", "pg_ls_dir", "lo_import",
                   "read_csv", "read_parquet", "getenv", "dblink", "pg_sleep", "sleep", "benchmark"}

SYSTEM = """You translate questions into a single read-only {dialect} SQL query.
Use only these tables and columns:

{schema}

Rules: one SELECT (CTEs allowed); readable column aliases; round money/averages to 2 decimals;
for top-N use ORDER BY ... LIMIT N. If the question can't be answered from this schema, reply
exactly CANNOT_ANSWER: <reason>. Return only the SQL in a ```sql block."""

REPAIR = "That query failed:\n```sql\n{sql}\n```\nError: {error}\nReturn a corrected query in a ```sql block."

ANSWER = """Question: {question}
Result ({n} rows):
{table}

Answer in 1-3 sentences using only these numbers. Lead with the direct answer."""


class SQLGuardError(ValueError):
    pass


@dataclass
class SQLResult:
    question: str
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    answer: str = ""
    status: str = "ok"         # ok | cannot_answer | failed
    attempts: int = 0
    errors: list[str] = field(default_factory=list)
    latency_s: float = 0.0


def readonly_engine(url: str, timeout_s: int = 15) -> Engine:
    if url.startswith("sqlite:///") and "mode=ro" not in url:
        path = url.removeprefix("sqlite:///")
        url = f"sqlite:///file:{path}?mode=ro&uri=true"
    kwargs = {}
    if url.startswith("postgresql"):
        kwargs["connect_args"] = {"options": f"-c default_transaction_read_only=on "
                                             f"-c statement_timeout={timeout_s * 1000}"}
    engine = create_engine(url, **kwargs)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _ro(dbapi_con, _):  # belt and braces
            dbapi_con.execute("pragma query_only = on")
    return engine


def schema_of(engine: Engine, sample_values: int = 8) -> tuple[str, dict[str, dict[str, str]]]:
    insp = inspect(engine)
    lines, sg = [], {}
    with engine.connect() as con:
        for t in insp.get_table_names():
            cols = insp.get_columns(t)
            sg[t] = {c["name"]: str(c["type"]) for c in cols}
            fks = {fk["constrained_columns"][0]: f'{fk["referred_table"]}.{fk["referred_columns"][0]}'
                   for fk in insp.get_foreign_keys(t) if fk["constrained_columns"]}
            lines.append(f"TABLE {t}")
            for c in cols:
                note = f" -> {fks[c['name']]}" if c["name"] in fks else ""
                if str(c["type"]).upper() in ("TEXT", "VARCHAR") or "CHAR" in str(c["type"]).upper():
                    vals = con.execute(text(f'select distinct "{c["name"]}" from "{t}" limit {sample_values + 1}'))
                    vals = [v[0] for v in vals]
                    if 0 < len(vals) <= sample_values:
                        note += "  values: " + ", ".join(repr(v) for v in vals)
                lines.append(f"  {c['name']} {c['type']}{note}")
    return "\n".join(lines), sg


def validate(sql: str, tables: dict[str, dict[str, str]], dialect: str, max_rows: int) -> str:
    sql = sql.strip().rstrip(";")
    try:
        stmts = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except ParseError as e:
        raise SQLGuardError(f"syntax error: {str(e).splitlines()[0]}") from e
    if len(stmts) != 1:
        raise SQLGuardError("exactly one statement is allowed")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLGuardError(f"only SELECT is allowed, got {tree.key.upper()}")
    if tree.find(exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command):
        raise SQLGuardError("write operations are not allowed")
    for fn in tree.find_all(exp.Func):
        name = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
        if name in FORBIDDEN_FUNCS:
            raise SQLGuardError(f"function {name}() is not allowed")
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if t.name and t.name not in tables and t.name not in ctes:
            raise SQLGuardError(f"unknown table {t.name!r}; tables: {', '.join(tables)}")
    try:
        qualify(tree.copy(), schema=tables, dialect=dialect, validate_qualify_columns=True)
    except OptimizeError as e:
        raise SQLGuardError(f"{e}; check column names") from e
    if isinstance(tree, exp.Select) and tree.args.get("limit") is None:
        tree = tree.limit(max_rows)
    return tree.sql(dialect=dialect)


def _fmt(cols, rows, n=20) -> str:
    return "\n".join([" | ".join(cols)] + [" | ".join(map(str, r)) for r in rows[:n]])


_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


class SQLAssistant:
    def __init__(self, db_url: str, llm, max_attempts: int = 3, max_rows: int = 200):
        self.engine = readonly_engine(db_url)
        self.dialect = DIALECTS.get(self.engine.dialect.name, self.engine.dialect.name)
        self.schema_text, self.tables = schema_of(self.engine)
        self.llm = llm
        self.max_attempts, self.max_rows = max_attempts, max_rows

    def run_sql(self, sql: str) -> tuple[list[str], list[tuple]]:
        """Validate and execute (used directly by the research agent's sql tool)."""
        safe = validate(sql, self.tables, self.dialect, self.max_rows)
        with self.engine.connect() as con:
            trans = con.begin()
            try:
                cur = con.execute(text(safe))
                cols = list(cur.keys())
                rows = [tuple(r) for r in cur.fetchmany(self.max_rows)]
            finally:
                trans.rollback()
        return cols, rows

    def ask(self, question: str) -> SQLResult:
        t0 = time.perf_counter()
        res = SQLResult(question)
        messages = [SystemMessage(SYSTEM.format(dialect=self.dialect, schema=self.schema_text)),
                    HumanMessage(question)]
        while res.attempts < self.max_attempts:
            res.attempts += 1
            reply = text_of(self.llm.invoke(messages))
            if reply.strip().startswith("CANNOT_ANSWER"):
                res.status, res.answer = "cannot_answer", reply.split(":", 1)[-1].strip()
                break
            m = _BLOCK.search(reply)
            res.sql = (m.group(1) if m else reply).strip()
            try:
                res.columns, res.rows = self.run_sql(res.sql)
                break
            except Exception as e:  # validation or database error -> self-correct
                err = str(e).splitlines()[0]
                res.errors.append(err)
                messages += [AIMessage(reply), HumanMessage(REPAIR.format(sql=res.sql, error=err))]
        else:
            res.status = "failed"
            res.answer = f"Couldn't produce a valid query after {res.attempts} attempts: {res.errors[-1]}"
        if res.status == "ok":
            res.answer = text_of(self.llm.invoke([HumanMessage(ANSWER.format(
                question=question, n=len(res.rows), table=_fmt(res.columns, res.rows)))]))
        res.latency_s = round(time.perf_counter() - t0, 3)
        return res
