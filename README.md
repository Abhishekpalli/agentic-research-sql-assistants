# Agentic AI Research & Text-to-SQL Assistants

Two LangGraph / LangChain assistants that share one safe SQL layer:

1. **Research agent**: plans a multi-step investigation, picks tools (document search, SQL, calculator), gathers evidence, and writes a structured, sourced report.
2. **Text-to-SQL assistant**: schema-aware natural-language querying for **any SQLAlchemy database** (SQLite, PostgreSQL, MySQL, …) with validation and controlled execution.

The sample data is a **fictional** ride-hailing company, "Acme Rides": a SQLite database (cities, drivers, ~175k rides, promotions) and five internal documents. A question like *"Why did West region revenue fall in Q3 2025?"* needs both: the numbers come from SQL, the reasons from the documents.

## Research agent

```
START ─► plan ─► research ⇄ tools ─► write_report ─► END
          │          │                    │
   Plan (2-6 steps,  tool-calling loop,   Report (summary, findings
   tool per step)    capped at N calls    each with sources, open questions)
```

- **plan**: structured output (`Plan`), each step names the tool it needs
- **research**: Claude with tools bound (`search_documents`, `read_document`, `query_database`, `calculator`); LangGraph `ToolNode` runs the calls; the loop stops when the model says `DONE` or hits `--max-tool-calls`
- **write_report**: sees *only* the tool results (not the model's own chatter), must cite a source for every finding, and lists what the evidence didn't settle
- Tool errors (bad SQL, unknown document) go back to the model as tool results, so it can recover instead of crashing

```bash
python -m research_agent "Why did West region revenue fall in Q3 2025, and what is being done about it?" --out reports/west.md
```

## Text-to-SQL assistant

```
question ─► generate SQL ─► validate ─► execute (read-only) ─► answer
                 ▲              │             │
                 └── repair ◄───┴── error ────┘   (max 3 attempts)
```

- **Schema-aware prompt** built with SQLAlchemy's inspector: tables, columns, types, foreign keys and the distinct values of low-cardinality text columns
- **Validation** with sqlglot in the database's own dialect: exactly one `SELECT`, no DML/DDL, no file/system functions (`load_extension`, `pg_read_file`, `pg_sleep`, …), only known tables, and **every column checked against the schema** before the query runs
- **Controlled execution**: read-only connection (SQLite `mode=ro` + `query_only`, PostgreSQL `default_transaction_read_only` + `statement_timeout`), row cap, and the transaction is always rolled back

```bash
python -m sql_assistant "Which region had the lowest average rating in Q3 2025?"
python -m sql_assistant --db postgresql+psycopg://readonly:pw@host/db     # interactive, any database
```

## Setup

```bash
pip install -r requirements.txt
python scripts/make_sample_data.py
cp .env.example .env        # add ANTHROPIC_API_KEY; .env is git-ignored
python -m pytest -q         # 16 tests, no API key needed (scripted fake model)
```

Model: `claude-opus-5-5` by default (`ANTHROPIC_MODEL` to change). Structured outputs use Claude's JSON-schema mode.

## Layout

```
research_agent/graph.py    LangGraph plan → research ⇄ tools → report
research_agent/tools.py    BM25 document search, document reader, SQL tool, safe calculator
sql_assistant/assistant.py SQLAlchemy schema introspection, sqlglot validation, read-only execution, repair loop
scripts/make_sample_data.py  fictional Acme Rides database + documents
tests/                     scripted-model tests for both assistants
```
