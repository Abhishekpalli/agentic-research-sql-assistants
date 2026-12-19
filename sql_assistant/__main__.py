"""python -m sql_assistant [--db sqlite:///data/acme.db] ["question"]   (no question = interactive)"""
from __future__ import annotations

import argparse

from common.llm import ROOT, get_llm
from sql_assistant.assistant import SQLAssistant, _fmt


def show(r) -> None:
    if r.sql:
        print(f"\n-- attempts: {r.attempts}" + (f", fixed errors: {r.errors}" if r.errors else "") + f"\n{r.sql}\n")
    if r.rows:
        print(_fmt(r.columns, r.rows, 15), "\n")
    print(f"[{r.status}] {r.answer}  ({r.latency_s}s)\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="*")
    p.add_argument("--db", default=f"sqlite:///{ROOT / 'data' / 'acme.db'}",
                   help="any SQLAlchemy URL, e.g. postgresql+psycopg://user:pw@host/db")
    a = p.parse_args()
    bot = SQLAssistant(a.db, get_llm())
    if a.question:
        show(bot.ask(" ".join(a.question)))
        return
    while True:
        try:
            q = input("sql> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            show(bot.ask(q))


if __name__ == "__main__":
    main()
