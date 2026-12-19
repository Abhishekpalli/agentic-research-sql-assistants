"""python -m research_agent "Why did West region revenue fall in Q3 2025?" [--out report.md]"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from common.llm import ROOT, get_llm
from research_agent.graph import build_research_agent, render_markdown
from research_agent.tools import Corpus, make_tools
from sql_assistant.assistant import SQLAssistant


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--db", default=f"sqlite:///{ROOT / 'data' / 'acme.db'}")
    p.add_argument("--corpus", default=str(ROOT / "corpus"))
    p.add_argument("--out")
    p.add_argument("--max-tool-calls", type=int, default=12)
    a = p.parse_args()

    llm = get_llm()
    tools = make_tools(Corpus(a.corpus), SQLAssistant(a.db, llm))
    agent = build_research_agent(llm, tools, a.max_tool_calls)
    t0 = time.perf_counter()
    state = agent.invoke({"question": a.question, "messages": [], "tool_calls": 0, "trace": []},
                         {"recursion_limit": 4 * a.max_tool_calls + 10})
    md = render_markdown(a.question, state["report"], state.get("tool_calls", 0), time.perf_counter() - t0)
    print(md)
    if a.out:
        Path(a.out).write_text(md)


if __name__ == "__main__":
    main()
