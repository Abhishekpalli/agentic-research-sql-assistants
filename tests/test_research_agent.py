from langchain_core.messages import AIMessage

from research_agent.graph import Finding, Plan, PlanStep, Report, build_research_agent, render_markdown
from research_agent.tools import Corpus, make_tools, safe_eval
from sql_assistant.assistant import SQLAssistant
from tests.conftest import ROOT

import pytest


def test_corpus_search_finds_relevant_doc():
    hits = Corpus(ROOT / "corpus").search("fare cap Seattle")
    assert hits and hits[0][0] == "2025-06-policy-fare-cap.md"


def test_safe_eval():
    assert safe_eval("(1520 - 1210) / 1520 * 100") == pytest.approx(20.394736, rel=1e-5)
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('ls')")


def test_research_loop_calls_tools_and_writes_report(db_url, scripted):
    plan = Plan(steps=[PlanStep(goal="West Q3 rides", tool="query_database"),
                       PlanStep(goal="reasons", tool="search_documents")])
    report = Report(title="West Q3", summary="Rides fell.", findings=[Finding(claim="x", sources=["database"])])
    replies = [
        AIMessage("", tool_calls=[{"name": "query_database", "id": "1", "args": {
            "sql": "select c.region, count(*) from rides r join cities c using(city_id) "
                   "where r.ride_date between '2025-07-01' and '2025-09-30' group by 1"}}]),
        AIMessage("", tool_calls=[{"name": "search_documents", "id": "2", "args": {"query": "West driver supply"}},
                                  {"name": "query_database", "id": "3", "args": {"sql": "drop table rides"}}]),
        AIMessage("DONE"),
    ]
    llm = scripted(replies, structured=[plan, report])
    tools = make_tools(Corpus(ROOT / "corpus"), SQLAssistant(db_url, llm))
    state = build_research_agent(llm, tools).invoke(
        {"question": "Why did West fall?", "messages": [], "tool_calls": 0, "trace": []})
    tool_msgs = [m for m in state["messages"] if m.type == "tool"]
    assert state["tool_calls"] == 3
    assert "West" in tool_msgs[0].content                      # database result
    assert "ops-review-west" in tool_msgs[1].content          # document hit
    assert tool_msgs[2].content.startswith("error")           # destructive SQL refused, agent keeps going
    assert state["report"].title == "West Q3"
    assert "## Findings" in render_markdown("q", state["report"], 3, 1.0)


def test_tool_call_cap(db_url, scripted):
    plan = Plan(steps=[PlanStep(goal="g", tool="calculator")])
    report = Report(title="t", summary="s", findings=[])
    loop = [AIMessage("", tool_calls=[{"name": "calculator", "id": str(i), "args": {"expression": "1+1"}}])
            for i in range(10)]
    llm = scripted(loop, structured=[plan, report])
    state = build_research_agent(llm, make_tools(Corpus(ROOT / "corpus")), max_tool_calls=3).invoke(
        {"question": "q", "messages": [], "tool_calls": 0, "trace": []})
    assert state["tool_calls"] == 3 and state["report"].title == "t"
