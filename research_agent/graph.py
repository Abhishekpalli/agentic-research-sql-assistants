"""Multi-step research agent (LangGraph).

    START -> plan -> research <-> tools  (tool-calling loop, capped) -> write_report -> END

- plan:         the model breaks the question into 2-6 concrete steps and names the tool for each
- research:     the model works through the plan, calling tools; every tool result is kept as evidence
- write_report: the model turns the evidence into a structured Report (summary, findings with
                sources, open questions). Findings must cite a source from the evidence.
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field



class PlanStep(BaseModel):
    goal: str = Field(description="What this step should find out")
    tool: str = Field(description="search_documents | read_document | query_database | calculator")


class Plan(BaseModel):
    steps: list[PlanStep] = Field(min_length=1, max_length=6)


class Finding(BaseModel):
    claim: str = Field(description="One specific, factual finding")
    sources: list[str] = Field(description="Document names or 'database' that support the claim")


class Report(BaseModel):
    title: str
    summary: str = Field(description="2-4 sentence direct answer to the question")
    findings: list[Finding]
    open_questions: list[str] = Field(default_factory=list, description="What the evidence could not settle")


class ResearchState(TypedDict, total=False):
    question: str
    plan: Plan
    messages: Annotated[list[AnyMessage], operator.add]
    tool_calls: int
    report: Report
    trace: Annotated[list[dict], operator.add]


PLAN_PROMPT = """You are a research lead. Plan how to answer the question with the available tools:
{tools}

Question: {question}

Make 2-6 concrete steps. Use query_database for numbers and search_documents/read_document for reasons and context."""

RESEARCH_PROMPT = """You are a careful analyst. Work through this plan using the tools, one step at a time.
Plan:
{plan}

Rules: get numbers from the database (never estimate them), get explanations from documents, use the
calculator for percentages. When you have enough evidence for every step, reply with a short note
starting with DONE and no tool call."""

REPORT_PROMPT = """Write the research report for: {question}

Use ONLY the evidence gathered above (tool results). Every finding must list the sources it came from
(document file names, or 'database' for query results). Put anything the evidence doesn't settle under
open_questions. Do not invent numbers."""


def build_research_agent(llm, tools: list, max_tool_calls: int = 12):
    tool_desc = "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in tools)
    # json_schema = Claude structured outputs; current models reject forced tool_choice,
    # which the default function_calling method relies on.
    planner = llm.with_structured_output(Plan, method="json_schema")
    researcher = llm.bind_tools(tools)
    writer = llm.with_structured_output(Report, method="json_schema")

    def plan(state: ResearchState) -> ResearchState:
        p: Plan = planner.invoke(PLAN_PROMPT.format(tools=tool_desc, question=state["question"]))
        return {"plan": p, "trace": [{"step": "plan", "t": time.time(), "n_steps": len(p.steps)}]}

    def research(state: ResearchState) -> ResearchState:
        msgs = state.get("messages") or []
        if not msgs:
            plan_txt = "\n".join(f"{i + 1}. {s.goal} (tool: {s.tool})" for i, s in enumerate(state["plan"].steps))
            msgs = [SystemMessage(RESEARCH_PROMPT.format(plan=plan_txt)), HumanMessage(state["question"])]
            reply = researcher.invoke(msgs)
            return {"messages": [*msgs, reply], "trace": [{"step": "research", "t": time.time()}]}
        reply = researcher.invoke(msgs)
        return {"messages": [reply], "trace": [{"step": "research", "t": time.time()}]}

    tool_node = ToolNode(tools)

    def run_tools(state: ResearchState) -> ResearchState:
        out = tool_node.invoke({"messages": state["messages"]})
        calls = state.get("tool_calls", 0) + len(state["messages"][-1].tool_calls)
        names = [tc["name"] for tc in state["messages"][-1].tool_calls]
        return {"messages": out["messages"], "tool_calls": calls,
                "trace": [{"step": "tools", "t": time.time(), "tools": names}]}

    def route(state: ResearchState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state.get("tool_calls", 0) < max_tool_calls:
            return "tools"
        return "write_report"

    def write_report(state: ResearchState) -> ResearchState:
        # Keep only the evidence (tool calls + results), so the writer can't lean on anything else.
        evidence = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        ev_text = "\n\n".join(f"[{m.name}] {m.content}" for m in evidence) or "(no evidence gathered)"
        report: Report = writer.invoke([
            SystemMessage("You write concise, sourced research reports."),
            HumanMessage(f"EVIDENCE\n{ev_text}\n\n" + REPORT_PROMPT.format(question=state["question"])),
        ])
        return {"report": report, "trace": [{"step": "write_report", "t": time.time()}]}

    g = StateGraph(ResearchState)
    g.add_node("plan", plan)
    g.add_node("research", research)
    g.add_node("tools", run_tools)
    g.add_node("write_report", write_report)
    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_conditional_edges("research", route, ["tools", "write_report"])
    g.add_edge("tools", "research")
    g.add_edge("write_report", END)
    return g.compile()


def render_markdown(question: str, report: Report, tool_calls: int, seconds: float) -> str:
    lines = [f"# {report.title}", "", f"_Question: {question}_", "", "## Summary", report.summary, "",
             "## Findings"]
    for i, f in enumerate(report.findings, 1):
        lines.append(f"{i}. {f.claim} _(sources: {', '.join(f.sources)})_")
    if report.open_questions:
        lines += ["", "## Open questions"] + [f"- {q}" for q in report.open_questions]
    lines += ["", f"---\n{tool_calls} tool calls · {seconds:.1f}s"]
    return "\n".join(lines)

