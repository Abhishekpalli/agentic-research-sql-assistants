"""Tools the research agent can call.

- search_documents: BM25 keyword search over the corpus folder (md/txt/pdf), returns passages with source ids
- read_document:    full text of one document
- query_database:   read-only SQL through the Text-to-SQL assistant's validator and executor
- calculator:       safe arithmetic (AST-evaluated, no eval())
"""
from __future__ import annotations

import ast
import operator
import re
from pathlib import Path

from langchain_core.tools import tool
from rank_bm25 import BM25Okapi


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class Corpus:
    def __init__(self, folder: str | Path, chunk_words: int = 120):
        self.docs: dict[str, str] = {}
        for p in sorted(Path(folder).glob("**/*")):
            if p.suffix.lower() in (".md", ".txt"):
                self.docs[p.name] = p.read_text()
            elif p.suffix.lower() == ".pdf":
                from pypdf import PdfReader

                self.docs[p.name] = "\n".join(pg.extract_text() or "" for pg in PdfReader(p).pages)
        self.chunks: list[tuple[str, str]] = []
        for name, text in self.docs.items():
            words = text.split()
            step = chunk_words // 2  # 50% overlap
            for i in range(0, max(len(words), 1), step):
                self.chunks.append((name, " ".join(words[i:i + chunk_words])))
                if i + chunk_words >= len(words):
                    break
        self.bm25 = BM25Okapi([_tokens(c) for _, c in self.chunks]) if self.chunks else None

    def search(self, query: str, k: int = 4) -> list[tuple[str, str, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(_tokens(query))
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i][0], self.chunks[i][1], float(scores[i])) for i in best if scores[i] > 0]


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / % ** ( ) are allowed")
    return ev(ast.parse(expr.replace(",", ""), mode="eval"))


def make_tools(corpus: Corpus, sql_assistant=None) -> list:
    @tool
    def search_documents(query: str) -> str:
        """Keyword search over the internal document library. Returns the best-matching passages,
        each tagged with its source file name. Use specific terms (places, metrics, dates)."""
        hits = corpus.search(query)
        if not hits:
            return "No matching passages."
        return "\n\n".join(f"[source: {name}] {text}" for name, text, _ in hits)

    @tool
    def read_document(name: str) -> str:
        """Return the full text of one document by its file name (as shown in search results)."""
        return corpus.docs.get(name) or f"No document named {name!r}. Available: {', '.join(corpus.docs)}"

    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression, e.g. '(1520 - 1210) / 1520 * 100'."""
        try:
            return str(round(safe_eval(expression), 6))
        except Exception as e:
            return f"error: {e}"

    tools = [search_documents, read_document, calculator]

    if sql_assistant is not None:
        schema = sql_assistant.schema_text

        @tool
        def query_database(sql: str) -> str:
            """Run ONE read-only SQL SELECT against the company database and return up to 50 rows.
            Write/DDL statements are rejected. Fix and retry if you get an error."""
            try:
                cols, rows = sql_assistant.run_sql(sql)
            except Exception as e:
                return f"error: {str(e).splitlines()[0]}"
            lines = [" | ".join(cols)] + [" | ".join(map(str, r)) for r in rows[:50]]
            return "\n".join(lines) + (f"\n({len(rows)} rows)" if len(rows) > 50 else "")

        query_database.description += f"\n\nSchema ({sql_assistant.dialect}):\n{schema}"
        tools.append(query_database)
    return tools
