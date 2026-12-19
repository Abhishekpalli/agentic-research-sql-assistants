"""LLM factory: Claude via LangChain. Reads ANTHROPIC_API_KEY from the environment or .env."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")


def get_llm(model: str | None = None, max_tokens: int = 8000):
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Put it in .env (see README).")
    from langchain_anthropic import ChatAnthropic

    # No temperature: current Claude models reject sampling parameters.
    return ChatAnthropic(model=model or DEFAULT_MODEL, max_tokens=max_tokens, timeout=180, max_retries=2)


def text_of(msg) -> str:
    """Plain text of a model reply, skipping thinking blocks."""
    t = getattr(msg, "text", None)
    return str(t) if isinstance(t, str) else str(msg.content)
