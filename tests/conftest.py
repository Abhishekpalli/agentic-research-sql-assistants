import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def sample_data():
    if not (ROOT / "data" / "acme.db").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_data.py")], check=True)


@pytest.fixture
def db_url():
    return f"sqlite:///{ROOT / 'data' / 'acme.db'}"


class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that also supports bind_tools / with_structured_output for tests."""
    structured: list = []

    def bind_tools(self, tools, **kw):
        return self

    def with_structured_output(self, schema, **kw):
        outs = self.structured

        class _S:
            def invoke(self, _):
                return outs.pop(0)
        return _S()


@pytest.fixture
def scripted():
    def make(replies, structured=()):
        m = ScriptedModel(messages=iter(replies))
        m.structured = list(structured)
        return m
    return make
