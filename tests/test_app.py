"""Headless Streamlit UI test (skipped when streamlit is not installed)."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture
def app(project_root, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_SQL_ROUTER_DB", str(tmp_path / "app.sqlite"))
    monkeypatch.setenv("RAG_SQL_ROUTER_MODE", "offline")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def _assistant_markdown(at):
    return [block.value for block in at.chat_message[-1].markdown]


def test_app_renders_and_shows_database(app):
    assert app.title[0].value == "RAG + SQL Router"
    assert app.sidebar.radio[0].value == "offline"
    assert len(app.tabs) == 2
    assert app.dataframe, "database viewer table should be rendered"


def test_app_chat_sql_document_and_guardrail(app):
    app.chat_input[0].set_value("What is the population of Chicago?").run()
    assert not app.exception
    text = _assistant_markdown(app)
    assert text[0] == "The population of Chicago is 2,665,000."
    assert "Trust score 1.00" in text[1] and ":green[" in text[1]
    assert app.expander[0].label == "Evaluation details"

    app.chat_input[0].set_value("What are the core hours for remote employees?").run()
    assert not app.exception
    text = _assistant_markdown(app)
    assert "core hours from 10 AM to 3 PM" in text[0]

    app.chat_input[0].set_value("What is the capital of France?").run()
    assert not app.exception
    text = _assistant_markdown(app)
    assert text[0].startswith("I'm sorry")
    assert "guardrailed" in text[1] and ":red[" in text[1]
    assert any("safe fallback" in w.value for w in app.warning)
