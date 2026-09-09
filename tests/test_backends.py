"""Backends: clean ImportErrors without the optional packages, and Codex report mapping with a fake project."""

import importlib

import pytest

from rag_sql_router.backends import MissingDependencyError, dependency_available, real_dependencies_available
from rag_sql_router.backends.codex_validator import CodexValidator
from rag_sql_router.config import Settings

LLAMA_INDEX_INSTALLED = dependency_available("llama_index.core")


@pytest.mark.skipif(LLAMA_INDEX_INSTALLED, reason="llama-index is installed in this environment")
@pytest.mark.parametrize("module", ["rag_sql_router.backends.llamaindex_workflow", "rag_sql_router.backends.llamaindex_tools"])
def test_llamaindex_backends_raise_clean_import_error(module):
    with pytest.raises(ImportError) as excinfo:
        importlib.import_module(module)
    assert isinstance(excinfo.value, MissingDependencyError)
    assert "requirements-real.txt" in str(excinfo.value)
    assert "llama-index" in str(excinfo.value)


@pytest.mark.skipif(dependency_available("llama_index.llms.openrouter"), reason="OpenRouter integration installed")
def test_openrouter_factory_reports_missing_key_and_package(monkeypatch):
    from rag_sql_router.backends.openrouter_llm import create_openrouter_llm

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        create_openrouter_llm()
    with pytest.raises(MissingDependencyError, match="llama-index-llms-openrouter"):
        create_openrouter_llm(api_key="placeholder-key-for-test")


@pytest.mark.skipif(dependency_available("cleanlab_codex"), reason="cleanlab-codex installed")
def test_codex_constructor_without_sdk(monkeypatch):
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_ACCESS_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CODEX_API_KEY"):
        CodexValidator.from_env()
    with pytest.raises(MissingDependencyError, match="cleanlab-codex"):
        CodexValidator.from_access_key("placeholder-access-key")


class _FakeCodexResult:
    """Mimics cleanlab_codex ProjectValidateResponse (pydantic ``model_dump``)."""

    def __init__(self, trust, should_guardrail, escalated=False, expert_answer=None):
        self._data = {
            "should_guardrail": should_guardrail,
            "escalated_to_sme": escalated,
            "expert_answer": expert_answer,
            "eval_scores": {
                "trustworthiness": {"score": trust, "triggered_guardrail": should_guardrail, "triggered_escalation": escalated},
                "response_helpfulness": {"score": 0.9, "triggered_guardrail": False, "triggered_escalation": False},
            },
        }

    def model_dump(self):
        return dict(self._data)


class _FakeProject:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def validate(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def test_codex_validator_maps_response_to_trust_report():
    project = _FakeProject(_FakeCodexResult(trust=0.91, should_guardrail=False))
    validator = CodexValidator(project, threshold=0.5)
    report = validator.validate("What is the meal allowance?", "Meals are reimbursed up to 75 USD.", "75 USD per day.")
    assert report.validator == "codex"
    assert report.trust_score == pytest.approx(0.91)
    assert report.should_guardrail is False and report.escalated is False
    assert set(report.evals) == {"trustworthiness", "response_helpfulness"}
    assert report.evals["response_helpfulness"].score == pytest.approx(0.9)
    call = project.calls[0]
    assert call["query"] == "What is the meal allowance?" and call["response"] == "75 USD per day."
    assert call["messages"][0]["role"] == "user" and "Context:" in call["messages"][0]["content"]


def test_codex_validator_guardrail_and_expert_answer():
    from rag_sql_router.core.validation import FALLBACK_MESSAGE, apply_guardrail

    guard = CodexValidator(_FakeProject(_FakeCodexResult(0.12, True))).validate("q", "ctx", "bad answer")
    assert guard.should_guardrail and apply_guardrail(guard, "bad answer") == FALLBACK_MESSAGE
    expert = CodexValidator(_FakeProject(_FakeCodexResult(0.3, True, escalated=True, expert_answer="Expert answer."))).validate("q", "ctx", "draft")
    assert expert.escalated and apply_guardrail(expert, "draft") == "Expert answer."


def test_settings_resolve_mode_without_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("RAG_SQL_ROUTER_MODE", "auto")
    settings = Settings.from_env()
    assert settings.resolve_mode() == "offline"
    assert Settings.from_env(mode="offline").resolve_mode() == "offline"
    if not real_dependencies_available():
        assert Settings.from_env(openrouter_api_key="placeholder").resolve_mode() == "offline"
    with pytest.raises(ValueError):
        Settings.from_env(mode="bogus")
