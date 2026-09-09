"""TrustReport contract and the local heuristic validator."""

import json

from rag_sql_router.core.retrieval import NOT_ENOUGH_CONTEXT
from rag_sql_router.core.tools import ToolOutput
from rag_sql_router.core.validation import (
    FALLBACK_MESSAGE,
    EvalCheck,
    LocalValidator,
    TrustReport,
    apply_guardrail,
    is_refusal,
)

EXPECTED_CHECKS = {"tool_execution", "context_support", "grounding", "relevance", "answer_completeness"}


def _sql_output(success=True, rows=None, context=""):
    rows = rows if rows is not None else [("Chicago", 2665000)]
    return ToolOutput(
        "sql_tool", "sql", success=success, context=context, rows=rows if success else [],
        columns=["city_name", "population"], sql="SELECT ...", error=None if success else "could not translate: x",
    )


def test_grounded_sql_answer_scores_high():
    context = "SQL: SELECT city_name, population FROM city_stats WHERE city_name = 'Chicago'\ncity_name | population\nChicago | 2665000"
    report = LocalValidator().validate(
        "What is the population of Chicago?", context, "The population of Chicago is 2,665,000.", tool_output=_sql_output(context=context)
    )
    assert set(report.evals) == EXPECTED_CHECKS
    assert 0.0 <= report.trust_score <= 1.0
    assert report.trust_score >= 0.9
    assert report.should_guardrail is False and report.passed
    assert report.validator == "local" and report.threshold == 0.5
    assert report.escalated is False and report.expert_answer is None
    for check in report.evals.values():
        assert isinstance(check, EvalCheck) and 0.0 <= check.score <= 1.0 and check.reasoning


def test_refusal_and_failed_tool_are_guardrailed():
    validator = LocalValidator()
    refusal = validator.validate("What is the capital of France?", "", NOT_ENOUGH_CONTEXT, tool_output=ToolOutput("document_tool", "documents", success=True))
    assert refusal.should_guardrail and refusal.trust_score < 0.5
    assert refusal.evals["answer_completeness"].score == 0.0
    failed = validator.validate("Who is the mayor of Chicago?", "", "could not translate: no template", tool_output=_sql_output(success=False))
    assert failed.should_guardrail
    assert failed.evals["tool_execution"].score == 0.0
    assert "failed" in failed.reasoning.lower() or "guardrailed" in failed.reasoning.lower()


def test_ungrounded_answer_is_penalised():
    context = "Meals are reimbursed up to a daily allowance of 75 USD."
    good = LocalValidator().validate("daily meal allowance", context, "Meals are reimbursed up to a daily allowance of 75 USD.")
    hallucinated = LocalValidator().validate("daily meal allowance", context, "Employees receive unlimited caviar and champagne budgets.")
    assert good.trust_score > hallucinated.trust_score
    assert hallucinated.evals["grounding"].score < 0.5


def test_threshold_is_configurable():
    context = "city_name | population\nChicago | 2665000"
    answer = "The population of Chicago is 2,665,000."
    strict = LocalValidator(threshold=0.99).validate("population of Chicago", context, answer, tool_output=_sql_output(rows=[], context=context))
    assert strict.should_guardrail is True
    lenient = LocalValidator(threshold=0.3).validate("population of Chicago", context, answer, tool_output=_sql_output(rows=[], context=context))
    assert lenient.should_guardrail is False


def test_apply_guardrail_and_serialisation():
    report = TrustReport(trust_score=0.2, should_guardrail=True, evals={"grounding": EvalCheck("grounding", 0.2, "weak")})
    assert apply_guardrail(report, "draft") == FALLBACK_MESSAGE
    report.should_guardrail = False
    assert apply_guardrail(report, "draft") == "draft"
    report.escalated, report.expert_answer = True, "Expert says 42."
    assert apply_guardrail(report, "draft") == "Expert says 42."
    data = json.loads(json.dumps(report.to_dict()))
    assert data["evals"]["grounding"]["score"] == 0.2
    restored = TrustReport.from_dict(data)
    assert restored.expert_answer == "Expert says 42." and restored.evals["grounding"].reasoning == "weak"


def test_is_refusal():
    assert is_refusal("")
    assert is_refusal(NOT_ENOUGH_CONTEXT)
    assert is_refusal("could not translate: unknown")
    assert not is_refusal("Seattle is in Washington.")
