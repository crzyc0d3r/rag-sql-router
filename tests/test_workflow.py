"""End-to-end offline workflow: routing, execution, answer generation, validation and guardrails."""

import json

import pytest

from rag_sql_router.core.router import HybridWorkflow, WorkflowResult
from rag_sql_router.core.tools import SQLTool
from rag_sql_router.core.validation import FALLBACK_MESSAGE, LocalValidator

STEP_NAMES = ["tool selection", "query translation", "tool execution", "answer generation", "validation"]


def test_sql_question_end_to_end(workflow):
    result = workflow.run("What is the population of Chicago?")
    assert isinstance(result, WorkflowResult)
    assert result.tool_used == "sql_tool"
    assert result.sql.startswith("SELECT") and "Chicago" in result.sql
    assert result.rows == [("Chicago", 2665000)]
    assert result.answer == "The population of Chicago is 2,665,000."
    assert result.trust.trust_score >= 0.8 and not result.trust.should_guardrail
    assert not result.guardrailed
    assert [step.name for step in result.trace] == STEP_NAMES
    assert result.mode == "offline"


def test_document_question_end_to_end(workflow):
    result = workflow.run("How much is the daily meal allowance for domestic travel?")
    assert result.tool_used == "document_tool"
    assert result.chunks and result.chunks[0].chunk.source == "travel_policy.md"
    assert "75 USD for domestic travel" in result.answer
    assert result.trust.trust_score >= workflow.validator.threshold
    assert not result.guardrailed
    assert result.translated.kind == "retrieval" and "allowance" in result.translated.text


@pytest.mark.parametrize(
    "question, expected_tool",
    [
        ("What is the capital of France?", "document_tool"),
        ("Does the travel policy cover pets?", "document_tool"),
        ("Who is the mayor of Chicago?", "sql_tool"),
        ("What is the population of Paris?", "sql_tool"),
    ],
)
def test_unanswerable_questions_are_guardrailed(workflow, question, expected_tool):
    result = workflow.run(question)
    assert result.tool_used == expected_tool
    assert result.trust.should_guardrail is True
    assert result.guardrailed is True
    assert result.answer == FALLBACK_MESSAGE
    assert result.draft_answer != FALLBACK_MESSAGE
    assert result.trust.trust_score < workflow.validator.threshold


def test_trust_report_fields_present(workflow):
    report = workflow.run("Which state is Seattle in?").trust
    data = report.to_dict()
    for key in ("trust_score", "should_guardrail", "evals", "validator", "threshold", "reasoning", "escalated", "expert_answer"):
        assert key in data
    assert 0.0 <= data["trust_score"] <= 1.0
    assert set(data["evals"]) == {"tool_execution", "context_support", "grounding", "relevance", "answer_completeness"}
    for entry in data["evals"].values():
        assert {"score", "reasoning", "weight"} <= set(entry)


def test_result_is_json_serialisable(workflow):
    payload = workflow.run("Which cities have a population above 2 million?").to_dict()
    text = json.dumps(payload)
    restored = json.loads(text)
    assert restored["tool_used"] == "sql_tool"
    assert len(restored["rows"]) == 4
    assert restored["trace"][4]["name"] == "validation"
    assert restored["translated_query"]["kind"] == "sql"


def test_sql_only_workflow_and_custom_validator(db):
    workflow = HybridWorkflow([SQLTool(db)], validator=LocalValidator(threshold=0.2))
    result = workflow.run("How many cities are in the database?")
    assert result.tool_used == "sql_tool"
    assert "6 cities" in result.answer
    assert result.trust.threshold == 0.2
    with pytest.raises(ValueError):
        workflow.run("   ")
    with pytest.raises(ValueError):
        HybridWorkflow([])
