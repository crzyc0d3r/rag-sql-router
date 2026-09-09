"""Keyword router: SQL questions go to sql_tool, document questions to document_tool."""

import pytest

from rag_sql_router.core.router import KeywordRouter
from rag_sql_router.core.tools import DocumentTool, SQLTool


@pytest.fixture(scope="module")
def tools(db, store):
    return [SQLTool(db), DocumentTool(store)]


@pytest.fixture(scope="module")
def router(db):
    return KeywordRouter.from_database(db)


@pytest.mark.parametrize(
    "question",
    [
        "What is the population of Chicago?",
        "Which state is Seattle in?",
        "Which cities have a population above 2 million?",
        "How many cities are in the database?",
        "Is Chicago bigger than Houston?",
        "What is the largest city?",
    ],
)
def test_sql_questions_route_to_sql_tool(router, tools, question):
    decision = router.select_tool(question, tools)
    assert decision.tool_name == "sql_tool"
    assert decision.reason
    assert decision.scores["sql_tool"] > decision.scores["document_tool"]


@pytest.mark.parametrize(
    "question",
    [
        "How much is the daily meal allowance for domestic travel?",
        "What does the handbook say about VPN use?",
        "What is the warranty on the thermostat?",
        "When must expense reports be submitted?",
        "What is the capital of France?",
    ],
)
def test_document_questions_route_to_document_tool(router, tools, question):
    decision = router.select_tool(question, tools)
    assert decision.tool_name == "document_tool"
    assert decision.reason


def test_single_tool_is_always_selected(router, db):
    only_sql = [SQLTool(db)]
    decision = router.select_tool("What is the travel policy?", only_sql)
    assert decision.tool_name == "sql_tool"
    assert "only one tool" in decision.reason


def test_router_without_entities_still_uses_keywords(tools):
    decision = KeywordRouter().select_tool("What is the population of the biggest city?", tools)
    assert decision.tool_name == "sql_tool"
    assert KeywordRouter().select_tool("", tools).tool_name == "document_tool"
    assert KeywordRouter().select_tool("anything", []).tool_name is None
