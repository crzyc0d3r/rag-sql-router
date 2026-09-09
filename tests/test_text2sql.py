"""Deterministic Text-to-SQL templates over the city_stats schema."""

import pytest

from rag_sql_router.core.text2sql import COULD_NOT_TRANSLATE, Text2SQLEngine, parse_numbers


@pytest.fixture(scope="module")
def engine(db):
    return Text2SQLEngine(db)


@pytest.mark.parametrize(
    "question, intent, expected_fragment",
    [
        ("What is the population of Chicago?", "population_of_city", "2,665,000"),
        ("how many people live in HOUSTON", "population_of_city", "2,303,000"),
        ("Which state is Seattle in?", "state_of_city", "Seattle is in Washington"),
        ("Which cities are in California?", "cities_in_state", "Los Angeles (3,822,000)"),
        ("What is the largest city?", "largest_city", "New York City (8,336,000)"),
        ("What is the smallest city in the database?", "smallest_city", "Miami (449,514)"),
        ("Which cities have a population above 2 million?", "population_above", "There are 4 cities"),
        ("List cities with fewer than 1,000,000 residents", "population_below", "Seattle (749,256"),
        ("How many cities are in the database?", "count_cities", "There are 6 cities"),
        ("List all the cities", "list_cities", "The database contains 6 cities"),
        ("Which states are represented in the database?", "list_states", "California, Florida"),
        ("What is the total population of all cities?", "total_population", "18,324,770"),
        ("What is the average population?", "average_population", "3,054,128"),
        ("Is Chicago bigger than Houston?", "compare_cities", "Chicago (2,665,000) has a larger population"),
        ("How many people live in Texas?", "state_population", "Houston (2,303,000)"),
        ("Largest city in Florida?", "largest_city", "Miami (449,514)"),
    ],
)
def test_templates_translate_and_answer(engine, db, question, intent, expected_fragment):
    translation, result, answer = engine.answer(question, db)
    assert translation.ok, translation.reason
    assert translation.intent == intent
    assert translation.sql.lstrip().upper().startswith("SELECT")
    assert result is not None and result.row_count >= 1
    assert expected_fragment in answer


def test_rendered_sql_inlines_parameters(engine):
    translation = engine.translate("What is the population of Chicago?")
    assert "?" in translation.sql
    assert "lower('Chicago')" in translation.rendered_sql


def test_case_insensitive_entity_matching(engine):
    cities, states = engine.find_entities("is new york city in NEW YORK?")
    assert cities == ["New York City"]
    assert states == ["New York"]


@pytest.mark.parametrize(
    "question",
    [
        "Who is the mayor of Chicago?",
        "What is the population of Paris?",
        "What is the daily meal allowance?",
        "Tell me a joke",
    ],
)
def test_unknown_questions_are_not_guessed(engine, question):
    translation = engine.translate(question)
    assert not translation.ok
    assert translation.sql is None
    assert translation.reason.startswith(COULD_NOT_TRANSLATE)


def test_zero_row_query_gives_negative_answer(engine, db):
    translation, result, answer = engine.answer("Which cities in Florida have a population above 5 million?", db)
    assert translation.ok and result.row_count == 0
    assert answer.startswith("No cities in Florida")


def test_parse_numbers():
    assert parse_numbers("above 2 million") == [2_000_000]
    assert parse_numbers("more than 1,000,000 people") == [1_000_000]
    assert parse_numbers("under 500k") == [500_000]
    assert parse_numbers("1.5 million") == [1_500_000]
    assert parse_numbers("no numbers here") == []
