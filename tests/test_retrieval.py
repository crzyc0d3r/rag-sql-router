"""Local document store, chunking and extractive answering."""

import pytest

from rag_sql_router.core.retrieval import (
    NOT_ENOUGH_CONTEXT,
    DocumentStore,
    ExtractiveAnswerer,
    chunk_markdown,
    load_documents,
)
from rag_sql_router.core.textutils import split_sentences, stem, tokenize


def test_load_and_chunk_sample_docs(sample_docs_dir, store):
    docs = load_documents(sample_docs_dir)
    assert [name for name, _ in docs] == ["product_faq.md", "remote_work_handbook.md", "travel_policy.md"]
    assert store.sources == ["product_faq.md", "remote_work_handbook.md", "travel_policy.md"]
    assert len(store) >= 12
    assert all(chunk.heading for chunk in store.chunks)
    assert not any(chunk.text.lstrip().startswith("#") for chunk in store.chunks)


def test_chunking_respects_max_words():
    text = "# Title\n\n## Section\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 + "." for i in range(4))
    chunks = chunk_markdown("doc.md", text, max_words=130)
    assert len(chunks) >= 2
    assert all(len(c.text.split()) <= 130 for c in chunks)
    assert chunks[0].heading == "Title > Section"


@pytest.mark.parametrize(
    "question, expected_source",
    [
        ("How much is the daily meal allowance for domestic travel?", "travel_policy.md"),
        ("What is the warranty on the Aurora thermostat?", "product_faq.md"),
        ("What are the core hours for remote employees?", "remote_work_handbook.md"),
        ("How do I reset the thermostat to factory settings?", "product_faq.md"),
    ],
)
def test_retrieval_returns_the_right_document(store, question, expected_source):
    results = store.retrieve(question, top_k=3)
    assert results and results[0].chunk.source == expected_source
    assert results[0].score >= results[-1].score > 0


def test_retrieve_returns_nothing_for_unknown_vocabulary(store):
    assert store.retrieve("zzzz qqqq xxxx", top_k=3) == []


def test_extractive_answer_contains_grounding_sentence(store):
    answerer = ExtractiveAnswerer(store)
    retrieved = store.retrieve("How much is the daily meal allowance for domestic travel?", top_k=3)
    answer = answerer.answer("How much is the daily meal allowance for domestic travel?", retrieved)
    assert answer.grounded
    assert "daily allowance of 75 USD for domestic travel" in answer.text
    assert answer.support[0].source == "travel_policy.md"
    assert "allowance" in answer.support[0].matched


def test_extractive_answer_refuses_when_overlap_is_low(store):
    answerer = ExtractiveAnswerer(store)
    question = "What is the capital of France?"
    answer = answerer.answer(question, store.retrieve(question, top_k=3))
    assert not answer.grounded
    assert answer.text == NOT_ENOUGH_CONTEXT
    question = "Does the travel policy cover pets?"
    answer = answerer.answer(question, store.retrieve(question, top_k=3))
    assert answer.text == NOT_ENOUGH_CONTEXT


def test_store_from_texts_and_scores_are_cosine():
    store = DocumentStore.from_texts({"a.md": "# A\n\nCats purr loudly at night.", "b.md": "# B\n\nDogs bark at strangers."})
    hits = store.retrieve("purring cats")
    assert hits[0].chunk.source == "a.md"
    assert 0 < hits[0].score <= 1.0 + 1e-6


def test_text_helpers():
    assert stem("cities") == "city" and stem("meals") == "meal" and stem("business") == "business"
    assert tokenize("The population of Chicago is 2,665,000.") == ["population", "chicago", "2665000"]
    sentences = split_sentences("## Heading\n\n- First bullet item here. Second sentence of it.\nPlain line follows here.")
    assert sentences == ["First bullet item here.", "Second sentence of it.", "Plain line follows here."]
