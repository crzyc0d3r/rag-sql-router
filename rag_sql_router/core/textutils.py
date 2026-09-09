"""Small text helpers shared by retrieval, routing and validation (stdlib only).

Everything here is deliberately simple and deterministic: lower-casing, a
tiny suffix stemmer, stopword removal and a markdown-aware sentence splitter.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Mapping

STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then else of in on at to for from by with without about as
    into onto over under is are was were be been being am do does did doing have has had
    having can could should would will shall may might must this that these those it its
    i me my mine we our ours you your yours he him his she her hers they them their theirs
    what which who whom whose when where why how much many any some all each every either
    neither not no nor so than too very just also only there here up down out off again
    further once s t don please tell tells told say says said explain describe give show
    let know like want need according mention mentions mentioned info information anything
    something thing things
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    """Lower-case, unify quotes, drop thousands separators and collapse whitespace."""
    text = (text or "").translate(_QUOTES).lower()
    text = _THOUSANDS_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    """A very small suffix stripper (cities -> city, meals -> meal, matches -> match)."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith(("shes", "ches", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str, *, drop_stopwords: bool = True, stem_words: bool = True) -> list[str]:
    """Split text into lower-cased alphanumeric tokens (optionally stemmed, without stopwords)."""
    tokens = _TOKEN_RE.findall(normalize(text))
    if drop_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    if stem_words:
        tokens = [stem(tok) for tok in tokens]
    return tokens


def content_terms(text: str) -> set[str]:
    """Unique stemmed content tokens of ``text``."""
    return set(tokenize(text))


def term_counts(text: str) -> Counter:
    return Counter(tokenize(text))


def overlap_ratio(
    terms: Iterable[str], reference: Iterable[str], weights: Mapping[str, float] | None = None
) -> tuple[float, int, int]:
    """Weighted fraction of ``terms`` that also appear in ``reference``.

    Returns ``(ratio, matched_count, total_count)``. With no weights every term
    counts as 1.0. An empty ``terms`` set yields ``(0.0, 0, 0)``.
    """
    terms = set(terms)
    reference = set(reference)
    if not terms:
        return 0.0, 0, 0
    weight = (lambda t: weights.get(t, 1.0)) if weights else (lambda t: 1.0)
    total = sum(weight(t) for t in terms)
    matched = [t for t in terms if t in reference]
    if total <= 0:
        return 0.0, len(matched), len(terms)
    return sum(weight(t) for t in matched) / total, len(matched), len(terms)


_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_EMPHASIS_RE = re.compile(r"(\*\*|__|`|\*|_)(?=\S)|(?<=\S)(\*\*|__|`|\*|_)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def clean_markdown_line(line: str) -> str:
    """Strip bullets, heading markers, emphasis and link syntax from one line."""
    line = _HEADING_RE.sub("", line)
    line = _BULLET_RE.sub("", line)
    line = _LINK_RE.sub(r"\1", line)
    line = _EMPHASIS_RE.sub("", line)
    return re.sub(r"\s+", " ", line).strip()


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    """Split markdown text into sentences.

    Headings are skipped (they are labels, not statements), bullet items are
    treated as their own paragraphs and wrapped lines inside a paragraph are
    joined before splitting on sentence punctuation.
    """
    paragraphs: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            paragraphs.append(" ".join(buffer))
            buffer.clear()

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if _HEADING_RE.match(line) and line.lstrip().startswith("#"):
            flush()
            continue
        if _BULLET_RE.match(line):
            flush()
            buffer.append(clean_markdown_line(line))
            continue
        buffer.append(clean_markdown_line(line))
    flush()

    sentences: list[str] = []
    for paragraph in paragraphs:
        for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
            sentence = sentence.strip()
            if len(sentence.split()) >= min_words:
                sentences.append(sentence)
    return sentences
