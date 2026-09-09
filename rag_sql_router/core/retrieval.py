"""Local document RAG: loading, chunking, hashed TF-IDF retrieval and extractive answers.

This is the offline stand-in for the real document tool (Docling conversion,
``BAAI/bge-small-en-v1.5`` embeddings and a Milvus vector store queried
through LlamaIndex). The interface is the same shape: build a store from a
folder, ``retrieve(query, top_k)`` returns scored chunks, and an answerer
composes a grounded answer from those chunks or refuses when the context does
not support one.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .textutils import content_terms, split_sentences, tokenize

NOT_ENOUGH_CONTEXT = "The provided context does not contain enough information to answer this question."
DEFAULT_EXTENSIONS = (".md", ".txt")

_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.*)$")


# ------------------------------------------------------------------ documents
@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a document."""

    chunk_id: int
    source: str
    heading: str
    text: str

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "source": self.source, "heading": self.heading, "text": self.text}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        data = self.chunk.to_dict()
        data["score"] = round(float(self.score), 4)
        return data


def load_documents(folder: str | Path, extensions: Iterable[str] = DEFAULT_EXTENSIONS) -> list[tuple[str, str]]:
    """Read every ``.md``/``.txt`` file in ``folder`` (sorted by name) as ``(name, text)``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")
    allowed = {ext.lower() for ext in extensions}
    docs: list[tuple[str, str]] = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in allowed:
            docs.append((path.name, path.read_text(encoding="utf-8", errors="replace")))
    return docs


def chunk_markdown(source: str, text: str, max_words: int = 150, start_id: int = 0) -> list[Chunk]:
    """Split a markdown/plain-text document into heading-aware chunks.

    Each heading starts a new section; long sections are split into
    paragraph groups of at most ``max_words`` words. The heading path is kept
    with every chunk so retrieval can match on section titles too.
    """
    title = ""
    section = ""
    paragraphs: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    buffer: list[str] = []

    def flush_paragraph() -> None:
        if buffer:
            paragraphs.append(" ".join(buffer).strip())
            buffer.clear()

    def flush_section() -> None:
        flush_paragraph()
        if paragraphs:
            heading = " > ".join(part for part in (title, section) if part)
            sections.append((heading, list(paragraphs)))
        paragraphs.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        match = _HEADING_LINE_RE.match(line.strip())
        if match:
            flush_section()
            level, heading_text = len(match.group(1)), match.group(2).strip()
            if level == 1 and not title:
                title = heading_text
            else:
                section = heading_text
            continue
        if not line.strip():
            flush_paragraph()
            continue
        if re.match(r"^\s*(?:[-*+•]|\d+[.)])\s+", line):
            flush_paragraph()
        buffer.append(line.strip())
    flush_section()

    chunks: list[Chunk] = []
    next_id = start_id
    for heading, paras in sections:
        groups: list[list[str]] = []
        current: list[str] = []
        current_words = 0
        for para in paras:
            words = len(para.split())
            if words > max_words:
                if current:
                    groups.append(current)
                    current, current_words = [], 0
                for window in _split_long_paragraph(para, max_words):
                    groups.append([window])
                continue
            if current and current_words + words > max_words:
                groups.append(current)
                current, current_words = [], 0
            current.append(para)
            current_words += words
        if current:
            groups.append(current)
        for group in groups:
            chunks.append(Chunk(chunk_id=next_id, source=source, heading=heading, text="\n".join(group)))
            next_id += 1
    return chunks


def _split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    windows: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in split_sentences(paragraph, min_words=1) or [paragraph]:
        words = len(sentence.split())
        if current and count + words > max_words:
            windows.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        windows.append(" ".join(current))
    return windows


# ----------------------------------------------------------------- embeddings
class HashingTfidfVectorizer:
    """Hashing TF-IDF embedder: stable ``crc32`` bucketing, sublinear tf, L2 norm."""

    def __init__(self, dim: int = 8192):
        self.dim = dim
        self.idf: np.ndarray = np.ones(dim, dtype=np.float32)
        self.n_docs = 0

    def bucket(self, token: str) -> int:
        return zlib.crc32(token.encode("utf-8")) % self.dim

    def fit(self, token_lists: Iterable[list[str]]) -> "HashingTfidfVectorizer":
        df = np.zeros(self.dim, dtype=np.float32)
        n = 0
        for tokens in token_lists:
            n += 1
            for bucket in {self.bucket(tok) for tok in tokens}:
                df[bucket] += 1
        self.n_docs = n
        self.idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)
        return self

    def transform(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for bucket, count in Counter(self.bucket(tok) for tok in tokens).items():
            vec[bucket] = (1.0 + math.log(count)) * self.idf[bucket]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def token_weight(self, token: str) -> float:
        return float(self.idf[self.bucket(token)])


class DocumentStore:
    """In-memory vector store over chunks with cosine-similarity retrieval."""

    def __init__(self, chunks: list[Chunk], dim: int = 8192):
        self.chunks = list(chunks)
        self.vectorizer = HashingTfidfVectorizer(dim=dim)
        # Headings are embedded together with the body so section titles are searchable,
        # while ``chunk.text`` stays a clean body for extractive answers.
        token_lists = [tokenize(f"{chunk.heading}\n{chunk.text}") for chunk in self.chunks]
        self.vectorizer.fit(token_lists)
        if self.chunks:
            self.matrix = np.vstack([self.vectorizer.transform(tokens) for tokens in token_lists])
        else:
            self.matrix = np.zeros((0, dim), dtype=np.float32)

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        extensions: Iterable[str] = DEFAULT_EXTENSIONS,
        max_words: int = 150,
        dim: int = 8192,
    ) -> "DocumentStore":
        docs = load_documents(folder, extensions)
        if not docs:
            raise ValueError(f"no documents with extensions {tuple(extensions)} found in {folder}")
        return cls.from_texts(docs, max_words=max_words, dim=dim)

    @classmethod
    def from_texts(
        cls, named_texts: Iterable[tuple[str, str]] | Mapping[str, str], max_words: int = 150, dim: int = 8192
    ) -> "DocumentStore":
        items = named_texts.items() if isinstance(named_texts, Mapping) else named_texts
        chunks: list[Chunk] = []
        for name, text in items:
            chunks.extend(chunk_markdown(name, text, max_words=max_words, start_id=len(chunks)))
        return cls(chunks, dim=dim)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({chunk.source for chunk in self.chunks})

    def term_weight(self, token: str) -> float:
        return self.vectorizer.token_weight(token)

    def embed(self, text: str) -> np.ndarray:
        return self.vectorizer.transform(tokenize(text))

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks with a positive cosine similarity to ``query``."""
        if not self.chunks or top_k <= 0:
            return []
        scores = self.matrix @ self.embed(query)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [RetrievedChunk(self.chunks[int(i)], float(scores[i])) for i in order if scores[i] > 0]


# ------------------------------------------------------------ extractive answer
@dataclass(frozen=True)
class SupportingSentence:
    text: str
    source: str
    heading: str
    coverage: float
    rank: int
    position: int
    matched: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "heading": self.heading,
            "coverage": round(self.coverage, 3),
            "matched_terms": list(self.matched),
        }


@dataclass
class ExtractiveAnswer:
    text: str
    grounded: bool
    support: list[SupportingSentence] = field(default_factory=list)
    coverage: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "grounded": self.grounded,
            "coverage": round(self.coverage, 3),
            "support": [s.to_dict() for s in self.support],
        }


class ExtractiveAnswerer:
    """Compose an answer from the sentences of retrieved chunks that best cover the question.

    Sentences are scored by the idf-weighted fraction of question terms they
    contain. If no sentence reaches ``min_coverage`` (and at least two terms for
    longer questions) the answerer refuses with :data:`NOT_ENOUGH_CONTEXT`
    instead of guessing. Additional sentences are only appended when they share
    the rarest query term matched by the best sentence (the "anchor"), which
    keeps answers focused on the asked-about fact.
    """

    def __init__(
        self,
        store: DocumentStore | None = None,
        min_coverage: float = 0.34,
        max_sentences: int = 3,
        min_words: int = 4,
    ):
        self.store = store
        self.min_coverage = min_coverage
        self.max_sentences = max_sentences
        self.min_words = min_words

    def answer(self, question: str, retrieved: list[RetrievedChunk]) -> ExtractiveAnswer:
        qterms = content_terms(question)
        if not qterms or not retrieved:
            return ExtractiveAnswer(NOT_ENOUGH_CONTEXT, grounded=False)
        weights = {t: (self.store.term_weight(t) if self.store else 1.0) for t in qterms}
        total = sum(weights.values()) or 1.0
        min_terms = 1 if len(qterms) <= 2 else 2

        candidates: list[SupportingSentence] = []
        best_seen = 0.0
        for rank, item in enumerate(retrieved):
            for position, sentence in enumerate(split_sentences(item.chunk.text, min_words=self.min_words)):
                matched = qterms & content_terms(sentence)
                coverage = sum(weights[t] for t in matched) / total
                best_seen = max(best_seen, coverage)
                if len(matched) < min_terms or coverage < self.min_coverage:
                    continue
                candidates.append(
                    SupportingSentence(
                        sentence, item.chunk.source, item.chunk.heading, coverage, rank, position, tuple(sorted(matched))
                    )
                )
        if not candidates:
            return ExtractiveAnswer(NOT_ENOUGH_CONTEXT, grounded=False, coverage=best_seen)

        candidates.sort(key=lambda s: (-s.coverage, s.rank, s.position))
        top = candidates[0]
        anchor = max(top.matched, key=lambda t: weights[t])
        chosen: list[SupportingSentence] = [top]
        seen_text: set[str] = {top.text}
        for candidate in candidates[1:]:
            if len(chosen) >= self.max_sentences:
                break
            if candidate.text in seen_text or anchor not in candidate.matched or candidate.coverage < 0.5 * top.coverage:
                continue
            chosen.append(candidate)
            seen_text.add(candidate.text)
        chosen.sort(key=lambda s: (s.rank, s.position))
        return ExtractiveAnswer(" ".join(s.text for s in chosen), grounded=True, support=chosen, coverage=top.coverage)
