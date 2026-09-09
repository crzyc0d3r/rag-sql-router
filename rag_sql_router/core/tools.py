"""Tool interface plus the two offline tools: ``sql_tool`` and ``document_tool``.

A tool exposes the three middle steps of the workflow so the orchestrator can
trace them individually:

* ``translate``       - step 2: natural language -> SQL / retrieval query
* ``execute``         - step 3: run the query and collect the enriched context
* ``generate_answer`` - step 4: draft an answer from that context

In real mode the same roles are played by LlamaIndex tools and the LLM (see
``rag_sql_router.backends.llamaindex_tools``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .db import CityStatsDatabase
from .retrieval import DocumentStore, ExtractiveAnswerer, RetrievedChunk
from .text2sql import Text2SQLEngine, Translation
from .textutils import tokenize

SQL_TOOL_NAME = "sql_tool"
DOCUMENT_TOOL_NAME = "document_tool"

SQL_TOOL_DESCRIPTION = (
    "Useful for translating a natural language query into a SQL query over a table "
    "containing: city_stats, containing the population/state of each city located in the USA."
)
DOCUMENT_TOOL_DESCRIPTION = (
    "Useful for answering a natural language question by performing a semantic search over a "
    "collection of documents. These documents may contain general knowledge, reports, or "
    "domain-specific content. Returns the most relevant passages or synthesized answers. If the "
    "user query does not relate to US city statistics (population and state), use this tool."
)


@dataclass
class TranslatedQuery:
    """Step 2 output: the question converted into the tool's native query format."""

    kind: str  # "sql" | "retrieval"
    text: str | None
    ok: bool = True
    reason: str = ""
    payload: Any = None

    def to_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text, "ok": self.ok, "reason": self.reason}


@dataclass
class ToolOutput:
    """Step 3 output: what the tool returned, plus the context used to answer."""

    tool_name: str
    kind: str  # "sql" | "documents"
    success: bool
    context: str = ""
    error: str | None = None
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "kind": self.kind,
            "success": self.success,
            "error": self.error,
            "sql": self.sql,
            "columns": list(self.columns),
            "rows": [list(row) for row in self.rows],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "context": self.context,
            "details": _jsonable(self.details),
        }


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class Tool(ABC):
    """Common interface of the workflow tools."""

    name: str = "tool"
    description: str = ""
    kind: str = "generic"

    @abstractmethod
    def translate(self, question: str) -> TranslatedQuery: ...

    @abstractmethod
    def execute(self, translated: TranslatedQuery) -> ToolOutput: ...

    @abstractmethod
    def generate_answer(self, question: str, translated: TranslatedQuery, output: ToolOutput) -> str: ...

    def run(self, question: str) -> tuple[TranslatedQuery, ToolOutput, str]:
        translated = self.translate(question)
        output = self.execute(translated)
        return translated, output, self.generate_answer(question, translated, output)


class SQLTool(Tool):
    """Text-to-SQL over the ``city_stats`` SQLite table (offline ``NLSQLTableQueryEngine`` stand-in)."""

    name = SQL_TOOL_NAME
    description = SQL_TOOL_DESCRIPTION
    kind = "sql"

    def __init__(self, db: CityStatsDatabase, engine: Text2SQLEngine | None = None):
        self.db = db
        self.engine = engine or Text2SQLEngine(db)

    def translate(self, question: str) -> TranslatedQuery:
        translation = self.engine.translate(question)
        return TranslatedQuery(
            kind="sql",
            text=translation.rendered_sql,
            ok=translation.ok,
            reason=translation.reason,
            payload=translation,
        )

    def execute(self, translated: TranslatedQuery) -> ToolOutput:
        translation: Translation = translated.payload
        if not translated.ok or translation is None or translation.sql is None:
            return ToolOutput(self.name, self.kind, success=False, error=translated.reason)
        try:
            result = self.db.run_query(translation.sql, translation.params)
        except Exception as exc:  # sqlite errors, guard errors, missing file
            return ToolOutput(
                self.name, self.kind, success=False, sql=translated.text, error=f"{type(exc).__name__}: {exc}"
            )
        context = (
            f"{self.db.schema_description()}\n"
            f"SQL: {translated.text}\n"
            f"Rows returned: {result.row_count}\n"
            f"{result.as_text()}"
        )
        return ToolOutput(
            self.name,
            self.kind,
            success=True,
            context=context,
            sql=translated.text,
            columns=list(result.columns),
            rows=list(result.rows),
            details={"intent": translation.intent, "slots": dict(translation.slots), "result": result},
        )

    def generate_answer(self, question: str, translated: TranslatedQuery, output: ToolOutput) -> str:
        if not output.success:
            return translated.reason if not translated.ok else f"The SQL query failed: {output.error}"
        return self.engine.describe(translated.payload, output.details["result"])


class DocumentTool(Tool):
    """Document RAG over a local :class:`DocumentStore` (offline Milvus/LlamaIndex stand-in)."""

    name = DOCUMENT_TOOL_NAME
    description = DOCUMENT_TOOL_DESCRIPTION
    kind = "documents"

    def __init__(self, store: DocumentStore, answerer: ExtractiveAnswerer | None = None, top_k: int = 3):
        self.store = store
        self.answerer = answerer or ExtractiveAnswerer(store)
        self.top_k = top_k

    def translate(self, question: str) -> TranslatedQuery:
        terms = tokenize(question)
        if not terms:
            return TranslatedQuery("retrieval", None, ok=False, reason="the question has no searchable terms")
        return TranslatedQuery(
            "retrieval",
            " ".join(terms),
            reason=f"retrieval query built from {len(terms)} content term(s)",
            payload=terms,
        )

    def execute(self, translated: TranslatedQuery) -> ToolOutput:
        if not translated.ok or not translated.text:
            return ToolOutput(self.name, self.kind, success=False, error=translated.reason)
        chunks = self.store.retrieve(translated.text, top_k=self.top_k)
        context = "\n\n".join(f"[{item.chunk.source} | {item.chunk.heading}]\n{item.chunk.text}" for item in chunks)
        return ToolOutput(
            self.name,
            self.kind,
            success=True,
            context=context,
            chunks=chunks,
            details={"top_k": self.top_k, "sources": sorted({c.chunk.source for c in chunks})},
        )

    def generate_answer(self, question: str, translated: TranslatedQuery, output: ToolOutput) -> str:
        if not output.success:
            return f"The document search failed: {output.error}"
        extractive = self.answerer.answer(question, output.chunks)
        output.details["extractive"] = extractive
        return extractive.text
