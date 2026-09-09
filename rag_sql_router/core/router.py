"""Tool routing and the five-step hybrid workflow.

* :class:`Router` is the tool-selection interface. Offline, :class:`KeywordRouter`
  stands in for the LLM's tool-calling decision using database entities and
  SQL/document keywords.
* :class:`HybridWorkflow` executes the full pipeline for one question:

  1. select a tool (router)
  2. translate the question into the tool's query format
  3. execute the tool and collect the enriched context
  4. generate an answer from that context
  5. validate the answer (trust score + evaluation checks) and apply the guardrail

The result is a :class:`WorkflowResult` carrying the answer, the tool used,
the SQL or retrieved chunks, the :class:`~rag_sql_router.core.validation.TrustReport`
and a step-by-step trace.
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .db import CityStatsDatabase
from .tools import DOCUMENT_TOOL_NAME, SQL_TOOL_NAME, SQLTool, Tool, ToolOutput, TranslatedQuery
from .validation import FALLBACK_MESSAGE, LocalValidator, TrustReport, Validator, apply_guardrail

SQL_KEYWORDS: tuple[str, ...] = (
    "population", "populations", "populous", "populated", "inhabitants", "residents",
    "people live", "city", "cities", "town", "towns", "state", "states", "largest",
    "smallest", "biggest", "database", "table", "sql", "how many people", "total population",
    "average population",
)
DOCUMENT_KEYWORDS: tuple[str, ...] = (
    "policy", "policies", "handbook", "document", "documents", "docs", "faq", "guide",
    "guidelines", "manual", "expense", "expenses", "reimburse", "reimbursed", "reimbursable",
    "travel", "hotel", "hotels", "meal", "meals", "per diem", "allowance", "warranty",
    "refund", "return", "returns", "support", "reset", "remote", "stipend", "vpn",
    "security", "product", "compatible", "compatibility", "approval", "approve", "core hours",
    "equipment", "setup", "install", "firmware", "receipt", "receipts", "mileage",
)


@dataclass
class RoutingDecision:
    tool_name: str | None
    reason: str
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"tool_name": self.tool_name, "reason": self.reason, "scores": dict(self.scores)}


class Router(ABC):
    """Selects which tool should answer a question."""

    name: str = "router"

    @abstractmethod
    def select_tool(self, question: str, tools: Sequence[Tool]) -> RoutingDecision: ...


def _phrase_hits(text: str, phrases: Iterable[str]) -> list[str]:
    hits: list[str] = []
    for phrase in phrases:
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text):
            hits.append(phrase)
    return hits


class KeywordRouter(Router):
    """Rule-based router: database entities and SQL keywords -> ``sql_tool``, otherwise ``document_tool``.

    Scoring: each entity from the ``city_stats`` table found in the question is
    worth 2 points for the SQL tool, each SQL keyword 1 point; each document
    keyword is worth 1 point for the document tool. Ties and questions without
    any signal go to the document tool (mirroring the tool description used in
    real mode: anything unrelated to city statistics is a document question).
    """

    name = "keyword"

    def __init__(
        self,
        entities: Iterable[str] = (),
        sql_keywords: Iterable[str] = SQL_KEYWORDS,
        document_keywords: Iterable[str] = DOCUMENT_KEYWORDS,
    ):
        self.entities = sorted({e.lower() for e in entities if e}, key=len, reverse=True)
        self.sql_keywords = tuple(sql_keywords)
        self.document_keywords = tuple(document_keywords)

    @classmethod
    def from_database(cls, db: CityStatsDatabase, **kwargs: Any) -> "KeywordRouter":
        entities = db.distinct_values("city_name") + db.distinct_values("state")
        return cls(entities=entities, **kwargs)

    def select_tool(self, question: str, tools: Sequence[Tool]) -> RoutingDecision:
        names = [tool.name for tool in tools]
        if not names:
            return RoutingDecision(None, "no tools are registered")
        text = re.sub(r"\s+", " ", (question or "").lower())
        entity_hits = _phrase_hits(text, self.entities)
        sql_hits = _phrase_hits(text, self.sql_keywords)
        doc_hits = _phrase_hits(text, self.document_keywords)
        sql_score = 2.0 * len(entity_hits) + float(len(sql_hits))
        doc_score = float(len(doc_hits))
        scores = {SQL_TOOL_NAME: sql_score, DOCUMENT_TOOL_NAME: doc_score}

        if len(names) == 1:
            return RoutingDecision(names[0], f"only one tool is registered ({names[0]})", scores)

        if SQL_TOOL_NAME in names and sql_score > doc_score:
            parts = []
            if entity_hits:
                parts.append("database entities " + ", ".join(repr(e) for e in entity_hits))
            if sql_hits:
                parts.append("SQL keywords " + ", ".join(repr(k) for k in sql_hits))
            return RoutingDecision(SQL_TOOL_NAME, "question mentions " + " and ".join(parts), scores)

        if DOCUMENT_TOOL_NAME in names:
            if doc_hits:
                reason = "question mentions document keywords " + ", ".join(repr(k) for k in doc_hits)
                if sql_score > 0:
                    reason += f" (outweighing SQL signals {sql_score:.0f} vs {doc_score:.0f})"
            else:
                reason = "no city-statistics signals found; defaulting to the document tool"
            return RoutingDecision(DOCUMENT_TOOL_NAME, reason, scores)

        return RoutingDecision(names[0], f"falling back to the first registered tool ({names[0]})", scores)


@dataclass
class TraceStep:
    step: int
    name: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"step": self.step, "name": self.name, "detail": self.detail, "data": self.data}


@dataclass
class WorkflowResult:
    """Everything the UI/CLI needs to show an answer and justify it."""

    question: str
    answer: str
    draft_answer: str
    tool_used: str | None
    routing: RoutingDecision
    trust: TrustReport
    translated: TranslatedQuery | None = None
    tool_output: ToolOutput | None = None
    guardrailed: bool = False
    trace: list[TraceStep] = field(default_factory=list)
    elapsed_ms: float = 0.0
    mode: str = "offline"

    @property
    def sql(self) -> str | None:
        return self.tool_output.sql if self.tool_output else None

    @property
    def rows(self) -> list[tuple]:
        return list(self.tool_output.rows) if self.tool_output else []

    @property
    def columns(self) -> list[str]:
        return list(self.tool_output.columns) if self.tool_output else []

    @property
    def chunks(self):
        return list(self.tool_output.chunks) if self.tool_output else []

    @property
    def context(self) -> str:
        return self.tool_output.context if self.tool_output else ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "draft_answer": self.draft_answer,
            "tool_used": self.tool_used,
            "mode": self.mode,
            "guardrailed": self.guardrailed,
            "routing": self.routing.to_dict(),
            "translated_query": self.translated.to_dict() if self.translated else None,
            "sql": self.sql,
            "columns": self.columns,
            "rows": [list(row) for row in self.rows],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "context": self.context,
            "trust": self.trust.to_dict(),
            "trace": [step.to_dict() for step in self.trace],
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class HybridWorkflow:
    """Offline orchestrator: route -> translate -> execute -> answer -> validate."""

    mode = "offline"

    def __init__(
        self,
        tools: Sequence[Tool],
        router: Router | None = None,
        validator: Validator | None = None,
        fallback: str = FALLBACK_MESSAGE,
    ):
        if not tools:
            raise ValueError("HybridWorkflow needs at least one tool")
        self.tools = list(tools)
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.router = router or self._default_router()
        self.validator = validator or LocalValidator()
        self.fallback = fallback

    def _default_router(self) -> Router:
        for tool in self.tools:
            if isinstance(tool, SQLTool):
                return KeywordRouter(entities=tool.engine.cities + tool.engine.states)
        return KeywordRouter()

    def run(self, question: str) -> WorkflowResult:
        started = time.perf_counter()
        trace: list[TraceStep] = []
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        # Step 1: tool selection (the LLM's tool call in real mode).
        decision = self.router.select_tool(question, self.tools)
        tool = self.tools_by_name.get(decision.tool_name or "") or self.tools[0]
        if decision.tool_name != tool.name:
            decision = RoutingDecision(tool.name, f"{decision.reason}; using {tool.name}", decision.scores)
        trace.append(TraceStep(1, "tool selection", f"{self.router.name} router chose {tool.name}: {decision.reason}",
                               {"tool": tool.name, "scores": dict(decision.scores)}))

        # Step 2: convert the question into the tool's query format.
        translated = tool.translate(question)
        trace.append(TraceStep(2, "query translation",
                               f"{translated.kind} query: {translated.text}" if translated.ok else f"translation failed: {translated.reason}",
                               translated.to_dict()))

        # Step 3: execute the tool.
        output = tool.execute(translated)
        if output.success:
            evidence = f"{len(output.rows)} row(s)" if output.kind == "sql" else f"{len(output.chunks)} chunk(s)"
            detail = f"{tool.name} returned {evidence}"
        else:
            detail = f"{tool.name} failed: {output.error}"
        trace.append(TraceStep(3, "tool execution", detail,
                               {"success": output.success, "rows": len(output.rows), "chunks": len(output.chunks)}))

        # Step 4: generate a draft answer from the enriched context.
        draft = tool.generate_answer(question, translated, output)
        trace.append(TraceStep(4, "answer generation", draft, {"draft_answer": draft}))

        # Step 5: validate and guardrail.
        report = self.validator.validate(question, output.context, draft, tool_output=output)
        final = apply_guardrail(report, draft, self.fallback)
        guardrailed = final != draft
        trace.append(TraceStep(5, "validation",
                               f"{report.validator} validator: trust {report.trust_score:.2f}, "
                               f"{'guardrailed' if report.should_guardrail else 'passed'} - {report.reasoning}",
                               {"trust_score": report.trust_score, "should_guardrail": report.should_guardrail}))

        return WorkflowResult(
            question=question,
            answer=final,
            draft_answer=draft,
            tool_used=tool.name,
            routing=decision,
            trust=report,
            translated=translated,
            tool_output=output,
            guardrailed=guardrailed,
            trace=trace,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            mode=self.mode,
        )
