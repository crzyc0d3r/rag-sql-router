"""Response validation: the ``Validator`` interface, ``TrustReport`` and a local heuristic validator.

Every answer produced by the workflow passes through a validator before it is
shown to the user. The validator returns a :class:`TrustReport` with a trust
score in ``[0, 1]``, a guardrail decision and named evaluation checks with
reasoning. In production the report comes from Cleanlab Codex
(``rag_sql_router.backends.codex_validator``); offline, :class:`LocalValidator`
computes a heuristic stand-in from grounding, relevance and tool evidence.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

from .retrieval import NOT_ENOUGH_CONTEXT
from .text2sql import COULD_NOT_TRANSLATE
from .textutils import content_terms, overlap_ratio

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tools import ToolOutput

FALLBACK_MESSAGE = "I'm sorry, I couldn't find an answer — can I help with something else?"
DEFAULT_TRUST_THRESHOLD = 0.5

REFUSAL_PHRASES = (
    NOT_ENOUGH_CONTEXT.lower(),
    COULD_NOT_TRANSLATE,
    "i don't know",
    "i do not know",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "no information available",
    "not enough information",
)


@dataclass
class EvalCheck:
    """One named evaluation with a score in [0, 1] and a human-readable reasoning."""

    name: str
    score: float
    reasoning: str
    weight: float = 1.0

    def to_dict(self) -> dict:
        return {"score": round(float(self.score), 3), "reasoning": self.reasoning, "weight": self.weight}


@dataclass
class TrustReport:
    """The validation outcome attached to every workflow answer."""

    trust_score: float
    should_guardrail: bool
    evals: dict[str, EvalCheck] = field(default_factory=dict)
    validator: str = "local"
    threshold: float = DEFAULT_TRUST_THRESHOLD
    reasoning: str = ""
    escalated: bool = False
    expert_answer: str | None = None

    @property
    def passed(self) -> bool:
        return not self.should_guardrail

    def to_dict(self) -> dict:
        return {
            "trust_score": round(float(self.trust_score), 3),
            "should_guardrail": bool(self.should_guardrail),
            "validator": self.validator,
            "threshold": self.threshold,
            "reasoning": self.reasoning,
            "escalated": self.escalated,
            "expert_answer": self.expert_answer,
            "evals": {name: check.to_dict() for name, check in self.evals.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrustReport":
        evals = {
            name: EvalCheck(
                name=name,
                score=float(entry.get("score", 0.0) or 0.0),
                reasoning=str(entry.get("reasoning", "")),
                weight=float(entry.get("weight", 1.0) or 1.0),
            )
            for name, entry in (data.get("evals") or {}).items()
        }
        return cls(
            trust_score=float(data.get("trust_score", 0.0) or 0.0),
            should_guardrail=bool(data.get("should_guardrail", False)),
            evals=evals,
            validator=str(data.get("validator", "unknown")),
            threshold=float(data.get("threshold", DEFAULT_TRUST_THRESHOLD)),
            reasoning=str(data.get("reasoning", "")),
            escalated=bool(data.get("escalated", False)),
            expert_answer=data.get("expert_answer"),
        )


def apply_guardrail(report: TrustReport, draft_answer: str, fallback: str = FALLBACK_MESSAGE) -> str:
    """Pick the answer to show: expert answer, safe fallback, or the draft."""
    if report.escalated and report.expert_answer:
        return report.expert_answer
    if report.should_guardrail:
        return fallback
    return draft_answer


def is_refusal(answer: str) -> bool:
    text = (answer or "").strip().lower()
    return not text or any(phrase in text for phrase in REFUSAL_PHRASES)


class Validator(ABC):
    """Interface implemented by the local validator and the Cleanlab Codex validator."""

    name: str = "abstract"
    threshold: float = DEFAULT_TRUST_THRESHOLD

    @abstractmethod
    def validate(
        self,
        question: str,
        context: str,
        answer: str,
        *,
        tool_output: "ToolOutput | None" = None,
        messages: list[dict] | None = None,
    ) -> TrustReport:
        """Score ``answer`` for ``question`` given the ``context`` it was generated from."""


class LocalValidator(Validator):
    """Heuristic validator that needs no network or API key.

    Checks (each 0..1 with reasoning):

    * ``tool_execution``     - did the selected tool translate and execute successfully
    * ``context_support``    - did the tool produce evidence (rows / similar chunks)
    * ``grounding``          - fraction of answer terms that appear in the context
    * ``relevance``          - fraction of question terms covered by the answer or context
    * ``answer_completeness``- the answer is a substantive statement, not a refusal

    The trust score is the weighted mean, halved when a hard check fails
    (tool failure or refusal). ``should_guardrail`` is true when the score is
    below ``threshold`` or a hard check failed.
    """

    name = "local"
    DEFAULT_WEIGHTS = {
        "tool_execution": 0.2,
        "context_support": 0.2,
        "grounding": 0.3,
        "relevance": 0.1,
        "answer_completeness": 0.2,
    }

    def __init__(
        self,
        threshold: float = DEFAULT_TRUST_THRESHOLD,
        weights: Mapping[str, float] | None = None,
        min_similarity: float = 0.2,
    ):
        self.threshold = float(threshold)
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.min_similarity = min_similarity

    # ---------------------------------------------------------------- checks
    def _tool_execution(self, tool_output: "ToolOutput | None") -> EvalCheck:
        if tool_output is None:
            return EvalCheck("tool_execution", 0.5, "No tool evidence was attached to the answer.")
        if tool_output.success:
            return EvalCheck("tool_execution", 1.0, f"The {tool_output.tool_name} ran successfully.")
        return EvalCheck("tool_execution", 0.0, f"The {tool_output.tool_name} failed: {tool_output.error or 'unknown error'}")

    def _context_support(self, tool_output: "ToolOutput | None", context: str) -> EvalCheck:
        if tool_output is None:
            has_context = bool((context or "").strip())
            return EvalCheck(
                "context_support",
                0.5 if has_context else 0.0,
                "Context was provided without tool metadata." if has_context else "No context was provided.",
            )
        if not tool_output.success:
            return EvalCheck("context_support", 0.0, "The tool produced no evidence because it failed.")
        if tool_output.kind == "sql":
            n = len(tool_output.rows)
            if n > 0:
                return EvalCheck("context_support", 1.0, f"The SQL query returned {n} row(s).")
            return EvalCheck("context_support", 0.5, "The SQL query ran but returned no rows (a negative answer).")
        chunks = tool_output.chunks
        if not chunks:
            return EvalCheck("context_support", 0.0, "No document chunks were retrieved for the question.")
        best = max(float(item.score) for item in chunks)
        score = min(1.0, best / self.min_similarity) if self.min_similarity > 0 else 1.0
        return EvalCheck(
            "context_support",
            score,
            f"Retrieved {len(chunks)} chunk(s); best cosine similarity {best:.2f} "
            f"(full credit at {self.min_similarity:.2f}).",
        )

    def _grounding(self, answer: str, context: str) -> EvalCheck:
        answer_terms = content_terms(answer)
        if not answer_terms:
            return EvalCheck("grounding", 0.0, "The answer contains no checkable content words.")
        ratio, matched, total = overlap_ratio(answer_terms, content_terms(context))
        return EvalCheck("grounding", ratio, f"{matched}/{total} answer terms appear in the retrieved context.")

    def _relevance(self, question: str, answer: str, context: str) -> EvalCheck:
        qterms = content_terms(question)
        if not qterms:
            return EvalCheck("relevance", 1.0, "The question has no content words to check against.")
        reference = content_terms(answer) | content_terms(context)
        ratio, matched, total = overlap_ratio(qterms, reference)
        return EvalCheck("relevance", ratio, f"{matched}/{total} question terms are covered by the answer or context.")

    def _completeness(self, answer: str) -> EvalCheck:
        text = (answer or "").strip()
        if not text:
            return EvalCheck("answer_completeness", 0.0, "The answer is empty.")
        if is_refusal(text):
            return EvalCheck("answer_completeness", 0.0, "The answer is a refusal or a could-not-translate message.")
        if len(text.split()) < 3:
            return EvalCheck("answer_completeness", 0.5, "The answer is very short.")
        return EvalCheck("answer_completeness", 1.0, "The answer is a substantive statement.")

    # -------------------------------------------------------------- validate
    def validate(
        self,
        question: str,
        context: str,
        answer: str,
        *,
        tool_output: "ToolOutput | None" = None,
        messages: list[dict] | None = None,
    ) -> TrustReport:
        checks = [
            self._tool_execution(tool_output),
            self._context_support(tool_output, context),
            self._grounding(answer, context),
            self._relevance(question, answer, context),
            self._completeness(answer),
        ]
        evals: dict[str, EvalCheck] = {}
        for check in checks:
            check.weight = self.weights.get(check.name, 1.0)
            evals[check.name] = check
        total_weight = sum(c.weight for c in checks) or 1.0
        weighted = sum(c.score * c.weight for c in checks) / total_weight
        hard_failures = [c.name for c in checks if c.name in ("tool_execution", "answer_completeness") and c.score == 0.0]
        trust = round(weighted * (0.5 if hard_failures else 1.0), 3)
        should_guardrail = bool(hard_failures) or trust < self.threshold
        if hard_failures:
            reasoning = f"Guardrailed: hard check(s) failed ({', '.join(hard_failures)}); trust score {trust:.2f}."
        elif should_guardrail:
            reasoning = f"Guardrailed: trust score {trust:.2f} is below the threshold {self.threshold:.2f}."
        else:
            reasoning = f"Passed: trust score {trust:.2f} meets the threshold {self.threshold:.2f}."
        return TrustReport(
            trust_score=trust,
            should_guardrail=should_guardrail,
            evals=evals,
            validator=self.name,
            threshold=self.threshold,
            reasoning=reasoning,
        )
