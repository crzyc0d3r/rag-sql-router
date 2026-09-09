"""Cleanlab Codex implementation of the ``Validator`` interface (real mode).

Codex scores every answer with a trustworthiness model and a set of evals,
decides whether the answer should be guardrailed, and can escalate questions
to subject-matter experts whose answers are served back automatically
(``expert_answer``). This module maps the Codex ``validate`` response onto the
project's :class:`~rag_sql_router.core.validation.TrustReport` so the UI and
CLI render it exactly like the offline validator's report.

Usage::

    validator = CodexValidator.from_env()                # uses CODEX_API_KEY
    report = validator.validate(question, context, answer)

The ``cleanlab_codex`` package is imported lazily; ``CodexValidator(project)``
also accepts any object with a compatible ``validate`` method, which keeps the
mapping logic testable without the SDK.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Mapping

from . import require
from ..core.validation import DEFAULT_TRUST_THRESHOLD, EvalCheck, TrustReport, Validator

DEFAULT_PROJECT_NAME = "rag-sql-router"
DEFAULT_PROMPT_TEMPLATE = (
    "You are a meticulous and accurate document analyst. Your task is to answer the user's "
    "question based exclusively on the provided context. Follow these rules strictly:\n"
    "1. Your entire response must be grounded in the facts provided in the 'Context' section. "
    "Do not use any prior knowledge.\n"
    "2. If multiple parts of the context are relevant, synthesize them into a single, coherent answer.\n"
    "3. If the context does not contain the information needed to answer the question, you must "
    "state only: 'The provided context does not contain enough information to answer this question.'\n"
    "-----------------------------------------\n"
    "Context: {context}\n"
    "-----------------------------------------\n"
    "Question: {query}\n\n"
    "Answer:"
)


def _as_mapping(obj: Any) -> Mapping[str, Any]:
    """Return a dict view of a Codex response (pydantic model, dict or plain object)."""
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return {key: getattr(obj, key) for key in dir(obj) if not key.startswith("_") and not callable(getattr(obj, key))}


class CodexValidator(Validator):
    """Validate answers with a Cleanlab Codex project."""

    name = "codex"

    def __init__(self, project: Any, threshold: float = DEFAULT_TRUST_THRESHOLD, prompt_template: str = DEFAULT_PROMPT_TEMPLATE):
        self.project = project
        self.threshold = float(threshold)
        self.prompt_template = prompt_template

    # ------------------------------------------------------------ constructors
    @classmethod
    def create_project(
        cls,
        api_key: str | None = None,
        project_name: str | None = None,
        threshold: float = DEFAULT_TRUST_THRESHOLD,
    ) -> "CodexValidator":
        """Create a fresh Codex project (plus access key) and wrap it."""
        api_key = api_key or os.environ.get("CODEX_API_KEY")
        if not api_key:
            raise RuntimeError("CODEX_API_KEY is not set; export it or add it to .env (see .env.example)")
        codex = require("cleanlab_codex", "cleanlab-codex", __name__)
        client = codex.Client(api_key=api_key)
        name = project_name or f"{DEFAULT_PROJECT_NAME} {uuid.uuid4().hex[:8]}"
        project = client.create_project(name=name, description="Hybrid Text-to-SQL + RAG router validation")
        access_key = project.create_access_key("default key")
        return cls(codex.Project.from_access_key(access_key), threshold=threshold)

    @classmethod
    def from_access_key(cls, access_key: str, threshold: float = DEFAULT_TRUST_THRESHOLD) -> "CodexValidator":
        codex = require("cleanlab_codex", "cleanlab-codex", __name__)
        return cls(codex.Project.from_access_key(access_key), threshold=threshold)

    @classmethod
    def from_env(cls, threshold: float = DEFAULT_TRUST_THRESHOLD) -> "CodexValidator":
        """Use ``CODEX_ACCESS_KEY`` if set, otherwise create a project with ``CODEX_API_KEY``."""
        access_key = os.environ.get("CODEX_ACCESS_KEY")
        if access_key:
            return cls.from_access_key(access_key, threshold=threshold)
        return cls.create_project(threshold=threshold)

    # ---------------------------------------------------------------- validate
    def build_messages(self, question: str, context: str) -> list[dict]:
        return [{"role": "user", "content": self.prompt_template.format(context=context, query=question)}]

    def validate(
        self,
        question: str,
        context: str,
        answer: str,
        *,
        tool_output=None,
        messages: list[dict] | None = None,
    ) -> TrustReport:
        result = self.project.validate(
            messages=messages or self.build_messages(question, context),
            query=question,
            context=context,
            response=answer,
        )
        return self.report_from_result(result)

    def report_from_result(self, result: Any) -> TrustReport:
        """Map a Codex ``ProjectValidateResponse`` (or dict) onto a :class:`TrustReport`."""
        data = _as_mapping(result)
        eval_scores = data.get("eval_scores") or {}
        evals: dict[str, EvalCheck] = {}
        for name, entry in eval_scores.items():
            entry_map = _as_mapping(entry)
            raw_score = entry_map.get("score")
            score = float(raw_score) if raw_score is not None else 0.0
            flags = [
                label
                for key, label in (
                    ("triggered_guardrail", "triggered guardrail"),
                    ("triggered_escalation", "triggered escalation"),
                    ("failed", "failed"),
                )
                if entry_map.get(key)
            ]
            reasoning = f"Codex eval '{name}': score {score:.2f}" + (f" ({', '.join(flags)})" if flags else "")
            evals[name] = EvalCheck(name=name, score=score, reasoning=reasoning)

        trust_entry = _as_mapping(eval_scores.get("trustworthiness", {})) if "trustworthiness" in eval_scores else {}
        raw_trust = trust_entry.get("score")
        trust_score = float(raw_trust) if raw_trust is not None else 0.0
        should_guardrail = bool(data.get("should_guardrail", False))
        escalated = bool(data.get("escalated_to_sme", False))
        expert_answer = data.get("expert_answer") or None
        if escalated and expert_answer:
            reasoning = "Codex escalated the question to a subject-matter expert and returned their answer."
        elif should_guardrail:
            reasoning = f"Codex flagged the answer as untrustworthy (trust score {trust_score:.2f}); the safe fallback is shown."
        else:
            reasoning = f"Codex accepted the answer with trust score {trust_score:.2f}."
        return TrustReport(
            trust_score=trust_score,
            should_guardrail=should_guardrail,
            evals=evals,
            validator=self.name,
            threshold=self.threshold,
            reasoning=reasoning,
            escalated=escalated,
            expert_answer=expert_answer,
        )
