"""rag-sql-router: a trustworthy hybrid agentic RAG workflow.

Each question is routed to a Text-to-SQL tool or a document RAG tool, the tool
runs, an answer is generated from the enriched context, and a validator scores
the answer (trust score + evaluation checks) before it is shown; low-trust
answers are replaced by a safe fallback.

The framework-free core in :mod:`rag_sql_router.core` runs fully offline; the
LlamaIndex / Milvus / OpenRouter / Cleanlab Codex backends in
:mod:`rag_sql_router.backends` plug into the same interfaces.
"""

__version__ = "0.1.0"

from .config import Settings
from .core.router import HybridWorkflow, KeywordRouter, WorkflowResult
from .core.validation import FALLBACK_MESSAGE, LocalValidator, TrustReport, Validator
from .factory import build_offline_workflow, build_workflow

__all__ = [
    "__version__",
    "Settings",
    "HybridWorkflow",
    "KeywordRouter",
    "WorkflowResult",
    "FALLBACK_MESSAGE",
    "LocalValidator",
    "TrustReport",
    "Validator",
    "build_offline_workflow",
    "build_workflow",
]
