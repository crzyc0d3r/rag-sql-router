"""Assemble a workflow for the requested mode.

* ``build_offline_workflow`` wires the framework-free core: SQLite + Text2SQL,
  local document store + extractive answering, keyword router, local validator.
* ``build_real_workflow`` wires LlamaIndex tools (NLSQLTableQueryEngine,
  Docling + Milvus), the OpenRouter Qwen3 LLM and Cleanlab Codex validation.
  Its imports are lazy so the offline path never needs those packages.
* ``build_workflow`` picks one of the two from :class:`~rag_sql_router.config.Settings`.

Both return objects with ``run(question) -> WorkflowResult`` and a ``mode`` attribute.
"""

from __future__ import annotations

from pathlib import Path

from .config import DEFAULT_TOP_K, DEFAULT_TRUST_THRESHOLD, Settings
from .core.db import CityStatsDatabase, ensure_city_database
from .core.retrieval import DocumentStore
from .core.router import HybridWorkflow, KeywordRouter, Router
from .core.tools import DocumentTool, SQLTool, Tool
from .core.validation import LocalValidator, Validator


def build_offline_workflow(
    db_path: str | Path,
    docs_dir: str | Path | None = None,
    trust_threshold: float = DEFAULT_TRUST_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    validator: Validator | None = None,
    router: Router | None = None,
    create_db: bool = True,
) -> HybridWorkflow:
    """Build the offline workflow (creates the SQLite database if it is missing)."""
    db_path = Path(db_path)
    if create_db:
        ensure_city_database(db_path)
    db = CityStatsDatabase(db_path)
    tools: list[Tool] = [SQLTool(db)]
    if docs_dir is not None:
        tools.append(DocumentTool(DocumentStore.from_folder(docs_dir), top_k=top_k))
    return HybridWorkflow(
        tools,
        router=router or KeywordRouter.from_database(db),
        validator=validator or LocalValidator(threshold=trust_threshold),
    )


def build_real_workflow(settings: Settings, validator: Validator | None = None, verbose: bool = False):
    """Build the LlamaIndex/OpenRouter/Milvus/Codex workflow (requires ``requirements-real.txt``)."""
    from .backends.llamaindex_tools import build_document_tool, build_sql_tool
    from .backends.llamaindex_workflow import LlamaIndexHybridWorkflow
    from .backends.openrouter_llm import configure_llamaindex_settings

    if validator is None:
        if settings.has_codex_key:
            from .backends.codex_validator import CodexValidator

            validator = CodexValidator.from_env(threshold=settings.trust_threshold)
        else:
            validator = LocalValidator(threshold=settings.trust_threshold)

    ensure_city_database(settings.db_path)
    llm, _ = configure_llamaindex_settings(model=settings.openrouter_model, api_key=settings.openrouter_api_key)
    tools = [build_sql_tool(settings.db_path)]
    if settings.docs_dir is not None:
        tools.append(
            build_document_tool(settings.docs_dir, validator=validator, milvus_uri=settings.milvus_uri, top_k=settings.top_k)
        )
    return LlamaIndexHybridWorkflow(tools, llm=llm, validator=validator, verbose=verbose)


def build_workflow(settings: Settings, validator: Validator | None = None):
    """Build the workflow for ``settings.resolve_mode()`` (``offline`` or ``real``)."""
    if settings.resolve_mode() == "real":
        return build_real_workflow(settings, validator=validator)
    return build_offline_workflow(
        settings.db_path,
        settings.docs_dir,
        trust_threshold=settings.trust_threshold,
        top_k=settings.top_k,
        validator=validator,
    )
