"""Framework-free core of rag-sql-router (stdlib + numpy only).

Modules:

* ``db``          - SQLite ``city_stats`` creation and read-only querying
* ``text2sql``    - deterministic natural language -> SQL for the city_stats schema
* ``retrieval``   - local document store (hashed TF-IDF) and extractive answering
* ``tools``       - the ``Tool`` interface and the offline sql/document tools
* ``router``      - tool selection and the five-step ``HybridWorkflow``
* ``validation``  - ``Validator`` interface, ``TrustReport`` and ``LocalValidator``
* ``textutils``   - tokenizer, stemmer and sentence splitter shared by the above
"""

from .db import CITY_ROWS, CityStatsDatabase, QueryResult, UnsafeSQLError, create_city_database, ensure_read_only
from .retrieval import NOT_ENOUGH_CONTEXT, DocumentStore, ExtractiveAnswerer, RetrievedChunk
from .router import HybridWorkflow, KeywordRouter, Router, RoutingDecision, TraceStep, WorkflowResult
from .text2sql import Text2SQLEngine, Translation
from .tools import DocumentTool, SQLTool, Tool, ToolOutput, TranslatedQuery
from .validation import FALLBACK_MESSAGE, EvalCheck, LocalValidator, TrustReport, Validator, apply_guardrail

__all__ = [
    "CITY_ROWS",
    "CityStatsDatabase",
    "QueryResult",
    "UnsafeSQLError",
    "create_city_database",
    "ensure_read_only",
    "NOT_ENOUGH_CONTEXT",
    "DocumentStore",
    "ExtractiveAnswerer",
    "RetrievedChunk",
    "HybridWorkflow",
    "KeywordRouter",
    "Router",
    "RoutingDecision",
    "TraceStep",
    "WorkflowResult",
    "Text2SQLEngine",
    "Translation",
    "DocumentTool",
    "SQLTool",
    "Tool",
    "ToolOutput",
    "TranslatedQuery",
    "FALLBACK_MESSAGE",
    "EvalCheck",
    "LocalValidator",
    "TrustReport",
    "Validator",
    "apply_guardrail",
]
