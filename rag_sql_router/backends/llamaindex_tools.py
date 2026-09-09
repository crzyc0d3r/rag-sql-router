"""LlamaIndex tools for real mode: Text-to-SQL over SQLite and Docling + Milvus document RAG.

* ``build_sql_tool``      -> ``QueryEngineTool`` wrapping ``NLSQLTableQueryEngine`` over the
                             ``city_stats`` table (SQLAlchemy ``SQLDatabase``).
* ``build_document_tool`` -> ``FunctionTool`` that converts PDF/DOCX/PPTX/TXT/MD with Docling,
                             indexes markdown nodes into Milvus (dim 384, ``BAAI/bge-small-en-v1.5``)
                             and validates every answer with the configured ``Validator``
                             (Cleanlab Codex in production) before returning it.

Importing this module requires the real-mode dependencies (``requirements-real.txt``).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from . import MissingDependencyError
from ..core.retrieval import Chunk, RetrievedChunk
from ..core.tools import DOCUMENT_TOOL_DESCRIPTION, DOCUMENT_TOOL_NAME, SQL_TOOL_DESCRIPTION, SQL_TOOL_NAME, ToolOutput
from ..core.validation import FALLBACK_MESSAGE, Validator, apply_guardrail
from ..config import DEFAULT_MILVUS_URI
from .codex_validator import DEFAULT_PROMPT_TEMPLATE

try:
    from llama_index.core import PromptTemplate, SimpleDirectoryReader, SQLDatabase, StorageContext, VectorStoreIndex
    from llama_index.core.node_parser import MarkdownNodeParser
    from llama_index.core.query_engine import NLSQLTableQueryEngine
    from llama_index.core.tools import FunctionTool, QueryEngineTool
except ImportError as exc:  # pragma: no cover - exercised only without the optional deps
    raise MissingDependencyError("llama-index", __name__, str(exc)) from exc
try:
    from sqlalchemy import create_engine
except ImportError as exc:  # pragma: no cover
    raise MissingDependencyError("sqlalchemy", __name__, str(exc)) from exc

EMBEDDING_DIM = 384
DOCUMENT_QA_TEMPLATE = DEFAULT_PROMPT_TEMPLATE.replace("{context}", "{context_str}").replace("{query}", "{query_str}")


def build_sql_tool(db_path: str | Path, table_name: str = "city_stats") -> Any:
    """Create the ``sql_tool`` (``NLSQLTableQueryEngine`` over the SQLite file)."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"database file not found: {db_path} (run: python -m rag_sql_router init-db)")
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    sql_database = SQLDatabase(engine, include_tables=[table_name])
    query_engine = NLSQLTableQueryEngine(sql_database=sql_database, tables=[table_name])
    return QueryEngineTool.from_defaults(
        query_engine=query_engine, name=SQL_TOOL_NAME, description=SQL_TOOL_DESCRIPTION
    )


def build_document_index(
    docs_dir: str | Path,
    milvus_uri: str = DEFAULT_MILVUS_URI,
    collection_name: str | None = None,
    show_progress: bool = False,
) -> Any:
    """Convert documents with Docling and index them into a fresh Milvus collection."""
    from llama_index.readers.docling import DoclingReader
    from llama_index.vector_stores.milvus import MilvusVectorStore

    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"document folder not found: {docs_dir}")
    reader = DoclingReader()
    loader = SimpleDirectoryReader(
        input_dir=str(docs_dir),
        file_extractor={".pdf": reader, ".docx": reader, ".pptx": reader, ".txt": reader, ".md": reader},
    )
    documents = loader.load_data()
    vector_store = MilvusVectorStore(
        uri=milvus_uri,
        dim=EMBEDDING_DIM,
        overwrite=True,
        collection_name=collection_name or f"rag_sql_router_{uuid.uuid4().hex}",
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(
        documents,
        transformations=[MarkdownNodeParser()],
        storage_context=storage_context,
        show_progress=show_progress,
    )


def build_document_tool(
    docs_dir: str | Path,
    validator: Validator | None = None,
    milvus_uri: str = DEFAULT_MILVUS_URI,
    top_k: int = 3,
    fallback: str = FALLBACK_MESSAGE,
    collection_name: str | None = None,
) -> Any:
    """Create the ``document_tool`` (Docling + Milvus RAG with validation on every call).

    The tool function returns a dict with the (possibly guardrailed) ``response``,
    the ``draft`` answer, the retrieved ``context``/``chunks`` and, when a
    validator is configured, the serialized ``trust_report``.
    """
    index = build_document_index(docs_dir, milvus_uri=milvus_uri, collection_name=collection_name)
    query_engine = index.as_query_engine(
        text_qa_template=PromptTemplate(DOCUMENT_QA_TEMPLATE), similarity_top_k=top_k
    )

    def document_query_tool(query: str) -> dict:
        """Answer a question from the indexed documents and validate the answer."""
        response_obj = query_engine.query(query)
        draft = str(response_obj)
        source_nodes = list(getattr(response_obj, "source_nodes", []) or [])
        chunks = [
            RetrievedChunk(
                Chunk(
                    chunk_id=i,
                    source=str((node.node.metadata or {}).get("file_name", node.node.node_id)),
                    heading=str((node.node.metadata or {}).get("header_path", "")),
                    text=node.node.get_content(),
                ),
                float(node.score or 0.0),
            )
            for i, node in enumerate(source_nodes)
        ]
        context = "\n".join(chunk.chunk.text for chunk in chunks)
        payload: dict[str, Any] = {
            "response": draft,
            "draft": draft,
            "context": context,
            "chunks": [chunk.to_dict() for chunk in chunks],
        }
        if validator is not None:
            tool_output = ToolOutput(DOCUMENT_TOOL_NAME, "documents", success=True, context=context, chunks=chunks)
            messages = [{"role": "user", "content": DEFAULT_PROMPT_TEMPLATE.format(context=context, query=query)}]
            report = validator.validate(query, context, draft, tool_output=tool_output, messages=messages)
            payload["response"] = apply_guardrail(report, draft, fallback)
            payload["trust_report"] = report.to_dict()
        return payload

    return FunctionTool.from_defaults(
        fn=document_query_tool, name=DOCUMENT_TOOL_NAME, description=DOCUMENT_TOOL_DESCRIPTION
    )
