"""Event-driven LlamaIndex agent workflow for real mode.

:class:`RouterOutputAgentWorkflow` is a LlamaIndex ``Workflow`` whose steps
mirror the reference design::

    prepare_chat -> chat -> dispatch_calls -> call_tool (xN) -> gather -> chat ... -> StopEvent

The ``chat`` step asks the LLM (``achat_with_tools``) which tool to call; tool
results are appended to the chat history and the loop continues until the LLM
answers without requesting a tool. :class:`LlamaIndexHybridWorkflow` wraps it
behind the same ``run(question) -> WorkflowResult`` contract as the offline
:class:`~rag_sql_router.core.router.HybridWorkflow`, adding the validation
step (Cleanlab Codex or the local validator) and the guardrail.

Importing this module requires the real-mode dependencies (``requirements-real.txt``).
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Awaitable, Dict, List, Optional

from . import MissingDependencyError
from ..core.retrieval import Chunk, RetrievedChunk
from ..core.router import RoutingDecision, TraceStep, WorkflowResult
from ..core.tools import DOCUMENT_TOOL_NAME, SQL_TOOL_NAME, ToolOutput, TranslatedQuery
from ..core.validation import FALLBACK_MESSAGE, LocalValidator, TrustReport, Validator, apply_guardrail

try:
    from llama_index.core.llms import ChatMessage
    from llama_index.core.llms.llm import LLM, ToolSelection
    from llama_index.core.tools import BaseTool
    from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
except ImportError as exc:  # pragma: no cover - exercised only without the optional deps
    raise MissingDependencyError("llama-index", __name__, str(exc)) from exc


# ----------------------------------------------------------------------- events
class InputEvent(Event):
    """The chat history is ready for the LLM."""


class GatherToolsEvent(Event):
    """The LLM requested one or more tool calls."""

    tool_calls: Any


class ToolCallEvent(Event):
    """A single tool call to execute."""

    tool_call: ToolSelection


class ToolCallEventResult(Event):
    """The chat message produced by one tool call."""

    msg: ChatMessage


@dataclass
class ToolRecord:
    """What a tool returned, kept for the final WorkflowResult."""

    tool_name: str
    kwargs: dict
    content: str
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    context: str = ""
    trust_report: dict | None = None
    error: str | None = None


# --------------------------------------------------------------------- workflow
class RouterOutputAgentWorkflow(Workflow):
    """LLM tool-selection loop over ``sql_tool`` / ``document_tool``."""

    def __init__(
        self,
        tools: List[BaseTool],
        llm: Optional[LLM] = None,
        timeout: Optional[float] = 120.0,
        verbose: bool = False,
        chat_history: Optional[List[ChatMessage]] = None,
        **kwargs: Any,
    ):
        super().__init__(timeout=timeout, verbose=verbose, **kwargs)
        self.tools: List[BaseTool] = list(tools)
        self.tools_dict: Dict[str, BaseTool] = {tool.metadata.name: tool for tool in self.tools}
        if llm is None:
            from llama_index.core import Settings

            llm = Settings.llm
        if llm is None:
            raise ValueError("no LLM provided and llama_index Settings.llm is not configured")
        self.llm: LLM = llm
        self.chat_history: List[ChatMessage] = chat_history or []
        self.tool_records: List[ToolRecord] = []
        self.verbose = verbose

    def reset(self) -> None:
        self.chat_history = []
        self.tool_records = []

    @step
    async def prepare_chat(self, ev: StartEvent) -> InputEvent:
        message = ev.get("message")
        if message is None:
            raise ValueError("'message' field is required")
        self.chat_history.append(ChatMessage(role="user", content=message))
        return InputEvent()

    @step
    async def chat(self, ev: InputEvent) -> GatherToolsEvent | StopEvent:
        chat_res = await self.llm.achat_with_tools(
            self.tools, chat_history=self.chat_history, verbose=self.verbose, allow_parallel_tool_calls=True
        )
        tool_calls = self.llm.get_tool_calls_from_response(chat_res, error_on_no_tool_call=False)
        self.chat_history.append(chat_res.message)
        if not tool_calls:
            return StopEvent(result=chat_res.message.content or "")
        return GatherToolsEvent(tool_calls=tool_calls)

    @step
    async def dispatch_calls(self, ctx: Context, ev: GatherToolsEvent) -> ToolCallEvent:
        tool_calls = list(ev.tool_calls)
        await _ctx_set(ctx, "num_tool_calls", len(tool_calls))
        for tool_call in tool_calls:
            ctx.send_event(ToolCallEvent(tool_call=tool_call))
        return None  # events were emitted via ctx.send_event

    @step
    async def call_tool(self, ev: ToolCallEvent) -> ToolCallEventResult:
        tool_call = ev.tool_call
        record = ToolRecord(tool_name=tool_call.tool_name, kwargs=dict(tool_call.tool_kwargs or {}), content="")
        additional_kwargs: dict[str, Any] = {"tool_call_id": tool_call.tool_id, "name": tool_call.tool_name}
        try:
            tool = self.tools_dict[tool_call.tool_name]
            output = await tool.acall(**tool_call.tool_kwargs)
            _fill_record(record, output)
            additional_kwargs["tool_used"] = tool_call.tool_name
            if record.trust_report is not None:
                additional_kwargs["trust_score"] = record.trust_report.get("trust_score")
        except Exception as exc:  # keep the loop alive; the validator will flag the failure
            record.error = f"{type(exc).__name__}: {exc}"
            record.content = f"Error executing tool: {record.error}"
        self.tool_records.append(record)
        msg = ChatMessage(role="tool", content=record.content, additional_kwargs=additional_kwargs)
        return ToolCallEventResult(msg=msg)

    @step
    async def gather(self, ctx: Context, ev: ToolCallEventResult) -> InputEvent | StopEvent | None:
        expected = await _ctx_get(ctx, "num_tool_calls")
        tool_events = ctx.collect_events(ev, [ToolCallEventResult] * int(expected))
        if not tool_events:
            return None
        for tool_event in tool_events:
            self.chat_history.append(tool_event.msg)
        return InputEvent()


async def _ctx_set(ctx: Any, key: str, value: Any) -> None:
    store = getattr(ctx, "store", None)
    if store is not None and hasattr(store, "set"):
        await store.set(key, value)
    else:
        await ctx.set(key, value)


async def _ctx_get(ctx: Any, key: str) -> Any:
    store = getattr(ctx, "store", None)
    if store is not None and hasattr(store, "get"):
        return await store.get(key)
    return await ctx.get(key)


def _fill_record(record: ToolRecord, output: Any) -> None:
    """Extract answer text, SQL, rows and chunks from a LlamaIndex ``ToolOutput``."""
    raw = getattr(output, "raw_output", output)
    content = getattr(output, "content", None)
    if isinstance(raw, dict) and "response" in raw:  # document_tool payload
        record.content = str(raw.get("response") or "")
        record.context = str(raw.get("context") or "")
        record.trust_report = raw.get("trust_report")
        record.chunks = [
            RetrievedChunk(
                Chunk(int(c.get("chunk_id", i)), str(c.get("source", "")), str(c.get("heading", "")), str(c.get("text", ""))),
                float(c.get("score", 0.0)),
            )
            for i, c in enumerate(raw.get("chunks") or [])
        ]
        return
    record.content = str(content if content is not None else raw)
    metadata = getattr(raw, "metadata", None) or {}
    if isinstance(metadata, dict):
        record.sql = metadata.get("sql_query")
        result = metadata.get("result")
        if isinstance(result, list):
            record.rows = [tuple(row) if isinstance(row, (list, tuple)) else (row,) for row in result]
        col_keys = metadata.get("col_keys")
        if isinstance(col_keys, list):
            record.columns = [str(c) for c in col_keys]
    parts = [f"SQL: {record.sql}"] if record.sql else []
    if record.rows:
        parts.append("Rows: " + "; ".join(", ".join(str(v) for v in row) for row in record.rows))
    parts.append(record.content)
    record.context = "\n".join(parts)


def run_coroutine(coro: Awaitable[Any]) -> Any:
    """Run ``coro`` to completion, also inside environments that already run an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    try:
        import nest_asyncio

        nest_asyncio.apply()
        return asyncio.get_event_loop().run_until_complete(coro)
    except ImportError:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()


class LlamaIndexHybridWorkflow:
    """Real-mode workflow exposing ``run(question) -> WorkflowResult``."""

    mode = "real"

    def __init__(
        self,
        tools: List[BaseTool],
        llm: LLM,
        validator: Validator | None = None,
        fallback: str = FALLBACK_MESSAGE,
        timeout: float = 120.0,
        verbose: bool = False,
    ):
        self.tools = list(tools)
        self.llm = llm
        self.validator = validator or LocalValidator()
        self.fallback = fallback
        self.timeout = timeout
        self.verbose = verbose

    def run(self, question: str) -> WorkflowResult:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        workflow = RouterOutputAgentWorkflow(tools=self.tools, llm=self.llm, timeout=self.timeout, verbose=self.verbose)
        final_text = str(run_coroutine(workflow.run(message=question)) or "")
        records = workflow.tool_records
        trace: list[TraceStep] = []

        tool_used = ", ".join(dict.fromkeys(r.tool_name for r in records)) or None
        decision = RoutingDecision(
            tool_used,
            "selected by the LLM through tool calling" if records else "the LLM answered without calling a tool",
        )
        trace.append(TraceStep(1, "tool selection", decision.reason, {"tool": tool_used}))

        primary = records[-1] if records else None
        translated = None
        output = None
        if primary is not None:
            kind = "sql" if primary.tool_name == SQL_TOOL_NAME else "retrieval"
            query_text = primary.sql if kind == "sql" else str(primary.kwargs.get("query") or primary.kwargs or question)
            translated = TranslatedQuery(kind, query_text, ok=primary.error is None, reason=primary.error or "")
            output = ToolOutput(
                primary.tool_name,
                "sql" if kind == "sql" else "documents",
                success=primary.error is None,
                context="\n\n".join(r.context for r in records if r.context),
                error=primary.error,
                sql=primary.sql,
                columns=primary.columns,
                rows=primary.rows,
                chunks=primary.chunks,
                details={"tool_kwargs": primary.kwargs, "tool_calls": len(records)},
            )
            trace.append(TraceStep(2, "query translation", f"{kind} query: {query_text}", translated.to_dict()))
            evidence = f"{len(primary.rows)} row(s)" if kind == "sql" else f"{len(primary.chunks)} chunk(s)"
            trace.append(TraceStep(3, "tool execution", f"{primary.tool_name} returned {evidence}",
                                   {"success": output.success, "error": primary.error}))
        else:
            trace.append(TraceStep(2, "query translation", "skipped (no tool call)"))
            trace.append(TraceStep(3, "tool execution", "skipped (no tool call)"))
        trace.append(TraceStep(4, "answer generation", final_text, {"draft_answer": final_text}))

        doc_reports = [r.trust_report for r in records if r.trust_report and r.tool_name == DOCUMENT_TOOL_NAME]
        if doc_reports:
            report = TrustReport.from_dict(doc_reports[-1])
        else:
            report = self.validator.validate(question, output.context if output else "", final_text, tool_output=output)
        final = apply_guardrail(report, final_text, self.fallback)
        trace.append(TraceStep(5, "validation",
                               f"{report.validator} validator: trust {report.trust_score:.2f}, "
                               f"{'guardrailed' if report.should_guardrail else 'passed'} - {report.reasoning}",
                               {"trust_score": report.trust_score, "should_guardrail": report.should_guardrail}))

        return WorkflowResult(
            question=question,
            answer=final,
            draft_answer=final_text,
            tool_used=tool_used,
            routing=decision,
            trust=report,
            translated=translated,
            tool_output=output,
            guardrailed=final != final_text,
            trace=trace,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            mode=self.mode,
        )
