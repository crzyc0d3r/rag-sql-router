"""Command-line interface.

Examples::

    python -m rag_sql_router init-db
    python -m rag_sql_router ask "What is the population of Chicago?"
    python -m rag_sql_router ask "How much is the daily meal allowance?" --docs sample_docs/
    python -m rag_sql_router ask "Which cities have a population above 2 million?" --json

Mode is ``auto`` by default: real mode is used only when ``OPENROUTER_API_KEY``
is set and the real-mode dependencies are installed; otherwise the offline
core runs. ``--offline`` / ``--real`` force a mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import DEFAULT_TOP_K, DEFAULT_TRUST_THRESHOLD, Settings
from .core.db import CityStatsDatabase, create_city_database
from .core.router import WorkflowResult
from .factory import build_workflow

LABEL_WIDTH = 12


def _line(label: str, value: str) -> str:
    return f"{label:<{LABEL_WIDTH}}: {value}"


def format_result(result: WorkflowResult, verbose: bool = False) -> str:
    """Render a WorkflowResult as plain text for the terminal."""
    report = result.trust
    lines = [
        _line("Question", result.question),
        _line("Mode", result.mode),
        _line("Tool used", f"{result.tool_used} ({result.routing.reason})"),
    ]
    if result.tool_output is not None and result.tool_output.kind == "sql":
        lines.append(_line("SQL", result.sql or f"n/a ({result.translated.reason if result.translated else 'no translation'})"))
        if result.tool_output.success:
            header = f"Rows ({len(result.rows)})"
            rows_text = "; ".join(str(row) for row in result.rows[:10]) or "(none)"
            lines.append(_line(header, rows_text))
    elif result.tool_output is not None:
        lines.append(_line("Query", result.translated.text if result.translated else "n/a"))
        lines.append(f"Retrieved chunks ({len(result.chunks)}):")
        for item in result.chunks:
            snippet = item.chunk.text.replace("\n", " ")
            snippet = snippet[:160] + ("..." if len(snippet) > 160 else "")
            lines.append(f"  - [{item.chunk.source} | score {item.score:.2f}] {snippet}")
    lines.append("")
    lines.append(_line("Answer", result.answer))
    if result.guardrailed:
        lines.append(_line("Draft", result.draft_answer))
    lines.append("")
    lines.append(
        _line(
            "Trust score",
            f"{report.trust_score:.2f}  [{'GUARDRAILED' if report.should_guardrail else 'PASS'}]  "
            f"(validator: {report.validator}, threshold: {report.threshold:.2f})",
        )
    )
    lines.append(f"{'Reasoning':<{LABEL_WIDTH}}: {report.reasoning}")
    lines.append("Evaluation details:")
    for name, check in report.evals.items():
        lines.append(f"  {name:<22}{check.score:>5.2f}  {check.reasoning}")
    if verbose:
        lines.append("Trace:")
        for step in result.trace:
            lines.append(f"  {step.step}. {step.name}: {step.detail}")
    lines.append(f"{'Elapsed':<{LABEL_WIDTH}}: {result.elapsed_ms:.0f} ms")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_sql_router",
        description="Trustworthy hybrid agentic RAG: route questions to Text-to-SQL or document RAG, then validate.",
    )
    parser.add_argument("--version", action="version", version=f"rag-sql-router {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer one question through the five-step workflow")
    ask.add_argument("question", help="the natural-language question")
    ask.add_argument("--docs", type=Path, default=None, help="folder with .md/.txt documents (default: sample_docs/)")
    ask.add_argument("--no-docs", action="store_true", help="register only the SQL tool")
    ask.add_argument("--db", type=Path, default=None, help="SQLite database path (created if missing)")
    mode = ask.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="force the offline core (default when no API key is set)")
    mode.add_argument("--real", action="store_true", help="force real mode (LlamaIndex + OpenRouter + Milvus + Codex)")
    ask.add_argument("--threshold", type=float, default=DEFAULT_TRUST_THRESHOLD, help="guardrail trust threshold")
    ask.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="chunks to retrieve for document questions")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    ask.add_argument("--verbose", "-v", action="store_true", help="also print the step trace")

    init = sub.add_parser("init-db", help="create and seed the city_stats SQLite database")
    init.add_argument("--db", type=Path, default=None, help="database path (default: ./city_database.sqlite)")
    init.add_argument("--force", action="store_true", help="overwrite an existing database")
    return parser


def cmd_init_db(args: argparse.Namespace) -> int:
    settings = Settings.from_env(db_path=args.db)
    path = settings.db_path
    if path.exists() and not args.force:
        print(f"Database already exists: {path} (use --force to recreate)")
        return 0
    create_city_database(path, overwrite=True)
    print(f"Created {path} with {CityStatsDatabase(path).all_rows().row_count} rows in table city_stats")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    mode = "offline" if args.offline else "real" if args.real else None
    settings = Settings.from_env(
        mode=mode,
        db_path=args.db,
        docs_dir=args.docs,
        trust_threshold=args.threshold,
        top_k=args.top_k,
    )
    if args.no_docs:
        settings.docs_dir = None
    if settings.docs_dir is not None and not Path(settings.docs_dir).is_dir():
        print(f"error: document folder not found: {settings.docs_dir}", file=sys.stderr)
        return 2
    if settings.mode == "auto" and settings.has_llm_key and settings.resolve_mode() == "offline":
        print("note: OPENROUTER_API_KEY is set but the real-mode dependencies are missing; using offline mode "
              "(pip install -r requirements-real.txt)", file=sys.stderr)
    if not settings.db_path.exists():
        print(f"note: database not found, creating {settings.db_path}", file=sys.stderr)
    try:
        workflow = build_workflow(settings)
        result = workflow.run(args.question)
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_result(result, verbose=args.verbose))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return cmd_ask(args)
    if args.command == "init-db":
        return cmd_init_db(args)
    parser.print_help()
    return 1
