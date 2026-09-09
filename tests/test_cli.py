"""CLI smoke tests (`python -m rag_sql_router ...`)."""

import json
import os
import subprocess
import sys


def _run(project_root, *args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "CODEX_API_KEY")}
    env["RAG_SQL_ROUTER_MODE"] = "offline"
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "rag_sql_router", *args],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def test_init_db_creates_database(project_root, tmp_path):
    db_file = tmp_path / "cli.sqlite"
    proc = _run(project_root, "init-db", "--db", str(db_file))
    assert proc.returncode == 0, proc.stderr
    assert "6 rows" in proc.stdout
    assert db_file.exists()
    proc = _run(project_root, "init-db", "--db", str(db_file))
    assert "already exists" in proc.stdout


def test_ask_sql_question(project_root, tmp_path):
    db_file = tmp_path / "cli.sqlite"
    proc = _run(project_root, "ask", "What is the population of Chicago?", "--db", str(db_file), "--offline")
    assert proc.returncode == 0, proc.stderr
    assert "Tool used   : sql_tool" in proc.stdout
    assert "SELECT city_name, population" in proc.stdout
    assert "The population of Chicago is 2,665,000." in proc.stdout
    assert "Trust score" in proc.stdout and "[PASS]" in proc.stdout
    assert "grounding" in proc.stdout
    assert "creating" in proc.stderr  # database auto-created with a note


def test_ask_document_question_with_docs_folder(project_root, tmp_path, sample_docs_dir):
    proc = _run(
        project_root, "ask", "What are the core hours for remote employees?",
        "--db", str(tmp_path / "cli.sqlite"), "--docs", str(sample_docs_dir), "--verbose",
    )
    assert proc.returncode == 0, proc.stderr
    assert "Tool used   : document_tool" in proc.stdout
    assert "remote_work_handbook.md" in proc.stdout
    assert "core hours from 10 AM to 3 PM" in proc.stdout
    assert "5. validation" in proc.stdout


def test_ask_unanswerable_question_json(project_root, tmp_path, sample_docs_dir):
    proc = _run(project_root, "ask", "What is the capital of France?", "--db", str(tmp_path / "cli.sqlite"), "--docs", str(sample_docs_dir), "--json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["guardrailed"] is True
    assert data["trust"]["should_guardrail"] is True
    assert data["answer"].startswith("I'm sorry")


def test_ask_missing_docs_folder_fails_cleanly(project_root, tmp_path):
    proc = _run(project_root, "ask", "anything", "--db", str(tmp_path / "cli.sqlite"), "--docs", str(tmp_path / "missing"))
    assert proc.returncode == 2
    assert "document folder not found" in proc.stderr
