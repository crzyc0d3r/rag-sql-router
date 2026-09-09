"""Settings, default paths and mode resolution (offline vs real).

Environment variables (see ``.env.example``):

* ``OPENROUTER_API_KEY`` / ``OPENROUTER_MODEL`` - LLM access via OpenRouter (real mode)
* ``CODEX_API_KEY``                             - Cleanlab Codex validation (real mode)
* ``MILVUS_URI``                                - Milvus endpoint (real mode)
* ``RAG_SQL_ROUTER_MODE``                       - ``auto`` (default), ``offline`` or ``real``

Secrets are only ever read from the environment (or a local ``.env`` file);
nothing is written back to disk.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "city_database.sqlite"
DEFAULT_DOCS_DIR = PROJECT_ROOT / "sample_docs"
DEFAULT_OPENROUTER_MODEL = "qwen/qwen3-coder"
DEFAULT_MILVUS_URI = "http://localhost:19530"
DEFAULT_TRUST_THRESHOLD = 0.5
DEFAULT_TOP_K = 3
MODES = ("auto", "offline", "real")


def load_dotenv(path: str | Path | None = None, override: bool = False) -> dict[str, str]:
    """Minimal ``.env`` loader (KEY=VALUE lines, ``#`` comments). Returns the values read."""
    path = Path(path) if path else PROJECT_ROOT / ".env"
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key and (override or key not in os.environ):
            os.environ[key] = value
        values[key] = value
    return values


def default_docs_dir() -> Path | None:
    """The bundled ``sample_docs`` folder if it exists (project checkout or current directory)."""
    for candidate in (DEFAULT_DOCS_DIR, Path.cwd() / "sample_docs"):
        if candidate.is_dir():
            return candidate
    return None


@dataclass
class Settings:
    mode: str = "auto"
    db_path: Path = DEFAULT_DB_PATH
    docs_dir: Path | None = None
    trust_threshold: float = DEFAULT_TRUST_THRESHOLD
    top_k: int = DEFAULT_TOP_K
    openrouter_api_key: str | None = None
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    codex_api_key: str | None = None
    milvus_uri: str = DEFAULT_MILVUS_URI

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        load_dotenv()
        settings = cls(
            mode=os.environ.get("RAG_SQL_ROUTER_MODE", "auto").lower(),
            db_path=Path(os.environ.get("RAG_SQL_ROUTER_DB", DEFAULT_DB_PATH)),
            docs_dir=default_docs_dir(),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY") or None,
            openrouter_model=os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            codex_api_key=os.environ.get("CODEX_API_KEY") or None,
            milvus_uri=os.environ.get("MILVUS_URI", DEFAULT_MILVUS_URI),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(settings, key, value)
        if settings.mode not in MODES:
            raise ValueError(f"unknown mode {settings.mode!r}; expected one of {MODES}")
        settings.db_path = Path(settings.db_path)
        if settings.docs_dir is not None:
            settings.docs_dir = Path(settings.docs_dir)
        return settings

    @property
    def has_llm_key(self) -> bool:
        return bool(self.openrouter_api_key)

    @property
    def has_codex_key(self) -> bool:
        return bool(self.codex_api_key)

    def resolve_mode(self) -> str:
        """Return ``"real"`` or ``"offline"``; ``auto`` picks real only when a key and the deps exist."""
        if self.mode in ("offline", "real"):
            return self.mode
        from .backends import real_dependencies_available

        return "real" if self.has_llm_key and real_dependencies_available() else "offline"
