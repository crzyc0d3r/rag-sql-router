"""Real-mode backends (LlamaIndex, Milvus, Docling, OpenRouter, Cleanlab Codex).

Every module in this package imports its heavy dependency lazily and raises a
:class:`MissingDependencyError` (a subclass of ``ImportError``) with an
actionable message when the optional package is not installed. The offline
core never imports anything from here.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

REAL_REQUIREMENTS_FILE = "requirements-real.txt"


class MissingDependencyError(ImportError):
    """Raised when a real-mode backend is used without its optional dependency."""

    def __init__(self, package: str, module: str, detail: str = ""):
        self.package = package
        self.module = module
        message = (
            f"{module} requires the optional package '{package}', which is not installed. "
            f"Install the real-mode dependencies with: pip install -r {REAL_REQUIREMENTS_FILE}"
        )
        if detail:
            message += f" ({detail})"
        super().__init__(message)


def require(module_name: str, package: str, caller: str) -> ModuleType:
    """Import ``module_name`` or raise :class:`MissingDependencyError` naming ``package``."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise MissingDependencyError(package, caller, str(exc)) from exc


def dependency_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def real_dependencies_available() -> bool:
    """True when LlamaIndex core and the OpenRouter LLM integration are importable."""
    return dependency_available("llama_index.core") and dependency_available("llama_index.llms.openrouter")


__all__ = ["MissingDependencyError", "require", "dependency_available", "real_dependencies_available"]
