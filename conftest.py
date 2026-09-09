"""Pytest configuration: make the package importable without installation and share fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_sql_router.core.db import CityStatsDatabase, create_city_database  # noqa: E402
from rag_sql_router.core.retrieval import DocumentStore  # noqa: E402
from rag_sql_router.factory import build_offline_workflow  # noqa: E402

SAMPLE_DOCS = PROJECT_ROOT / "sample_docs"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_docs_dir() -> Path:
    return SAMPLE_DOCS


@pytest.fixture(scope="session")
def db_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("db") / "city_database.sqlite"
    create_city_database(path)
    return path


@pytest.fixture(scope="session")
def db(db_path) -> CityStatsDatabase:
    return CityStatsDatabase(db_path)


@pytest.fixture(scope="session")
def store() -> DocumentStore:
    return DocumentStore.from_folder(SAMPLE_DOCS)


@pytest.fixture(scope="session")
def workflow(db_path):
    return build_offline_workflow(db_path, SAMPLE_DOCS, create_db=False)
