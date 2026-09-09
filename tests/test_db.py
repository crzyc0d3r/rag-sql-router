"""Database seeding and the SELECT-only guard."""

import sqlite3

import pytest

from rag_sql_router.core.db import (
    CITY_ROWS,
    CityStatsDatabase,
    UnsafeSQLError,
    create_city_database,
    ensure_city_database,
    ensure_read_only,
)


def test_seeded_rows_match_reference(db):
    result = db.all_rows()
    assert result.columns == ["city_name", "population", "state"]
    assert sorted(result.rows) == sorted(CITY_ROWS)
    assert result.row_count == 6


def test_distinct_values_and_schema(db):
    assert db.distinct_values("city_name") == sorted(c for c, _, _ in CITY_ROWS)
    assert "Texas" in db.distinct_values("state")
    assert "city_stats" in db.schema_description()
    assert [name for name, _ in db.table_info()] == ["city_name", "population", "state"]


def test_ensure_city_database_does_not_overwrite(tmp_path):
    path = tmp_path / "x.sqlite"
    create_city_database(path, rows=[("Testville", 1, "Nowhere")])
    ensure_city_database(path)
    assert CityStatsDatabase(path).all_rows().rows == [("Testville", 1, "Nowhere")]
    create_city_database(path, overwrite=True)
    assert CityStatsDatabase(path).all_rows().row_count == 6


def test_run_query_select(db):
    result = db.run_query("SELECT population FROM city_stats WHERE city_name = ?", ("Chicago",))
    assert result.rows == [(2665000,)]
    assert "population" in result.as_text()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO city_stats VALUES ('X', 1, 'Y')",
        "DROP TABLE city_stats",
        "DELETE FROM city_stats",
        "UPDATE city_stats SET population = 0",
        "SELECT 1; DROP TABLE city_stats",
        "PRAGMA writable_schema = 1",
        "",
        "-- comment only",
    ],
)
def test_guard_rejects_non_select(db, sql):
    with pytest.raises(UnsafeSQLError):
        db.run_query(sql)


def test_guard_allows_literals_containing_keywords():
    cleaned = ensure_read_only("SELECT * FROM city_stats WHERE state = 'Delete Me' -- trailing comment")
    assert cleaned.startswith("SELECT")


def test_connection_is_read_only_at_sqlite_level(db):
    conn = db.connect(read_only=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO city_stats VALUES ('X', 1, 'Y')")
    finally:
        conn.close()
    assert db.all_rows().row_count == 6
