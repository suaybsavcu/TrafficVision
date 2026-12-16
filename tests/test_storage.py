"""Tests for the shared SQLite storage helpers."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sqlite3  # noqa: E402

import pytest  # noqa: E402

import storage  # noqa: E402


def test_default_path_is_repo_root(monkeypatch):
    monkeypatch.delenv(storage.ENV_VAR, raising=False)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert storage.resolve_db_path() == storage.DEFAULT_DB_PATH
    assert str(storage.DEFAULT_DB_PATH.parent) == repo_root


def test_env_var_overrides_default(monkeypatch, tmp_path):
    monkeypatch.setenv(storage.ENV_VAR, str(tmp_path / "env.db"))
    assert storage.resolve_db_path() == tmp_path / "env.db"


def test_explicit_path_wins_over_env(monkeypatch, tmp_path):
    monkeypatch.setenv(storage.ENV_VAR, str(tmp_path / "env.db"))
    assert storage.resolve_db_path(tmp_path / "cli.db") == tmp_path / "cli.db"


def test_init_and_record_roundtrip(tmp_path):
    db = tmp_path / "sub" / "counts.db"
    conn = storage.init_db(db)
    storage.record_crossing(conn, 1.0, "car", 42.5)
    storage.record_crossing(conn, 2.0, "bus", None)
    conn.commit()
    rows = conn.execute("SELECT vehicle_class, speed_kmh FROM counts ORDER BY id").fetchall()
    conn.close()
    assert rows == [("car", 42.5), ("bus", None)]
    # Re-opening an existing DB must not fail or wipe rows.
    conn = storage.init_db(db)
    assert conn.execute("SELECT COUNT(*) FROM counts").fetchone()[0] == 2
    conn.close()


def test_direction_is_stored(tmp_path):
    conn = storage.init_db(tmp_path / "d.db")
    storage.record_crossing(conn, 1.0, "car", 30.0, direction="down")
    storage.record_crossing(conn, 2.0, "truck", 25.0, direction="up")
    conn.commit()
    rows = conn.execute("SELECT direction FROM counts ORDER BY id").fetchall()
    conn.close()
    assert rows == [("down",), ("up",)]


def test_invalid_direction_rejected(tmp_path):
    conn = storage.init_db(tmp_path / "d.db")
    with pytest.raises(ValueError):
        storage.record_crossing(conn, 1.0, "car", 30.0, direction="left")
    conn.close()


def test_old_schema_is_migrated(tmp_path):
    db = tmp_path / "old.db"
    old = sqlite3.connect(db)
    old.execute("CREATE TABLE counts (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "timestamp REAL, vehicle_class TEXT, speed_kmh REAL)")
    old.execute("INSERT INTO counts (timestamp, vehicle_class, speed_kmh) VALUES (1.0, 'car', 40.0)")
    old.commit()
    old.close()

    conn = storage.init_db(db)
    storage.record_crossing(conn, 2.0, "bus", 20.0, direction="up")
    conn.commit()
    rows = conn.execute("SELECT vehicle_class, direction FROM counts ORDER BY id").fetchall()
    conn.close()
    assert rows == [("car", None), ("bus", "up")]
