"""Tests for the shared SQLite storage helpers."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
