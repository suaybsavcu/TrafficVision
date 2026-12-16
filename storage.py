"""TrafficVision - SQLite storage shared by main.py (writer) and app.py (dashboard).

Both sides resolve the database path the same way so the dashboard always reads
the file the analysis wrote:
    1. an explicit path (``--db`` in main.py),
    2. the ``TRAFFICVISION_DB`` environment variable,
    3. ``trafficvision.db`` next to this file (repo root).
"""
import os
import sqlite3
from pathlib import Path
from typing import Optional, Union

ENV_VAR = "TRAFFICVISION_DB"
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "trafficvision.db"


def resolve_db_path(explicit: Optional[Union[str, Path]] = None) -> Path:
    """Return the database path using the precedence documented above."""
    if explicit:
        return Path(explicit)
    env_value = os.environ.get(ENV_VAR)
    if env_value:
        return Path(env_value)
    return DEFAULT_DB_PATH


def init_db(db_path: Union[str, Path]) -> sqlite3.Connection:
    """Open (and create if needed) the counts table.

    Databases written by older versions lack the ``direction`` column; it is
    added in place so existing rows are kept (their direction stays NULL).
    """
    db_path = Path(db_path)
    if db_path.parent and not db_path.parent.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS counts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            vehicle_class TEXT,
            speed_kmh REAL,
            direction TEXT
        )
    """)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(counts)")}
    if "direction" not in columns:
        conn.execute("ALTER TABLE counts ADD COLUMN direction TEXT")
    conn.commit()
    return conn


def record_crossing(conn: sqlite3.Connection, timestamp: float, vehicle_class: str,
                    speed_kmh: Optional[float], direction: Optional[str] = None) -> None:
    """Insert one line-crossing event (caller commits).

    ``direction`` is ``"down"`` / ``"up"`` as produced by ``LineCounter``.
    """
    if direction not in (None, "down", "up"):
        raise ValueError(f"direction must be 'down', 'up' or None, got {direction!r}")
    conn.execute(
        "INSERT INTO counts (timestamp, vehicle_class, speed_kmh, direction) VALUES (?, ?, ?, ?)",
        (timestamp, vehicle_class, speed_kmh, direction),
    )
