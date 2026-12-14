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
    """Open (and create if needed) the counts table."""
    db_path = Path(db_path)
    if db_path.parent and not db_path.parent.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS counts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            vehicle_class TEXT,
            speed_kmh REAL
        )
    """)
    conn.commit()
    return conn


def record_crossing(conn: sqlite3.Connection, timestamp: float, vehicle_class: str,
                    speed_kmh: Optional[float]) -> None:
    """Insert one line-crossing event (caller commits)."""
    conn.execute(
        "INSERT INTO counts (timestamp, vehicle_class, speed_kmh) VALUES (?, ?, ?)",
        (timestamp, vehicle_class, speed_kmh),
    )
