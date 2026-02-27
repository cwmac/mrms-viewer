"""
GLM SQLite database layer.

Two tables:
  seen_files   -- tracks which S3 keys have been ingested (deduplication)
  seen_flashes -- the processed flash records ready for display

WAL mode allows the Dash callback thread to read while the poller writes.
"""

import sqlite3
import threading
import time
from pathlib import Path
from contextlib import contextmanager

import config
from modules.utils import logger

DB_PATH: Path = config.DATA_DIR / 'glm.db'

_write_lock = threading.Lock()

# ── DDL ──────────────────────────────────────────────────────────────────────

_CREATE_SEEN_FILES = """
CREATE TABLE IF NOT EXISTS seen_files (
    s3_key      TEXT PRIMARY KEY,
    satellite   TEXT NOT NULL,
    file_start  REAL NOT NULL,
    ingested_at REAL NOT NULL
);
"""

_CREATE_SEEN_FLASHES = """
CREATE TABLE IF NOT EXISTS seen_flashes (
    flash_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    flash_time    REAL    NOT NULL,
    lat           REAL    NOT NULL,
    lon           REAL    NOT NULL,
    flash_area    REAL    NOT NULL DEFAULT 0,
    quality_flag  INTEGER NOT NULL DEFAULT 0,
    satellite     TEXT    NOT NULL
);
"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_flash_time ON seen_flashes(flash_time);",
    "CREATE INDEX IF NOT EXISTS idx_seen_files_start ON seen_files(file_start);",
]


# ── Initialization ───────────────────────────────────────────────────────────

def _needs_schema_migration(conn: sqlite3.Connection) -> bool:
    """Check if seen_flashes has old energy_j column."""
    cursor = conn.execute("PRAGMA table_info(seen_flashes)")
    cols = {row[1] for row in cursor.fetchall()}
    return 'energy_j' in cols


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables and indexes, set WAL mode.

    If the old schema (energy_j column) is detected, drops and
    recreates seen_flashes. Data is transient and repopulated quickly.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(_CREATE_SEEN_FILES)

    # Migrate old schema if needed
    try:
        if _needs_schema_migration(conn):
            logger.info("GLM DB schema changed, dropping old tables")
            conn.execute("DROP TABLE IF EXISTS seen_flashes;")
            conn.execute("DELETE FROM seen_files;")
            conn.commit()
    except sqlite3.OperationalError:
        pass  # Table doesn't exist yet

    conn.execute(_CREATE_SEEN_FLASHES)
    for idx_sql in _CREATE_INDEXES:
        conn.execute(idx_sql)
    conn.commit()
    conn.close()
    logger.info(f"GLM database initialized: {db_path}")


# ── Context managers ─────────────────────────────────────────────────────────

@contextmanager
def get_read_conn(db_path: Path = DB_PATH):
    """Read-only connection. Safe to call from any thread."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def get_write_conn(db_path: Path = DB_PATH):
    """Write connection. Serialized via _write_lock."""
    with _write_lock:
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


# ── Query helpers ────────────────────────────────────────────────────────────

def is_file_seen(s3_key: str, db_path: Path = DB_PATH) -> bool:
    with get_read_conn(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM seen_files WHERE s3_key = ?", (s3_key,)
        ).fetchone()
        return row is not None


def mark_file_seen(s3_key: str, satellite: str, file_start_ts: float,
                   db_path: Path = DB_PATH) -> None:
    with get_write_conn(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO seen_files "
            "(s3_key, satellite, file_start, ingested_at) VALUES (?, ?, ?, ?)",
            (s3_key, satellite, file_start_ts, time.time())
        )


def insert_flashes(rows: list[dict], db_path: Path = DB_PATH) -> int:
    if not rows:
        return 0
    with get_write_conn(db_path) as conn:
        conn.executemany(
            "INSERT INTO seen_flashes "
            "(flash_time, lat, lon, flash_area, quality_flag, satellite) "
            "VALUES (:flash_time, :lat, :lon, :flash_area, :quality_flag, "
            ":satellite)",
            rows
        )
    return len(rows)


def query_flashes(since_ts: float, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return all flashes with flash_time >= since_ts."""
    with get_read_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT flash_time, lat, lon, flash_area, quality_flag, satellite "
            "FROM seen_flashes "
            "WHERE flash_time >= ? ORDER BY flash_time ASC",
            (since_ts,)
        ).fetchall()
    return rows


def query_flashes_time_range(start_ts: float, end_ts: float,
                             db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Return flashes within [start_ts, end_ts]."""
    with get_read_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT flash_time, lat, lon, flash_area, quality_flag, satellite "
            "FROM seen_flashes "
            "WHERE flash_time >= ? AND flash_time <= ? "
            "ORDER BY flash_time ASC",
            (start_ts, end_ts)
        ).fetchall()
    return rows


def prune_old_flashes(before_ts: float, db_path: Path = DB_PATH) -> int:
    with get_write_conn(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM seen_flashes WHERE flash_time < ?", (before_ts,)
        )
        deleted = cursor.rowcount
    if deleted:
        logger.info(f"Pruned {deleted} old GLM flashes from DB")
    return deleted


def prune_old_seen_files(before_ts: float, db_path: Path = DB_PATH) -> int:
    with get_write_conn(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM seen_files WHERE file_start < ?", (before_ts,)
        )
        return cursor.rowcount


__all__ = [
    'DB_PATH', 'init_db', 'get_read_conn', 'get_write_conn',
    'is_file_seen', 'mark_file_seen', 'insert_flashes',
    'query_flashes', 'query_flashes_time_range',
    'prune_old_flashes', 'prune_old_seen_files',
]
