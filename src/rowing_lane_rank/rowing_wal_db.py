"""SQLite WAL storage, transaction guards, and canonical policy hashing."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator


class DatabaseConflictError(RuntimeError):
    """Raised when optimistic version checks fail during WAL transactions."""


class StorageValidationError(ValueError):
    """Raised when configuration files or database paths are invalid."""


def project_root() -> Path:
    """Resolve the repository root relative to this source file."""
    return Path(__file__).resolve().parents[2]


def default_policy_path() -> Path:
    """Return configured or default policy JSON file path."""
    env_path = os.environ.get("ROWING_LANE_POLICY")
    if env_path:
        return Path(env_path)
    return project_root() / "configs" / "regatta_rank_policy.json"


def default_seed_path() -> Path:
    """Return configured or default lane and floodgate seed JSON file path."""
    env_path = os.environ.get("ROWING_LANE_SEED")
    if env_path:
        return Path(env_path)
    return project_root() / "configs" / "rowing_lane_seed.json"


def default_db_path() -> Path:
    """Return configured or default SQLite WAL database file path."""
    env_path = os.environ.get("ROWING_LANE_DB")
    if env_path:
        return Path(env_path)
    return project_root() / "data" / "rowing_lane_rank.sqlite3"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_json(payload: Any) -> str:
    """Serialize any JSON-compatible value with deterministic key ordering."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest for a policy payload."""
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_json_file(path: Path | str) -> dict[str, Any]:
    """Read and parse a JSON object from disk with explicit validation."""
    resolved = Path(path)
    if not resolved.is_file():
        raise StorageValidationError(f"Configuration file does not exist: {resolved}")
    raw = resolved.read_text(encoding="utf-8-sig")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise StorageValidationError(f"Expected JSON object in {resolved}")
    return data


def atomic_write_json(target_path: Path | str, payload: Any) -> Path:
    """Atomically persist JSON to target_path using fsync and os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp"
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


class RowingWalDatabase:
    """Thread-safe SQLite WAL helper with explicit BEGIN IMMEDIATE transactions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for WAL mode and row mapping."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def ensure_schema(self) -> None:
        """Create policy governance and hash-chain journal tables if absent."""
        conn = self.connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    version INTEGER PRIMARY KEY,
                    policy_key TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS policy_active_head (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (active_version) REFERENCES policy_versions(version)
                );

                CREATE TABLE IF NOT EXISTS journal_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT UNIQUE NOT NULL,
                    config_hash TEXT NOT NULL,
                    cox_request_id TEXT NOT NULL,
                    decision_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
        finally:
            conn.close()

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        """Acquire an immediate SQLite write lock and roll back on failure."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def wal_mode(self) -> str:
        """Inspect active SQLite journal mode."""
        conn = self.connect()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"
        finally:
            conn.close()
