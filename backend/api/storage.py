"""Persistent SQLite (WAL) + disk-blob storage for StripLint photo sessions.

Eliminates unbounded in-memory NumPy arrays (~246 MiB/session), survives restarts
and multi-worker deployments sharing a volume, isolates synthetic demos from live
user upload quotas, and enforces hashed owner-token binding to prevent IDOR.
"""

from __future__ import annotations

import atexit
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_MEDIA_KINDS: frozenset[str] = frozenset({"foil", "front", "ruler"})
OWNER_COOKIE_NAME = "striplint_owner"
OWNER_HEADER_NAME = "x-striplint-owner"

DEFAULT_SESSION_TTL_S = 86_400.0  # 24 h
DEFAULT_OPT_RUN_TTL_S = 7_200.0  # 2 h
DEFAULT_MAX_UPLOAD_SESSIONS = 200
DEFAULT_MAX_SYNTHETIC_SESSIONS = 48
DEFAULT_MAX_OPT_RUNS = 128
DEFAULT_MAX_STORAGE_BYTES = 536_870_912  # 512 MiB
DEFAULT_RGB_CACHE_ENTRIES = 6

_TEST_TEMP_DIR: Path | None = None
_TEST_TEMP_LOCK = threading.Lock()


def _get_default_data_dir() -> Path:
    env_dir = (os.getenv("STRIPLINT_DATA_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    if os.getenv("PYTEST_CURRENT_TEST"):
        global _TEST_TEMP_DIR
        with _TEST_TEMP_LOCK:
            if _TEST_TEMP_DIR is None:
                _TEST_TEMP_DIR = Path(tempfile.mkdtemp(prefix="striplint-test-")).resolve()
                atexit.register(lambda p=_TEST_TEMP_DIR: shutil.rmtree(p, ignore_errors=True))
            return _TEST_TEMP_DIR
    return (REPO_ROOT / ".striplint_data").resolve()


def hash_owner_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of an owner capability token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_owner_token() -> str:
    """Generate a 256-bit URL-safe owner capability token."""
    return secrets.token_urlsafe(32)


def generate_session_id() -> str:
    """Generate a high-entropy photo session ID (144 bits)."""
    return f"ps-{secrets.token_urlsafe(18)}"


def tokens_match(expected_hash: str, presented_hash: str | None) -> bool:
    """Constant-time verification of hashed owner tokens."""
    if not expected_hash or not presented_hash:
        return False
    return hmac.compare_digest(expected_hash, presented_hash)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BoundedRgbCache:
    """Small process-local LRU cache for decoded uint8 RGB arrays."""

    def __init__(self, max_entries: int = DEFAULT_RGB_CACHE_ENTRIES) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, max_entries)
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()

    def get_or_decode(self, image_bytes: bytes, digest: str | None = None) -> np.ndarray:
        key = digest or sha256_bytes(image_bytes)
        with self._lock:
            cached = self._items.get(key)
            if cached is not None:
                self._items.move_to_end(key)
                return cached

        with Image.open(io.BytesIO(image_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8).copy()

        with self._lock:
            self._items[key] = arr
            self._items.move_to_end(key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)
        return arr

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


rgb_cache = BoundedRgbCache()


class PersistentBlobDB:
    """Parameterized SQLite (WAL) metadata store paired with safe disk blob files."""

    def __init__(
        self,
        data_dir: Path | None = None,
        *,
        session_ttl_s: float | None = None,
        opt_run_ttl_s: float | None = None,
        max_upload_sessions: int | None = None,
        max_synthetic_sessions: int = DEFAULT_MAX_SYNTHETIC_SESSIONS,
        max_opt_runs: int = DEFAULT_MAX_OPT_RUNS,
        max_storage_bytes: int | None = None,
    ) -> None:
        self.data_dir = (data_dir.resolve() if data_dir is not None else _get_default_data_dir())
        self.blobs_root = (self.data_dir / "blobs").resolve()
        self.db_path = (self.data_dir / "striplint.db").resolve()
        self.session_ttl_s = (
            session_ttl_s
            if session_ttl_s is not None
            else float(os.getenv("STRIPLINT_SESSION_TTL_S", str(DEFAULT_SESSION_TTL_S)))
        )
        self.opt_run_ttl_s = (
            opt_run_ttl_s
            if opt_run_ttl_s is not None
            else float(os.getenv("STRIPLINT_OPT_RUN_TTL_S", str(DEFAULT_OPT_RUN_TTL_S)))
        )
        self.max_upload_sessions = (
            max_upload_sessions
            if max_upload_sessions is not None
            else int(os.getenv("STRIPLINT_MAX_SESSIONS", str(DEFAULT_MAX_UPLOAD_SESSIONS)))
        )
        self.max_synthetic_sessions = max_synthetic_sessions
        self.max_opt_runs = max_opt_runs
        self.max_storage_bytes = (
            max_storage_bytes
            if max_storage_bytes is not None
            else int(os.getenv("STRIPLINT_MAX_STORAGE_BYTES", str(DEFAULT_MAX_STORAGE_BYTES)))
        )
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._ensure_initialized()

    def _ensure_initialized(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is not None:
                return self._conn
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.blobs_root.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS photo_sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_token_hash TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    session_revision INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_media (
                    session_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    blob_relpath TEXT NOT NULL,
                    PRIMARY KEY (session_id, kind),
                    FOREIGN KEY (session_id) REFERENCES photo_sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS opt_runs (
                    opt_run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    owner_token_hash TEXT NOT NULL,
                    session_revision INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES photo_sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_expires ON photo_sessions(expires_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_kind_updated "
                "ON photo_sessions(source_kind, updated_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_opt_runs_session ON opt_runs(session_id)"
            )
            conn.commit()
            self._conn = conn
            return conn

    def _safe_session_dir(self, session_id: str) -> Path:
        if not session_id or "/" in session_id or "\\" in session_id or ".." in session_id:
            raise ValueError("Invalid session identifier for blob storage.")
        target = (self.blobs_root / session_id).resolve()
        if target.parent != self.blobs_root:
            raise ValueError("Session blob directory escapes storage root.")
        return target

    def _safe_blob_path(self, session_id: str, kind: str) -> tuple[Path, str]:
        if kind not in ALLOWED_MEDIA_KINDS:
            raise ValueError(f"Disallowed media kind {kind!r}.")
        sdir = self._safe_session_dir(session_id)
        target = (sdir / f"{kind}.bin").resolve()
        if not target.is_relative_to(self.blobs_root) or target.parent != sdir:
            raise ValueError("Blob path escapes session directory.")
        rel = f"{session_id}/{kind}.bin"
        return target, rel

    def write_blob(self, session_id: str, kind: str, data: bytes) -> tuple[str, str, int]:
        path, rel = self._safe_blob_path(session_id, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".bin.tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(path)
        return rel, sha256_bytes(data), len(data)

    def read_blob(self, blob_relpath: str) -> bytes | None:
        candidate = (self.blobs_root / blob_relpath).resolve()
        if not candidate.is_relative_to(self.blobs_root) or not candidate.is_file():
            return None
        return candidate.read_bytes()

    def _remove_session_blobs(self, session_id: str) -> None:
        try:
            sdir = self._safe_session_dir(session_id)
        except ValueError:
            return
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)

    def upsert_session(
        self,
        *,
        session_id: str,
        owner_token_hash: str,
        source_kind: str,
        label: str,
        session_revision: int,
        state: dict[str, Any],
        media_blobs: dict[str, tuple[bytes, str]] | None = None,
    ) -> None:
        now = time.time()
        expires = now + self.session_ttl_s
        state_json = json.dumps(state, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            conn = self._ensure_initialized()
            conn.execute(
                """
                INSERT INTO photo_sessions (
                    session_id, owner_token_hash, source_kind, label,
                    session_revision, state_json, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    owner_token_hash=excluded.owner_token_hash,
                    source_kind=excluded.source_kind,
                    label=excluded.label,
                    session_revision=excluded.session_revision,
                    state_json=excluded.state_json,
                    updated_at=excluded.updated_at,
                    expires_at=excluded.expires_at
                """,
                (
                    session_id,
                    owner_token_hash,
                    source_kind,
                    label,
                    session_revision,
                    state_json,
                    now,
                    now,
                    expires,
                ),
            )
            if media_blobs is not None:
                for kind, (raw, mime_type) in media_blobs.items():
                    if kind not in ALLOWED_MEDIA_KINDS:
                        continue
                    rel, digest, size = self.write_blob(session_id, kind, raw)
                    conn.execute(
                        """
                        INSERT INTO session_media (
                            session_id, kind, mime_type, sha256, byte_size, blob_relpath
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id, kind) DO UPDATE SET
                            mime_type=excluded.mime_type,
                            sha256=excluded.sha256,
                            byte_size=excluded.byte_size,
                            blob_relpath=excluded.blob_relpath
                        """,
                        (session_id, kind, mime_type, digest, size, rel),
                    )
            conn.commit()
            self._evict_unlocked(conn, now)

    def save_media_blob(self, session_id: str, kind: str, data: bytes, mime_type: str) -> str:
        rel, digest, size = self.write_blob(session_id, kind, data)
        with self._lock:
            conn = self._ensure_initialized()
            conn.execute(
                """
                INSERT INTO session_media (
                    session_id, kind, mime_type, sha256, byte_size, blob_relpath
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, kind) DO UPDATE SET
                    mime_type=excluded.mime_type,
                    sha256=excluded.sha256,
                    byte_size=excluded.byte_size,
                    blob_relpath=excluded.blob_relpath
                """,
                (session_id, kind, mime_type, digest, size, rel),
            )
            conn.commit()
            return digest

    def load_session_row(self, session_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            conn = self._ensure_initialized()
            row = conn.execute(
                "SELECT * FROM photo_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                self._delete_session_unlocked(conn, session_id)
                conn.commit()
                return None
            conn.execute(
                "UPDATE photo_sessions SET updated_at = ?, expires_at = ? WHERE session_id = ?",
                (now, now + self.session_ttl_s, session_id),
            )
            media_rows = conn.execute(
                "SELECT kind, mime_type, sha256, byte_size, blob_relpath "
                "FROM session_media WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            conn.commit()
            media: dict[str, dict[str, Any]] = {
                str(m["kind"]): {
                    "mime_type": str(m["mime_type"]),
                    "sha256": str(m["sha256"]),
                    "byte_size": int(m["byte_size"]),
                    "blob_relpath": str(m["blob_relpath"]),
                }
                for m in media_rows
            }
            return {
                "session_id": str(row["session_id"]),
                "owner_token_hash": str(row["owner_token_hash"]),
                "source_kind": str(row["source_kind"]),
                "label": str(row["label"]),
                "session_revision": int(row["session_revision"]),
                "state": json.loads(str(row["state_json"])),
                "media": media,
            }

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            conn = self._ensure_initialized()
            deleted = self._delete_session_unlocked(conn, session_id)
            conn.commit()
            return deleted

    def _delete_session_unlocked(self, conn: sqlite3.Connection, session_id: str) -> bool:
        cur = conn.execute("DELETE FROM photo_sessions WHERE session_id = ?", (session_id,))
        self._remove_session_blobs(session_id)
        return cur.rowcount > 0

    def delete_opt_runs_for_session(self, session_id: str) -> None:
        with self._lock:
            conn = self._ensure_initialized()
            conn.execute("DELETE FROM opt_runs WHERE session_id = ?", (session_id,))
            conn.commit()

    def put_opt_run(
        self,
        *,
        opt_run_id: str,
        session_id: str,
        owner_token_hash: str,
        session_revision: int,
        payload: dict[str, Any],
    ) -> None:
        now = time.time()
        expires = now + self.opt_run_ttl_s
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            conn = self._ensure_initialized()
            conn.execute(
                """
                INSERT INTO opt_runs (
                    opt_run_id, session_id, owner_token_hash, session_revision,
                    payload_json, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(opt_run_id) DO UPDATE SET
                    session_id=excluded.session_id,
                    owner_token_hash=excluded.owner_token_hash,
                    session_revision=excluded.session_revision,
                    payload_json=excluded.payload_json,
                    expires_at=excluded.expires_at
                """,
                (
                    opt_run_id,
                    session_id,
                    owner_token_hash,
                    session_revision,
                    encoded,
                    now,
                    expires,
                ),
            )
            conn.execute("DELETE FROM opt_runs WHERE expires_at <= ?", (now,))
            excess = conn.execute(
                "SELECT opt_run_id FROM opt_runs ORDER BY created_at DESC LIMIT -1 OFFSET ?",
                (self.max_opt_runs,),
            ).fetchall()
            for r in excess:
                conn.execute("DELETE FROM opt_runs WHERE opt_run_id = ?", (r["opt_run_id"],))
            conn.commit()

    def get_opt_run(self, opt_run_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            conn = self._ensure_initialized()
            row = conn.execute(
                "SELECT * FROM opt_runs WHERE opt_run_id = ?",
                (opt_run_id,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                conn.execute("DELETE FROM opt_runs WHERE opt_run_id = ?", (opt_run_id,))
                conn.commit()
                return None
            return {
                "opt_run_id": str(row["opt_run_id"]),
                "session_id": str(row["session_id"]),
                "owner_token_hash": str(row["owner_token_hash"]),
                "session_revision": int(row["session_revision"]),
                "payload": json.loads(str(row["payload_json"])),
            }

    def _evict_unlocked(self, conn: sqlite3.Connection, now: float) -> None:
        expired = conn.execute(
            "SELECT session_id FROM photo_sessions WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        for row in expired:
            self._delete_session_unlocked(conn, str(row["session_id"]))
        conn.execute("DELETE FROM opt_runs WHERE expires_at <= ?", (now,))

        # Isolate synthetic demo sessions so demo bursts never evict live user uploads.
        synth_excess = conn.execute(
            "SELECT session_id FROM photo_sessions WHERE source_kind = 'synthetic' "
            "ORDER BY updated_at DESC LIMIT -1 OFFSET ?",
            (self.max_synthetic_sessions,),
        ).fetchall()
        for row in synth_excess:
            self._delete_session_unlocked(conn, str(row["session_id"]))

        upload_excess = conn.execute(
            "SELECT session_id FROM photo_sessions WHERE source_kind != 'synthetic' "
            "ORDER BY updated_at DESC LIMIT -1 OFFSET ?",
            (self.max_upload_sessions,),
        ).fetchall()
        for row in upload_excess:
            self._delete_session_unlocked(conn, str(row["session_id"]))

        # Enforce total blob byte cap by evicting oldest non-synthetic sessions first.
        total_row = conn.execute(
            "SELECT COALESCE(SUM(byte_size), 0) AS total FROM session_media"
        ).fetchone()
        total_bytes = int(total_row["total"]) if total_row else 0
        if total_bytes > self.max_storage_bytes:
            victims = conn.execute(
                "SELECT s.session_id, COALESCE(SUM(m.byte_size), 0) AS sbytes "
                "FROM photo_sessions s LEFT JOIN session_media m ON s.session_id = m.session_id "
                "WHERE s.source_kind != 'synthetic' "
                "GROUP BY s.session_id ORDER BY s.updated_at ASC"
            ).fetchall()
            for v in victims:
                if total_bytes <= self.max_storage_bytes:
                    break
                self._delete_session_unlocked(conn, str(v["session_id"]))
                total_bytes -= int(v["sbytes"])

        conn.commit()

    def evict_expired(self) -> None:
        with self._lock:
            conn = self._ensure_initialized()
            self._evict_unlocked(conn, time.time())

    def health_check(self) -> bool:
        try:
            with self._lock:
                conn = self._ensure_initialized()
                row = conn.execute("SELECT 1").fetchone()
                return row is not None
        except sqlite3.Error:
            return False

    def clear(self) -> None:
        with self._lock:
            conn = self._ensure_initialized()
            rows = conn.execute("SELECT session_id FROM photo_sessions").fetchall()
            for row in rows:
                self._remove_session_blobs(str(row["session_id"]))
            conn.execute("DELETE FROM opt_runs")
            conn.execute("DELETE FROM session_media")
            conn.execute("DELETE FROM photo_sessions")
            conn.commit()
        if self.blobs_root.exists():
            for child in self.blobs_root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None
