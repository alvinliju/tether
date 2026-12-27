"""Durable SQLite store for Jam turns, idempotent tool calls, triggers, evals, and kv."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("/var/lib/tether/jam.db")
FALLBACK_DB_PATH = Path("/tmp/jam.db")


def utc_now_iso(now: datetime | None = None) -> str:
    dt = now or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(ts: str) -> datetime | None:
    try:
        raw = ts.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def resolve_db_path(explicit: str | Path | None = None) -> Path:
    """Resolve Jam SQLite path: explicit -> JAM_DB_PATH -> /var/lib/tether/jam.db -> /tmp/jam.db."""
    if explicit is not None:
        p = Path(explicit)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    env_path = os.getenv("JAM_DB_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    default_dir = DEFAULT_DB_PATH.parent
    try:
        if default_dir.exists() and os.access(default_dir, os.W_OK):
            return DEFAULT_DB_PATH
        if not default_dir.exists():
            default_dir.mkdir(parents=True, exist_ok=True)
            if os.access(default_dir, os.W_OK):
                return DEFAULT_DB_PATH
    except OSError:
        pass

    FALLBACK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return FALLBACK_DB_PATH


class JamStore:
    """Durable SQLite persistence layer with WAL mode."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'voice',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tool_calls (
                    idempotency_key TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS triggers (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    schedule_or_at TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL,
                    last_run_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evals (
                    id TEXT PRIMARY KEY,
                    user_input TEXT NOT NULL,
                    bad_output TEXT NOT NULL,
                    expected_behavior TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kv (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- turns ----

    def append_turn(
        self,
        role: str,
        content: str,
        source: str = "voice",
        created_at: str | None = None,
    ) -> int:
        ts = created_at or utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO turns (role, content, source, created_at) VALUES (?, ?, ?, ?)",
                (role, content, source, ts),
            )
            return int(cur.lastrowid)

    def recent_turns(self, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, source, created_at FROM turns ORDER BY id DESC LIMIT ?",
                (lim,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def turns_since(self, after_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, source, created_at FROM turns WHERE id > ? ORDER BY id ASC LIMIT ?",
                (int(after_id), lim),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_turns(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            return []
        lim = max(1, int(limit))
        tokens = [t for t in cleaned.lower().split() if t]
        if not tokens:
            return []
        where_clauses = " AND ".join("LOWER(content) LIKE ?" for _ in tokens)
        params: list[Any] = [f"%{t}%" for t in tokens] + [lim]
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, role, content, source, created_at FROM turns WHERE {where_clauses} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_turns(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM turns")
            return int(cur.rowcount)

    # ---- tool_calls ----

    def get_tool_call(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT idempotency_key, tool_name, args_json, result_json, status, created_at "
                "FROM tool_calls WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        try:
            data["args"] = json.loads(data["args_json"])
        except Exception:
            data["args"] = {}
        try:
            data["result"] = json.loads(data["result_json"])
        except Exception:
            data["result"] = data["result_json"]
        return data

    def record_tool_call(
        self,
        idempotency_key: str,
        tool_name: str,
        args: Any,
        result: Any,
        status: str = "ok",
        created_at: str | None = None,
    ) -> dict[str, Any]:
        ts = created_at or utc_now_iso()
        args_json = args if isinstance(args, str) else json.dumps(args, sort_keys=True)
        result_json = result if isinstance(result, str) else json.dumps(result, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tool_calls (idempotency_key, tool_name, args_json, result_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    tool_name = excluded.tool_name,
                    args_json = excluded.args_json,
                    result_json = excluded.result_json,
                    status = excluded.status
                """,
                (idempotency_key, tool_name, args_json, result_json, status, ts),
            )
        return self.get_tool_call(idempotency_key) or {
            "idempotency_key": idempotency_key,
            "tool_name": tool_name,
            "args_json": args_json,
            "result_json": result_json,
            "status": status,
            "created_at": ts,
        }

    # ---- triggers ----

    def add_trigger(
        self,
        kind: str,
        schedule_or_at: str,
        prompt: str,
        trigger_id: str | None = None,
        status: str = "active",
        created_at: str | None = None,
    ) -> dict[str, Any]:
        tid = trigger_id or f"trg_{uuid.uuid4().hex[:12]}"
        ts = created_at or utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO triggers (id, kind, schedule_or_at, prompt, status, last_run_at, created_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (tid, kind, schedule_or_at, prompt, status, ts),
            )
            row = self._conn.execute(
                "SELECT id, kind, schedule_or_at, prompt, status, last_run_at, created_at FROM triggers WHERE id = ?",
                (tid,),
            ).fetchone()
        return dict(row)

    def list_triggers(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT id, kind, schedule_or_at, prompt, status, last_run_at, created_at "
                    "FROM triggers WHERE status = ? ORDER BY created_at ASC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, kind, schedule_or_at, prompt, status, last_run_at, created_at "
                    "FROM triggers ORDER BY created_at ASC"
                ).fetchall()
        return [dict(r) for r in rows]

    def due_triggers(self, now: datetime | None = None) -> list[dict[str, Any]]:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        active = self.list_triggers(status="active")
        due: list[dict[str, Any]] = []
        for trig in active:
            kind = str(trig["kind"]).lower()
            sched = str(trig["schedule_or_at"]).strip()
            last_run = _parse_iso(trig["last_run_at"]) if trig.get("last_run_at") else None
            created = _parse_iso(trig["created_at"])

            if kind in {"once", "at", "delay"}:
                if last_run is not None:
                    continue
                target = _parse_iso(sched)
                if target is not None and target <= current:
                    due.append(trig)
            elif kind in {"interval", "every"}:
                try:
                    secs = float(sched)
                except ValueError:
                    continue
                ref = last_run or created
                if ref is not None and (current - ref).total_seconds() >= secs:
                    due.append(trig)
            elif kind == "cron":
                if _cron_matches(sched, current):
                    if last_run is None or (current - last_run).total_seconds() >= 60:
                        due.append(trig)
        return due

    def mark_trigger_ran(self, trigger_id: str, now: datetime | None = None) -> None:
        ts = utc_now_iso(now)
        with self._lock:
            row = self._conn.execute(
                "SELECT kind FROM triggers WHERE id = ?",
                (trigger_id,),
            ).fetchone()
            if row is None:
                return
            kind = str(row["kind"]).lower()
            next_status = "done" if kind in {"once", "at", "delay"} else "active"
            self._conn.execute(
                "UPDATE triggers SET last_run_at = ?, status = ? WHERE id = ?",
                (ts, next_status, trigger_id),
            )

    # ---- evals ----

    def add_eval(
        self,
        user_input: str,
        bad_output: str,
        expected_behavior: str,
        eval_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        eid = eval_id or f"eval_{uuid.uuid4().hex[:12]}"
        ts = created_at or utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO evals (id, user_input, bad_output, expected_behavior, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (eid, user_input, bad_output, expected_behavior, ts),
            )
            row = self._conn.execute(
                "SELECT id, user_input, bad_output, expected_behavior, created_at FROM evals WHERE id = ?",
                (eid,),
            ).fetchone()
        return dict(row)

    def list_evals(self, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, user_input, bad_output, expected_behavior, created_at "
                "FROM evals ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- kv ----

    def get_kv(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        return str(row["value"])

    def set_kv(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(value)),
            )

    def delete_kv(self, key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM kv WHERE key = ?", (key,))


def _cron_field_matches(expr: str, value: int) -> bool:
    expr = expr.strip()
    if expr == "*":
        return True
    for part in expr.split(","):
        part = part.strip()
        if part.startswith("*/"):
            try:
                step = int(part[2:])
                if step > 0 and value % step == 0:
                    return True
            except ValueError:
                continue
        elif "-" in part:
            lo_s, hi_s = part.split("-", 1)
            try:
                if int(lo_s) <= value <= int(hi_s):
                    return True
            except ValueError:
                continue
        else:
            try:
                if int(part) == value:
                    return True
            except ValueError:
                continue
    return False


def _cron_matches(expr: str, dt: datetime) -> bool:
    parts = expr.split()
    if len(parts) != 5:
        return False
    minute, hour, day, month, weekday = parts
    # Cron weekday: 0=Sunday..6=Saturday; Python weekday(): 0=Monday..6=Sunday
    cron_dow = (dt.weekday() + 1) % 7
    return (
        _cron_field_matches(minute, dt.minute)
        and _cron_field_matches(hour, dt.hour)
        and _cron_field_matches(day, dt.day)
        and _cron_field_matches(month, dt.month)
        and _cron_field_matches(weekday, cron_dow)
    )
