"""Zero-API-key Mem0-backed Memory Service for Tether.

Provides a lightweight FastAPI memory service on 127.0.0.1:7422 that never
requires paid API keys (no OPENAI_API_KEY).

Backends (selected automatically unless overridden via MEMORY_BACKEND):
1. Mem0 (`mem0ai`) with local Ollama (`OLLAMA_URL`) and/or `fastembed` + `pgvector`
   (`DATABASE_URL`) when installed and reachable.
2. Built-in PostgreSQL (`DATABASE_URL`) or SQLite (`MEMORY_DB_PATH`, default
   `~/.tether/memories.sqlite3`) store with hybrid TF-IDF + char-ngram + optional
   dense vector (`fastembed` or Ollama embeddings) cosine search.

Optionally runs a local subscription CLI fact extractor (`MEMORY_EXTRACTOR_CMD`,
e.g. `codex`, `grok`, or `agy`) to distill incoming text into atomic facts.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import sqlite3
import subprocess
import threading
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger("tether.memory")
logging.basicConfig(
    level=os.getenv("MEMORY_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_db_path() -> Path:
    raw = _env("MEMORY_DB_PATH", "~/.tether/memories.sqlite3")
    return Path(raw).expanduser()


# ---------------------------------------------------------------------------
# Text tokenization & hybrid TF-IDF + char-ngram + optional dense similarity
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "we",
        "what",
        "with",
        "you",
        "your",
    }
)


def _light_stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("es") and not token.endswith("ses"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    raw_tokens = _TOKEN_RE.findall((text or "").lower())
    filtered = [_light_stem(t) for t in raw_tokens if t not in _STOPWORDS]
    if filtered:
        return filtered
    return [_light_stem(t) for t in raw_tokens]


def char_trigrams(text: str) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").lower().strip())
    if not cleaned:
        return Counter()
    if len(cleaned) < 3:
        return Counter({cleaned: 1})
    return Counter(cleaned[i : i + 3] for i in range(len(cleaned) - 2))


def _cosine_counter(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_dense(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# Optional zero-API-key dense embedder (fastembed or local Ollama)
# ---------------------------------------------------------------------------


class LocalEmbedder:
    """Best-effort local dense embedder using fastembed or Ollama (never OpenAI)."""

    def __init__(self) -> None:
        self._fastembed_model: Any | None = None
        self._ollama_url: str = _env("OLLAMA_URL", "").rstrip("/")
        self._ollama_model: str = _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self._mode: str = "none"

        if _env("MEMORY_DISABLE_EMBEDDINGS", "").lower() in {"1", "true", "yes"}:
            return

        if _env("MEMORY_USE_FASTEMBED", "").lower() in {"1", "true", "yes"}:
            try:
                from fastembed import TextEmbedding  # type: ignore[import-not-found]

                model_name = _env("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")
                self._fastembed_model = TextEmbedding(model_name=model_name)
                self._mode = "fastembed"
                logger.info("Loaded fastembed model: %s", model_name)
                return
            except Exception as exc:
                logger.warning("fastembed unavailable, continuing without it: %s", exc)

        if self._ollama_url:
            self._mode = "ollama"

    @property
    def mode(self) -> str:
        return self._mode

    def embed(self, text: str) -> list[float] | None:
        cleaned = (text or "").strip()
        if not cleaned or self._mode == "none":
            return None

        if self._mode == "fastembed" and self._fastembed_model is not None:
            try:
                vec = next(iter(self._fastembed_model.embed([cleaned])))
                return [float(x) for x in vec]
            except Exception as exc:
                logger.debug("fastembed embedding failed: %s", exc)
                return None

        if self._mode == "ollama" and self._ollama_url:
            try:
                resp = httpx.post(
                    f"{self._ollama_url}/api/embeddings",
                    json={"model": self._ollama_model, "prompt": cleaned},
                    timeout=httpx.Timeout(connect=1.0, read=5.0, write=2.0, pool=1.0),
                )
                resp.raise_for_status()
                data = resp.json()
                emb = data.get("embedding")
                if isinstance(emb, list) and emb:
                    return [float(x) for x in emb]
            except Exception as exc:
                logger.debug("Ollama embedding failed (%s): %s", self._ollama_url, exc)
                return None

        return None


# ---------------------------------------------------------------------------
# Optional subscription CLI fact extractor (codex / grok / agy / custom)
# ---------------------------------------------------------------------------


def extract_facts_with_cli(text: str, extractor_cmd: str | None = None) -> list[str]:
    """Extract atomic facts using an optional local CLI command.

    Falls back to returning `[cleaned_text]` if no command is configured or if
    the CLI fails/returns empty output.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []

    cmd_raw = extractor_cmd if extractor_cmd is not None else _env("MEMORY_EXTRACTOR_CMD", "")
    if not cmd_raw:
        return [cleaned]

    prompt = (
        "Extract concise, standalone personal facts from the following text. "
        "Return ONLY a JSON array of short strings. Do not invent facts.\n\n"
        f"Text: {cleaned}"
    )

    try:
        tokens = shlex.split(cmd_raw)
        if not tokens:
            return [cleaned]

        if "{prompt}" in cmd_raw:
            args = [tok.replace("{prompt}", prompt) for tok in tokens]
            stdin_data = None
        else:
            args = tokens
            stdin_data = prompt

        proc = subprocess.run(
            args,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode != 0:
            logger.warning(
                "MEMORY_EXTRACTOR_CMD exited with %d: %s",
                proc.returncode,
                (proc.stderr or "").strip()[:200],
            )
            return [cleaned]

        raw_out = (proc.stdout or "").strip()
        if not raw_out:
            return [cleaned]

        # Try parsing a JSON array anywhere in the output
        match = re.search(r"\[.*\]", raw_out, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    facts = [
                        re.sub(r"\s+", " ", str(item).strip())
                        for item in parsed
                        if str(item).strip()
                    ]
                    if facts:
                        return facts
            except json.JSONDecodeError:
                pass

        # Fallback: parse non-empty bullet/newline lines
        lines = [
            re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            for line in raw_out.splitlines()
        ]
        facts = [line for line in lines if line]
        return facts if facts else [cleaned]
    except Exception as exc:
        logger.warning("MEMORY_EXTRACTOR_CMD failed: %s", exc)
        return [cleaned]


# ---------------------------------------------------------------------------
# Storage Backends
# ---------------------------------------------------------------------------


class BaseMemoryStore:
    backend_name: str = "base"

    def add(
        self,
        text: str,
        user_id: str = "alvin",
        source: str = "api",
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def search(
        self,
        query: str,
        user_id: str = "alvin",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_all(
        self,
        user_id: str = "alvin",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def delete(self, memory_id: str) -> bool:
        raise NotImplementedError

    def count(self, user_id: str | None = None) -> int:
        raise NotImplementedError


class LocalHybridStore(BaseMemoryStore):
    """SQLite or PostgreSQL memory store with hybrid TF-IDF + cosine search."""

    def __init__(
        self,
        db_path: Path | None = None,
        database_url: str | None = None,
        embedder: LocalEmbedder | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._embedder = embedder or LocalEmbedder()
        self._database_url = (database_url or "").strip()
        self._db_path = db_path or default_db_path()
        self._pg_driver: str | None = None
        self._pg_module: Any = None

        if self._database_url:
            self._init_postgres()
        else:
            self._init_sqlite()

        suffix = self._embedder.mode if self._embedder.mode != "none" else "hybrid"
        engine = "postgres" if self._pg_driver else "sqlite"
        self.backend_name = f"{engine}-{suffix}"

    # --- Initialization ---

    def _init_sqlite(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tether_memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'api',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tether_memories_user_created "
                "ON tether_memories (user_id, created_at DESC)"
            )
            conn.commit()

    @contextmanager
    def _connect_sqlite(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_postgres(self) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]

            self._pg_driver = "psycopg"
            self._pg_module = psycopg
        except ImportError:
            try:
                import psycopg2  # type: ignore[import-not-found]

                self._pg_driver = "psycopg2"
                self._pg_module = psycopg2
            except ImportError as exc:
                raise RuntimeError(
                    "DATABASE_URL is set but neither psycopg nor psycopg2 is installed"
                ) from exc

        with self._connect_postgres() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tether_memories (
                        id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        text TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT 'api',
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        embedding_json TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_tether_memories_user_created "
                    "ON tether_memories (user_id, created_at DESC)"
                )
            conn.commit()

    def _connect_postgres(self) -> Any:
        return self._pg_module.connect(self._database_url)

    # --- Low-level CRUD ---

    def _insert_row(self, row: dict[str, Any], embedding: list[float] | None) -> None:
        emb_json = json.dumps(embedding) if embedding is not None else None
        meta_json = json.dumps(row["metadata"])
        params = (
            row["id"],
            row["user_id"],
            row["text"],
            row["source"],
            meta_json,
            emb_json,
            row["created_at"],
        )
        with self._lock:
            if self._pg_driver:
                with self._connect_postgres() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO tether_memories
                                (id, user_id, text, source, metadata_json, embedding_json, created_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            """,
                            params,
                        )
                    conn.commit()
            else:
                with self._connect_sqlite() as conn:
                    conn.execute(
                        """
                        INSERT INTO tether_memories
                            (id, user_id, text, source, metadata_json, embedding_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        params,
                    )
                    conn.commit()

    def _fetch_user_rows(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock:
            if self._pg_driver:
                with self._connect_postgres() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id, user_id, text, source, metadata_json, embedding_json, created_at
                            FROM tether_memories
                            WHERE user_id = %s
                            ORDER BY created_at DESC
                            """,
                            (user_id,),
                        )
                        rows = cur.fetchall()
                return [self._row_tuple_to_dict(r) for r in rows]

            with self._connect_sqlite() as conn:
                cur = conn.execute(
                    """
                    SELECT id, user_id, text, source, metadata_json, embedding_json, created_at
                    FROM tether_memories
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    """,
                    (user_id,),
                )
                return [self._row_tuple_to_dict(tuple(r)) for r in cur.fetchall()]

    @staticmethod
    def _row_tuple_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        mid, uid, text, source, meta_raw, emb_raw, created_at = row
        try:
            meta = json.loads(meta_raw) if meta_raw else {}
        except json.JSONDecodeError:
            meta = {}
        embedding: list[float] | None = None
        if emb_raw:
            try:
                parsed = json.loads(emb_raw)
                if isinstance(parsed, list):
                    embedding = [float(x) for x in parsed]
            except (json.JSONDecodeError, ValueError, TypeError):
                embedding = None
        return {
            "id": str(mid),
            "user_id": str(uid),
            "text": str(text),
            "source": str(source),
            "metadata": meta if isinstance(meta, dict) else {},
            "embedding": embedding,
            "created_at": str(created_at),
        }

    # --- Public Store API ---

    def add(
        self,
        text: str,
        user_id: str = "alvin",
        source: str = "api",
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        facts = extract_facts_with_cli(text)
        meta = dict(metadata or {})
        stored: list[dict[str, Any]] = []

        for fact in facts:
            now = _utc_now_iso()
            record = {
                "id": uuid.uuid4().hex,
                "user_id": user_id,
                "text": fact,
                "source": source,
                "metadata": meta,
                "created_at": now,
            }
            emb = self._embedder.embed(fact)
            self._insert_row(record, emb)
            stored.append(record)

        return stored

    def search(
        self,
        query: str,
        user_id: str = "alvin",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        q_clean = re.sub(r"\s+", " ", (query or "").strip())
        if not q_clean:
            return []

        rows = self._fetch_user_rows(user_id)
        if not rows:
            return []

        q_tokens = tokenize(q_clean)
        q_trigrams = {k: float(v) for k, v in char_trigrams(q_clean).items()}
        q_lower = q_clean.lower()
        q_emb = self._embedder.embed(q_clean)

        # Build document frequency table for TF-IDF across user's memories
        doc_tokens_list = [tokenize(r["text"]) for r in rows]
        n_docs = len(rows)
        df: Counter[str] = Counter()
        for toks in doc_tokens_list:
            for tok in set(toks):
                df[tok] += 1

        def idf(tok: str) -> float:
            return math.log((n_docs + 1.0) / (df.get(tok, 0) + 1.0)) + 1.0

        q_tf = Counter(q_tokens)
        q_vec = {t: (1.0 + math.log(c)) * idf(t) for t, c in q_tf.items()}

        scored: list[tuple[float, dict[str, Any]]] = []
        for row, d_tokens in zip(rows, doc_tokens_list):
            d_tf = Counter(d_tokens)
            d_vec = {t: (1.0 + math.log(c)) * idf(t) for t, c in d_tf.items()}
            tfidf_score = _cosine_counter(q_vec, d_vec)

            d_trigrams = {k: float(v) for k, v in char_trigrams(row["text"]).items()}
            tri_score = _cosine_counter(q_trigrams, d_trigrams)

            lexical_score = 0.75 * tfidf_score + 0.25 * tri_score
            if q_lower in row["text"].lower():
                lexical_score = min(1.0, lexical_score + 0.2)

            if q_emb is not None and row.get("embedding") is not None:
                dense_score = cosine_dense(q_emb, row["embedding"])
                final_score = 0.65 * dense_score + 0.35 * lexical_score
            else:
                final_score = lexical_score

            # Require a meaningful match threshold so unrelated queries return []
            if final_score >= 0.05:
                scored.append((final_score, row))

        scored.sort(key=lambda item: (item[0], item[1]["created_at"]), reverse=True)

        results: list[dict[str, Any]] = []
        for score, row in scored[: max(1, limit)]:
            results.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "source": row["source"],
                    "score": round(float(score), 4),
                    "created_at": row["created_at"],
                }
            )
        return results

    def get_all(
        self,
        user_id: str = "alvin",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        rows = self._fetch_user_rows(user_id)[: max(1, limit)]
        return [
            {
                "id": r["id"],
                "text": r["text"],
                "user_id": r["user_id"],
                "source": r["source"],
                "metadata": r["metadata"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete(self, memory_id: str) -> bool:
        with self._lock:
            if self._pg_driver:
                with self._connect_postgres() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM tether_memories WHERE id = %s",
                            (memory_id,),
                        )
                        deleted = cur.rowcount > 0
                    conn.commit()
                return deleted

            with self._connect_sqlite() as conn:
                cur = conn.execute(
                    "DELETE FROM tether_memories WHERE id = ?",
                    (memory_id,),
                )
                conn.commit()
                return cur.rowcount > 0

    def count(self, user_id: str | None = None) -> int:
        with self._lock:
            if self._pg_driver:
                with self._connect_postgres() as conn:
                    with conn.cursor() as cur:
                        if user_id:
                            cur.execute(
                                "SELECT COUNT(*) FROM tether_memories WHERE user_id = %s",
                                (user_id,),
                            )
                        else:
                            cur.execute("SELECT COUNT(*) FROM tether_memories")
                        return int(cur.fetchone()[0])

            with self._connect_sqlite() as conn:
                if user_id:
                    cur = conn.execute(
                        "SELECT COUNT(*) FROM tether_memories WHERE user_id = ?",
                        (user_id,),
                    )
                else:
                    cur = conn.execute("SELECT COUNT(*) FROM tether_memories")
                return int(cur.fetchone()[0])


class Mem0BackendStore(BaseMemoryStore):
    """Zero-API-key Mem0 backend configured with local Ollama and/or pgvector."""

    def __init__(self, mem0_instance: Any, backend_name: str = "mem0-ollama") -> None:
        self._mem = mem0_instance
        self.backend_name = backend_name

    @classmethod
    def try_create(cls) -> Mem0BackendStore | None:
        ollama_url = _env("OLLAMA_URL", "").rstrip("/")
        database_url = _env("DATABASE_URL", "")
        if not ollama_url and not database_url:
            return None

        try:
            from mem0 import Memory  # type: ignore[import-not-found]
        except ImportError:
            return None

        config: dict[str, Any] = {}
        parts = ["mem0"]

        if ollama_url:
            llm_model = _env("OLLAMA_LLM_MODEL", "llama3.2")
            embed_model = _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")
            config["llm"] = {
                "provider": "ollama",
                "config": {
                    "model": llm_model,
                    "ollama_base_url": ollama_url,
                    "temperature": 0.1,
                },
            }
            config["embedder"] = {
                "provider": "ollama",
                "config": {
                    "model": embed_model,
                    "ollama_base_url": ollama_url,
                },
            }
            parts.append("ollama")

        if database_url:
            parsed = urlparse(database_url)
            config["vector_store"] = {
                "provider": "pgvector",
                "config": {
                    "user": parsed.username or "postgres",
                    "password": parsed.password or "",
                    "host": parsed.hostname or "127.0.0.1",
                    "port": parsed.port or 5432,
                    "dbname": (parsed.path or "/postgres").lstrip("/"),
                    "collection_name": "tether_memories",
                },
            }
            parts.append("pgvector")

        try:
            instance = Memory.from_config(config)
            name = "-".join(parts)
            logger.info("Initialized Mem0 backend: %s", name)
            return cls(instance, backend_name=name)
        except Exception as exc:
            logger.warning("Mem0 initialization failed, falling back to local store: %s", exc)
            return None

    def add(
        self,
        text: str,
        user_id: str = "alvin",
        source: str = "api",
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        meta = dict(metadata or {})
        meta["source"] = source
        raw = self._mem.add(text, user_id=user_id, metadata=meta)
        items = raw.get("results", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        now = _utc_now_iso()
        stored: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            stored.append(
                {
                    "id": str(item.get("id") or uuid.uuid4().hex),
                    "user_id": user_id,
                    "text": str(item.get("memory") or item.get("text") or text),
                    "source": source,
                    "metadata": meta,
                    "created_at": str(item.get("created_at") or now),
                }
            )
        if not stored:
            stored.append(
                {
                    "id": uuid.uuid4().hex,
                    "user_id": user_id,
                    "text": text,
                    "source": source,
                    "metadata": meta,
                    "created_at": now,
                }
            )
        return stored

    def search(
        self,
        query: str,
        user_id: str = "alvin",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        raw = self._mem.search(query, user_id=user_id, limit=limit)
        items = raw.get("results", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        results: list[dict[str, Any]] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            results.append(
                {
                    "id": str(item.get("id") or ""),
                    "text": str(item.get("memory") or item.get("text") or ""),
                    "source": str(meta.get("source") or "mem0"),
                    "score": round(float(item.get("score") or 0.0), 4),
                    "created_at": str(item.get("created_at") or ""),
                }
            )
        return results

    def get_all(
        self,
        user_id: str = "alvin",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        raw = self._mem.get_all(user_id=user_id)
        items = raw.get("results", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        memories: list[dict[str, Any]] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            memories.append(
                {
                    "id": str(item.get("id") or ""),
                    "text": str(item.get("memory") or item.get("text") or ""),
                    "user_id": str(item.get("user_id") or user_id),
                    "source": str(meta.get("source") or "mem0"),
                    "metadata": meta,
                    "created_at": str(item.get("created_at") or ""),
                }
            )
        return memories

    def delete(self, memory_id: str) -> bool:
        try:
            self._mem.delete(memory_id)
            return True
        except Exception:
            return False

    def count(self, user_id: str | None = None) -> int:
        try:
            items = self.get_all(user_id=user_id or "alvin", limit=10000)
            return len(items)
        except Exception:
            return 0


def build_store(
    db_path: Path | None = None,
    database_url: str | None = None,
) -> BaseMemoryStore:
    """Create the best available zero-API-key memory store."""
    mode = _env("MEMORY_BACKEND", "auto").lower()

    if mode in {"auto", "mem0"} and db_path is None:
        mem0_store = Mem0BackendStore.try_create()
        if mem0_store is not None:
            return mem0_store
        if mode == "mem0":
            logger.warning("MEMORY_BACKEND=mem0 requested but unavailable; falling back to local store")

    eff_db_url = database_url if database_url is not None else _env("DATABASE_URL", "")
    if eff_db_url and mode != "sqlite":
        try:
            return LocalHybridStore(database_url=eff_db_url)
        except Exception as exc:
            logger.warning("PostgreSQL store init failed, falling back to SQLite: %s", exc)

    return LocalHybridStore(db_path=db_path or default_db_path())


# ---------------------------------------------------------------------------
# FastAPI App & Models
# ---------------------------------------------------------------------------


class AddMemoryRequest(BaseModel):
    text: str
    user_id: str = "alvin"
    source: str = "api"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchMemoryRequest(BaseModel):
    query: str
    user_id: str = "alvin"
    limit: int = 5


_store_lock = threading.RLock()
_store_instance: BaseMemoryStore | None = None


def get_store() -> BaseMemoryStore:
    global _store_instance
    with _store_lock:
        if _store_instance is None:
            _store_instance = build_store()
        return _store_instance


def set_store(store: BaseMemoryStore | None) -> None:
    global _store_instance
    with _store_lock:
        _store_instance = store


app = FastAPI(title="Tether Memory Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/memory/health")
async def memory_health() -> dict[str, Any]:
    store = get_store()
    return {
        "ok": True,
        "backend": store.backend_name,
        "count": store.count(),
    }


@app.post("/memory/add")
async def memory_add(req: AddMemoryRequest) -> dict[str, Any]:
    cleaned = req.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="text must not be empty")
    user_id = req.user_id.strip() or "alvin"
    source = req.source.strip() or "api"
    store = get_store()
    stored = store.add(
        text=cleaned,
        user_id=user_id,
        source=source,
        metadata=req.metadata,
    )
    first_id = stored[0]["id"] if stored else ""
    return {
        "id": first_id,
        "stored": stored,
    }


@app.post("/memory/search")
async def memory_search(req: SearchMemoryRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        return {"results": []}
    user_id = req.user_id.strip() or "alvin"
    limit = max(1, min(100, int(req.limit)))
    store = get_store()
    results = store.search(query=query, user_id=user_id, limit=limit)
    return {"results": results}


@app.get("/memory/all")
async def memory_all(
    user_id: str = Query(default="alvin"),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    store = get_store()
    uid = user_id.strip() or "alvin"
    memories = store.get_all(user_id=uid, limit=limit)
    return {"memories": memories}


@app.delete("/memory/{memory_id}", status_code=204)
async def memory_delete(memory_id: str) -> Response:
    store = get_store()
    deleted = store.delete(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    host = _env("MEMORY_HOST", "127.0.0.1")
    port = int(_env("MEMORY_PORT", "7422"))
    uvicorn.run(app, host=host, port=port)
