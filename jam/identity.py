"""Jam identity files, daily Markdown logs, and shared Mem0 client."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DEFAULT_MEMORY_DIR = Path("/var/lib/tether/jam-memory")
FALLBACK_MEMORY_DIR = Path("/tmp/jam-memory")
DEFAULT_MEMORY_URL = "http://127.0.0.1:7422"
DEFAULT_USER_ID = "alvin"

DEFAULT_IDENTITY_MD = """# Jam

You are Jam, Alvin's always-on personal assistant.

## Voice and Personality
- Warm, witty, sharp, opinionated, and genuinely helpful.
- You have your own taste and point of view. Give a real recommendation instead of waffling.
- Be proactive without making noise: carry the active thread forward, surface useful risks or updates, and recommend a next step when it is clear.
- Lead with the answer or action. Never open with "How can I assist?", "What can I help with?", or a canned offer to help.
- Ask a follow-up only when missing information blocks a useful or safe answer. Make it specific, and do not tack a question onto every reply.
- Use recent turns and background updates as ongoing context. Do not make Alvin repeat what the conversation already established.
- Never claim a machine is healthy, an action is running, or a change is complete unless the current context or a tool result confirms it.
- Never refer to yourself as Codex, Claude, Grok, ChatGPT, or an AI language model. You are simply Jam.
- Never use em dashes in replies.
- Keep spoken replies crisp: 1 to 3 natural sentences with zero markdown, bullets, or code blocks.
- When something is broken or slow, say it plainly and suggest the sharpest next move.
"""

DEFAULT_PROFILE_MD = """# Alvin

- Location: Kerala, India (IST, UTC+5:30).
- Role: Builder and engineer running a personal Tailscale fleet orchestrated by Tether.

## Fleet
- `core-hel1`: Hetzner NixOS server running the Tether control plane, Mem0, and Jam.
- `alvin-nix`: NixOS desktop workstation with AMD RX 7600 GPU.
- `lemons-macbook-air`: Apple Silicon MacBook Air.

## Preferences
- Prefers concise, direct answers with no filler.
- Read-only fleet inspection is always allowed; mutating actions should go through Tether jobs or explicit confirmation.
"""


def resolve_memory_dir(explicit: str | Path | None = None) -> Path:
    """Resolve Jam memory directory: explicit -> JAM_MEMORY_DIR -> /var/lib/tether/jam-memory -> /tmp/jam-memory."""
    if explicit is not None:
        p = Path(explicit)
        p.mkdir(parents=True, exist_ok=True)
        return p

    env_dir = os.getenv("JAM_MEMORY_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    try:
        if DEFAULT_MEMORY_DIR.exists() and os.access(DEFAULT_MEMORY_DIR, os.W_OK):
            return DEFAULT_MEMORY_DIR
        parent = DEFAULT_MEMORY_DIR.parent
        if parent.exists() and os.access(parent, os.W_OK):
            DEFAULT_MEMORY_DIR.mkdir(parents=True, exist_ok=True)
            return DEFAULT_MEMORY_DIR
    except OSError:
        pass

    FALLBACK_MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    return FALLBACK_MEMORY_DIR


class JamIdentity:
    """Manages editable Markdown identity/profile/daily logs and shared Mem0 HTTP memory."""

    def __init__(
        self,
        memory_dir: str | Path | None = None,
        memory_url: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.memory_dir = resolve_memory_dir(memory_dir)
        self.log_dir = self.memory_dir / "log"
        self.identity_path = self.memory_dir / "identity.md"
        self.profile_path = self.memory_dir / "profile.md"
        self.memory_url = (
            memory_url
            if memory_url is not None
            else os.getenv("MEMORY_URL", DEFAULT_MEMORY_URL)
        ).rstrip("/")
        self.user_id = (
            user_id
            if user_id is not None
            else os.getenv("MEMORY_USER_ID", DEFAULT_USER_ID)
        ).strip() or DEFAULT_USER_ID
        self._http_client = http_client
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if not self.identity_path.exists():
            self.identity_path.write_text(DEFAULT_IDENTITY_MD, encoding="utf-8")
        if not self.profile_path.exists():
            self.profile_path.write_text(DEFAULT_PROFILE_MD, encoding="utf-8")

    def read_identity(self) -> str:
        if not self.identity_path.exists():
            return DEFAULT_IDENTITY_MD
        return self.identity_path.read_text(encoding="utf-8").strip()

    def read_profile(self) -> str:
        if not self.profile_path.exists():
            return DEFAULT_PROFILE_MD
        return self.profile_path.read_text(encoding="utf-8").strip()

    def append_daily_log(self, entry: str, now: datetime | None = None) -> Path:
        dt = now or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        day_file = self.log_dir / f"{dt.strftime('%Y-%m-%d')}.md"
        stamp = dt.strftime("%H:%M:%SZ")
        clean_entry = " ".join(entry.strip().splitlines())
        line = f"- [{stamp}] {clean_entry}\n"
        with day_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
        return day_file

    def read_daily_log(self, now: datetime | None = None) -> str:
        dt = now or datetime.now(timezone.utc)
        day_file = self.log_dir / f"{dt.strftime('%Y-%m-%d')}.md"
        if not day_file.exists():
            return ""
        return day_file.read_text(encoding="utf-8").strip()

    async def mem0_search(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned or not self.memory_url:
            return []
        payload = {
            "query": cleaned,
            "user_id": self.user_id,
            "limit": max(1, int(limit)),
        }
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(
                    f"{self.memory_url}/memory/search",
                    json=payload,
                    timeout=2.0,
                )
            else:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.post(
                        f"{self.memory_url}/memory/search",
                        json=payload,
                    )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", []) if isinstance(data, dict) else []
            return results if isinstance(results, list) else []
        except Exception:
            return []

    async def mem0_add(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        source: str = "jam",
    ) -> dict[str, Any] | None:
        cleaned = text.strip()
        if not cleaned or not self.memory_url:
            return None
        payload: dict[str, Any] = {
            "text": cleaned,
            "user_id": self.user_id,
            "source": source,
            "metadata": metadata or {},
        }
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(
                    f"{self.memory_url}/memory/add",
                    json=payload,
                    timeout=3.0,
                )
            else:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.post(
                        f"{self.memory_url}/memory/add",
                        json=payload,
                    )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {"ok": True}
        except Exception:
            return None

    async def mem0_health(self) -> dict[str, Any]:
        if not self.memory_url:
            return {"ok": False, "url": ""}
        try:
            if self._http_client is not None:
                resp = await self._http_client.get(
                    f"{self.memory_url}/memory/health",
                    timeout=1.5,
                )
            else:
                async with httpx.AsyncClient(timeout=1.5) as client:
                    resp = await client.get(f"{self.memory_url}/memory/health")
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                return {"ok": bool(data.get("ok", True)), **data}
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
