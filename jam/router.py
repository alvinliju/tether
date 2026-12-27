"""3-tier execution router (Reflex / Conversation / Deep Work) and fast local LLM brain."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

# Optional conversational prefix stripped when matching reflex intents.
_LEADING_ADDRESS_RE = re.compile(
    r"^(?:(?:hey|hi|hello|yo|ok|okay)\s+)?(?:jam\b[\s,:-]*)+",
    re.IGNORECASE,
)

# Tier 1 (Reflex) patterns.
_GREETING_RE = re.compile(
    r"^(?:hi|hey|hello|yo|sup|howdy|good\s+(?:morning|afternoon|evening))"
    r"(?:[\s,!.]*(?:hi|hey|hello|there|jam|buddy|man))*[.!?]*$",
    re.IGNORECASE,
)
_WHO_ARE_YOU_RE = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|introduce\s+yourself)[?.!]*$",
    re.IGNORECASE,
)
_HOW_ARE_YOU_RE = re.compile(
    r"^(?:how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|how\s+ya\s+doing|you\s+good)[?.!]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(?:thanks?(?:\s+you)?|thank\s+you|thx|cheers|appreciate\s+it)"
    r"(?:\s+(?:so\s+much|a\s+lot|jam|buddy))*[.!?]*$",
    re.IGNORECASE,
)
_FLEET_STATUS_RE = re.compile(
    r"^(?:"
    r"(?:what|which)\s+(?:machines?|nodes?|devices?|servers?|hosts?)\s+are\s+(?:online|up)"
    r"|(?:fleet|cluster|tailscale)\s+status"
    r"|(?:show|check|give\s+me)\s+(?:the\s+)?(?:fleet|cluster)\s+status"
    r"|what(?:'s|\s+is)\s+online(?:\s+(?:right\s+now|in\s+the\s+fleet))?"
    r"|(?:machines?|nodes?)\s+online"
    r")[?.!]*$",
    re.IGNORECASE,
)
_JOBS_STATUS_RE = re.compile(
    r"^(?:"
    r"(?:what|which)\s+jobs?\s+are\s+(?:running|active)"
    r"|(?:are\s+)?any\s+jobs?\s+(?:running|active)"
    r"|(?:running|active)\s+jobs?"
    r"|jobs?\s+status"
    r")[?.!]*$",
    re.IGNORECASE,
)
_CANCEL_JOB_RE = re.compile(
    r"^(?:cancel|stop|abort)\s+(?:the\s+)?(?:(?:latest|current|active|last|codex|agy|grok|shell)\s+)*job"
    r"(?:\s+(?P<job_id>[A-Za-z0-9._-]+))?[.!?]*$",
    re.IGNORECASE,
)
_REMEMBER_THAT_RE = re.compile(
    r"^remember\s+(?:that\s+|this\s*[:,-]\s*)?(?P<fact>.+?)[.!?]*$",
    re.IGNORECASE,
)
_RECALL_RE = re.compile(
    r"^(?:what\s+do\s+you\s+remember\s+about|do\s+you\s+remember(?:\s+anything\s+about)?)\s+(?P<query>.+?)[?.!]*$",
    re.IGNORECASE,
)

# Tier 3 (Deep Work) patterns.
_EXPLICIT_RUNNER_RE = re.compile(
    r"\b(?:codex|agy|grok|claude|shell)\b",
    re.IGNORECASE,
)
_DEEP_WORK_ACTION_RE = re.compile(
    r"\b(?:"
    r"build|fix|debug|refactor|investigate|deploy|compile|lint|benchmark|profile|migrate|patch"
    r"|inspect"
    r")\b",
    re.IGNORECASE,
)
_CODE_EDIT_RE = re.compile(
    r"\b(?:write|edit|modify|update|create|add|delete|remove|implement)\b"
    r".*\b(?:code|file|files|script|test|tests|function|class|module|endpoint|config|component|bug|patch|repo|feature)\b",
    re.IGNORECASE,
)
_RUN_TESTS_RE = re.compile(
    r"\b(?:run|execute)\b.*\b(?:tests?|pytest|unittest|build|script|command|ci|lint|suite)\b",
    re.IGNORECASE,
)
_CHECK_DEVOPS_RE = re.compile(
    r"\b(?:check|look\s+at|read|tail|show|review|open)\b"
    r".*\b(?:ci|logs?|prs?|pull\s+requests?|errors?|stack\s*trace|crash|build|pipeline)\b",
    re.IGNORECASE,
)
_PR_CI_RE = re.compile(
    r"\b(?:pull\s+requests?|prs|github\s+actions|ci\s+(?:status|failure|build|logs?))\b",
    re.IGNORECASE,
)
_HOST_INSPECT_RE = re.compile(
    r"\b(?:disk|memory|ram|processes|services|cpu|uptime|systemd|journalctl|ssh)\b"
    r".*\b(?:on|for|usage|space|free|check|host|node|server|machine|status|running|failed|high|leak|"
    r"core-hel1|alvin-nix|lemons-macbook-air)\b"
    r"|\b(?:core-hel1|alvin-nix|lemons-macbook-air)\b"
    r".*\b(?:disk|memory|ram|processes|services|cpu|uptime|logs?|status|health)\b",
    re.IGNORECASE,
)

# Preferred small conversational models when auto-selecting from Ollama /api/tags.
_FAST_MODEL_HINTS = (
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "qwen2.5:7b",
    "qwen3:4b",
    "qwen3:8b",
    "llama3.2:3b",
    "llama3.1:8b",
    "gemma3:4b",
    "gemma2:2b",
    "phi4-mini",
    "3b",
    "4b",
    "7b",
    "8b",
)


def parse_reflex_intent(text: str) -> tuple[str, dict[str, Any]] | None:
    """Return `(intent_name, args)` if `text` matches a Tier 1 reflex, else `None`."""
    raw = str(text or "").strip()
    if not raw:
        return None

    # Standalone greetings are checked before stripping "hey jam" so "hey jam" itself matches.
    if _GREETING_RE.match(raw):
        return ("greeting", {})

    normalized = _LEADING_ADDRESS_RE.sub("", raw).strip() or raw

    if _WHO_ARE_YOU_RE.match(normalized):
        return ("who_are_you", {})
    if _HOW_ARE_YOU_RE.match(normalized):
        return ("how_are_you", {})
    if _THANKS_RE.match(normalized):
        return ("thanks", {})
    if _FLEET_STATUS_RE.match(normalized):
        return ("fleet_status", {})
    if _JOBS_STATUS_RE.match(normalized):
        return ("jobs_status", {})

    m_cancel = _CANCEL_JOB_RE.match(normalized)
    if m_cancel:
        job_id = (m_cancel.group("job_id") or "latest").strip()
        return ("cancel_job", {"job_id": job_id})

    m_rem = _REMEMBER_THAT_RE.match(normalized)
    if m_rem:
        fact = m_rem.group("fact").strip()
        if fact:
            return ("memory_remember", {"fact": fact})

    m_rec = _RECALL_RE.match(normalized)
    if m_rec:
        query = m_rec.group("query").strip()
        if query:
            return ("memory_search", {"query": query})

    return None


def classify_tier(text: str) -> str:
    """Classify a user utterance into `'reflex'`, `'conversation'`, or `'deep_work'`."""
    raw = str(text or "").strip()
    if not raw:
        return "reflex"

    if parse_reflex_intent(raw) is not None:
        return "reflex"

    if (
        _EXPLICIT_RUNNER_RE.search(raw)
        or _DEEP_WORK_ACTION_RE.search(raw)
        or _CODE_EDIT_RE.search(raw)
        or _RUN_TESTS_RE.search(raw)
        or _CHECK_DEVOPS_RE.search(raw)
        or _PR_CI_RE.search(raw)
        or _HOST_INSPECT_RE.search(raw)
    ):
        return "deep_work"

    return "conversation"


def _normalize_chat_url(base_url: str) -> tuple[str, str]:
    """Return `(chat_completions_url, tags_url)` from a base Ollama/OpenAI URL."""
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/v1/chat/completions"):
        root = clean[: -len("/v1/chat/completions")]
        return clean, f"{root}/api/tags"
    if clean.endswith("/chat/completions"):
        root = clean[: -len("/chat/completions")]
        return clean, f"{root}/api/tags"
    if clean.endswith("/v1"):
        root = clean[: -len("/v1")]
        return f"{clean}/chat/completions", f"{root}/api/tags"
    return f"{clean}/v1/chat/completions", f"{clean}/api/tags"


def _pick_fast_model(models_payload: Any) -> str | None:
    """Pick the fastest suitable 3B-8B model from an Ollama `/api/tags` JSON payload."""
    if not isinstance(models_payload, dict):
        return None
    models = models_payload.get("models")
    if not isinstance(models, list) or not models:
        return None

    names: list[str] = []
    for item in models:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                names.append(name)
        elif isinstance(item, str) and item.strip():
            names.append(item.strip())
    if not names:
        return None

    for hint in _FAST_MODEL_HINTS:
        for name in names:
            if hint in name.lower():
                return name
    return names[0]


def _norm_host(name: str) -> str:
    return name.strip().lower().split(".")[0]


class LocalConversationBrain:
    """Fast local Ollama / OpenAI-compatible SSE brain for Tier 2 conversational turns."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        preferred_hosts: tuple[str, ...] = ("alvin-nix", "lemons-macbook-air"),
        connect_timeout: float = 1.5,
        cache_ttl: float = 30.0,
        auto_discover: bool = True,
        http_client: httpx.AsyncClient | None = None,
        fleet_provider: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        env_url = os.getenv("JAM_FAST_LLM_URL", "").strip()
        self._explicit_url = (base_url if base_url is not None else env_url).strip()
        self._explicit_model = (
            model if model is not None else os.getenv("JAM_FAST_LLM_MODEL", "")
        ).strip()
        self.api_key = (
            api_key if api_key is not None else os.getenv("JAM_FAST_LLM_API_KEY", "")
        ).strip()
        self.keep_alive = os.getenv("JAM_FAST_LLM_KEEP_ALIVE", "30m").strip() or "30m"
        self.preferred_hosts = tuple(_norm_host(h) for h in preferred_hosts)
        self.connect_timeout = connect_timeout
        self.cache_ttl = cache_ttl
        self.auto_discover = auto_discover
        self._http_client = http_client
        self._fleet_provider = fleet_provider

        self._cached_url: str | None = None
        self._cached_model: str | None = None
        self._cache_expires_at: float = 0.0
        self._discover_lock = asyncio.Lock()

        self._cancel_event: asyncio.Event | None = None
        self._active_response: httpx.Response | None = None

    def status(self) -> dict[str, Any]:
        return {
            "kind": "local-fast-llm",
            "available": bool(self._cached_url),
            "url": self._cached_url,
            "model": self._cached_model,
            "keep_alive": self.keep_alive,
            "configured": bool(self._explicit_url),
            "cache_valid": time.monotonic() < self._cache_expires_at,
        }

    async def _probe_ollama(
        self,
        base_url: str,
        client: httpx.AsyncClient,
    ) -> tuple[str, str | None] | None:
        chat_url, tags_url = _normalize_chat_url(base_url)
        try:
            resp = await client.get(
                tags_url,
                timeout=httpx.Timeout(
                    connect=self.connect_timeout,
                    read=self.connect_timeout,
                    write=self.connect_timeout,
                    pool=self.connect_timeout,
                ),
            )
            if resp.status_code != 200:
                return None
            model = self._explicit_model or _pick_fast_model(resp.json())
            if not model:
                return None
            return chat_url, model
        except Exception:
            return None

    async def _candidate_base_urls(self) -> list[str]:
        if self._fleet_provider is None:
            return []
        try:
            status_data = await self._fleet_provider()
        except Exception:
            return []
        fleet = status_data.get("fleet") if isinstance(status_data, dict) else None
        if not isinstance(fleet, list):
            return []

        candidates: list[str] = []
        seen: set[str] = set()
        for node in fleet:
            if not isinstance(node, dict) or not node.get("online"):
                continue
            host = _norm_host(str(node.get("hostname") or ""))
            tags = {str(t).strip().lower() for t in (node.get("tags") or [])}
            if host not in self.preferred_hosts and "voice-gpu" not in tags:
                continue
            addr = str(node.get("tailscale_ip") or node.get("hostname") or "").strip()
            if not addr:
                continue
            url = f"http://{addr}:11434"
            if url not in seen:
                seen.add(url)
                candidates.append(url)
        return candidates

    async def discover(self, *, force: bool = False) -> tuple[str | None, str | None]:
        """Discover and cache a fast local Ollama / OpenAI-compatible endpoint."""
        now = time.monotonic()
        if not force and now < self._cache_expires_at:
            return self._cached_url, self._cached_model

        async with self._discover_lock:
            now = time.monotonic()
            if not force and now < self._cache_expires_at:
                return self._cached_url, self._cached_model

            found_url: str | None = None
            found_model: str | None = None

            if self._explicit_url:
                chat_url, _ = _normalize_chat_url(self._explicit_url)
                if self._explicit_model:
                    found_url = chat_url
                    found_model = self._explicit_model
                else:
                    owns_client = self._http_client is None
                    client = self._http_client or httpx.AsyncClient()
                    try:
                        probed = await self._probe_ollama(self._explicit_url, client)
                        if probed is not None:
                            found_url, found_model = probed
                        else:
                            # Allow non-Ollama OpenAI-compatible servers configured explicitly.
                            found_url = chat_url
                            found_model = "llama3.2:3b"
                    finally:
                        if owns_client:
                            await client.aclose()
            elif self.auto_discover:
                candidates = await self._candidate_base_urls()
                if candidates:
                    owns_client = self._http_client is None
                    client = self._http_client or httpx.AsyncClient()
                    try:
                        results = await asyncio.gather(
                            *(self._probe_ollama(url, client) for url in candidates),
                            return_exceptions=True,
                        )
                        for res in results:
                            if isinstance(res, tuple) and res[0]:
                                found_url, found_model = res
                                break
                    finally:
                        if owns_client:
                            await client.aclose()

            self._cached_url = found_url
            self._cached_model = found_model
            self._cache_expires_at = time.monotonic() + self.cache_ttl
            return found_url, found_model

    async def is_available(self) -> bool:
        url, _ = await self.discover()
        return bool(url)

    async def stream_turn(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        history: list[dict[str, str]] | None = None,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream SSE tokens from the discovered fast local LLM endpoint."""
        chat_url, discovered_model = await self.discover()
        if not chat_url:
            raise RuntimeError("No fast local LLM endpoint is available")

        chosen_model = (model or discovered_model or self._explicit_model or "llama3.2:3b").strip()
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        if history:
            for item in history[-8:]:
                role = item.get("role", "user")
                content = item.get("content", "")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": chosen_model,
            "messages": messages,
            "stream": True,
            "max_tokens": 160,
            "temperature": 0.6,
            "keep_alive": self.keep_alive,
        }

        cancel_event = asyncio.Event()
        self._cancel_event = cancel_event
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=self.connect_timeout, read=20.0, write=5.0, pool=5.0)
        )
        try:
            async with client.stream("POST", chat_url, headers=headers, json=payload) as resp:
                self._active_response = resp
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel_event.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield text
        finally:
            self._active_response = None
            self._cancel_event = None
            if owns_client:
                await client.aclose()

    async def interrupt(self) -> bool:
        """Cancel the active HTTP stream cleanly."""
        interrupted = False
        if self._cancel_event is not None:
            self._cancel_event.set()
            interrupted = True
        resp = self._active_response
        if resp is not None:
            try:
                await resp.aclose()
                interrupted = True
            except Exception:
                pass
        return interrupted

    async def close(self) -> None:
        await self.interrupt()
