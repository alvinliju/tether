"""Standalone Jarvis Voice Gateway for Tether.

Bridges a minimal single-orb phone PWA to Tether's cluster API and
Tailscale-hosted Speaches GPU workers (Parakeet STT + Kokoro TTS) with
dynamic load-based discovery, automatic failover, sentence-streamed TTS,
and instant barge-in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

logger = logging.getLogger("tether.voice")
logging.basicConfig(
    level=os.getenv("VOICE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

PWA_DIR = Path(__file__).resolve().parent / "pwa"
GPU_TIMEOUT = httpx.Timeout(connect=2.0, read=15.0, write=10.0, pool=2.0)
TETHER_TIMEOUT = httpx.Timeout(connect=2.0, read=6.0, write=6.0, pool=2.0)
MEMORY_TIMEOUT = httpx.Timeout(connect=0.5, read=1.0, write=1.0, pool=0.5)
MEMORY_URL = os.getenv("MEMORY_URL", "http://127.0.0.1:7422")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def memory_url() -> str:
    raw = os.getenv("MEMORY_URL")
    if raw is None:
        return MEMORY_URL.strip().rstrip("/")
    return raw.strip().rstrip("/")


def memory_user_id() -> str:
    return _env("MEMORY_USER_ID", "alvin") or "alvin"


def tether_server_url() -> str:
    return _env("TETHER_SERVER", "http://127.0.0.1:7420").rstrip("/")


def tether_headers() -> dict[str, str]:
    token = _env("TETHER_TOKEN", "")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def stt_model() -> str:
    return _env("STT_MODEL", "nvidia/parakeet-tdt-0.6b-v3")


def tts_model() -> str:
    return _env("TTS_MODEL", "speaches-ai/Kokoro-82M-v1.0-ONNX")


def default_voice() -> str:
    return _env("DEFAULT_VOICE", "am_adam")


def voice_gpu_port() -> int:
    raw = _env("VOICE_GPU_PORT", "8000")
    try:
        return int(raw)
    except ValueError:
        return 8000


def default_dispatch_runner() -> str:
    runner = _env("DEFAULT_DISPATCH_RUNNER", "codex").lower()
    return runner if runner in {"codex", "agy", "grok", "shell"} else "codex"


class NoGpuBackendError(RuntimeError):
    """Raised when no GPU voice backend is reachable."""


@dataclass
class IntentResult:
    reply: str
    action: str
    job_id: str | None = None
    job_name: str | None = None
    runner: str | None = None


class TTSRequest(BaseModel):
    text: str
    voice: str | None = None
    speed: float = 1.08
    response_format: str = "mp3"


async def pick_gpu_backends(client: httpx.AsyncClient | None = None) -> list[dict[str, Any]]:
    """Discover online `voice-gpu` Tether nodes sorted by load, plus static VOICE_GPU_URLS."""
    discovered: list[tuple[float, dict[str, Any]]] = []
    port = voice_gpu_port()

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=TETHER_TIMEOUT)

    try:
        resp = await client.get(
            f"{tether_server_url()}/v1/nodes",
            headers=tether_headers(),
        )
        resp.raise_for_status()
        nodes = resp.json()
        if isinstance(nodes, list):
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                if str(node.get("status", "")).lower() != "online":
                    continue
                tags = node.get("tags") or []
                if "voice-gpu" not in tags:
                    continue
                ip = str(node.get("tailscale_ip") or "").strip()
                if not ip:
                    continue
                cores = max(int(node.get("cpu_cores") or 1), 1)
                load_1m = float(node.get("cpu_load_1m") or 0.0)
                norm_load = load_1m / cores
                url = f"http://{ip}:{port}"
                name = str(node.get("hostname") or node.get("id") or ip)
                discovered.append(
                    (
                        norm_load,
                        {
                            "name": name,
                            "url": url,
                            "load": round(norm_load, 3),
                            "source": "tether",
                        },
                    )
                )
    except Exception as exc:
        logger.debug("Could not query Tether nodes for GPU backends: %s", exc)
    finally:
        if own_client:
            await client.aclose()

    discovered.sort(key=lambda item: (item[0], item[1]["name"]))

    result: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for _, entry in discovered:
        norm = entry["url"].rstrip("/")
        if norm not in seen_urls:
            seen_urls.add(norm)
            result.append({**entry, "url": norm})

    static_raw = _env("VOICE_GPU_URLS", "")
    if static_raw:
        for raw_url in static_raw.split(","):
            url = raw_url.strip().rstrip("/")
            if not url:
                continue
            if "://" not in url:
                url = f"http://{url}"
            if url not in seen_urls:
                seen_urls.add(url)
                parsed = urlparse(url)
                name = parsed.hostname or url
                result.append(
                    {
                        "name": name,
                        "url": url,
                        "load": None,
                        "source": "static",
                    }
                )

    return result


async def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "audio.webm",
    content_type: str = "audio/webm",
    backends: list[dict[str, Any]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[str, str]:
    """Transcribe audio bytes via the first healthy Speaches GPU backend."""
    if not audio_bytes:
        return "", ""

    active_backends = backends if backends is not None else await pick_gpu_backends()
    if not active_backends:
        raise NoGpuBackendError("No GPU voice backends available")

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=GPU_TIMEOUT)

    last_err: Exception | None = None
    try:
        for backend in active_backends:
            url = f"{backend['url'].rstrip('/')}/v1/audio/transcriptions"
            try:
                resp = await client.post(
                    url,
                    data={"model": stt_model()},
                    files={"file": (filename, audio_bytes, content_type)},
                )
                resp.raise_for_status()
                payload = resp.json()
                text = str(payload.get("text") or "").strip()
                return text, str(backend.get("name") or backend["url"])
            except Exception as exc:
                last_err = exc
                logger.warning("STT backend %s failed: %s", backend["url"], exc)
    finally:
        if own_client:
            await client.aclose()

    raise NoGpuBackendError(f"All STT GPU backends failed: {last_err}")


async def synthesize_speech(
    text: str,
    voice: str | None = None,
    speed: float = 1.08,
    response_format: str = "mp3",
    backends: list[dict[str, Any]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[bytes, str, str]:
    """Synthesize speech via the first healthy Speaches Kokoro GPU backend."""
    fmt = "wav" if response_format.lower() == "wav" else "mp3"
    media_type = "audio/wav" if fmt == "wav" else "audio/mpeg"
    chosen_voice = (voice or default_voice()).strip() or default_voice()

    active_backends = backends if backends is not None else await pick_gpu_backends()
    if not active_backends:
        raise NoGpuBackendError("No GPU voice backends available")

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=GPU_TIMEOUT)

    last_err: Exception | None = None
    try:
        for backend in active_backends:
            url = f"{backend['url'].rstrip('/')}/v1/audio/speech"
            try:
                resp = await client.post(
                    url,
                    json={
                        "model": tts_model(),
                        "input": text,
                        "voice": chosen_voice,
                        "speed": speed,
                        "response_format": fmt,
                    },
                )
                resp.raise_for_status()
                if not resp.content:
                    raise RuntimeError("Empty audio response")
                return resp.content, media_type, str(backend.get("name") or backend["url"])
            except Exception as exc:
                last_err = exc
                logger.warning("TTS backend %s failed: %s", backend["url"], exc)
    finally:
        if own_client:
            await client.aclose()

    raise NoGpuBackendError(f"All TTS GPU backends failed: {last_err}")


_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|v\d+)\.$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split a reply into crisp spoken sentences for low-latency streaming TTS."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []

    tokens = cleaned.split(" ")
    sentences: list[str] = []
    buf: list[str] = []

    for token in tokens:
        buf.append(token)
        # End of sentence if token finishes with . ! ? (optionally followed by quotes/parens)
        stripped = token.rstrip("\"'”’)")
        if stripped and stripped[-1] in ".!?":
            if stripped[-1] == "." and _ABBREV_RE.search(stripped):
                continue
            # Avoid splitting bare numbered list markers like "1."
            if stripped[:-1].isdigit():
                continue
            sentences.append(" ".join(buf).strip())
            buf = []

    if buf:
        sentences.append(" ".join(buf).strip())

    return [s for s in sentences if s]


def _human_join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _count_word(n: int) -> str:
    words = {
        0: "Zero",
        1: "One",
        2: "Two",
        3: "Three",
        4: "Four",
        5: "Five",
        6: "Six",
        7: "Seven",
        8: "Eight",
        9: "Nine",
        10: "Ten",
    }
    return words.get(n, str(n))


_EXPLICIT_DISPATCH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+codex(?:\s+to)?\s+(.+)$", re.I), "codex"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+codex(?:\s+to)?\s+(.+)$", re.I), "codex"),
    (re.compile(r"^codex[,:\s]+(.+)$", re.I), "codex"),
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+grok(?:\s+to)?\s+(.+)$", re.I), "grok"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+grok(?:\s+to)?\s+(.+)$", re.I), "grok"),
    (re.compile(r"^grok[,:\s]+(.+)$", re.I), "grok"),
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+(?:agy|antigravity)(?:\s+to)?\s+(.+)$", re.I), "agy"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+(?:agy|antigravity)(?:\s+to)?\s+(.+)$", re.I), "agy"),
    (re.compile(r"^(?:agy|antigravity)[,:\s]+(.+)$", re.I), "agy"),
    (re.compile(r"^(?:please\s+)?(?:run|execute)\s+(?:a\s+)?(?:shell|bash|command)(?:\s+to)?\s+(.+)$", re.I), "shell"),
    (re.compile(r"^shell[,:\s]+(.+)$", re.I), "shell"),
]

_REMEMBER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?:please\s+)?remember\s+that\s+(.+)$", re.I),
    re.compile(r"^(?:please\s+)?remember[,:\s]+(.+)$", re.I),
]

_RECALL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?:please\s+)?what\s+do\s+you\s+remember(?:\s+about)?\s+(.+?)[\?\.\!]*$", re.I),
    re.compile(r"^(?:please\s+)?do\s+you\s+remember(?:\s+anything\s+about|\s+about)?\s+(.+?)[\?\.\!]*$", re.I),
    re.compile(r"^(?:please\s+)?recall(?:\s+anything\s+about|\s+about)?\s+(.+?)[\?\.\!]*$", re.I),
]

_GREETING_RE = re.compile(
    r"^(?:hey|hi|hello|yo|sup|good\s+(?:morning|afternoon|evening)|jarvis|ultron|tether)"
    r"(?:\s+(?:jarvis|ultron|tether|there|man|buddy))?[\?\.\!\,]*$",
    re.I,
)
_HOW_ARE_YOU_RE = re.compile(
    r"^(?:how\s+are\s+you|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|you\s+there|are\s+you\s+up|are\s+you\s+alive)[\?\.\!]*$",
    re.I,
)
_WHO_ARE_YOU_RE = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|introduce\s+yourself)[\?\.\!]*$",
    re.I,
)
_THANKS_RE = re.compile(
    r"^(?:thanks|thank\s+you|cheers|nice|awesome|cool|great|perfect|good\s+job)(?:\s+(?:jarvis|ultron|tether))?[\?\.\!]*$",
    re.I,
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _match_smalltalk(text: str) -> str | None:
    """Instant, natural Jarvis/Ultron replies for casual speech without spawning a coding job."""
    if _GREETING_RE.match(text):
        return "Online and listening. What are we working on?"
    if _HOW_ARE_YOU_RE.match(text):
        return "All systems nominal, quiet as ever. Give me a target."
    if _WHO_ARE_YOU_RE.match(text):
        return "I am Tether, running across your tailnet. Give me a task, ask for cluster status, or tell me what to remember."
    if _THANKS_RE.match(text):
        return "Anytime."
    return None


def _clean_spoken_summary(raw: str) -> str:
    """Strip CLI noise, exit codes, flags, and file paths so spoken updates sound human."""
    if not raw:
        return ""
    s = _ANSI_RE.sub("", raw).strip()
    s = re.sub(r"^exited\s+with\s+code\s+-?\d+:?\s*", "", s, flags=re.I)
    s = re.sub(r"\[tether\][^\n]*", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    # Keep it brief and avoid reading raw CLI flags or long paths aloud
    if not s or len(s) < 3:
        return ""
    if "--" in s and len(s) > 60:
        return "Hit a configuration snag in the workspace."
    first_sentence = split_sentences(s)[0] if split_sentences(s) else s
    return first_sentence[:140].rstrip(".,;:") + "."

_STATUS_RE = re.compile(
    r"\b(status|nodes?|machines?|cluster|what'?s\s+online|who(?:'s|\s+is)\s+online|online\s+nodes?)\b",
    re.I,
)
_JOBS_RE = re.compile(
    r"\b(jobs?|what'?s\s+running|whats\s+running|active\s+jobs?|recent\s+jobs?|job\s+queue|queue)\b",
    re.I,
)
_CANCEL_RE = re.compile(
    r"\b(cancel|abort|stop\s+(?:the\s+|latest\s+|current\s+)?job)\b",
    re.I,
)


def _match_explicit_dispatch(text: str) -> tuple[str, str] | None:
    for pattern, runner in _EXPLICIT_DISPATCH_PATTERNS:
        m = pattern.match(text)
        if m:
            prompt = m.group(1).strip()
            if prompt:
                return runner, prompt
    return None


def _short_job_name(prompt: str, runner: str) -> str:
    words = re.findall(r"[A-Za-z0-9_-]+", prompt)
    if not words:
        return f"voice-{runner}"
    snippet = "-".join(words[:5]).lower()
    return f"voice-{snippet[:42]}"


def _match_remember(text: str) -> str | None:
    for pattern in _REMEMBER_PATTERNS:
        m = pattern.match(text)
        if m:
            fact = m.group(1).strip()
            if fact:
                return fact
    return None


def _match_recall(text: str) -> str | None:
    for pattern in _RECALL_PATTERNS:
        m = pattern.match(text)
        if m:
            query = m.group(1).strip()
            if query:
                return query
    return None


def _format_spoken_memories(query: str, results: list[dict[str, Any]]) -> str:
    texts = [str(item.get("text") or "").strip() for item in results if isinstance(item, dict)]
    texts = [t for t in texts if t]
    if not texts:
        return f"I don't have any memories about {query}."
    formatted: list[str] = []
    for t in texts[:3]:
        if t[-1] not in ".!?":
            t = f"{t}."
        formatted.append(t)
    return f"Here's what I remember: {' '.join(formatted)}"


async def _fetch_relevant_memories(
    query: str,
    limit: int = 3,
    memory_client: httpx.AsyncClient | None = None,
) -> list[str]:
    """Best-effort memory lookup (1s cap) for enriching dispatched agent prompts."""
    mem_base = memory_url()
    if not mem_base or not query.strip():
        return []

    own_mem_client = memory_client is None
    cli = httpx.AsyncClient(timeout=MEMORY_TIMEOUT) if own_mem_client else memory_client
    try:
        resp = await asyncio.wait_for(
            cli.post(
                f"{mem_base}/memory/search",
                json={"query": query, "user_id": memory_user_id(), "limit": limit},
            ),
            timeout=1.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_results = payload.get("results") if isinstance(payload, dict) else []
        if not isinstance(raw_results, list):
            return []
        memories: list[str] = []
        for item in raw_results[:limit]:
            if isinstance(item, dict):
                txt = str(item.get("text") or "").strip()
                if txt:
                    memories.append(txt)
        return memories
    except Exception as exc:
        logger.debug("Best-effort memory lookup skipped: %s", exc)
        return []
    finally:
        if own_mem_client:
            await cli.aclose()


async def route_intent(
    text: str,
    client: httpx.AsyncClient | None = None,
    memory_client: httpx.AsyncClient | None = None,
) -> IntentResult:
    """Route a spoken or typed command against the Tether server."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return IntentResult(reply="I didn't catch that. Try again.", action="noop")

    # Strip polite wake-word prefix if present
    cleaned = re.sub(r"^(?:hey\s+|ok\s+)?jarvis[,:\s]+", "", cleaned, flags=re.I).strip()
    if not cleaned:
        return IntentResult(reply="Listening. What would you like me to do?", action="noop")

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=TETHER_TIMEOUT)

    base = tether_server_url()
    headers = tether_headers()

    try:
        # 0. Natural conversational fast-path (greetings, smalltalk, thanks)
        smalltalk = _match_smalltalk(cleaned)
        if smalltalk is not None:
            return IntentResult(reply=smalltalk, action="chat")

        # 1. Explicit runner dispatch takes priority (e.g. "ask codex to check node status")
        explicit = _match_explicit_dispatch(cleaned)
        if explicit is not None:
            runner, prompt = explicit
            return await _dispatch_job(
                client, base, headers, runner, prompt, memory_client=memory_client
            )

        # 1b. Memory: store a fact ("remember that ..." / "remember ...")
        remember_fact = _match_remember(cleaned)
        if remember_fact is not None:
            mem_base = memory_url()
            if not mem_base:
                return IntentResult(
                    reply="Memory service is not configured.",
                    action="error",
                )
            mem_cli = memory_client or client
            try:
                resp = await mem_cli.post(
                    f"{mem_base}/memory/add",
                    json={
                        "text": remember_fact,
                        "user_id": memory_user_id(),
                        "source": "voice",
                    },
                )
                resp.raise_for_status()
                return IntentResult(
                    reply="Got it, I'll remember that.",
                    action="memory_add",
                )
            except Exception as exc:
                logger.warning("Memory add failed: %s", exc)
                return IntentResult(
                    reply="I couldn't reach the memory service right now.",
                    action="error",
                )

        # 1c. Memory: recall ("what do you remember about ..." / "recall ...")
        recall_query = _match_recall(cleaned)
        if recall_query is not None:
            mem_base = memory_url()
            if not mem_base:
                return IntentResult(
                    reply="Memory service is not configured.",
                    action="error",
                )
            mem_cli = memory_client or client
            try:
                resp = await mem_cli.post(
                    f"{mem_base}/memory/search",
                    json={
                        "query": recall_query,
                        "user_id": memory_user_id(),
                        "limit": 3,
                    },
                )
                resp.raise_for_status()
                payload = resp.json() if resp.content else {}
                results = payload.get("results", []) if isinstance(payload, dict) else []
                return IntentResult(
                    reply=_format_spoken_memories(recall_query, results),
                    action="memory_search",
                )
            except Exception as exc:
                logger.warning("Memory search failed: %s", exc)
                return IntentResult(
                    reply="I couldn't reach the memory service right now.",
                    action="error",
                )

        # 2. Cancel latest active job
        if _CANCEL_RE.search(cleaned):
            resp = await client.get(f"{base}/v1/jobs", headers=headers)
            resp.raise_for_status()
            jobs = resp.json() if isinstance(resp.json(), list) else []
            active = [
                j for j in jobs if str(j.get("status", "")).lower() in {"running", "queued"}
            ]
            if not active:
                return IntentResult(reply="There are no active jobs to cancel.", action="cancel")
            active.sort(key=lambda j: str(j.get("created_at") or ""), reverse=True)
            target = active[0]
            job_id = str(target["id"])
            job_name = str(target.get("name") or job_id[:8])
            cancel_resp = await client.post(
                f"{base}/v1/jobs/{job_id}/cancel",
                headers=headers,
            )
            cancel_resp.raise_for_status()
            return IntentResult(
                reply=f"Canceled {job_name}.",
                action="cancel",
                job_id=job_id,
                job_name=job_name,
            )

        # 3. Cluster status / nodes
        if _STATUS_RE.search(cleaned):
            resp = await client.get(f"{base}/v1/nodes", headers=headers)
            resp.raise_for_status()
            nodes = resp.json() if isinstance(resp.json(), list) else []
            online = [n for n in nodes if str(n.get("status", "")).lower() == "online"]
            if not online:
                return IntentResult(
                    reply="No machines are online right now.",
                    action="status",
                )
            names = [str(n.get("hostname") or n.get("id") or "unknown") for n in online]
            noun = "machine is" if len(online) == 1 else "machines are"
            reply = f"{_count_word(len(online))} {noun} online: {_human_join(names)}. All clear."
            return IntentResult(reply=reply, action="status")

        # 4. Recent / active jobs
        if _JOBS_RE.search(cleaned):
            resp = await client.get(f"{base}/v1/jobs", headers=headers)
            resp.raise_for_status()
            jobs = resp.json() if isinstance(resp.json(), list) else []
            if not jobs:
                return IntentResult(reply="No jobs have been run yet.", action="jobs")
            jobs_sorted = sorted(
                jobs,
                key=lambda j: str(j.get("created_at") or ""),
                reverse=True,
            )
            running = [j for j in jobs_sorted if str(j.get("status", "")).lower() == "running"]
            queued = [j for j in jobs_sorted if str(j.get("status", "")).lower() == "queued"]
            if running or queued:
                parts: list[str] = []
                if running:
                    names = [str(j.get("name") or j.get("runner") or "job") for j in running[:3]]
                    parts.append(
                        f"{len(running)} running: {_human_join(names)}"
                    )
                if queued:
                    parts.append(f"{len(queued)} queued")
                return IntentResult(
                    reply=f"Currently {', and '.join(parts)}.",
                    action="jobs",
                )
            latest = jobs_sorted[0]
            latest_name = str(latest.get("name") or latest.get("runner") or "the latest job")
            latest_status = str(latest.get("status") or "finished").lower()
            return IntentResult(
                reply=f"No active jobs. The latest job, {latest_name}, {latest_status}.",
                action="jobs",
            )

        # 5. Default: dispatch as a coding task to default runner (codex)
        return await _dispatch_job(
            client,
            base,
            headers,
            default_dispatch_runner(),
            cleaned,
            memory_client=memory_client,
        )

    except httpx.HTTPStatusError as exc:
        logger.warning("Tether HTTP error: %s", exc)
        return IntentResult(
            reply=f"Tether returned an error: HTTP {exc.response.status_code}.",
            action="error",
        )
    except Exception as exc:
        logger.warning("Tether request failed: %s", exc)
        return IntentResult(
            reply="I couldn't reach the Tether server right now.",
            action="error",
        )
    finally:
        if own_client:
            await client.aclose()


async def _dispatch_job(
    client: httpx.AsyncClient,
    base: str,
    headers: dict[str, str],
    runner: str,
    prompt: str,
    memory_client: httpx.AsyncClient | None = None,
) -> IntentResult:
    name = _short_job_name(prompt, runner)
    full_prompt = prompt
    memories = await _fetch_relevant_memories(prompt, limit=3, memory_client=memory_client)
    if memories:
        context_lines = "\n".join(f"- {m}" for m in memories)
        full_prompt = f"{prompt}\n\nRelevant memories:\n{context_lines}"
    payload = {
        "name": name,
        "runner": runner,
        "prompt": full_prompt,
    }
    resp = await client.post(f"{base}/v1/jobs", headers=headers, json=payload)
    resp.raise_for_status()
    job = resp.json() if resp.content else {}
    job_id = str(job.get("id")) if isinstance(job, dict) and job.get("id") else None
    job_name = str(job.get("name") or name) if isinstance(job, dict) else name
    return IntentResult(
        reply=f"On it. Handing that to {runner} now.",
        action="dispatch",
        job_id=job_id,
        job_name=job_name,
        runner=runner,
    )


_ACK_CACHE: dict[tuple[str, str, str], bytes] = {}


def _pick_ack_phrase(user_text: str) -> str:
    lower = user_text.lower()
    if _STATUS_RE.search(lower) or _JOBS_RE.search(lower):
        return "Checking now."
    if _CANCEL_RE.search(lower):
        return "Stopping that now."
    if _match_remember(user_text) is not None or _match_recall(user_text) is not None:
        return "One second."
    return "On it."


async def _warm_ack_cache(voice: str, response_format: str) -> None:
    """Pre-synthesize crisp Jarvis acknowledgement clips so they play with <10ms latency."""
    phrases = ("On it.", "Checking now.", "One second.")
    backends = await pick_gpu_backends()
    if not backends:
        return
    async with httpx.AsyncClient(timeout=GPU_TIMEOUT) as gpu_client:
        for phrase in phrases:
            key = (voice, response_format, phrase)
            if key in _ACK_CACHE:
                continue
            try:
                audio_bytes, _, _ = await synthesize_speech(
                    text=phrase,
                    voice=voice,
                    speed=1.12,
                    response_format=response_format,
                    backends=backends,
                    client=gpu_client,
                )
                _ACK_CACHE[key] = audio_bytes
            except Exception:
                return


app = FastAPI(title="Tether Jarvis Voice Gateway", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/jarvis")
@app.get("/jarvis/")
async def serve_pwa() -> FileResponse:
    return FileResponse(PWA_DIR / "index.html", media_type="text/html")


@app.get("/jarvis/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(
        PWA_DIR / "manifest.json",
        media_type="application/manifest+json",
    )


@app.get("/voice/health")
async def voice_health() -> dict[str, Any]:
    backends = await pick_gpu_backends()
    return {
        "ok": True,
        "default_voice": default_voice(),
        "gpu_backends": backends,
    }


@app.get("/voice/backends")
async def voice_backends() -> dict[str, Any]:
    backends = await pick_gpu_backends()
    return {"backends": backends}


@app.post("/voice/stt")
async def voice_stt(file: UploadFile = File(...)) -> dict[str, str]:
    data = await file.read()
    try:
        text, backend = await transcribe_audio(
            data,
            filename=file.filename or "audio.webm",
            content_type=file.content_type or "audio/webm",
        )
    except NoGpuBackendError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"text": text, "backend": backend}


@app.post("/voice/tts")
async def voice_tts(req: TTSRequest) -> Response:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    try:
        audio_bytes, media_type, backend = await synthesize_speech(
            text=text,
            voice=req.voice,
            speed=req.speed,
            response_format=req.response_format,
        )
    except NoGpuBackendError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(
        content=audio_bytes,
        media_type=media_type,
        headers={"X-Voice-Backend": backend},
    )


@app.websocket("/voice/session")
async def voice_session(ws: WebSocket) -> None:
    await ws.accept()
    send_lock = asyncio.Lock()
    config: dict[str, Any] = {
        "voice": default_voice(),
        "speed": 1.08,
        "response_format": "mp3",
    }
    active_turn: asyncio.Task[None] | None = None
    watcher_tasks: set[asyncio.Task[None]] = set()

    async def safe_send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    async def safe_send_bytes(data: bytes) -> None:
        async with send_lock:
            await ws.send_bytes(data)

    async def speak_reply(reply_text: str, *, proactive: bool = False) -> None:
        sentences = split_sentences(reply_text)
        if not sentences:
            await safe_send_json({"type": "turn_done", "proactive": proactive})
            return

        backends = await pick_gpu_backends()
        if not backends:
            await safe_send_json(
                {
                    "type": "reply_text",
                    "text": reply_text,
                    "fallback_browser_tts": True,
                    "proactive": proactive,
                }
            )
            await safe_send_json({"type": "turn_done", "proactive": proactive})
            return

        sent_header = False
        async with httpx.AsyncClient(timeout=GPU_TIMEOUT) as gpu_client:
            for idx, sentence in enumerate(sentences):
                try:
                    audio_bytes, media_type, backend_name = await synthesize_speech(
                        text=sentence,
                        voice=str(config["voice"]),
                        speed=float(config["speed"]),
                        response_format=str(config["response_format"]),
                        backends=backends,
                        client=gpu_client,
                    )
                except NoGpuBackendError:
                    if not sent_header:
                        await safe_send_json(
                            {
                                "type": "reply_text",
                                "text": reply_text,
                                "fallback_browser_tts": True,
                                "proactive": proactive,
                            }
                        )
                    break

                if not sent_header:
                    sent_header = True
                    await safe_send_json(
                        {
                            "type": "reply_text",
                            "text": reply_text,
                            "fallback_browser_tts": False,
                            "backend": backend_name,
                            "media_type": media_type,
                            "proactive": proactive,
                        }
                    )
                await safe_send_bytes(audio_bytes)

        await safe_send_json({"type": "turn_done", "proactive": proactive})

    async def watch_job(job_id: str, job_name: str, runner: str) -> None:
        terminal = {"succeeded", "failed", "canceled"}
        base = tether_server_url()
        headers = tether_headers()
        async with httpx.AsyncClient(timeout=TETHER_TIMEOUT) as client:
            for _ in range(600):  # up to ~30 minutes at 3s poll interval
                await asyncio.sleep(3.0)
                try:
                    resp = await client.get(f"{base}/v1/jobs/{job_id}", headers=headers)
                    if resp.status_code == 404:
                        return
                    resp.raise_for_status()
                    job = resp.json()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Job watcher poll error for %s: %s", job_id, exc)
                    continue

                status = str(job.get("status", "")).lower()
                if status in terminal:
                    summary = _clean_spoken_summary(str(job.get("result_summary") or ""))
                    if status == "succeeded":
                        msg = f"That's done. {summary}" if summary else "That's done, all clear."
                    elif status == "failed":
                        msg = (
                            f"Ran into a snag on that {runner} run. {summary}"
                            if summary
                            else f"Ran into a snag on that {runner} run. Check the logs when you have a second."
                        )
                    else:
                        msg = "Canceled that run."
                    try:
                        await speak_reply(msg, proactive=True)
                    except Exception:
                        pass
                    return

    async def handle_text_turn(user_text: str) -> None:
        try:
            voice_name = str(config["voice"])
            resp_fmt = str(config["response_format"])

            # Stage 1: Instant initial acknowledgement -> Thinking state (skip for instant smalltalk)
            should_warm_ack = False
            if _match_smalltalk(user_text.strip()) is None:
                ack_phrase = _pick_ack_phrase(user_text)
                cached = _ACK_CACHE.get((voice_name, resp_fmt, ack_phrase))
                await safe_send_json({"type": "ack", "text": ack_phrase})
                if cached:
                    await safe_send_bytes(cached)
                else:
                    should_warm_ack = True
                await safe_send_json({"type": "phase", "phase": "thinking"})

            # Stage 2: Route intent & execute
            result = await route_intent(user_text)

            # Stage 3: Stream final spoken output
            await speak_reply(result.reply)
            if should_warm_ack:
                asyncio.create_task(_warm_ack_cache(voice_name, resp_fmt))
            if result.action == "dispatch" and result.job_id:
                task = asyncio.create_task(
                    watch_job(
                        result.job_id,
                        result.job_name or "job",
                        result.runner or "agent",
                    )
                )
                watcher_tasks.add(task)
                task.add_done_callback(watcher_tasks.discard)
        except asyncio.CancelledError:
            logger.debug("Active voice turn canceled by barge-in")
            raise
        except Exception as exc:
            logger.exception("Voice turn failed: %s", exc)
            await safe_send_json({"type": "error", "message": str(exc)})
            await safe_send_json({"type": "turn_done"})

    async def handle_audio_turn(audio_bytes: bytes) -> None:
        try:
            try:
                transcript, backend = await transcribe_audio(audio_bytes)
            except NoGpuBackendError:
                await safe_send_json(
                    {
                        "type": "error",
                        "message": "No GPU voice node is online for transcription. Type a command below instead.",
                        "no_gpu": True,
                    }
                )
                await safe_send_json({"type": "turn_done"})
                return

            await safe_send_json(
                {"type": "transcript", "text": transcript, "backend": backend}
            )
            if not transcript:
                await speak_reply("I didn't hear anything. Tap the orb to try again.")
                return
            await handle_text_turn(transcript)
        except asyncio.CancelledError:
            logger.debug("Active audio turn canceled by barge-in")
            raise

    def cancel_active_turn() -> None:
        nonlocal active_turn
        if active_turn is not None and not active_turn.done():
            active_turn.cancel()
        active_turn = None

    try:
        while True:
            message = await ws.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                audio_data: bytes = message["bytes"]
                cancel_active_turn()
                active_turn = asyncio.create_task(handle_audio_turn(audio_data))
                continue

            raw_text = message.get("text")
            if raw_text is None:
                continue

            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError:
                await safe_send_json({"type": "error", "message": "Invalid JSON message"})
                continue

            event_type = str(payload.get("type") or "").lower()
            if event_type == "config":
                if isinstance(payload.get("voice"), str) and payload["voice"].strip():
                    config["voice"] = payload["voice"].strip()
                if isinstance(payload.get("speed"), (int, float)):
                    config["speed"] = max(0.5, min(2.0, float(payload["speed"])))
                if payload.get("response_format") in {"mp3", "wav"}:
                    config["response_format"] = payload["response_format"]
                await safe_send_json({"type": "config_ack", "config": config})
            elif event_type == "barge_in":
                cancel_active_turn()
                await safe_send_json({"type": "barge_in_ack"})
            elif event_type == "text":
                user_text = str(payload.get("text") or "").strip()
                cancel_active_turn()
                await safe_send_json({"type": "transcript", "text": user_text})
                active_turn = asyncio.create_task(handle_text_turn(user_text))
            else:
                await safe_send_json(
                    {"type": "error", "message": f"Unknown message type: {event_type}"}
                )
    except WebSocketDisconnect:
        pass
    finally:
        cancel_active_turn()
        for task in list(watcher_tasks):
            task.cancel()


if __name__ == "__main__":
    import uvicorn

    host = _env("VOICE_HOST", "0.0.0.0")
    port = int(_env("VOICE_PORT", "7421"))
    uvicorn.run(app, host=host, port=port)
