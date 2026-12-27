"""Standalone Jam Voice Gateway for Tether.

Bridges a minimal single-orb phone PWA to the Jam harness and
Tailscale-hosted GPU workers (Whisper/Parakeet STT + Kokoro TTS) with
dynamic load-based discovery, automatic failover, clause-streamed TTS
pipelining, and instant barge-in.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

VOICE_DIR = Path(__file__).resolve().parent
REPO_ROOT = VOICE_DIR.parent
for _p in (str(REPO_ROOT), str(VOICE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .orchestrator import (
        IntentResult,
        JarvisOrchestrator,
        JarvisSession,
        _CANCEL_RE,
        _JOBS_RE,
        _STATUS_RE,
        _match_recall,
        _match_remember,
        is_fast_smalltalk,
        match_smalltalk,
    )
except ImportError:
    from orchestrator import (  # type: ignore[no-redef]
        IntentResult,
        JarvisOrchestrator,
        JarvisSession,
        _CANCEL_RE,
        _JOBS_RE,
        _STATUS_RE,
        _match_recall,
        _match_remember,
        is_fast_smalltalk,
        match_smalltalk,
    )

try:
    from jam.harness import JamHarness as _JamHarnessCls
except ImportError:
    _JamHarnessCls = None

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
    return _env("DEFAULT_VOICE", "bf_emma")


def voice_gpu_port() -> int:
    raw = _env("VOICE_GPU_PORT", "8000")
    try:
        return int(raw)
    except ValueError:
        return 8000


def default_dispatch_runner() -> str:
    runner = _env("DEFAULT_DISPATCH_RUNNER", "codex").lower()
    return runner if runner in {"codex", "claude", "grok", "agy", "shell"} else "codex"


def tts_local_first() -> bool:
    return _env("TTS_LOCAL_FIRST", "true").lower() not in {"0", "false", "no", "off"}


def local_stt_enabled() -> bool:
    """Use the local CPU Moonshine model when installed, unless explicitly disabled."""
    setting = _env("LOCAL_STT_ENABLED", "auto").lower()
    if setting in {"0", "false", "no", "off"}:
        return False
    if setting in {"1", "true", "yes", "on"}:
        return importlib.util.find_spec("moonshine_voice") is not None
    return importlib.util.find_spec("moonshine_voice") is not None


_moonshine_lock = threading.RLock()
_moonshine_transcriber: Any = None


def _get_moonshine_transcriber() -> Any:
    """Load Moonshine v2 Small once; model files are cached under the service HOME."""
    global _moonshine_transcriber
    with _moonshine_lock:
        if _moonshine_transcriber is None:
            from moonshine_voice import ModelArch, Transcriber, get_model_for_language

            model_path, model_arch = get_model_for_language("en", ModelArch.SMALL_STREAMING)
            _moonshine_transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
        return _moonshine_transcriber


def _decode_audio_for_moonshine(audio_bytes: bytes) -> Any:
    """Decode uploaded audio into mono float32 16 kHz PCM for Moonshine."""
    import numpy as np

    if audio_bytes[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                channels = wav.getnchannels()
                sample_width = wav.getsampwidth()
                sample_rate = wav.getframerate()
                if sample_width == 2 and sample_rate == 16000:
                    raw = wav.readframes(wav.getnframes())
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        pcm = pcm.reshape(-1, channels).mean(axis=1)
                    return pcm
        except Exception as exc:
            logger.debug("Direct WAV decode for Moonshine failed; trying ffmpeg: %s", exc)

    decoded = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=30,
    )
    return np.frombuffer(decoded.stdout, dtype=np.float32)


def _transcribe_with_moonshine(audio_bytes: bytes) -> str:
    pcm = _decode_audio_for_moonshine(audio_bytes)
    if pcm.size == 0:
        return ""
    # Moonshine's transcriber is stateful and isn't safe for concurrent calls.
    with _moonshine_lock:
        transcriber = _get_moonshine_transcriber()
        result = transcriber.transcribe_without_streaming(pcm, 16000)
    return " ".join(line.text for line in result.lines).strip()


_chotu_lock = threading.Lock()
_chotu_backend: Any = None
_chotu_voice_paths: dict[str, Any] = {}


def _chotu_available() -> bool:
    return importlib.util.find_spec("chotu_tts") is not None


def _synthesize_chotu_local(text: str, voice: str) -> bytes | None:
    """Synthesize speech locally using Chotu-TTS ONNX (~25ms) into 16-bit WAV bytes."""
    global _chotu_backend
    try:
        import numpy as np
        from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

        with _chotu_lock:
            if _chotu_backend is None:
                _chotu_backend = OnnxBackend(
                    model_path=get_onnx_model_path("int8_mm"),
                    vocab_path=get_vocab_path(),
                )
            vp = _chotu_voice_paths.get(voice)
            if vp is None:
                vp = get_voice_path(voice)
                _chotu_voice_paths[voice] = vp
            audio = _chotu_backend.synthesize(text, voice=voice, voice_path=vp)
            sample_rate = int(getattr(_chotu_backend, "sample_rate", 24000))

        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return None
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()
    except Exception as exc:
        logger.warning("Local chotu-tts synthesis failed: %s", exc)
        return None


class NoGpuBackendError(RuntimeError):
    """Raised when no GPU voice backend is reachable."""


orchestrator = JarvisOrchestrator()


class _FallbackJamStore:
    """Fallback store adapter backed by JarvisOrchestrator when jam.harness is absent."""

    def __init__(self, orch: JarvisOrchestrator) -> None:
        self._orch = orch

    def recent_turns(self) -> list[dict[str, Any]]:
        return self._orch.history()

    def clear_turns(self) -> None:
        self._orch.reset()

    def list_evals(self) -> list[dict[str, Any]]:
        return []

    def list_triggers(self) -> list[dict[str, Any]]:
        return []


class _FallbackJamHarness:
    """Adapter implementing the JamHarness contract using JarvisOrchestrator."""

    def __init__(self, orch: JarvisOrchestrator) -> None:
        self._orch = orch
        self.store = _FallbackJamStore(orch)

    async def stream_turn(
        self,
        user_text: str,
        source: str = "voice",
    ) -> AsyncIterator[dict[str, Any]]:
        result = await route_intent(user_text)
        for sentence in split_sentences(result.reply):
            yield {"type": "clause", "text": sentence}
        yield {
            "type": "final",
            "text": result.reply,
            "action": result.action,
            "job_id": result.job_id,
            "job_name": result.job_name,
            "runner": result.runner,
        }

    async def interrupt(self) -> None:
        return None

    def record_proactive_event(self, text: str) -> None:
        self._orch.record_proactive_event(text)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "fallback",
            "brain_mode": self._orch.brain_mode(),
        }


harness: Any = (
    _JamHarnessCls()
    if _JamHarnessCls is not None
    else _FallbackJamHarness(orchestrator)
)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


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
    """Transcribe locally with warm Moonshine, then fail over to a Speaches/MLX worker."""
    if not audio_bytes:
        return "", ""

    local_error: Exception | None = None
    if backends is None and local_stt_enabled():
        try:
            text = await asyncio.to_thread(_transcribe_with_moonshine, audio_bytes)
            return text, "core-hel1-local-moonshine"
        except Exception as exc:
            local_error = exc
            logger.warning("Local Moonshine STT failed; trying remote workers: %s", exc)

    active_backends = backends if backends is not None else await pick_gpu_backends()
    if not active_backends:
        detail = "No GPU voice backends available"
        if local_error is not None:
            detail += f"; local Moonshine failed: {local_error}"
        raise NoGpuBackendError(detail)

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
    *,
    allow_local: bool | None = None,
) -> tuple[bytes, str, str]:
    """Synthesize speech via local Chotu-TTS (if enabled) or the first healthy GPU backend."""
    fmt = "wav" if response_format.lower() == "wav" else "mp3"
    media_type = "audio/wav" if fmt == "wav" else "audio/mpeg"
    chosen_voice = (voice or default_voice()).strip() or default_voice()

    use_local = (backends is None) if allow_local is None else allow_local
    if use_local and tts_local_first() and _chotu_available():
        wav_bytes = await asyncio.to_thread(_synthesize_chotu_local, text, chosen_voice)
        if wav_bytes:
            return wav_bytes, "audio/wav", "chotu-local"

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
                resp_ct = (resp.headers.get("content-type") or "").split(";")[0].strip()
                resolved_media_type = resp_ct or media_type
                return resp.content, resolved_media_type, str(backend.get("name") or backend["url"])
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
        stripped = token.rstrip("\"'”’)")
        if stripped and stripped[-1] in ".!?":
            if stripped[-1] == "." and _ABBREV_RE.search(stripped):
                continue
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


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _match_smalltalk(text: str) -> str | None:
    return match_smalltalk(text)


def _clean_spoken_summary(raw: str) -> str:
    """Strip CLI noise, exit codes, flags, and file paths so spoken updates sound human."""
    if not raw:
        return ""
    s = _ANSI_RE.sub("", raw).strip()
    s = re.sub(r"^exited\s+with\s+code\s+-?\d+:?\s*", "", s, flags=re.I)
    s = re.sub(r"\[tether\][^\n]*", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or len(s) < 3:
        return ""
    if "--" in s and len(s) > 60:
        return "Hit a configuration snag in the workspace."
    first_sentence = split_sentences(s)[0] if split_sentences(s) else s
    return first_sentence[:140].rstrip(".,;:") + "."


async def route_intent(
    text: str,
    client: httpx.AsyncClient | None = None,
    memory_client: httpx.AsyncClient | None = None,
    *,
    backends: list[dict[str, Any]] | None = None,
    use_brain: bool | None = None,
) -> IntentResult:
    """Route a spoken or typed turn through the JarvisOrchestrator."""
    brain_enabled = (client is None) if use_brain is None else use_brain
    active_backends = backends
    if brain_enabled and active_backends is None:
        active_backends = await pick_gpu_backends()
    return await orchestrator.handle_turn(
        text,
        client=client,
        memory_client=memory_client,
        backends=active_backends,
        use_brain=brain_enabled,
    )


app = FastAPI(title="Jam — Tether Voice Gateway", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def prewarm_local_stt() -> None:
    """Load Moonshine before the first voice turn so cold model startup is off the request path."""
    if not local_stt_enabled():
        logger.info("Local Moonshine STT is disabled or unavailable")
        return
    try:
        await asyncio.to_thread(_get_moonshine_transcriber)
        logger.info("Local Moonshine v2 Small STT is warm")
    except Exception as exc:
        logger.warning(
            "Could not prewarm local Moonshine STT; remote worker failover remains available: %s",
            exc,
        )


@app.get("/jam")
@app.get("/jam/")
@app.get("/jarvis")
@app.get("/jarvis/")
async def serve_pwa() -> FileResponse:
    return FileResponse(PWA_DIR / "index.html", media_type="text/html")


@app.get("/jam/manifest.json")
@app.get("/jarvis/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(
        PWA_DIR / "manifest.json",
        media_type="application/manifest+json",
    )


@app.get("/voice/health")
@app.get("/jam/health")
async def voice_health() -> dict[str, Any]:
    backends = await pick_gpu_backends()
    jam_health = await _maybe_await(harness.health())
    return {
        "ok": True,
        "name": "Jam",
        "default_voice": default_voice(),
        "local_stt": {
            "enabled": local_stt_enabled(),
            "engine": "moonshine-v2-small" if local_stt_enabled() else None,
            "ready": _moonshine_transcriber is not None,
        },
        "local_tts": "chotu-tts" if _chotu_available() else None,
        "gpu_backends": backends,
        "brain_mode": orchestrator.brain_mode(backends=backends),
        "jam": jam_health,
    }


@app.get("/voice/session/history")
@app.get("/jam/history")
async def voice_session_history() -> dict[str, Any]:
    turns = await _maybe_await(harness.store.recent_turns())
    return {
        "messages": turns,
        "turns": turns,
    }


@app.post("/voice/session/reset")
@app.post("/jam/reset")
async def voice_session_reset() -> dict[str, Any]:
    await _maybe_await(harness.store.clear_turns())
    return {"ok": True, "messages": []}


@app.get("/jam/evals")
async def jam_evals() -> dict[str, Any]:
    evals = await _maybe_await(harness.store.list_evals())
    return {"evals": evals}


@app.get("/jam/triggers")
async def jam_triggers() -> dict[str, Any]:
    triggers = await _maybe_await(harness.store.list_triggers())
    return {"triggers": triggers}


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

    async def speak_clause(
        clause: str,
        *,
        append: bool,
        backends: list[dict[str, Any]],
        gpu_client: httpx.AsyncClient,
        proactive: bool = False,
    ) -> tuple[bool, str | None, float | None]:
        """Synthesize and stream a single clause immediately. Returns (ok, backend_name, tts_ms)."""
        can_local = tts_local_first() and _chotu_available()
        if not backends and not can_local:
            await safe_send_json(
                {
                    "type": "reply_text",
                    "text": clause,
                    "append": append,
                    "fallback_browser_tts": True,
                    "proactive": proactive,
                }
            )
            return False, None, None

        tts_t0 = time.perf_counter()
        try:
            audio_bytes, media_type, backend_name = await synthesize_speech(
                text=clause,
                voice=str(config["voice"]),
                speed=float(config["speed"]),
                response_format=str(config["response_format"]),
                backends=backends,
                client=gpu_client,
                allow_local=can_local,
            )
        except NoGpuBackendError:
            await safe_send_json(
                {
                    "type": "reply_text",
                    "text": clause,
                    "append": append,
                    "fallback_browser_tts": True,
                    "proactive": proactive,
                }
            )
            return False, None, None
        tts_ms = round((time.perf_counter() - tts_t0) * 1000.0, 1)

        await safe_send_json(
            {
                "type": "reply_text",
                "text": clause,
                "append": append,
                "fallback_browser_tts": False,
                "backend": backend_name,
                "media_type": media_type,
                "proactive": proactive,
            }
        )
        await safe_send_bytes(audio_bytes)
        return True, backend_name, tts_ms

    async def speak_reply(reply_text: str, *, proactive: bool = False) -> None:
        sentences = split_sentences(reply_text)
        if not sentences:
            await safe_send_json({"type": "turn_done", "proactive": proactive})
            return

        backends = await pick_gpu_backends()
        async with httpx.AsyncClient(timeout=GPU_TIMEOUT) as gpu_client:
            for idx, sentence in enumerate(sentences):
                await speak_clause(
                    sentence,
                    append=idx > 0,
                    backends=backends,
                    gpu_client=gpu_client,
                    proactive=proactive,
                )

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
                    await _maybe_await(harness.record_proactive_event(msg))
                    try:
                        await speak_reply(msg, proactive=True)
                    except Exception:
                        pass
                    return

    async def handle_text_turn(
        user_text: str,
        *,
        stt_ms: float | None = None,
        turn_t0: float | None = None,
    ) -> None:
        t0 = turn_t0 if turn_t0 is not None else time.perf_counter()
        llm_t0 = time.perf_counter()
        first_clause_ms: float | None = None
        tts_first_ms: float | None = None
        tts_backend: str | None = None

        try:
            await safe_send_json({"type": "phase", "phase": "thinking"})

            backends = await pick_gpu_backends()
            sent_any_clause = False
            final_event: dict[str, Any] | None = None

            async with httpx.AsyncClient(timeout=GPU_TIMEOUT) as gpu_client:
                async for event in harness.stream_turn(user_text, source="voice"):
                    ev_type = str(event.get("type") or "")
                    if ev_type == "clause":
                        clause = str(event.get("text") or "").strip()
                        if not clause:
                            continue
                        if first_clause_ms is None:
                            first_clause_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
                        ok, used_backend, clause_tts_ms = await speak_clause(
                            clause,
                            append=sent_any_clause,
                            backends=backends,
                            gpu_client=gpu_client,
                            proactive=False,
                        )
                        if ok and tts_first_ms is None:
                            tts_first_ms = clause_tts_ms
                            tts_backend = used_backend
                        sent_any_clause = True
                    elif ev_type == "final":
                        final_event = event

                if not sent_any_clause and final_event is not None:
                    final_text = str(final_event.get("text") or "").strip()
                    for idx, sentence in enumerate(split_sentences(final_text)):
                        if first_clause_ms is None:
                            first_clause_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
                        ok, used_backend, clause_tts_ms = await speak_clause(
                            sentence,
                            append=idx > 0,
                            backends=backends,
                            gpu_client=gpu_client,
                            proactive=False,
                        )
                        if ok and tts_first_ms is None:
                            tts_first_ms = clause_tts_ms
                            tts_backend = used_backend

            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            metrics = {
                "stt_ms": stt_ms,
                "first_clause_ms": first_clause_ms,
                "tts_first_ms": tts_first_ms,
                "total_ms": total_ms,
                "tts_backend": tts_backend,
            }
            logger.info(
                "Voice turn metrics: stt_ms=%s first_clause_ms=%s tts_first_ms=%s total_ms=%s tts_backend=%s",
                stt_ms,
                first_clause_ms,
                tts_first_ms,
                total_ms,
                tts_backend,
            )
            await safe_send_json({"type": "turn_done", "proactive": False, "metrics": metrics})

            if final_event and final_event.get("action") == "dispatch" and final_event.get("job_id"):
                task = asyncio.create_task(
                    watch_job(
                        str(final_event["job_id"]),
                        str(final_event.get("job_name") or "job"),
                        str(final_event.get("runner") or "agent"),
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
        turn_t0 = time.perf_counter()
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

            stt_ms = round((time.perf_counter() - turn_t0) * 1000.0, 1)
            await safe_send_json(
                {"type": "transcript", "text": transcript, "backend": backend}
            )
            if not transcript:
                await safe_send_json({"type": "silence"})
                await safe_send_json({"type": "turn_done"})
                return
            await handle_text_turn(transcript, stt_ms=stt_ms, turn_t0=turn_t0)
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
                try:
                    await _maybe_await(harness.interrupt())
                except Exception as exc:
                    logger.debug("Harness interrupt error: %s", exc)
                await safe_send_json({"type": "barge_in_ack"})
            elif event_type == "text":
                user_text = str(payload.get("text") or "").strip()
                cancel_active_turn()
                await safe_send_json({"type": "transcript", "text": user_text})
                if not user_text:
                    await safe_send_json({"type": "silence"})
                    await safe_send_json({"type": "turn_done"})
                else:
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
