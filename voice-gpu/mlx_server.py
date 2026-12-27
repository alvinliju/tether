"""
Minimal OpenAI-compatible Apple Silicon MLX Voice Server (STT + Kokoro-82M TTS)
plus a plug-and-play conversational Brain bridge for Jarvis.

Exposes OpenAI-compatible endpoints on :8000:
  - GET  /health
  - POST /v1/audio/transcriptions  (mlx-whisper on Metal GPU)
  - POST /v1/audio/speech          (mlx-audio Kokoro-82M on Metal GPU)
  - POST /v1/chat/completions      (plug-and-play CLI brain: codex -> claude -> grok -> agy)
"""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI(title="Tether Apple Silicon MLX Voice Worker")

STT_MODEL = os.getenv("MLX_STT_MODEL", "mlx-community/whisper-base.en-mlx")
TTS_MODEL = os.getenv("MLX_TTS_MODEL", "mlx-community/Kokoro-82M-bf16")

CLI_ORDER = ("codex", "claude", "grok", "agy")
BRAIN_TIMEOUT_S = float(os.getenv("JARVIS_BRAIN_TIMEOUT", "20.0"))

_tts_model: Any = None
_tts_lock = threading.Lock()
_CODEX_WORKDIR = Path(tempfile.gettempdir()) / "jarvis-brain"


def get_tts_model():
    global _tts_model
    if _tts_model is None:
        from mlx_audio.tts.utils import load_model

        _tts_model = load_model(TTS_MODEL)
    return _tts_model


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str
    voice: str = "am_adam"
    speed: float = 1.08
    response_format: str = "wav"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


def _brain_cli_pref(requested_model: str | None = None) -> str:
    req = (requested_model or "").strip().lower()
    if req in CLI_ORDER or req == "ollama":
        return req
    return (os.getenv("JARVIS_BRAIN_CLI", "auto") or "auto").strip().lower()


def detect_available_brain(requested_model: str | None = None) -> str | None:
    pref = _brain_cli_pref(requested_model)
    if pref in {"none", "off", "disabled"}:
        return None
    if pref in CLI_ORDER:
        return pref if shutil.which(pref) else None
    if pref == "ollama":
        return "ollama"
    for name in CLI_ORDER:
        if shutil.which(name):
            return name
    return None


def _split_system_and_conversation(messages: list[ChatMessage]) -> tuple[str, list[ChatMessage]]:
    system_parts: list[str] = []
    convo: list[ChatMessage] = []
    for msg in messages:
        role = (msg.role or "user").strip().lower()
        content = (msg.content or "").strip()
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        else:
            convo.append(ChatMessage(role=role, content=content))
    return "\n\n".join(system_parts).strip(), convo


def _format_prompt(convo: list[ChatMessage], system_prompt: str | None = None) -> str:
    parts: list[str] = []
    if system_prompt:
        parts.append(f"System instructions:\n{system_prompt}\n")
    parts.append("Conversation history:")
    for msg in convo:
        parts.append(f"{msg.role.capitalize()}: {msg.content}")
    parts.append("Assistant:")
    return "\n".join(parts)


async def _run_cli_completion(
    cli_name: str,
    system_prompt: str,
    convo: list[ChatMessage],
) -> str | None:
    tmp_out: Path | None = None
    try:
        if cli_name == "codex":
            _CODEX_WORKDIR.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix="mlx-codex-", suffix=".txt")
            os.close(fd)
            tmp_out = Path(tmp_name)
            cmd = [
                "codex",
                "exec",
                "-C",
                str(_CODEX_WORKDIR),
                "--skip-git-repo-check",
                "--color",
                "never",
                "--ephemeral",
                "-s",
                os.getenv("JARVIS_CODEX_SANDBOX", "read-only").strip() or "read-only",
                "-c",
                'model_reasoning_effort="low"',
                "-o",
                str(tmp_out),
            ]
            codex_model = os.getenv("JARVIS_CODEX_MODEL", "").strip()
            if codex_model:
                cmd.extend(["-m", codex_model])
            cmd.append("-")
            stdin_text = _format_prompt(convo, system_prompt or None)
        elif cli_name == "claude":
            claude_model = os.getenv("JARVIS_CLAUDE_MODEL", "haiku").strip() or "haiku"
            cmd = [
                "claude",
                "-p",
                "--model",
                claude_model,
                "--no-session-persistence",
                "--output-format",
                "text",
            ]
            if system_prompt:
                cmd.extend(["--system-prompt", system_prompt])
            stdin_text = _format_prompt(convo, system_prompt=None)
        elif cli_name == "grok":
            cmd = ["grok", "-p", _format_prompt(convo, system_prompt or None)]
            stdin_text = ""
        elif cli_name == "agy":
            cmd = [
                "agy",
                "--output-format",
                "text",
                "--disable-slash-commands",
                f"-p={_format_prompt(convo, system_prompt or None)}",
            ]
            stdin_text = ""
        else:
            return None

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _ = await asyncio.wait_for(
            proc.communicate(stdin_text.encode("utf-8") if stdin_text else None),
            timeout=BRAIN_TIMEOUT_S,
        )

        if tmp_out is not None and tmp_out.exists():
            file_reply = tmp_out.read_text(encoding="utf-8", errors="replace").strip()
            if file_reply:
                return file_reply

        if proc.returncode != 0:
            return None

        reply = stdout_bytes.decode("utf-8", errors="replace").strip()
        return reply or None
    except Exception:
        return None
    finally:
        if tmp_out is not None:
            try:
                tmp_out.unlink(missing_ok=True)
            except OSError:
                pass


async def _run_ollama_completion(messages: list[ChatMessage]) -> tuple[str, str] | None:
    ollama_base = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    chosen_model = os.getenv("OLLAMA_MODEL", "").strip()
    timeout = httpx.Timeout(connect=1.5, read=BRAIN_TIMEOUT_S, write=5.0, pool=1.5)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if not chosen_model:
                tags_resp = await client.get(f"{ollama_base}/api/tags")
                tags_resp.raise_for_status()
                models = tags_resp.json().get("models") or []
                if not models:
                    return None
                chosen_model = str(models[0].get("name") or "").strip()
                if not chosen_model:
                    return None

            resp = await client.post(
                f"{ollama_base}/v1/chat/completions",
                json={
                    "model": chosen_model,
                    "messages": [{"role": m.role, "content": m.content} for m in messages],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                content = str((choices[0].get("message") or {}).get("content") or "").strip()
                if content:
                    return content, f"ollama:{chosen_model}"
    except Exception:
        return None
    return None


@app.get("/health")
def health():
    return {
        "ok": True,
        "backend": "mlx-apple-silicon",
        "stt_model": STT_MODEL,
        "tts_model": TTS_MODEL,
        "brain": detect_available_brain(),
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    pref = _brain_cli_pref(req.model)
    if pref in {"none", "off", "disabled"}:
        raise HTTPException(status_code=503, detail="Local brain is disabled")

    system_prompt, convo = _split_system_and_conversation(req.messages)
    content: str | None = None
    used_model: str | None = None

    # Priority 1: Plug-and-play subscription CLIs (codex -> claude -> grok -> agy)
    cli_candidates: list[str]
    if pref in CLI_ORDER:
        cli_candidates = [pref]
    elif pref == "ollama":
        cli_candidates = []
    else:
        cli_candidates = list(CLI_ORDER)

    for cli_name in cli_candidates:
        if not shutil.which(cli_name):
            continue
        reply = await _run_cli_completion(cli_name, system_prompt, convo)
        if reply:
            content = reply
            used_model = cli_name
            break

    # Last-resort fallback: Ollama only if explicitly requested or no subscription CLI succeeded
    if content is None and pref in {"ollama", "auto"}:
        ollama_res = await _run_ollama_completion(req.messages)
        if ollama_res is not None:
            content, used_model = ollama_res

    if not content:
        raise HTTPException(status_code=503, detail="No local brain available")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": used_model or "jarvis",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model: str = Form(default=STT_MODEL)):
    import mlx_whisper

    data = await file.read()
    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        result = mlx_whisper.transcribe(tmp.name, path_or_hf_repo=STT_MODEL)
    text = (result.get("text") or "").strip()
    return {"text": text}


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    text = req.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="input text is required")

    with _tts_lock:
        tts = get_tts_model()
        chunks = []
        sample_rate = 24000
        for result in tts.generate(text=text, voice=req.voice, speed=req.speed, lang_code="a"):
            audio = np.asarray(result.audio, dtype=np.float32)
            if audio.size:
                chunks.append(audio)
            if getattr(result, "sample_rate", None):
                sample_rate = int(result.sample_rate)

    if not chunks:
        raise HTTPException(status_code=500, detail="TTS produced no audio")

    full = np.concatenate(chunks)
    pcm16 = np.clip(full, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return Response(content=buf.getvalue(), media_type="audio/wav")
