"""
Minimal OpenAI-compatible Apple Silicon Voice Worker (mlx-whisper STT + fast kokoro-onnx / mlx-audio TTS).

Exposes OpenAI-compatible audio endpoints on :8000:
  - GET  /health
  - POST /v1/audio/transcriptions  (mlx-whisper on Metal GPU)
  - POST /v1/audio/speech          (kokoro-onnx ~150ms Priority 1, mlx-audio Kokoro fallback)
"""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

logger = logging.getLogger("tether.mlx_voice")
logging.basicConfig(
    level=os.getenv("VOICE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

app = FastAPI(title="Tether Apple Silicon Voice Worker")

STT_MODEL = os.getenv("MLX_STT_MODEL", "mlx-community/whisper-base.en-mlx")
MLX_TTS_MODEL = os.getenv("MLX_TTS_MODEL", "mlx-community/Kokoro-82M-bf16")

KOKORO_CACHE_DIR = Path(
    os.getenv("KOKORO_CACHE_DIR", str(Path.home() / ".cache" / "tether-kokoro"))
).expanduser()
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)

_onnx_tts: Any = None
_mlx_tts: Any = None
_tts_engine: str | None = None
_tts_lock = threading.Lock()


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str
    voice: str = "bf_emma"
    speed: float = 1.08
    response_format: str = "wav"


def _kokoro_onnx_available() -> bool:
    return importlib.util.find_spec("kokoro_onnx") is not None


def _voice_lang(voice: str) -> tuple[str, str]:
    """Return (kokoro_onnx_lang, mlx_lang_code) based on Kokoro voice prefix."""
    v = (voice or "bf_emma").strip().lower()
    if v.startswith("b"):
        return "en-gb", "b"
    return "en-us", "a"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    logger.info("Downloading %s -> %s", url, dest)
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _ensure_kokoro_onnx_files() -> tuple[Path, Path]:
    model_path = KOKORO_CACHE_DIR / KOKORO_MODEL_FILE
    voices_path = KOKORO_CACHE_DIR / KOKORO_VOICES_FILE
    if not model_path.exists():
        _download_file(f"{KOKORO_RELEASE_BASE}/{KOKORO_MODEL_FILE}", model_path)
    if not voices_path.exists():
        _download_file(f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILE}", voices_path)
    return model_path, voices_path


def get_onnx_tts():
    global _onnx_tts, _tts_engine
    if _onnx_tts is None:
        from kokoro_onnx import Kokoro

        model_path, voices_path = _ensure_kokoro_onnx_files()
        _onnx_tts = Kokoro(str(model_path), str(voices_path))
        _tts_engine = "kokoro-onnx"
    return _onnx_tts


def get_mlx_tts():
    global _mlx_tts, _tts_engine
    if _mlx_tts is None:
        from mlx_audio.tts.utils import load_model

        _mlx_tts = load_model(MLX_TTS_MODEL)
        _tts_engine = "mlx-audio"
    return _mlx_tts


def _encode_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@app.get("/health")
def health():
    engine = _tts_engine or ("kokoro-onnx" if _kokoro_onnx_available() else "mlx-audio")
    return {
        "ok": True,
        "backend": "mlx-apple-silicon",
        "stt_model": STT_MODEL,
        "tts_engine": engine,
        "tts_model": KOKORO_MODEL_FILE if engine == "kokoro-onnx" else MLX_TTS_MODEL,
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

    voice = (req.voice or "bf_emma").strip() or "bf_emma"
    onnx_lang, mlx_lang = _voice_lang(voice)

    with _tts_lock:
        # Priority 1: Fast kokoro-onnx (~150ms)
        if _kokoro_onnx_available():
            try:
                kokoro = get_onnx_tts()
                samples, sample_rate = kokoro.create(
                    text,
                    voice=voice,
                    speed=float(req.speed),
                    lang=onnx_lang,
                )
                arr = np.asarray(samples, dtype=np.float32)
                if arr.size:
                    return Response(
                        content=_encode_wav(arr, int(sample_rate)),
                        media_type="audio/wav",
                    )
            except Exception as exc:
                logger.warning("kokoro-onnx failed, falling back to mlx-audio: %s", exc)

        # Fallback: mlx-audio Kokoro on Metal GPU
        tts = get_mlx_tts()
        chunks: list[np.ndarray] = []
        sample_rate = 24000
        for result in tts.generate(
            text=text,
            voice=voice,
            speed=req.speed,
            lang_code=mlx_lang,
        ):
            audio = np.asarray(result.audio, dtype=np.float32)
            if audio.size:
                chunks.append(audio)
            if getattr(result, "sample_rate", None):
                sample_rate = int(result.sample_rate)

    if not chunks:
        raise HTTPException(status_code=500, detail="TTS produced no audio")

    full = np.concatenate(chunks)
    return Response(content=_encode_wav(full, sample_rate), media_type="audio/wav")
