"""
Minimal OpenAI-compatible Apple Silicon Voice Worker (Moonshine v2 Small / mlx-whisper STT + Chotu-TTS / kokoro-onnx / mlx-audio TTS).

Exposes OpenAI-compatible audio endpoints on :8000:
  - GET  /health
  - POST /v1/audio/transcriptions  (Moonshine v2 Small ~65ms Priority 1, mlx-whisper fallback)
  - POST /v1/audio/speech          (chotu-tts ~25ms Priority 1, kokoro-onnx ~150ms Priority 2, mlx-audio fallback)
"""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import subprocess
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

_moonshine_transcriber: Any = None
_stt_engine: str | None = None
_stt_lock = threading.Lock()

_chotu_tts: Any = None
_chotu_voice_paths: dict[str, Any] = {}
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


def _moonshine_available() -> bool:
    return importlib.util.find_spec("moonshine_voice") is not None


def _chotu_available() -> bool:
    return importlib.util.find_spec("chotu_tts") is not None


def _kokoro_onnx_available() -> bool:
    return importlib.util.find_spec("kokoro_onnx") is not None


def get_moonshine_transcriber():
    global _moonshine_transcriber, _stt_engine
    if _moonshine_transcriber is None:
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language

        model_path, model_arch = get_model_for_language("en", ModelArch.SMALL_STREAMING)
        _moonshine_transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
        _stt_engine = "moonshine-v2-small"
    return _moonshine_transcriber


def get_chotu_tts():
    global _chotu_tts, _tts_engine
    if _chotu_tts is None:
        from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path

        _chotu_tts = OnnxBackend(
            model_path=get_onnx_model_path("int8_mm"),
            vocab_path=get_vocab_path(),
        )
        _tts_engine = "chotu-tts"
    return _chotu_tts


def _decode_audio_to_16k_f32(data: bytes) -> np.ndarray:
    """Decode WAV (fast path) or any ffmpeg-supported audio container into 16kHz mono float32 PCM."""
    if data[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                if sampwidth == 2 and framerate == 16000:
                    raw = wf.readframes(wf.getnframes())
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if nchannels > 1:
                        pcm = pcm.reshape(-1, nchannels).mean(axis=1)
                    return pcm
        except Exception as exc:
            logger.debug("Direct WAV parse failed, falling back to ffmpeg: %s", exc)

    proc = subprocess.run(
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
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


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
    stt_engine = _stt_engine or (
        "moonshine-v2-small" if _moonshine_available() else "mlx-whisper"
    )
    if _tts_engine:
        tts_engine = _tts_engine
    elif _chotu_available():
        tts_engine = "chotu-tts"
    elif _kokoro_onnx_available():
        tts_engine = "kokoro-onnx"
    else:
        tts_engine = "mlx-audio"

    tts_model_name = (
        "chotu-tts-int8_mm"
        if tts_engine == "chotu-tts"
        else (KOKORO_MODEL_FILE if tts_engine == "kokoro-onnx" else MLX_TTS_MODEL)
    )
    return {
        "ok": True,
        "backend": "mlx-apple-silicon",
        "stt_engine": stt_engine,
        "stt_model": "moonshine-v2-small-streaming" if stt_engine == "moonshine-v2-small" else STT_MODEL,
        "tts_engine": tts_engine,
        "tts_model": tts_model_name,
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model: str = Form(default=STT_MODEL)):
    global _stt_engine
    data = await file.read()
    if not data:
        return {"text": ""}

    # Priority 1: Moonshine v2 Small Streaming (~65ms)
    if _moonshine_available():
        try:
            pcm = _decode_audio_to_16k_f32(data)
            if pcm.size == 0:
                return {"text": ""}
            with _stt_lock:
                transcriber = get_moonshine_transcriber()
                res = transcriber.transcribe_without_streaming(pcm, 16000)
            text = " ".join(line.text for line in res.lines).strip()
            return {"text": text}
        except Exception as exc:
            logger.warning("moonshine-voice failed, falling back to mlx-whisper: %s", exc)

    # Fallback: mlx-whisper on Metal GPU
    import mlx_whisper

    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        result = mlx_whisper.transcribe(tmp.name, path_or_hf_repo=STT_MODEL)
    if _stt_engine is None:
        _stt_engine = "mlx-whisper"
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
        # Priority 1: Ultra-fast Chotu-TTS ONNX (~25ms)
        if _chotu_available():
            try:
                from chotu_tts import get_voice_path

                chotu = get_chotu_tts()
                vp = _chotu_voice_paths.get(voice)
                if vp is None:
                    vp = get_voice_path(voice)
                    _chotu_voice_paths[voice] = vp
                audio = chotu.synthesize(text, voice=voice, voice_path=vp)
                arr = np.asarray(audio, dtype=np.float32)
                if arr.size:
                    sr = int(getattr(chotu, "sample_rate", 24000))
                    return Response(
                        content=_encode_wav(arr, sr),
                        media_type="audio/wav",
                    )
            except Exception as exc:
                logger.warning("chotu-tts failed, falling back to kokoro-onnx: %s", exc)

        # Priority 2: Fast kokoro-onnx (~150ms)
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
