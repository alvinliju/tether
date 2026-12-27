"""
Minimal OpenAI-compatible Apple Silicon MLX Voice Server (STT + Kokoro-82M TTS).
Exposes the exact same endpoints as Speaches on :8000:
  - GET  /health
  - POST /v1/audio/transcriptions  (mlx-whisper on Metal GPU)
  - POST /v1/audio/speech          (mlx-audio Kokoro-82M on Metal GPU)
"""

from __future__ import annotations

import io
import os
import tempfile
import wave
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI(title="Tether Apple Silicon MLX Voice Worker")

STT_MODEL = os.getenv("MLX_STT_MODEL", "mlx-community/whisper-base.en-mlx")
TTS_MODEL = os.getenv("MLX_TTS_MODEL", "mlx-community/Kokoro-82M-bf16")

_tts_model: Any = None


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


@app.get("/health")
def health():
    return {"ok": True, "backend": "mlx-apple-silicon", "stt_model": STT_MODEL, "tts_model": TTS_MODEL}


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
