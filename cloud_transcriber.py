"""Gemini Transcribe 1 cloud backend (optional, opt-in via dashboard).

API key is read from GEMINI_API_KEY or from a local file outside the repo:
  Windows: %LOCALAPPDATA%\\CallTranscriber\\gemini_api_key.txt
  Linux:   ~/.config/call_transcriber/gemini_api_key.txt
"""

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "gemini-transcribe-1"
API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
LANGUAGE_CODES = {"ne": "ne-NP", "hi": "hi-IN"}


def key_file_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "CallTranscriber" / "gemini_api_key.txt"
    return Path.home() / ".config" / "call_transcriber" / "gemini_api_key.txt"


def get_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    path = key_file_path()
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return ""


def save_api_key(key: str) -> Path:
    path = key_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key.strip() + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def has_api_key() -> bool:
    return bool(get_api_key())


def pcm16_base64(audio_float32) -> str:
    import numpy as np

    samples = np.clip(np.asarray(audio_float32, dtype=np.float32), -1.0, 1.0)
    pcm = (samples * 32767.0).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def extract_text(payload: dict) -> str:
    if payload.get("output_text"):
        return str(payload["output_text"]).strip()
    for out in payload.get("outputs", []) or []:
        if isinstance(out, dict) and out.get("type") == "text" and out.get("text"):
            return str(out["text"]).strip()
    for step in payload.get("steps", []) or []:
        for item in (step.get("content") or []) if isinstance(step, dict) else []:
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                return str(item["text"]).strip()
    return ""


def transcribe_audio(audio_float32, lang: str = "ne", timeout: int = 60) -> str:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("Gemini API key is not configured.")

    body = {
        "model": MODEL,
        "input": [{
            "type": "audio",
            "data": pcm16_base64(audio_float32),
            "mime_type": "audio/l16;rate=16000",
        }],
        "generation_config": {
            "transcription_config": {
                "language_codes": [LANGUAGE_CODES.get(lang, "ne-NP")],
                "mode": "verbatim",
            }
        },
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Api-Revision": API_REVISION,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Gemini API error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Gemini API connection failed: {exc.reason}") from exc

    return extract_text(payload)
