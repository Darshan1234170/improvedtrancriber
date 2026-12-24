#!/usr/bin/env python3
"""Windows WhatsApp call transcriber with a local dashboard.

Dashboard: http://127.0.0.1:8768
WebSocket: ws://127.0.0.1:8766

Click "Transcribe" to start capturing both sides of the call and "Finish" to
save the plain-text transcript to the transcripts folder.

WASAPI loopback (default playback / remote caller) -> sender
Default microphone (your voice) -> receiver
"""

import argparse
import asyncio
import errno
import importlib
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
import json
import math
import os
import socket
import sys
import threading
from collections import deque
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly
from websockets.exceptions import ConnectionClosed
from websockets.legacy.server import serve

import call_archive
import cloud_transcriber
import summarizer
from conversation_detector import ConversationDetector
from nepali_normalizer import clean_transcript

pwa: Any = None
try:
    pwa = importlib.import_module("pyaudiowpatch")
except ImportError:
    pwa = None

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"
MODELS_DIR = BASE_DIR / "models"
NE_MODEL = MODELS_DIR / "ne" / "model.int8.onnx"
HI_MODEL = MODELS_DIR / "hi" / "model.int8.onnx"
TOKENS_FILE = MODELS_DIR / "tokens.txt"

# Listen on all interfaces by default so the dashboard can be opened from
# another device on the same Wi-Fi/LAN. Set TRANSCRIBER_HOST=127.0.0.1 to
# restrict access to this machine only.
WS_HOST = os.environ.get("TRANSCRIBER_HOST", "0.0.0.0")
WS_PORT = 8766
HTTP_PORT = 8768

recognizers = {}
rec_lock = threading.Lock()
active_lang = "ne"
engine = "local"
cloud_executor = ThreadPoolExecutor(max_workers=4)
pending_futures: set = set()
pending_lock = threading.Lock()

is_transcribing = False
mode = "manual"  # "manual" | "auto"
current_caller_id = "Manual / Local"
auto_detector = ConversationDetector(start_window_seconds=10.0, silence_seconds=15.0)
stop_event = threading.Event()
call_started_at = None
transcript_lines: list[str] = []
transcript_lock = threading.Lock()
summary_path: Path | None = None
clients: set = set()
ws_loop: asyncio.AbstractEventLoop | None = None


def init_recognizers():
    for path, label in [(NE_MODEL, "Nepali model"), (HI_MODEL, "Hindi model"), (TOKENS_FILE, "tokens.txt")]:
        if not path.exists():
            print(f"ERROR: {label} not found at {path}. Run `python setup_models.py` first.", file=sys.stderr)
            raise SystemExit(1)

    print("Loading sherpa-onnx IndicConformer INT8 models (Nepali + Hindi)...")
    with rec_lock:
        recognizers["ne"] = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(NE_MODEL),
            tokens=str(TOKENS_FILE),
            num_threads=2,
            decoding_method="greedy_search",
        )
        recognizers["hi"] = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(HI_MODEL),
            tokens=str(TOKENS_FILE),
            num_threads=2,
            decoding_method="greedy_search",
        )
    print("Models loaded successfully.")


def broadcast(payload: dict):
    if not ws_loop or not clients:
        return
    msg = json.dumps(payload, ensure_ascii=False)
    for ws in list(clients):
        try:
            asyncio.run_coroutine_threadsafe(ws.send(msg), ws_loop)
        except Exception:
            pass


def broadcast_mode():
    broadcast({
        "type": "mode",
        "mode": mode,
        "capturing": is_transcribing,
        "caller_id": current_caller_id,
    })


def start_transcribe():
    global is_transcribing, call_started_at, summary_path
    if is_transcribing:
        return
    if mode == "auto":
        auto_detector.session_started()
    call_started_at = datetime.now()
    summary_path = None
    with transcript_lock:
        transcript_lines.clear()
    is_transcribing = True
    broadcast({"type": "call_state", "state": "TRANSCRIBING", "lang": active_lang})
    broadcast_mode()
    print(f"[Call] Recording started ({mode} mode, caller: {current_caller_id})")


def auto_end_call():
    """Finish a call detected by auto mode or a softphone hook."""
    if mode == "auto" and is_transcribing:
        finish_transcribe()


def save_summary(content: str):
    global summary_path
    if not isinstance(content, str):
        return
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    if summary_path is None:
        stamp = (call_started_at or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
        summary_path = TRANSCRIPTS_DIR / f"Call_{stamp}_summary.txt"
    with open(summary_path, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write(content)
    print(f"Summary saved: {summary_path}")
    broadcast({"type": "summary_saved", "filename": summary_path.name, "path": str(summary_path)})


def finish_transcribe():
    global is_transcribing, summary_path
    if not is_transcribing:
        return
    is_transcribing = False
    auto_detector.session_ended()
    with pending_lock:
        pending = list(pending_futures)
    if pending:
        futures_wait(pending, timeout=30)
    with transcript_lock:
        lines = list(transcript_lines)
    content = "\n".join(lines) + "\n" if lines else ""
    filename = ""
    call_id = ""
    path_str = ""
    summary = ""
    summary_filename = ""
    summary_file_path = ""
    topic = ""
    priority = ""
    summary_source = ""
    if lines:
        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = (call_started_at or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"Call_{stamp}.txt"
        target = TRANSCRIPTS_DIR / filename
        with open(target, "w", encoding="utf-8-sig", newline="\n") as f:
            f.write(content)
        path_str = str(target)
        print(f"Transcript saved: {path_str}")

        call_id = call_archive.transcript_id(filename)
        summary_obj = summarizer.summarize_call(lines, started_at=call_started_at, caller_id=current_caller_id)
        call_archive.save_call_summary(call_id, filename, lines, summary_obj, call_started_at, current_caller_id)
        summary_file_path_obj = call_archive.summary_txt_path(call_id)
        summary_filename = summary_file_path_obj.name
        summary_file_path = str(summary_file_path_obj)
        summary = summarizer.format_summary_text(summary_obj, call_started_at)
        summary_path = summary_file_path_obj
        topic = summary_obj.get("topic", "Untitled Call")
        priority = summary_obj.get("priority", "NORMAL")
        summary_source = summary_obj.get("source", "offline")
        print(f"Summary saved: {summary_file_path} [{priority}] {topic}")
    broadcast({
        "type": "saved",
        "filename": filename,
        "path": path_str,
        "content": content,
        "summary": summary,
        "summary_filename": summary_filename,
        "summary_path": summary_file_path,
        "call_id": call_id if lines else "",
        "topic": topic,
        "priority": priority,
        "summary_source": summary_source,
    })
    broadcast({"type": "call_state", "state": "IDLE", "lang": active_lang})
    broadcast_mode()


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == 16000 or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    divisor = math.gcd(orig_sr, 16000)
    return resample_poly(
        audio,
        up=16000 // divisor,
        down=orig_sr // divisor,
        padtype="line",
    ).astype(np.float32, copy=False)


def normalize_audio(audio_16k: np.ndarray) -> np.ndarray:
    audio_16k = audio_16k - float(np.mean(audio_16k))
    peak = float(np.max(np.abs(audio_16k)))
    if peak > 0.015:
        gain = min(3.0, 0.55 / peak)
        if gain > 1.0:
            audio_16k = audio_16k * gain
    return np.pad(audio_16k, (0, 2400), mode="constant")


def decode_audio(audio_16k: np.ndarray) -> tuple[str, str]:
    if len(audio_16k) < 4000:
        return "", active_lang
    audio_norm = normalize_audio(audio_16k)
    with rec_lock:
        lang = active_lang
        rec = recognizers[lang]
        stream = rec.create_stream()
        stream.accept_waveform(16000, audio_norm)
        rec.decode_stream(stream)
        text = clean_transcript(stream.result.text)
        stripped = text.strip()
        if not stripped or (len(stripped) == 1 and len(audio_16k) < 9600):
            return "", lang
        return text, lang


def finalize_utterance(text: str, lang: str, speaker: str):
    if not text:
        return
    ts = datetime.now().strftime("%H:%M:%S")
    with transcript_lock:
        transcript_lines.append(f"[{ts}] {speaker}: {text}")
    broadcast({
        "type": "final",
        "speaker": speaker,
        "lang": lang,
        "time": ts,
        "text": text,
    })


def _release_future(fut):
    with pending_lock:
        pending_futures.discard(fut)


def commit_cloud(buf: np.ndarray, speaker: str, lang: str):
    try:
        text = cloud_transcriber.transcribe_audio(buf, lang)
    except Exception as exc:
        print(f"[Cloud] Transcription failed: {exc}", file=sys.stderr)
        broadcast({"type": "error", "message": str(exc)})
        return
    finalize_utterance(text, "cloud", speaker)


def audio_capture_loop():
    if pwa is None:
        print("[Windows] Missing dependency: install with `python -m pip install pyaudiowpatch`.", file=sys.stderr)
        return

    SR = 16000
    SILENCE_COMMIT_SAMPLES = int(SR * 1.2)
    PARTIAL_STEP_SAMPLES = int(SR * 0.9)
    MAX_UTTERANCE_SAMPLES = int(SR * 20.0)

    pa = pwa.PyAudio()
    try:
        wasapi_info = pa.get_host_api_info_by_type(pwa.paWASAPI)
        default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        loopback_dev = None
        if not default_speakers.get("isLoopbackDevice", False):
            for loopback in pa.get_loopback_device_info_generator():
                if default_speakers["name"] in loopback["name"]:
                    loopback_dev = loopback
                    break
        else:
            loopback_dev = default_speakers
        mic_dev = pa.get_device_info_by_index(wasapi_info["defaultInputDevice"])
    except Exception as e:
        print(f"[Windows] WASAPI device discovery error: {e}", file=sys.stderr)
        pa.terminate()
        return

    def run_stream_worker(dev_info: dict, speaker: str):
        dev_sr = int(dev_info["defaultSampleRate"])
        dev_ch = max(1, int(dev_info["maxInputChannels"]))
        frames_per_buf = max(1024, int(dev_sr * 0.064))

        preroll = deque(maxlen=6)
        speech_buf = np.zeros(0, dtype=np.float32)
        silence_samples = 0
        last_partial_samples = 0
        last_text = ""
        noise_floor = 0.003

        def commit_buffer(buf: np.ndarray):
            if engine == "cloud":
                if not cloud_transcriber.has_api_key():
                    broadcast({"type": "error", "message": "Gemini API key is not configured."})
                    return
                lang = active_lang
                broadcast({"type": "cloud_pending", "speaker": speaker})
                fut = cloud_executor.submit(commit_cloud, buf, speaker, lang)
                with pending_lock:
                    pending_futures.add(fut)
                fut.add_done_callback(_release_future)
                return
            text, lang = decode_audio(buf)
            finalize_utterance(text, lang, speaker)

        try:
            stream = pa.open(
                format=pwa.paFloat32,
                channels=dev_ch,
                rate=dev_sr,
                input=True,
                input_device_index=dev_info["index"],
                frames_per_buffer=frames_per_buf,
            )
        except Exception as e:
            print(f"[Windows] Failed to open {speaker} ({dev_info.get('name')}): {e}", file=sys.stderr)
            return

        print(f"[Windows] {speaker} stream active: {dev_info.get('name')} @ {dev_sr}Hz ({dev_ch}ch)")
        try:
            while not stop_event.is_set():
                raw = stream.read(frames_per_buf, exception_on_overflow=False)
                samples = np.frombuffer(raw, dtype=np.float32)
                if dev_ch > 1:
                    samples = samples.reshape(-1, dev_ch).mean(axis=1)
                chunk_16k = resample_to_16k(samples, dev_sr)
                if len(chunk_16k) == 0:
                    continue

                rms_val = float(np.sqrt(np.mean(chunk_16k ** 2)))
                thresh = max(0.0065, noise_floor * 2.2)

                if mode == "auto":
                    side = "CALLER" if speaker == "sender" else "OPERATOR"
                    action = auto_detector.observe(side, rms_val >= thresh, is_transcribing)
                    if action == "start":
                        print(f"[Auto] Two-sided speech detected; starting transcription (caller: {current_caller_id})")
                        start_transcribe()
                    elif action == "end":
                        print("[Auto] Call silence detected; finishing and summarizing")
                        finish_transcribe()

                if not is_transcribing:
                    speech_buf = np.zeros(0, dtype=np.float32)
                    silence_samples = 0
                    last_partial_samples = 0
                    last_text = ""
                    if rms_val < thresh:
                        noise_floor = 0.92 * noise_floor + 0.08 * min(rms_val, 0.01)
                    preroll.clear()
                    continue

                if rms_val >= thresh:
                    if len(speech_buf) == 0 and preroll:
                        speech_buf = np.concatenate(list(preroll) + [chunk_16k])
                        preroll.clear()
                    else:
                        speech_buf = np.concatenate((speech_buf, chunk_16k))
                    silence_samples = 0
                elif len(speech_buf) > 0:
                    speech_buf = np.concatenate((speech_buf, chunk_16k))
                    silence_samples += len(chunk_16k)
                else:
                    noise_floor = 0.92 * noise_floor + 0.08 * min(rms_val, 0.01)
                    preroll.append(chunk_16k.copy())

                if len(speech_buf) == 0:
                    continue

                if len(speech_buf) - last_partial_samples >= PARTIAL_STEP_SAMPLES and len(speech_buf) >= int(SR * 0.5):
                    last_partial_samples = len(speech_buf)
                    if engine == "local":
                        text, lang = decode_audio(speech_buf)
                        if text and text != last_text:
                            last_text = text
                            broadcast({
                                "type": "interim",
                                "speaker": speaker,
                                "lang": lang,
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "text": text,
                            })

                if silence_samples >= SILENCE_COMMIT_SAMPLES or len(speech_buf) >= MAX_UTTERANCE_SAMPLES:
                    to_decode = speech_buf
                    speech_buf = np.zeros(0, dtype=np.float32)
                    silence_samples = 0
                    last_partial_samples = 0
                    last_text = ""
                    commit_buffer(to_decode)
        finally:
            stream.stop_stream()
            stream.close()

    threads = []
    if loopback_dev is not None:
        t_sender = threading.Thread(target=run_stream_worker, args=(loopback_dev, "sender"), daemon=True)
        t_sender.start()
        threads.append(t_sender)
    if mic_dev is not None:
        t_receiver = threading.Thread(target=run_stream_worker, args=(mic_dev, "receiver"), daemon=True)
        t_receiver.start()
        threads.append(t_receiver)
    for t in threads:
        t.join()
    pa.terminate()


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 1_000_000:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            self._send_json({
                "online": True,
                "state": "TRANSCRIBING" if is_transcribing else "IDLE",
                "lang": active_lang,
                "engine": engine,
                "api_key_ready": cloud_transcriber.has_api_key(),
                "mode": mode,
                "capturing": is_transcribing,
                "caller_id": current_caller_id,
                "call_count": len(call_archive.discover_transcripts()),
                "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            return
        if path == "/api/calls":
            try:
                self._send_json({"calls": call_archive.list_calls()})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        if path.startswith("/api/calls/"):
            call_id = unquote(path[len("/api/calls/"):]).strip("/")
            if not call_id or "/" in call_id or "\\" in call_id:
                self._send_json({"error": "Invalid call id"}, status=400)
                return
            try:
                self._send_json(call_archive.get_call(call_id))
            except FileNotFoundError:
                self._send_json({"error": "Call not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        if path == "/portal":
            self.path = "/index.html"
            super().do_GET()
            return
        prefix = "/transcripts/"
        if path.startswith(prefix):
            name = unquote(path[len(prefix):])
            if not name or "/" in name or "\\" in name or ".." in name:
                self.send_error(403)
                return
            target = TRANSCRIPTS_DIR / name
            if not target.is_file() or target.parent.resolve() != TRANSCRIPTS_DIR.resolve():
                self.send_error(404)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/calls/") and path.endswith("/resummarize"):
            call_id = unquote(path[len("/api/calls/"):-len("/resummarize")]).strip("/")
            try:
                self._send_json(call_archive.get_call(call_id, force_resummarize=True))
            except FileNotFoundError:
                self._send_json({"error": "Call not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        if path.startswith("/api/calls/") and path.endswith("/summary"):
            call_id = unquote(path[len("/api/calls/"):-len("/summary")]).strip("/")
            try:
                data = self._json_body()
                target = call_archive.save_edited_summary(call_id, str(data.get("content", "")))
                self._send_json({"saved": True, "filename": target.name})
            except FileNotFoundError:
                self._send_json({"error": "Call not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        self.send_error(404)

    def log_message(self, format, *args):
        pass


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def local_network_ip() -> str:
    """Best-effort detection of this machine's LAN IP (no packets are sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return ""


def start_dashboard_server():
    server = DashboardServer((WS_HOST, HTTP_PORT), DashboardHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Dashboard running at http://{WS_HOST}:{HTTP_PORT}")
    if WS_HOST in ("0.0.0.0", "::"):
        print(f"  Local:   http://127.0.0.1:{HTTP_PORT}")
        lan_ip = local_network_ip()
        if lan_ip:
            print(f"  Network: http://{lan_ip}:{HTTP_PORT}")


def handle_softphone_event(event: str, caller_id: str = ""):
    """Process call_start / call_end hooks from a softphone (UDP or WebSocket)."""
    global current_caller_id
    event = str(event or "").strip().lower()
    if caller_id:
        current_caller_id = str(caller_id).strip()[:80]
    if event not in ("incoming", "call_start", "call_end"):
        return
    if mode != "auto":
        print(f"[Hook] Ignored '{event}' (auto mode is off)")
        return
    print(f"[Hook] {event} (caller: {current_caller_id})")
    if event == "call_start":
        start_transcribe()
    elif event == "call_end":
        auto_end_call()


def softphone_event_worker():
    """Listen for deploy/softphone_hook.py UDP packets on 127.0.0.1:8767."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", 8767))
    except OSError as exc:
        print(f"[Hook] UDP listener unavailable: {exc}", file=sys.stderr)
        sock.close()
        return
    sock.settimeout(0.5)
    print("[Hook] Softphone event listener on udp://127.0.0.1:8767")
    try:
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                payload = json.loads(data.decode("utf-8"))
                if isinstance(payload, dict):
                    handle_softphone_event(payload.get("event", ""), payload.get("caller_id", ""))
            except (ValueError, UnicodeDecodeError):
                continue
    finally:
        sock.close()


async def ws_handler(websocket, path=None):
    global active_lang, engine, mode, current_caller_id
    clients.add(websocket)
    try:
        await websocket.send(json.dumps({
            "type": "call_state",
            "state": "TRANSCRIBING" if is_transcribing else "IDLE",
            "lang": active_lang,
        }))
        await websocket.send(json.dumps({
            "type": "engine",
            "engine": engine,
            "api_key_ready": cloud_transcriber.has_api_key(),
        }))
        await websocket.send(json.dumps({
            "type": "mode",
            "mode": mode,
            "capturing": is_transcribing,
            "caller_id": current_caller_id,
        }))
        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                if "event" in data:
                    handle_softphone_event(data.get("event", ""), data.get("caller_id", ""))
                    continue
                action = data.get("action")
                if action == "set_lang" and data.get("lang") in recognizers:
                    active_lang = data["lang"]
                elif action == "set_engine":
                    engine = "cloud" if data.get("engine") == "cloud" else "local"
                    broadcast({"type": "engine", "engine": engine, "api_key_ready": cloud_transcriber.has_api_key()})
                    if engine == "cloud" and not cloud_transcriber.has_api_key():
                        broadcast({"type": "error", "message": "Gemini API key is not configured."})
                elif action == "set_mode":
                    new_mode = "auto" if data.get("mode") == "auto" else "manual"
                    if new_mode != mode:
                        mode = new_mode
                        auto_detector.session_ended()
                        print(f"[Mode] Switched to {mode.upper()} transcription")
                        broadcast_mode()
                elif action == "transcribe":
                    start_transcribe()
                elif action == "finish":
                    finish_transcribe()
                elif action == "call_start" and mode == "auto":
                    start_transcribe()
                elif action == "call_end" and mode == "auto":
                    auto_end_call()
                elif action == "save_summary":
                    save_summary(data.get("content", ""))
        except ConnectionClosed:
            pass
    finally:
        clients.discard(websocket)


async def run_server():
    global ws_loop
    ws_loop = asyncio.get_running_loop()
    start_dashboard_server()
    capture_threads = [
        threading.Thread(target=audio_capture_loop, daemon=True),
        threading.Thread(target=softphone_event_worker, daemon=True),
    ]
    for thread in capture_threads:
        thread.start()
    async with serve(ws_handler, WS_HOST, WS_PORT):
        print(f"WebSocket running on ws://{WS_HOST}:{WS_PORT}")
        try:
            await asyncio.Future()
        finally:
            stop_event.set()
            for thread in capture_threads:
                thread.join(timeout=2.0)


def main():
    parser = argparse.ArgumentParser(description="Windows WhatsApp Call Transcriber")
    args = parser.parse_args()
    init_recognizers()
    try:
        asyncio.run(run_server())
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(f"ERROR: Port {WS_PORT} or {HTTP_PORT} is already in use.", file=sys.stderr)
            raise SystemExit(1)
        raise


if __name__ == "__main__":
    main()
