# Garuda AI — Improved Transcriber

**Unified Disaster Management & Call Transcription Dispatch System**

An upgraded version of the call-transcriber project: real-time Nepali/Hindi call transcription, hands-free Auto mode, AI-generated incident briefs, a searchable archive, and a clean disaster-management dashboard. The dashboard is accessible from other devices on the same Wi-Fi/LAN, while the softphone UDP hook stays local to the host machine.

---

## What's improved in this version

| Area | Improved version |
| --- | --- |
| **Branding & UI** | Rebranded as **Garuda AI** with a light, high-contrast disaster-management portal that matches the Flash Flood Monitor dashboard style. |
| **Transcription** | Real-time local transcription with **sherpa-onnx IndicConformer** (Nepali + Hindi) and optional **Gemini cloud transcription**. |
| **Capture modes** | Added **Manual / Auto** toggle. Auto mode starts on two-sided speech or softphone events and finishes automatically after silence or call end. |
| **Incident briefs** | Structured summaries from **Gemini** (topic, summary, priority, category, dispatch, key facts, action items) with a deterministic **offline fallback**. |
| **Archive** | Searchable incident archive: topic list first, then **AI summary first** followed by the full verbatim transcript. Edit, regenerate, and download briefs. |
| **Auto mode** | Built-in conversation detector + MicroSIP/softphone hooks over UDP/WebSocket. |
| **Reliability** | Transient Gemini failures are not cached; local key storage; server binds only to localhost. |

---

## Features

- **Live call transcription** — captures both sides of the call (system audio as `sender`, microphone as `receiver`) and streams lines to the dashboard in real time.
- **Languages** — Nepali (`ne`) and Hindi (`hi`).
- **Engines**
  - **Local (offline)** — sherpa-onnx IndicConformer INT8 models, no internet required.
  - **Cloud (Gemini)** — optional `gemini-transcribe-1` backend using your configured Gemini API key.
- **Manual mode** — click **Start Monitoring**, then **Finish & Dispatch Brief** to save the transcript and generate the incident brief.
- **Auto mode** — hands-free operation:
  - starts when both sides speak within a 10-second window;
  - finishes automatically after 15 seconds of silence;
  - accepts softphone events (`call_start`, `call_end`, `incoming`, with caller ID) on UDP `127.0.0.1:8767` / WebSocket.
- **AI incident briefs** — Gemini generates:
  - incident topic, concise summary, priority (`CRITICAL` / `HIGH` / `MEDIUM` / `LOW` / `NORMAL`), category, dispatch/follow-up;
  - key facts and recommended response actions.
  - Offline deterministic fallback works without an API key or network.
  - Briefs can be edited, regenerated, and downloaded.
- **Incident Archive**
  - list of incident topics with priority and preview;
  - detailed view with **summary first, full verbatim transcript below**;
  - search, priority filter, deep links (`/portal#archive/<call-id>`);
  - automatic summary generation and caching for saved calls.

---

## Dashboard & local endpoints

| Service | Local address | Same Wi-Fi/LAN |
| --- | --- | --- |
| Dashboard | `http://127.0.0.1:8768/` | `http://<host-ip>:8768/` |
| Incident Archive | `http://127.0.0.1:8768/portal` | `http://<host-ip>:8768/portal` |
| WebSocket (live events) | `ws://127.0.0.1:8766` | `ws://<host-ip>:8766` |
| Softphone event listener (UDP) | `udp://127.0.0.1:8767` | local only |

The HTTP dashboard and WebSocket bind to `0.0.0.0` by default so you can open the dashboard from a laptop or phone on the same Wi-Fi network. To restrict access to this machine only, launch with `TRANSCRIBER_HOST=127.0.0.1 ./run.sh`.

### REST API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/status` | Worker state, language, engine, mode, capturing status, API key readiness, call count |
| `GET` | `/api/calls` | List archived incidents |
| `GET` | `/api/calls/<id>` | Incident detail + summary + verbatim transcript |
| `POST` | `/api/calls/<id>/resummarize` | Regenerate the AI brief with Gemini |
| `POST` | `/api/calls/<id>/summary` | Save manual edits to a summary |
| `GET` | `/transcripts/<filename>` | Download a transcript or summary file |

### WebSocket actions

Send JSON messages to `ws://127.0.0.1:8766`:

- `{"action":"transcribe"}` — start manual transcription
- `{"action":"finish"}` — finish and generate summary
- `{"action":"set_lang","lang":"ne"|"hi"}`
- `{"action":"set_engine","engine":"local"|"cloud"}`
- `{"action":"set_mode","mode":"manual"|"auto"}`
- `{"action":"save_summary","content":"..."}`

---

## Project structure

```text
improvedtrancriber/
├── web/index.html              # Garuda AI dashboard (Live Monitoring + Incident Archive)
├── worker_linux.py             # Linux worker: audio capture, ASR, WebSocket, REST API, auto mode
├── worker_windows.py           # Windows worker (WASAPI loopback + MicroSIP support)
├── cloud_transcriber.py        # Optional Gemini cloud transcription backend
├── summarizer.py               # Gemini structured summaries + offline fallback
├── summary_report.py           # Deterministic rule-based summary report
├── call_archive.py             # Transcript indexing, summary cache, archive record helpers
├── conversation_detector.py    # Two-sided speech detection for Auto mode
├── nepali_normalizer.py        # Devanagari transcript normalization
├── incident_classifier.py      # Emergency incident keyword/dispatch rules
├── softphone_bridge.py         # Softphone integration helpers
├── run.sh                      # Linux launcher (uses bundled .libs when present)
├── setup_models.py             # Downloads IndicConformer models from Hugging Face
├── models/                     # Recognizer models + tokens (Git LFS)
├── transcripts/                # Saved transcripts and summaries (runtime data)
├── tests/                      # Unit tests
├── chrome_extension/           # Optional browser extension dashboard
└── deploy/                     # Windows installer and MicroSIP hook scripts
```

---

## Quick start (Linux)

### 1. Requirements

- Python 3.10+
- PulseAudio or PipeWire (for system-output monitor capture)
- PortAudio / ALSA Pulse plugin (or the bundled `.libs/` used by `run.sh`)

### 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-linux.txt
```

### 3. Download the speech models

The Nepali and Hindi IndicConformer INT8 models plus `tokens.txt` are stored in `models/` (about 400 MB total). Download them with:

```bash
python setup_models.py
```

Verify they exist at:

```text
models/ne/model.int8.onnx
models/hi/model.int8.onnx
models/tokens.txt
```

### 4. Configure Gemini (optional)

Local transcription and offline summaries work without a key. For Gemini cloud transcription and AI summaries, provide a key using either:

```bash
export GEMINI_API_KEY="your-api-key"
```

or save it outside the repository:

```bash
mkdir -p ~/.config/call_transcriber
printf '%s\n' 'your-api-key' > ~/.config/call_transcriber/gemini_api_key.txt
chmod 600 ~/.config/call_transcriber/gemini_api_key.txt
```

### 5. Start the worker

```bash
./run.sh
```

`run.sh` launches `worker_linux.py` with `.venv` and, when present, the local runtime libraries under `.libs/`. If PortAudio and PulseAudio tools are installed system-wide, you can also run:

```bash
.venv/bin/python worker_linux.py
```

Open the dashboard at **http://127.0.0.1:8768/**.

To open it from another device on the same Wi-Fi, find this machine's LAN IP (for example `hostname -I`) and visit `http://<host-ip>:8768/` (e.g. `http://192.168.1.81:8768/`). Allow port `8768` and `8766` through the host firewall if one is enabled.

---

## Windows deployment

The Windows worker (`worker_windows.py`) captures WASAPI loopback audio and supports MicroSIP call events via `deploy/softphone_hook.py`.

1. Copy/extract the project including `models/` (~400 MB).
2. Run PowerShell as Administrator:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\deploy\install_windows.ps1
   ```
3. The installer creates `C:\CallTranscriber`, installs dependencies, and adds an auto-start launcher.
4. Configure MicroSIP call start/end hooks as described in `deploy/README_WINDOWS.txt`.
5. Transcripts are saved under `Desktop\CallTranscripts`.

The Chrome extension in `chrome_extension/` can also connect to the worker dashboard at `ws://127.0.0.1:8766`.

---

## Using the dashboard

### Live Monitoring

1. Choose **Language** (Nepali / Hindi) and **Engine** (Local or Cloud).
2. **Manual mode** (default):
   - click **Start Monitoring** when a call begins;
   - click **Finish & Dispatch Brief** when it ends.
3. **Auto mode**:
   - toggle the switch in the header to **AUTO**;
   - the worker arms automatically and starts when both sides speak, or when a softphone `call_start` event arrives;
   - on silence or `call_end`, it saves the transcript and generates the incident brief automatically.
4. After finishing, the **Incident Brief** panel opens with the generated summary, priority, topic, and download links.

Clicking **Garuda AI** in the header always returns to the Live Monitoring homepage.

### Incident Archive

- Open the **Incident Archive** tab or visit `/portal`.
- Use the search box and priority filter to narrow the list.
- Click an incident topic to view:
  1. **Incident Summary Brief** (summary, key facts, recommended actions, dispatch/follow-up);
  2. **Full Verbatim Transcript** below.
- Actions: **Regenerate AI Brief**, **Edit summary**, **Download summary**, **Download transcript**.

---

## Summarization details

- **Primary backend:** Gemini `generateContent` using a structured prompt; default model chain starts with `gemini-3.5-flash-lite`, with graceful fallback to other available Flash models.
- **Offline fallback:** deterministic keyword scoring + entity extraction (`summary_report.py`) with no LLM and no network calls. Your transcript wording is never rewritten.
- Summaries are cached as structured JSON under `transcripts/summaries/` and as readable `Call_<id>_summary.txt` files.
- If Gemini is temporarily unavailable, the offline fallback is returned but **not cached**, so the next open retries automatically.

---

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Current test coverage includes conversation detection (Auto mode start/end rules) and softphone hook caller-ID forwarding.

---

## Privacy & security notes

- The HTTP dashboard (`8768`) and WebSocket (`8766`) bind to all interfaces so devices on the same Wi-Fi/LAN can connect. The UDP softphone hook (`8767`) remains bound to `127.0.0.1` only. Use only on a trusted network — the dashboard has no login screen. To restrict to local-only access, start with `TRANSCRIBER_HOST=127.0.0.1 ./run.sh`.
- Your Gemini API key is stored outside the repository (`~/.config/call_transcriber/gemini_api_key.txt` or `%LOCALAPPDATA%\CallTranscriber\gemini_api_key.txt`) and file permissions are set to `600` where supported.
- In Local mode, transcription runs entirely offline. Audio is sent to Gemini only when Cloud transcription or Gemini summarization is used.
- `transcripts/`, `.venv/`, `.libs/`, and `worker.log` are excluded from version control. Model files are tracked with Git LFS.
