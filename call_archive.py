"""Archive indexing and structured summaries for saved call transcripts.

Reads both current worker transcripts (Call_<stamp>.txt) and legacy control-room
exports (Call_<stamp>_Auto-detected.txt). Caches structured Gemini/offline
summaries as JSON beside the transcripts, plus a readable *_summary.txt file.
"""

import json
import re
import threading
from datetime import datetime
from pathlib import Path

from summarizer import format_summary_text, get_api_key, summarize_call, summarize_offline

BASE_DIR = Path(__file__).resolve().parent
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"
SUMMARIES_DIR = TRANSCRIPTS_DIR / "summaries"

LINE_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s+(sender|receiver|caller|operator):\s*(.+)$", re.I)
HEADER_RE = re.compile(r"^(Date/Time|Caller ID|Incident|Dispatch)\s*:\s*(.+)$")
SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]")
_summarize_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(call_id: str) -> threading.Lock:
    with _locks_guard:
        if call_id not in _summarize_locks:
            _summarize_locks[call_id] = threading.Lock()
        return _summarize_locks[call_id]


def sanitize_id(raw: str) -> str:
    return SAFE_ID_RE.sub("", str(raw or ""))[:120]


def parse_transcript(path: Path) -> dict:
    """Return metadata and normalized dialogue entries from a transcript file."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    entries: list[dict] = []
    meta = {"caller_id": "Unknown", "incident": "", "dispatch": "", "date_time": ""}
    for raw in text.splitlines():
        stripped = raw.strip()
        m = LINE_RE.match(stripped)
        if m:
            speaker = m.group(2).lower()
            speaker = "sender" if speaker in ("sender", "caller") else "receiver"
            entries.append({"time": m.group(1), "speaker": speaker, "text": m.group(3).strip()})
            continue
        h = HEADER_RE.match(stripped)
        if h:
            key, val = h.group(1).lower(), h.group(2).strip()
            if key == "caller id":
                meta["caller_id"] = val
            elif key == "incident":
                meta["incident"] = val
            elif key == "dispatch":
                meta["dispatch"] = val
            elif key == "date/time":
                meta["date_time"] = val

    lines = [f"[{e['time']}] {e['speaker']}: {e['text']}" for e in entries]
    started_at = None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d_%H-%M-%S"):
        try:
            started_at = datetime.strptime(meta["date_time"], fmt)
            break
        except (ValueError, TypeError):
            continue
    if started_at is None:
        stamp = transcript_id(path.name)
        try:
            started_at = datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S")
        except ValueError:
            try:
                started_at = datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S_Auto-detected")
            except ValueError:
                started_at = datetime.fromtimestamp(path.stat().st_mtime)
    meta["started_at"] = started_at

    duration = ""
    if len(entries) >= 2:
        try:
            t1 = datetime.strptime(entries[0]["time"], "%H:%M:%S")
            t2 = datetime.strptime(entries[-1]["time"], "%H:%M:%S")
            secs = abs(int((t2 - t1).total_seconds()))
            duration = f"{secs}s"
        except ValueError:
            pass
    meta["duration"] = duration
    return {"meta": meta, "entries": entries, "lines": lines}


def transcript_id(filename: str) -> str:
    stem = Path(filename).stem
    if stem.startswith("Call_"):
        stem = stem[5:]
    return sanitize_id(stem)


def transcript_path(call_id: str) -> Path | None:
    safe = sanitize_id(call_id)
    if not safe:
        return None
    for candidate in (
        TRANSCRIPTS_DIR / f"Call_{safe}.txt",
        TRANSCRIPTS_DIR / f"{safe}.txt",
    ):
        if candidate.is_file() and candidate.parent.resolve() == TRANSCRIPTS_DIR.resolve():
            return candidate
    return None


def summary_json_path(call_id: str) -> Path:
    return SUMMARIES_DIR / f"{sanitize_id(call_id)}.json"


def summary_txt_path(call_id: str) -> Path:
    return TRANSCRIPTS_DIR / f"Call_{sanitize_id(call_id)}_summary.txt"


def discover_transcripts() -> list[Path]:
    if not TRANSCRIPTS_DIR.is_dir():
        return []
    return sorted(
        (
            p for p in TRANSCRIPTS_DIR.glob("*.txt")
            if not p.name.endswith("_summary.txt") and p.is_file()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def load_cached_summary(call_id: str) -> dict | None:
    path = summary_json_path(call_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _build_record(call_id: str, summary: dict, parsed: dict) -> dict:
    meta = parsed["meta"]
    started_at = meta["started_at"]
    return {
        "call_id": call_id,
        "transcript_filename": Path(parsed.get("filename", f"Call_{call_id}.txt")).name,
        "summary_filename": summary_txt_path(call_id).name,
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S") if started_at else "",
        "caller_id": meta["caller_id"],
        "duration": meta["duration"],
        "line_count": len(parsed["entries"]),
        "summary": summary,
    }


def write_summary(call_id: str, summary: dict, parsed: dict) -> dict:
    """Persist structured JSON plus a plain-text summary file."""
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    record = _build_record(call_id, summary, parsed)
    summary_json_path(call_id).write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    started_at = parsed["meta"]["started_at"]
    summary_txt_path(call_id).write_text(
        format_summary_text(summary, started_at, parsed["meta"]["caller_id"]), encoding="utf-8-sig"
    )
    return record


def save_call_summary(
    call_id: str,
    filename: str,
    lines: list[str],
    summary: dict,
    started_at: datetime | None = None,
    caller_id: str = "Unknown",
) -> dict:
    """Persist a freshly generated summary for a just-saved transcript."""
    entries = []
    for raw in lines:
        m = LINE_RE.match(raw.strip())
        if m:
            entries.append({
                "time": m.group(1),
                "speaker": "sender" if m.group(2).lower() in ("sender", "caller") else "receiver",
                "text": m.group(3).strip(),
            })
    duration = ""
    if len(entries) >= 2:
        try:
            t1 = datetime.strptime(entries[0]["time"], "%H:%M:%S")
            t2 = datetime.strptime(entries[-1]["time"], "%H:%M:%S")
            duration = f"{abs(int((t2 - t1).total_seconds()))}s"
        except ValueError:
            pass
    parsed = {
        "filename": filename,
        "entries": entries,
        "lines": lines,
        "meta": {
            "caller_id": caller_id or "Unknown",
            "incident": "",
            "dispatch": "",
            "date_time": started_at.strftime("%Y-%m-%d %H:%M:%S") if started_at else "",
            "started_at": started_at,
            "duration": duration,
        },
    }
    if summary.get("source") == "offline" and get_api_key():
        summary_txt_path(call_id).write_text(
            format_summary_text(summary, started_at, caller_id), encoding="utf-8-sig"
        )
        return _build_record(call_id, summary, parsed)
    return write_summary(call_id, summary, parsed)


def ensure_summary(call_id: str, parsed: dict | None = None, force: bool = False) -> dict:
    """Get cached summary or generate (Gemini + offline fallback) and cache it."""
    cached = None if force else load_cached_summary(call_id)
    if cached and cached.get("summary"):
        return cached
    with _lock_for(call_id):
        if not force:
            cached = load_cached_summary(call_id)
            if cached and cached.get("summary"):
                return cached
        if parsed is None:
            path = transcript_path(call_id)
            if path is None:
                raise FileNotFoundError(call_id)
            parsed = parse_transcript(path)
            parsed["filename"] = path.name
        topic_hint = parsed["meta"]["incident"]
        summary = summarize_call(
            parsed["lines"],
            started_at=parsed["meta"]["started_at"],
            caller_id=parsed["meta"]["caller_id"],
            topic_hint=topic_hint,
        )
        # Do not cache a rule-based fallback caused by a transient Gemini outage,
        # so the next open can retry the AI summarizer automatically.
        if summary.get("source") == "offline" and get_api_key():
            return _build_record(call_id, summary, parsed)
        return write_summary(call_id, summary, parsed)


def record_from_cache(call_id: str, path: Path, parsed: dict, cached: dict | None) -> dict:
    meta = parsed["meta"]
    started_at = meta["started_at"]
    summary = (cached or {}).get("summary") or {}
    if not summary:
        preview = summarize_offline(
            parsed["lines"], started_at=started_at, caller_id=meta["caller_id"]
        )
        summary = preview
        ready = False
    else:
        ready = True
    return {
        "id": call_id,
        "topic": summary.get("topic") or "Untitled Call",
        "summary": summary.get("summary") or "",
        "priority": summary.get("priority") or "NORMAL",
        "category": summary.get("category") or "General Inquiry",
        "dispatch": summary.get("dispatch") or "Review transcript",
        "key_facts": summary.get("key_facts") or {},
        "action_items": summary.get("action_items") or [],
        "summary_source": summary.get("source") or "offline",
        "summary_ready": ready,
        "caller_id": (cached or {}).get("caller_id") or meta["caller_id"],
        "started_at": (cached or {}).get("started_at") or (
            started_at.strftime("%Y-%m-%d %H:%M:%S") if started_at else ""
        ),
        "duration": (cached or {}).get("duration") or meta["duration"],
        "line_count": len(parsed["entries"]),
        "transcript_filename": path.name,
        "summary_filename": summary_txt_path(call_id).name,
    }


def list_calls() -> list[dict]:
    calls = []
    for path in discover_transcripts():
        call_id = transcript_id(path.name)
        if not call_id:
            continue
        parsed = parse_transcript(path)
        parsed["filename"] = path.name
        cached = load_cached_summary(call_id)
        calls.append(record_from_cache(call_id, path, parsed, cached))
    return calls


def get_call(call_id: str, force_resummarize: bool = False) -> dict:
    safe = sanitize_id(call_id)
    path = transcript_path(safe)
    if path is None:
        raise FileNotFoundError(call_id)
    parsed = parse_transcript(path)
    parsed["filename"] = path.name
    record = ensure_summary(safe, parsed=parsed, force=force_resummarize)
    result = record_from_cache(safe, path, parsed, record)
    result["entries"] = parsed["entries"]
    result["generated_at"] = (record.get("summary") or {}).get("generated_at", "")
    result["model"] = (record.get("summary") or {}).get("model")
    return result


def save_edited_summary(call_id: str, content: str) -> Path:
    safe = sanitize_id(call_id)
    if not transcript_path(safe):
        raise FileNotFoundError(call_id)
    target = summary_txt_path(safe)
    target.write_text(content, encoding="utf-8-sig")
    cached = load_cached_summary(safe)
    if cached and isinstance(cached.get("summary"), dict):
        cached["summary"]["summary"] = str(content).strip()
        summary_json_path(safe).write_text(
            json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return target
