"""Structured call summarization: Gemini text model with a deterministic offline fallback.

The Gemini key is shared with cloud_transcriber.py (GEMINI_API_KEY or
~/.config/call_transcriber/gemini_api_key.txt). If the key is missing or the
API fails, summary_report.py produces a rule-based report so calls are never
left without a topic or summary.
"""

import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone

from cloud_transcriber import get_api_key
from summary_report import (
    build_summary_report,
    classify_topic,
    extract_entities,
    key_statements,
    parse_lines,
)

GENERATE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MODEL_CANDIDATES = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)
PRIORITIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "NORMAL")
DEFAULT_PRIORITY = "NORMAL"

SYSTEM_INSTRUCTION = (
    "You are an analyst at a police control room reviewing a verbatim call transcript "
    "that may be in Nepali, Hindi, Hinglish, or English. Be factual and conservative: "
    "never invent names, locations, numbers, or events that are not in the transcript. "
    "Keep proper nouns, phone numbers, vehicle plates, and place names exactly as written "
    "(including Devanagari). Write the topic, summary, and action items in clear, concise "
    "English while preserving original Devanagari identifiers verbatim."
)

USER_TEMPLATE = """Analyze this control-room call transcript and return ONLY a JSON object.

Required keys and types:
{
  "topic": "short topic/title, max 10 words, e.g. 'Road accident with injuries near Kalanki'",
  "summary": "2 to 4 sentence factual briefing of what the caller reported and what action was taken",
  "priority": "one of CRITICAL, HIGH, MEDIUM, LOW, NORMAL",
  "category": "short incident category, e.g. 'Road Accident', 'Medical Emergency', 'Assault', 'Theft', 'General Inquiry'",
  "dispatch": "recommended dispatch unit or 'Review transcript' if none needed",
  "key_facts": {"Locations": [], "Persons": [], "Vehicles": [], "Times": [], "Phones": []},
  "action_items": ["short bullet list of concrete follow-up actions"]
}

Guidance:
- Priority CRITICAL: violence, weapons, fire, disaster, kidnapping/missing person, life-threatening emergency.
- Priority HIGH: road accident with injuries, medical emergency, urgent traffic obstruction.
- Priority MEDIUM: theft, property crime, public disturbance.
- Priority LOW/NORMAL: inquiries, non-urgent reports, unclear short calls.
- If the transcript is garbled, very short, or has no clear incident, say so plainly in the summary and use topic 'Unclear / Incomplete Call' with priority NORMAL.
- Any list with no evidence must be an empty list.

Metadata:
Started: __STARTED_AT__
Caller ID: __CALLER_ID__
Rule-based hint (may be inaccurate): __TOPIC_HINT__

Transcript:
__TRANSCRIPT__
"""


def _normalize_priority(value) -> str:
    text = str(value or "").strip().upper()
    for p in PRIORITIES:
        if p in text:
            return p
    return DEFAULT_PRIORITY


def _normalize_facts(value) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if isinstance(value, dict):
        for key, val in value.items():
            if isinstance(val, list):
                items = [str(x).strip() for x in val if str(x).strip()]
            elif val is None:
                items = []
            else:
                items = [str(val).strip()]
            if items:
                out[str(key).strip()] = items[:6]
    elif isinstance(value, list):
        items = [str(x).strip() for x in value if str(x).strip()]
        if items:
            out["Key Facts"] = items[:8]
    return out


def _normalize_result(data: dict, model: str) -> dict:
    topic = str(data.get("topic") or "").strip()
    summary = str(data.get("summary") or "").strip()
    if not topic:
        topic = "Untitled Call"
    return {
        "topic": topic[:160],
        "summary": summary,
        "priority": _normalize_priority(data.get("priority")),
        "category": str(data.get("category") or "General Inquiry").strip()[:80],
        "dispatch": str(data.get("dispatch") or "Review transcript").strip()[:160],
        "key_facts": _normalize_facts(data.get("key_facts")),
        "action_items": [
            str(x).strip() for x in (data.get("action_items") or []) if str(x).strip()
        ][:8],
        "source": "gemini",
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _gemini_request(model: str, prompt: str, api_key: str, timeout: int = 45) -> dict:
    url = GENERATE_URL.format(model=model)
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise RuntimeError("Gemini response was not a JSON object")
    return _normalize_result(raw, model)


def summarize_gemini(
    lines: list[str],
    started_at: datetime | None = None,
    caller_id: str = "Unknown",
    topic_hint: str = "",
) -> dict:
    """Call Gemini to produce a structured summary. Raises on failure."""
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("Gemini API key is not configured")
    transcript = "\n".join(lines).strip()
    if not transcript:
        raise RuntimeError("Empty transcript")
    prompt = (
        USER_TEMPLATE
        .replace("__STARTED_AT__", started_at.strftime("%Y-%m-%d %H:%M:%S") if started_at else "Unknown")
        .replace("__CALLER_ID__", caller_id or "Unknown")
        .replace("__TOPIC_HINT__", topic_hint or "None")
        .replace("__TRANSCRIPT__", transcript[:30000])
    )
    last_error = None
    for model in MODEL_CANDIDATES:
        try:
            return _gemini_request(model, prompt, api_key)
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, ValueError) as exc:
            last_error = exc
            detail = exc.read().decode("utf-8", errors="replace")[:200] if isinstance(exc, urllib.error.HTTPError) else str(exc)
            print(f"[Summary] Gemini model {model} failed: {detail}", flush=True)
    raise RuntimeError(f"All Gemini models failed: {last_error}")


def summarize_offline(
    lines: list[str],
    started_at: datetime | None = None,
    caller_id: str = "Unknown",
) -> dict:
    """Deterministic, offline summary using incident keywords and entity extraction."""
    entries = parse_lines(lines)
    topic, evidence = classify_topic(entries) if entries else (
        {"label": "Unclear / Incomplete Call", "priority": "NORMAL", "dispatch": "Review transcript", "code": "GENERAL_INQUIRY", "confidence": 0.0},
        [],
    )
    facts = extract_entities(entries)
    statements = key_statements(entries, limit=3)
    if entries:
        all_text = " ".join(e["text"] for e in entries)
        summary = (
            f"Call with {len(entries)} transcribed line(s) classified as {topic['label']} "
            f"[{topic['priority']}]. "
            + ("Notable statements: " + "; ".join(f"[{e['time']}] {e['speaker']}: {e['text']}" for e in statements) + "."
               if statements else "No clear key statements were detected.")
        )
    else:
        summary = "No speech was transcribed in this call."
    return {
        "topic": f"{topic['label']}" + (f" ({', '.join(evidence[:2])})" if evidence else ""),
        "summary": summary,
        "priority": _normalize_priority(topic["priority"]),
        "category": topic["label"],
        "dispatch": topic["dispatch"],
        "key_facts": facts,
        "action_items": [topic["dispatch"]] if entries else [],
        "source": "offline",
        "model": None,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def summarize_call(
    lines: list[str],
    started_at: datetime | None = None,
    caller_id: str = "Unknown",
    topic_hint: str = "",
    force_offline: bool = False,
) -> dict:
    """Return a structured summary, preferring Gemini and falling back to offline rules."""
    if not force_offline and get_api_key():
        try:
            return summarize_gemini(lines, started_at, caller_id, topic_hint)
        except Exception as exc:
            print(f"[Summary] Falling back to offline summary: {exc}", flush=True)
    return summarize_offline(lines, started_at, caller_id)


def format_summary_text(summary: dict, started_at: datetime | None = None, caller_id: str = "Unknown") -> str:
    """Render a structured summary as plain text for download / editing."""
    lines = [
        "CALL SUMMARY REPORT",
        "===================",
        f"Date/Time : {started_at.strftime('%Y-%m-%d %H:%M:%S') if started_at else 'N/A'}",
        f"Caller ID : {caller_id or 'Unknown'}",
        f"Topic     : {summary.get('topic', 'Untitled Call')}",
        f"Category  : {summary.get('category', 'General Inquiry')}",
        f"Priority  : {summary.get('priority', 'NORMAL')}",
        f"Dispatch  : {summary.get('dispatch', 'Review transcript')}",
        f"Generated : {summary.get('source', 'offline')}" + (f" ({summary['model']})" if summary.get("model") else ""),
        "",
        "Briefing",
        "--------",
        summary.get("summary", ""),
        "",
        "Key Facts",
        "---------",
    ]
    facts = summary.get("key_facts") or {}
    if facts:
        for label, values in facts.items():
            if isinstance(values, list):
                lines.append(f"- {label}: {'; '.join(str(v) for v in values)}")
            else:
                lines.append(f"- {label}: {values}")
    else:
        lines.append("- No structured facts detected.")
    lines.extend(["", "Recommended Actions", "--------------------"])
    actions = summary.get("action_items") or []
    if actions:
        for item in actions:
            lines.append(f"- {item}")
    else:
        lines.append("- Review transcript.")
    return "\n".join(lines) + "\n"


def build_report_for_lines(lines: list[str], started_at: datetime | None = None) -> str:
    """Keep the legacy deterministic report available for callers that need it."""
    return build_summary_report(lines, started_at)
