"""Deterministic, offline summary report for Nepali/Hindi call transcripts.

Uses incident keyword scoring plus entity/statement extraction only: no LLM,
no cloud calls, and never rewrites the caller's words.
"""

import re
from datetime import datetime

from rapidfuzz import fuzz

from incident_classifier import INCIDENT_RULES, CallIncidentTracker

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
LINE_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s+(sender|receiver):\s*(.+)$", re.I)
PHONE_RE = re.compile(r"(?:\+?977[-\s]?)?[6-9]\d{7,9}")

LOCATION_HINTS = (
    "चोक", "सडक", "मार्ग", "बजार", "गाउँ", "टोल", "वडा", "नगरपालिका",
    "जिल्ला", "पुल", "अस्पताल", "स्कूल", "विद्यालय", "कार्यालय", "घर",
    "नदी", "खोला", "स्टेसन", "बसपार्क", "विमानस्थल", "रोड", "चौक",
    "road", "street", "near", "chowk", "bazaar", "market", "village", "hospital",
)
PERSON_HINTS = (
    "नाम", "भन्ने", "श्री", "श्रीमती", "सर", "मिस्टर", "काका", "दाइ",
    "दिदी", "बहिनी", "मामा", "काकी", "अधिकारी", "प्रहरी", "इन्स्पेक्टर",
)
VEHICLE_HINTS = (
    "गाडी", "बाइक", "मोटरसाइकल", "ट्रक", "बस", "कार", "ट्याक्सी",
    "अटो", "स्कुटर", "जीप", "भ्यान", "नम्बर प्लेट", "vehicle", "car", "bike", "truck",
)
TIME_HINTS = (
    "आज", "बिहान", "दिउँसो", "साँझ", "बेलुका", "राति", "रात", "अहिले",
    "भर्खर", "मिनेट", "घण्टा", "हिजो", "today", "yesterday", "morning",
    "evening", "night", "now", "minutes", "hours",
)


def parse_lines(lines: list[str]) -> list[dict]:
    entries = []
    for raw in lines:
        m = LINE_RE.match(raw.strip())
        if m:
            entries.append({"time": m.group(1), "speaker": m.group(2).lower(), "text": m.group(3).strip()})
    return entries


def matched_keywords(text: str) -> dict[str, list[str]]:
    clean = (text or "").lower()
    words = clean.split()
    hits = {}
    for code, rule in INCIDENT_RULES.items():
        found = []
        for kw, weight in rule["keywords"].items():
            if kw in clean:
                found.append(kw)
            elif any(len(w) >= 4 and fuzz.ratio(w, kw) >= 84 for w in words):
                found.append(kw)
        if found:
            hits[code] = found
    return hits


def classify_topic(entries: list[dict]) -> tuple[dict, list[str]]:
    tracker = CallIncidentTracker()
    for entry in entries:
        tracker.update(entry["text"])
    best_code = max(tracker.scores, key=tracker.scores.get) if tracker.scores else None
    if best_code:
        rule = INCIDENT_RULES[best_code]
        evidence = matched_keywords(" ".join(e["text"] for e in entries)).get(best_code, [])
        return {
            "label": rule["label"],
            "priority": rule["priority"],
            "dispatch": rule["dispatch"],
            "code": best_code,
            "confidence": round(tracker.scores[best_code], 1),
        }, evidence
    return {
        "label": "General Inquiry / Unclassified",
        "priority": "NORMAL",
        "dispatch": "Review transcript",
        "code": "GENERAL_INQUIRY",
        "confidence": 0.0,
    }, []


def context_phrases(text: str, hints: tuple[str, ...], max_items: int = 3) -> list[str]:
    normalized = text.translate(DEVANAGARI_DIGITS)
    tokens = re.findall(r"[^\s,।;]+", normalized)
    results = []
    for i, token in enumerate(tokens):
        low = token.lower()
        if not any(h in low for h in hints):
            continue
        start = max(0, i - 2)
        end = min(len(tokens), i + 4)
        phrase = " ".join(tokens[start:end]).strip(".,।;:")
        if phrase and phrase not in results:
            results.append(phrase)
        if len(results) >= max_items:
            break
    return results


def extract_entities(entries: list[dict]) -> dict[str, list[str]]:
    all_text = " ".join(e["text"] for e in entries)
    normalized = all_text.translate(DEVANAGARI_DIGITS)

    phones = list(dict.fromkeys(PHONE_RE.findall(normalized)))[:5]
    locations = []
    persons = []
    vehicles = []
    times = []
    for entry in entries:
        for p in context_phrases(entry["text"], LOCATION_HINTS, 2):
            if p not in locations:
                locations.append(p)
        for p in context_phrases(entry["text"], PERSON_HINTS, 2):
            if p not in persons:
                persons.append(p)
        for p in context_phrases(entry["text"], VEHICLE_HINTS, 2):
            if p not in vehicles:
                vehicles.append(p)
        for p in context_phrases(entry["text"], TIME_HINTS, 1):
            if p not in times:
                times.append(p)
    return {
        "Phones": phones[:5],
        "Locations": locations[:4],
        "Persons": persons[:4],
        "Vehicles": vehicles[:4],
        "Times": times[:3],
    }


def keyword_score(text: str) -> float:
    clean = (text or "").lower()
    words = clean.split()
    total = 0.0
    for rule in INCIDENT_RULES.values():
        for kw, weight in rule["keywords"].items():
            if kw in clean:
                total += weight
            elif any(len(w) >= 4 and fuzz.ratio(w, kw) >= 84 for w in words):
                total += weight * 0.85
                break
    return total


def key_statements(entries: list[dict], limit: int = 4) -> list[dict]:
    scored = []
    for idx, entry in enumerate(entries):
        text = entry["text"]
        words = text.split()
        if len(words) < 3 or all(len(w) <= 1 for w in words):
            continue
        score = keyword_score(text)
        score += 2 * sum(len(v) for v in extract_entities([entry]).values())
        score += min(len(words), 15) * 0.1
        scored.append((score, idx, entry))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [entry for _, _, entry in scored[:limit]]


def build_summary_report(lines: list[str], started_at: datetime | None = None) -> str:
    entries = parse_lines(lines)
    topic, evidence = classify_topic(entries)
    entities = extract_entities(entries)
    statements = key_statements(entries)

    first = entries[0]["time"] if entries else ""
    last = entries[-1]["time"] if entries else ""
    duration = ""
    if first and last:
        fmt = "%H:%M:%S"
        try:
            delta = datetime.strptime(last, fmt) - datetime.strptime(first, fmt)
            if delta.total_seconds() < 0:
                delta = datetime.strptime(first, fmt) - datetime.strptime(last, fmt)
            duration = f"{first} - {last} ({int(delta.total_seconds())}s)"
        except ValueError:
            duration = f"{first} - {last}"

    sender_count = sum(1 for e in entries if e["speaker"] == "sender")
    receiver_count = sum(1 for e in entries if e["speaker"] == "receiver")

    out = [
        "CALL SUMMARY REPORT",
        "===================",
        f"Date/Time : {started_at.strftime('%Y-%m-%d %H:%M:%S') if started_at else datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Duration  : {duration or 'N/A'}",
        f"Lines     : {len(entries)} (sender: {sender_count}, receiver: {receiver_count})",
        "",
        f"Topic     : {topic['label']} [{topic['priority']}]",
        f"Dispatch  : {topic['dispatch']}",
    ]
    if evidence:
        out.append(f"Evidence  : {', '.join(evidence[:8])}")
    out.extend(["", "Key Facts", "---------"])
    found_any = False
    for label, values in entities.items():
        if values:
            out.append(f"- {label}: {'; '.join(values)}")
            found_any = True
    if not found_any:
        out.append("- No structured entities detected.")

    out.extend(["", "Key Statements", "--------------"])
    if statements:
        for e in statements:
            out.append(f"[{e['time']}] {e['speaker']}: {e['text']}")
    else:
        out.append("- None.")

    out.extend(["", "Verbatim Transcript", "-------------------"])
    if lines:
        out.extend(lines)
    else:
        out.append("- Empty transcript.")
    return "\n".join(out) + "\n"
