"""Replay a saved seller encounter through the same intake used by Listing Studio."""
import base64
import json
from pathlib import Path
from time import perf_counter

from listing_app import advance

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "eval" / "inputs"
DEMO = "eval/inputs/skirt_demo/case.json"


def case_file(base, name, suffixes):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Use a relative case or photo path under eval/inputs.")
    path = (base / name).resolve()
    if not path.is_relative_to(INPUTS.resolve()) or path.suffix.lower() not in suffixes or not path.is_file():
        raise ValueError(f"Expected an existing {', '.join(sorted(suffixes))} file under eval/inputs.")
    return path


def load_case(raw_input):
    case_path = case_file(ROOT, raw_input, {".json"})
    if case_path.stat().st_size > 64_000:
        raise ValueError("This garment case is too large.")
    case = json.loads(case_path.read_text(encoding="utf-8-sig"))
    if not isinstance(case, dict) or set(case) - {"photos", "note", "answers", "view_corrections"}:
        raise ValueError("A case accepts only photos, note, answers and view_corrections.")
    photos = case.get("photos")
    if not isinstance(photos, list) or not 1 <= len(photos) <= 8:
        raise ValueError("Supply one to eight garment photos.")
    uploads = []
    for name in photos:
        path = case_file(case_path.parent, name, {".jpg", ".jpeg", ".png", ".webp"})
        if path.stat().st_size > 4_000_000:
            raise ValueError("A photo exceeds the studio's upload limit.")
        uploads.append({"data": base64.b64encode(path.read_bytes()).decode("ascii")})
    note = case.get("note", "")
    answers = case.get("answers", {})
    roles = case.get("view_corrections", {})
    if not isinstance(note, str) or not isinstance(answers, dict) or not isinstance(roles, dict):
        raise ValueError("Use a text note, answers by topic and photo IDs for view corrections.")
    if any(key not in {"type", "holes", "brand", "stains", "pilling", "cut", "front", "back"}
           or not isinstance(value, str) or not value.strip() for key, value in answers.items()):
        raise ValueError("Each seller answer must be nonempty text keyed by a supported topic.")
    valid_ids = {f"p{i}" for i in range(1, len(uploads) + 1)}
    if any(key not in valid_ids or role not in {"front", "back", "detail"} for key, role in roles.items()):
        raise ValueError("Invalid seller photo correction.")
    return uploads, note, answers, roles


def run(raw_input, *, questions=None, attempts=None):
    """Return one terminal record. Optional free-text questions are for consented evaluation fixtures only."""
    started = perf_counter()
    photos, note, answers, roles = load_case(raw_input)
    sessions = {}
    payload = {"photos": photos, "text": note}
    turns = []
    skipped = set()
    while True:
        telemetry = {}
        if attempts is not None:
            attempts.append(telemetry)
        reply = advance(payload, sessions=sessions, telemetry=telemetry)
        turns.append(reply["telemetry"])
        if reply["status"] != "ask":
            break
        topic = reply["topic"]
        if questions is not None:
            questions.append({"seller_text_this_turn": payload.get("text", ""),
                              "view_corrections": payload.get("roles", {}), "topic": topic,
                              "question": reply["message"], "known_fields": reply["telemetry"]["outputs"]["intake"]["attributes"]})
        payload = {"session": reply["session"], "turn": reply["turn"]}
        if topic in {"front", "back"} and roles:
            payload["roles"], roles = roles, {}
        elif topic in answers:
            payload["text"] = answers.pop(topic)
        elif answers and topic not in {"front", "back"} and topic not in skipped:
            payload["text"] = "unknown"
            skipped.add(topic)
        else:
            payload["finish"] = True

    record = dict(turns[-1])
    record["turns"] = len(turns)
    record["latency_s"] = perf_counter() - started
    record["tokens"] = sum(row["tokens"] for row in turns)
    record["cost_eur"] = sum(row["cost_eur"] for row in turns)
    for field in ("usage", "stage_seconds"):
        record[field] = {key: sum(row[field][key] for row in turns) for key in record[field]}
    return record
