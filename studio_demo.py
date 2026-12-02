"""Curated presentation cases and a read-only view of the project's monitoring evidence."""
import csv
import json
import os
from pathlib import Path

import logbook
import monitor

ROOT = Path(__file__).resolve().parent
CASES = {"G11": "Floral skirt", "G14": "Turtleneck top"}


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def catalog():
    cards = []
    outcomes = {r["id"]: r for r in rows("eval/results.csv")}
    for case_id, title in CASES.items():
        case = json.loads((ROOT / "eval/inputs" / case_id / "case.json").read_text(encoding="utf-8"))
        row = outcomes[case_id]
        outputs = json.loads(row["outputs"])
        cards.append({"id": case_id, "title": title, "note": case["note"], "answers": case["answers"],
                      "roles": case["view_corrections"], "photos": [f"/case/{case_id}/{name}" for name in case["photos"]],
                      "saved": {"status": outputs["intake"]["status"], "price": outputs["pricing"],
                                "expected": row["expected"], "baseline": row["baseline"],
                                "attributes": outputs["intake"]["attributes"], "views": outputs["vision"]["views"],
                                "vision": {**outputs["vision"], "classifier": "clip"},
                                "questions": json.loads(row["questions"]), "versions": json.loads(row["versions"]),
                                "turns": int(row["turns"]), "seconds": float(row["latency_s"]),
                                "usage": json.loads(row["usage"] or "{}"),
                                "stage_seconds": json.loads(row["stage_seconds"] or "{}"),
                                "tokens": int(row["tokens"]), "cost": float(row["cost_eur"]),
                                "request_id": row["request_id"]}})
    priced = [r for r in outcomes.values() if r["kind"] in {"normal", "hard"}]
    return {"cases": cards, "keys": {"gemini": bool(os.getenv("GEMINI_API_KEY")), "openai": bool(os.getenv("OPEN_AI_KEY"))},
            "evaluation": {"priced": len(priced), "exact": sum(r["product"] == r["expected"] for r in priced),
                           "baseline": sum(r["baseline"] == r["expected"] for r in priced)}}


def monitoring():
    logs = logbook.load()
    ref = monitor.load_reference()
    window = logs.tail(monitor.WINDOW)
    rated = [] if logs.empty else logs.feedback.dropna()
    history = []
    if not logs.empty:
        for timestamp, group in logs.set_index("timestamp").resample("h"):
            if not group.empty:
                ratings = group.feedback.dropna()
                history.append({"time": timestamp.isoformat(), "requests": len(group), "rated": len(ratings),
                                "review": float(group.review.mean()),
                                "negative": float((ratings < 0).mean()) if len(ratings) else None})
    measured = []
    if ref is not None and not window.empty:
        current = monitor.live_features(window)
        for field in ref:
            samples = current[field].dropna() if field in current else []
            if len(samples) >= monitor.MIN_WINDOW:
                metric = monitor.drift(ref[[field]], samples.to_frame()).iloc[0]
                measured.append({"field": field, "n": len(samples), "psi": float(metric.psi),
                                 "threshold": float(metric.threshold), "alert": bool(metric.alert)})
    recent = []
    for _, row in logs.tail(8).iloc[::-1].iterrows():
        versions = row.get("versions") or {}
        outputs = row.get("outputs") or {}
        intake = outputs.get("intake") or {}
        recent.append({"id": str(row["id"])[:8], "time": row["timestamp"].isoformat(),
                       "status": "error" if row.get("status") == "error" else intake.get("status", "logged"),
                       "provider": "OpenAI" if "openai" in versions else "Gemini" if "gemini" in versions else "—",
                       "vision": "OpenAI vision" if "openai_vision" in versions else "CLIP" if "view_clip" in versions else "—",
                       "seconds": float(row["latency_s"])})
    current_ratings = [] if window.empty else window.feedback.dropna()
    return {"window": len(window), "window_rated": len(current_ratings),
            "window_negative": sum(int(x < 0) for x in current_ratings),
            "requests": len(logs), "reviews": 0 if logs.empty else int(logs.review.sum()),
            "rated": len(rated), "negative": sum(int(x < 0) for x in rated),
            "recent": recent, "history": history[-16:], "live_drift": measured,
            "alerts": monitor.alerts(logs, ref), "reference": len(ref) if ref is not None else 0,
            "demo_drift": rows("monitoring/drift_results.csv")}
