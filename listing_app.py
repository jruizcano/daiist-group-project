"""Run with the project's ML Python environment, then open http://127.0.0.1:8765."""
import argparse
import base64
import copy
import hashlib
import io
import json
import math
import os
import secrets
import socket
import threading
import time
import webbrowser
from contextlib import nullcontext
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
import env
import intake_agent as agent
import logbook

ROOT = Path(__file__).resolve().parent
SESSIONS = {}
LOCK = threading.Lock()
DEFAULT_THRESHOLDS = {"side": 70, "label": 70, "attribute": 90}


def read_thresholds(data, previous):
    saved = previous["result"].get("thresholds", DEFAULT_THRESHOLDS) if previous else DEFAULT_THRESHOLDS
    values = data.get("thresholds", saved)
    if not isinstance(values, dict) or values.keys() != DEFAULT_THRESHOLDS.keys():
        raise ValueError("Supply the three CLIP confidence thresholds.")
    for name, value in values.items():
        minimum = 50 if name == "side" else 0
        if type(value) is not int or not minimum <= value <= 100:
            raise ValueError(f"The {name} threshold must be a whole percentage from {minimum} to 100.")
    return values


@lru_cache(maxsize=1)
def pricing_model():
    from listing_models import Pricer
    return Pricer()


@lru_cache(maxsize=1)
def models():
    from listing_models import Vision
    return Vision(), pricing_model()


def add_photos(session, uploads, vision, thresholds, report, *, classify=None):
    if not isinstance(uploads, list) or len(session.photos) + len(uploads) > 8:
        raise ValueError("Use up to eight photos of one garment.")
    for upload in uploads:
        raw = base64.b64decode(upload["data"], validate=True)
        if len(raw) > 4_000_000:
            raise ValueError("Use a smaller photograph.")
        with Image.open(io.BytesIO(raw)) as photo:
            if photo.width * photo.height > 24_000_000:
                raise ValueError("Please resize this image before uploading.")
            image = ImageOps.exif_transpose(photo).convert("RGB")
        role = upload.get("role", "auto")
        if role not in ("auto", "front", "back", "detail"):
            raise ValueError("Unknown photo view.")
        number = len(session.photos) + 1
        if classify is not None:
            report("Photo check", f"OpenAI vision is examining photo {number}.")
            observed = classify(image)
            hint = observed["view"]
            session.add_photo(io.BytesIO(raw), hint if role == "auto" else role,
                              "openai" if role == "auto" else "user", {"observed": observed})
            report("View assessment", f"Photo {number}: {hint}. Using {session.photos[-1]['hint']}.")
            continue
        report("Photo check", f"CLIP is examining photo {number}.")
        hint, scores, logits = vision.inspect(image, thresholds["side"]/100, thresholds["label"]/100)
        session.add_photo(io.BytesIO(raw), hint if role == "auto" else role,
                          "clip" if role == "auto" else "user", scores)
        session.photos[-1]["_logits"] = logits
        side = scores["front_back"]
        labels = {"possible_detail": "uncertain side, possibly a close-up", "detail": "a label close-up", "uncertain": "an uncertain view"}
        description = (f"Photo {number} looks like {labels.get(hint, 'the ' + hint)}. "
                       f"CLIP side scores: front {side['front']:.0%}, back {side['back']:.0%}.")
        description += f" Intake CLIP label-photo score: {scores['three_views'].get('brand',0):.0%}."
        if role != "auto":
            description += f" Using your label: {role}."
        report("View assessment", description)


def token_rates():
    rates = []
    for key in ("GEMINI_INPUT_EUR_PER_MILLION", "GEMINI_OUTPUT_EUR_PER_MILLION"):
        rate = float(os.getenv(key) or 0)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f"{key} must be a nonnegative EUR rate.")
        rates.append(rate)
    return rates


def record_vision(telemetry, session):
    if session.classifier == "openai":
        views = [{"id": p["id"], "used_view": p["hint"], "source": p["origin"],
                  "observed": p["scores"]["observed"]} for p in session.photos]
        telemetry["features"] = {"photo_count": len(views)}
        telemetry["outputs"]["vision"] = {"views": views, "pricing_clues": agent.pricing_clues(session)}
        return
    views = [{"id": p["id"], "used_view": p["hint"], "source": p["origin"],
              "side_scores": p["scores"]["front_back"], "label_score": p["scores"]["three_views"]["brand"]}
             for p in session.photos]
    telemetry["features"] = {"photo_count": len(views), "mean_side_confidence":
                             sum(max(v["side_scores"].values()) for v in views) / len(views)}
    telemetry["outputs"]["vision"] = {"views": views, "pricing_clues": agent.pricing_clues(session)}


def advance(data, report=lambda title, message: None, *, sessions=None, telemetry=None, diagnose=None):
    sessions = SESSIONS if sessions is None else sessions
    telemetry = {} if telemetry is None else telemetry
    previous = sessions.get(data.get("session"))
    engines = previous.get("engines", {}) if previous else {}
    provider = data.get("provider", engines.get("provider", os.getenv("GARMENT_TEST_LLM", "gemini")))
    classifier = data.get("classifier", engines.get("classifier", "clip"))
    if classifier not in ("clip", "openai"):
        raise ValueError("Choose CLIP or OpenAI for photo classification.")
    if engines and engines != {"provider": provider, "classifier": classifier}:
        raise ValueError("Start a new garment to change models.")
    if provider == "openai":
        import openai_intake
        model, key_name, request_turn = openai_intake.MODEL, "OPEN_AI_KEY", openai_intake.request_turn
        provider_name = "OpenAI"
    elif provider == "gemini":
        model = os.getenv("GEMINI_MODEL") or agent.MODEL
        key_name, request_turn, provider_name = "GEMINI_API_KEY", agent.request_turn, "Gemini"
    else:
        raise ValueError("GARMENT_TEST_LLM must be gemini or openai.")
    telemetry.update(active_stage="setup", versions={provider: model}, classifier=classifier, intake_provider=provider,
                     outputs={"vision": None, "intake": None, "pricing": None})
    started = time.perf_counter()
    if provider == "gemini":
        input_rate, output_rate = token_rates()
    key = os.getenv(key_name)
    if not key:
        raise RuntimeError(f"Set {key_name} in the repository .env file and restart the app.")
    if classifier == "openai" and not os.getenv("OPEN_AI_KEY"):
        raise RuntimeError("Set OPEN_AI_KEY to use OpenAI photo classification.")
    now = time.monotonic()
    for token in list(sessions):
        if now - sessions[token]["seen"] > 3600:
            del sessions[token]
    token = data.get("session")
    previous = sessions.get(token)
    if token and not previous:
        raise ValueError("This intake expired. Start a new item.")
    if previous and (previous["turn"] != data.get("turn") or previous["result"]["status"] != "ask"):
        raise ValueError("This turn is already complete. Start a new item.")
    session = copy.deepcopy(previous["state"]) if previous else agent.Intake()
    session.classifier = classifier
    turn = previous["turn"] + 1 if previous else 1
    report(f"Turn {turn}", "Received your update." if previous else "Received a new garment for assessment.")
    roles = data.get("roles", {})
    existing = {p["id"]: p for p in session.photos}
    if not isinstance(roles, dict):
        raise ValueError("Invalid photo corrections.")
    for pid, role in roles.items():
        if pid not in existing or role not in ("front", "back", "detail"):
            raise ValueError("Invalid photo correction.")
        existing[pid].update(hint=role, origin="user")
        report("View corrected", f"Using your {role} label for photo {pid[1:]}.")
    if classifier == "clip" and not models.cache_info().currsize:
        report("Model setup", "Loading the saved CLIP and pricing models on this computer.")
    telemetry["active_stage"] = "vision"
    if classifier == "clip":
        vision, pricer = models()
        telemetry["versions"].update(vision.versions)
    else:
        import openai_intake
        vision, pricer = None, pricing_model()
        telemetry["versions"].update(openai_vision=openai_intake.MODEL,
            vision_prompt_sha256=hashlib.sha256(openai_intake.PHOTO_PROMPT.encode()).hexdigest())
    prompt_hash = hashlib.sha256(agent.PROMPT.read_bytes() if classifier == "clip" else
                                 agent.instructions(session).encode()).hexdigest()
    telemetry["versions"].update(pricing=pricer.version, prompt_sha256=prompt_hash)
    thresholds = read_thresholds(data, previous)
    changed = previous and thresholds != previous["result"].get("thresholds", DEFAULT_THRESHOLDS)
    if changed:
        for photo in session.photos:
            if photo["origin"] == "clip":
                photo["hint"] = vision.view_hint(photo["scores"], thresholds["side"]/100, thresholds["label"]/100)
    if classifier == "clip" and (changed or not previous):
        report("CLIP thresholds", f"Front/back {thresholds['side']}%, label close-up {thresholds['label']}%, garment attributes {thresholds['attribute']}%.")
    uploads = data.get("photos", [])
    if isinstance(uploads, list):
        telemetry["input_summary"] = f"{len(session.photos) + len(uploads)} garment photo(s)"
    seconds = telemetry["stage_seconds"] = {provider: 0.0, "pricing": 0.0}
    usage = telemetry["usage"] = {f"{provider}_calls": 0, "input_tokens": 0, "output_tokens": 0}
    telemetry.update(tokens=0, cost_eur=0.0)

    def meter(counts, cost):
        usage["input_tokens"] += counts.get("promptTokenCount", 0)
        usage["output_tokens"] += counts.get("candidatesTokenCount", 0) + counts.get("thoughtsTokenCount", 0)
        telemetry["tokens"] += counts.get("totalTokenCount", 0)
        telemetry["cost_eur"] += cost

    def classify(image):
        telemetry.update(active_stage="openai_vision", usage_pending=True)
        usage["openai_vision_calls"] = usage.get("openai_vision_calls", 0) + 1
        begin = time.perf_counter()
        try:
            observed, counts = openai_intake.classify_photo(image, os.environ["OPEN_AI_KEY"])
        finally:
            seconds["openai_vision"] = seconds.get("openai_vision", 0) + time.perf_counter() - begin
        meter(counts, openai_intake.estimated_eur(counts))
        telemetry.update(active_stage="vision", usage_pending=False)
        return observed

    def update_pair():
        if vision is None:
            openai_intake.pair_suggestions(session.photos)
        else:
            vision.update_pair(session.photos, thresholds["attribute"]/100)

    add_photos(session, uploads, vision, thresholds, report, classify=classify if classifier == "openai" else None)
    update_pair()
    if not session.photos:
        raise ValueError("Add at least one garment photo.")
    def publish_vision():
        record_vision(telemetry, session)
        if diagnose:
            pair = next((p["scores"]["paired_visual_clues"] for p in session.photos
                         if p["scores"].get("paired_visual_clues")), {})
            diagnose("vision", {**telemetry["outputs"]["vision"], "classifier": classifier,
                                "thresholds": thresholds, "attribute_heads": pair.get("fields", {})})

    publish_vision()
    telemetry["active_stage"] = "intake"
    if {"front", "back"} <= {p["hint"] for p in session.photos}:
        report("Paired views", "Both garment views are available.")
        for field, clue in agent.pricing_clues(session).items():
            decision = "accepted" if clue["accepted"] else "needs confirmation"
            confidence = f"{clue['score']:.1%}, " if "score" in clue else ""
            report("Photo estimate", f"{field.capitalize()}: {clue['candidate']} ({confidence}{decision}).")
    note = str(data.get("text", "")).strip()
    if len(note) > 4000:
        raise ValueError("Please keep the description under 4,000 characters.")
    finish = data.get("finish") is True
    if previous:
        last = previous["result"]
        if note or finish:
            session.answer(last["topic"], last["message"], note or "unknown", last.get("candidate"))
        elif not uploads and not roles and not changed:
            raise ValueError("Add an answer or a photo, or choose Finish.")
    elif note:
        session.add_note(note)
    telemetry["input_summary"] = f"{len(session.photos)} garment photo(s), {len(session.answers)} seller answer(s)"
    report(f"{provider_name} assessment", f"Sending local view labels, pricing candidates and seller text to {provider_name}.")

    def ask_intake():
        telemetry.update(active_stage=provider, usage_pending=True)
        usage[f"{provider}_calls"] += 1
        begin = time.perf_counter()
        try:
            answer, counts = request_turn(session, model, key)
        finally:
            seconds[provider] += time.perf_counter() - begin
        telemetry.update(active_stage="intake", usage_pending=False)
        if provider == "openai":
            meter(counts, openai_intake.estimated_eur(counts))
        else:
            cost = (counts.get("promptTokenCount", 0) * input_rate +
                    (counts.get("candidatesTokenCount", 0) + counts.get("thoughtsTokenCount", 0)) * output_rate)
            meter(counts, cost / 1_000_000)
        return answer

    reply = ask_intake()
    if agent.apply_view_corrections(session, reply):
        telemetry["active_stage"] = "vision"
        update_pair()
        publish_vision()
        report("View corrected", "Applied your view correction and updated the photo evidence.")
        reply = ask_intake()
    report("Intake check", f"Checking the sources in {provider_name}'s structured pricing record.")
    result = agent.interpret(session, reply, finish)
    telemetry["outputs"]["intake"] = {"status": result["status"], "topic": result["topic"],
                                      "attributes": pricer.log_attributes(result["attributes"])}
    result["thresholds"] = thresholds
    confirmed = [side for side, ids in result["coverage"].items() if ids]
    report("Confirmed views", ", ".join(confirmed).capitalize() + "." if confirmed else "No whole-garment view confirmed yet.")
    if result["evidence"]:
        details = []
        for field, claim in result["evidence"].items():
            ref = claim["evidence"]
            source = "CLIP" if ref == "clip" else {"n": "note ", "a": "answer "}[ref[0]] + ref[1:]
            details.append(f"{field.capitalize()}: {claim['value']} ({source})")
        report("Garment details", "\n".join(details))
    if result["status"] == "ask":
        report("Waiting for you", result["message"])
    elif result["status"] == "review":
        report("Review needed", result["message"])
    if result["status"] == "complete":
        telemetry["active_stage"] = "pricing"
        features = result["predictor_input"]
        report("Pricing", "The intake is complete. CatBoost is estimating a resale listing band from the garment details.")
        begin = time.perf_counter()
        try:
            price = result["price"] = pricer.estimate(features)
        finally:
            seconds["pricing"] = time.perf_counter() - begin
        telemetry["outputs"]["pricing"] = price
        if diagnose:
            diagnose("pricing", pricer.explain(features, price["band"]))
        report("Suggested price", f"Predicted band: {price['band']} SEK. Suggested listing: {price['amount']} kr. {price['rule']}")
    result["views"] = [{"id": p["id"], "hint": p["hint"]} for p in session.photos]
    elapsed = time.perf_counter() - started
    seconds["vision_and_intake_overhead"] = max(0, elapsed - sum(seconds.values()))
    telemetry.update(review=result["status"] == "review", thresholds=thresholds, latency_s=elapsed)
    del telemetry["active_stage"], telemetry["usage_pending"]
    result["telemetry"] = telemetry
    token = token or secrets.token_urlsafe(24)
    sessions[token] = {"seen": time.monotonic(), "turn": turn, "state": session, "result": result,
                       "engines": {"provider": provider, "classifier": classifier}}
    return {**result, "session": token, "turn": turn}


class Handler(BaseHTTPRequestHandler):
    def event(self, kind, value):
        record = json.dumps({"kind": kind, "value": value}, ensure_ascii=False)
        self.wfile.write((record + "\n").encode())
        self.wfile.flush()

    def send(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        import studio_demo
        if self.headers.get("Host") not in {f"127.0.0.1:{self.server.server_port}",
                                           f"localhost:{self.server.server_port}"}:
            return self.send_error(403)
        if self.path in {"/api/catalog", "/api/monitoring"}:
            try:
                data = studio_demo.catalog() if self.path == "/api/catalog" else studio_demo.monitoring()
                body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            except Exception:
                return self.send(503, b'{"error":"Project data could not be loaded."}', "application/json")
            return self.send(200, body, "application/json; charset=utf-8")
        resources = {"/": ("studio.html", "text/html; charset=utf-8"),
                     "/classic": ("listing.html", "text/html; charset=utf-8"),
                     "/studio.css": ("studio.css", "text/css; charset=utf-8"),
                     "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
                     "/guide/pilling-1.jpg": ("assets/pilling-1.jpg", "image/jpeg"),
                     "/guide/pilling-5.jpg": ("assets/pilling-5.jpg", "image/jpeg"),
                     "/photo-guide.jpg": ("listing_photo_guide.jpg", "image/jpeg")}
        for case_id in studio_demo.CASES:
            for photo in ("photo1.jpg", "photo2.jpg"):
                name = f"eval/inputs/{case_id}/{photo}"
                if (ROOT / name).is_file():
                    resources[f"/case/{case_id}/{photo}"] = (name, "image/jpeg")
        if self.path not in resources:
            return self.send_error(404)
        name, mime = resources[self.path]
        self.send(200, (ROOT / name).read_bytes(), mime)

    def do_POST(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.path not in {"/api/intake", "/api/feedback"}:
            return self.send_error(404)
        if self.headers.get("Host") not in hosts or (origin and origin not in {"http://" + h for h in hosts}):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        streaming = False
        try:
            with logbook.request_attempt("Studio intake") if self.path == "/api/intake" else nullcontext():
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 32_000_000:
                    raise ValueError("Upload size exceeds the local limit.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid intake request.")
            if self.path == "/api/feedback":
                with LOCK:
                    session = SESSIONS.get(payload.get("session"), {})
                    value = payload.get("value")
                    if not session.get("request_id") or type(value) is not int or value not in {-1, 1}:
                        raise ValueError("Choose feedback for an existing intake.")
                    logbook.log_feedback(session["request_id"], value)
                return self.send(200, b'{"saved":true}', "application/json")
            streaming = self.headers.get("Accept") == "application/x-ndjson"
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.event("activity", {"title":"Intake", "message":"Upload received by the local studio."})
            def report(title, message):
                if streaming:
                    self.event("activity", {"title": title, "message": message})
            def diagnose(stage, details):
                self.event("diagnostic", {"stage": stage, "details": details})
            with LOCK:
                with logbook.request_attempt("Studio intake") as turns:
                    telemetry = {}
                    turns.append(telemetry)
                    result = advance(payload, report, telemetry=telemetry,
                                     diagnose=diagnose if streaming and payload.get("inspect") is True else None)
                record = logbook.log_request(result.pop("telemetry"))
                result["request_id"] = record["id"]
                result["metrics"] = {field: record[field] for field in
                                     ("tokens", "latency_s", "cost_eur", "versions", "usage", "stage_seconds")}
                SESSIONS[result["session"]]["request_id"] = result["request_id"]
            code = 200
        except (ValueError, KeyError, TypeError, UnidentifiedImageError) as exc:
            code, result = 400, {"error": str(exc)}
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except (RuntimeError, OSError) as exc:
            code, result = 503, {"error": str(exc)}
        except Exception:
            code, result = 500, {"error": "The local model could not finish this request. Check the model files and Python environment."}
        if streaming:
            self.event("result" if code == 200 else "error", result)
        else:
            self.send(code, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")


class StudioServer(ThreadingHTTPServer):
    def server_bind(self):
        if os.name == "nt":
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the studio in your browser.")
    args = parser.parse_args()
    env.load_env()
    from urllib.request import urlopen
    address = f"http://127.0.0.1:{args.port}"
    try:
        server = StudioServer(("127.0.0.1", args.port), Handler)
    except OSError:
        if args.open:
            with urlopen(address + "/api/catalog", timeout=5) as existing:
                if "evaluation" in json.load(existing):
                    webbrowser.open(address)
                    raise SystemExit(0)
        raise
    if args.open:
        threading.Timer(.5, webbrowser.open, args=(address,)).start()
    print(f"Listing studio: http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()
