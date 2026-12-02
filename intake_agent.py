"""Local, single-garment Gemini intake. Run with --help for photo input options."""

import argparse
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

import env

PROMPT = Path(__file__).with_name("intake_instructions.md")
FIELDS = ("type", "holes", "brand", "stains", "pilling", "cut")
MODEL = "gemini-3.1-flash-lite"
TEXT = {"type": "string"}


def choice(values):
    return {"type": "string", "enum": list(values)}


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


VIEW_AVAILABILITY = obj(state=choice(("available", "unavailable", "unknown")), evidence=TEXT)
FIELD_VALUES = {"pilling": choice(("1", "2", "3", "4", "5", "unknown")),
                "holes": choice(("None", "No", "Yes", "Minor", "Major", "unknown")),
                "stains": choice(("None", "No", "Yes", "Minor", "Major", "unknown"))}
SCHEMA = obj(
    non_garment_evidence=TEXT,
    extra_view_availability=obj(front=VIEW_AVAILABILITY, back=VIEW_AVAILABILITY),
    pricing_record=obj(**{name: obj(value=FIELD_VALUES.get(name, TEXT), evidence=TEXT) for name in FIELDS}),
    view_corrections={"type":"array", "items":obj(photo=TEXT, view=choice(("front","back","detail")), evidence=TEXT)},
    topic=choice((*FIELDS,"none")), question=TEXT)

@dataclass
class Intake:
    photos: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    asked: set = field(default_factory=set)
    record: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    extra_views: dict = field(default_factory=dict)
    classifier: str = "clip"

    def add_note(self, text):
        if text.strip():
            self.notes.append({"id": f"n{len(self.notes)+1}", "text": text.strip()})

    def add_photo(self, path, hint, origin, scores=None):
        with Image.open(path) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
            photo.thumbnail((1440, 1440))
            buf = io.BytesIO()
            photo.save(buf, format="JPEG", quality=88)
        digest = hashlib.sha256(buf.getvalue()).digest()
        if any(p["digest"] == digest for p in self.photos):
            raise ValueError("This photo is already in the intake.")
        self.photos.append({"id": f"p{len(self.photos)+1}", "hint": hint, "origin": origin,
                            "scores": scores, "digest": digest})

    def answer(self, topic, question, text, candidate=None):
        self.asked.add(topic)
        self.answers.append({"id": f"a{len(self.answers)+1}", "topic": topic,
                             "question": question, "candidate": candidate, "answer": text})


def pricing_clues(session):
    pair = next((p["scores"]["paired_visual_clues"]["fields"] for p in session.photos
                 if (p.get("scores") or {}).get("paired_visual_clues")), {})
    clues = {}
    for name in ("type", "cut", "pilling", "stains"):
        if name not in pair:
            continue
        clue = pair[name]
        value = clue["candidate"]
        if name == "cut":
            value = ", ".join(value)
        if name == "stains":
            value = "Yes" if value == "present" else "No"
            severity = pair.get("stain_severity", {})
            if value == "Yes" and clue["accepted"] and severity.get("candidate") in ("minor", "major"):
                value = severity["candidate"].title()
                clue = severity
        if value:
            clues[name] = {**clue, "candidate": value}
    return clues


def request_context(session):
    return {
        "views": [{k: p[k] for k in ("id", "hint", "origin")} for p in session.photos],
        "pricing_candidates": pricing_clues(session),
        "notes": session.notes, "answers": session.answers,
        "previous_claims": {k:v for k,v in session.record.items() if v["source"] == "user"},
    }


def instructions(session):
    prompt = PROMPT.read_text(encoding="utf-8")
    if session.classifier == "openai":
        prompt = prompt.replace("Two local CLIP classifiers process the photos.",
                                "OpenAI vision classifies the photos separately from this interview.")
        return prompt.replace("CLIP", "photo classifier")
    return prompt


def request_turn(session, model, key):
    return generate_json(model, key, instructions(session), request_context(session), SCHEMA)


def generate_json(model, key, instruction, context, schema):
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Set GEMINI_MODEL to a Gemini model ID.")
    body = {"systemInstruction": {"parts": [{"text": instruction}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(context, ensure_ascii=False)}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema}}
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = Request(endpoint, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urlopen(req, timeout=90) as response:
            result = json.load(response)
    except HTTPError as exc:
        tips = {400: "Check the model, key, and request format.", 403: "Check API key permissions.",
                404: "Check GEMINI_MODEL availability.", 429: "The project quota or rate limit was reached."}
        error = RuntimeError(f"Gemini HTTP {exc.code}. {tips.get(exc.code, 'Try again later.')}")
        error.http_status = exc.code
        raise error from None
    except (TimeoutError, URLError) as exc:
        raise RuntimeError("Gemini could not be reached. Check the connection and retry.") from exc
    candidates = result.get("candidates") or []
    if not candidates or candidates[0].get("finishReason") != "STOP":
        raise ValueError("Gemini did not return a complete intake response.")
    output = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in output if not p.get("thought"))
    return json.loads(text), result.get("usageMetadata", {})


def apply_view_corrections(session, reply):
    """Use a seller's explicit text correction to update the local view labels."""
    photos = {p["id"]: p for p in session.photos}
    statements = {n["id"]: n["text"] for n in session.notes}
    statements.update({a["id"]: a["answer"] for a in session.answers})
    changed = False
    changes = list(reply["view_corrections"])
    if session.answers and session.answers[-1]["topic"] in ("front", "back"):
        last = session.answers[-1]
        # A single-word answer refers to the numbered photo in our own question.
        subject = re.match(r"Is photo (\d+) the front", last["question"], re.I)
        short = re.fullmatch(r"(?:the )?(front|back)[.!]?", last["answer"].strip(), re.I)
        named = re.fullmatch(r"(?:photo|picture|image)\s*#?(\d+)\s+(?:is |shows )?(?:the )?(front|back)[.!]?",
                             last["answer"].strip(), re.I)
        if named or (subject and short):
            number, side = named.groups() if named else (subject[1], short[1])
            changes = [c for c in changes if c["evidence"] != last["id"]]
            changes.append({"photo": "p"+number, "view": side.lower(), "evidence": last["id"]})
    for change in changes:
        pid, view, ref = change["photo"], change["view"], change["evidence"]
        if pid not in photos or ref not in statements or view not in ("front", "back", "detail"):
            continue
        # A question about a missing view alone is never evidence that a photo shows it.
        phrase = r"\b(?:detail|label|close[- ]?up)\b" if view == "detail" else r"\b" + view + r"\b"
        if not re.search(phrase, statements[ref], re.I):
            continue
        p = photos[pid]
        used = p.setdefault("used_view_evidence", [])
        if ref in used:
            continue
        used.append(ref)
        if p["origin"] == "user" and p["hint"] == view:
            continue
        if p["origin"] == "user" and ref.startswith("n"):
            continue
        p.update(hint=view, origin="user", view_evidence=ref)
        changed = True
    before = [(p["hint"], p["origin"]) for p in session.photos]
    for p in session.photos:
        base = p.pop("_pair_base", None)
        if base and p["origin"] == "paired":
            p["hint"], p["origin"] = base
    if len(session.photos) == 2:
        sides = {"front": "back", "back": "front"}
        anchored = [p for p in session.photos if p["origin"] == "user" and p["hint"] in sides]
        if not anchored:
            anchored = [p for p in session.photos if p["hint"] in sides]
        if len(anchored) == 1:
            anchor = anchored[0]
            other = next(p for p in session.photos if p is not anchor)
            opposite = sides[anchor["hint"]]
            unavailable = reply.get("extra_view_availability", {}).get(opposite, {})
            previous = session.extra_views.get(opposite, {})
            availability = unavailable if unavailable.get("evidence") in statements else previous
            scores = other.get("scores") or {}
            label_conflict = other["hint"] == "uncertain" and "three_views" in scores
            if (other["origin"] != "user" and other["hint"] not in ("detail", opposite)
                    and not label_conflict and availability.get("state") != "unavailable"):
                other["_pair_base"] = (other["hint"], other["origin"])
                other.update(hint=opposite, origin="paired")
    return changed or before != [(p["hint"], p["origin"]) for p in session.photos]


def interpret(session, reply, finish=False):
    clues = pricing_clues(session)
    user_text = {n["id"]: n["text"] for n in session.notes}
    answers = {a["id"]: a for a in session.answers}
    user_text.update({ref: a["answer"] for ref, a in answers.items()})
    evidence_order = {ref: i for i, ref in enumerate(user_text)}
    record = {k: {"value": c["candidate"], "source": "clip", "evidence": "clip"}
              for k, c in clues.items() if c["accepted"]}
    record.update({k:v for k,v in session.record.items() if v["source"] == "user"})
    for name in FIELDS:
        row = reply["pricing_record"][name]
        ref, value = row["evidence"], row["value"].strip()
        if ref in user_text and value and len(value) <= 160:
            prior_ref = record.get(name, {}).get("evidence")
            if evidence_order.get(prior_ref, -1) > evidence_order[ref]:
                continue
            short_reply = user_text[ref].strip().rstrip(".!").casefold()
            if short_reply in {"no", "nope", "unknown", "skip", "i don't know"} and ref in answers:
                if answers[ref]["topic"] != name:
                    continue
            # A bare yes confirms only the candidate actually named in that question.
            if user_text[ref].strip().rstrip(".!").casefold() in {"yes", "yeah", "correct", "that's right"}:
                answer = answers.get(ref, {})
                if answer.get("topic") != name:
                    continue
                proposed = answer.get("candidate")
                if proposed:
                    value = str(proposed)
                elif name in ("holes", "stains"):
                    value = "Yes"
                else:
                    continue
            if user_text[ref].strip().casefold() in {"unknown", "skip", "i don't know"}:
                value = "unknown"
            if value.casefold() == "unknown":
                value = None
            elif name == "pilling" and value not in ("1","2","3","4","5"):
                raise ValueError("Pilling must use a grade from 1 to 5.")
            elif name in ("holes","stains") and value not in ("None","No","Yes","Minor","Major"):
                raise ValueError("Unexpected defect value in the intake record.")
            record[name] = {"value": value, "source":"user", "evidence":ref}

    for side, claim in reply.get("extra_view_availability", {}).items():
        state, ref = claim.get("state"), claim.get("evidence")
        if side not in ("front", "back") or state not in ("available", "unavailable") or ref not in user_text:
            continue
        if user_text[ref].strip().rstrip(".!").casefold() in {"yes", "no", "nope"}:
            if answers.get(ref, {}).get("topic") != side:
                continue
        previous = session.extra_views.get(side, {})
        if evidence_order[ref] >= evidence_order.get(previous.get("evidence"), -1):
            session.extra_views[side] = {"state": state, "evidence": ref}
    coverage = {side:[p["id"] for p in session.photos if p["hint"] == side] for side in ("front","back")}
    missing = [side for side, ids in coverage.items() if not ids]
    blocked = [side for side in missing if session.extra_views.get(side, {}).get("state") == "unavailable"]
    # A reply may resolve several other fields while leaving the question itself open.
    skipped = {a["topic"] for a in session.answers
               if a["answer"].strip().rstrip(".!").casefold() in {"unknown", "skip", "i don't know"}}
    pending = [name for name in FIELDS if name not in record and name not in skipped]
    # A bare rejection of a suggested type still needs an open replacement question.
    retry_type = any(a["topic"] == "type" and a.get("candidate")
                     and a["answer"].strip().rstrip(".!").casefold() in {"no", "nope", "incorrect"}
                     for a in session.answers[-1:])
    if retry_type and not record.get("type", {}).get("value"):
        if "type" not in pending:
            pending.insert(0, "type")
    known_type = (record.get("type") or {}).get("value")
    topic, message, candidate = "none", "Garment details ready for pricing.", None
    if reply.get("non_garment_evidence") in user_text:
        status, message = "out_of_scope", "This intake prices one garment at a time. This item is outside its scope."
    elif blocked:
        topic = blocked[0]
        clarification = (f"Does a photo you've already sent show the whole {topic}? "
                         "Select its view or tell me its photo number and side.")
        tried = any(a["question"] == clarification for a in session.answers)
        if not finish and len(session.photos) >= 2 and any(p["origin"] != "user" for p in session.photos) and not tried:
            status, message = "ask", clarification
        else:
            status, topic = "review", "none"
            message = "The available photos do not establish both required views. A person should review this garment."
    elif missing and not finish:
        status, topic = "ask", missing[0]
        ambiguous = [p["id"][1:] for p in session.photos if p["hint"] in ("uncertain","possible_detail")]
        if len(session.photos) == 2 and not any(p["hint"] == "detail" for p in session.photos) and not any(p["origin"] == "user" for p in session.photos):
            number = ambiguous[0] if ambiguous else session.photos[0]["id"][1:]
            message = (f"Is photo {number} the front or the back? For a front/back pair, one answer identifies both. "
                       "If these are two views of the same side or a close-up, tell us.")
        elif ambiguous:
            message = (f"Is photo {ambiguous[0]} the front, back, or a close-up? "
                       "Choose its view or tell me the photo number and side.")
        else:
            message = f"Please add the whole {topic} of this garment, or correct an existing photo's view."
    elif missing or (not known_type and (finish or "type" not in pending)):
        status, message = "review", "A front view, back view and garment type are needed for a listing price."
    elif pending and not finish:
        status = "ask"
        requested = reply["topic"]
        topic = "type" if "type" in pending else requested if requested in pending else pending[0]
        clue = clues.get(topic)
        if clue and not clue["accepted"] and not (topic == "type" and retry_type):
            candidate = clue["candidate"]
        question = reply["question"].strip() if requested == topic else ""
        if topic == "type" and retry_type:
            question = QUESTIONS["type"]
        if candidate is not None and (not question or str(candidate).casefold() not in question.casefold()):
            question = confirmation_question(topic, candidate)
            if session.classifier == "openai":
                question = question.replace("CLIP", "The photo classifier")
        message = question or QUESTIONS[topic]
    else:
        status = "complete"
    session.record = record
    features = {name:record.get(name, {}).get("value") for name in FIELDS}
    return {"status":status, "topic":topic, "message":message, "candidate":candidate, "coverage":coverage,
            "attributes":features, "evidence":record, "predictor_input":features if status == "complete" else None}


QUESTIONS = {"type":"What kind of garment is this?", "brand":"What brand is on the label?",
             "holes":"Are there any holes? If so, how large are they?",
             "stains":"Are there any stains?", "cut":"How would you describe the garment's cut or fit?",
             "pilling":"How much pilling is there, from 1 (severe) to 5 (none)?"}


def confirmation_question(topic, candidate):
    if topic == "type":
        return f"CLIP suggests this is a {candidate}. Is that right? If not, what kind of garment is it?"
    if topic == "stains":
        if candidate in ("Minor", "Major"):
            return f"CLIP suggests the stains are {candidate.lower()}. Is that right, or how would you describe them?"
        return ("CLIP suggests there may be stains. Is that right?" if candidate == "Yes"
                else "CLIP suggests there are no stains. Is that right?")
    if topic == "pilling":
        return f"CLIP suggests a pilling grade of {candidate} out of 5 (5 means none). Is that right?"
    return f"CLIP suggests the garment's {topic} is {candidate}. Is that right, or how would you describe it?"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for view in ("front", "back", "detail", "photo"):
        parser.add_argument("--" + view, type=Path, action="append", default=[],
                            help="Photo path. Use --photo with --clip-run for automatic view scoring.")
    parser.add_argument("--clip-run", type=Path, help="Local trained CLIP run directory")
    parser.add_argument("--note", action="append", default=[], help="Optional garment details supplied with the photos.")
    parser.add_argument("--view-cutoff", type=float, default=.70, help="Provisional maximum-score cutoff (default 0.70)")
    args = parser.parse_args()
    if args.photo and not args.clip_run:
        parser.error("--photo requires --clip-run. Otherwise use manually identified --front, --back or --detail.")
    if not .5 <= args.view_cutoff <= 1:
        parser.error("--view-cutoff must be between 0.5 and 1.")
    env.load_env()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        parser.exit(2, "Set GEMINI_API_KEY in the repository .env file or your environment.\n")
    model = os.getenv("GEMINI_MODEL") or MODEL
    session = Intake()
    for note in args.note:
        session.add_note(note)

    def add(path, role):
        if role == "photo":
            from analysis.train_front_back import predict
            result = predict(args.clip_run, path)
            hint = result["view"] if max(result["scores"].values()) >= args.view_cutoff else "possible_detail"
            session.add_photo(path, hint, "clip", result["scores"])
        else:
            session.add_photo(path, role, "user")

    for role in ("front", "back", "detail", "photo"):
        for path in getattr(args, role):
            add(path, role)
    if not session.photos:
        parser.error("Supply at least one garment photo. See --help.")
    print("Commands: /front PATH, /back PATH, /detail PATH, /skip, /finish. Images are processed locally. Gemini receives text and model results.")
    finish = False
    total_tokens = 0
    while True:
        reply, usage = request_turn(session, model, key)
        total_tokens += usage.get("totalTokenCount", 0)
        apply_view_corrections(session, reply)
        result = interpret(session, reply, finish)
        if result["status"] != "ask":
            result.update(model=model, prompt_sha256=hashlib.sha256(PROMPT.read_bytes()).hexdigest(),
                          tokens=total_tokens)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return
        print(result["message"])
        while True:
            answer = input("> ").strip()
            if not answer:
                continue
            command, _, value = answer.partition(" ")
            if command in ("/front", "/back", "/detail", "/photo"):
                try:
                    if command == "/photo" and not args.clip_run:
                        raise ValueError("Use /front, /back or /detail without a CLIP checkpoint.")
                    add(Path(value.strip().strip('"')), command[1:])
                    break
                except (ValueError, OSError) as exc:
                    print(str(exc))
                    continue
            finish = command == "/finish"
            session.answer(result["topic"], result["message"], "unknown" if finish or command == "/skip" else answer, result["candidate"])
            break


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"Intake stopped: {exc}") from None
