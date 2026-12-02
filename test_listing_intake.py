"""Regression checks for the local-vision, text-only pricing handoff."""
import io
import json
import unittest
from unittest.mock import patch

import torch

import intake_agent as agent
from listing_models import Vision
from listing_app import DEFAULT_THRESHOLDS, read_thresholds


def paired_session(probability):
    vision = Vision.__new__(Vision)
    vision.labels = {"type": ["sweater", "hoodie", "top", "dress", "skirt", "jacket"]}
    for name in ("pattern", "colors", "pilling", "condition", "cut", "stains", "stain_severity"):
        vision.labels[name] = ["example"]
    probabilities = [probability] + [(1 - probability)/5]*5
    logits = {name:[0.] for name in vision.labels}
    logits["type"] = torch.tensor(probabilities).log().tolist()
    session = agent.Intake()
    session.photos = [{"id":pid, "hint":side, "origin":"clip", "scores":{}, "_logits":logits,
                       "data":b"PRIVATE_IMAGE_SENTINEL"} for pid,side in (("p1","front"), ("p2","back"))]
    vision.update_pair(session.photos)
    return session


def response():
    return {"pricing_record": {k:{"value":"unknown","evidence":"unknown"} for k in agent.FIELDS},
            "view_corrections":[], "topic":"type", "question":"Could you confirm the garment type?"}


class PricingIntakeTests(unittest.TestCase):
    def test_one_side_answer_resolves_a_two_photo_pair(self):
        for answer, first, second in [("front", "front", "back"), ("Photo 1 is the back.", "back", "front")]:
            with self.subTest(answer=answer):
                session = agent.Intake()
                session.photos = [{"id":pid,"hint":"possible_detail","origin":"clip","scores":{}} for pid in ("p1","p2")]
                question = agent.interpret(session, response())
                session.answer(question["topic"], question["message"], answer)
                self.assertTrue(agent.apply_view_corrections(session, response()))
                self.assertEqual([(p["hint"],p["origin"]) for p in session.photos], [(first,"user"),(second,"paired")])
                self.assertFalse(agent.apply_view_corrections(session, response()))
                self.assertNotIn(agent.interpret(session, response())["topic"], ("front","back"))
                session.photos.append({"id":"p3","hint":"detail","origin":"user","scores":{}})
                self.assertTrue(agent.apply_view_corrections(session, response()))
                self.assertEqual(session.photos[1]["hint"], "possible_detail")

    def test_do_not_infer_over_explicit_same_side_detail_or_missing_view(self):
        for hint, source, unavailable in [("front","user",False),("detail","clip",False),("possible_detail","clip",True)]:
            with self.subTest(hint=hint):
                session = agent.Intake()
                session.photos = [{"id":"p1","hint":"front","origin":"user","scores":{}},
                                  {"id":"p2","hint":hint,"origin":source,"scores":{}}]
                reply = response()
                if unavailable:
                    session.add_note("I have no photo of the back.")
                    reply["extra_view_availability"]={"back":{"state":"unavailable","evidence":"n1"}}
                self.assertFalse(agent.apply_view_corrections(session,reply))
                self.assertNotIn("back",[p["hint"] for p in session.photos])

    def test_only_photo_goes_to_review_without_requesting_another(self):
        session = agent.Intake()
        session.photos = [{"id":"p1", "hint":"uncertain", "origin":"clip", "scores":{}}]
        session.add_note("I only have this photo and can't supply any more.")
        reply = response()
        reply["extra_view_availability"] = {s:{"state":"unavailable","evidence":"n1"} for s in ("front","back")}
        self.assertEqual(agent.interpret(session, reply)["status"], "review")
        session.answer("back", "Any update?", "I can send a back photo now.")
        reply["extra_view_availability"]["back"] = {"state":"available","evidence":"a1"}
        session.photos[0].update(hint="front", origin="user")
        self.assertEqual(agent.interpret(session, reply)["topic"], "back")

    def test_available_uploads_can_be_relabelled_before_review(self):
        session = agent.Intake()
        session.photos = [{"id":pid,"hint":"front","origin":"clip","scores":{}} for pid in ("p1","p2")]
        session.add_note("No more back photos are available.")
        reply = response()
        reply["extra_view_availability"] = {"back":{"state":"unavailable","evidence":"n1"}}
        first = agent.interpret(session, reply)
        self.assertIn("already sent", first["message"])
        session.answer("back", first["message"], "I can't identify it.")
        self.assertEqual(agent.interpret(session, response())["status"], "review")
        session.photos[1].update(hint="back", origin="user")
        self.assertEqual(agent.interpret(session, response())["topic"], "type")

    def test_unavailable_side_needs_valid_evidence(self):
        session = agent.Intake()
        session.photos = [{"id":"p1","hint":"front","origin":"user","scores":{}}]
        session.answer("holes","Any holes?","No")
        for ref in ("a1","invalid"):
            reply = response()
            reply["extra_view_availability"] = {"back":{"state":"unavailable","evidence":ref}}
            result = agent.interpret(session, reply)
            self.assertEqual((result["status"],result["topic"]), ("ask","back"))

    def test_thresholds_use_the_original_scores(self):
        scores = {"front_back":{"front":.88,"back":.12}, "three_views":{"brand":.93}}
        self.assertEqual(Vision.view_hint(scores,.70,.70), "uncertain")
        self.assertEqual(Vision.view_hint(scores,.70,.95), "front")
        self.assertEqual(Vision.view_hint(scores,.90,.70), "detail")
        session = paired_session(.80)
        vision = Vision.__new__(Vision)
        vision.labels = {k:["example"] for k in session.photos[0]["_logits"]}
        vision.labels["type"] = ["sweater","hoodie","top","dress","skirt","jacket"]
        for threshold,accepted in ((.79,True),(.81,False)):
            vision.update_pair(session.photos, threshold)
            self.assertEqual(agent.pricing_clues(session)["type"]["accepted"],accepted)
        with self.assertRaises(ValueError):
            read_thresholds({"thresholds":{**DEFAULT_THRESHOLDS,"side":49}}, None)

    def test_volunteered_details_and_later_corrections(self):
        session = paired_session(.20)
        session.photos[0]["scores"].clear()
        session.answer("type","What type?", "It's Nike, regular fit and has no holes.")
        reply = response()
        rows = reply["pricing_record"]
        for field,value in {"brand":"Nike","cut":"regular","holes":"None"}.items():
            rows[field] = {"value":value,"evidence":"a1"}
        self.assertEqual(agent.interpret(session,reply)["topic"], "type")
        session.answer("type","What type?", "A hoodie, actually Puma, no stains or pilling.")
        for field,value in {"type":"hoodie","brand":"Puma","stains":"No","pilling":"5"}.items():
            rows[field] = {"value":value,"evidence":"a2"}
        final = agent.interpret(session,reply)
        self.assertEqual(final["predictor_input"], {"brand":"Puma","cut":"regular","holes":"None",
                                                   "type":"hoodie","stains":"No","pilling":"5"})
        rows["brand"] = {"value":"Nike","evidence":"a1"}
        self.assertEqual(agent.interpret(session,reply)["predictor_input"]["brand"], "Puma")

    def test_only_text_and_structured_results_leave_the_machine(self):
        session = paired_session(.2)
        fake = {"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":json.dumps(response())}]}}]}
        with patch.object(agent, "urlopen", return_value=io.BytesIO(json.dumps(fake).encode())) as send:
            agent.request_turn(session, agent.MODEL, "test")
        body = send.call_args.args[0].data
        parts = json.loads(body)["contents"][0]["parts"]
        self.assertEqual(len(parts), 1)
        self.assertEqual(set(parts[0]), {"text"})
        context = json.loads(parts[0]["text"])
        self.assertEqual(set(context), {"views","pricing_candidates","notes","answers","previous_claims"})
        self.assertEqual(set(context["views"][0]), {"id","hint","origin"})
        self.assertNotIn(b"PRIVATE_IMAGE_SENTINEL", body)

    def test_confidence_and_seller_override(self):
        high = paired_session(.90)
        first = agent.interpret(high, response())
        self.assertEqual(first["evidence"]["type"]["value"], "sweater")
        self.assertNotEqual(first["topic"], "type")
        for answer,wanted in (("yes","sweater"), ("No, it's a hoodie","hoodie")):
            session = paired_session(.20)
            reply = response()
            reply["pricing_record"]["type"] = {"value":"sweater","evidence":"clip"}
            first = agent.interpret(session, reply)
            self.assertEqual(first["topic"], "type")
            self.assertIsNone(first["attributes"]["type"])
            self.assertIn("sweater", first["message"].lower())
            session.answer("type", first["message"], answer, first["candidate"])
            reply["pricing_record"]["type"] = {"value":wanted,"evidence":"a1"}
            final = agent.interpret(session, reply, finish=True)
            self.assertEqual(final["predictor_input"]["type"], wanted)
            self.assertEqual(set(final["predictor_input"]),set(agent.FIELDS))
            self.assertEqual(final["evidence"]["type"]["source"], "user")

    def test_holes_come_from_seller(self):
        session = paired_session(.91)
        reply = response()
        reply["pricing_record"]["holes"] = {"value":"None","evidence":"clip"}
        self.assertEqual(agent.interpret(session, reply)["topic"], "holes")
        session.add_note("No holes.")
        reply["pricing_record"]["holes"] = {"value":"None","evidence":"n1"}
        self.assertEqual(agent.interpret(session, reply, finish=True)["predictor_input"]["holes"], "None")


if __name__ == "__main__":
    unittest.main()
