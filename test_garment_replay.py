"""Regression checks for the grader's replay, outcome scoring and privacy boundaries."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import Mock, patch

import evaluate
import intake_agent
import listing_app
import logbook
import pipeline


def turn(status, topic="none"):
    return {"status": status, "topic": topic, "message": "Confirm the view?", "session": "local", "turn": 1,
            "telemetry": {"tokens": 7, "cost_eur": .001, "usage": {"gemini_calls": 1},
                          "stage_seconds": {"gemini": .1}, "outputs": {"intake": {"attributes": {}}}}}


class GarmentReplayTests(unittest.TestCase):
    def test_seller_correction_only_after_real_question_and_usage_accumulates(self):
        with patch.object(pipeline, "advance", side_effect=[turn("ask", "back"), turn("complete")]) as advance:
            result = pipeline.run(pipeline.DEMO)
        initial, correction = advance.call_args_list
        self.assertTrue(all(set(photo) == {"data"} for photo in initial.args[0]["photos"]))
        self.assertNotIn("expected", initial.args[0])
        self.assertEqual(correction.args[0]["roles"], {"p1": "front", "p2": "back"})
        self.assertIs(initial.kwargs["sessions"], correction.kwargs["sessions"])
        self.assertEqual((result["turns"], result["tokens"], result["cost_eur"]), (2, 14, .002))

    def test_case_must_stay_inside_eval_inputs(self):
        with self.assertRaises(ValueError):
            pipeline.load_case("eval/inputs/../../.env")

    def test_empty_answers_end_in_review_without_automatic_price(self):
        case = ([{"data": "photo"}], "", {}, {})
        with patch.object(pipeline, "load_case", return_value=case), patch.object(
            pipeline, "advance", side_effect=[turn("ask", "back"), turn("review")]) as advance:
            pipeline.run("test")
        self.assertTrue(advance.call_args.args[0]["finish"])

    def test_technical_error_is_not_a_correct_refusal(self):
        case = {"id": "test", "kind": "out_of_scope", "input": "test", "expected": "out_of_scope", "baseline": ""}
        with patch.object(pipeline, "run", side_effect=RuntimeError("test failure")):
            row = evaluate.score(case)
        self.assertFalse(row["correct"])
        self.assertIsNone(row["baseline_correct"])
        self.assertEqual(row["product"], "error")

    def test_quota_failure_links_evaluation_to_one_safe_request_log(self):
        case = {"id": "test", "kind": "normal", "input": pipeline.DEMO, "expected": "50-100", "baseline": ""}
        quota = HTTPError("https://example.invalid", 429, "private provider detail", {}, None)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "LOG_DIR": folder, "GEMINI_API_KEY": "test", "GRADIO_ANALYTICS_ENABLED": "False"
        }), patch.object(logbook, "LOG_DIR", Path(folder)), patch.object(listing_app, "models") as models, patch.object(
            intake_agent, "urlopen", side_effect=quota
        ):
            vision = Mock(versions={"view": "test"})
            vision.inspect.return_value = ("front", {"front_back": {"front": .8, "back": .2},
                                                    "three_views": {"brand": .1}}, {})
            models.return_value = (vision, Mock(version="test"))
            row = evaluate.score(case, logged=True)
            record, = logbook._read("requests")
            self.assertEqual(logbook.validate(record), [])
            self.assertEqual((row["product"], row["correct"], row["request_id"]), ("error", False, record["id"]))
            self.assertEqual(record["error"], {"stage": "gemini", "type": "RuntimeError", "http_status": 429})
            self.assertEqual(record["features"]["photo_count"], 2)
            self.assertIsNone(record["outputs"]["pricing"])
            self.assertFalse(record["review"])
            self.assertFalse(record["usage_complete"])
            self.assertEqual(record["usage"]["gemini_calls"], 1)
            self.assertNotIn("private provider detail", json.dumps(record))

    def test_failed_later_turn_keeps_measured_usage(self):
        with patch.object(logbook, "log_request", side_effect=lambda record: record) as save:
            with self.assertRaises(RuntimeError):
                with logbook.request_attempt("Studio intake") as turns:
                    turns.extend([{"tokens": 31, "cost_eur": .001, "usage": {"gemini_calls": 1}},
                                  {"active_stage": "gemini", "usage_pending": True, "usage": {"gemini_calls": 1}}])
                    raise RuntimeError("private seller text")
            record = save.call_args.args[0]
            self.assertEqual((record["turns"], record["tokens"], record["cost_eur"]), (2, 31, .001))
            self.assertEqual(record["usage"]["gemini_calls"], 2)
            self.assertNotIn("private seller text", json.dumps(record))


if __name__ == "__main__":
    unittest.main()
