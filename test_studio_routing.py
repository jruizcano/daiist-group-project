"""Provider selection, pricing hand-off, and truthful measurements for the live demo."""
import os
import unittest
from unittest.mock import Mock, patch

import intake_agent
import listing_app
import openai_intake
import pipeline


class RoutingTests(unittest.TestCase):
    def test_openai_photo_path_never_constructs_clip_and_sticks_to_session(self):
        usage = {"promptTokenCount": 8, "candidatesTokenCount": 2, "totalTokenCount": 10, "cachedInputTokens": 0}
        reply = {"pricing_record": {k: {"evidence": "unknown", "value": "unknown"} for k in intake_agent.FIELDS},
                 "view_corrections": [], "topic": "brand", "question": "What brand is on the label?"}
        reply["pricing_record"]["type"] = {"evidence": "n1", "value": "skirt"}
        photos, note, _, _ = pipeline.load_case("eval/inputs/G11/case.json")
        for provider in ("gemini", "openai"):
            observed = {"type": "skirt", "cut": "regular", "pilling": "unknown", "stains": "unknown"}
            images = [({**observed, "view": side}, usage) for side in ("back", "front")]
            session = {}
            pricer = Mock(version="test", log_attributes=lambda values: values)
            pricer.estimate.return_value = {"amount": 75, "currency": "SEK", "band": "50-100", "rule": "Midpoint."}
            transport = intake_agent if provider == "gemini" else openai_intake
            with self.subTest(provider=provider), patch.dict(os.environ, {"OPEN_AI_KEY": "test", "GEMINI_API_KEY": "test"}), \
                    patch.object(listing_app, "models", side_effect=AssertionError("CLIP was loaded")), \
                    patch.object(listing_app, "pricing_model", return_value=pricer), \
                    patch.object(openai_intake, "classify_photo", side_effect=images) as classify, \
                    patch.object(transport, "request_turn", return_value=(reply, usage)):
                r = listing_app.advance({"photos": photos, "text": note, "provider": provider,
                                         "classifier": "openai"}, sessions=session)
                self.assertEqual(r["status"], "ask")
                t = r["telemetry"]
                self.assertEqual(t["tokens"], 30)
                self.assertGreater(t["cost_eur"], 0)
                self.assertEqual(t["features"], {"photo_count": 2})
                self.assertNotIn("view_clip", t["versions"])
                self.assertIn("openai_vision", t["versions"])
                next_turn = {"session": r["session"], "turn": r["turn"], "finish": True}
                with self.assertRaisesRegex(ValueError, "new garment"):
                    listing_app.advance({**next_turn, "classifier": "clip"}, sessions=session)
                result = listing_app.advance(next_turn, sessions=session)
                self.assertEqual(result["status"], "complete")
                self.assertEqual(result["price"]["band"], "50-100")
                self.assertEqual(result["telemetry"]["tokens"], 10)
                self.assertEqual(classify.call_count, 2)
