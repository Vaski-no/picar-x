"""Unit tests for Google Gemini Vision (and OpenAI fallback) custom object search."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from picarx_patrol.config import PatrolConfig
from picarx_patrol.dreame_map import load_apartment_map_from_file
from picarx_patrol.navigator import SafetyNavigator, SimulatedCar
from picarx_patrol.patrol import PatrolEngine, SightingsStore, resolve_search_target
from picarx_patrol.vision_imx500 import VisionService
from picarx_patrol.vlm_vision import (
    describe_frame_with_gemini,
    extract_gemini_text,
    verify_target_with_gemini,
)

SAMPLE_MAP = Path(__file__).resolve().parent.parent / "config" / "goomba_map_sample.json"


class TestVlmVision(unittest.TestCase):
    def test_extract_gemini_text_skips_thought_parts_and_strips_fences(self) -> None:
        resp = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "internal reasoning"},
                            {"text": '```json\n{"found": true, "confidence": 0.91, "summary": "Pikachu plushie"}\n```'},
                        ]
                    }
                }
            ]
        }
        extracted = extract_gemini_text(resp)
        parsed = json.loads(extracted)
        self.assertTrue(parsed["found"])
        self.assertEqual(parsed["summary"], "Pikachu plushie")

    def test_verify_target_with_gemini_uses_header_auth_and_inline_data(self) -> None:
        captured = {}

        def fake_post(url, body, headers, timeout_s):
            captured["url"] = url
            captured["body"] = body
            captured["headers"] = headers
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "found": True,
                                            "confidence": 0.93,
                                            "summary": "Yellow Pikachu plushie sitting on the sofa",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

        found, conf, summary = verify_target_with_gemini(
            b"\xff\xd8\xff\xe0fakejpeg",
            "picachu",
            api_key="test-google-key",
            model="gemini-3.5-flash-lite",
            post_fn=fake_post,
        )
        self.assertTrue(found)
        self.assertAlmostEqual(conf, 0.93, places=2)
        self.assertIn("Pikachu plushie", summary)
        self.assertIn("gemini-3.5-flash-lite:generateContent", captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "test-google-key")
        self.assertNotIn("test-google-key", captured["url"])
        parts = captured["body"]["contents"][0]["parts"]
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/jpeg")

    def test_describe_frame_with_gemini(self) -> None:
        def fake_post(url, body, headers, timeout_s):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "I see a yellow Pikachu plushie next to a pillow."}]}}
                ]
            }

        ans = describe_frame_with_gemini(
            b"\xff\xd8\xff\xe0fakejpeg",
            "Do you see Pikachu?",
            api_key="test-google-key",
            post_fn=fake_post,
        )
        self.assertEqual(ans, "I see a yellow Pikachu plushie next to a pillow.")

    def test_patrol_search_finds_pikachu_via_gemini_and_rate_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            apt = load_apartment_map_from_file(SAMPLE_MAP)
            cfg = PatrolConfig(
                simulate=True,
                data_dir=Path(tmp),
                gemini_api_key="fake-gemini-key",
                gemini_vision_model="gemini-3.5-flash-lite",
                vlm_min_interval_s=10.0,
            )
            car = SimulatedCar(distance_cm=150.0)
            nav = SafetyNavigator(car=car, config=cfg, apartment_map=apt)
            vision = VisionService(simulate=True)
            vision.start(start_http=False)
            store = SightingsStore(Path(tmp) / "sightings.json")
            engine = PatrolEngine(cfg, apt, vision, nav, sightings=store)
            try:
                query = resolve_search_target("picachu")
                self.assertTrue(query.use_vlm_fallback)

                calls = []

                def fake_vlm(jpeg, target, config):
                    calls.append((target, config.gemini_vision_model))
                    return (True, 0.92, "Pikachu plushie on the couch", "gemini")

                with patch("picarx_patrol.patrol.verify_target_with_vlm", side_effect=fake_vlm):
                    # First check invokes Gemini and returns a sighting
                    hit = engine._matches_query(query, allow_vlm=True)
                    self.assertIsNotNone(hit)
                    assert hit is not None
                    self.assertEqual(hit.source, "gemini")
                    self.assertEqual(hit.label, "picachu")
                    self.assertEqual(hit.identity, "Pikachu plushie on the couch")
                    self.assertEqual(len(calls), 1)

                    # Second immediate check is rate-limited (no extra API call)
                    hit2 = engine._matches_query(query, allow_vlm=True)
                    self.assertIsNone(hit2)
                    self.assertEqual(len(calls), 1)

                    # allow_vlm=False (face-lock loop) never calls Gemini
                    engine._last_vlm_call_t = 0.0
                    hit3 = engine._matches_query(query, allow_vlm=False)
                    self.assertIsNone(hit3)
                    self.assertEqual(len(calls), 1)
            finally:
                vision.stop()


if __name__ == "__main__":
    unittest.main()
