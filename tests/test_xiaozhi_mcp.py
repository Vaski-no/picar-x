"""Unit tests for the XiaoZhi ESP32-S3 MCP-over-WebSocket bridge."""

import json
from pathlib import Path
import tempfile
import unittest

from picarx_patrol.config import PatrolConfig
from picarx_patrol.dreame_map import load_apartment_map_from_file
from picarx_patrol.navigator import SafetyNavigator, SimulatedCar
from picarx_patrol.patrol import PatrolEngine, SightingsStore
from picarx_patrol.vision_imx500 import Detection, VisionService
from picarx_patrol.xiaozhi_mcp import XiaozhiMcpBridge, redact_mcp_url

SAMPLE_MAP = Path(__file__).resolve().parent.parent / "config" / "goomba_map_sample.json"


class TestXiaozhiMcpBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.apt = load_apartment_map_from_file(SAMPLE_MAP)
        self.cfg = PatrolConfig(
            simulate=True,
            data_dir=Path(self.tmpdir.name),
            patrol_sweep_pause_s=0.01,
        )
        self.car = SimulatedCar(distance_cm=140.0, battery_voltage=7.85)
        self.nav = SafetyNavigator(car=self.car, config=self.cfg, apartment_map=self.apt)
        self.nav.read_battery_voltage()
        self.vision = VisionService(simulate=True)
        self.store = SightingsStore(Path(self.tmpdir.name) / "sightings.json")
        self.engine = PatrolEngine(
            config=self.cfg,
            apartment_map=self.apt,
            vision=self.vision,
            navigator=self.nav,
            sightings=self.store,
        )
        self.bridge = XiaozhiMcpBridge(
            config=self.cfg,
            engine=self.engine,
            vision_describer=lambda _jpg, q: f"Mock VLM saw a coffee mug for '{q}'",
        )

    def tearDown(self) -> None:
        self.engine.stop_active_task()
        self.tmpdir.cleanup()

    def test_redact_mcp_url_hides_jwt_token(self) -> None:
        url = "wss://api.xiaozhi.me/mcp/?token=eyJhbGciOiJFUzI1NiJ9.secret.sig"
        redacted = redact_mcp_url(url)
        self.assertNotIn("eyJhbGciOiJFUzI1NiJ9", redacted)
        self.assertIn("api.xiaozhi.me/mcp/", redacted)
        self.assertIn("token=%2A%2A%2A", redacted)

    def test_mcp_handshake_and_tools_list(self) -> None:
        init_reply = self.bridge.handle_jsonrpc_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            )
        )
        assert init_reply is not None
        init_data = json.loads(init_reply)
        self.assertEqual(init_data["id"], 1)
        self.assertEqual(init_data["result"]["serverInfo"]["name"], "picarx-patrol")
        self.assertIn("tools", init_data["result"]["capabilities"])

        # Notification must not emit a response
        notif_reply = self.bridge.handle_jsonrpc_message(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        self.assertIsNone(notif_reply)

        # Ping
        ping_reply = json.loads(
            self.bridge.handle_jsonrpc_message(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})) or "{}"
        )
        self.assertEqual(ping_reply["result"], {})

        # tools/list
        list_reply = json.loads(
            self.bridge.handle_jsonrpc_message(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
            or "{}"
        )
        names = {t["name"] for t in list_reply["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "picar_status",
                "picar_patrol",
                "picar_find",
                "picar_follow",
                "picar_stop",
                "picar_look",
                "picar_move",
            },
        )

    def test_mcp_tools_status_patrol_find_look_move_stop(self) -> None:
        # 1. picar_status includes battery and 5 patrol rooms
        st_raw = self.bridge.handle_jsonrpc_message(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "picar_status", "arguments": {}},
                }
            )
        )
        assert st_raw is not None
        st_res = json.loads(st_raw)["result"]
        self.assertFalse(st_res["isError"])
        st_payload = json.loads(st_res["content"][0]["text"])
        self.assertEqual(st_payload["battery_voltage"], 7.85)
        self.assertEqual(len(st_payload["patrol_rooms"]), 5)

        # 2. picar_patrol accepts Norwegian room synonym ("kjøkkenet" -> Kitchen)
        pat_res = self.bridge.call_tool("picar_patrol", {"room": "kjøkkenet"})
        self.assertFalse(pat_res["isError"])
        self.assertEqual(json.loads(pat_res["content"][0]["text"])["room"], "Kitchen")

        # 3. picar_stop returns to idle
        stop_res = self.bridge.call_tool("picar_stop", {})
        self.assertFalse(stop_res["isError"])
        self.assertEqual(self.engine.mode, "idle")

        # 4. picar_look pans camera, returns IMX500 detections + VLM answer
        self.vision.inject_simulated_state(
            detections=[Detection(label="cup", confidence=0.92, x=200, y=180, width=60, height=70)]
        )
        look_res = self.bridge.call_tool("picar_look", {"pan": 30, "tilt": 15, "question": "What is on the table?"})
        self.assertFalse(look_res["isError"])
        look_payload = json.loads(look_res["content"][0]["text"])
        self.assertEqual(look_payload["detections"][0]["label"], "cup")
        self.assertIn("coffee mug", look_payload["vision_answer"])
        self.assertAlmostEqual(self.nav._pan_angle, 30.0, places=1)

        # 5. picar_move runs safe_backward cleanly
        mv_res = self.bridge.call_tool("picar_move", {"direction": "backward", "duration_s": 0.3})
        self.assertFalse(mv_res["isError"])
        self.assertTrue(json.loads(mv_res["content"][0]["text"])["completed"])

        # 6. Invalid room returns isError=True
        bad_room = self.bridge.call_tool("picar_patrol", {"room": "Balcony"})
        self.assertTrue(bad_room["isError"])

    def test_picar_find_and_status_report_found_result_and_newest_sightings(self) -> None:
        from unittest.mock import patch
        from picarx_patrol.patrol import Sighting

        # Seed 6 older sightings so newest-first sorting is tested against the [:5] slice
        for idx in range(6):
            self.store.record(
                Sighting(
                    label=f"old_item_{idx}",
                    room="Hallway",
                    confidence=0.8,
                    source="imx500",
                    timestamp=1000.0 + idx,
                )
            )

        self.cfg.gemini_api_key = "fake-key"
        self.cfg.vlm_min_interval_s = 0.0
        self.vision.start(start_http=False)
        try:
            with patch(
                "picarx_patrol.patrol.verify_target_with_vlm",
                return_value=(True, 1.0, "A Pikachu plush toy is clearly visible.", "gemini"),
            ):
                find_res = self.bridge.call_tool("picar_find", {"target": "Pikachu", "wait_s": 2.0})
                self.assertFalse(find_res["isError"])
                find_payload = json.loads(find_res["content"][0]["text"])
                self.assertEqual(find_payload["status"], "found")
                self.assertEqual(find_payload["result"]["target"], "Pikachu")
                self.assertIn("Pikachu plush toy", find_payload["result"]["summary"])

                # Subsequent picar_status must also show last_search_result and Pikachu at index 0 of recent_sightings
                st_res = self.bridge.call_tool("picar_status", {})
                st_payload = json.loads(st_res["content"][0]["text"])
                self.assertTrue(st_payload["last_search_result"]["found"])
                self.assertEqual(st_payload["last_search_result"]["target"], "Pikachu")
                self.assertEqual(st_payload["recent_sightings"][0]["label"], "Pikachu")
        finally:
            self.vision.stop()


if __name__ == "__main__":
    unittest.main()
