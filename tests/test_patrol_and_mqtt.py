"""Unit tests for PatrolEngine, Norwegian/English search & STT parsing, and Frigate MQTT."""

import json
from pathlib import Path
import tempfile
import time
import unittest

from picarx_patrol.config import PatrolConfig
from picarx_patrol.dreame_map import load_apartment_map_from_file
from picarx_patrol.ha_mqtt import (
    HomeAssistantMqttBridge,
    parse_frigate_mqtt_message,
    parse_voice_command,
)
from picarx_patrol.navigator import SafetyNavigator, SimulatedCar
from picarx_patrol.patrol import PatrolEngine, SightingsStore, resolve_search_target
from picarx_patrol.vision_imx500 import Detection, VisionService

SAMPLE_MAP = Path(__file__).resolve().parent.parent / "config" / "goomba_map_sample.json"


class MockMqttClient:
    def __init__(self) -> None:
        self.subscribed = []
        self.published = []

    def subscribe(self, topic: str) -> None:
        self.subscribed.append(topic)

    def publish(self, topic: str, payload, retain: bool = False) -> None:
        self.published.append((topic, payload, retain))


class TestPatrolAndMqtt(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.apt = load_apartment_map_from_file(SAMPLE_MAP)
        self.cfg = PatrolConfig(
            simulate=True,
            data_dir=Path(self.tmpdir.name),
            patrol_sweep_pause_s=0.01,
        )
        self.car = SimulatedCar(distance_cm=150.0)
        self.nav = SafetyNavigator(car=self.car, config=self.cfg, apartment_map=self.apt)
        self.vision = VisionService(simulate=True)
        self.store = SightingsStore(Path(self.tmpdir.name) / "sightings.json")
        self.engine = PatrolEngine(
            config=self.cfg,
            apartment_map=self.apt,
            vision=self.vision,
            navigator=self.nav,
            sightings=self.store,
        )

    def tearDown(self) -> None:
        self.engine.stop_active_task()
        self.tmpdir.cleanup()

    def test_norwegian_and_english_target_resolution(self) -> None:
        q1 = resolve_search_target("Finn mobilen")
        self.assertEqual(q1.coco_label, "cell phone")

        q2 = resolve_search_target("Hvor er katten?")
        self.assertEqual(q2.coco_label, "cat")

        q3 = resolve_search_target("Finn Erik")
        self.assertEqual(q3.identity_name, "Erik")
        self.assertEqual(q3.coco_label, "person")

    def test_voice_command_parser(self) -> None:
        self.assertEqual(parse_voice_command("unavailable")[0], "ignore")
        self.assertEqual(parse_voice_command("Stopp bilen")[0], "stop")
        self.assertEqual(parse_voice_command("Patruljer leiligheten")[0], "patrol_all")
        self.assertEqual(parse_voice_command("Sjekk kjøkkenet"), ("patrol_room", {"room": "Kitchen"}))
        self.assertEqual(parse_voice_command("Finn fjernkontrollen"), ("search_and_find", {"target": "fjernkontrollen"}))
        self.assertEqual(parse_voice_command("Følg meg")[0], "follow_person")

    def test_frigate_mqtt_parsing(self) -> None:
        # 1. Frigate 0.16+ real-time face recognition update
        face_payload = json.dumps({
            "type": "face",
            "id": "evt1",
            "camera": "picarx",
            "name": "Erik",
            "score": 0.94,
        })
        parsed = parse_frigate_mqtt_message("frigate/tracked_object_update", face_payload)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["identity"], "Erik")
        self.assertEqual(parsed["label"], "person")

        # 2. Frigate events with sub_label
        evt_payload = json.dumps({
            "after": {
                "id": "evt2",
                "camera": "picarx",
                "label": "person",
                "top_score": 0.91,
                "sub_label": ["Anna", 0.89],
            }
        })
        parsed2 = parse_frigate_mqtt_message("frigate/events", evt_payload)
        self.assertIsNotNone(parsed2)
        assert parsed2 is not None
        self.assertEqual(parsed2["identity"], "Anna")

        # 3. Ignore other cameras
        other_cam = json.dumps({"after": {"camera": "front_door", "label": "person"}})
        self.assertIsNone(parse_frigate_mqtt_message("frigate/events", other_cam))

    def test_ha_discovery_and_frigate_face_search(self) -> None:
        mock_mqtt = MockMqttClient()
        bridge = HomeAssistantMqttBridge(self.cfg, self.engine, mqtt_client=mock_mqtt)
        bridge.start()

        # Verify HA discovery topics include Goomba's 5 patrol rooms
        room_cfg = [
            json.loads(p)
            for t, p, _ in mock_mqtt.published
            if t == "homeassistant/select/picarx_target_room/config"
        ]
        self.assertEqual(len(room_cfg), 1)
        self.assertEqual(
            set(room_cfg[0]["options"]),
            {"Living Room", "Hallway", "Kitchen", "Master Bedroom", "Secondary Bedroom"},
        )

        # Simulate Frigate recognizing "Erik" on the picarx camera stream
        bridge.handle_message(
            "frigate/tracked_object_update",
            json.dumps({"type": "face", "id": "e1", "camera": "picarx", "name": "Erik", "score": 0.95}),
        )

        # Now trigger search via Norwegian STT
        bridge.handle_message("picarx/stt", "Finn Erik")
        time.sleep(0.25)

        found_events = [json.loads(p) for t, p, _ in mock_mqtt.published if t == "picarx/event/found"]
        self.assertTrue(found_events, "Expected picarx/event/found to be published when Erik is matched via Frigate")
        self.assertEqual(found_events[0]["identity"], "Erik")
        self.assertEqual(found_events[0]["source"], "frigate")

    def test_imx500_object_search(self) -> None:
        mock_mqtt = MockMqttClient()
        bridge = HomeAssistantMqttBridge(self.cfg, self.engine, mqtt_client=mock_mqtt)
        bridge.start()

        self.vision.inject_simulated_state(
            detections=[Detection(label="cell phone", confidence=0.88, x=200, y=200, width=40, height=70)]
        )
        bridge.handle_message("picarx/cmd/search_target", "mobil")
        time.sleep(0.25)

        found_events = [json.loads(p) for t, p, _ in mock_mqtt.published if t == "picarx/event/found"]
        self.assertTrue(found_events)
        self.assertEqual(found_events[0]["label"], "cell phone")
        self.assertEqual(found_events[0]["source"], "imx500")

    def test_person_hold_waits_for_frigate_face_id(self) -> None:
        import threading

        self.cfg.face_hold_seconds = 1.5
        mock_mqtt = MockMqttClient()
        bridge = HomeAssistantMqttBridge(self.cfg, self.engine, mqtt_client=mock_mqtt)
        bridge.start()

        # IMX500 spots an unidentified person while searching for "sao"
        self.vision.inject_simulated_state(
            detections=[Detection(label="person", confidence=0.85, x=220, y=120, width=160, height=260)]
        )

        # Frigate recognizes "sao" ~0.35s later while the car holds the camera steady
        def _send_face() -> None:
            time.sleep(0.35)
            bridge.handle_message(
                "frigate/tracked_object_update",
                json.dumps({"type": "face", "id": "f1", "camera": "picarx", "name": "sao", "score": 0.92}),
            )

        t = threading.Thread(target=_send_face, daemon=True)
        t.start()
        bridge.handle_message("picarx/cmd/search_target", "sao")
        t.join(timeout=2.0)
        time.sleep(0.4)

        found_events = [json.loads(p) for t, p, _ in mock_mqtt.published if t == "picarx/event/found"]
        self.assertTrue(found_events, "Expected face-hold to catch delayed Frigate face ID for 'sao'")
        self.assertEqual(found_events[0]["identity"], "sao")
        self.assertEqual(found_events[0]["source"], "frigate")

    def test_battery_ha_mqtt_discovery_and_state(self) -> None:
        self.car.battery_voltage = 7.70
        self.nav.read_battery_voltage()

        mock_mqtt = MockMqttClient()
        bridge = HomeAssistantMqttBridge(self.cfg, self.engine, mqtt_client=mock_mqtt)
        bridge.start()

        bat_cfg = [
            json.loads(p)
            for t, p, _ in mock_mqtt.published
            if t == "homeassistant/sensor/picarx_battery/config"
        ]
        volt_cfg = [
            json.loads(p)
            for t, p, _ in mock_mqtt.published
            if t == "homeassistant/sensor/picarx_battery_voltage/config"
        ]
        self.assertEqual(len(bat_cfg), 1)
        self.assertEqual(bat_cfg[0]["device_class"], "battery")
        self.assertEqual(bat_cfg[0]["unit_of_measurement"], "%")
        self.assertEqual(len(volt_cfg), 1)
        self.assertEqual(volt_cfg[0]["device_class"], "voltage")
        self.assertEqual(volt_cfg[0]["unit_of_measurement"], "V")

        pct_msgs = [p for t, p, r in mock_mqtt.published if t == "picarx/state/battery_pct" and r]
        v_msgs = [p for t, p, r in mock_mqtt.published if t == "picarx/state/battery_v" and r]
        self.assertEqual(pct_msgs[-1], "65")
        self.assertEqual(v_msgs[-1], "7.70")

        low_cfg = [
            json.loads(p)
            for t, p, _ in mock_mqtt.published
            if t == "homeassistant/binary_sensor/picarx_low_battery/config"
        ]
        self.assertEqual(len(low_cfg), 1)
        self.assertEqual(low_cfg[0]["device_class"], "battery")

    def test_low_battery_notification_hysteresis_and_critical_stop(self) -> None:
        self.cfg.ha_notify_service = "persistent_notification/create,notify.mobile_app_phone"
        mock_mqtt = MockMqttClient()
        sent = []

        def fake_notify(svc, title, msg, notif_id):
            sent.append((svc, title, msg, notif_id))
            return True

        bridge = HomeAssistantMqttBridge(
            self.cfg, self.engine, mqtt_client=mock_mqtt, ha_notifier=fake_notify
        )
        bridge.start()

        # Drop to 20% (7.15 V) -> fires low battery notification once across both services
        self.car.battery_voltage = 7.15
        self.nav.read_battery_voltage()
        alert1 = self.engine.check_battery_alerts()
        self.assertIsNotNone(alert1)
        assert alert1 is not None
        self.assertEqual(alert1["level"], "low")
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0][0], "persistent_notification/create")
        self.assertEqual(sent[1][0], "notify.mobile_app_phone")

        # Repeat check at 19% -> hysteresis suppresses duplicate notification
        self.assertIsNone(self.engine.check_battery_alerts())
        self.assertEqual(len(sent), 2)

        # Drop to critical (~7% at 6.85 V) while patrolling -> triggers critical alert & stops patrol
        self.engine._mode = "patrol_all"
        self.nav._battery_samples.clear()
        self.car.battery_voltage = 6.85
        self.nav.read_battery_voltage()
        alert2 = self.engine.check_battery_alerts()
        self.assertIsNotNone(alert2)
        assert alert2 is not None
        self.assertEqual(alert2["level"], "critical")
        self.assertEqual(self.engine.mode, "idle")
        self.assertEqual(len(sent), 4)

        # Recharge to 80% (7.92 V) -> clears low_battery and dismisses persistent notification
        self.nav._battery_samples.clear()
        self.car.battery_voltage = 7.92
        self.nav.read_battery_voltage()
        alert3 = self.engine.check_battery_alerts()
        self.assertIsNotNone(alert3)
        assert alert3 is not None
        self.assertEqual(alert3["level"], "recovered")
        self.assertEqual(sent[-1][0], "persistent_notification/dismiss")
        self.assertFalse(self.engine.get_status()["low_battery"])


if __name__ == "__main__":
    unittest.main()
