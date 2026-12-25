"""Unit tests for SafetyNavigator, IMX500 tensor parsing, and VisionService HTTP."""

import json
from pathlib import Path
import time
import unittest
import urllib.request

from picarx_patrol.config import PatrolConfig
from picarx_patrol.dreame_map import load_apartment_map_from_file
from picarx_patrol.navigator import SafetyNavigator, SimulatedCar
from picarx_patrol.vision_imx500 import (
    COCO_LABELS,
    Detection,
    TagObservation,
    VisionService,
    parse_imx500_detection_outputs,
)

SAMPLE_MAP = Path(__file__).resolve().parent.parent / "config" / "goomba_map_sample.json"


class TestNavigatorAndVision(unittest.TestCase):
    def setUp(self) -> None:
        self.apt = load_apartment_map_from_file(SAMPLE_MAP)
        self.cfg = PatrolConfig(
            simulate=True,
            stop_distance_cm=25.0,
            safe_distance_cm=40.0,
            patrol_sweep_pause_s=0.02,
        )

    def test_safety_blocks_forward_on_obstacle(self) -> None:
        car = SimulatedCar(distance_cm=15.0)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        ok = nav.safe_forward(duration_s=0.3)
        self.assertFalse(ok)
        self.assertTrue(nav.get_safety_status().obstacle_blocked)
        self.assertEqual(car.direction, 0)

    def test_safety_blocks_forward_on_cliff(self) -> None:
        car = SimulatedCar(distance_cm=150.0, cliff=True)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        ok = nav.safe_forward(duration_s=0.3)
        self.assertFalse(ok)
        self.assertTrue(nav.get_safety_status().cliff_detected)

    def test_adc_poisoning_guard_and_21x_close(self) -> None:
        class PoisonedCar(SimulatedCar):
            def get_grayscale_data(self):
                return [2571.0, 3085.0, 3599.0]

        car = PoisonedCar(distance_cm=150.0, cliff=True)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        status = nav.poll_sensors_once()
        self.assertTrue(status.adc_poisoned)
        self.assertFalse(status.cliff_detected)

        nav.stop()
        self.assertIn("close", car.history)

    def test_apriltag_snaps_room_and_pose(self) -> None:
        car = SimulatedCar(distance_cm=150.0)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        room = nav.on_apriltag_observed(TagObservation(tag_id=4, center_x=320.0, center_y=240.0, pixel_size=80.0))
        self.assertEqual(room, "Kitchen")
        self.assertEqual(nav.current_room, "Kitchen")
        self.assertEqual(nav.last_tag_id, 4)

    def test_k_turn_and_sweep(self) -> None:
        car = SimulatedCar(distance_cm=150.0)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        seen_pans = []
        nav.sweep_room(pan_angles=(-60.0, 0.0, 60.0), pause_s=0.01, on_step=lambda p: (seen_pans.append(p), False)[1])
        self.assertEqual(seen_pans, [-60.0, 0.0, 60.0])

    def test_parse_imx500_yolo_outputs(self) -> None:
        # Simulate YOLO11n pixel-scaled xyxy outputs: [x0, y0, x1, y1]
        outputs = (
            [[[64.0, 128.0, 320.0, 384.0], [10.0, 10.0, 50.0, 50.0]]],
            [[0.88, 0.20]],
            [[0, 15]],  # person, cat (cat below threshold)
        )

        def fake_conv(coords):
            # coords are normalized [y0, x0, y1, x1]
            y0, x0, y1, x1 = coords
            return (int(x0 * 640), int(y0 * 480), int((x1 - x0) * 640), int((y1 - y0) * 480))

        dets = parse_imx500_detection_outputs(
            outputs,
            labels=COCO_LABELS,
            threshold=0.45,
            convert_coords=fake_conv,
            bbox_order="xy",
            bbox_normalization=True,
            input_size=(640, 640),
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].label, "person")
        self.assertAlmostEqual(dets[0].confidence, 0.88, places=2)
        self.assertEqual(dets[0].x, 64)

    def test_vision_http_endpoints(self) -> None:
        vision = VisionService(simulate=True, stream_host="127.0.0.1", stream_port=19091, fps=5)
        vision.set_map_png_provider(lambda: self.apt.render_overlay_png())
        vision.start(start_http=True)
        try:
            vision.inject_simulated_state(
                detections=[Detection(label="cat", confidence=0.91, x=100, y=100, width=80, height=60)]
            )
            with urllib.request.urlopen("http://127.0.0.1:19091/detections.json", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["backend"], "simulated")
            self.assertEqual(data["detections"][0]["label"], "cat")

            with urllib.request.urlopen("http://127.0.0.1:19091/snapshot.jpg", timeout=3) as resp:
                jpg = resp.read()
            self.assertTrue(jpg.startswith(b"\xff\xd8"))

            with urllib.request.urlopen("http://127.0.0.1:19091/patrol_map.png", timeout=3) as resp:
                png = resp.read()
            self.assertTrue(png.startswith(b"\x89PNG"))
        finally:
            vision.stop()


if __name__ == "__main__":
    unittest.main()
