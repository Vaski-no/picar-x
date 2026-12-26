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

    def test_imx500_model_resolution_and_box_coercion(self) -> None:
        import tempfile
        from types import SimpleNamespace
        from picarx_patrol.vision_imx500 import (
            check_imx500_firmware_installed,
            coerce_box_tuple,
            resolve_imx500_model_path,
        )

        self.assertEqual(coerce_box_tuple((10.4, 20.1, 30, 40)), (10, 20, 30, 40))
        self.assertEqual(coerce_box_tuple(SimpleNamespace(x=1, y=2, width=3, height=4)), (1, 2, 3, 4))

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "models"
            model_dir.mkdir()
            ssd = model_dir / "imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"
            ssd.write_bytes(b"fake-rpk")

            # Missing configured yolo11n should fall back to installed ssd_mobilenetv2
            resolved = resolve_imx500_model_path(str(model_dir / "imx500_network_yolo11n_pp.rpk"), search_dir=model_dir)
            self.assertEqual(resolved, ssd)

            fw_dir = Path(tmp) / "fw"
            fw_dir.mkdir()
            self.assertFalse(check_imx500_firmware_installed(fw_dir))
            (fw_dir / "imx500_loader.fpk").write_bytes(b"l")
            (fw_dir / "imx500_firmware.fpk.zst").write_bytes(b"m")
            self.assertTrue(check_imx500_firmware_installed(fw_dir))

    def test_camera_rotation_180_sets_flips(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("CAMERA_ROTATION=180\n", encoding="utf-8")
            old = {k: os.environ.pop(k, None) for k in ("CAMERA_ROTATION", "CAMERA_HFLIP", "CAMERA_VFLIP")}
            try:
                cfg = PatrolConfig.from_env(env_path=env_file, simulate=True)
                self.assertTrue(cfg.camera_hflip)
                self.assertTrue(cfg.camera_vflip)
            finally:
                for k, v in old.items():
                    os.environ.pop(k, None)
                    if v is not None:
                        os.environ[k] = v

    def test_ultrasonic_single_emi_glitch_rejected(self) -> None:
        class GlitchyCar(SimulatedCar):
            def __init__(self, readings):
                super().__init__(distance_cm=96.0)
                self._readings = list(readings)

            def get_distance(self) -> float:
                return self._readings.pop(0) if self._readings else 96.0

        # Single 6.0 cm EMI spike followed by 94.0 cm confirmation -> NOT blocked
        car_glitch = GlitchyCar([6.0, 94.0])
        nav = SafetyNavigator(car=car_glitch, config=self.cfg, apartment_map=self.apt)
        st = nav.poll_sensors_once()
        self.assertFalse(st.obstacle_blocked)
        self.assertAlmostEqual(st.distance_cm, 94.0, places=1)

        # Two consecutive close readings (15.0 cm, 14.0 cm) -> BLOCKED
        car_real = GlitchyCar([15.0, 14.0])
        nav2 = SafetyNavigator(car=car_real, config=self.cfg, apartment_map=self.apt)
        st2 = nav2.poll_sensors_once()
        self.assertTrue(st2.obstacle_blocked)
        self.assertAlmostEqual(st2.distance_cm, 14.0, places=1)

    def test_stuck_detection_stops_when_distance_unchanged(self) -> None:
        cfg = PatrolConfig(
            simulate=True,
            stop_distance_cm=24.0,
            stuck_check_window_s=0.35,
            stuck_distance_delta_cm=2.5,
        )
        # Constant distance (~80 cm) -> should detect stuck and abort safe_forward early
        stuck_car = SimulatedCar(distance_cm=80.0)
        nav = SafetyNavigator(car=stuck_car, config=cfg, apartment_map=self.apt)
        ok = nav.safe_forward(duration_s=1.5)
        self.assertFalse(ok)
        self.assertTrue(nav.get_safety_status().stuck_detected)

        # Decreasing distance (moving toward wall) -> should complete without triggering stuck
        class MovingCar(SimulatedCar):
            def __init__(self) -> None:
                super().__init__(distance_cm=140.0)
                self._d = 140.0

            def get_distance(self) -> float:
                self._d = max(50.0, self._d - 3.0)
                return self._d

        moving_car = MovingCar()
        nav2 = SafetyNavigator(car=moving_car, config=cfg, apartment_map=self.apt)
        ok2 = nav2.safe_forward(duration_s=0.6)
        self.assertTrue(ok2)
        self.assertFalse(nav2.get_safety_status().stuck_detected)

    def test_smooth_servo_ramping(self) -> None:
        cfg = PatrolConfig(simulate=False, servo_step_deg=10.0, servo_step_delay_s=0.001)
        car = SimulatedCar(distance_cm=120.0)
        nav = SafetyNavigator(car=car, config=cfg, apartment_map=self.apt)
        nav.set_camera_pose(40.0, 12.0, smooth=True)
        pan_cmds = [h for h in car.history if h.startswith("pan:")]
        self.assertGreaterEqual(len(pan_cmds), 4)
        self.assertEqual(pan_cmds[-1], "pan:40.0")

    def test_low_pwm_motor_scaling(self) -> None:
        class FakePwmPin:
            def __init__(self) -> None:
                self.values = []

            def pulse_width_percent(self, val: int) -> None:
                self.values.append(val)

        class PwmCar(SimulatedCar):
            def __init__(self) -> None:
                super().__init__(distance_cm=150.0)
                self.motor_speed_pins = [FakePwmPin(), FakePwmPin()]

        car = PwmCar()
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        nav.safety.moving_forward = True
        nav._drive_motors("forward", speed=12, steer_angle=0.0)
        # speed=12 -> 28 + 12*0.55 = 34.6 -> 35% PWM (well below Picarx's 56% floor!)
        self.assertEqual(car.motor_speed_pins[0].values[-1], 35)
        self.assertEqual(car.motor_speed_pins[1].values[-1], 35)

    def test_lock_on_face_step(self) -> None:
        car = SimulatedCar(distance_cm=150.0)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        initial_tilt = nav._tilt_angle

        # 1. Standing person clipped at top of frame (no face detected yet) -> tilts UP
        person_clipped = Detection(label="person", confidence=0.9, x=220, y=5, width=200, height=450)
        locked = nav.lock_on_face_step(person_clipped, None, frame_width=640, frame_height=480)
        self.assertFalse(locked)
        self.assertGreater(nav._tilt_angle, initial_tilt)

        # 2. Face detected upper-right -> pans right (+) and tilts up (+)
        prev_pan, prev_tilt = nav._pan_angle, nav._tilt_angle
        face_ur = Detection(label="face", confidence=0.9, x=460, y=60, width=80, height=80)
        locked2 = nav.lock_on_face_step(person_clipped, face_ur, frame_width=640, frame_height=480)
        self.assertFalse(locked2)
        self.assertGreater(nav._pan_angle, prev_pan)
        self.assertGreater(nav._tilt_angle, prev_tilt)

        # 3. Centered face within deadzone -> locked=True and holds steady
        face_center = Detection(label="face", confidence=0.9, x=280, y=200, width=80, height=80)
        prev_pan, prev_tilt = nav._pan_angle, nav._tilt_angle
        locked3 = nav.lock_on_face_step(person_clipped, face_center, frame_width=640, frame_height=480)
        self.assertTrue(locked3)
        self.assertEqual(nav._pan_angle, prev_pan)
        self.assertEqual(nav._tilt_angle, prev_tilt)

    def test_battery_curve_and_median_smoothing(self) -> None:
        from picarx_patrol.navigator import battery_voltage_to_percent

        self.assertEqual(battery_voltage_to_percent(8.40), 100)
        self.assertEqual(battery_voltage_to_percent(8.30), 100)
        self.assertEqual(battery_voltage_to_percent(7.70), 65)
        self.assertEqual(battery_voltage_to_percent(7.15), 20)
        self.assertEqual(battery_voltage_to_percent(6.40), 0)
        self.assertEqual(battery_voltage_to_percent(5.90), 0)

        car = SimulatedCar(distance_cm=120.0, battery_voltage=7.70)
        nav = SafetyNavigator(car=car, config=self.cfg, apartment_map=self.apt)
        v1 = nav.read_battery_voltage()
        self.assertAlmostEqual(v1 or 0.0, 7.70, places=2)
        self.assertEqual(nav.get_safety_status().battery_percent, 65)

        # Single momentary motor-sag dip (7.00 V) followed by normal 7.68 V -> median stays ~7.68 V
        car.battery_voltage = 7.00
        nav.read_battery_voltage()
        car.battery_voltage = 7.68
        v3 = nav.read_battery_voltage()
        self.assertAlmostEqual(v3 or 0.0, 7.68, places=2)

        # Out-of-range glitch (0.0 V when HAT off / I2C glitch) is ignored
        car.battery_voltage = 0.0
        v4 = nav.read_battery_voltage()
        self.assertAlmostEqual(v4 or 0.0, 7.68, places=2)


if __name__ == "__main__":
    unittest.main()
