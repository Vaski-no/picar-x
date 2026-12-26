"""Safe Ackermann mobility, ultrasonic/cliff reflex guard, and room-sweep controller."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, List, Optional, Protocol, Sequence

from .config import PatrolConfig
from .dreame_map import ApartmentMap, WorldPose
from .vision_imx500 import Detection, TagObservation

logger = logging.getLogger(__name__)


class CarHardware(Protocol):
    def forward(self, speed: int) -> None: ...
    def backward(self, speed: int) -> None: ...
    def stop(self) -> None: ...
    def set_dir_servo_angle(self, value: float) -> None: ...
    def set_cam_pan_angle(self, value: float) -> None: ...
    def set_cam_tilt_angle(self, value: float) -> None: ...
    def get_distance(self) -> float: ...
    def get_grayscale_data(self) -> List[float]: ...
    def get_cliff_status(self, gm_val_list: List[float]) -> bool: ...
    def reset(self) -> None: ...


class SimulatedCar:
    """In-memory mock of ``picarx.Picarx`` for dry runs and unit tests."""

    def __init__(self, distance_cm: float = 120.0, cliff: bool = False):
        self.distance_cm = distance_cm
        self.cliff = cliff
        self.speed = 0
        self.direction = 0  # +1 forward, -1 backward, 0 stop
        self.dir_angle = 0.0
        self.cam_pan = 0.0
        self.cam_tilt = 0.0
        self.history: List[str] = []

    def forward(self, speed: int) -> None:
        self.speed = speed
        self.direction = 1 if speed > 0 else 0
        self.history.append(f"forward:{speed}")

    def backward(self, speed: int) -> None:
        self.speed = speed
        self.direction = -1 if speed > 0 else 0
        self.history.append(f"backward:{speed}")

    def stop(self) -> None:
        self.speed = 0
        self.direction = 0
        self.history.append("stop")

    def set_dir_servo_angle(self, value: float) -> None:
        self.dir_angle = max(-30.0, min(30.0, float(value)))
        self.history.append(f"steer:{self.dir_angle:.1f}")

    def set_cam_pan_angle(self, value: float) -> None:
        self.cam_pan = max(-90.0, min(90.0, float(value)))
        self.history.append(f"pan:{self.cam_pan:.1f}")

    def set_cam_tilt_angle(self, value: float) -> None:
        self.cam_tilt = max(-35.0, min(65.0, float(value)))
        self.history.append(f"tilt:{self.cam_tilt:.1f}")

    def get_distance(self) -> float:
        return self.distance_cm

    def get_grayscale_data(self) -> List[float]:
        return [100.0, 100.0, 100.0] if self.cliff else [1200.0, 1200.0, 1200.0]

    def get_cliff_status(self, gm_val_list: List[float]) -> bool:
        return self.cliff or any(v <= 300.0 for v in gm_val_list)

    def reset(self) -> None:
        self.stop()
        self.set_dir_servo_angle(0)
        self.set_cam_pan_angle(0)
        self.set_cam_tilt_angle(0)

    def close(self) -> None:
        self.reset()
        self.history.append("close")


# Documented SunFounder 2.1.x / robot_hat STM32 ADC poisoning signature
# (occurs if ADC objects existed before reset_mcu()).
ADC_POISONED_VALUES = (2571, 3085, 3599)


@dataclass
class SafetyStatus:
    distance_cm: float = 999.0
    obstacle_blocked: bool = False
    cliff_detected: bool = False
    moving_forward: bool = False
    adc_poisoned: bool = False


class SafetyNavigator:
    """Wraps PiCar-X hardware with a 20 Hz obstacle/cliff guard and Ackermann primitives."""

    def __init__(
        self,
        car: CarHardware,
        config: PatrolConfig,
        apartment_map: Optional[ApartmentMap] = None,
    ):
        self.car = car
        self.config = config
        self.apartment_map = apartment_map

        self._lock = threading.Lock()
        # robot_hat.I2C does not lock SMBus across threads; keep I2C and ultrasonic GPIO serialized separately
        self._i2c_lock = threading.RLock()
        self._ultrasonic_lock = threading.Lock()
        self._running = False
        self._safety_thread: Optional[threading.Thread] = None
        self._adc_poison_warned = False

        self.safety = SafetyStatus()
        self._last_grayscale: List[float] = []
        self._pan_angle: float = 0.0
        self._tilt_angle: float = float(config.default_head_tilt)
        self._turn_toggle: int = 1

        # Localization state on Dreame map
        self.current_pose: Optional[WorldPose] = (
            apartment_map.charger_position if apartment_map else None
        )
        self.current_room: str = self._infer_initial_room()
        self.last_tag_id: Optional[int] = None
        self.last_tag_time: float = 0.0

    def _infer_initial_room(self) -> str:
        if self.apartment_map and self.apartment_map.charger_position:
            rm = self.apartment_map.room_at(
                self.apartment_map.charger_position.x_mm,
                self.apartment_map.charger_position.y_mm,
            )
            if rm:
                return rm.name
        if self.apartment_map and self.apartment_map.patrol_rooms():
            return self.apartment_map.patrol_rooms()[0].name
        return "Living Room"

    def set_apartment_map(self, apartment_map: ApartmentMap) -> None:
        with self._lock:
            self.apartment_map = apartment_map
            if self.current_pose is None and apartment_map.charger_position:
                self.current_pose = apartment_map.charger_position
                self.current_room = self._infer_initial_room()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        with self._i2c_lock:
            self.car.reset()
        self.set_camera_pose(0.0, self.config.default_head_tilt)
        self._safety_thread = threading.Thread(
            target=self._safety_loop, name="picarx-safety", daemon=True
        )
        self._safety_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._safety_thread and self._safety_thread.is_alive():
            self._safety_thread.join(timeout=1.5)
        with self._lock:
            self.safety.moving_forward = False
        # SunFounder 2.1.x added Picarx.close() to cleanly release ultrasonic GPIO pins
        with self._i2c_lock:
            if hasattr(self.car, "close"):
                self.car.close()
            else:
                self.car.reset()

    def _read_filtered_distance(self) -> float:
        """Read ultrasonic distance with a 2-ping confirmation for close readings.

        DC motor startup on PiCar-X can induce a single-sample EMI glitch (e.g., 96 cm -> 6 cm
        in 35 ms). Requiring a confirming ping ~25 ms later eliminates phantom stops while
        preserving sub-50 ms reaction time for real walls and furniture.
        """
        with self._ultrasonic_lock:
            try:
                first = float(self.car.get_distance())
            except Exception:
                return -1.0

            if 0 < first <= self.config.stop_distance_cm:
                time.sleep(0.025)
                try:
                    second = float(self.car.get_distance())
                except Exception:
                    return first
                if second > self.config.stop_distance_cm:
                    logger.debug(
                        "Rejected single-sample ultrasonic glitch (%.1f cm -> %.1f cm)",
                        first,
                        second,
                    )
                    return second
                if second > 0:
                    return min(first, second)
            return first

    def poll_sensors_once(self) -> SafetyStatus:
        """Read ultrasonic + grayscale sensors once and enforce safety stop if needed."""
        raw_dist = self._read_filtered_distance()

        adc_poisoned = False
        gs: List[float] = []
        with self._i2c_lock:
            try:
                gs = list(self.car.get_grayscale_data())
                if len(gs) == 3 and tuple(int(round(v)) for v in gs) == ADC_POISONED_VALUES:
                    adc_poisoned = True
                    cliff = False
                    if not self._adc_poison_warned:
                        self._adc_poison_warned = True
                        logger.warning(
                            "Detected poisoned Robot HAT grayscale ADC values %s; ignoring cliff check until MCU reset.",
                            gs,
                        )
                elif self.config.enable_cliff_guard:
                    cliff = bool(self.car.get_cliff_status(gs))
                else:
                    cliff = False
            except Exception:
                cliff = False

        with self._lock:
            if raw_dist > 0:
                self.safety.distance_cm = raw_dist
            if gs:
                self._last_grayscale = gs
            self.safety.adc_poisoned = adc_poisoned
            self.safety.cliff_detected = cliff
            self.safety.obstacle_blocked = (
                0 < self.safety.distance_cm <= self.config.stop_distance_cm
            )
            should_halt = self.safety.moving_forward and (
                self.safety.obstacle_blocked or self.safety.cliff_detected
            )
            if should_halt:
                self.safety.moving_forward = False

        if should_halt:
            logger.warning(
                "Safety reflex triggered! distance=%.1f cm cliff=%s grayscale=%s -> emergency stop",
                self.safety.distance_cm,
                cliff,
                gs,
            )
            with self._i2c_lock:
                self.car.stop()
                if cliff:
                    # Brief pull-back from stair/drop edge
                    self.car.set_dir_servo_angle(0)
                    self.car.backward(self.config.reverse_speed)
            if cliff:
                time.sleep(0.25)
                with self._i2c_lock:
                    self.car.stop()

        return self.get_safety_status()

    def _safety_loop(self) -> None:
        active_period = 1.0 / max(2.0, self.config.safety_poll_hz)
        idle_period = 1.0
        while self._running:
            self.poll_sensors_once()
            with self._lock:
                moving = self.safety.moving_forward
            # Poll fast only while moving; keep idle I2C traffic gentle for Robot HAT STM32 stability
            sleep_for = active_period if moving else idle_period
            end_t = time.monotonic() + sleep_for
            while self._running and time.monotonic() < end_t:
                with self._lock:
                    if not moving and self.safety.moving_forward:
                        break
                time.sleep(min(0.05, max(0.0, end_t - time.monotonic())))

    def get_safety_status(self) -> SafetyStatus:
        with self._lock:
            return SafetyStatus(
                distance_cm=self.safety.distance_cm,
                obstacle_blocked=self.safety.obstacle_blocked,
                cliff_detected=self.safety.cliff_detected,
                moving_forward=self.safety.moving_forward,
                adc_poisoned=self.safety.adc_poisoned,
            )

    def emergency_stop(self) -> None:
        with self._lock:
            self.safety.moving_forward = False
        with self._i2c_lock:
            self.car.stop()

    def set_camera_pose(self, pan_deg: float, tilt_deg: float) -> None:
        pan = max(-90.0, min(90.0, float(pan_deg)))
        tilt = max(-35.0, min(65.0, float(tilt_deg)))
        self._pan_angle = pan
        self._tilt_angle = tilt
        with self._i2c_lock:
            self.car.set_cam_pan_angle(pan)
            self.car.set_cam_tilt_angle(tilt)

    def on_apriltag_observed(self, tag: TagObservation) -> Optional[str]:
        """Snap PiCar-X's pose/room onto Goomba's Dreame map when a known AprilTag is seen."""
        with self._lock:
            apt = self.apartment_map
        if not apt:
            return None
        anchor = apt.tag_anchors.get(tag.tag_id)
        if not anchor:
            return None
        with self._lock:
            self.current_pose = anchor.pose
            self.current_room = anchor.room_name
            self.last_tag_id = tag.tag_id
            self.last_tag_time = tag.timestamp
        logger.info("AprilTag #%d localized PiCar-X in %s", tag.tag_id, anchor.room_name)
        return anchor.room_name

    def safe_forward(
        self,
        duration_s: float,
        speed: Optional[int] = None,
        steer_angle: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Drive forward safely; returns False if stopped early by obstacle/cliff/cancel."""
        status = self.poll_sensors_once()
        if status.obstacle_blocked or status.cliff_detected:
            logger.info(
                "safe_forward blocked before moving: distance=%.1f cm obstacle=%s cliff=%s grayscale=%s",
                status.distance_cm,
                status.obstacle_blocked,
                status.cliff_detected,
                self._last_grayscale,
            )
            return False

        spd = speed if speed is not None else self.config.cruise_speed
        logger.info("Driving forward (speed=%d, steer=%.1f, duration=%.2fs, dist=%.1f cm)", spd, steer_angle, duration_s, status.distance_cm)
        with self._i2c_lock:
            self.car.set_dir_servo_angle(steer_angle)
            with self._lock:
                self.safety.moving_forward = True
            self.car.forward(spd)

        deadline = time.time() + max(0.0, duration_s)
        completed = True
        try:
            # Brief settle delay so DC motor startup inrush doesn't immediately glitch HC-SR04
            settle_end = min(deadline, time.time() + 0.08)
            while time.time() < settle_end:
                if cancel_event and cancel_event.is_set():
                    completed = False
                    break
                time.sleep(0.02)
            while completed and time.time() < deadline:
                if cancel_event and cancel_event.is_set():
                    completed = False
                    break
                cur = self.poll_sensors_once()
                if cur.obstacle_blocked or cur.cliff_detected:
                    completed = False
                    break
                time.sleep(0.05)
        finally:
            with self._lock:
                self.safety.moving_forward = False
            with self._i2c_lock:
                self.car.stop()
                self.car.set_dir_servo_angle(0)
        return completed

    def safe_backward(
        self,
        duration_s: float,
        speed: Optional[int] = None,
        steer_angle: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        spd = speed if speed is not None else self.config.reverse_speed
        logger.info("Driving backward (speed=%d, steer=%.1f, duration=%.2fs)", spd, steer_angle, duration_s)
        with self._lock:
            self.safety.moving_forward = False
        with self._i2c_lock:
            self.car.set_dir_servo_angle(steer_angle)
            self.car.backward(spd)
        deadline = time.time() + max(0.0, duration_s)
        try:
            while time.time() < deadline:
                if cancel_event and cancel_event.is_set():
                    break
                time.sleep(0.05)
        finally:
            with self._i2c_lock:
                self.car.stop()
                self.car.set_dir_servo_angle(0)

    def k_turn_escape(
        self,
        direction: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Ackermann 3-point K-turn to escape corners or obstacles."""
        turn_dir = direction if direction in (-1, 1) else self._turn_toggle
        self._turn_toggle *= -1
        # Step 1: Reverse while steering opposite to swing nose around
        self.safe_backward(duration_s=0.65, steer_angle=-28.0 * turn_dir, cancel_event=cancel_event)
        if cancel_event and cancel_event.is_set():
            return
        # Step 2: Pull forward steering into open space
        self.safe_forward(
            duration_s=0.65,
            speed=self.config.turn_speed,
            steer_angle=28.0 * turn_dir,
            cancel_event=cancel_event,
        )

    def sweep_room(
        self,
        pan_angles: Sequence[float] = (-75.0, -35.0, 0.0, 35.0, 75.0),
        tilt_angle: Optional[float] = None,
        pause_s: Optional[float] = None,
        on_step: Optional[Callable[[float], bool]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Pan camera across the room to let IMX500 + Frigate scan ~180 degrees.

        If ``on_step(pan_deg)`` returns True, sweep terminates early (e.g. target found).
        """
        tilt = float(tilt_angle if tilt_angle is not None else self.config.default_head_tilt)
        wait = float(pause_s if pause_s is not None else self.config.patrol_sweep_pause_s)
        logger.info("Sweeping camera (pan=%s, tilt=%.0f)", list(pan_angles), tilt)
        self.emergency_stop()
        found_early = False
        for pan in pan_angles:
            if cancel_event and cancel_event.is_set():
                break
            self.set_camera_pose(pan, tilt)
            # Sleep in small slices so cancellation is responsive
            end_t = time.time() + wait
            while time.time() < end_t:
                if cancel_event and cancel_event.is_set():
                    break
                time.sleep(0.05)
            if on_step and on_step(pan):
                found_early = True
                break
        if not found_early:
            self.set_camera_pose(0.0, tilt)
        return found_early

    def track_detection_step(
        self,
        det: Detection,
        frame_width: int,
        frame_height: int,
        follow_drive: bool = True,
    ) -> None:
        """One closed-loop pan/tilt + optional Ackermann follow step toward a Detection."""
        cx, cy = det.center
        err_x = (cx - frame_width / 2.0) / max(1.0, frame_width / 2.0)  # [-1, +1]
        err_y = (cy - frame_height / 2.0) / max(1.0, frame_height / 2.0)

        new_pan = self._pan_angle + err_x * 10.0
        new_tilt = self._tilt_angle - err_y * 8.0
        self.set_camera_pose(new_pan, new_tilt)

        if not follow_drive:
            return

        status = self.poll_sensors_once()
        # Keep a polite buffer from the person (~safe_distance_cm + 20 cm)
        if status.cliff_detected or status.obstacle_blocked or status.distance_cm <= (self.config.safe_distance_cm + 20.0):
            self.emergency_stop()
            return

        steer = max(-28.0, min(28.0, new_pan * 0.6))
        with self._i2c_lock:
            self.car.set_dir_servo_angle(steer)
            with self._lock:
                self.safety.moving_forward = True
            self.car.forward(self.config.turn_speed)
