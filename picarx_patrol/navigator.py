"""Safe Ackermann mobility, ultrasonic/cliff reflex guard, and room-sweep controller."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from statistics import median
import threading
import time
from typing import Any, Callable, Deque, List, Optional, Protocol, Sequence

from .config import PatrolConfig
from .dreame_map import ApartmentMap, WorldPose
from .vision_imx500 import Detection, TagObservation

logger = logging.getLogger(__name__)

# Piecewise-linear 2S 18650 Li-ion discharge curve under Pi 4B + AI Camera load
# (SunFounder Robot HAT battery LEDs: >7.6 V = 2 LEDs, >7.15 V = 1 LED, <=7.15 V = 0 LEDs)
_BATTERY_2S_CURVE = (
    (6.40, 0),
    (6.80, 5),
    (7.15, 20),
    (7.40, 40),
    (7.70, 65),
    (8.00, 85),
    (8.30, 100),
)


def battery_voltage_to_percent(voltage_v: float) -> int:
    """Convert a 2S 18650 pack voltage (V) to an estimated charge percentage (0..100)."""
    v = float(voltage_v)
    if v <= _BATTERY_2S_CURVE[0][0]:
        return 0
    if v >= _BATTERY_2S_CURVE[-1][0]:
        return 100
    for (v0, p0), (v1, p1) in zip(_BATTERY_2S_CURVE, _BATTERY_2S_CURVE[1:]):
        if v <= v1:
            frac = (v - v0) / (v1 - v0)
            return int(round(p0 + frac * (p1 - p0)))
    return 100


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

    def __init__(
        self,
        distance_cm: float = 120.0,
        cliff: bool = False,
        battery_voltage: float = 7.95,
    ):
        self.distance_cm = distance_cm
        self.cliff = cliff
        self.battery_voltage = battery_voltage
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

    def get_battery_voltage(self) -> float:
        return float(self.battery_voltage)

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
    stuck_detected: bool = False
    battery_voltage: Optional[float] = None
    battery_percent: Optional[int] = None


class SafetyNavigator:
    """Wraps PiCar-X hardware with obstacle/cliff/stuck guards and smooth Ackermann primitives."""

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

        # Robot HAT battery ADC ("A4" with 3x divider), lazily initialized after Picarx() reset_mcu()
        self._battery_adc: Any = None
        self._battery_adc_unavailable = False
        self._battery_samples: Deque[float] = deque(maxlen=3)
        self._last_battery_poll: float = 0.0
        self._battery_poll_interval_s: float = 15.0

        self.safety = SafetyStatus()
        self._last_grayscale: List[float] = []
        self._steer_angle: float = 0.0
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

    def read_battery_voltage(self) -> Optional[float]:
        """Read Robot HAT battery pack voltage (A4 * 3) with median smoothing and I2C locking."""
        raw_v: Optional[float] = None
        with self._i2c_lock:
            try:
                if hasattr(self.car, "get_battery_voltage"):
                    raw_v = float(self.car.get_battery_voltage())
                elif not self._battery_adc_unavailable:
                    if self._battery_adc is None:
                        from robot_hat import ADC  # type: ignore

                        self._battery_adc = ADC("A4")
                    raw_v = float(self._battery_adc.read_voltage()) * 3.0
            except ImportError as exc:
                self._battery_adc_unavailable = True
                logger.debug("robot_hat ADC unavailable: %s", exc)
                return self.get_safety_status().battery_voltage
            except Exception as exc:
                logger.debug("Battery ADC read error: %s", exc)
                return self.get_safety_status().battery_voltage

        self._last_battery_poll = time.monotonic()
        if raw_v is None or raw_v < 0.5 or raw_v > 10.5:
            return self.get_safety_status().battery_voltage

        self._battery_samples.append(raw_v)
        smoothed = round(float(median(self._battery_samples)), 2)
        pct = battery_voltage_to_percent(smoothed)
        with self._lock:
            self.safety.battery_voltage = smoothed
            self.safety.battery_percent = pct
        return smoothed

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        with self._i2c_lock:
            self.car.reset()
        self.read_battery_voltage()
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
            if cliff:
                logger.warning(
                    "Cliff reflex triggered! grayscale=%s (dist=%.1f cm) -> emergency stop & pull-back",
                    gs,
                    self.safety.distance_cm,
                )
            else:
                logger.warning(
                    "Obstacle reflex triggered! ultrasonic=%.1f cm (<= %.0f cm) -> emergency stop",
                    self.safety.distance_cm,
                    self.config.stop_distance_cm,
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
            now = time.monotonic()
            elapsed = now - self._last_battery_poll
            # Read battery voltage while stationary (avoids motor-inrush sag) or every 30s if continuously moving
            if (not moving and elapsed >= self._battery_poll_interval_s) or elapsed >= 30.0:
                self.read_battery_voltage()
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
                stuck_detected=self.safety.stuck_detected,
                battery_voltage=self.safety.battery_voltage,
                battery_percent=self.safety.battery_percent,
            )

    def emergency_stop(self) -> None:
        with self._lock:
            self.safety.moving_forward = False
        with self._i2c_lock:
            self.car.stop()

    def _effective_servo_delay(self) -> float:
        if self.config.simulate:
            return 0.0
        return max(0.0, float(self.config.servo_step_delay_s))

    def set_steer_angle(
        self,
        angle_deg: float,
        smooth: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Steer front wheels smoothly toward ``angle_deg``."""
        target = max(-30.0, min(30.0, float(angle_deg)))
        step = max(0.5, float(self.config.servo_step_deg))
        delay = self._effective_servo_delay() if smooth else 0.0

        if not smooth or delay <= 0.0 or abs(target - self._steer_angle) <= step:
            self._steer_angle = target
            with self._i2c_lock:
                self.car.set_dir_servo_angle(target)
            return

        cur = self._steer_angle
        while abs(target - cur) > step:
            if cancel_event and cancel_event.is_set():
                break
            cur += step if target > cur else -step
            self._steer_angle = cur
            with self._i2c_lock:
                self.car.set_dir_servo_angle(cur)
            time.sleep(delay)
        self._steer_angle = target
        with self._i2c_lock:
            self.car.set_dir_servo_angle(target)

    def set_camera_pose(
        self,
        pan_deg: float,
        tilt_deg: float,
        smooth: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Move pan/tilt servos smoothly toward ``(pan_deg, tilt_deg)``."""
        target_pan = max(-90.0, min(90.0, float(pan_deg)))
        target_tilt = max(-35.0, min(65.0, float(tilt_deg)))
        step = max(0.5, float(self.config.servo_step_deg))
        delay = self._effective_servo_delay() if smooth else 0.0

        max_delta = max(abs(target_pan - self._pan_angle), abs(target_tilt - self._tilt_angle))
        if not smooth or delay <= 0.0 or max_delta <= step:
            self._pan_angle = target_pan
            self._tilt_angle = target_tilt
            with self._i2c_lock:
                self.car.set_cam_pan_angle(target_pan)
                self.car.set_cam_tilt_angle(target_tilt)
            return

        steps = max(1, int(round(max_delta / step)))
        start_pan = self._pan_angle
        start_tilt = self._tilt_angle
        for i in range(1, steps + 1):
            if cancel_event and cancel_event.is_set():
                return
            frac = i / float(steps)
            cur_pan = start_pan + (target_pan - start_pan) * frac
            cur_tilt = start_tilt + (target_tilt - start_tilt) * frac
            self._pan_angle = cur_pan
            self._tilt_angle = cur_tilt
            with self._i2c_lock:
                self.car.set_cam_pan_angle(cur_pan)
                self.car.set_cam_tilt_angle(cur_tilt)
            time.sleep(delay)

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

    def _drive_motors(self, direction: str, speed: int, steer_angle: float = 0.0) -> None:
        """Drive motors with true low-PWM support below SunFounder Picarx's 50% floor.

        ``picarx.Picarx.set_motor_speed()`` maps any non-zero speed to ``int(speed/2) + 50``
        (50%-100% PWM), which is still brisk on smooth wood floors. For ``0 < speed < 40`` on
        real hardware, we let ``Picarx`` set motor directions (and give a brief 60 ms 50% kick
        to break static friction), then drop PWM duty to ``28%..50%`` preserving Ackermann
        differential scaling.
        """
        spd = max(0, min(100, int(speed)))
        if spd == 0:
            with self._i2c_lock:
                self.car.stop()
            return

        with self._i2c_lock:
            if direction == "forward":
                self.car.forward(spd)
            else:
                self.car.backward(spd)

        # On real Picarx hardware, apply gentle sub-50% PWM when speed < 40
        motor_pins = getattr(self.car, "motor_speed_pins", None)
        if motor_pins and len(motor_pins) >= 2 and spd < 40:
            base_pwm = max(28.0, min(50.0, 28.0 + spd * 0.55))
            abs_ang = min(30.0, abs(float(steer_angle)))
            scale = (100.0 - abs_ang) / 100.0 if abs_ang > 0 else 1.0
            if direction == "forward":
                left_pwm = base_pwm * scale if steer_angle > 0 else base_pwm
                right_pwm = base_pwm * scale if steer_angle < 0 else base_pwm
            else:
                left_pwm = base_pwm * scale if steer_angle < 0 else base_pwm
                right_pwm = base_pwm * scale if steer_angle > 0 else base_pwm
            if not self.config.simulate:
                time.sleep(0.06)
            with self._i2c_lock:
                # Only apply if we weren't emergency-stopped during the 60 ms kick
                if direction == "backward" or self.safety.moving_forward:
                    motor_pins[0].pulse_width_percent(int(round(left_pwm)))
                    motor_pins[1].pulse_width_percent(int(round(right_pwm)))

    def safe_forward(
        self,
        duration_s: float,
        speed: Optional[int] = None,
        steer_angle: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
        detect_stuck: bool = True,
    ) -> bool:
        """Drive forward safely; returns False if stopped early by obstacle, cliff, stuck, or cancel."""
        with self._lock:
            self.safety.stuck_detected = False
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
        self.set_steer_angle(steer_angle, smooth=True, cancel_event=cancel_event)
        with self._lock:
            self.safety.moving_forward = True
        self._drive_motors("forward", spd, steer_angle=steer_angle)

        start_t = time.monotonic()
        deadline = start_t + max(0.0, duration_s)
        completed = True
        stuck_window = max(0.3, float(self.config.stuck_check_window_s))
        stuck_delta = max(0.5, float(self.config.stuck_distance_delta_cm))
        # Track recent valid in-range ultrasonic pings (timestamp, distance_cm) to spot wheel stalls
        progress_samples: List[tuple[float, float]] = []
        if 0 < status.distance_cm < 280.0:
            progress_samples.append((start_t, status.distance_cm))

        try:
            # Brief settle delay so DC motor startup inrush doesn't immediately glitch HC-SR04
            settle_end = min(deadline, start_t + 0.08)
            while time.monotonic() < settle_end:
                if cancel_event and cancel_event.is_set():
                    completed = False
                    break
                time.sleep(0.02)
            while completed and time.monotonic() < deadline:
                if cancel_event and cancel_event.is_set():
                    completed = False
                    break
                cur = self.poll_sensors_once()
                if cur.obstacle_blocked or cur.cliff_detected:
                    completed = False
                    break

                now = time.monotonic()
                if detect_stuck and 0 < cur.distance_cm < 280.0:
                    progress_samples.append((now, cur.distance_cm))
                    cutoff = now - stuck_window
                    while len(progress_samples) > 2 and progress_samples[0][0] < cutoff:
                        progress_samples.pop(0)
                    span = progress_samples[-1][0] - progress_samples[0][0]
                    if len(progress_samples) >= 4 and span >= stuck_window * 0.85:
                        dists = [d for _, d in progress_samples]
                        lo, hi = min(dists), max(dists)
                        if (hi - lo) < stuck_delta:
                            logger.warning(
                                "Stuck detected! Ultrasonic stayed within %.1f cm (%.1f..%.1f cm) over %.1fs while driving -> reversing out",
                                hi - lo,
                                lo,
                                hi,
                                span,
                            )
                            with self._lock:
                                self.safety.stuck_detected = True
                            completed = False
                            break

                time.sleep(0.05)
        finally:
            with self._lock:
                self.safety.moving_forward = False
            with self._i2c_lock:
                self.car.stop()
            self.set_steer_angle(0.0, smooth=True)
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
        self.set_steer_angle(steer_angle, smooth=True, cancel_event=cancel_event)
        self._drive_motors("backward", spd, steer_angle=steer_angle)
        deadline = time.monotonic() + max(0.0, duration_s)
        try:
            while time.monotonic() < deadline:
                if cancel_event and cancel_event.is_set():
                    break
                time.sleep(0.05)
        finally:
            with self._i2c_lock:
                self.car.stop()
            self.set_steer_angle(0.0, smooth=True)

    def k_turn_escape(
        self,
        direction: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Ackermann 3-point K-turn to reverse free and pivot away from obstacles/snags."""
        turn_dir = direction if direction in (-1, 1) else self._turn_toggle
        self._turn_toggle *= -1
        # Step 1: Reverse while steering opposite to swing nose clear of snag/obstacle
        self.safe_backward(duration_s=1.1, steer_angle=-28.0 * turn_dir, cancel_event=cancel_event)
        if cancel_event and cancel_event.is_set():
            return
        # Step 2: Pull forward steering into open space
        self.safe_forward(
            duration_s=0.95,
            speed=self.config.turn_speed,
            steer_angle=28.0 * turn_dir,
            cancel_event=cancel_event,
            detect_stuck=False,
        )

    def sweep_room(
        self,
        pan_angles: Sequence[float] = (-75.0, -35.0, 0.0, 35.0, 75.0),
        tilt_angle: Optional[float] = None,
        pause_s: Optional[float] = None,
        on_step: Optional[Callable[[float], bool]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Smoothly pan camera across the room to let IMX500 + Frigate scan ~180 degrees.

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
            self.set_camera_pose(pan, tilt, smooth=True, cancel_event=cancel_event)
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
            self.set_camera_pose(0.0, tilt, smooth=True, cancel_event=cancel_event)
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

        new_pan = self._pan_angle + err_x * 6.0
        new_tilt = self._tilt_angle - err_y * 5.0
        self.set_camera_pose(new_pan, new_tilt, smooth=True)

        if not follow_drive:
            return

        status = self.poll_sensors_once()
        # Keep a polite buffer from the person (~safe_distance_cm + 20 cm)
        if status.cliff_detected or status.obstacle_blocked or status.distance_cm <= (self.config.safe_distance_cm + 20.0):
            self.emergency_stop()
            return

        steer = max(-28.0, min(28.0, new_pan * 0.6))
        self.set_steer_angle(steer, smooth=True)
        with self._lock:
            self.safety.moving_forward = True
        self._drive_motors("forward", self.config.turn_speed, steer_angle=steer)

    def lock_on_face_step(
        self,
        person_det: Optional[Detection],
        face_det: Optional[Detection],
        frame_width: int,
        frame_height: int,
        follow_drive: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Pan and tilt smoothly to lock onto a person's face.

        - When ``face_det`` is available, centers directly on the face with an anti-jitter deadzone.
        - When only ``person_det`` is visible (common when looking up from floor level), aims at
          the upper head region (~16% from top of the person box) and tilts upward if the top of
          the person is clipped above the frame until the face enters view.

        Returns True when a face is locked near center.
        """
        if face_det is None and person_det is None:
            if follow_drive:
                self.emergency_stop()
            return False

        using_face = face_det is not None
        if face_det is not None:
            tx, ty = face_det.center
            deadzone = 0.08
            extra_lift = 0.0
        else:
            assert person_det is not None
            tx = person_det.x + person_det.width / 2.0
            ty = person_det.y + person_det.height * 0.16
            deadzone = 0.06
            # If the top of the standing person is clipped at the top edge, lift camera upward
            extra_lift = 7.0 if person_det.y <= 15 else 0.0

        err_x = (tx - frame_width / 2.0) / max(1.0, frame_width / 2.0)
        err_y = (ty - frame_height / 2.0) / max(1.0, frame_height / 2.0)

        delta_pan = 0.0 if abs(err_x) < deadzone else max(-10.0, min(10.0, err_x * 12.0))
        delta_tilt = 0.0 if (abs(err_y) < deadzone and extra_lift == 0.0) else max(-8.0, min(10.0, -err_y * 10.0 + extra_lift))

        new_pan = max(-85.0, min(85.0, self._pan_angle + delta_pan))
        new_tilt = max(-25.0, min(58.0, self._tilt_angle + delta_tilt))
        if abs(new_pan - self._pan_angle) >= 0.5 or abs(new_tilt - self._tilt_angle) >= 0.5:
            self.set_camera_pose(new_pan, new_tilt, smooth=True, cancel_event=cancel_event)

        if follow_drive:
            status = self.poll_sensors_once()
            if status.cliff_detected or status.obstacle_blocked or status.distance_cm <= (self.config.safe_distance_cm + 20.0):
                self.emergency_stop()
            else:
                steer = max(-28.0, min(28.0, new_pan * 0.6))
                self.set_steer_angle(steer, smooth=True, cancel_event=cancel_event)
                with self._lock:
                    self.safety.moving_forward = True
                self._drive_motors("forward", self.config.turn_speed, steer_angle=steer)

        return using_face and abs(err_x) < 0.14 and abs(err_y) < 0.16
