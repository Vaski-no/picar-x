"""Home Patrol & Search-and-Find orchestrator with IMX500, Frigate, and optional VLM.

Combines:
- On-sensor IMX500 YOLO11n real-time detections (80 COCO classes)
- Frigate + Google Coral MQTT events & face recognition (``sub_label`` / ``tracked_object_update``)
- Dreame X60 Ultra apartment room list & Goomba collision avoidance
- Optional OpenAI Vision (``gpt-4o-mini``) structured JSON verification for non-COCO items
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request

from .config import PatrolConfig
from .dreame_map import ApartmentMap
from .navigator import SafetyNavigator
from .vision_imx500 import COCO_LABELS, Detection, VisionService
from .vlm_vision import has_vlm_configured, verify_target_with_openai, verify_target_with_vlm

logger = logging.getLogger(__name__)

# Norwegian + English everyday aliases -> COCO class names
TARGET_ALIASES: Dict[str, str] = {
    "person": "person",
    "menneske": "person",
    "folk": "person",
    "noen": "person",
    "katt": "cat",
    "katten": "cat",
    "pus": "cat",
    "cat": "cat",
    "hund": "dog",
    "hunden": "dog",
    "dog": "dog",
    "mobil": "cell phone",
    "mobilen": "cell phone",
    "telefon": "cell phone",
    "telefonen": "cell phone",
    "phone": "cell phone",
    "cell phone": "cell phone",
    "fjernkontroll": "remote",
    "fjernkontrollen": "remote",
    "remote": "remote",
    "sekk": "backpack",
    "ryggsekk": "backpack",
    "backpack": "backpack",
    "veske": "handbag",
    "handbag": "handbag",
    "kopp": "cup",
    "koppen": "cup",
    "krus": "cup",
    "cup": "cup",
    "flaske": "bottle",
    "flasken": "bottle",
    "bottle": "bottle",
    "laptop": "laptop",
    "pc": "laptop",
    "datamaskin": "laptop",
    "bok": "book",
    "boken": "book",
    "book": "book",
    "stol": "chair",
    "chair": "chair",
    "sofa": "couch",
    "couch": "couch",
    "seng": "bed",
    "bed": "bed",
    "tv": "tv",
    "ball": "sports ball",
    "bamse": "teddy bear",
    "paraply": "umbrella",
    "umbrella": "umbrella",
    "koffert": "suitcase",
    "suitcase": "suitcase",
    "saks": "scissors",
    "scissors": "scissors",
    "tastatur": "keyboard",
    "keyboard": "keyboard",
    "mus": "mouse",
    "mouse": "mouse",
}


@dataclass(frozen=True)
class SearchQuery:
    """Normalized household search query."""

    raw_text: str
    coco_label: Optional[str]  # Matches IMX500 + Frigate object labels
    identity_name: Optional[str]  # Matches Frigate face_recognition sub_label
    use_vlm_fallback: bool = False  # True for non-COCO items like keys/glasses


def resolve_search_target(query: str) -> SearchQuery:
    """Interpret a Norwegian or English search target (object or household person name)."""
    cleaned = query.strip()
    lowered = cleaned.lower()

    # Strip common Norwegian/English lead-ins ("finn ...", "find ...", "hvor er ...")
    for prefix in (
        "finn ", "kan du finne ", "let etter ", "hvor er ", "søk etter ",
        "find ", "search for ", "where is ", "look for ",
    ):
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip(" ?!.")
            lowered = cleaned.lower()
            break

    if lowered in TARGET_ALIASES:
        return SearchQuery(raw_text=cleaned, coco_label=TARGET_ALIASES[lowered], identity_name=None)
    if lowered in COCO_LABELS:
        return SearchQuery(raw_text=cleaned, coco_label=lowered, identity_name=None)

    # Check if any alias is contained inside a longer phrase (e.g. "mobilen min")
    for alias, coco in TARGET_ALIASES.items():
        if f" {alias} " in f" {lowered} ":
            return SearchQuery(raw_text=cleaned, coco_label=coco, identity_name=None)

    # Single capitalized word or unknown single word -> could be a household member name (Frigate face ID)
    # OR a non-COCO object (e.g., "nøkler", "keys", "briller") -> match Frigate sub_label + allow VLM fallback!
    tokens = cleaned.split()
    identity_candidate = cleaned if len(tokens) <= 2 and cleaned else None
    return SearchQuery(
        raw_text=cleaned,
        coco_label="person" if identity_candidate and cleaned[0:1].isupper() else None,
        identity_name=identity_candidate,
        use_vlm_fallback=True,
    )


@dataclass
class Sighting:
    label: str
    room: str
    confidence: float
    source: str  # "imx500", "frigate", "vlm"
    timestamp: float = field(default_factory=time.time)
    identity: Optional[str] = None
    pose: Optional[Dict[str, Any]] = None
    snapshot_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "identity": self.identity,
            "room": self.room,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "timestamp": round(self.timestamp, 1),
            "pose": self.pose,
            "snapshot_path": self.snapshot_path,
        }


class SightingsStore:
    """Persistent household 'last seen' memory across patrols."""

    def __init__(self, path: Path, max_history: int = 200):
        self.path = path
        self.max_history = max_history
        self._lock = threading.Lock()
        self._latest_by_key: Dict[str, Sighting] = {}
        self._history: List[Sighting] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for key, item in (raw.get("latest") or {}).items():
                self._latest_by_key[key] = Sighting(**item)
        except Exception as exc:
            logger.warning("Could not load sightings store %s: %s", self.path, exc)

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "latest": {k: v.to_dict() for k, v in self._latest_by_key.items()},
                "recent": [s.to_dict() for s in self._history[-30:]],
            }
            self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not save sightings store: %s", exc)

    def record(self, sighting: Sighting) -> None:
        with self._lock:
            key = (sighting.identity or sighting.label).lower()
            self._latest_by_key[key] = sighting
            if sighting.identity:
                self._latest_by_key[sighting.label.lower()] = sighting
            self._history.append(sighting)
            if len(self._history) > self.max_history:
                self._history = self._history[-self.max_history:]
            self._save()

    def lookup(self, key: str) -> Optional[Sighting]:
        with self._lock:
            return self._latest_by_key.get(key.strip().lower())

    def latest_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            seen_ids = set()
            unique: List[Sighting] = []
            for s in sorted(self._latest_by_key.values(), key=lambda x: x.timestamp, reverse=True):
                if id(s) not in seen_ids:
                    seen_ids.add(id(s))
                    unique.append(s)
            return [s.to_dict() for s in unique]


def verify_target_with_openai_vision(
    jpeg_bytes: bytes,
    target_description: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    timeout_s: float = 15.0,
) -> Tuple[bool, str]:
    """Backwards-compatible wrapper around ``vlm_vision.verify_target_with_openai``."""
    found, _conf, summary = verify_target_with_openai(
        jpeg_bytes,
        target_description,
        api_key=api_key,
        model=model,
        timeout_s=timeout_s,
    )
    return (found, summary)


class PatrolEngine:
    """State machine managing Idle, Patrol, Search-and-Find, and Follow modes."""

    VALID_MODES = ("idle", "patrol_all", "patrol_room", "search_and_find", "follow_person", "manual")

    def __init__(
        self,
        config: PatrolConfig,
        apartment_map: ApartmentMap,
        vision: VisionService,
        navigator: SafetyNavigator,
        sightings: Optional[SightingsStore] = None,
    ):
        self.config = config
        self.apartment_map = apartment_map
        self.vision = vision
        self.navigator = navigator
        self.sightings = sightings or SightingsStore(config.data_dir / "sightings.json")

        self._lock = threading.Lock()
        self._mode: str = "idle"
        self._target_room: str = (
            apartment_map.patrol_rooms()[0].name if apartment_map.patrol_rooms() else "Living Room"
        )
        self._search_target: str = ""
        self._active_query: Optional[SearchQuery] = None
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Recent Frigate face/object detections injected via MQTT
        self._frigate_recent: List[Sighting] = []
        self._last_vlm_call_t: float = 0.0
        self._last_search_result: Optional[Dict[str, Any]] = None

        # Callbacks for HA MQTT bridge
        self.on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_sighting: Optional[Callable[[Sighting], None]] = None
        self.on_search_found: Optional[Callable[[Sighting, bytes], None]] = None
        self.on_low_battery: Optional[Callable[[Dict[str, Any]], None]] = None

        # Low-battery hysteresis flags (avoid notification spam on borderline voltage)
        self._low_battery_active: bool = False
        self._critical_battery_active: bool = False

        # Optional SunFounder 2.1.x local offline TTS (Piper / Espeak)
        self._tts: Any = self._init_tts()

        # Wire AprilTag observations to navigator localization
        self.vision.register_tag_callback(self._handle_apriltag)
        # Wire Patrol Map overlay renderer into VisionService HTTP endpoint
        self.vision.set_map_png_provider(self.render_patrol_map_png)

    def _init_tts(self) -> Any:
        if not self.config.enable_tts or self.config.simulate:
            return None
        try:
            from picarx.utils import enable_speaker  # type: ignore

            enable_speaker()
        except Exception:
            pass
        try:
            engine = self.config.tts_engine.strip().lower()
            if engine == "piper":
                from picarx.tts import Piper  # type: ignore

                return Piper(model=self.config.tts_model)
            from picarx.tts import Espeak  # type: ignore

            return Espeak()
        except Exception as exc:
            logger.warning("2.1.x local TTS init skipped (%s)", exc)
            return None

    def _speak_async(self, text: str) -> None:
        if self._tts is None or not text:
            return

        def _say() -> None:
            try:
                self._tts.say(text)
            except Exception as exc:
                logger.debug("TTS say error: %s", exc)

        threading.Thread(target=_say, name="picarx-tts", daemon=True).start()

    def _handle_apriltag(self, tag: Any) -> None:
        room = self.navigator.on_apriltag_observed(tag)
        if room:
            self._emit_status()

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def get_status(self) -> Dict[str, Any]:
        safety = self.navigator.get_safety_status()
        with self._lock:
            return {
                "mode": self._mode,
                "current_room": self.navigator.current_room,
                "target_room": self._target_room,
                "search_target": self._search_target,
                "last_search_result": dict(self._last_search_result) if self._last_search_result else None,
                "distance_cm": round(safety.distance_cm, 1),
                "obstacle_blocked": safety.obstacle_blocked,
                "cliff_detected": safety.cliff_detected,
                "battery_voltage": safety.battery_voltage,
                "battery_percent": safety.battery_percent,
                "low_battery": self._low_battery_active,
                "vision_backend": self.vision.backend_mode,
                "pose": self.navigator.current_pose.to_dict() if self.navigator.current_pose else None,
            }

    def check_battery_alerts(self) -> Optional[Dict[str, Any]]:
        """Check 2S battery level with hysteresis; notify HA at <=20% and halt patrol at <=10%."""
        safety = self.navigator.get_safety_status()
        pct = safety.battery_percent
        volts = safety.battery_voltage
        if pct is None:
            return None

        low_thr = self.config.battery_low_percent
        crit_thr = min(low_thr, self.config.battery_critical_percent)
        alert: Optional[Dict[str, Any]] = None
        should_halt_patrol = False

        with self._lock:
            if pct <= crit_thr and not self._critical_battery_active:
                self._critical_battery_active = True
                self._low_battery_active = True
                should_halt_patrol = self._mode != "idle"
                v_str = f"{volts:.2f} V" if volts is not None else "unknown V"
                alert = {
                    "level": "critical",
                    "battery_percent": pct,
                    "battery_voltage": volts,
                    "title": f"PiCar-X Critical Battery ({pct}%)",
                    "message": (
                        f"PiCar-X battery is critically low at {pct}% ({v_str}). "
                        "Patrol stopped automatically to protect the 18650 batteries — please recharge."
                    ),
                    "timestamp": round(time.time(), 1),
                }
            elif pct <= low_thr and not self._low_battery_active:
                self._low_battery_active = True
                v_str = f"{volts:.2f} V" if volts is not None else "unknown V"
                alert = {
                    "level": "low",
                    "battery_percent": pct,
                    "battery_voltage": volts,
                    "title": f"PiCar-X Low Battery ({pct}%)",
                    "message": (
                        f"PiCar-X battery is low at {pct}% ({v_str}). "
                        "Please recharge the 18650 battery pack soon."
                    ),
                    "timestamp": round(time.time(), 1),
                }
            elif self._low_battery_active and pct >= (low_thr + 5):
                self._low_battery_active = False
                self._critical_battery_active = False
                alert = {
                    "level": "recovered",
                    "battery_percent": pct,
                    "battery_voltage": volts,
                    "title": f"PiCar-X Battery Recharged ({pct}%)",
                    "message": f"PiCar-X battery recovered to {pct}%.",
                    "timestamp": round(time.time(), 1),
                }

        if should_halt_patrol:
            logger.warning(
                "Battery critically low (%d%%, %s V); stopping active patrol.",
                pct,
                volts,
            )
            self.stop_active_task()

        if alert:
            if alert["level"] in ("low", "critical"):
                logger.warning("%s — %s", alert["title"], alert["message"])
                self._speak_async(f"Battery low, {pct} percent.")
            else:
                logger.info("%s", alert["title"])
            if self.on_low_battery:
                try:
                    self.on_low_battery(alert)
                except Exception as exc:
                    logger.debug("Low battery callback error: %s", exc)
            self._emit_status()

        return alert

    def _emit_status(self) -> None:
        if self.on_status_change:
            try:
                self.on_status_change(self.get_status())
            except Exception as exc:
                logger.debug("Status callback error: %s", exc)

    def update_apartment_map(self, apartment_map: ApartmentMap) -> None:
        with self._lock:
            self.apartment_map = apartment_map
        self.navigator.set_apartment_map(apartment_map)
        self._emit_status()

    def render_patrol_map_png(self) -> bytes:
        with self._lock:
            apt = self.apartment_map
        return apt.render_overlay_png(
            car_pose=self.navigator.current_pose,
            car_room=self.navigator.current_room,
            sightings=self.sightings.latest_all(),
        )

    def set_target_room(self, room_name: str) -> bool:
        rm = self.apartment_map.room_by_name(room_name)
        if not rm or not rm.patrol_enabled:
            logger.warning("Ignoring invalid or no-go room '%s'", room_name)
            return False
        with self._lock:
            self._target_room = rm.name
        self._emit_status()
        return True

    def set_search_target(self, target_text: str) -> SearchQuery:
        query = resolve_search_target(target_text)
        with self._lock:
            self._search_target = query.raw_text
            self._active_query = query
        self._emit_status()
        return query

    def set_mode(self, mode: str, target_room: Optional[str] = None, search_target: Optional[str] = None) -> None:
        mode = mode.strip().lower()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Valid: {self.VALID_MODES}")

        if target_room:
            self.set_target_room(target_room)
        if search_target is not None:
            self.set_search_target(search_target)

        # Cancel any running worker cleanly
        self.stop_active_task()

        with self._lock:
            self._mode = mode
            if mode == "search_and_find":
                self._last_search_result = {
                    "target": self._search_target or "person",
                    "status": "searching",
                    "found": False,
                    "room": self.navigator.current_room,
                    "summary": "",
                    "source": None,
                    "timestamp": round(time.time(), 1),
                }
        self._emit_status()

        if mode in ("patrol_all", "patrol_room", "search_and_find", "follow_person"):
            self._cancel_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_mode_worker, args=(mode,), name=f"patrol-{mode}", daemon=True
            )
            self._worker_thread.start()

    def stop_active_task(self) -> None:
        self._cancel_event.set()
        if self._worker_thread and self._worker_thread.is_alive() and threading.current_thread() is not self._worker_thread:
            self._worker_thread.join(timeout=3.0)
        self.navigator.emergency_stop()
        with self._lock:
            self._mode = "idle"
        self._emit_status()

    def ingest_frigate_detection(
        self,
        label: str,
        confidence: float = 0.8,
        identity: Optional[str] = None,
    ) -> Sighting:
        """Record an object or recognized face from Frigate MQTT (Coral on Home Assistant)."""
        sighting = Sighting(
            label=label.lower(),
            identity=identity,
            room=self.navigator.current_room,
            confidence=confidence,
            source="frigate",
            pose=self.navigator.current_pose.to_dict() if self.navigator.current_pose else None,
        )
        self.sightings.record(sighting)
        with self._lock:
            self._frigate_recent.append(sighting)
            # Keep last 20 seconds
            cutoff = time.time() - 20.0
            self._frigate_recent = [s for s in self._frigate_recent if s.timestamp >= cutoff]
        if self.on_sighting:
            self.on_sighting(sighting)
        return sighting

    def _save_snapshot(self, tag: str, annotated: bool = True) -> Tuple[Optional[str], bytes]:
        jpeg = self.vision.get_snapshot_jpeg(annotated=annotated)
        if not jpeg:
            return (None, b"")
        snap_dir = self.config.data_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() else "_" for c in tag.lower())[:32]
        path = snap_dir / f"{ts}_{safe}.jpg"
        path.write_bytes(jpeg)
        return (str(path), jpeg)

    def _matches_query(self, query: SearchQuery, allow_vlm: bool = True) -> Optional[Sighting]:
        """Check IMX500 detections, recent Frigate face/object events, and optional Gemini/OpenAI VLM."""
        # 1. Check recent Frigate face recognition / Coral detections first (for person names!)
        now = time.time()
        with self._lock:
            recent_frigate = [s for s in self._frigate_recent if (now - s.timestamp) <= 8.0]

        if query.identity_name:
            want_id = query.identity_name.lower()
            for fs in reversed(recent_frigate):
                if fs.identity and want_id in fs.identity.lower():
                    return fs

        # 2. Check on-sensor IMX500 detections
        dets = self.vision.get_latest_detections(max_age_s=2.0)
        if query.coco_label:
            for det in dets:
                if det.label.lower() == query.coco_label.lower():
                    # If user searched for a specific person's name, wait briefly for Frigate face ID
                    if query.identity_name and query.coco_label == "person":
                        continue
                    snap_path, _ = self._save_snapshot(det.label)
                    sighting = Sighting(
                        label=det.label,
                        room=self.navigator.current_room,
                        confidence=det.confidence,
                        source="imx500",
                        pose=self.navigator.current_pose.to_dict() if self.navigator.current_pose else None,
                        snapshot_path=snap_path,
                    )
                    self.sightings.record(sighting)
                    return sighting

        # 3. Also check Frigate object labels if IMX500 missed or model differs
        if query.coco_label and not query.identity_name:
            for fs in reversed(recent_frigate):
                if fs.label.lower() == query.coco_label.lower():
                    return fs

        # 4. Optional Google Gemini (preferred) or OpenAI Vision fallback for custom items (e.g. Pikachu plushie, keys)
        if (
            allow_vlm
            and query.use_vlm_fallback
            and has_vlm_configured(self.config)
            and query.raw_text
        ):
            now_mono = time.monotonic()
            min_gap = max(0.0, float(self.config.vlm_min_interval_s))
            if (now_mono - self._last_vlm_call_t) >= min_gap:
                self._last_vlm_call_t = now_mono
                clean_jpeg = self.vision.get_snapshot_jpeg(annotated=False)
                found, conf, summary, provider = verify_target_with_vlm(
                    clean_jpeg,
                    query.raw_text,
                    self.config,
                )
                if found:
                    logger.info(
                        "VLM (%s) matched '%s' (conf=%.2f): %s",
                        provider,
                        query.raw_text,
                        conf,
                        summary or "visible",
                    )
                    snap_path, _ = self._save_snapshot(query.raw_text, annotated=False)
                    sighting = Sighting(
                        label=query.raw_text,
                        identity=summary or None,
                        room=self.navigator.current_room,
                        confidence=conf or 0.85,
                        source=provider or "vlm",
                        pose=self.navigator.current_pose.to_dict() if self.navigator.current_pose else None,
                        snapshot_path=snap_path,
                    )
                    self.sightings.record(sighting)
                    return sighting

        return None

    def _log_imx500_observations(self) -> None:
        """Record interesting IMX500 detections into SightingsStore during patrol sweeps."""
        interesting = {"person", "cat", "dog", "cell phone", "remote", "backpack", "laptop", "bottle", "cup"}
        for det in self.vision.get_latest_detections(max_age_s=1.5):
            if det.label.lower() in interesting and det.confidence >= self.config.detection_threshold:
                sighting = Sighting(
                    label=det.label,
                    room=self.navigator.current_room,
                    confidence=det.confidence,
                    source="imx500",
                    pose=self.navigator.current_pose.to_dict() if self.navigator.current_pose else None,
                )
                self.sightings.record(sighting)
                if self.on_sighting:
                    self.on_sighting(sighting)

    def _run_mode_worker(self, mode: str) -> None:
        try:
            if mode == "patrol_all":
                self._run_patrol_rooms(self.apartment_map.plan_patrol_order(start_room=self.navigator.current_room))
            elif mode == "patrol_room":
                rm = self.apartment_map.room_by_name(self._target_room)
                if rm and rm.patrol_enabled:
                    self._run_patrol_rooms([rm])
            elif mode == "search_and_find":
                query = self._active_query or resolve_search_target(self._search_target or "person")
                self._run_search_and_find(query)
            elif mode == "follow_person":
                self._run_follow_person()
        except Exception as exc:
            logger.exception("Error in patrol worker (%s): %s", mode, exc)
        finally:
            self.navigator.emergency_stop()
            with self._lock:
                if self._mode == mode:
                    self._mode = "idle"
            self._emit_status()

    def _pick_person_and_face(self) -> Tuple[Optional[Detection], Optional[Detection]]:
        """Return the largest recent IMX500 person and best matching face detection."""
        dets = self.vision.get_latest_detections(max_age_s=1.2)
        people = [d for d in dets if d.label.lower() == "person"]
        person = max(people, key=lambda d: d.width * d.height) if people else None

        faces = self.vision.get_latest_faces(max_age_s=1.2)
        if not faces:
            return (person, None)
        if person is not None:
            # Prefer a face centered inside the chosen person's box
            inside = [
                f
                for f in faces
                if person.x - 15 <= f.center[0] <= person.x + person.width + 15
                and person.y - 15 <= f.center[1] <= person.y + person.height + 15
            ]
            if inside:
                return (person, max(inside, key=lambda f: f.width * f.height))
        return (person, max(faces, key=lambda f: f.width * f.height))

    def _lock_onto_face(
        self,
        duration_s: float,
        query: Optional[SearchQuery] = None,
        stop_once_locked: bool = False,
    ) -> Optional[Sighting]:
        """Stop wheels and pan/tilt smoothly to lock onto a spotted person's face.

        Gives Frigate+Coral a centered, steady face view for identity recognition and
        ensures 'Last Found' snapshots capture the person's face instead of their torso.
        """
        self.navigator.emergency_stop()
        deadline = time.time() + max(0.2, duration_s)
        logged_lock = False
        while time.time() < deadline and not self._cancel_event.is_set():
            if query is not None:
                hit = self._matches_query(query, allow_vlm=False)
                if hit:
                    return hit
            person, face = self._pick_person_and_face()
            if person is not None or face is not None:
                locked = self.navigator.lock_on_face_step(
                    person_det=person,
                    face_det=face,
                    frame_width=self.vision.width,
                    frame_height=self.vision.height,
                    follow_drive=False,
                    cancel_event=self._cancel_event,
                )
                if locked and not logged_lock:
                    logged_lock = True
                    logger.info("Face locked (pan=%.1f, tilt=%.1f)", self.navigator._pan_angle, self.navigator._tilt_angle)
                if stop_once_locked and locked:
                    break
            time.sleep(0.15)
        return self._matches_query(query, allow_vlm=False) if query is not None else None

    def _run_patrol_rooms(self, rooms: List[Any]) -> None:
        max_legs = max(1, self.config.patrol_max_legs if len(rooms) > 1 else min(3, self.config.patrol_max_legs))
        leg_s = max(0.5, self.config.patrol_leg_duration_s)
        last_face_lock_t = 0.0

        def _patrol_step(_pan: float) -> bool:
            nonlocal last_face_lock_t
            self._log_imx500_observations()
            now = time.time()
            if now - last_face_lock_t >= 15.0:
                person, face = self._pick_person_and_face()
                if person is not None or face is not None:
                    last_face_lock_t = now
                    logger.info("Person spotted during patrol; panning/tilting to lock onto face...")
                    self._lock_onto_face(duration_s=min(3.0, self.config.face_hold_seconds))
            return False

        logger.info(
            "Starting roam patrol (current_room=%s, legs=%d, leg_duration=%.1fs; AprilTags update room automatically)",
            self.navigator.current_room,
            max_legs,
            leg_s,
        )
        for leg in range(1, max_legs + 1):
            if self._cancel_event.is_set():
                return
            logger.info("Patrol leg %d/%d (room=%s)", leg, max_legs, self.navigator.current_room)
            self._emit_status()

            # Sweep before driving
            self.navigator.sweep_room(
                on_step=_patrol_step,
                cancel_event=self._cancel_event,
            )
            if self._cancel_event.is_set():
                return

            # Advance across open floor; if a real obstacle or stall blocks us, K-turn into open space
            if not self.navigator.safe_forward(duration_s=leg_s, cancel_event=self._cancel_event):
                if not self._cancel_event.is_set():
                    self.navigator.k_turn_escape(cancel_event=self._cancel_event)

        # Final 180-degree sweep at end of patrol
        if not self._cancel_event.is_set():
            self.navigator.sweep_room(
                on_step=_patrol_step,
                cancel_event=self._cancel_event,
            )

    def _hold_for_frigate_face_id(self, query: SearchQuery) -> Optional[Sighting]:
        """Pan/tilt onto a spotted person's face and hold steady for Frigate+Coral face ID."""
        hold_s = max(0.2, self.config.face_hold_seconds)
        logger.info(
            "Person spotted by IMX500 while searching for '%s'; locking onto face for %.1fs for Frigate face ID...",
            query.raw_text,
            hold_s,
        )
        return self._lock_onto_face(duration_s=hold_s, query=query)

    def _run_search_and_find(self, query: SearchQuery) -> Optional[Sighting]:
        prior = self.sightings.lookup(query.identity_name or query.coco_label or query.raw_text)
        if prior:
            logger.info(
                "Target '%s' was last seen in %s (source=%s)",
                query.raw_text,
                prior.room,
                prior.source,
            )

        with self._lock:
            self._last_search_result = {
                "target": query.raw_text,
                "status": "searching",
                "found": False,
                "room": self.navigator.current_room,
                "summary": "",
                "source": None,
                "timestamp": round(time.time(), 1),
            }

        max_legs = max(1, self.config.patrol_max_legs)
        leg_s = max(0.5, self.config.patrol_leg_duration_s)
        found_sighting: List[Sighting] = []

        def _check_step(_pan: float) -> bool:
            self._log_imx500_observations()
            hit = self._matches_query(query)
            if hit:
                # If we found a person and they are visible right now, lock onto their face before snapping
                if (hit.label.lower() == "person" or hit.identity) and any(self._pick_person_and_face()):
                    self._lock_onto_face(duration_s=1.2, stop_once_locked=True)
                found_sighting.append(hit)
                return True
            # If searching for a person's name and IMX500 sees *any* person, lock onto their face for Frigate!
            if query.identity_name:
                person, face = self._pick_person_and_face()
                if person is not None or face is not None:
                    face_hit = self._hold_for_frigate_face_id(query)
                    if face_hit:
                        found_sighting.append(face_hit)
                        return True
            return False

        for leg in range(1, max_legs + 1):
            if self._cancel_event.is_set():
                return None
            logger.info(
                "Searching for '%s' — leg %d/%d (room=%s)...",
                query.raw_text,
                leg,
                max_legs,
                self.navigator.current_room,
            )
            self._emit_status()

            if self.navigator.sweep_room(on_step=_check_step, cancel_event=self._cancel_event):
                break
            if self._cancel_event.is_set():
                return None

            if not self.navigator.safe_forward(duration_s=leg_s, cancel_event=self._cancel_event):
                if not self._cancel_event.is_set():
                    self.navigator.k_turn_escape(cancel_event=self._cancel_event)

            # Quick check right after moving before next sweep
            if _check_step(0.0):
                break

        if found_sighting:
            hit = found_sighting[0]
            _, jpeg = self._save_snapshot(query.raw_text or hit.label, annotated=True)
            who = query.raw_text if hit.source in ("gemini", "openai", "vlm") else (hit.identity or hit.label)
            summary = hit.identity if hit.source in ("gemini", "openai", "vlm") and hit.identity else f"Found {who} in {hit.room}."
            with self._lock:
                self._last_search_result = {
                    "target": query.raw_text,
                    "status": "found",
                    "found": True,
                    "room": hit.room,
                    "summary": summary,
                    "confidence": round(hit.confidence, 2),
                    "source": hit.source,
                    "timestamp": round(hit.timestamp, 1),
                }
            logger.info("FOUND '%s' in %s (source=%s): %s", who, hit.room, hit.source, summary)
            self._speak_async(f"Found {who} in {hit.room}")
            self._emit_status()
            if self.on_search_found:
                self.on_search_found(hit, jpeg)
            return hit

        with self._lock:
            self._last_search_result = {
                "target": query.raw_text,
                "status": "not_found",
                "found": False,
                "room": self.navigator.current_room,
                "summary": f"Searched {max_legs} patrol legs and did not spot '{query.raw_text}'.",
                "source": None,
                "timestamp": round(time.time(), 1),
            }
        logger.info("Search finished after %d legs: '%s' not found.", max_legs, query.raw_text)
        self._emit_status()
        return None

    def _run_follow_person(self) -> None:
        while not self._cancel_event.is_set():
            person, face = self._pick_person_and_face()
            if person is not None or face is not None:
                self.navigator.lock_on_face_step(
                    person_det=person,
                    face_det=face,
                    frame_width=self.vision.width,
                    frame_height=self.vision.height,
                    follow_drive=True,
                    cancel_event=self._cancel_event,
                )
            else:
                self.navigator.emergency_stop()
            time.sleep(0.1)
