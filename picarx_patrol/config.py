"""Configuration loader for PiCar-X Patrol & Search-and-Find.

Reads settings from environment variables and an optional local ``.env`` file
so secrets (Home Assistant token, MQTT credentials, OpenAI key) stay off Git.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, Optional


def load_dotenv_file(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Load key=value pairs from a ``.env`` file without requiring python-dotenv."""
    loaded: Dict[str, str] = {}
    candidates = [env_path] if env_path else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for path in candidates:
        if path and path.is_file():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
                loaded[key] = value
            break
    return loaded


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return int(val)


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return float(val)


@dataclass
class PatrolConfig:
    # Home Assistant REST API (for Dreame X60 Ultra map sync)
    ha_url: str = "http://homeassistant.local:8123"
    ha_token: str = ""
    dreame_map_entity: str = "camera.goomba_map"
    dreame_vacuum_entity: str = "vacuum.goomba"

    # MQTT Broker (Home Assistant Mosquitto + Frigate events)
    mqtt_host: str = "homeassistant.local"
    mqtt_port: int = 1883
    mqtt_username: str = ""
    mqtt_password: str = ""
    mqtt_prefix: str = "picarx"
    ha_discovery_prefix: str = "homeassistant"
    stt_topic: str = "picarx/stt"

    # Frigate NVR integration (running on HA with Google Coral)
    frigate_topic_prefix: str = "frigate"
    frigate_camera_name: str = "picarx"

    # Camera & IMX500 AI settings
    imx500_model_path: str = (
        "/usr/share/imx500-models/imx500_network_yolo11n_pp.rpk"
    )
    imx500_labels_path: str = ""
    detection_threshold: float = 0.45
    stream_host: str = "0.0.0.0"
    stream_port: int = 9000
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 15
    camera_hflip: bool = False
    camera_vflip: bool = False
    enable_apriltags: bool = True

    # Safety & mobility tuning (gentle speeds for wood apartment floors)
    cruise_speed: int = 12
    turn_speed: int = 12
    reverse_speed: int = 12
    servo_step_deg: float = 1.5
    servo_step_delay_s: float = 0.03
    safe_distance_cm: float = 40.0
    stop_distance_cm: float = 24.0
    stuck_check_window_s: float = 1.4
    stuck_distance_delta_cm: float = 2.5
    safety_poll_hz: float = 10.0
    enable_cliff_guard: bool = True
    default_head_tilt: int = 12
    patrol_sweep_pause_s: float = 0.7
    patrol_leg_duration_s: float = 3.5
    patrol_max_legs: int = 8
    face_hold_seconds: float = 3.5

    # Battery monitoring & Home Assistant low-battery notifications (2S 18650 pack)
    battery_low_percent: int = 20
    battery_critical_percent: int = 10
    ha_notify_service: str = "persistent_notification/create"

    # Optional XiaoZhi ESP32-S3 MCP WebSocket endpoint (e.g. wss://api.xiaozhi.me/mcp/?token=...)
    xiaozhi_mcp_endpoint: str = ""

    # Optional SunFounder 2.1.x local offline TTS (Piper / Espeak via picarx.tts)
    enable_tts: bool = False
    tts_engine: str = "piper"
    tts_model: str = "en_US-ryan-low"

    # Optional Google Gemini Vision (preferred) or OpenAI Vision fallback for custom objects (e.g. Pikachu plushie)
    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-3.5-flash-lite"
    vlm_min_interval_s: float = 1.5
    openai_api_key: str = ""
    openai_vision_model: str = "gpt-4o-mini"

    # Local persistence paths
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")
    simulate: bool = False

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None, simulate: bool = False) -> "PatrolConfig":
        load_dotenv_file(env_path)
        default_data_dir = Path(__file__).resolve().parent.parent / "data"
        rot_180 = (_env_int("CAMERA_ROTATION", 0) % 360) == 180
        return cls(
            ha_url=os.getenv("HA_URL", "http://homeassistant.local:8123").rstrip("/"),
            ha_token=os.getenv("HA_TOKEN", ""),
            dreame_map_entity=os.getenv("DREAME_MAP_ENTITY", "camera.goomba_map"),
            dreame_vacuum_entity=os.getenv("DREAME_VACUUM_ENTITY", "vacuum.goomba"),
            mqtt_host=os.getenv("MQTT_HOST", "homeassistant.local"),
            mqtt_port=_env_int("MQTT_PORT", 1883),
            mqtt_username=os.getenv("MQTT_USERNAME", ""),
            mqtt_password=os.getenv("MQTT_PASSWORD", ""),
            mqtt_prefix=os.getenv("MQTT_PREFIX", "picarx").strip("/"),
            ha_discovery_prefix=os.getenv("HA_DISCOVERY_PREFIX", "homeassistant").strip("/"),
            stt_topic=os.getenv("STT_TOPIC", "picarx/stt"),
            frigate_topic_prefix=os.getenv("FRIGATE_TOPIC_PREFIX", "frigate").strip("/"),
            frigate_camera_name=os.getenv("FRIGATE_CAMERA_NAME", "picarx"),
            imx500_model_path=os.getenv(
                "IMX500_MODEL_PATH",
                "/usr/share/imx500-models/imx500_network_yolo11n_pp.rpk",
            ),
            imx500_labels_path=os.getenv("IMX500_LABELS_PATH", ""),
            detection_threshold=_env_float("DETECTION_THRESHOLD", 0.45),
            stream_host=os.getenv("STREAM_HOST", "0.0.0.0"),
            stream_port=_env_int("STREAM_PORT", 9000),
            camera_width=_env_int("CAMERA_WIDTH", 640),
            camera_height=_env_int("CAMERA_HEIGHT", 480),
            camera_fps=_env_int("CAMERA_FPS", 15),
            camera_hflip=_env_bool("CAMERA_HFLIP", rot_180),
            camera_vflip=_env_bool("CAMERA_VFLIP", rot_180),
            enable_apriltags=_env_bool("ENABLE_APRILTAGS", True),
            cruise_speed=_env_int("CRUISE_SPEED", 12),
            turn_speed=_env_int("TURN_SPEED", 12),
            reverse_speed=_env_int("REVERSE_SPEED", 12),
            servo_step_deg=_env_float("SERVO_STEP_DEG", 1.5),
            servo_step_delay_s=_env_float("SERVO_STEP_DELAY_S", 0.03),
            safe_distance_cm=_env_float("SAFE_DISTANCE_CM", 40.0),
            stop_distance_cm=_env_float("STOP_DISTANCE_CM", 24.0),
            stuck_check_window_s=_env_float("STUCK_CHECK_WINDOW_S", 1.4),
            stuck_distance_delta_cm=_env_float("STUCK_DISTANCE_DELTA_CM", 2.5),
            safety_poll_hz=_env_float("SAFETY_POLL_HZ", 10.0),
            enable_cliff_guard=_env_bool("ENABLE_CLIFF_GUARD", True),
            default_head_tilt=_env_int("DEFAULT_HEAD_TILT", 12),
            patrol_sweep_pause_s=_env_float("PATROL_SWEEP_PAUSE_S", 0.7),
            patrol_leg_duration_s=_env_float("PATROL_LEG_DURATION_S", 3.5),
            patrol_max_legs=_env_int("PATROL_MAX_LEGS", 8),
            face_hold_seconds=_env_float("FACE_HOLD_SECONDS", 3.5),
            battery_low_percent=_env_int("BATTERY_LOW_PERCENT", 20),
            battery_critical_percent=_env_int("BATTERY_CRITICAL_PERCENT", 10),
            ha_notify_service=os.getenv("HA_NOTIFY_SERVICE", "persistent_notification/create").strip(),
            xiaozhi_mcp_endpoint=(
                os.getenv("XIAOZHI_MCP_ENDPOINT") or os.getenv("MCP_ENDPOINT") or ""
            ).strip(),
            enable_tts=_env_bool("ENABLE_TTS", False),
            tts_engine=os.getenv("TTS_ENGINE", "piper"),
            tts_model=os.getenv("TTS_MODEL", "en_US-ryan-low"),
            gemini_api_key=(
                os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
            ).strip(),
            gemini_vision_model=os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite").strip(),
            vlm_min_interval_s=_env_float("VLM_MIN_INTERVAL_S", 1.5),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_vision_model=os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini").strip(),
            data_dir=Path(os.getenv("PICARX_DATA_DIR", str(default_data_dir))),
            simulate=simulate or _env_bool("PICARX_SIMULATE", False),
        )
