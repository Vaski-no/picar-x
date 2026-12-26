"""Home Assistant MQTT Discovery, Norwegian/English STT handler, and Frigate bridge.

Subscribes to:
- ``<mqtt_prefix>/cmd/#``           HA Discovery entity commands (mode, room, target, stop, sync)
- ``<stt_topic>``                   Your existing Home Assistant voice STT topic (``picarx/stt``)
- ``<frigate_prefix>/events``       Frigate object & sub_label events from your Coral on HA
- ``<frigate_prefix>/tracked_object_update``  Frigate 0.16+ real-time face recognition updates
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import PatrolConfig
from .patrol import PatrolEngine, Sighting

logger = logging.getLogger(__name__)

# Norwegian room synonyms mapped to your Dreame X60 Ultra room names
NORWEGIAN_ROOM_ALIASES: Dict[str, str] = {
    "stue": "Living Room",
    "stua": "Living Room",
    "stuen": "Living Room",
    "living room": "Living Room",
    "living": "Living Room",
    "gang": "Hallway",
    "gangen": "Hallway",
    "entre": "Hallway",
    "entreen": "Hallway",
    "hallway": "Hallway",
    "kjøkken": "Kitchen",
    "kjøkkenet": "Kitchen",
    "kjokken": "Kitchen",
    "kitchen": "Kitchen",
    "hovedsoverom": "Master Bedroom",
    "hovedsoverommet": "Master Bedroom",
    "soverom": "Master Bedroom",
    "soverommet": "Master Bedroom",
    "master bedroom": "Master Bedroom",
    "gjesterom": "Secondary Bedroom",
    "gjesterommet": "Secondary Bedroom",
    "barnerom": "Secondary Bedroom",
    "soverom 2": "Secondary Bedroom",
    "secondary bedroom": "Secondary Bedroom",
}


def parse_voice_command(text: str) -> Tuple[str, Dict[str, str]]:
    """Parse Norwegian/English voice commands from ``picarx/stt``.

    Returns ``(action, kwargs)`` where action is one of:
    ``ignore``, ``stop``, ``patrol_all``, ``patrol_room``, ``search_and_find``,
    ``follow_person``, ``sync_map``, or ``unknown``.
    """
    cleaned = text.strip()
    lowered = cleaned.lower()
    if not cleaned or lowered == "unavailable":
        return ("ignore", {})

    if any(w in lowered for w in ("stopp", "stop", "stans", "avbryt", "cancel")):
        return ("stop", {})

    if any(w in lowered for w in ("oppdater kart", "sync map", "synk kart", "hent kart")):
        return ("sync_map", {})

    if any(w in lowered for w in ("følg meg", "folg meg", "follow me", "kom hit")):
        return ("follow_person", {})

    # Room-specific patrol/check ("sjekk kjøkkenet", "patruljer stua", "check kitchen")
    for alias, canonical_room in sorted(NORWEGIAN_ROOM_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in lowered and any(
            verb in lowered for verb in ("sjekk", "patruljer", "gå til", "kjør til", "check", "patrol", "go to")
        ):
            return ("patrol_room", {"room": canonical_room})

    if any(w in lowered for w in ("patruljer", "patrol", "rundtur", "sjekk leiligheten", "sjekk hjemme")):
        return ("patrol_all", {})

    for prefix in (
        "finn ", "kan du finne ", "let etter ", "hvor er ", "søk etter ",
        "find ", "search for ", "where is ", "look for ",
    ):
        if prefix in lowered:
            idx = lowered.index(prefix) + len(prefix)
            target = cleaned[idx:].strip(" ?!.")
            if target:
                return ("search_and_find", {"target": target})

    return ("unknown", {"text": cleaned})


def parse_frigate_mqtt_message(
    topic: str,
    payload_str: str,
    frigate_prefix: str = "frigate",
    camera_name: str = "picarx",
) -> Optional[Dict[str, Any]]:
    """Extract normalized detection/face info from Frigate MQTT messages.

    Supports both ``frigate/events`` and ``frigate/tracked_object_update`` (Frigate 0.16+ face ID).
    """
    try:
        data = json.loads(payload_str)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None

    if topic == f"{frigate_prefix}/tracked_object_update":
        if data.get("camera") != camera_name:
            return None
        upd_type = str(data.get("type", "")).lower()
        if upd_type == "face":
            name = data.get("name")
            if not name or str(name).lower() == "unknown":
                return None
            return {
                "label": "person",
                "identity": str(name),
                "confidence": float(data.get("score", 0.9)),
                "event_id": data.get("id"),
            }
        return None

    if topic == f"{frigate_prefix}/events":
        after = data.get("after") or {}
        if not isinstance(after, dict) or after.get("camera") != camera_name:
            return None
        label = after.get("label")
        if not label:
            return None
        sub = after.get("sub_label")
        identity: Optional[str] = None
        if isinstance(sub, list) and sub and sub[0]:
            identity = str(sub[0])
        elif isinstance(sub, str) and sub.strip():
            identity = sub.strip()
        score = float(after.get("top_score") or after.get("score") or 0.75)
        return {
            "label": str(label),
            "identity": identity,
            "confidence": score,
            "event_id": after.get("id"),
        }

    return None


class HomeAssistantMqttBridge:
    """Publishes HA MQTT Discovery entities and routes HA/Frigate/STT messages to PatrolEngine."""

    def __init__(
        self,
        config: PatrolConfig,
        engine: PatrolEngine,
        on_sync_map: Optional[Callable[[], None]] = None,
        mqtt_client: Optional[Any] = None,
    ):
        self.config = config
        self.engine = engine
        self.on_sync_map = on_sync_map
        self._client = mqtt_client
        self._connected = False

        # Hook engine callbacks
        self.engine.on_status_change = self.publish_status
        self.engine.on_sighting = self.publish_sighting
        self.engine.on_search_found = self.publish_search_found

    def _device_info(self) -> Dict[str, Any]:
        return {
            "identifiers": [f"{self.config.mqtt_prefix}_patrol_bot"],
            "name": "PiCar-X Patrol",
            "manufacturer": "SunFounder / Custom IMX500",
            "model": "PiCar-X (Pi 4B + IMX500)",
        }

    def build_discovery_messages(self) -> List[Tuple[str, Dict[str, Any]]]:
        """Build Home Assistant MQTT Discovery payloads for all PiCar-X entities."""
        pfx = self.config.mqtt_prefix
        ha = self.config.ha_discovery_prefix
        dev = self._device_info()
        avail = f"{pfx}/availability"
        room_options = [r.name for r in self.engine.apartment_map.patrol_rooms()] or ["Living Room"]

        msgs: List[Tuple[str, Dict[str, Any]]] = [
            (
                f"{ha}/select/{pfx}_mode/config",
                {
                    "name": "Patrol Mode",
                    "unique_id": f"{pfx}_mode",
                    "state_topic": f"{pfx}/state/mode",
                    "command_topic": f"{pfx}/cmd/mode",
                    "options": list(PatrolEngine.VALID_MODES),
                    "availability_topic": avail,
                    "icon": "mdi:robot-mower",
                    "device": dev,
                },
            ),
            (
                f"{ha}/select/{pfx}_target_room/config",
                {
                    "name": "Target Room",
                    "unique_id": f"{pfx}_target_room",
                    "state_topic": f"{pfx}/state/target_room",
                    "command_topic": f"{pfx}/cmd/target_room",
                    "options": room_options,
                    "availability_topic": avail,
                    "icon": "mdi:floor-plan",
                    "device": dev,
                },
            ),
            (
                f"{ha}/text/{pfx}_search_target/config",
                {
                    "name": "Search Target",
                    "unique_id": f"{pfx}_search_target",
                    "state_topic": f"{pfx}/state/search_target",
                    "command_topic": f"{pfx}/cmd/search_target",
                    "availability_topic": avail,
                    "icon": "mdi:magnify",
                    "device": dev,
                },
            ),
            (
                f"{ha}/button/{pfx}_stop/config",
                {
                    "name": "Emergency Stop",
                    "unique_id": f"{pfx}_stop",
                    "command_topic": f"{pfx}/cmd/stop",
                    "payload_press": "STOP",
                    "availability_topic": avail,
                    "icon": "mdi:octagram-outline",
                    "device": dev,
                },
            ),
            (
                f"{ha}/button/{pfx}_sync_map/config",
                {
                    "name": "Sync Goomba Map",
                    "unique_id": f"{pfx}_sync_map",
                    "command_topic": f"{pfx}/cmd/sync_map",
                    "payload_press": "SYNC",
                    "availability_topic": avail,
                    "icon": "mdi:map-clock",
                    "device": dev,
                },
            ),
            (
                f"{ha}/sensor/{pfx}_current_room/config",
                {
                    "name": "Current Room",
                    "unique_id": f"{pfx}_current_room",
                    "state_topic": f"{pfx}/state/current_room",
                    "availability_topic": avail,
                    "icon": "mdi:map-marker",
                    "device": dev,
                },
            ),
            (
                f"{ha}/sensor/{pfx}_distance/config",
                {
                    "name": "Ultrasonic Distance",
                    "unique_id": f"{pfx}_distance",
                    "state_topic": f"{pfx}/state/distance_cm",
                    "unit_of_measurement": "cm",
                    "device_class": "distance",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                f"{ha}/sensor/{pfx}_battery/config",
                {
                    "name": "Battery",
                    "unique_id": f"{pfx}_battery",
                    "state_topic": f"{pfx}/state/battery_pct",
                    "unit_of_measurement": "%",
                    "device_class": "battery",
                    "state_class": "measurement",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                f"{ha}/sensor/{pfx}_battery_voltage/config",
                {
                    "name": "Battery Voltage",
                    "unique_id": f"{pfx}_battery_voltage",
                    "state_topic": f"{pfx}/state/battery_v",
                    "unit_of_measurement": "V",
                    "device_class": "voltage",
                    "state_class": "measurement",
                    "entity_category": "diagnostic",
                    "suggested_display_precision": 2,
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                f"{ha}/sensor/{pfx}_last_sighting/config",
                {
                    "name": "Last Sighting",
                    "unique_id": f"{pfx}_last_sighting",
                    "state_topic": f"{pfx}/state/last_sighting",
                    "json_attributes_topic": f"{pfx}/state/sightings_json",
                    "availability_topic": avail,
                    "icon": "mdi:eye-check",
                    "device": dev,
                },
            ),
            (
                f"{ha}/binary_sensor/{pfx}_obstacle/config",
                {
                    "name": "Obstacle Blocked",
                    "unique_id": f"{pfx}_obstacle",
                    "state_topic": f"{pfx}/state/obstacle",
                    "payload_on": "ON",
                    "payload_off": "OFF",
                    "device_class": "problem",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                f"{ha}/camera/{pfx}_patrol_map/config",
                {
                    "name": "Patrol Map Overlay",
                    "unique_id": f"{pfx}_patrol_map",
                    "topic": f"{pfx}/camera/patrol_map",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
            (
                f"{ha}/camera/{pfx}_last_found/config",
                {
                    "name": "Last Found Snapshot",
                    "unique_id": f"{pfx}_last_found",
                    "topic": f"{pfx}/camera/last_found",
                    "availability_topic": avail,
                    "device": dev,
                },
            ),
        ]
        return msgs

    def _create_paho_client(self) -> Any:
        import paho.mqtt.client as mqtt  # type: ignore

        if hasattr(mqtt, "CallbackAPIVersion"):
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
        else:
            client = mqtt.Client()
        if self.config.mqtt_username:
            client.username_pw_set(self.config.mqtt_username, self.config.mqtt_password)
        client.will_set(f"{self.config.mqtt_prefix}/availability", "offline", retain=True)
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        return client

    def start(self) -> None:
        if self._client is None:
            self._client = self._create_paho_client()
            self._client.connect(self.config.mqtt_host, self.config.mqtt_port, 60)
            self._client.loop_start()
        else:
            # Injected mock client (tests)
            self._on_connect(self._client, None, None, 0)

    def stop(self) -> None:
        if self._client is not None:
            try:
                self._publish(f"{self.config.mqtt_prefix}/availability", "offline", retain=True)
                if hasattr(self._client, "loop_stop"):
                    self._client.loop_stop()
                if hasattr(self._client, "disconnect"):
                    self._client.disconnect()
            except Exception:
                pass
        self._connected = False

    def _publish(self, topic: str, payload: Any, retain: bool = False) -> None:
        if self._client is None:
            return
        if isinstance(payload, (dict, list)):
            payload = json.dumps(payload)
        self._client.publish(topic, payload, retain=retain)

    def _on_connect(self, client: Any, userdata: Any, flags: Any, rc: int) -> None:
        if rc != 0:
            logger.error("MQTT broker rejected connection (rc=%s)", rc)
            return
        self._connected = True
        pfx = self.config.mqtt_prefix
        fp = self.config.frigate_topic_prefix
        topics = [
            f"{pfx}/cmd/#",
            self.config.stt_topic,
            f"{fp}/events",
            f"{fp}/tracked_object_update",
        ]
        for topic in topics:
            client.subscribe(topic)

        self._publish(f"{pfx}/availability", "online", retain=True)
        self.publish_discovery()
        self.publish_status(self.engine.get_status())
        self.publish_patrol_map()
        logger.info("Connected to MQTT broker and published HA Discovery for %s", pfx)

    def publish_discovery(self) -> None:
        for topic, payload in self.build_discovery_messages():
            self._publish(topic, payload, retain=True)

    def publish_status(self, status: Dict[str, Any]) -> None:
        pfx = self.config.mqtt_prefix
        self._publish(f"{pfx}/state/mode", status["mode"], retain=True)
        self._publish(f"{pfx}/state/current_room", status["current_room"], retain=True)
        self._publish(f"{pfx}/state/target_room", status["target_room"], retain=True)
        self._publish(f"{pfx}/state/search_target", status["search_target"], retain=True)
        self._publish(f"{pfx}/state/distance_cm", str(status["distance_cm"]))
        self._publish(f"{pfx}/state/obstacle", "ON" if status["obstacle_blocked"] else "OFF")
        if status.get("battery_percent") is not None:
            self._publish(f"{pfx}/state/battery_pct", str(status["battery_percent"]), retain=True)
        if status.get("battery_voltage") is not None:
            self._publish(f"{pfx}/state/battery_v", f"{float(status['battery_voltage']):.2f}", retain=True)
        self._publish(f"{pfx}/state/json", status)

    def publish_patrol_map(self) -> None:
        try:
            png = self.engine.render_patrol_map_png()
            self._publish(f"{self.config.mqtt_prefix}/camera/patrol_map", png, retain=True)
        except Exception as exc:
            logger.debug("Could not publish patrol map overlay: %s", exc)

    def publish_sighting(self, sighting: Sighting) -> None:
        pfx = self.config.mqtt_prefix
        who = sighting.identity or sighting.label
        self._publish(f"{pfx}/state/last_sighting", f"{who} in {sighting.room}", retain=True)
        self._publish(
            f"{pfx}/state/sightings_json",
            {"latest": self.engine.sightings.latest_all()},
            retain=True,
        )
        self.publish_patrol_map()

    def publish_search_found(self, sighting: Sighting, snapshot_jpeg: bytes) -> None:
        pfx = self.config.mqtt_prefix
        who = sighting.identity or sighting.label
        self.publish_sighting(sighting)
        self._publish(
            f"{pfx}/event/found",
            {
                "target": who,
                "label": sighting.label,
                "identity": sighting.identity,
                "room": sighting.room,
                "confidence": sighting.confidence,
                "source": sighting.source,
                "timestamp": sighting.timestamp,
            },
        )
        if snapshot_jpeg:
            self._publish(f"{pfx}/camera/last_found", snapshot_jpeg, retain=True)

    def handle_message(self, topic: str, payload_str: str) -> None:
        """Process an incoming MQTT message (public helper for easy unit testing)."""
        pfx = self.config.mqtt_prefix
        fp = self.config.frigate_topic_prefix

        # 1. Frigate Coral events & face recognition updates
        if topic in (f"{fp}/events", f"{fp}/tracked_object_update"):
            parsed = parse_frigate_mqtt_message(
                topic, payload_str, frigate_prefix=fp, camera_name=self.config.frigate_camera_name
            )
            if parsed:
                self.engine.ingest_frigate_detection(
                    label=parsed["label"],
                    confidence=parsed["confidence"],
                    identity=parsed["identity"],
                )
            return

        # 2. Voice commands from Home Assistant Assist (picarx/stt)
        if topic == self.config.stt_topic:
            action, kwargs = parse_voice_command(payload_str)
            if action == "ignore":
                return
            if action == "stop":
                self.engine.stop_active_task()
            elif action == "patrol_all":
                self.engine.set_mode("patrol_all")
            elif action == "patrol_room":
                self.engine.set_mode("patrol_room", target_room=kwargs["room"])
            elif action == "search_and_find":
                self.engine.set_mode("search_and_find", search_target=kwargs["target"])
            elif action == "follow_person":
                self.engine.set_mode("follow_person")
            elif action == "sync_map" and self.on_sync_map:
                self.on_sync_map()
            return

        # 3. HA MQTT Discovery control commands
        if topic == f"{pfx}/cmd/mode":
            logger.info("MQTT command %s = %s", topic, payload_str)
            try:
                self.engine.set_mode(payload_str)
            except ValueError as exc:
                logger.warning("Invalid mode via MQTT: %s", exc)
        elif topic == f"{pfx}/cmd/target_room":
            logger.info("MQTT command %s = %s", topic, payload_str)
            self.engine.set_target_room(payload_str)
        elif topic == f"{pfx}/cmd/search_target":
            logger.info("MQTT command %s = %s", topic, payload_str)
            self.engine.set_search_target(payload_str)
            # Automatically start search if a non-empty target is entered in HA
            if payload_str.strip():
                self.engine.set_mode("search_and_find", search_target=payload_str)
        elif topic == f"{pfx}/cmd/stop":
            logger.info("MQTT command %s = %s", topic, payload_str)
            self.engine.stop_active_task()
        elif topic == f"{pfx}/cmd/sync_map" and self.on_sync_map:
            logger.info("MQTT command %s = %s", topic, payload_str)
            self.on_sync_map()

    def _on_message(self, client: Any, userdata: Any, msg: Any) -> None:
        try:
            payload = msg.payload.decode("utf-8", errors="replace")
            self.handle_message(msg.topic, payload)
        except Exception as exc:
            logger.exception("Error handling MQTT message on %s: %s", msg.topic, exc)
