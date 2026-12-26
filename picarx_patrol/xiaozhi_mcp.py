"""XiaoZhi ESP32-S3 MCP-over-WebSocket bridge for PiCar-X Patrol.

Connects outbound to a XiaoZhi MCP access point (such as ``wss://api.xiaozhi.me/mcp/?token=...``
or a self-hosted ``xiaozhi-esp32-server`` endpoint) and exposes PiCar-X patrol, search,
camera inspection, status/battery, and safe manual driving as standard MCP JSON-RPC 2.0 tools.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import urllib.parse
import urllib.request

from .config import PatrolConfig
from .ha_mqtt import NORWEGIAN_ROOM_ALIASES
from .patrol import PatrolEngine

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "picarx-patrol", "version": "1.0.0"}


def redact_mcp_url(url: str) -> str:
    """Mask query token parameters so JWT secrets are never written to logs."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if not parsed.query:
            return url
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        redacted = [
            (k, "***" if k.lower() in ("token", "key", "secret", "auth") else v)
            for k, v in pairs
        ]
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(redacted), parsed.fragment)
        )
    except Exception:
        return "<redacted-mcp-url>"


def describe_frame_with_openai_vision(
    jpeg_bytes: bytes,
    question: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    timeout_s: float = 15.0,
) -> Optional[str]:
    """Answer a free-form visual question about a PiCar-X camera snapshot via OpenAI Vision."""
    if not api_key or not jpeg_bytes:
        return None

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    body = {
        "model": model,
        "max_tokens": 180,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the eyes of a small indoor robot car (PiCar-X). "
                    "Answer the user's question concisely in 1-2 sentences based on the camera image."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                    },
                ],
            },
        ],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return str(content).strip() if content else None
    except Exception as exc:
        logger.warning("OpenAI Vision describe call failed: %s", exc)
        return None


class XiaozhiMcpBridge:
    """MCP JSON-RPC 2.0 server piped over a XiaoZhi WebSocket MCP endpoint."""

    def __init__(
        self,
        config: PatrolConfig,
        engine: PatrolEngine,
        vision_describer: Optional[Callable[[bytes, str], Optional[str]]] = None,
    ):
        self.config = config
        self.engine = engine
        self._vision_describer = vision_describer
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return MCP tool definitions exposed to the XiaoZhi voice agent."""
        rooms = [r.name for r in self.engine.apartment_map.patrol_rooms()]
        room_hint = ", ".join(rooms) if rooms else "Living Room, Hallway, Kitchen"
        return [
            {
                "name": "picar_status",
                "description": (
                    "Get PiCar-X robot car status: current patrol mode, room, 2S battery "
                    "percentage and voltage, obstacle distance, available patrol rooms, "
                    "and recent person/object sightings."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "picar_patrol",
                "description": (
                    "Start patrolling the apartment or a specific room with PiCar-X. "
                    f"Available patrol rooms: {room_hint}. Omit 'room' to patrol all rooms."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "room": {
                            "type": "string",
                            "description": (
                                "Optional room name in English or Norwegian "
                                f"(e.g. {room_hint}). Leave empty to patrol the whole apartment."
                            ),
                        },
                    },
                },
            },
            {
                "name": "picar_find",
                "description": (
                    "Send PiCar-X to search the apartment for a person by name "
                    "(using Frigate face recognition) or an object (e.g. person, cat, phone, remote, keys)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "description": "Name of the person or object to search for.",
                        },
                    },
                    "required": ["target"],
                },
            },
            {
                "name": "picar_follow",
                "description": (
                    "Put PiCar-X into follow-person mode so it follows the nearest person "
                    "and locks its pan-tilt camera onto their face."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "picar_stop",
                "description": (
                    "Immediately stop PiCar-X motors and cancel any active patrol, search, or follow task."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
            },
            {
                "name": "picar_look",
                "description": (
                    "Look through PiCar-X's Raspberry Pi AI Camera (IMX500) right now. "
                    "Optionally pan/tilt the camera head first and/or ask a visual question."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pan": {
                            "type": "number",
                            "description": "Optional camera pan angle in degrees (-75 left to +75 right).",
                        },
                        "tilt": {
                            "type": "number",
                            "description": "Optional camera tilt angle in degrees (-20 down to +45 up).",
                        },
                        "question": {
                            "type": "string",
                            "description": "Optional question about what the camera sees.",
                        },
                    },
                },
            },
            {
                "name": "picar_move",
                "description": (
                    "Drive PiCar-X manually for a short safe distance with ultrasonic/cliff "
                    "obstacle protection enabled."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "enum": ["forward", "backward", "left", "right"],
                            "description": "Direction to move.",
                        },
                        "duration_s": {
                            "type": "number",
                            "description": "Drive duration in seconds (0.3 to 3.0, default 1.0).",
                        },
                    },
                    "required": ["direction"],
                },
            },
        ]

    def _resolve_room_name(self, raw_room: str) -> Optional[str]:
        cleaned = raw_room.strip()
        if not cleaned:
            return None
        mapped = NORWEGIAN_ROOM_ALIASES.get(cleaned.lower(), cleaned)
        rm = self.engine.apartment_map.room_by_name(mapped)
        if rm and rm.patrol_enabled:
            return rm.name
        return None

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute one MCP tool call and return an MCP ``tools/call`` result object."""
        args = arguments if isinstance(arguments, dict) else {}
        try:
            if name == "picar_status":
                status = self.engine.get_status()
                patrol_rooms = [r.name for r in self.engine.apartment_map.patrol_rooms()]
                recent = self.engine.sightings.latest_all()[:5]
                payload = {
                    "mode": status["mode"],
                    "current_room": status["current_room"],
                    "target_room": status["target_room"],
                    "search_target": status["search_target"],
                    "battery_percent": status.get("battery_percent"),
                    "battery_voltage": status.get("battery_voltage"),
                    "low_battery": status.get("low_battery", False),
                    "distance_cm": status["distance_cm"],
                    "obstacle_blocked": status["obstacle_blocked"],
                    "patrol_rooms": patrol_rooms,
                    "recent_sightings": recent,
                }
                return self._ok(payload)

            if name == "picar_patrol":
                raw_room = str(args.get("room") or "").strip()
                if raw_room:
                    resolved = self._resolve_room_name(raw_room)
                    if not resolved:
                        valid = [r.name for r in self.engine.apartment_map.patrol_rooms()]
                        return self._err(
                            f"Room '{raw_room}' is not an active patrol room. Available rooms: {', '.join(valid)}."
                        )
                    self.engine.set_mode("patrol_room", target_room=resolved)
                    return self._ok({"status": "started", "mode": "patrol_room", "room": resolved})
                self.engine.set_mode("patrol_all")
                return self._ok(
                    {
                        "status": "started",
                        "mode": "patrol_all",
                        "rooms": [r.name for r in self.engine.apartment_map.patrol_rooms()],
                    }
                )

            if name == "picar_find":
                target = str(args.get("target") or "").strip()
                if not target:
                    return self._err("Missing required 'target' parameter.")
                last_seen = self.engine.sightings.lookup(target)
                self.engine.set_mode("search_and_find", search_target=target)
                resp: Dict[str, Any] = {
                    "status": "searching",
                    "mode": "search_and_find",
                    "target": target,
                }
                if last_seen:
                    resp["last_known_sighting"] = last_seen.to_dict()
                return self._ok(resp)

            if name == "picar_follow":
                self.engine.set_mode("follow_person")
                return self._ok({"status": "started", "mode": "follow_person"})

            if name == "picar_stop":
                self.engine.stop_active_task()
                return self._ok({"status": "stopped", "mode": "idle"})

            if name == "picar_look":
                pan_arg = args.get("pan")
                tilt_arg = args.get("tilt")
                if pan_arg is not None or tilt_arg is not None:
                    cur_pan = getattr(self.engine.navigator, "_pan_angle", 0.0)
                    cur_tilt = getattr(self.engine.navigator, "_tilt_angle", float(self.config.default_head_tilt))
                    new_pan = max(-75.0, min(75.0, float(pan_arg))) if pan_arg is not None else cur_pan
                    new_tilt = max(-20.0, min(45.0, float(tilt_arg))) if tilt_arg is not None else cur_tilt
                    self.engine.navigator.set_camera_pose(new_pan, new_tilt, smooth=True)
                    if not self.config.simulate:
                        time.sleep(0.25)

                detections = self.engine.vision.get_latest_detections()
                faces = self.engine.vision.get_latest_faces()
                tags = self.engine.vision.get_latest_tags()
                status = self.engine.get_status()
                det_summary = [
                    {"label": d.label, "confidence": round(d.confidence, 2)}
                    for d in detections
                ]
                result: Dict[str, Any] = {
                    "current_room": status["current_room"],
                    "distance_cm": status["distance_cm"],
                    "detections": det_summary,
                    "faces_detected": len(faces),
                    "apriltags": [t.tag_id for t in tags],
                }
                question = str(args.get("question") or "").strip()
                if question:
                    jpeg = self.engine.vision.get_snapshot_jpeg(annotated=False)
                    answer: Optional[str] = None
                    if self._vision_describer is not None:
                        answer = self._vision_describer(jpeg, question)
                    elif self.config.openai_api_key:
                        answer = describe_frame_with_openai_vision(
                            jpeg,
                            question,
                            api_key=self.config.openai_api_key,
                            model=self.config.openai_vision_model,
                        )
                    if answer:
                        result["vision_answer"] = answer
                    else:
                        result["vision_note"] = (
                            "Detailed VLM description unavailable (OPENAI_API_KEY not configured); "
                            "returning live IMX500 object detections instead."
                        )
                return self._ok(result)

            if name == "picar_move":
                direction = str(args.get("direction") or "").strip().lower()
                if direction not in ("forward", "backward", "left", "right"):
                    return self._err("direction must be one of: forward, backward, left, right")
                duration_s = float(args.get("duration_s", 1.0))
                duration_s = max(0.3, min(3.0, duration_s))

                # Cancel any autonomous patrol before a manual move
                if self.engine.mode != "idle":
                    self.engine.stop_active_task()

                nav = self.engine.navigator
                if direction == "forward":
                    ok = nav.safe_forward(duration_s=duration_s, steer_angle=0.0)
                elif direction == "left":
                    ok = nav.safe_forward(duration_s=duration_s, steer_angle=-25.0)
                elif direction == "right":
                    ok = nav.safe_forward(duration_s=duration_s, steer_angle=25.0)
                else:
                    nav.safe_backward(duration_s=duration_s, steer_angle=0.0)
                    ok = True

                safety = nav.get_safety_status()
                return self._ok(
                    {
                        "direction": direction,
                        "duration_s": round(duration_s, 2),
                        "completed": ok,
                        "distance_cm": round(safety.distance_cm, 1),
                        "obstacle_blocked": safety.obstacle_blocked,
                        "stuck_detected": safety.stuck_detected,
                    }
                )

            return self._err(f"Unknown tool '{name}'")
        except Exception as exc:
            logger.exception("XiaoZhi MCP tool '%s' error: %s", name, exc)
            return self._err(f"Tool '{name}' failed: {exc}")

    @staticmethod
    def _ok(payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": False,
        }

    @staticmethod
    def _err(message: str) -> Dict[str, Any]:
        return {
            "content": [{"type": "text", "text": message}],
            "isError": True,
        }

    def handle_jsonrpc_message(self, raw_text: str) -> Optional[str]:
        """Process a single JSON-RPC 2.0 MCP message and return a JSON response (or None for notifications)."""
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            )

        if not isinstance(msg, dict):
            return None

        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no "id" and must not produce a JSON-RPC reply
        if req_id is None:
            if method == "notifications/initialized":
                logger.info("XiaoZhi MCP session initialized.")
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion") or MCP_PROTOCOL_VERSION
            result = {
                "protocolVersion": str(client_version),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            }
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result})

        if method == "ping":
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}})

        if method == "tools/list":
            return json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
            )

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            logger.info("XiaoZhi MCP tools/call: %s(%s)", tool_name, tool_args)
            call_result = self.call_tool(tool_name, tool_args)
            return json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "result": call_result},
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        )

    def start(self) -> None:
        """Start the background WebSocket MCP client thread if an endpoint URL is configured."""
        endpoint = self.config.xiaozhi_mcp_endpoint.strip()
        if not endpoint:
            return
        if self._thread and self._thread.is_alive():
            return
        try:
            import websockets  # noqa: F401
        except ImportError:
            logger.warning(
                "XIAOZHI_MCP_ENDPOINT is set, but 'websockets' is not installed. "
                "Install it with: sudo apt install -y python3-websockets  (or pip install websockets)"
            )
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_thread, name="picarx-xiaozhi-mcp", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        loop = self._loop
        if loop and loop.is_running():
            try:
                for task in asyncio.all_tasks(loop):
                    loop.call_soon_threadsafe(task.cancel)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._connected = False

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._connect_loop())
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("XiaoZhi MCP event loop exited: %s", exc)
        finally:
            self._connected = False
            self._loop = None
            try:
                loop.close()
            except Exception:
                pass

    async def _connect_loop(self) -> None:
        import websockets  # type: ignore

        url = self.config.xiaozhi_mcp_endpoint.strip()
        safe_url = redact_mcp_url(url)
        backoff_s = 2.0

        while not self._stop_event.is_set():
            try:
                logger.info("Connecting to XiaoZhi MCP endpoint %s ...", safe_url)
                async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                    self._connected = True
                    backoff_s = 2.0
                    logger.info(
                        "Connected to XiaoZhi MCP endpoint (%d tools registered)",
                        len(self.list_tools()),
                    )
                    async for raw in ws:
                        if self._stop_event.is_set():
                            break
                        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                        reply = await asyncio.to_thread(self.handle_jsonrpc_message, text)
                        if reply is not None:
                            await ws.send(reply)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._connected = False
                if self._stop_event.is_set():
                    break
                logger.warning(
                    "XiaoZhi MCP disconnected (%s); retrying in %.0fs...",
                    exc,
                    backoff_s,
                )
                for _ in range(int(backoff_s * 4)):
                    if self._stop_event.is_set():
                        break
                    await asyncio.sleep(0.25)
                backoff_s = min(60.0, backoff_s * 2.0)
            finally:
                self._connected = False
