#!/usr/bin/env python3
"""Main entry point for PiCar-X IMX500 Home Patrol & Search-and-Find."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import signal
import sys
import time
from typing import Optional

from .config import PatrolConfig
from .dreame_map import ApartmentMap, DreameMapClient, load_apartment_map_from_file
from .ha_mqtt import HomeAssistantMqttBridge
from .navigator import CarHardware, SafetyNavigator, SimulatedCar
from .patrol import PatrolEngine
from .vision_imx500 import VisionService
from .xiaozhi_mcp import XiaozhiMcpBridge

logger = logging.getLogger("picarx_patrol")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_initial_map(config: PatrolConfig) -> ApartmentMap:
    cache_json = config.data_dir / "dreame_map_attributes.json"
    cache_png = config.data_dir / "goomba_base_map.png"
    sample_json = REPO_ROOT / "config" / "goomba_map_sample.json"

    if config.ha_token and not config.simulate:
        try:
            client = DreameMapClient(config.ha_url, config.ha_token, config.dreame_map_entity)
            apt = client.sync(cache_dir=config.data_dir, fetch_image=True)
            logger.info(
                "Synced live Dreame map '%s' (%d patrol rooms)",
                config.dreame_map_entity,
                len(apt.patrol_rooms()),
            )
            return apt
        except Exception as exc:
            logger.warning("Live Dreame map sync failed (%s); falling back to cached/sample map.", exc)

    if cache_json.is_file():
        return load_apartment_map_from_file(cache_json, cache_png if cache_png.is_file() else None)

    return load_apartment_map_from_file(sample_json)


def _create_car(config: PatrolConfig) -> CarHardware:
    if config.simulate:
        return SimulatedCar()
    from picarx import Picarx  # type: ignore

    return Picarx()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PiCar-X IMX500 Home Patrol & Search-and-Find")
    parser.add_argument("--env", type=Path, default=None, help="Path to .env file")
    parser.add_argument("--simulate", action="store_true", help="Run with simulated car and camera (no Pi hardware)")
    parser.add_argument("--no-mqtt", action="store_true", help="Skip connecting to MQTT broker")
    parser.add_argument("--sync-map-only", action="store_true", help="Sync Goomba's map from HA, render overlay, and exit")
    parser.add_argument("--mode", choices=PatrolEngine.VALID_MODES, default="idle", help="Initial mode")
    parser.add_argument("--room", default=None, help="Initial target room")
    parser.add_argument("--target", default=None, help="Initial search target")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = PatrolConfig.from_env(env_path=args.env, simulate=args.simulate)
    config.data_dir.mkdir(parents=True, exist_ok=True)
    apartment = _load_initial_map(config)

    if args.sync_map_only:
        out_png = config.data_dir / "patrol_map_preview.png"
        out_png.write_bytes(apartment.render_overlay_png(car_pose=apartment.charger_position))
        logger.info("Saved patrol map preview to %s", out_png)
        for room in apartment.patrol_rooms():
            logger.info("  Active room #%d: %s (center=%s)", room.room_id, room.name, room.center.to_dict())
        return 0

    car = _create_car(config)
    navigator = SafetyNavigator(car=car, config=config, apartment_map=apartment)
    vision = VisionService(
        model_path=config.imx500_model_path,
        labels_path=config.imx500_labels_path,
        threshold=config.detection_threshold,
        width=config.camera_width,
        height=config.camera_height,
        fps=config.camera_fps,
        hflip=config.camera_hflip,
        vflip=config.camera_vflip,
        enable_apriltags=config.enable_apriltags,
        stream_host=config.stream_host,
        stream_port=config.stream_port,
        simulate=config.simulate,
    )
    engine = PatrolEngine(config=config, apartment_map=apartment, vision=vision, navigator=navigator)

    bridge: Optional[HomeAssistantMqttBridge] = None

    def _resync_map() -> None:
        if not config.ha_token:
            logger.warning("HA_TOKEN not configured; cannot sync live map.")
            return
        try:
            client = DreameMapClient(config.ha_url, config.ha_token, config.dreame_map_entity)
            fresh = client.sync(cache_dir=config.data_dir, fetch_image=True)
            engine.update_apartment_map(fresh)
            if bridge:
                bridge.publish_discovery()
                bridge.publish_patrol_map()
        except Exception as exc:
            logger.error("On-demand Dreame map sync failed: %s", exc)

    if not args.no_mqtt:
        bridge = HomeAssistantMqttBridge(config=config, engine=engine, on_sync_map=_resync_map)

    xiaozhi_mcp: Optional[XiaozhiMcpBridge] = None
    if config.xiaozhi_mcp_endpoint:
        xiaozhi_mcp = XiaozhiMcpBridge(config=config, engine=engine)

    stop_requested = False

    def _handle_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        if stop_requested:
            logger.warning("Second interrupt received; forcing immediate exit.")
            try:
                navigator.emergency_stop()
            except Exception:
                pass
            import os

            os._exit(130)
        stop_requested = True
        logger.info("Interrupt received; shutting down (press Ctrl+C again to force exit)...")

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        navigator.start()
        vision.start(start_http=True)
        if bridge:
            bridge.start()
        if xiaozhi_mcp:
            xiaozhi_mcp.start()
        engine.check_battery_alerts()
        if args.mode != "idle":
            engine.set_mode(args.mode, target_room=args.room, search_target=args.target)

        if config.gemini_api_key:
            logger.info("Custom object VLM enabled: Google Gemini (%s)", config.gemini_vision_model)
        elif config.openai_api_key:
            logger.info("Custom object VLM enabled: OpenAI (%s)", config.openai_vision_model)

        logger.info("PiCar-X Patrol running (mode=%s, stream=http://<pi-ip>:%d/mjpg)", engine.mode, config.stream_port)
        last_telemetry_push = time.monotonic()
        while not stop_requested:
            time.sleep(0.25)
            if (time.monotonic() - last_telemetry_push) >= 15.0:
                last_telemetry_push = time.monotonic()
                engine.check_battery_alerts()
                if bridge:
                    bridge.publish_status(engine.get_status())
    finally:
        logger.info("Shutting down PiCar-X Patrol...")
        engine.stop_active_task()
        if xiaozhi_mcp:
            xiaozhi_mcp.stop()
        navigator.stop()
        if bridge:
            bridge.stop()
        vision.stop()
        logger.info("PiCar-X Patrol stopped cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
