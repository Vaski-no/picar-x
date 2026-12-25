"""Dreame X60 Ultra Home Assistant map importer, room graph, and patrol overlay.

Pulls live room geometry, calibration points, no-go areas, charger/vacuum poses,
and the rendered map image from Home Assistant's ``Tasshack/dreame-vacuum``
camera entity (e.g. ``camera.goomba_map``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore


_POINT_RE = re.compile(
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
    r"(?:\s*,\s*a\s*=\s*(-?\d+(?:\.\d+)?))?\s*\)"
)


@dataclass(frozen=True)
class WorldPose:
    """Position in Dreame world millimeters and optional heading in degrees."""

    x_mm: float
    y_mm: float
    angle_deg: Optional[float] = None

    def distance_to(self, other: "WorldPose") -> float:
        return math.hypot(self.x_mm - other.x_mm, self.y_mm - other.y_mm)

    def to_dict(self) -> Dict[str, Any]:
        return {"x_mm": round(self.x_mm, 1), "y_mm": round(self.y_mm, 1), "angle_deg": self.angle_deg}


@dataclass(frozen=True)
class RectZone:
    """Axis-aligned rectangle in Dreame world millimeters."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def contains(self, x_mm: float, y_mm: float, margin_mm: float = 0.0) -> bool:
        return (
            (self.x0 - margin_mm) <= x_mm <= (self.x1 + margin_mm)
            and (self.y0 - margin_mm) <= y_mm <= (self.y1 + margin_mm)
        )

    def intersection_area(self, other: "RectZone") -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return (ix1 - ix0) * (iy1 - iy0)

    def expanded(self, margin_mm: float) -> "RectZone":
        return RectZone(
            self.x0 - margin_mm,
            self.y0 - margin_mm,
            self.x1 + margin_mm,
            self.y1 + margin_mm,
        )


@dataclass
class RoomInfo:
    """Single room parsed from ``camera.<dreame>_map`` ``rooms`` attribute."""

    room_id: int
    name: str
    bounds: RectZone
    center: WorldPose
    order: int = 0
    floor_material: str = ""
    excluded_by_no_go: bool = False
    no_go_overlap_ratio: float = 0.0

    @property
    def patrol_enabled(self) -> bool:
        return not self.excluded_by_no_go

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": self.room_id,
            "name": self.name,
            "bounds_mm": [self.bounds.x0, self.bounds.y0, self.bounds.x1, self.bounds.y1],
            "center": self.center.to_dict(),
            "order": self.order,
            "floor_material": self.floor_material,
            "patrol_enabled": self.patrol_enabled,
            "no_go_overlap_ratio": round(self.no_go_overlap_ratio, 3),
        }


@dataclass
class MapCalibration:
    """Affine transform mapping Dreame world mm <-> rendered PNG map pixels."""

    # px = a0 + ax * x_mm + ay * y_mm
    # py = b0 + bx * x_mm + by * y_mm
    a0: float
    ax: float
    ay: float
    b0: float
    bx: float
    by: float

    @classmethod
    def from_points(cls, calibration_points: Sequence[Dict[str, Dict[str, float]]]) -> "MapCalibration":
        if len(calibration_points) < 3:
            raise ValueError("At least 3 calibration_points are required for affine calibration")
        p0, p1, p2 = calibration_points[0], calibration_points[1], calibration_points[2]
        vx0, vy0 = float(p0["vacuum"]["x"]), float(p0["vacuum"]["y"])
        vx1, vy1 = float(p1["vacuum"]["x"]), float(p1["vacuum"]["y"])
        vx2, vy2 = float(p2["vacuum"]["x"]), float(p2["vacuum"]["y"])

        mx0, my0 = float(p0["map"]["x"]), float(p0["map"]["y"])
        mx1, my1 = float(p1["map"]["x"]), float(p1["map"]["y"])
        mx2, my2 = float(p2["map"]["x"]), float(p2["map"]["y"])

        # Solve 3x3 linear system using Cramer's rule (no numpy required)
        det = (
            (vx1 - vx0) * (vy2 - vy0)
            - (vx2 - vx0) * (vy1 - vy0)
        )
        if abs(det) < 1e-9:
            raise ValueError("Degenerate calibration_points: points are collinear")

        ax = ((mx1 - mx0) * (vy2 - vy0) - (mx2 - mx0) * (vy1 - vy0)) / det
        ay = ((vx1 - vx0) * (mx2 - mx0) - (vx2 - vx0) * (mx1 - mx0)) / det
        a0 = mx0 - ax * vx0 - ay * vy0

        bx = ((my1 - my0) * (vy2 - vy0) - (my2 - my0) * (vy1 - vy0)) / det
        by = ((vx1 - vx0) * (my2 - my0) - (vx2 - vx0) * (my1 - my0)) / det
        b0 = my0 - bx * vx0 - by * vy0

        return cls(a0=a0, ax=ax, ay=ay, b0=b0, bx=bx, by=by)

    def world_to_pixel(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        px = self.a0 + self.ax * x_mm + self.ay * y_mm
        py = self.b0 + self.bx * x_mm + self.by * y_mm
        return (px, py)

    def pixel_to_world(self, px: float, py: float) -> Tuple[float, float]:
        det = self.ax * self.by - self.ay * self.bx
        if abs(det) < 1e-12:
            raise ValueError("Singular calibration matrix")
        dx = px - self.a0
        dy = py - self.b0
        x_mm = (dx * self.by - dy * self.ay) / det
        y_mm = (self.ax * dy - self.bx * dx) / det
        return (x_mm, y_mm)

    @property
    def mm_per_pixel(self) -> float:
        scale_x = math.hypot(self.ax, self.bx)
        if scale_x <= 0:
            return 0.0
        return 1.0 / scale_x


@dataclass
class AprilTagAnchor:
    """Physical AprilTag placed in the apartment and pinned to the Dreame map."""

    tag_id: int
    room_name: str
    pose: WorldPose
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag_id": self.tag_id,
            "room_name": self.room_name,
            "pose": self.pose.to_dict(),
            "description": self.description,
        }


def parse_point(raw: Any) -> Optional[WorldPose]:
    """Parse Dreame Point representations (dict, list, or '(x, y, a = deg)' str)."""
    if raw is None:
        return None
    if isinstance(raw, WorldPose):
        return raw
    if isinstance(raw, dict):
        if "x" in raw and "y" in raw:
            ang = raw.get("a", raw.get("angle"))
            return WorldPose(float(raw["x"]), float(raw["y"]), float(ang) if ang is not None else None)
        return None
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        ang = float(raw[2]) if len(raw) >= 3 and raw[2] is not None else None
        return WorldPose(float(raw[0]), float(raw[1]), ang)
    if isinstance(raw, str):
        match = _POINT_RE.search(raw)
        if match:
            x = float(match.group(1))
            y = float(match.group(2))
            ang = float(match.group(3)) if match.group(3) is not None else None
            return WorldPose(x, y, ang)
    return None


def parse_zone_polygon(raw_zone: Any) -> Optional[RectZone]:
    """Convert Dreame 8-value polygon, 4-value box, or ``Area.as_dict()`` to RectZone.

    Home Assistant's REST API serializes ``Tasshack/dreame-vacuum`` ``Area`` objects via
    ``Area.as_dict()`` as ``{x0, y0, x1, y1, x2, y2, x3, y3, angle}``, where ``(x0, y0)``
    and ``(x1, y1)`` are adjacent corners along one edge. Reading all present corner
    pairs preserves the full rectangle bounds (and accounts for optional ``angle``).
    """
    if isinstance(raw_zone, RectZone):
        return raw_zone
    if isinstance(raw_zone, dict):
        pts: List[Tuple[float, float]] = []
        for idx in range(4):
            xk, yk = f"x{idx}", f"y{idx}"
            if xk in raw_zone and yk in raw_zone and raw_zone[xk] is not None and raw_zone[yk] is not None:
                pts.append((float(raw_zone[xk]), float(raw_zone[yk])))
        if len(pts) >= 2:
            angle = raw_zone.get("angle")
            if angle and len(pts) == 4:
                theta = -float(angle) * math.pi / 180.0
                cos_a = math.cos(theta)
                sin_a = math.sin(theta)
                cx = sum(p[0] for p in pts) / 4.0
                cy = sum(p[1] for p in pts) / 4.0
                pts = [
                    (
                        (px - cx) * cos_a + (py - cy) * sin_a + cx,
                        -(px - cx) * sin_a + (py - cy) * cos_a + cy,
                    )
                    for px, py in pts
                ]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return RectZone(min(xs), min(ys), max(xs), max(ys))
        return None
    if isinstance(raw_zone, (list, tuple)):
        if len(raw_zone) == 4:
            x0, y0, x1, y1 = [float(v) for v in raw_zone]
            return RectZone(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if len(raw_zone) >= 6 and len(raw_zone) % 2 == 0:
            xs = [float(raw_zone[i]) for i in range(0, len(raw_zone), 2)]
            ys = [float(raw_zone[i + 1]) for i in range(0, len(raw_zone), 2)]
            return RectZone(min(xs), min(ys), max(xs), max(ys))
    return None


@dataclass
class ApartmentMap:
    """Parsed Dreame apartment map with room adjacency and patrol planning helpers."""

    entity_id: str
    calibration: Optional[MapCalibration]
    rooms: Dict[int, RoomInfo]
    no_go_areas: List[RectZone] = field(default_factory=list)
    charger_position: Optional[WorldPose] = None
    vacuum_position: Optional[WorldPose] = None
    virtual_walls: List[Tuple[WorldPose, WorldPose]] = field(default_factory=list)
    impassable_thresholds: List[Any] = field(default_factory=list)
    tag_anchors: Dict[int, AprilTagAnchor] = field(default_factory=dict)
    base_map_png: Optional[bytes] = None

    @classmethod
    def from_ha_attributes(
        cls,
        attributes: Dict[str, Any],
        entity_id: str = "camera.goomba_map",
        base_map_png: Optional[bytes] = None,
        no_go_exclude_ratio: float = 0.65,
    ) -> "ApartmentMap":
        cal_points = attributes.get("calibration_points") or []
        calibration = MapCalibration.from_points(cal_points) if len(cal_points) >= 3 else None

        no_go_areas: List[RectZone] = []
        for raw_zone in attributes.get("no_go_areas") or []:
            rect = parse_zone_polygon(raw_zone)
            if rect:
                no_go_areas.append(rect)

        rooms: Dict[int, RoomInfo] = {}
        raw_rooms = attributes.get("rooms") or {}
        if isinstance(raw_rooms, dict):
            room_items = raw_rooms.items()
        else:
            room_items = [(r.get("room_id", idx), r) for idx, r in enumerate(raw_rooms)]

        for key, r in room_items:
            if not isinstance(r, dict):
                continue
            rid = int(r.get("room_id", key))
            x0, x1 = float(r.get("x0", 0)), float(r.get("x1", 0))
            y0, y1 = float(r.get("y0", 0)), float(r.get("y1", 0))
            bounds = RectZone(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            cx = float(r.get("x", (bounds.x0 + bounds.x1) / 2.0))
            cy = float(r.get("y", (bounds.y0 + bounds.y1) / 2.0))

            overlap_area = sum(bounds.intersection_area(ng) for ng in no_go_areas)
            overlap_ratio = min(1.0, overlap_area / bounds.area) if bounds.area > 0 else 0.0
            center_in_no_go = any(ng.contains(cx, cy) for ng in no_go_areas)
            excluded = overlap_ratio >= no_go_exclude_ratio or (center_in_no_go and overlap_ratio >= 0.45)

            rooms[rid] = RoomInfo(
                room_id=rid,
                name=str(r.get("name", f"Room {rid}")),
                bounds=bounds,
                center=WorldPose(cx, cy),
                order=int(r.get("order", rid)),
                floor_material=str(r.get("floor_material", "")),
                excluded_by_no_go=excluded,
                no_go_overlap_ratio=overlap_ratio,
            )

        charger = parse_point(attributes.get("charger_position"))
        vacuum = parse_point(attributes.get("vacuum_position"))

        virtual_walls: List[Tuple[WorldPose, WorldPose]] = []
        for wall in attributes.get("virtual_walls") or []:
            if isinstance(wall, dict) and all(k in wall for k in ("x0", "y0", "x1", "y1")):
                virtual_walls.append(
                    (
                        WorldPose(float(wall["x0"]), float(wall["y0"])),
                        WorldPose(float(wall["x1"]), float(wall["y1"])),
                    )
                )
            elif isinstance(wall, (list, tuple)) and len(wall) >= 4:
                virtual_walls.append(
                    (WorldPose(float(wall[0]), float(wall[1])), WorldPose(float(wall[2]), float(wall[3])))
                )

        apartment = cls(
            entity_id=entity_id,
            calibration=calibration,
            rooms=rooms,
            no_go_areas=no_go_areas,
            charger_position=charger,
            vacuum_position=vacuum,
            virtual_walls=virtual_walls,
            impassable_thresholds=list(attributes.get("impassable_thresholds") or []),
            base_map_png=base_map_png,
        )
        apartment.tag_anchors = apartment.default_tag_anchors()
        return apartment

    def default_tag_anchors(self) -> Dict[int, AprilTagAnchor]:
        """Generate default AprilTag IDs (ID 0 = Dock, ID N = Room N center)."""
        anchors: Dict[int, AprilTagAnchor] = {}
        if self.charger_position:
            dock_room = self.room_at(self.charger_position.x_mm, self.charger_position.y_mm)
            anchors[0] = AprilTagAnchor(
                tag_id=0,
                room_name=dock_room.name if dock_room else "Dock",
                pose=self.charger_position,
                description="Home / Goomba Dock reference tag",
            )
        for room in self.patrol_rooms():
            anchors[room.room_id] = AprilTagAnchor(
                tag_id=room.room_id,
                room_name=room.name,
                pose=room.center,
                description=f"Baseboard tag in {room.name}",
            )
        return anchors

    def patrol_rooms(self) -> List[RoomInfo]:
        """Return rooms eligible for PiCar-X patrol (excluding no-go rooms)."""
        enabled = [r for r in self.rooms.values() if r.patrol_enabled]
        return sorted(enabled, key=lambda r: (r.order, r.room_id))

    def room_by_name(self, name: str) -> Optional[RoomInfo]:
        target = name.strip().lower()
        for room in self.rooms.values():
            if room.name.lower() == target:
                return room
        # Substring fallback (e.g., "living" -> "Living Room")
        for room in self.rooms.values():
            if target and target in room.name.lower():
                return room
        return None

    def room_at(self, x_mm: float, y_mm: float, margin_mm: float = 150.0) -> Optional[RoomInfo]:
        """Identify which room contains world coordinate ``(x_mm, y_mm)``."""
        candidates = [r for r in self.rooms.values() if r.bounds.contains(x_mm, y_mm)]
        if not candidates:
            candidates = [r for r in self.rooms.values() if r.bounds.contains(x_mm, y_mm, margin_mm=margin_mm)]
        if not candidates:
            return None
        probe = WorldPose(x_mm, y_mm)
        return min(candidates, key=lambda r: r.center.distance_to(probe))

    def is_in_no_go(self, x_mm: float, y_mm: float, padding_mm: float = 150.0) -> bool:
        return any(ng.contains(x_mm, y_mm, margin_mm=padding_mm) for ng in self.no_go_areas)

    def vacuum_room(self) -> Optional[RoomInfo]:
        if not self.vacuum_position:
            return None
        return self.room_at(self.vacuum_position.x_mm, self.vacuum_position.y_mm)

    def build_adjacency_graph(self, doorway_gap_mm: float = 750.0) -> Dict[str, List[str]]:
        """Infer room-to-room connectivity from bounding-box proximity."""
        active = self.patrol_rooms()
        graph: Dict[str, List[str]] = {r.name: [] for r in active}
        for i, r1 in enumerate(active):
            b1 = r1.bounds.expanded(doorway_gap_mm / 2.0)
            for r2 in active[i + 1:]:
                b2 = r2.bounds.expanded(doorway_gap_mm / 2.0)
                if b1.intersection_area(b2) > 0:
                    graph[r1.name].append(r2.name)
                    graph[r2.name].append(r1.name)
        return graph

    def plan_patrol_order(
        self,
        start_room: Optional[str] = None,
        avoid_vacuum_room: bool = True,
    ) -> List[RoomInfo]:
        """Order patrol rooms greedily by nearest neighbor, optionally skipping Goomba's active room."""
        candidates = self.patrol_rooms()
        if avoid_vacuum_room:
            vac_room = self.vacuum_room()
            # Only skip Goomba if it's away from the charger
            if vac_room and self.vacuum_position and self.charger_position:
                if self.vacuum_position.distance_to(self.charger_position) > 600.0:
                    candidates = [r for r in candidates if r.room_id != vac_room.room_id]

        if not candidates:
            return []

        remaining = list(candidates)
        current: Optional[RoomInfo] = None
        if start_room:
            found = self.room_by_name(start_room)
            if found and found in remaining:
                current = found
                remaining.remove(found)
        if current is None:
            # Start near charger room if available
            if self.charger_position:
                dock_room = self.room_at(self.charger_position.x_mm, self.charger_position.y_mm)
                if dock_room and dock_room in remaining:
                    current = dock_room
                    remaining.remove(dock_room)
        if current is None:
            current = remaining.pop(0)

        route = [current]
        while remaining:
            nxt = min(remaining, key=lambda r: current.center.distance_to(r.center))
            route.append(nxt)
            remaining.remove(nxt)
            current = nxt
        return route

    def render_overlay_png(
        self,
        car_pose: Optional[WorldPose] = None,
        car_room: Optional[str] = None,
        sightings: Optional[Sequence[Dict[str, Any]]] = None,
        canvas_size: Tuple[int, int] = (900, 900),
    ) -> bytes:
        """Render an annotated Patrol Map PNG (overlaid on Goomba's PNG if available)."""
        if Image is None or ImageDraw is None:
            raise RuntimeError("Pillow is required to render the patrol map overlay")

        if self.base_map_png:
            img = Image.open(io.BytesIO(self.base_map_png)).convert("RGBA")
        else:
            w, h = canvas_size
            if self.calibration and self.rooms:
                xs = [
                    self.calibration.world_to_pixel(x, y)[0]
                    for r in self.rooms.values()
                    for x in (r.bounds.x0, r.bounds.x1)
                    for y in (r.bounds.y0, r.bounds.y1)
                ]
                ys = [
                    self.calibration.world_to_pixel(x, y)[1]
                    for r in self.rooms.values()
                    for x in (r.bounds.x0, r.bounds.x1)
                    for y in (r.bounds.y0, r.bounds.y1)
                ]
                w = max(w, int(max(xs) + 80))
                h = max(h, int(max(ys) + 80))
            img = Image.new("RGBA", (w, h), (22, 26, 34, 255))

        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        def to_px(x_mm: float, y_mm: float) -> Tuple[float, float]:
            if self.calibration:
                return self.calibration.world_to_pixel(x_mm, y_mm)
            # Fallback auto-fit if no calibration exists
            all_x = [v for r in self.rooms.values() for v in (r.bounds.x0, r.bounds.x1)] or [-5000, 5000]
            all_y = [v for r in self.rooms.values() for v in (r.bounds.y0, r.bounds.y1)] or [-5000, 5000]
            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
            span = max(max_x - min_x, max_y - min_y, 1.0)
            margin = 60.0
            scale = (min(img.size) - 2 * margin) / span
            return (
                margin + (x_mm - min_x) * scale,
                img.size[1] - margin - (y_mm - min_y) * scale,
            )

        # Draw no-go areas (semi-transparent red)
        for ng in self.no_go_areas:
            p0 = to_px(ng.x0, ng.y1)
            p1 = to_px(ng.x1, ng.y0)
            box = (min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))
            draw.rectangle(box, fill=(220, 53, 69, 65), outline=(220, 53, 69, 200), width=2)

        # Draw rooms
        for room in self.rooms.values():
            p0 = to_px(room.bounds.x0, room.bounds.y1)
            p1 = to_px(room.bounds.x1, room.bounds.y0)
            box = (min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1]))
            is_current = car_room and room.name.lower() == car_room.lower()
            if room.excluded_by_no_go:
                outline = (150, 80, 80, 160)
                fill = (80, 40, 40, 25)
            elif is_current:
                outline = (0, 220, 150, 255)
                fill = (0, 220, 150, 45)
            else:
                outline = (80, 175, 255, 190)
                fill = (80, 175, 255, 28)
            draw.rectangle(box, fill=fill, outline=outline, width=3 if is_current else 2)
            cx, cy = to_px(room.center.x_mm, room.center.y_mm)
            label = f"{room.name}" + (" [SKIP]" if room.excluded_by_no_go else f" (#{room.room_id})")
            draw.text((cx - 35, cy - 8), label, fill=(245, 248, 255, 240))

        # Draw charger anchor
        if self.charger_position:
            cx, cy = to_px(self.charger_position.x_mm, self.charger_position.y_mm)
            draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=(255, 193, 7, 230), outline=(0, 0, 0, 255), width=2)
            draw.text((cx + 12, cy + 6), "Goomba Dock", fill=(255, 220, 100, 255))

        # Draw PiCar-X position
        if car_pose:
            px, py = to_px(car_pose.x_mm, car_pose.y_mm)
            draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(0, 230, 118, 255), outline=(255, 255, 255, 255), width=2)
            draw.text((px + 12, py - 16), "PiCar-X", fill=(0, 255, 160, 255))
        elif car_room:
            room = self.room_by_name(car_room)
            if room:
                px, py = to_px(room.center.x_mm, room.center.y_mm)
                draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(0, 230, 118, 255), outline=(255, 255, 255, 255), width=2)

        # Draw sightings pins
        for idx, s in enumerate(sightings or []):
            room_name = s.get("room")
            label = s.get("identity") or s.get("label") or "object"
            pose = parse_point(s.get("pose"))
            if pose:
                sx, sy = to_px(pose.x_mm, pose.y_mm)
            elif room_name and (rm := self.room_by_name(room_name)):
                sx, sy = to_px(rm.center.x_mm, rm.center.y_mm)
                sy += 16 + (idx % 4) * 14
            else:
                continue
            draw.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), fill=(255, 87, 34, 240), outline=(255, 255, 255, 255), width=1)
            draw.text((sx + 9, sy - 6), str(label), fill=(255, 180, 140, 255))

        composed = Image.alpha_composite(img, overlay).convert("RGB")
        buf = io.BytesIO()
        composed.save(buf, format="PNG")
        return buf.getvalue()

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "mm_per_pixel": round(self.calibration.mm_per_pixel, 2) if self.calibration else None,
            "charger_position": self.charger_position.to_dict() if self.charger_position else None,
            "patrol_rooms": [r.to_dict() for r in self.patrol_rooms()],
            "excluded_rooms": [r.to_dict() for r in self.rooms.values() if not r.patrol_enabled],
            "adjacency": self.build_adjacency_graph(),
            "tag_anchors": {str(k): v.to_dict() for k, v in self.tag_anchors.items()},
        }


class DreameMapClient:
    """Fetches Dreame map attributes and PNG image from Home Assistant REST API."""

    def __init__(self, ha_url: str, ha_token: str, entity_id: str = "camera.goomba_map", timeout_s: float = 10.0):
        self.ha_url = ha_url.rstrip("/")
        self.ha_token = ha_token
        self.entity_id = entity_id
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.ha_token}",
            "Content-Type": "application/json",
        }

    def fetch_state(self) -> Dict[str, Any]:
        url = f"{self.ha_url}/api/states/{self.entity_id}"
        req = urllib.request.Request(url, headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_map_png(self) -> bytes:
        url = f"{self.ha_url}/api/camera_proxy/{self.entity_id}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.ha_token}"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return resp.read()

    def sync(self, cache_dir: Optional[Path] = None, fetch_image: bool = True) -> ApartmentMap:
        state = self.fetch_state()
        attrs = state.get("attributes") or {}
        png_bytes: Optional[bytes] = None
        if fetch_image:
            try:
                png_bytes = self.fetch_map_png()
            except (urllib.error.URLError, TimeoutError):
                png_bytes = None

        apartment = ApartmentMap.from_ha_attributes(
            attrs,
            entity_id=self.entity_id,
            base_map_png=png_bytes,
        )

        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "dreame_map_attributes.json").write_text(
                json.dumps(attrs, indent=2, default=str), encoding="utf-8"
            )
            (cache_dir / "apartment_summary.json").write_text(
                json.dumps(apartment.to_summary_dict(), indent=2), encoding="utf-8"
            )
            if png_bytes:
                (cache_dir / "goomba_base_map.png").write_bytes(png_bytes)

        return apartment


def load_apartment_map_from_file(json_path: Path, png_path: Optional[Path] = None) -> ApartmentMap:
    """Load an ApartmentMap from a saved HA attributes JSON file (for offline/sim mode)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    attrs = data.get("attributes", data)
    png_bytes = png_path.read_bytes() if (png_path and png_path.is_file()) else None
    return ApartmentMap.from_ha_attributes(
        attrs,
        entity_id=data.get("entity_id", "camera.goomba_map"),
        base_map_png=png_bytes,
    )
