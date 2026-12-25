"""Unit tests for Dreame X60 Ultra map parsing, calibration, no-go filtering, and overlay."""

from pathlib import Path
import unittest

from picarx_patrol.dreame_map import (
    ApartmentMap,
    MapCalibration,
    WorldPose,
    load_apartment_map_from_file,
    parse_point,
)

SAMPLE_MAP = Path(__file__).resolve().parent.parent / "config" / "goomba_map_sample.json"


class TestDreameMap(unittest.TestCase):
    def setUp(self) -> None:
        self.apt = load_apartment_map_from_file(SAMPLE_MAP)

    def test_calibration_roundtrip(self) -> None:
        self.assertIsNotNone(self.apt.calibration)
        cal = self.apt.calibration
        assert cal is not None
        self.assertAlmostEqual(cal.mm_per_pixel, 12.5, places=3)
        px, py = cal.world_to_pixel(0.0, 0.0)
        self.assertAlmostEqual(px, 662.0, places=3)
        self.assertAlmostEqual(py, 509.0, places=3)
        wx, wy = cal.pixel_to_world(742.0, 429.0)
        self.assertAlmostEqual(wx, 1000.0, places=3)
        self.assertAlmostEqual(wy, 1000.0, places=3)

    def test_parse_point_string(self) -> None:
        pt = parse_point("(492, 486, a = 179)")
        self.assertEqual(pt, WorldPose(492.0, 486.0, 179.0))

    def test_no_go_excludes_balcony_and_bathroom(self) -> None:
        active_names = {r.name for r in self.apt.patrol_rooms()}
        self.assertEqual(
            active_names,
            {"Living Room", "Hallway", "Kitchen", "Master Bedroom", "Secondary Bedroom"},
        )
        self.assertTrue(self.apt.rooms[1].excluded_by_no_go)  # Balcony
        self.assertTrue(self.apt.rooms[7].excluded_by_no_go)  # Bathroom

    def test_dock_is_in_living_room_and_route_avoids_active_vacuum(self) -> None:
        assert self.apt.charger_position is not None
        dock_room = self.apt.room_at(self.apt.charger_position.x_mm, self.apt.charger_position.y_mm)
        self.assertIsNotNone(dock_room)
        assert dock_room is not None
        self.assertEqual(dock_room.name, "Living Room")

        # Move Goomba off-dock into Kitchen -> Kitchen should be skipped during patrol planning
        self.apt.vacuum_position = WorldPose(-5525.0, -1975.0, 0.0)
        route_names = [r.name for r in self.apt.plan_patrol_order(avoid_vacuum_room=True)]
        self.assertNotIn("Kitchen", route_names)
        self.assertEqual(route_names[0], "Living Room")

    def test_adjacency_graph_connects_hallway(self) -> None:
        graph = self.apt.build_adjacency_graph()
        self.assertIn("Living Room", graph["Hallway"])
        self.assertIn("Kitchen", graph["Hallway"])
        self.assertIn("Master Bedroom", graph["Hallway"])

    def test_render_overlay_png(self) -> None:
        png = self.apt.render_overlay_png(
            car_pose=self.apt.charger_position,
            car_room="Living Room",
            sightings=[{"room": "Kitchen", "label": "cat"}],
        )
        # PNG magic header
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(png), 500)


if __name__ == "__main__":
    unittest.main()
