"""
Unit Tests for CARLA 0.9.16 Full Autonomous Navigation (A*) & ADAS Pipeline.
Verifies:
  1. 24-bit Depth Buffer Decoding
  2. PID Longitudinal & Hybrid Pure-Pursuit / Front-Axle Stanley Lateral Control
  3. Behavioral State Machine (FSM) Safety & Goal Transitions
  4. A* Route Navigator Curvature Speed Profiling, 90-deg Turn Detection & Goal Arrival
"""

import unittest
import numpy as np
from src.controller import VehicleMotionController
from src.navigator import GlobalRouteNavigator, RouteNode
from src.perception import PerceptionPipeline, decode_carla_depth
from src.planner import ADASBehavioralPlanner


class TestADASPipeline(unittest.TestCase):
    def setUp(self):
        self.config = {
            "adas_planner": {
                "target_cruise_speed_kmh": 42.0,
                "acc_follow_distance_m": 36.0,
                "min_safe_distance_m": 8.5,
                "time_headway_s": 1.6,
                "critical_ttc_s": 2.0,
                "aeb_trigger_distance_m": 10.5,
                "traffic_light_stop_dist_m": 30.0,
            },
            "controllers": {
                "longitudinal_pid": {"kp": 0.92, "ki": 0.14, "kd": 0.16},
                "lateral_stanley": {
                    "k_cte": 1.25,
                    "k_soft": 1.8,
                    "max_steer": 0.80,
                    "wheelbase_m": 2.875,
                    "max_wheel_angle_deg": 70.0,
                    "pure_pursuit_weight": 0.58,
                },
            },
        }
        self.perception = PerceptionPipeline(1280, 720, 90.0)
        self.planner = ADASBehavioralPlanner(self.config)
        self.controller = VehicleMotionController(self.config)

    def test_depth_decoding_formula(self):
        zero_bgra = np.zeros((4, 4, 4), dtype=np.uint8)
        max_bgra = np.full((4, 4, 4), 255, dtype=np.uint8)
        self.assertAlmostEqual(float(decode_carla_depth(zero_bgra)[0, 0]), 0.0, places=3)
        self.assertAlmostEqual(float(decode_carla_depth(max_bgra)[0, 0]), 1000.0, places=2)

    def test_planner_aeb_and_acc_transitions(self):
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        depth = np.full((720, 1280), 22.0, dtype=np.float32)

        # 1. Lead car at 22m -> ACC_FOLLOWING
        p_acc = self.perception.process_frame(
            timestamp=1.0,
            rgb_img=rgb,
            depth_m=depth,
            raw_detections=[{"id": 1, "label": "vehicle", "bbox": (580, 360, 700, 460)}],
        )
        d_acc = self.planner.plan(p_acc, ego_speed_kmh=40.0)
        self.assertEqual(d_acc.state, "ACC_FOLLOWING")
        self.assertFalse(d_acc.emergency_brake)

        # 2. Lead car suddenly at 8.5m -> AEB_EMERGENCY
        depth_close = np.full((720, 1280), 8.5, dtype=np.float32)
        p_aeb = self.perception.process_frame(
            timestamp=1.5,
            rgb_img=rgb,
            depth_m=depth_close,
            raw_detections=[{"id": 1, "label": "vehicle", "bbox": (540, 340, 740, 500)}],
        )
        d_aeb = self.planner.plan(p_aeb, ego_speed_kmh=38.0)
        self.assertEqual(d_aeb.state, "AEB_EMERGENCY")
        self.assertTrue(d_aeb.emergency_brake)

    def test_controller_stanley_and_pure_pursuit_directions(self):
        # Positive CTE (vehicle drifted right of center) -> negative (left) steer
        cmd = self.controller.compute_control(
            target_speed_kmh=42.0,
            current_speed_kmh=25.0,
            cross_track_error_m=0.8,
            heading_error_rad=0.0,
            dt=0.05,
            emergency_brake=False,
        )
        self.assertGreater(cmd.throttle, 0.0)
        self.assertEqual(cmd.brake, 0.0)
        self.assertLess(cmd.steer, 0.0)

        # Lookahead target to the right (+alpha > 0) -> positive (right) steer
        self.controller.lateral.reset()
        cmd_right = self.controller.compute_control(
            target_speed_kmh=20.0,
            current_speed_kmh=20.0,
            cross_track_error_m=0.0,
            heading_error_rad=0.0,
            dt=0.05,
            lookahead_alpha_rad=0.35,
            lookahead_dist_m=4.0,
        )
        self.assertGreater(cmd_right.steer, 0.0)
        self.assertGreater(cmd_right.wheel_angle_deg, 0.0)

    def test_navigator_90deg_turn_speed_profile_and_goal_arrival(self):
        # Build an L-shaped 90-degree right-turn route: 30m along +X, quarter-circle R=10m, 30m along +Y
        nodes = []
        for x in np.linspace(0.0, 30.0, 31):
            nodes.append(RouteNode(x=float(x), y=0.0, z=0.0, yaw_rad=0.0, option="LANEFOLLOW"))
        for th in np.linspace(0.05, np.pi / 2.0, 16):
            rx = 30.0 + 10.0 * np.sin(th)
            ry = 10.0 * (1.0 - np.cos(th))
            nodes.append(RouteNode(x=float(rx), y=float(ry), z=0.0, yaw_rad=float(th), option="RIGHT"))
        for y in np.linspace(11.0, 40.0, 30):
            nodes.append(RouteNode(x=40.0, y=float(y), z=0.0, yaw_rad=float(np.pi / 2.0), option="LANEFOLLOW"))

        nav = GlobalRouteNavigator(nodes, cruise_speed_kmh=42.0, min_turn_speed_kmh=17.5, goal_tolerance_m=3.5)

        # Approaching the 90-degree turn (at x=22m, 8m before corner): speed must drop well below 42 km/h
        st_turn = nav.update(ego_x=22.0, ego_y=0.0, ego_z=0.0, ego_yaw_rad=0.0, ego_speed_mps=10.0)
        self.assertEqual(st_turn.next_maneuver, "TURN RIGHT")
        self.assertLess(st_turn.recommended_speed_kmh, 30.0)
        self.assertFalse(st_turn.goal_reached)

        # Advance monotonically to the Goal at (40, 40)
        for nd in nodes[22:]:
            st_end = nav.update(ego_x=nd.x, ego_y=nd.y, ego_z=0.0, ego_yaw_rad=nd.yaw_rad, ego_speed_mps=2.0)
        self.assertTrue(st_end.goal_reached)
        self.assertEqual(st_end.recommended_speed_kmh, 0.0)

        # Verify Planner emits GOAL_REACHED state
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        depth = np.full((720, 1280), 60.0, dtype=np.float32)
        p_clear = self.perception.process_frame(2.0, rgb, depth, [])
        dec = self.planner.plan(p_clear, ego_speed_kmh=0.5, nav_status=st_end)
        self.assertEqual(dec.state, "GOAL_REACHED")
        self.assertEqual(dec.target_speed_kmh, 0.0)


if __name__ == "__main__":
    unittest.main()
