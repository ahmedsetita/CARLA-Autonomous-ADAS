"""
A* Global Route Planner & Local Trajectory Navigator for CARLA 0.9.16.

Features:
  1. Plans optimal start-to-goal urban routes on CARLA's OpenDRIVE road graph using A*
     (`GlobalRoutePlanner`), including automatic NumPy >= 1.24 compatibility patching.
  2. Tracks monotonic progress along the route polyline so intersection crossings never
     snap to perpendicular lanes.
  3. Computes Front-Axle Cross-Track Error (CTE), Heading Error, and Speed-Adaptive
     Pure-Pursuit Lookahead targets for zero-curb-invasion cornering.
  4. Computes 20m forward curvature preview to smoothly slow down before 90-degree turns.
  5. Emits 3D world-space corridor ribbons (left/center/right) for exact pinhole camera
     projection onto the live HUD, plus 2D route coordinates for the Navigation Mini-Map.
"""

from dataclasses import dataclass
import os
import sys
from typing import List, Optional, Tuple
import numpy as np


def _ensure_carla_agents_importable() -> None:
    """Patch removed NumPy 1.20 aliases used by Ubuntu networkx and locate CARLA PythonAPI."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for alias, builtin_type in [
            ("int", int),
            ("float", float),
            ("bool", bool),
            ("object", object),
        ]:
            if alias not in np.__dict__:
                setattr(np, alias, builtin_type)

    candidate_paths = [
        os.environ.get("CARLA_PYTHONAPI_PATH", ""),
        "/home/ahmed/projects/carla_autonomous/CARLA_0.9.16/PythonAPI/carla",
        "/opt/carla-simulator/PythonAPI/carla",
    ]
    for p in candidate_paths:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle in radians to [-pi, +pi]."""
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class RouteNode:
    """Single discretized waypoint along the planned A* global route."""
    x: float
    y: float
    z: float
    yaw_rad: float
    s_m: float = 0.0
    curvature: float = 0.0
    option: str = "LANEFOLLOW"
    road_id: int = 0
    lane_id: int = 0


@dataclass
class NavigationStatus:
    """Real-time localization & guidance metrics along the active A* route."""
    closest_idx: int
    s_ego_m: float
    total_dist_m: float
    remaining_dist_m: float
    progress_pct: float
    goal_reached: bool
    front_cte_m: float
    center_cte_m: float
    heading_error_rad: float
    lookahead_dist_m: float
    lookahead_alpha_rad: float
    lookahead_xyz: Tuple[float, float, float]
    curvature_radius_m: float
    max_preview_curvature: float
    recommended_speed_kmh: float
    next_maneuver: str               # 'TURN LEFT', 'TURN RIGHT', 'GO STRAIGHT', 'FOLLOW LANE', 'GOAL REACHED'
    dist_to_maneuver_m: float
    local_corridor_3d: Tuple[np.ndarray, np.ndarray, np.ndarray]  # (center_xyz, left_xyz, right_xyz)
    route_xy: np.ndarray             # (N, 2) world XY coordinates for Mini-Map
    ego_xy: Tuple[float, float]


class GlobalRouteNavigator:
    """
    A* Global Route Planner & Monotonic Local Trajectory Tracker.
    """

    def __init__(
        self,
        nodes: List[RouteNode],
        cruise_speed_kmh: float = 42.0,
        min_turn_speed_kmh: float = 17.5,
        max_lat_accel_mps2: float = 2.35,
        front_axle_offset_m: float = 1.45,
        goal_tolerance_m: float = 3.2,
        corridor_half_width_m: float = 1.55,
    ):
        if len(nodes) < 2:
            raise ValueError("GlobalRouteNavigator requires at least 2 route nodes.")

        self.nodes: List[RouteNode] = nodes
        self.cruise_speed_kmh = float(cruise_speed_kmh)
        self.min_turn_speed_kmh = float(min_turn_speed_kmh)
        self.max_lat_accel_mps2 = float(max_lat_accel_mps2)
        self.front_axle_offset_m = float(front_axle_offset_m)
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.corridor_half_width_m = float(corridor_half_width_m)

        self._populate_arc_length_and_curvature()
        self.total_dist_m = float(self.nodes[-1].s_m)
        self.route_xy = np.array([[n.x, n.y] for n in self.nodes], dtype=np.float32)
        self._current_idx = 0
        self._initialized = False

    @classmethod
    def from_carla_map(
        cls,
        carla_map,
        start_location,
        goal_location,
        sampling_resolution_m: float = 1.0,
        **kwargs,
    ) -> "GlobalRouteNavigator":
        """Trace an optimal A* route across a live CARLA OpenDRIVE map."""
        _ensure_carla_agents_importable()
        from agents.navigation.global_route_planner import GlobalRoutePlanner

        grp = GlobalRoutePlanner(carla_map, sampling_resolution_m)
        raw_route = grp.trace_route(start_location, goal_location)
        if not raw_route or len(raw_route) < 2:
            raise RuntimeError("GlobalRoutePlanner failed to find a valid route between start and goal.")

        nodes: List[RouteNode] = []
        for wp, road_opt in raw_route:
            tf = wp.transform
            loc = tf.location
            yaw_rad = float(np.deg2rad(tf.rotation.yaw))
            # Skip near-duplicate consecutive waypoints (< 0.15m apart)
            if nodes:
                prev = nodes[-1]
                if np.hypot(loc.x - prev.x, loc.y - prev.y) < 0.15:
                    continue
            opt_name = road_opt.name if hasattr(road_opt, "name") else str(road_opt)
            nodes.append(
                RouteNode(
                    x=float(loc.x),
                    y=float(loc.y),
                    z=float(loc.z),
                    yaw_rad=yaw_rad,
                    option=opt_name,
                    road_id=int(getattr(wp, "road_id", 0)),
                    lane_id=int(getattr(wp, "lane_id", 0)),
                )
            )

        return cls(nodes=nodes, **kwargs)

    def _populate_arc_length_and_curvature(self) -> None:
        """Compute cumulative arc-length s_m, clean tangent headings, and smoothed curvature."""
        n = len(self.nodes)
        s = 0.0
        self.nodes[0].s_m = 0.0
        for i in range(1, n):
            dx = self.nodes[i].x - self.nodes[i - 1].x
            dy = self.nodes[i].y - self.nodes[i - 1].y
            s += float(np.hypot(dx, dy))
            self.nodes[i].s_m = s

        # Recompute smooth geometric path tangent yaw from finite differences where spacing permits
        for i in range(n):
            i0 = max(0, i - 1)
            i1 = min(n - 1, i + 1)
            dx = self.nodes[i1].x - self.nodes[i0].x
            dy = self.nodes[i1].y - self.nodes[i0].y
            if np.hypot(dx, dy) > 0.2:
                self.nodes[i].yaw_rad = float(np.arctan2(dy, dx))

        raw_curv = np.zeros(n, dtype=np.float64)
        for i in range(n):
            i0 = max(0, i - 2)
            i1 = min(n - 1, i + 2)
            ds = max(0.5, self.nodes[i1].s_m - self.nodes[i0].s_m)
            dpsi = abs(wrap_angle(self.nodes[i1].yaw_rad - self.nodes[i0].yaw_rad))
            raw_curv[i] = dpsi / ds

        # 5-point smoothing kernel
        kernel = np.ones(5, dtype=np.float64) / 5.0
        smooth_curv = np.convolve(raw_curv, kernel, mode="same")
        for i in range(n):
            self.nodes[i].curvature = float(smooth_curv[i])

    def reset(self) -> None:
        self._current_idx = 0
        self._initialized = False

    def min_distance_to_upcoming_route(
        self,
        actor_x: float,
        actor_y: float,
        max_ahead_m: float = 50.0,
    ) -> Tuple[float, float]:
        """
        Project an obstacle `(actor_x, actor_y)` onto the upcoming planned route tube.

        Returns:
            `(arc_dist_ahead_m, lateral_offset_from_route_m)`
            If behind ego or beyond `max_ahead_m`, returns `(inf, inf)`.
        """
        n = len(self.nodes)
        ego_s = self.nodes[self._current_idx].s_m
        best_lat = float("inf")
        best_ds = float("inf")

        for idx in range(self._current_idx, n):
            node = self.nodes[idx]
            ds = node.s_m - ego_s
            if ds > max_ahead_m:
                break
            dist = float(np.hypot(actor_x - node.x, actor_y - node.y))
            if dist < abs(best_lat):
                # Signed lateral offset relative to route node right vector (-sin(yaw), cos(yaw))
                rx = -np.sin(node.yaw_rad)
                ry = np.cos(node.yaw_rad)
                lat = (actor_x - node.x) * rx + (actor_y - node.y) * ry
                lon = (actor_x - node.x) * np.cos(node.yaw_rad) + (actor_y - node.y) * np.sin(node.yaw_rad)
                best_lat = float(lat)
                best_ds = float(ds + lon)

        if best_ds < -1.0 or best_ds > max_ahead_m:
            return float("inf"), float("inf")
        return max(0.1, best_ds), best_lat

    def update(
        self,
        ego_x: float,
        ego_y: float,
        ego_z: float,
        ego_yaw_rad: float,
        ego_speed_mps: float,
    ) -> NavigationStatus:
        """Update ego progress along the A* route and compute lateral/longitudinal guidance."""
        n = len(self.nodes)

        # 1. Monotonic sliding-window search around previous closest route node
        if not self._initialized:
            dists = np.hypot(self.route_xy[:, 0] - ego_x, self.route_xy[:, 1] - ego_y)
            self._current_idx = int(np.argmin(dists))
            self._initialized = True
        else:
            lo = max(0, self._current_idx - 2)
            hi = min(n, self._current_idx + 28)
            sub = self.route_xy[lo:hi]
            dists = np.hypot(sub[:, 0] - ego_x, sub[:, 1] - ego_y)
            best_local = lo + int(np.argmin(dists))
            # Prefer monotonic forward progress unless vehicle backed up slightly
            self._current_idx = max(self._current_idx, best_local)

        ref = self.nodes[self._current_idx]
        s_ego = ref.s_m
        remaining_m = max(0.0, self.total_dist_m - s_ego)
        goal_node = self.nodes[-1]
        direct_goal_dist = float(np.hypot(goal_node.x - ego_x, goal_node.y - ego_y))
        goal_reached = (remaining_m <= self.goal_tolerance_m) or (
            self._current_idx >= n - 6 and direct_goal_dist <= self.goal_tolerance_m + 0.8
        )
        progress_pct = float(np.clip(100.0 * s_ego / max(1.0, self.total_dist_m), 0.0, 100.0))
        if goal_reached:
            progress_pct = 100.0

        # 2. Signed Cross-Track Error at vehicle center and front axle
        # CARLA left-handed coordinate frame: fwd = (cos(yaw), sin(yaw)), right = (-sin(yaw), cos(yaw))
        ref_rx = -float(np.sin(ref.yaw_rad))
        ref_ry = float(np.cos(ref.yaw_rad))
        center_cte_m = float((ego_x - ref.x) * ref_rx + (ego_y - ref.y) * ref_ry)

        fx = ego_x + self.front_axle_offset_m * float(np.cos(ego_yaw_rad))
        fy = ego_y + self.front_axle_offset_m * float(np.sin(ego_yaw_rad))
        # Find nearest node to front axle in [idx, idx + 8]
        f_hi = min(n, self._current_idx + 8)
        f_sub = self.route_xy[self._current_idx:f_hi]
        f_idx = self._current_idx + int(np.argmin(np.hypot(f_sub[:, 0] - fx, f_sub[:, 1] - fy)))
        f_ref = self.nodes[f_idx]
        f_rx = -float(np.sin(f_ref.yaw_rad))
        f_ry = float(np.cos(f_ref.yaw_rad))
        front_cte_m = float((fx - f_ref.x) * f_rx + (fy - f_ref.y) * f_ry)
        heading_error_rad = wrap_angle(ego_yaw_rad - f_ref.yaw_rad)

        # 3. Speed-adaptive Pure-Pursuit lookahead point along route arc
        # Tighter lookahead inside sharp turns prevents cutting inner curbs!
        preview_curv = self._max_curvature_in_window(s_ego - 1.5, s_ego + 21.0)
        base_ld = 2.7 + 0.28 * max(0.0, ego_speed_mps)
        if preview_curv > 0.045:
            # 90-degree urban turn: shorten lookahead to 3.2-4.2m so car tracks exact turn arc
            lookahead_m = float(np.clip(base_ld * 0.78, 3.1, 4.4))
        else:
            lookahead_m = float(np.clip(base_ld, 3.2, 7.5))

        ld_node = self._node_at_arc(s_ego + lookahead_m)
        actual_ld = max(1.5, float(np.hypot(ld_node.x - ego_x, ld_node.y - ego_y)))
        bearing = float(np.arctan2(ld_node.y - ego_y, ld_node.x - ego_x))
        lookahead_alpha_rad = wrap_angle(bearing - ego_yaw_rad)

        # 4. Curvature-limited safe cornering speed + smooth goal arrival deceleration
        if preview_curv > 0.018:
            v_curve_mps = float(np.sqrt(self.max_lat_accel_mps2 / max(preview_curv, 1e-4)))
            rec_speed_kmh = float(np.clip(v_curve_mps * 3.6, self.min_turn_speed_kmh, self.cruise_speed_kmh))
        else:
            rec_speed_kmh = self.cruise_speed_kmh

        # Smooth deceleration profile into the final Goal stop
        if goal_reached:
            rec_speed_kmh = 0.0
        elif remaining_m < 24.0:
            comfort_goal_decel = 1.85  # m/s^2
            eff_rem = max(0.0, remaining_m - 1.2)
            v_goal_kmh = 3.6 * float(np.sqrt(2.0 * comfort_goal_decel * eff_rem))
            rec_speed_kmh = min(rec_speed_kmh, max(5.5 if remaining_m > self.goal_tolerance_m else 0.0, v_goal_kmh))

        # 5. Upcoming turn-by-turn maneuver prompt
        next_maneuver, dist_to_maneuver_m = self._detect_upcoming_maneuver(s_ego, remaining_m, goal_reached)

        # 6. Build 3D world-space driving corridor ribbon (0.5m .. 30m ahead)
        corridor_3d = self._build_3d_corridor(max_ahead_m=30.0)

        curv_radius = float(min(999.0, 1.0 / max(abs(f_ref.curvature), 1e-3)))

        return NavigationStatus(
            closest_idx=self._current_idx,
            s_ego_m=float(s_ego),
            total_dist_m=self.total_dist_m,
            remaining_dist_m=float(remaining_m),
            progress_pct=progress_pct,
            goal_reached=goal_reached,
            front_cte_m=front_cte_m,
            center_cte_m=center_cte_m,
            heading_error_rad=heading_error_rad,
            lookahead_dist_m=actual_ld,
            lookahead_alpha_rad=lookahead_alpha_rad,
            lookahead_xyz=(ld_node.x, ld_node.y, ld_node.z),
            curvature_radius_m=curv_radius,
            max_preview_curvature=preview_curv,
            recommended_speed_kmh=rec_speed_kmh,
            next_maneuver=next_maneuver,
            dist_to_maneuver_m=dist_to_maneuver_m,
            local_corridor_3d=corridor_3d,
            route_xy=self.route_xy,
            ego_xy=(float(ego_x), float(ego_y)),
        )

    def _max_curvature_in_window(self, s_min: float, s_max: float) -> float:
        max_k = 0.0
        start_i = max(0, self._current_idx - 3)
        for i in range(start_i, len(self.nodes)):
            nd = self.nodes[i]
            if nd.s_m < s_min:
                continue
            if nd.s_m > s_max:
                break
            if nd.curvature > max_k:
                max_k = nd.curvature
        return float(max_k)

    def _node_at_arc(self, target_s: float) -> RouteNode:
        for i in range(self._current_idx, len(self.nodes)):
            if self.nodes[i].s_m >= target_s:
                return self.nodes[i]
        return self.nodes[-1]

    def _detect_upcoming_maneuver(
        self,
        s_ego: float,
        remaining_m: float,
        goal_reached: bool,
    ) -> Tuple[str, float]:
        if goal_reached:
            return "GOAL REACHED", 0.0

        for i in range(self._current_idx, len(self.nodes)):
            nd = self.nodes[i]
            ds = nd.s_m - s_ego
            if ds > 45.0:
                break
            if nd.option == "LEFT":
                return "TURN LEFT", max(0.0, ds)
            if nd.option == "RIGHT":
                return "TURN RIGHT", max(0.0, ds)
            if nd.option == "STRAIGHT" and ds < 22.0:
                return "CROSS JUNCTION", max(0.0, ds)

        if remaining_m <= 35.0:
            return "APPROACHING GOAL", remaining_m
        return "FOLLOW ROUTE", remaining_m

    def _build_3d_corridor(self, max_ahead_m: float = 30.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (center_xyz, left_xyz, right_xyz) arrays in CARLA 3D world space."""
        s0 = self.nodes[self._current_idx].s_m
        centers = []
        lefts = []
        rights = []
        hw = self.corridor_half_width_m

        for i in range(self._current_idx, len(self.nodes)):
            nd = self.nodes[i]
            ds = nd.s_m - s0
            if ds < 1.5:
                continue
            if ds > max_ahead_m:
                break
            rx = -float(np.sin(nd.yaw_rad))
            ry = float(np.cos(nd.yaw_rad))
            z_ground = nd.z + 0.06
            centers.append([nd.x, nd.y, z_ground])
            lefts.append([nd.x - hw * rx, nd.y - hw * ry, z_ground])
            rights.append([nd.x + hw * rx, nd.y + hw * ry, z_ground])

        if len(centers) < 2:
            nd = self.nodes[-1]
            pts = np.array([[nd.x, nd.y, nd.z + 0.06]], dtype=np.float32)
            return pts, pts, pts

        return (
            np.array(centers, dtype=np.float32),
            np.array(lefts, dtype=np.float32),
            np.array(rights, dtype=np.float32),
        )
