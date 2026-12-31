"""
CARLA 0.9.16 Full Autonomous Navigation & ADAS Environment Wrapper.

Provides two execution backends sharing a unified step interface:
  1. `CarlaLiveEnvironment`      - Connects to a running CARLA 0.9.16 server over TCP:2000,
                                   plans an A* global route from Start to Goal on Town10HD,
                                   draws the 3D route & Goal Beacon inside the CARLA world,
                                   spawns realistic urban traffic, attaches synchronized RGB +
                                   24-bit Depth + Chase + Collision sensors, and verifies
                                   4-corner sidewalk clearance at 20 Hz.
  2. `CarlaClosedLoopScenarioSim`- Offline closed-loop kinematic & sensor simulator for fast
                                   headless CI / unit verification when CARLA is not running.
"""

import glob
import os
import queue
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.controller import ControlCommand
from src.navigator import GlobalRouteNavigator, NavigationStatus, RouteNode, wrap_angle
from src.perception import decode_carla_depth


ROUTE_PRESETS_TOWN10 = {
    # (start_spawn_idx, goal_spawn_idx, description)
    "downtown_double_right": (
        34,
        60,
        "211m Downtown Loop: Boulevard -> 90° Right -> Signalized Junction -> 90° Right -> Goal",
    ),
    "downtown_double_left": (
        130,
        8,
        "203m Urban Avenue: Signalized Crossing -> 90° Left -> 90° Left -> Goal",
    ),
    "harbor_avenue_left": (
        72,
        56,
        "200m Harbor Corridor: Straight Boulevard -> 90° Left -> 90° Left -> Goal",
    ),
    "central_right_turn": (
        84,
        70,
        "204m Central Plaza: Long Straight -> 90° Right Turn -> Goal",
    ),
}


class CarlaLiveEnvironment:
    """
    Manages a live CARLA 0.9.16 Full Autonomous Navigation & ADAS session:
      - Synchronous world stepping at 20 Hz
      - A* Global Route Planning (Start -> Goal) with 3D in-world route & Goal visualization
      - Ego Tesla Model 3 + Lead Vehicle + TrafficManager urban NPC traffic
      - Frame-synchronized Front RGB + 24-bit Metric Depth + 3rd-Person Chase cameras
      - Exact 4x4 camera matrix 3D-to-2D projection for curved route ribbons & 3D actor boxes
      - Hardware Collision Sensor + 4-Corner OpenDRIVE Sidewalk Invasion Verifier
    """

    def __init__(
        self,
        config: Dict,
        start_idx: Optional[int] = None,
        goal_idx: Optional[int] = None,
        route_preset: Optional[str] = None,
    ):
        import carla

        self.carla = carla
        self.config = config
        c_cfg = config.get("carla", {})
        s_cfg = config.get("sensors", {})
        nav_cfg = config.get("navigation", {})
        p_cfg = config.get("adas_planner", {})

        self.host = c_cfg.get("host", "127.0.0.1")
        self.port = int(c_cfg.get("port", 2000))
        self.dt = float(c_cfg.get("fixed_delta_seconds", 0.05))
        self.width = int(s_cfg.get("camera_width", 1280))
        self.height = int(s_cfg.get("camera_height", 720))
        self.fov = float(s_cfg.get("camera_fov", 90.0))
        self.focal = (self.width / 2.0) / float(np.tan(np.deg2rad(self.fov / 2.0)))

        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(float(c_cfg.get("timeout", 20.0)))
        self.world = self.client.get_world()
        self.map = self.world.get_map()

        # Resolve Start & Goal spawn indices
        preset_name = route_preset or nav_cfg.get("route_preset", "downtown_double_right")
        default_s, default_g, self.route_description = ROUTE_PRESETS_TOWN10.get(
            preset_name, ROUTE_PRESETS_TOWN10["downtown_double_right"]
        )
        self.start_spawn_idx = int(start_idx if start_idx is not None else nav_cfg.get("start_spawn_idx", default_s))
        self.goal_spawn_idx = int(goal_idx if goal_idx is not None else nav_cfg.get("goal_spawn_idx", default_g))
        self.auto_green_wait_s = float(nav_cfg.get("max_red_light_wait_s", 4.5))
        self.enable_chase_cam = bool(s_cfg.get("enable_chase_pip", True))

        self.actors: List = []
        self.ego_vehicle = None
        self.lead_vehicle = None
        self.rgb_queue: "queue.Queue" = queue.Queue()
        self.depth_queue: "queue.Queue" = queue.Queue()
        self.chase_queue: "queue.Queue" = queue.Queue()
        self.sim_time = 0.0

        # Safety verification counters
        self.collision_count = 0
        self.collision_events: List[str] = []
        self.sidewalk_invasion_count = 0
        self._on_sidewalk_prev = False
        self._red_wait_timer_s = 0.0

        # Smoothed spectator state
        self._spec_x: Optional[float] = None
        self._spec_y: Optional[float] = None
        self._spec_z: Optional[float] = None
        self._spec_yaw_rad: Optional[float] = None

        self.navigator: Optional[GlobalRouteNavigator] = None
        self._route_stop_lines: List[Tuple[float, object]] = []

        self._cleanup_stale_demo_actors()
        self._setup_world_route_and_actors(c_cfg, s_cfg, nav_cfg, p_cfg)

    def _cleanup_stale_demo_actors(self) -> None:
        """Destroy any leftover ego/demo vehicles and sensors from interrupted previous runs."""
        for s in self.world.get_actors().filter("sensor.*"):
            try:
                if hasattr(s, "stop"):
                    s.stop()
                s.destroy()
            except Exception:
                pass
        stale_roles = {"hero", "adas_ego", "adas_lead", "adas_npc"}
        for actor in self.world.get_actors().filter("vehicle.*"):
            if actor.attributes.get("role_name", "") in stale_roles:
                try:
                    actor.destroy()
                except Exception:
                    pass

    def _setup_world_route_and_actors(
        self,
        c_cfg: Dict,
        s_cfg: Dict,
        nav_cfg: Dict,
        p_cfg: Dict,
    ) -> None:
        carla = self.carla

        # 1. Synchronous physics & crisp realistic daylight weather
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.dt
        self.world.apply_settings(settings)

        tm = self.client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(3.5)

        weather = carla.WeatherParameters.ClearNoon
        weather.sun_altitude_angle = 48.0
        weather.sun_azimuth_angle = 215.0
        weather.cloudiness = 12.0
        weather.wetness = 8.0
        self.world.set_weather(weather)

        spawn_points = self.map.get_spawn_points()
        n_sp = len(spawn_points)
        s_idx = self.start_spawn_idx % n_sp
        g_idx = self.goal_spawn_idx % n_sp
        if s_idx == g_idx:
            g_idx = (s_idx + 26) % n_sp

        start_tf = spawn_points[s_idx]
        goal_tf = spawn_points[g_idx]

        # 2. Plan A* Global Route from Start to Goal
        self.navigator = GlobalRouteNavigator.from_carla_map(
            carla_map=self.map,
            start_location=start_tf.location,
            goal_location=goal_tf.location,
            sampling_resolution_m=1.0,
            cruise_speed_kmh=float(p_cfg.get("target_cruise_speed_kmh", 42.0)),
            min_turn_speed_kmh=float(nav_cfg.get("min_turn_speed_kmh", 17.5)),
            max_lat_accel_mps2=float(nav_cfg.get("max_lat_accel_mps2", 2.35)),
            goal_tolerance_m=float(nav_cfg.get("goal_tolerance_m", 3.5)),
        )

        # 3. Index traffic light stop lines intersecting our planned route
        self._index_route_traffic_lights()

        # 4. Draw 3D Route Corridor & Goal Beacon inside CARLA 3D Viewport
        self._draw_3d_route_in_world(lifetime_s=240.0)

        # 5. Spawn Ego Tesla Model 3
        bp_lib = self.world.get_blueprint_library()
        ego_bp = bp_lib.find(c_cfg.get("ego_vehicle_bp", "vehicle.tesla.model3"))
        ego_bp.set_attribute("role_name", "adas_ego")
        if ego_bp.has_attribute("color"):
            ego_bp.set_attribute("color", "18,35,68")  # Metallic Midnight Blue

        ego_spawn = carla.Transform(
            carla.Location(x=start_tf.location.x, y=start_tf.location.y, z=start_tf.location.z + 0.15),
            start_tf.rotation,
        )
        self.ego_vehicle = self.world.try_spawn_actor(ego_bp, ego_spawn)
        if self.ego_vehicle is None:
            raise RuntimeError(f"Spawn point {s_idx} is occupied. Try a different --start-idx.")
        self.actors.append(self.ego_vehicle)

        # 6. Spawn Lead Vehicle ~25m ahead on the route (if clear of immediate sharp turn)
        if bool(nav_cfg.get("spawn_lead_vehicle", True)) and self.navigator.total_dist_m > 75.0:
            lead_node = self.navigator._node_at_arc(26.0)
            if lead_node.curvature < 0.03:
                lead_bp = bp_lib.find("vehicle.audi.etron")
                lead_bp.set_attribute("role_name", "adas_lead")
                if lead_bp.has_attribute("color"):
                    lead_bp.set_attribute("color", "225,228,232")  # Pearl White for high contrast
                lead_tf = carla.Transform(
                    carla.Location(x=lead_node.x, y=lead_node.y, z=lead_node.z + 0.25),
                    carla.Rotation(yaw=float(np.rad2deg(lead_node.yaw_rad))),
                )
                self.lead_vehicle = self.world.try_spawn_actor(lead_bp, lead_tf)
                if self.lead_vehicle is not None:
                    self.lead_vehicle.set_autopilot(True, tm.get_port())
                    # Drive slightly slower (~25% slower than limit) so Ego demonstrates ACC following!
                    tm.vehicle_percentage_speed_difference(self.lead_vehicle, 25.0)
                    tm.auto_lane_change(self.lead_vehicle, False)
                    self.actors.append(self.lead_vehicle)

        # 7. Spawn well-spaced ambient urban traffic away from immediate start/goal
        npc_count = int(nav_cfg.get("num_background_vehicles", 10))
        npc_models = [
            "vehicle.lincoln.mkz_2020",
            "vehicle.mercedes.coupe_2020",
            "vehicle.nissan.patrol_2021",
            "vehicle.dodge.charger_2020",
            "vehicle.mini.cooper_s_2021",
        ]
        spawned_npcs = 0
        goal_node = self.navigator.nodes[-1]
        for idx, sp in enumerate(spawn_points):
            if spawned_npcs >= npc_count:
                break
            if idx in (s_idx, g_idx):
                continue
            d_start = sp.location.distance(start_tf.location)
            d_goal = float(np.hypot(sp.location.x - goal_node.x, sp.location.y - goal_node.y))
            # Keep start zone & goal zone clean so random spawns never block the finish beacon
            if d_start < 38.0 or d_goal < 22.0:
                continue
            # Also skip spawns sitting directly on our route within the first 55m
            arc_d, lat_d = self.navigator.min_distance_to_upcoming_route(sp.location.x, sp.location.y, 55.0)
            if arc_d < 55.0 and abs(lat_d) < 3.5:
                continue

            bp = bp_lib.find(npc_models[spawned_npcs % len(npc_models)])
            bp.set_attribute("role_name", "adas_npc")
            npc = self.world.try_spawn_actor(bp, sp)
            if npc is not None:
                npc.set_autopilot(True, tm.get_port())
                tm.vehicle_percentage_speed_difference(npc, 15.0)
                self.actors.append(npc)
                spawned_npcs += 1

        # 8. Attach Front RGB + Co-Located 24-bit Depth Camera
        cam_loc = s_cfg.get("camera_location", [1.5, 0.0, 1.75])
        cam_tf = carla.Transform(carla.Location(x=cam_loc[0], y=cam_loc[1], z=cam_loc[2]))

        rgb_bp = bp_lib.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(self.width))
        rgb_bp.set_attribute("image_size_y", str(self.height))
        rgb_bp.set_attribute("fov", str(self.fov))
        self.rgb_cam = self.world.spawn_actor(rgb_bp, cam_tf, attach_to=self.ego_vehicle)
        self.rgb_cam.listen(self.rgb_queue.put)
        self.actors.append(self.rgb_cam)

        depth_bp = bp_lib.find("sensor.camera.depth")
        depth_bp.set_attribute("image_size_x", str(self.width))
        depth_bp.set_attribute("image_size_y", str(self.height))
        depth_bp.set_attribute("fov", str(self.fov))
        self.depth_cam = self.world.spawn_actor(depth_bp, cam_tf, attach_to=self.ego_vehicle)
        self.depth_cam.listen(self.depth_queue.put)
        self.actors.append(self.depth_cam)

        # 9. Attach 3rd-Person Chase RGB Camera for live PiP overlay
        self.chase_cam = None
        if self.enable_chase_cam:
            chase_bp = bp_lib.find("sensor.camera.rgb")
            chase_bp.set_attribute("image_size_x", "360")
            chase_bp.set_attribute("image_size_y", "202")
            chase_bp.set_attribute("fov", "82.0")
            chase_tf = carla.Transform(
                carla.Location(x=-6.2, y=0.0, z=2.85),
                carla.Rotation(pitch=-13.0, yaw=0.0, roll=0.0),
            )
            self.chase_cam = self.world.spawn_actor(chase_bp, chase_tf, attach_to=self.ego_vehicle)
            self.chase_cam.listen(self.chase_queue.put)
            self.actors.append(self.chase_cam)

        # 10. Attach Hardware Collision Sensor
        col_bp = bp_lib.find("sensor.other.collision")
        self.col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.ego_vehicle)
        self.col_sensor.listen(self._on_collision)
        self.actors.append(self.col_sensor)

        # Warm up 3 ticks so vehicle settles on suspension & camera exposure stabilizes
        for _ in range(3):
            w_frame = self.world.tick()
            self._drain_queue_to_frame(self.rgb_queue, w_frame)
            self._drain_queue_to_frame(self.depth_queue, w_frame)
            if self.chase_cam is not None:
                self._drain_queue_to_frame(self.chase_queue, w_frame)

        # Reset collision count after initial spawn settle
        self.collision_count = 0
        self.collision_events.clear()

    def _on_collision(self, event) -> None:
        other_type = getattr(event.other_actor, "type_id", "unknown")
        self.collision_count += 1
        self.collision_events.append(f"t={self.sim_time:.1f}s: {other_type}")

    @staticmethod
    def _drain_queue_to_frame(q: "queue.Queue", target_frame: int, timeout: float = 8.0):
        """Retrieve the sensor packet matching `target_frame`, discarding any older packets."""
        latest = q.get(timeout=timeout)
        while getattr(latest, "frame", target_frame) < target_frame:
            try:
                latest = q.get(timeout=timeout)
            except queue.Empty:
                break
        return latest

    def _index_route_traffic_lights(self) -> None:
        """Match CARLA traffic light stop-line waypoints against our planned A* route nodes."""
        self._route_stop_lines.clear()
        if self.navigator is None:
            return

        all_tls = self.world.get_actors().filter("traffic.traffic_light*")
        matched_tl_ids = set()

        for node in self.navigator.nodes:
            for tl in all_tls:
                if tl.id in matched_tl_ids:
                    continue
                if not hasattr(tl, "get_stop_waypoints"):
                    continue
                for swp in tl.get_stop_waypoints():
                    sloc = swp.transform.location
                    dist = float(np.hypot(node.x - sloc.x, node.y - sloc.y))
                    if dist < 2.5:
                        swp_yaw = float(np.deg2rad(swp.transform.rotation.yaw))
                        if np.cos(node.yaw_rad - swp_yaw) > 0.72:
                            self._route_stop_lines.append((node.s_m, tl))
                            matched_tl_ids.add(tl.id)
                            break

        self._route_stop_lines.sort(key=lambda pair: pair[0])

    def _draw_3d_route_in_world(self, lifetime_s: float = 240.0) -> None:
        """Render glowing 3D path ribbons and a Goal Beacon directly in CARLA's 3D viewport."""
        if self.navigator is None:
            return
        carla = self.carla
        dbg = self.world.debug
        nodes = self.navigator.nodes

        cyan = carla.Color(r=0, g=215, b=255, a=200)
        emerald = carla.Color(r=20, g=245, b=95, a=240)
        gold = carla.Color(r=255, g=200, b=30, a=240)

        for i in range(0, len(nodes) - 2, 2):
            n0 = nodes[i]
            n1 = nodes[min(i + 2, len(nodes) - 1)]
            p0 = carla.Location(x=n0.x, y=n0.y, z=n0.z + 0.14)
            p1 = carla.Location(x=n1.x, y=n1.y, z=n1.z + 0.14)
            col = gold if n0.option in ("LEFT", "RIGHT") else cyan
            dbg.draw_line(p0, p1, thickness=0.14, color=col, life_time=lifetime_s)

        # Draw 3D Goal Beacon Pillar & Banner at destination
        g = nodes[-1]
        g_base = carla.Location(x=g.x, y=g.y, z=g.z + 0.15)
        g_top = carla.Location(x=g.x, y=g.y, z=g.z + 4.2)
        dbg.draw_line(g_base, g_top, thickness=0.28, color=emerald, life_time=lifetime_s)
        dbg.draw_point(g_top, size=0.35, color=emerald, life_time=lifetime_s)
        dbg.draw_string(
            carla.Location(x=g.x, y=g.y, z=g.z + 4.6),
            "★ GOAL DESTINATION ★",
            draw_shadow=True,
            color=emerald,
            life_time=lifetime_s,
        )

    def _update_smooth_spectator(self, ego_tf) -> None:
        """Follow the ego Tesla with an exponentially damped 3rd-person cinematic spectator."""
        carla = self.carla
        ego_yaw = float(np.deg2rad(ego_tf.rotation.yaw))

        if self._spec_yaw_rad is None:
            self._spec_yaw_rad = ego_yaw
        else:
            dyaw = wrap_angle(ego_yaw - self._spec_yaw_rad)
            self._spec_yaw_rad = wrap_angle(self._spec_yaw_rad + 0.14 * dyaw)

        back_x = ego_tf.location.x - 7.2 * float(np.cos(self._spec_yaw_rad))
        back_y = ego_tf.location.y - 7.2 * float(np.sin(self._spec_yaw_rad))
        back_z = ego_tf.location.z + 3.35

        if self._spec_x is None:
            self._spec_x, self._spec_y, self._spec_z = back_x, back_y, back_z
        else:
            alpha = 0.24
            self._spec_x += alpha * (back_x - self._spec_x)
            self._spec_y += alpha * (back_y - self._spec_y)
            self._spec_z += alpha * (back_z - self._spec_z)

        spectator = self.world.get_spectator()
        spectator.set_transform(
            carla.Transform(
                carla.Location(x=self._spec_x, y=self._spec_y, z=self._spec_z),
                carla.Rotation(pitch=-14.0, yaw=float(np.rad2deg(self._spec_yaw_rad)), roll=0.0),
            )
        )

    def _check_4corner_sidewalk_clearance(self, ego_tf) -> None:
        """Verify all 4 vehicle footprint corners stay off OpenDRIVE sidewalks."""
        carla = self.carla
        loc = ego_tf.location
        yaw = float(np.deg2rad(ego_tf.rotation.yaw))
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        rx, ry = -s, c

        # Slightly inset from outer mirror tips (Tesla half-length 2.10m, half-track 0.88m)
        on_sidewalk = False
        for lon in (2.05, -2.05):
            for lat in (-0.86, 0.86):
                wx = loc.x + lon * c + lat * rx
                wy = loc.y + lon * s + lat * ry
                wp = self.map.get_waypoint(
                    carla.Location(x=wx, y=wy, z=loc.z),
                    project_to_road=False,
                    lane_type=carla.LaneType.Any,
                )
                if wp is not None and wp.lane_type == carla.LaneType.Sidewalk:
                    on_sidewalk = True
                    break
            if on_sidewalk:
                break

        if on_sidewalk and not self._on_sidewalk_prev:
            self.sidewalk_invasion_count += 1
        self._on_sidewalk_prev = on_sidewalk

    def _project_world_pts_to_image(
        self,
        pts_xyz: np.ndarray,
        world_to_cam: np.ndarray,
        min_depth_m: float = 1.2,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project (N, 3) CARLA world points into (M, 2) pixel coordinates using the exact
        4x4 camera extrinsic matrix and pinhole intrinsics.

        Returns:
            `(uv_int32, valid_mask)`
        """
        if pts_xyz.size == 0:
            return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=bool)

        ones = np.ones((pts_xyz.shape[0], 1), dtype=np.float64)
        pts_h = np.hstack([pts_xyz.astype(np.float64), ones])  # (N, 4)
        cam_pts = (world_to_cam @ pts_h.T).T                   # (N, 4): [x_fwd, y_right, z_up, 1]

        x_fwd = cam_pts[:, 0]
        y_right = cam_pts[:, 1]
        z_up = cam_pts[:, 2]

        valid = x_fwd > min_depth_m
        safe_x = np.where(valid, x_fwd, 1.0)
        u = (self.width / 2.0) + self.focal * (y_right / safe_x)
        v = (self.height / 2.0) - self.focal * (z_up / safe_x)

        uv = np.column_stack([np.round(u), np.round(v)]).astype(np.int32)
        return uv, valid

    def _project_corridor_3d(
        self,
        corridor_3d: Tuple[np.ndarray, np.ndarray, np.ndarray],
        world_to_cam: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Project 3D A* route center, left, and right ribbons onto the front RGB camera."""
        c_xyz, l_xyz, r_xyz = corridor_3d
        c_uv, c_ok = self._project_world_pts_to_image(c_xyz, world_to_cam, min_depth_m=1.6)
        l_uv, l_ok = self._project_world_pts_to_image(l_xyz, world_to_cam, min_depth_m=1.6)
        r_uv, r_ok = self._project_world_pts_to_image(r_xyz, world_to_cam, min_depth_m=1.6)

        joint_ok = c_ok & l_ok & r_ok
        if np.count_nonzero(joint_ok) < 2:
            return None

        c_pts = c_uv[joint_ok]
        l_pts = l_uv[joint_ok]
        r_pts = r_uv[joint_ok]

        # Clamp points mildly around viewport so OpenCV fillPoly renders cleanly
        for arr in (c_pts, l_pts, r_pts):
            arr[:, 0] = np.clip(arr[:, 0], -200, self.width + 200)
            arr[:, 1] = np.clip(arr[:, 1], int(self.height * 0.42), self.height + 80)

        return c_pts, l_pts, r_pts

    def _extract_actor_boxes(
        self,
        ego_tf,
        world_to_cam: np.ndarray,
    ) -> List[Dict]:
        """
        Project nearby 3D vehicles & pedestrians onto 2D RGB camera coordinates AND test
        whether they occupy our active curved A* route corridor.
        """
        detections: List[Dict] = []
        ego_loc = ego_tf.location

        candidates = []
        for v in self.world.get_actors().filter("vehicle.*"):
            if v.id != self.ego_vehicle.id:
                candidates.append((v, "vehicle"))
        for w in self.world.get_actors().filter("walker.pedestrian.*"):
            candidates.append((w, "pedestrian"))

        for actor, label in candidates:
            loc = actor.get_location()
            euclid_d = ego_loc.distance(loc)
            if euclid_d > 62.0:
                continue

            # Check position relative to our upcoming A* route corridor
            arc_d, route_lat = (
                self.navigator.min_distance_to_upcoming_route(loc.x, loc.y, max_ahead_m=48.0)
                if self.navigator is not None
                else (float("inf"), float("inf"))
            )
            # Subtract ego front overhang (2.4m) + target rear overhang (~2.1m) for bumper clearance
            overhang_m = 4.3 if label == "vehicle" else 2.8
            bumper_route_d = max(0.6, arc_d - overhang_m) if np.isfinite(arc_d) else float("inf")
            corridor_half_w = 1.80 if label == "vehicle" else 2.15
            in_corridor = bool(np.isfinite(arc_d) and arc_d > 1.2 and abs(route_lat) < corridor_half_w)

            # Project 8 3D bounding-box corners into image
            bb = actor.bounding_box
            atf = actor.get_transform()
            ext = bb.extent
            bc = bb.location
            corners_local = [
                (bc.x + sx * ext.x, bc.y + sy * ext.y, bc.z + sz * ext.z)
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
            corners_world = []
            carla = self.carla
            for lx, ly, lz in corners_local:
                wp_loc = atf.transform(carla.Location(x=lx, y=ly, z=lz))
                corners_world.append([wp_loc.x, wp_loc.y, wp_loc.z])

            # Project actor center first to reject cars already beside/behind our side doors
            center_h = np.array([loc.x, loc.y, loc.z + 0.7, 1.0], dtype=np.float64)
            center_cam = world_to_cam @ center_h
            center_in_front = bool(center_cam[0] > 2.2)

            uv, valid = self._project_world_pts_to_image(
                np.array(corners_world, dtype=np.float32),
                world_to_cam,
                min_depth_m=1.2,
            )

            visible_in_fov = False
            x1 = y1 = x2 = y2 = 0
            if center_in_front and np.count_nonzero(valid) >= 6:
                uv_v = uv[valid]
                x1 = int(np.clip(np.min(uv_v[:, 0]), 0, self.width - 1))
                y1 = int(np.clip(np.min(uv_v[:, 1]), 0, self.height - 1))
                x2 = int(np.clip(np.max(uv_v[:, 0]), 0, self.width - 1))
                y2 = int(np.clip(np.max(uv_v[:, 1]), 0, self.height - 1))
                if (x2 - x1) >= 18 and (y2 - y1) >= 16:
                    visible_in_fov = True

            # Include if visible in front camera OR inside upcoming curved route corridor (blind corner guard!)
            if not visible_in_fov and not (in_corridor and bumper_route_d < 34.0):
                continue

            if not visible_in_fov:
                # Off-FOV around a 90-degree turn: place edge indicator bbox so planner still tracks safely
                edge_x = self.width - 90 if route_lat >= 0 else 20
                x1, y1, x2, y2 = edge_x, 340, edge_x + 70, 410

            det_dict = {
                "id": actor.id,
                "label": label,
                "confidence": 0.97,
                "bbox": (x1, y1, x2, y2),
                "in_route_corridor": in_corridor,
            }
            if np.isfinite(bumper_route_d):
                det_dict["route_dist_m"] = bumper_route_d
                det_dict["route_lat_m"] = route_lat
            detections.append(det_dict)

        return detections

    def _query_route_traffic_light(
        self,
        s_ego_m: float,
        ego_speed_kmh: float,
    ) -> Tuple[str, float]:
        """
        Check upcoming signalized stop lines along the A* route (up to 36m ahead).
        Also falls back to `ego_vehicle.get_traffic_light()` if inside a trigger box.
        """
        carla = self.carla
        front_bumper_s = s_ego_m + 2.35

        for stop_s, tl in self._route_stop_lines:
            dist_to_line = stop_s - front_bumper_s
            # Once front bumper has already passed >1.0m beyond stop line, do not stop mid-junction
            if dist_to_line < -1.0:
                continue
            if dist_to_line > 36.0:
                break

            st = tl.get_state()
            if st == carla.TrafficLightState.Red:
                if ego_speed_kmh < 1.2 and dist_to_line < 24.0:
                    self._red_wait_timer_s += self.dt
                    if self.auto_green_wait_s > 0.0 and self._red_wait_timer_s >= self.auto_green_wait_s:
                        tl.set_state(carla.TrafficLightState.Green)
                        self._red_wait_timer_s = 0.0
                        return "GREEN", max(0.5, dist_to_line)
                return "RED", max(0.5, dist_to_line)
            if st == carla.TrafficLightState.Yellow:
                # Only brake for yellow if we have enough stopping distance (>7m), else clear junction safely
                if dist_to_line > 7.0 or ego_speed_kmh < 12.0:
                    return "YELLOW", max(0.5, dist_to_line)
                return "GREEN", max(0.5, dist_to_line)
            self._red_wait_timer_s = 0.0
            return "GREEN", max(0.5, dist_to_line)

        self._red_wait_timer_s = 0.0
        return "GREEN", 90.0

    def step(self, control_cmd: Optional[ControlCommand] = None) -> Dict:
        """Apply control command, tick synchronous CARLA world, and return aligned sensor & nav state."""
        carla = self.carla
        if control_cmd is not None and self.ego_vehicle is not None:
            vc = carla.VehicleControl(
                throttle=float(control_cmd.throttle),
                brake=float(control_cmd.brake),
                steer=float(control_cmd.steer),
                hand_brake=False,
                manual_gear_shift=False,
            )
            self.ego_vehicle.apply_control(vc)

        w_frame = self.world.tick()
        self.sim_time += self.dt

        ego_tf = self.ego_vehicle.get_transform()
        self._update_smooth_spectator(ego_tf)
        self._check_4corner_sidewalk_clearance(ego_tf)

        rgb_data = self._drain_queue_to_frame(self.rgb_queue, w_frame)
        depth_data = self._drain_queue_to_frame(self.depth_queue, w_frame)
        chase_bgr = None
        if self.chase_cam is not None:
            chase_data = self._drain_queue_to_frame(self.chase_queue, w_frame)
            chase_bgra = np.frombuffer(chase_data.raw_data, dtype=np.uint8).reshape((202, 360, 4))
            chase_bgr = chase_bgra[:, :, :3].copy()

        rgb_bgra = np.frombuffer(rgb_data.raw_data, dtype=np.uint8).reshape((self.height, self.width, 4))
        rgb_bgr = rgb_bgra[:, :, :3].copy()

        depth_bgra = np.frombuffer(depth_data.raw_data, dtype=np.uint8).reshape((self.height, self.width, 4))
        depth_m = decode_carla_depth(depth_bgra)

        vel = self.ego_vehicle.get_velocity()
        ego_speed_mps = float(np.sqrt(vel.x**2 + vel.y**2 + vel.z**2))
        ego_speed_kmh = 3.6 * ego_speed_mps
        ego_yaw_rad = float(np.deg2rad(ego_tf.rotation.yaw))

        # Update A* Global Route Navigator
        nav_status = self.navigator.update(
            ego_x=float(ego_tf.location.x),
            ego_y=float(ego_tf.location.y),
            ego_z=float(ego_tf.location.z),
            ego_yaw_rad=ego_yaw_rad,
            ego_speed_mps=ego_speed_mps,
        )

        # Camera extrinsic matrix for exact 3D-to-2D projection
        world_to_cam = np.array(self.rgb_cam.get_transform().get_inverse_matrix(), dtype=np.float64)
        projected_corridor = self._project_corridor_3d(nav_status.local_corridor_3d, world_to_cam)

        # Project 3D Goal Beacon onto front camera if visible
        goal_node = self.navigator.nodes[-1]
        goal_uv, goal_ok = self._project_world_pts_to_image(
            np.array([[goal_node.x, goal_node.y, goal_node.z + 1.4]], dtype=np.float32),
            world_to_cam,
            min_depth_m=1.5,
        )
        goal_screen_pt = None
        if goal_ok[0] and 0 <= goal_uv[0, 0] < self.width and 0 <= goal_uv[0, 1] < self.height:
            goal_screen_pt = (int(goal_uv[0, 0]), int(goal_uv[0, 1]))

        detections = self._extract_actor_boxes(ego_tf, world_to_cam)
        tl_state, tl_dist_m = self._query_route_traffic_light(nav_status.s_ego_m, ego_speed_kmh)

        return {
            "timestamp": self.sim_time,
            "rgb_bgr": rgb_bgr,
            "depth_m": depth_m,
            "chase_bgr": chase_bgr,
            "ego_speed_kmh": ego_speed_kmh,
            "detections": detections,
            "traffic_light_state": tl_state,
            "traffic_light_dist_m": tl_dist_m,
            "gt_cte_m": float(nav_status.front_cte_m),
            "center_cte_m": float(nav_status.center_cte_m),
            "gt_heading_rad": float(nav_status.heading_error_rad),
            "curve_offset_px": 0.0,
            "projected_corridor": projected_corridor,
            "nav_status": nav_status,
            "goal_screen_pt": goal_screen_pt,
            "collision_count": self.collision_count,
            "sidewalk_invasion_count": self.sidewalk_invasion_count,
        }

    def close(self) -> None:
        import time

        sensors = [
            a for a in self.actors if a is not None and hasattr(a, "stop")
        ]
        vehicles = [
            a for a in self.actors if a is not None and not hasattr(a, "stop")
        ]

        # 1. Stop sensor callbacks while synchronous world is paused between ticks
        for s in sensors:
            try:
                s.stop()
            except Exception:
                pass
        time.sleep(0.10)

        # 2. Destroy sensors & vehicles while still in paused synchronous mode, then tick once
        carla = self.carla
        for s in sensors:
            try:
                s.destroy()
            except Exception:
                pass
        for v in vehicles:
            try:
                if v.id != getattr(self.ego_vehicle, "id", -1):
                    v.set_autopilot(False)
                v.destroy()
            except Exception:
                pass

        try:
            self.world.tick()
        except Exception:
            pass

        # 3. Restore asynchronous mode cleanly after UE4 render thread flushed destroyed actors
        try:
            tm = self.client.get_trafficmanager(8000)
            tm.set_synchronous_mode(False)
        except Exception:
            pass
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        except Exception:
            pass

        self.actors.clear()


class CarlaClosedLoopScenarioSim:
    """
    Offline Closed-Loop Scenario Simulator (fallback headless mode for fast unit/CI testing).
    """

    def __init__(self, config: Dict, duration_s: float = 20.0):
        c_cfg = config.get("carla", {})
        s_cfg = config.get("sensors", {})
        self.dt = float(c_cfg.get("fixed_delta_seconds", 0.05))
        self.width = int(s_cfg.get("camera_width", 1280))
        self.height = int(s_cfg.get("camera_height", 720))
        self.fov = float(s_cfg.get("camera_fov", 90.0))
        self.focal = (self.width / 2.0) / np.tan(np.deg2rad(self.fov / 2.0))

        self.total_steps = int(duration_s / self.dt)
        self.step_idx = 0
        self.sim_time = 0.0

        self.ego_s_m = 0.0
        self.ego_speed_mps = 6.5
        self.ego_cte_m = 0.42
        self.ego_heading_rad = -0.06

        self.lead_s_m = 36.0
        self.lead_speed_mps = 12.0
        self.collision_count = 0
        self.sidewalk_invasion_count = 0
        self.backdrop = self._load_carla_backdrop()

    def _load_carla_backdrop(self) -> np.ndarray:
        candidates = sorted(glob.glob("/home/ahmed/VisualOdometry/_out/*.png"))
        if candidates and os.path.exists(candidates[0]):
            raw = cv2.imread(candidates[0])
            if raw is not None:
                return cv2.resize(raw, (self.width, self.height))

        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:390, :] = (210, 175, 145)
        img[390:, :] = (75, 78, 82)
        return img

    def step(self, control_cmd: Optional[ControlCommand] = None) -> Dict:
        if control_cmd is not None:
            net_accel_mps2 = (
                4.2 * control_cmd.throttle
                - 7.8 * control_cmd.brake
                - 0.015 * (self.ego_speed_mps ** 2)
                - 0.12
            )
            self.ego_speed_mps = float(np.clip(self.ego_speed_mps + net_accel_mps2 * self.dt, 0.0, 22.0))
            self.ego_s_m += self.ego_speed_mps * self.dt

            wheelbase_m = 2.87
            steer_rad = control_cmd.steer * np.deg2rad(32.0)
            road_curvature_rate = 0.012 * np.sin(0.45 * self.sim_time)
            self.ego_heading_rad += (
                (self.ego_speed_mps / wheelbase_m) * np.tan(steer_rad) - road_curvature_rate
            ) * self.dt
            self.ego_cte_m += self.ego_speed_mps * np.sin(self.ego_heading_rad) * self.dt

        t = self.sim_time
        tl_state = "GREEN"
        tl_dist_m = 85.0
        lead_active = True

        if t < 4.2:
            self.lead_speed_mps = 13.8
        elif t < 9.5:
            self.lead_speed_mps = 8.6
        elif t < 13.2:
            self.lead_speed_mps = max(0.0, self.lead_speed_mps - 6.5 * self.dt)
        elif t < 16.8:
            self.lead_speed_mps = 18.5
            tl_state = "RED"
            tl_dist_m = max(6.2, 26.0 - (t - 13.2) * 4.5)
        else:
            self.lead_speed_mps = 19.5
            tl_state = "GREEN"
            tl_dist_m = 75.0

        self.lead_s_m += self.lead_speed_mps * self.dt
        lead_dist_m = max(4.2, self.lead_s_m - self.ego_s_m)
        if lead_dist_m > 58.0:
            lead_active = False

        curve_px = float(32.0 * np.sin(0.45 * t))
        rgb_bgr, depth_m, detections = self._render_sensor_suite(
            lead_dist_m=lead_dist_m,
            lead_active=lead_active,
            curve_px=curve_px,
        )

        self.sim_time += self.dt
        self.step_idx += 1

        return {
            "timestamp": self.sim_time,
            "rgb_bgr": rgb_bgr,
            "depth_m": depth_m,
            "chase_bgr": None,
            "ego_speed_kmh": self.ego_speed_mps * 3.6,
            "detections": detections,
            "traffic_light_state": tl_state,
            "traffic_light_dist_m": tl_dist_m,
            "gt_cte_m": self.ego_cte_m,
            "center_cte_m": self.ego_cte_m,
            "gt_heading_rad": self.ego_heading_rad,
            "curve_offset_px": curve_px,
            "projected_corridor": None,
            "nav_status": None,
            "goal_screen_pt": None,
            "collision_count": 0,
            "sidewalk_invasion_count": 0,
        }

    def _render_sensor_suite(
        self,
        lead_dist_m: float,
        lead_active: bool,
        curve_px: float,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        rgb = self.backdrop.copy()
        h, w = self.height, self.width
        horizon_y = int(h * 0.54)

        depth_m = np.full((h, w), 95.0, dtype=np.float32)
        depth_m[:horizon_y, : int(w * 0.32)] = 35.0
        depth_m[:horizon_y, int(w * 0.68) :] = 35.0

        y_indices = np.arange(horizon_y, h, dtype=np.float32)
        road_depths = 1.8 * self.focal / np.maximum(6.0, y_indices - horizon_y + 12.0)
        depth_m[horizon_y:, :] = road_depths[:, None]

        asphalt_pts = np.array(
            [
                [int(w * 0.12), horizon_y],
                [int(w * 0.88), horizon_y],
                [w - 1, h - 1],
                [0, h - 1],
            ],
            dtype=np.int32,
        )
        road_layer = rgb.copy()
        cv2.fillPoly(road_layer, [asphalt_pts], (78, 80, 84))
        cv2.addWeighted(road_layer, 0.72, rgb, 0.28, 0, rgb)

        px_per_m_bot = (w * 0.54) / 3.7
        lat_shift_bot = -self.ego_cte_m * px_per_m_bot

        for d_m in np.arange(3.0, 55.0, 1.5):
            world_s = self.ego_s_m + d_m
            if int(world_s / 3.5) % 2 != 0:
                continue
            d_next = d_m + 1.4
            for lane_mult, col in [(-0.5, (230, 230, 230)), (0.5, (230, 230, 230)), (-1.5, (70, 200, 245))]:
                pts = []
                for dist in (d_m, d_next):
                    norm_y = np.clip(1.8 * self.focal / (dist * (h - horizon_y)), 0.02, 1.0)
                    py = int(horizon_y + norm_y * (h - horizon_y))
                    half_w = (w * 0.048) + (w * 0.222) * norm_y
                    cx = (w / 2.0) + lat_shift_bot * norm_y + curve_px * ((1.0 - norm_y) ** 2)
                    px = int(cx + lane_mult * 2.0 * half_w)
                    pts.append((px, py))
                cv2.line(rgb, pts[0], pts[1], col, max(1, int(4 * norm_y)), cv2.LINE_AA)

        detections: List[Dict] = []
        if lead_active and 3.5 <= lead_dist_m <= 58.0:
            norm_y = float(np.clip(11.5 / lead_dist_m, 0.08, 0.92))
            cy = int(horizon_y + norm_y * (h * 0.92 - horizon_y))
            cx = int(
                (w / 2.0)
                + (-self.ego_cte_m * px_per_m_bot * norm_y)
                + curve_px * ((1.0 - norm_y) ** 2)
            )
            car_w = int(np.clip(1.95 * self.focal / lead_dist_m, 34, 340))
            car_h = int(np.clip(1.52 * self.focal / lead_dist_m, 28, 260))

            x1 = int(np.clip(cx - car_w // 2, 10, w - 20))
            x2 = int(np.clip(cx + car_w // 2, x1 + 12, w - 10))
            y2 = int(np.clip(cy + car_h // 2, horizon_y + 10, h - 165))
            y1 = int(np.clip(y2 - car_h, 65, y2 - 12))

            cv2.rectangle(rgb, (x1 + 2, y2 - 4), (x2 - 2, y2 + 4), (25, 25, 28), -1)
            cv2.rectangle(rgb, (x1, y1 + int(0.32 * car_h)), (x2, y2), (58, 48, 42), -1)
            roof_pad = max(4, int(0.14 * car_w))
            cv2.rectangle(rgb, (x1 + roof_pad, y1), (x2 - roof_pad, y1 + int(0.36 * car_h)), (72, 62, 54), -1)
            depth_m[y1:y2, x1:x2] = float(lead_dist_m)

            detections.append(
                {
                    "id": 101,
                    "label": "vehicle",
                    "confidence": 0.97,
                    "bbox": (x1, y1, x2, y2),
                }
            )

        return rgb, depth_m, detections

    def close(self) -> None:
        pass
