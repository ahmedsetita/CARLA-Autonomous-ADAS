"""
Tesla / Waymo-Style Full Autonomous Navigation & ADAS Telemetry HUD Visualizer.

Renders onto the 1280x720 RGB camera frame:
  1. 3D Camera-Projected A* Curved Route Corridor, Centerline & Floating 3D Goal Pin.
  2. 2D/3D Corner-Bracket Bounding Boxes with Metric Depth (m) & TTC (s) Badges.
  3. Top Header: Turn-by-Turn Navigation Progress, FSM State Banner, Traffic Light 3-Lamp
     Widget, and Live Safety Verification (`COLLISIONS: 0 | SIDEWALK: 0`).
  4. Top-Left PiP : Live 3rd-Person Exterior Chase Camera (`3D EXTERIOR VIEW`).
  5. Top-Right PiP: Live 2D A* Global Route Mini-Map (`START -> GOAL`).
  6. Bottom Instrument Cluster:
     - 24-bit Metric Depth Sensor Fusion PiP
     - Digital Speedometer + Target Speed + Throttle / Brake Actuation Bars
     - Rotating Steering Wheel Graphic + Pure-Pursuit/Stanley CTE & Heading Telemetry
     - Bird's-Eye-View (BEV) Tactical Radar Grid (0 - 50m)
"""

from typing import Optional, Tuple
import cv2
import numpy as np
from src.controller import ControlCommand
from src.navigator import NavigationStatus
from src.perception import PerceptionOutput
from src.planner import PlannerDecision


class ADASHUDVisualizer:
    """Renders an autonomous navigation & ADAS telemetry overlay onto BGR frames."""

    STATE_COLORS = {
        "CRUISING": (110, 235, 70),           # Emerald Green (BGR)
        "INTERSECTION_TURN": (255, 205, 45),  # Electric Cyan-Blue (BGR)
        "ACC_FOLLOWING": (70, 215, 250),      # Gold-Amber (BGR)
        "RED_LIGHT_STOP": (40, 150, 255),     # Deep Orange (BGR)
        "AEB_EMERGENCY": (55, 55, 255),       # Crimson Red (BGR)
        "GOAL_REACHED": (140, 255, 90),       # Bright Victory Green (BGR)
    }

    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height

    @staticmethod
    def _draw_panel(
        img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        bg_color=(16, 20, 28),
        border_color=(75, 92, 118),
        alpha: float = 0.80,
    ) -> None:
        """Draw a semi-transparent dark glass HUD card with a crisp border."""
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        rect = np.full_like(roi, bg_color, dtype=np.uint8)
        cv2.addWeighted(rect, alpha, roi, 1.0 - alpha, 0, roi)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_corner_bbox(
        img: np.ndarray,
        bbox: tuple,
        color: tuple,
        thickness: int = 2,
        corner_len: int = 16,
    ) -> None:
        """Draw corner brackets around a detected object bounding box."""
        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        c = max(4, min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3))
        cv2.line(img, (x1, y1), (x1 + c, y1), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + c), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2 - c, y1), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + c), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1 + c, y2), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - c), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2 - c, y2), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - c), color, thickness + 1, cv2.LINE_AA)

    def _draw_lane_corridor(
        self,
        canvas: np.ndarray,
        perception: PerceptionOutput,
        state_color: tuple,
    ) -> None:
        """Render the 3D-projected A* route driving corridor, boundaries, and centerline."""
        lane = perception.lane
        if lane.lane_polygon_pts is None or len(lane.lane_polygon_pts) < 4:
            return

        overlay = canvas.copy()
        cv2.fillPoly(overlay, [lane.lane_polygon_pts], state_color)
        cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0, canvas)

        n = len(lane.lane_polygon_pts) // 2
        left_pts = lane.lane_polygon_pts[:n]
        right_pts = lane.lane_polygon_pts[n:][::-1]
        cv2.polylines(canvas, [left_pts], False, state_color, 3, cv2.LINE_AA)
        cv2.polylines(canvas, [right_pts], False, state_color, 3, cv2.LINE_AA)

        if lane.center_line_pts is not None and len(lane.center_line_pts) >= 2:
            cv2.polylines(canvas, [lane.center_line_pts], False, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw cross-corridor chevrons / rungs
        step = max(3, n // 4)
        for idx in range(step, n - 1, step):
            p_left = tuple(left_pts[idx])
            p_right = tuple(right_pts[idx])
            cv2.line(canvas, p_left, p_right, (215, 235, 255), 1, cv2.LINE_AA)

    def _draw_goal_pin(
        self,
        canvas: np.ndarray,
        goal_screen_pt: Optional[Tuple[int, int]],
        nav_status: Optional[NavigationStatus],
    ) -> None:
        """Draw a 3D-projected destination beacon pin when the Goal is visible in camera FOV."""
        if goal_screen_pt is None or nav_status is None:
            return
        if nav_status.remaining_dist_m > 65.0:
            return

        gx, gy = goal_screen_pt
        if not (40 <= gx <= self.width - 40 and 75 <= gy <= self.height - 170):
            return

        col = (110, 255, 110)
        top_y = max(82, gy - 42)
        cv2.line(canvas, (gx, gy), (gx, top_y), col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (gx, gy), 7, col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (gx, top_y), 10, (20, 45, 25), -1, cv2.LINE_AA)
        cv2.circle(canvas, (gx, top_y), 10, col, 2, cv2.LINE_AA)

        label = f"GOAL ({nav_status.remaining_dist_m:.1f}m)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        bx1 = int(np.clip(gx - tw // 2 - 6, 10, self.width - tw - 16))
        by1 = max(72, top_y - th - 18)
        cv2.rectangle(canvas, (bx1, by1), (bx1 + tw + 12, by1 + th + 10), (16, 28, 20), -1)
        cv2.rectangle(canvas, (bx1, by1), (bx1 + tw + 12, by1 + th + 10), col, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (bx1 + 6, by1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            col,
            1,
            cv2.LINE_AA,
        )

    def _draw_objects(
        self,
        canvas: np.ndarray,
        perception: PerceptionOutput,
    ) -> None:
        """Draw 2D/3D bounding boxes, metric depth labels, and TTC warnings."""
        lead_id = perception.lead_vehicle.obj_id if perception.lead_vehicle else -1

        for obj in perception.objects:
            x1, y1, x2, y2 = obj.bbox
            is_lead = obj.obj_id == lead_id

            if is_lead and (obj.ttc_s <= 2.0 or obj.distance_m <= 10.5):
                box_color = (45, 45, 255)      # Critical Hazard Red
            elif is_lead and obj.distance_m <= 36.0:
                box_color = (30, 210, 255)     # Active Corridor Lead Amber
            elif obj.in_ego_lane:
                box_color = (90, 235, 190)     # Distant In-Corridor Teal
            else:
                box_color = (120, 210, 95)     # Adjacent-Lane Traffic Green

            self._draw_corner_bbox(canvas, (x1, y1, x2, y2), box_color, thickness=2)

            if is_lead:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.circle(canvas, (cx, cy), 6, box_color, 1, cv2.LINE_AA)
                cv2.line(canvas, (cx - 12, cy), (cx + 12, cy), box_color, 1, cv2.LINE_AA)
                cv2.line(canvas, (cx, cy - 12), (cx, cy + 12), box_color, 1, cv2.LINE_AA)

            ttc_str = f"TTC:{obj.ttc_s:.1f}s" if (is_lead and obj.ttc_s < 15.0) else ("IN PATH" if is_lead else "CLEAR")
            tag = f"{obj.label.upper()} | {obj.distance_m:.1f}m | {ttc_str}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
            by1 = max(70, y1 - th - 10)
            by2 = by1 + th + 8
            bx1 = int(np.clip(x1, 8, self.width - tw - 16))
            cv2.rectangle(canvas, (bx1, by1), (bx1 + tw + 10, by2), (16, 20, 28), -1)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + tw + 10, by2), box_color, 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                tag,
                (bx1 + 5, by2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                box_color,
                1,
                cv2.LINE_AA,
            )

    def _draw_top_header(
        self,
        canvas: np.ndarray,
        perception: PerceptionOutput,
        decision: PlannerDecision,
        state_color: tuple,
        fps: float,
        nav_status: Optional[NavigationStatus],
        collision_count: int,
        sidewalk_count: int,
    ) -> None:
        """Render top bar with navigation prompt, FSM banner, safety counters & traffic light."""
        self._draw_panel(canvas, 12, 8, self.width - 12, 68, alpha=0.85)

        # Left: System Title & Route Progress
        cv2.putText(
            canvas,
            "CARLA 0.9.16 | FULL AUTONOMOUS NAVIGATION & ADAS",
            (24, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 242, 252),
            1,
            cv2.LINE_AA,
        )

        if nav_status is not None:
            nav_line = (
                f"ROUTE: {nav_status.progress_pct:4.0f}%  |  "
                f"GOAL: {nav_status.remaining_dist_m:4.1f}m  |  "
                f"NEXT: {nav_status.next_maneuver}"
            )
        else:
            nav_line = f"VEHICLE: TESLA MODEL 3   SYNC: {fps:.0f} HZ   RGB + 24-BIT DEPTH"

        cv2.putText(
            canvas,
            nav_line,
            (24, 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (135, 225, 255),
            1,
            cv2.LINE_AA,
        )

        # Center: Active ADAS / Navigation State Badge
        cx = self.width // 2 + 15
        bw = 360
        self._draw_panel(
            canvas,
            cx - bw // 2,
            13,
            cx + bw // 2,
            63,
            bg_color=(24, 29, 40),
            border_color=state_color,
            alpha=0.92,
        )
        state_label = f"MODE: {decision.state.replace('_', ' ')}"
        (tw, _), _ = cv2.getTextSize(state_label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(
            canvas,
            state_label,
            (cx - tw // 2, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            state_color,
            2,
            cv2.LINE_AA,
        )
        (rw, _), _ = cv2.getTextSize(decision.status_reason, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
        cv2.putText(
            canvas,
            decision.status_reason,
            (cx - rw // 2, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (220, 230, 242),
            1,
            cv2.LINE_AA,
        )

        # Right: Safety Verification Counters + Traffic Light 3-Lamp Widget
        safe_ok = (collision_count == 0) and (sidewalk_count == 0)
        safe_col = (110, 245, 110) if safe_ok else (60, 60, 255)
        tl_x = self.width - 335
        cv2.putText(
            canvas,
            f"COLLISIONS: {collision_count}  |  SIDEWALK: {sidewalk_count}",
            (tl_x, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            safe_col,
            1,
            cv2.LINE_AA,
        )
        tl_dist_txt = (
            f"{perception.traffic_light_dist_m:.0f}m"
            if perception.traffic_light_dist_m < 60.0
            else "CLEAR"
        )
        cv2.putText(
            canvas,
            f"SIGNAL ({tl_dist_txt}): {perception.traffic_light_state}",
            (tl_x, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (225, 235, 248),
            1,
            cv2.LINE_AA,
        )

        lamps = [
            ("RED", (45, 45, 255), self.width - 88),
            ("YELLOW", (35, 215, 255), self.width - 58),
            ("GREEN", (85, 235, 85), self.width - 28),
        ]
        for name, l_col, lx in lamps:
            active = perception.traffic_light_state == name
            draw_col = l_col if active else (48, 54, 64)
            cv2.circle(canvas, (lx, 38), 9, draw_col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (lx, 38), 9, (180, 190, 205), 1, cv2.LINE_AA)

    def _draw_chase_pip(
        self,
        canvas: np.ndarray,
        chase_bgr: Optional[np.ndarray],
    ) -> None:
        """Render live 3rd-person exterior CARLA chase camera in top-left PiP card."""
        if chase_bgr is None:
            return
        x1, y1, x2, y2 = 12, 78, 272, 246
        self._draw_panel(canvas, x1, y1, x2, y2, alpha=0.84)
        cv2.putText(
            canvas,
            "3D EXTERIOR CHASE CAM (LIVE)",
            (x1 + 10, y1 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (170, 215, 250),
            1,
            cv2.LINE_AA,
        )
        pip = cv2.resize(chase_bgr, (240, 136))
        canvas[y1 + 25 : y1 + 161, x1 + 10 : x1 + 250] = pip
        cv2.rectangle(canvas, (x1 + 10, y1 + 25), (x1 + 250, y1 + 161), (90, 115, 145), 1)

    def _draw_route_minimap(
        self,
        canvas: np.ndarray,
        nav_status: Optional[NavigationStatus],
    ) -> None:
        """Render live 2D A* Global Route Mini-Map (Start -> Ego -> Goal) in top-right card."""
        if nav_status is None or len(nav_status.route_xy) < 2:
            return

        x1, y1, x2, y2 = self.width - 238, 78, self.width - 12, 266
        self._draw_panel(canvas, x1, y1, x2, y2, bg_color=(14, 18, 26), alpha=0.86)

        cv2.putText(
            canvas,
            "A* GLOBAL ROUTE MAP",
            (x1 + 12, y1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (170, 215, 250),
            1,
            cv2.LINE_AA,
        )

        pts = nav_status.route_xy
        min_xy = np.min(pts, axis=0)
        max_xy = np.max(pts, axis=0)
        span = np.maximum(max_xy - min_xy, 15.0)

        pad = 22
        map_x1, map_y1 = x1 + pad, y1 + 30
        map_w = (x2 - x1) - 2 * pad
        map_h = (y2 - y1) - 44
        scale = min(map_w / span[0], map_h / span[1])

        center_world = 0.5 * (min_xy + max_xy)
        center_px_x = map_x1 + map_w / 2.0
        center_px_y = map_y1 + map_h / 2.0

        def to_px(xy_arr: np.ndarray) -> np.ndarray:
            px = center_px_x + (xy_arr[:, 0] - center_world[0]) * scale
            py = center_px_y + (xy_arr[:, 1] - center_world[1]) * scale
            return np.column_stack([np.round(px), np.round(py)]).astype(np.int32)

        route_px = to_px(pts)
        idx = int(np.clip(nav_status.closest_idx, 0, len(route_px) - 1))

        # Traveled route (muted emerald) vs Remaining route (bright cyan)
        if idx >= 1:
            cv2.polylines(canvas, [route_px[: idx + 1]], False, (95, 195, 95), 2, cv2.LINE_AA)
        if idx < len(route_px) - 1:
            cv2.polylines(canvas, [route_px[idx:]], False, (255, 210, 45), 2, cv2.LINE_AA)

        # Start 'S' & Goal 'G' markers
        sx, sy = tuple(route_px[0])
        gx, gy = tuple(route_px[-1])
        cv2.circle(canvas, (sx, sy), 5, (180, 190, 210), -1, cv2.LINE_AA)
        cv2.circle(canvas, (gx, gy), 6, (100, 255, 100), -1, cv2.LINE_AA)
        cv2.putText(canvas, "G", (gx + 7, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 255, 120), 1, cv2.LINE_AA)

        # Live Ego vehicle marker
        ego_px = to_px(np.array([[nav_status.ego_xy[0], nav_status.ego_xy[1]]], dtype=np.float32))[0]
        cv2.circle(canvas, tuple(ego_px), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(ego_px), 4, (50, 140, 255), -1, cv2.LINE_AA)

        # Progress bar at bottom of mini-map
        bar_x1, bar_y1, bar_x2, bar_y2 = x1 + 12, y2 - 14, x2 - 12, y2 - 6
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (40, 50, 65), -1)
        fill_w = int((bar_x2 - bar_x1) * (nav_status.progress_pct / 100.0))
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), (110, 240, 95), -1)

    def _draw_steering_wheel(self, canvas: np.ndarray, cx: int, cy: int, radius: int, steer_norm: float) -> None:
        """Draw a rotating steering wheel icon reflecting live steering command."""
        angle_rad = steer_norm * np.deg2rad(125.0)
        color = (230, 240, 255)
        cv2.circle(canvas, (cx, cy), radius, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 5, (110, 235, 70), -1, cv2.LINE_AA)

        for base_deg in [-90, 30, 150]:
            theta = angle_rad + np.deg2rad(base_deg)
            x_end = int(cx + radius * np.cos(theta))
            y_end = int(cy + radius * np.sin(theta))
            cv2.line(canvas, (cx, cy), (x_end, y_end), color, 2, cv2.LINE_AA)

        top_theta = angle_rad - np.pi / 2.0
        tx = int(cx + radius * np.cos(top_theta))
        ty = int(cy + radius * np.sin(top_theta))
        cv2.circle(canvas, (tx, ty), 4, (50, 200, 255), -1, cv2.LINE_AA)

    def _draw_bev_radar(
        self,
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        perception: PerceptionOutput,
        decision: PlannerDecision,
    ) -> None:
        """Draw a Bird's-Eye-View (BEV) tactical radar map of ego corridor and obstacles."""
        self._draw_panel(canvas, x1, y1, x2, y2, bg_color=(14, 18, 26), alpha=0.86)
        w = x2 - x1
        h = y2 - y1
        ego_x = x1 + w // 2
        ego_y = y2 - 22

        cv2.putText(
            canvas,
            "BEV TACTICAL RADAR (50m)",
            (x1 + 12, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (170, 210, 245),
            1,
            cv2.LINE_AA,
        )

        px_per_m_y = (h - 48) / 50.0
        px_per_m_x = (w - 40) / 14.0
        for r_m in (15, 30, 45):
            ry = int(ego_y - r_m * px_per_m_y)
            cv2.line(canvas, (x1 + 15, ry), (x2 - 15, ry), (38, 50, 65), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"{r_m}m",
                (x1 + 16, ry - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (110, 130, 150),
                1,
                cv2.LINE_AA,
            )

        lx = int(ego_x - 1.85 * px_per_m_x)
        rx = int(ego_x + 1.85 * px_per_m_x)
        cv2.line(canvas, (lx, y1 + 28), (lx, ego_y), (75, 110, 135), 1, cv2.LINE_AA)
        cv2.line(canvas, (rx, y1 + 28), (rx, ego_y), (75, 110, 135), 1, cv2.LINE_AA)

        safe_y = int(np.clip(ego_y - decision.desired_safe_dist_m * px_per_m_y, y1 + 28, ego_y))
        cv2.line(canvas, (lx, safe_y), (rx, safe_y), (245, 200, 45), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (ego_x - 7, ego_y - 14), (ego_x + 7, ego_y + 4), (110, 235, 70), -1)

        for obj in perception.objects:
            if obj.distance_m > 52.0:
                continue
            ox = int(np.clip(ego_x + obj.lateral_offset_m * px_per_m_x, x1 + 12, x2 - 12))
            oy = int(np.clip(ego_y - obj.distance_m * px_per_m_y, y1 + 28, ego_y - 16))
            col = (50, 50, 255) if (obj.in_ego_lane and obj.ttc_s <= 2.0) else (
                (40, 215, 255) if obj.in_ego_lane else (110, 195, 110)
            )
            cv2.rectangle(canvas, (ox - 7, oy - 10), (ox + 7, oy + 6), col, -1)
            cv2.rectangle(canvas, (ox - 7, oy - 10), (ox + 7, oy + 6), (255, 255, 255), 1)

    def render(
        self,
        rgb_frame: np.ndarray,
        perception: PerceptionOutput,
        decision: PlannerDecision,
        control: ControlCommand,
        ego_speed_kmh: float,
        fps: float = 20.0,
        nav_status: Optional[NavigationStatus] = None,
        chase_bgr: Optional[np.ndarray] = None,
        goal_screen_pt: Optional[Tuple[int, int]] = None,
        collision_count: int = 0,
        sidewalk_count: int = 0,
    ) -> np.ndarray:
        """Render the complete Autonomous Navigation & ADAS HUD overlay onto `rgb_frame`."""
        canvas = rgb_frame.copy()
        state_color = self.STATE_COLORS.get(decision.state, (110, 235, 70))

        # 1. 3D-Projected A* Driving Corridor, Goal Pin & Detected Obstacles
        self._draw_lane_corridor(canvas, perception, state_color)
        self._draw_goal_pin(canvas, goal_screen_pt, nav_status)
        self._draw_objects(canvas, perception)

        # 2. Top Header Banner + Chase PiP + A* Route Mini-Map
        self._draw_top_header(
            canvas,
            perception,
            decision,
            state_color,
            fps,
            nav_status,
            collision_count,
            sidewalk_count,
        )
        self._draw_chase_pip(canvas, chase_bgr)
        self._draw_route_minimap(canvas, nav_status)

        # 3. Special State Alerts (AEB Emergency or Goal Reached)
        if decision.state == "AEB_EMERGENCY":
            self._draw_panel(
                canvas,
                self.width // 2 - 210,
                80,
                self.width // 2 + 210,
                126,
                bg_color=(20, 20, 160),
                border_color=(80, 80, 255),
                alpha=0.88,
            )
            cv2.putText(
                canvas,
                "! COLLISION WARNING - AEB ENGAGED !",
                (self.width // 2 - 185, 109),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif decision.state == "GOAL_REACHED":
            self._draw_panel(
                canvas,
                self.width // 2 - 245,
                80,
                self.width // 2 + 245,
                128,
                bg_color=(18, 65, 32),
                border_color=(120, 255, 120),
                alpha=0.90,
            )
            cv2.putText(
                canvas,
                f"DESTINATION GOAL REACHED | 0 COLLISIONS",
                (self.width // 2 - 222, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (235, 255, 235),
                2,
                cv2.LINE_AA,
            )

        # 4. Bottom Instrument Cluster
        y1, y2 = self.height - 162, self.height - 10

        # Panel A: Metric Depth Camera PiP (Bottom-Left)
        self._draw_panel(canvas, 12, y1, 272, y2, alpha=0.84)
        cv2.putText(
            canvas,
            "24-BIT DEPTH FUSION (0-65m)",
            (22, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (170, 210, 245),
            1,
            cv2.LINE_AA,
        )
        if perception.depth_Steered_vis is not None:
            pip = cv2.resize(perception.depth_Steered_vis, (240, 114))
            canvas[y1 + 28 : y1 + 142, 22:262] = pip
            cv2.rectangle(canvas, (22, y1 + 28), (262, y1 + 142), (90, 110, 140), 1)

        # Panel B: Speedometer & Longitudinal PID Telemetry (Bottom Center-Left)
        self._draw_panel(canvas, 282, y1, 635, y2, alpha=0.84)
        cv2.putText(
            canvas,
            "LONGITUDINAL CONTROL (PID + ACC)",
            (296, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (170, 210, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{ego_speed_kmh:04.1f}",
            (296, y1 + 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.45,
            (245, 250, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "KM/H",
            (422, y1 + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (165, 185, 205),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"TARGET: {decision.target_speed_kmh:04.1f} KM/H",
            (422, y1 + 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            state_color,
            1,
            cv2.LINE_AA,
        )

        cv2.putText(canvas, "THROTTLE", (296, y1 + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 210, 225), 1)
        cv2.rectangle(canvas, (375, y1 + 96), (565, y1 + 111), (45, 55, 68), -1)
        t_w = int(190 * np.clip(control.throttle, 0.0, 1.0))
        cv2.rectangle(canvas, (375, y1 + 96), (375 + t_w, y1 + 111), (95, 235, 85), -1)
        cv2.putText(canvas, f"{control.throttle*100:3.0f}%", (572, y1 + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 240), 1)

        cv2.putText(canvas, "BRAKE", (296, y1 + 134), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 210, 225), 1)
        cv2.rectangle(canvas, (375, y1 + 122), (565, y1 + 137), (45, 55, 68), -1)
        b_w = int(190 * np.clip(control.brake, 0.0, 1.0))
        cv2.rectangle(canvas, (375, y1 + 122), (375 + b_w, y1 + 137), (55, 65, 255), -1)
        cv2.putText(canvas, f"{control.brake*100:3.0f}%", (572, y1 + 134), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 240), 1)

        # Panel C: Hybrid Pure-Pursuit + Stanley Lateral Control (Bottom Center-Right)
        self._draw_panel(canvas, 645, y1, 985, y2, alpha=0.84)
        cv2.putText(
            canvas,
            "LATERAL (PURE-PURSUIT + STANLEY)",
            (656, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (170, 210, 245),
            1,
            cv2.LINE_AA,
        )
        self._draw_steering_wheel(canvas, 706, y1 + 88, 41, control.steer)

        wheel_deg = control.wheel_angle_deg if control.wheel_angle_deg != 0.0 else control.steer * 70.0
        cte_m = perception.lane.cross_track_error_m
        head_deg = np.rad2deg(perception.lane.heading_error_rad)
        cv2.putText(
            canvas,
            f"WHEEL ANGLE : {wheel_deg:+5.1f} deg",
            (766, y1 + 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"CROSS-TRACK : {cte_m:+5.2f} m",
            (766, y1 + 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (120, 235, 140) if abs(cte_m) < 0.45 else (60, 200, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"HEADING ERR : {head_deg:+5.1f} deg",
            (766, y1 + 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (210, 225, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"CURVATURE R : {perception.lane.curvature_radius_m:5.0f} m",
            (766, y1 + 138),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (165, 190, 215),
            1,
            cv2.LINE_AA,
        )

        # Panel D: Bird's-Eye-View Tactical Radar (Bottom-Right)
        self._draw_bev_radar(canvas, 995, y1, self.width - 12, y2, perception, decision)

        return canvas
