"""
Longitudinal & Lateral Motion Controllers for CARLA Autonomous Vehicle.

Implements:
1. Longitudinal PID Controller with Anti-Windup, Derivative Low-Pass Filtering,
   Standstill Hold, and Split Throttle/Brake Actuation.
2. Hybrid Pure-Pursuit + Front-Axle Stanley Geometric Lateral Controller calibrated
   to physical front-wheel steering angle limits (`max_wheel_angle_deg = 70.0` deg
   on CARLA Tesla Model 3) for zero-overshoot 90-degree urban intersection turns.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class ControlCommand:
    """Normalized vehicle actuator commands compatible with carla.VehicleControl."""
    throttle: float                   # [0.0, 1.0]
    brake: float                      # [0.0, 1.0]
    steer: float                      # [-1.0, 1.0] (+ right, - left)
    pid_accel_cmd: float              # Raw longitudinal control effort
    cte_term_rad: float               # Stanley cross-track steering component (rad)
    heading_term_rad: float           # Heading / Pure-Pursuit steering component (rad)
    wheel_angle_deg: float = 0.0      # Physical front-wheel steer angle (deg)


class LongitudinalPIDController:
    """
    PID Speed Controller with integral anti-windup and low-pass derivative filtering.
    Maps signed acceleration demand into mutually exclusive Throttle [0, 1] and Brake [0, 1].
    """

    def __init__(self, config: Dict):
        cfg = config.get("controllers", {}).get("longitudinal_pid", {})
        self.kp = float(cfg.get("kp", 0.90))
        self.ki = float(cfg.get("ki", 0.14))
        self.kd = float(cfg.get("kd", 0.16))
        self.integral_limit = float(cfg.get("integral_limit", 5.0))
        self.max_throttle = float(cfg.get("max_throttle", 0.80))
        self.max_brake = float(cfg.get("max_brake", 1.0))

        self._integral_error = 0.0
        self._prev_error = 0.0
        self._d_filtered = 0.0

    def reset(self) -> None:
        self._integral_error = 0.0
        self._prev_error = 0.0
        self._d_filtered = 0.0

    def step(
        self,
        target_speed_kmh: float,
        current_speed_kmh: float,
        dt: float,
        emergency_brake: bool = False,
    ) -> Tuple[float, float, float]:
        """Compute (throttle, brake, raw_accel_effort) for the current control step."""
        if emergency_brake:
            self.reset()
            return 0.0, 1.0, -8.0

        # Smooth standstill hold at Red Lights and Goal Destination
        if target_speed_kmh < 0.4 and current_speed_kmh < 2.2:
            self.reset()
            return 0.0, 0.75, -2.5

        dt = max(1e-3, dt)
        error_mps = (target_speed_kmh - current_speed_kmh) / 3.6

        # Integral with anti-windup clamping
        self._integral_error = float(
            np.clip(self._integral_error + error_mps * dt, -self.integral_limit, self.integral_limit)
        )

        # Filtered derivative term
        raw_deriv = (error_mps - self._prev_error) / dt
        self._d_filtered = 0.72 * self._d_filtered + 0.28 * raw_deriv
        self._prev_error = error_mps

        effort = (
            self.kp * error_mps
            + self.ki * self._integral_error
            + self.kd * self._d_filtered
        )

        if effort >= 0.0:
            throttle = float(np.clip(effort / 2.8, 0.0, self.max_throttle))
            brake = 0.0
        else:
            throttle = 0.0
            # Coasting deadband (-0.42 m/s^2) prevents rapid throttle/brake chatter during ACC cruising
            if effort > -0.42:
                brake = 0.0
            else:
                brake = float(np.clip((-effort - 0.30) / 3.8, 0.0, self.max_brake))

        return throttle, brake, float(effort)


class LateralStanleyController:
    """
    Hybrid Pure-Pursuit + Front-Axle Stanley Geometric Lateral Controller:
      - Stanley law:
            delta_st = -theta_e + arctan( -k_cte * e_cte / (v + k_soft) )
      - Pure-Pursuit lookahead curvature law:
            delta_pp = arctan( 2 * L * sin(alpha_ld) / L_ld )
      - Blended front-wheel angle normalized by physical max wheel lock (`max_wheel_angle_deg`).
    """

    def __init__(self, config: Dict):
        cfg = config.get("controllers", {}).get("lateral_stanley", {})
        self.k_cte = float(cfg.get("k_cte", 1.25))
        self.k_soft = float(cfg.get("k_soft", 1.8))
        self.max_steer = float(cfg.get("max_steer", 0.80))
        self.steer_rate_limit = float(cfg.get("steer_rate_limit", 0.14))
        self.wheelbase_m = float(cfg.get("wheelbase_m", 2.875))
        self.max_wheel_angle_deg = float(cfg.get("max_wheel_angle_deg", 70.0))
        self.pure_pursuit_weight = float(cfg.get("pure_pursuit_weight", 0.58))
        self._prev_steer = 0.0

    def reset(self) -> None:
        self._prev_steer = 0.0

    def step(
        self,
        cross_track_error_m: float,
        heading_error_rad: float,
        ego_speed_kmh: float,
        lookahead_alpha_rad: Optional[float] = None,
        lookahead_dist_m: float = 4.5,
    ) -> Tuple[float, float, float, float]:
        """Compute (steer_cmd, cte_term_rad, heading_term_rad, wheel_angle_deg)."""
        v_mps = max(0.0, ego_speed_kmh / 3.6)

        cte_term = float(np.arctan2(-self.k_cte * cross_track_error_m, v_mps + self.k_soft))
        heading_term = float(-heading_error_rad)
        delta_stanley_rad = heading_term + cte_term

        if lookahead_alpha_rad is not None:
            ld = max(1.8, float(lookahead_dist_m))
            delta_pp_rad = float(
                np.arctan2(2.0 * self.wheelbase_m * np.sin(lookahead_alpha_rad), ld)
            )
            w_pp = self.pure_pursuit_weight
            desired_wheel_rad = w_pp * delta_pp_rad + (1.0 - w_pp) * delta_stanley_rad
            max_wheel_rad = max(0.35, float(np.deg2rad(self.max_wheel_angle_deg)))
            raw_steer = desired_wheel_rad / max_wheel_rad
            heading_report = delta_pp_rad
        else:
            # Legacy pure-Stanley mode (used by unit tests & offline 2D sim)
            raw_steer = delta_stanley_rad
            desired_wheel_rad = raw_steer * np.deg2rad(35.0)
            heading_report = heading_term

        clipped_steer = float(np.clip(raw_steer, -self.max_steer, self.max_steer))

        # Steering rate limiter for smooth passenger comfort & tire stability
        delta = float(
            np.clip(
                clipped_steer - self._prev_steer,
                -self.steer_rate_limit,
                self.steer_rate_limit,
            )
        )
        steer_cmd = float(self._prev_steer + delta)
        self._prev_steer = steer_cmd
        wheel_deg = float(steer_cmd * self.max_wheel_angle_deg)

        return steer_cmd, cte_term, float(heading_report), wheel_deg


class VehicleMotionController:
    """Unified wrapper combining Longitudinal PID and Hybrid Pure-Pursuit/Stanley controllers."""

    def __init__(self, config: Dict):
        self.longitudinal = LongitudinalPIDController(config)
        self.lateral = LateralStanleyController(config)

    def compute_control(
        self,
        target_speed_kmh: float,
        current_speed_kmh: float,
        cross_track_error_m: float,
        heading_error_rad: float,
        dt: float,
        emergency_brake: bool = False,
        lookahead_alpha_rad: Optional[float] = None,
        lookahead_dist_m: float = 4.5,
    ) -> ControlCommand:
        throttle, brake, accel_cmd = self.longitudinal.step(
            target_speed_kmh=target_speed_kmh,
            current_speed_kmh=current_speed_kmh,
            dt=dt,
            emergency_brake=emergency_brake,
        )

        # Hold steering steady when completely stopped at Red Light or Goal
        if target_speed_kmh < 0.2 and current_speed_kmh < 0.8:
            steer = self.lateral._prev_steer * 0.85
            self.lateral._prev_steer = steer
            cte_term = 0.0
            heading_term = 0.0
            wheel_deg = float(steer * self.lateral.max_wheel_angle_deg)
        else:
            steer, cte_term, heading_term, wheel_deg = self.lateral.step(
                cross_track_error_m=cross_track_error_m,
                heading_error_rad=heading_error_rad,
                ego_speed_kmh=current_speed_kmh,
                lookahead_alpha_rad=lookahead_alpha_rad,
                lookahead_dist_m=lookahead_dist_m,
            )

        return ControlCommand(
            throttle=throttle,
            brake=brake,
            steer=steer,
            pid_accel_cmd=accel_cmd,
            cte_term_rad=cte_term,
            heading_term_rad=heading_term,
            wheel_angle_deg=wheel_deg,
        )
