"""
Behavioral Decision-Making, Route-Aware Speed Profiling & ADAS Finite State Machine (FSM).

States (evaluated in strict safety priority order):
  0. GOAL_REACHED       - Ego vehicle has arrived at the destination beacon; hold full stop.
  1. AEB_EMERGENCY      - Autonomous Emergency Braking; critical TTC or minimum distance breach.
  2. RED_LIGHT_STOP     - Smoothly decelerate to halt before red/yellow intersection stop line.
  3. ACC_FOLLOWING      - Adaptive Cruise Control; maintain safe time-headway behind lead car.
  4. INTERSECTION_TURN  - Curvature-limited cornering speed through 90-degree urban turns.
  5. CRUISING           - Clear route ahead; track A* route at desired cruise speed.
"""

from dataclasses import dataclass
from typing import Dict, Optional
from src.navigator import NavigationStatus
from src.perception import PerceptionOutput


@dataclass
class PlannerDecision:
    """Output of the ADAS & Autonomous Navigation Behavioral State Machine."""
    state: str                        # Active FSM state name
    target_speed_kmh: float           # Commanded reference speed for longitudinal controller
    emergency_brake: bool             # True when full AEB override is active
    desired_safe_dist_m: float        # Dynamic following distance target (m)
    status_reason: str                # Human-readable telemetry status


class ADASBehavioralPlanner:
    """
    Hierarchical Finite State Machine (FSM) integrating A* Global Route Navigation
    with Safety-Critical Urban ADAS (AEB -> Red Light -> ACC -> Turn Profile -> Cruise).
    """

    def __init__(self, config: Dict):
        cfg = config.get("adas_planner", {})
        self.cruise_speed_kmh = float(cfg.get("target_cruise_speed_kmh", 42.0))
        self.acc_follow_dist_m = float(cfg.get("acc_follow_distance_m", 36.0))
        self.min_safe_dist_m = float(cfg.get("min_safe_distance_m", 8.5))
        self.time_headway_s = float(cfg.get("time_headway_s", 1.6))
        self.critical_ttc_s = float(cfg.get("critical_ttc_s", 2.0))
        self.aeb_trigger_dist_m = float(cfg.get("aeb_trigger_distance_m", 10.5))
        self.tl_stop_dist_m = float(cfg.get("traffic_light_stop_dist_m", 30.0))

    def plan(
        self,
        perception: PerceptionOutput,
        ego_speed_kmh: float,
        nav_status: Optional[NavigationStatus] = None,
    ) -> PlannerDecision:
        """
        Evaluate current perception scene, ego velocity, and A* route navigation status
        to determine the active driving state and target velocity.
        """
        ego_speed_mps = ego_speed_kmh / 3.6
        desired_safe_dist_m = self.min_safe_dist_m + self.time_headway_s * ego_speed_mps
        lead = perception.lead_vehicle

        # Route curvature & goal arrival speed ceiling
        route_speed_cap_kmh = (
            nav_status.recommended_speed_kmh if nav_status is not None else self.cruise_speed_kmh
        )

        # ------------------------------------------------------------------
        # Priority 0: Destination Goal Reached
        # ------------------------------------------------------------------
        if nav_status is not None and nav_status.goal_reached:
            return PlannerDecision(
                state="GOAL_REACHED",
                target_speed_kmh=0.0,
                emergency_brake=False,
                desired_safe_dist_m=desired_safe_dist_m,
                status_reason="DESTINATION GOAL REACHED - SAFE STOP",
            )

        # ------------------------------------------------------------------
        # Priority 1: Autonomous Emergency Braking (AEB) - Safety Critical
        # ------------------------------------------------------------------
        if lead is not None:
            is_critical_ttc = (lead.ttc_s <= self.critical_ttc_s) and (lead.distance_m < 26.0)
            is_too_close = (lead.distance_m <= self.aeb_trigger_dist_m) and (ego_speed_kmh > 2.5)
            is_pedestrian_hazard = (lead.label == "pedestrian") and (lead.distance_m <= 16.0)

            if is_critical_ttc or is_too_close or is_pedestrian_hazard:
                reason = (
                    f"CRITICAL {lead.label.upper()} AT {lead.distance_m:.1f}m "
                    f"(TTC: {min(lead.ttc_s, 9.9):.1f}s)"
                )
                return PlannerDecision(
                    state="AEB_EMERGENCY",
                    target_speed_kmh=0.0,
                    emergency_brake=True,
                    desired_safe_dist_m=desired_safe_dist_m,
                    status_reason=reason,
                )

        # ------------------------------------------------------------------
        # Priority 2 & 3: Joint Evaluation of Red/Yellow Signal & ACC Lead Car
        # (Always enforce the MOST RESTRICTIVE speed when queued behind a car at a red light!)
        # ------------------------------------------------------------------
        tl_decision: Optional[PlannerDecision] = None
        tl_state = perception.traffic_light_state
        tl_dist = perception.traffic_light_dist_m
        if tl_state in ("RED", "YELLOW") and 0.5 <= tl_dist <= self.tl_stop_dist_m:
            stop_margin_m = 4.0
            rem_dist = max(0.0, tl_dist - stop_margin_m)
            if rem_dist < 1.8:
                tl_target_kmh = 0.0
            else:
                comfort_decel_mps2 = 2.1
                tl_target_mps = (2.0 * comfort_decel_mps2 * rem_dist) ** 0.5
                tl_target_kmh = min(route_speed_cap_kmh, tl_target_mps * 3.6)

            tl_decision = PlannerDecision(
                state="RED_LIGHT_STOP",
                target_speed_kmh=tl_target_kmh,
                emergency_brake=(rem_dist < 1.2 and ego_speed_kmh > 10.0),
                desired_safe_dist_m=desired_safe_dist_m,
                status_reason=f"{tl_state} LIGHT STOP LINE IN {tl_dist:.1f}m",
            )

        acc_decision: Optional[PlannerDecision] = None
        if lead is not None and lead.distance_m <= self.acc_follow_dist_m:
            lead_speed_mps = max(0.0, ego_speed_mps - lead.rel_speed_mps)
            dist_error = lead.distance_m - desired_safe_dist_m

            k_gap = 0.55
            target_mps = max(0.0, lead_speed_mps + k_gap * dist_error)
            if lead.distance_m < self.min_safe_dist_m + 0.8:
                target_mps = 0.0

            target_kmh = min(route_speed_cap_kmh, target_mps * 3.6)
            acc_decision = PlannerDecision(
                state="ACC_FOLLOWING",
                target_speed_kmh=target_kmh,
                emergency_brake=False,
                desired_safe_dist_m=desired_safe_dist_m,
                status_reason=f"LEAD CAR {lead.distance_m:.1f}m | SAFE GAP {desired_safe_dist_m:.1f}m",
            )

        if tl_decision is not None and acc_decision is not None:
            if acc_decision.target_speed_kmh <= tl_decision.target_speed_kmh:
                return PlannerDecision(
                    state="RED_LIGHT_STOP" if acc_decision.target_speed_kmh < 1.0 else "ACC_FOLLOWING",
                    target_speed_kmh=acc_decision.target_speed_kmh,
                    emergency_brake=tl_decision.emergency_brake,
                    desired_safe_dist_m=desired_safe_dist_m,
                    status_reason=f"{tl_state} QUEUE BEHIND LEAD ({lead.distance_m:.1f}m)",
                )
            return tl_decision
        if tl_decision is not None:
            return tl_decision
        if acc_decision is not None:
            return acc_decision

        # ------------------------------------------------------------------
        # Priority 4: Intersection Cornering / Goal Approach Speed Profile
        # ------------------------------------------------------------------
        if nav_status is not None:
            is_turning = (
                nav_status.next_maneuver in ("TURN LEFT", "TURN RIGHT")
                and nav_status.dist_to_maneuver_m <= 22.0
            ) or (nav_status.max_preview_curvature > 0.032)

            if is_turning:
                return PlannerDecision(
                    state="INTERSECTION_TURN",
                    target_speed_kmh=route_speed_cap_kmh,
                    emergency_brake=False,
                    desired_safe_dist_m=desired_safe_dist_m,
                    status_reason=(
                        f"{nav_status.next_maneuver} ({nav_status.dist_to_maneuver_m:.0f}m) "
                        f"| SAFE TURN {route_speed_kmh_fmt(route_speed_cap_kmh)}"
                    ),
                )

            if nav_status.remaining_dist_m < 24.0:
                return PlannerDecision(
                    state="CRUISING",
                    target_speed_kmh=route_speed_cap_kmh,
                    emergency_brake=False,
                    desired_safe_dist_m=desired_safe_dist_m,
                    status_reason=f"ARRIVING AT GOAL IN {nav_status.remaining_dist_m:.1f}m",
                )

        # ------------------------------------------------------------------
        # Priority 5: Nominal A* Route Cruise Control
        # ------------------------------------------------------------------
        if nav_status is not None:
            reason = (
                f"{nav_status.next_maneuver} IN {nav_status.dist_to_maneuver_m:.0f}m "
                f"| GOAL {nav_status.remaining_dist_m:.0f}m"
            )
        else:
            reason = f"LANE CLEAR | TARGET {route_speed_cap_kmh:.0f} KM/H"

        return PlannerDecision(
            state="CRUISING",
            target_speed_kmh=route_speed_cap_kmh,
            emergency_brake=False,
            desired_safe_dist_m=desired_safe_dist_m,
            status_reason=reason,
        )


def route_speed_kmh_fmt(speed_kmh: float) -> str:
    return f"{speed_kmh:.0f} KM/H"
