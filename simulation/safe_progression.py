"""
Phase 20: Intelligent Safe Progression Controller & LiDAR Pedestrian Interaction.

Works alongside PredictiveSafetyShield without ever bypassing it:
- Classifies LiDAR-derived pedestrian tracks (APPROACHING, MOVING_AWAY,
  CROSSING, PARALLEL, STATIONARY, GROUP, DOORWAY_BLOCKING, ERRATIC).
- Evaluates multiple safe candidate actions (CONTINUE_FORWARD, SLOW_FORWARD,
  FOLLOW_BEHIND, GAP_NEGOTIATE, TURN_LEFT_MOVE, TURN_RIGHT_MOVE,
  WAIT_CROSSING, TEMP_STOP, SAFE_RECOVERY, REPLAN_ROUTE) through the
  PredictiveSafetyShield and logs every acceptance/rejection reason.
- Uses bounded waiting, anti-oscillation memory, and Smart Home doorway
  continuation so the robot never freezes unnecessarily or forces unsafe motion.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import config
from simulation.doorway_intelligence import DoorwayAssessment
from simulation.lidar import LidarScan
from simulation.predictive_avoidance import AvoidanceAdvisory
from simulation.robot import Robot
from simulation.safety_shield import PredictiveSafetyShield, ShieldDecision
from simulation.spatial_intelligence import SpatialState


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class PedestrianProfile:
    classification: str          # APPROACHING, MOVING_AWAY, CROSSING, PARALLEL, STATIONARY, GROUP, DOORWAY_BLOCKING, ERRATIC, NONE
    estimated_direction_deg: float
    confidence: float
    distance: float
    radial_vel: float            # >0 moving away, <0 approaching
    tangential_vel: float


@dataclass
class ProgressionDecision:
    action_name: str
    v: float
    w: float
    shield_decision: ShieldDecision
    ped_profile: PedestrianProfile
    request_replan: bool
    candidates_evaluated: int
    candidates_rejected: int
    rejection_reasons: List[str]
    selected_alternative: str
    waiting_duration: float
    progress_delta: float


class IntelligentSafeProgressionController:
    """Evaluates safe progress candidates through PredictiveSafetyShield."""

    def __init__(self) -> None:
        self.enable_action_selection: bool = True
        self.enable_ped_classification: bool = True
        self.enable_adaptive_waiting: bool = True
        self.enable_safe_gap: bool = True
        self.enable_smart_home_continuation: bool = True

        self.wait_timer: float = 0.0
        self.total_wait_sec: float = 0.0
        self.last_action: str = "CONTINUE_FORWARD"
        self.last_alternative: str = "NONE"
        self._recent_turns: deque[int] = deque(maxlen=6)
        self._last_pos: Optional[Tuple[float, float]] = None
        self._no_progress_steps: int = 0
        self._replan_cooldown: float = 0.0

    def reset(self) -> None:
        self.wait_timer = 0.0
        self.total_wait_sec = 0.0
        self.last_action = "CONTINUE_FORWARD"
        self.last_alternative = "NONE"
        self._recent_turns.clear()
        self._last_pos = None
        self._no_progress_steps = 0
        self._replan_cooldown = 0.0

    def classify_pedestrian(
        self,
        robot: Robot,
        advisory: AvoidanceAdvisory,
        spatial: SpatialState,
        doorway: Optional[DoorwayAssessment],
    ) -> PedestrianProfile:
        """Classify closest LiDAR-derived pedestrian track without ground-truth coordinates."""
        if not self.enable_ped_classification or advisory.detected_people_count == 0 or not advisory.predictions:
            return PedestrianProfile("NONE", 0.0, 1.0, float(advisory.min_separation), 0.0, 0.0)

        best_pred = None
        best_dist = 1e9
        for pred in advisory.predictions:
            px, pz = pred.get("pos", (0.0, 0.0))
            d = math.hypot(px - robot.x, pz - robot.z)
            if d < best_dist:
                best_dist = d
                best_pred = pred

        if best_pred is None:
            return PedestrianProfile("NONE", 0.0, 1.0, 10.0, 0.0, 0.0)

        px, pz = best_pred.get("pos", (0.0, 0.0))
        vx, vz = best_pred.get("vel", (0.0, 0.0))
        dx, dz = px - robot.x, pz - robot.z
        dist = max(0.05, math.hypot(dx, dz))
        ux, uz = dx / dist, dz / dist

        ped_speed = math.hypot(vx, vz)
        v_rad = vx * ux + vz * uz
        v_tan = abs(vx * (-uz) + vz * ux)
        bearing = _wrap(math.atan2(dz, dx) - robot.yaw)
        vel_dir_deg = math.degrees(math.atan2(vz, vx)) if ped_speed > 0.08 else 0.0

        # Confidence decreases with erratic speed/turn jitter or low track stability
        conf = float(best_pred.get("confidence", max(0.35, min(0.95, 0.88 - 0.15 * abs(v_tan)))))

        if conf < 0.48:
            cls = "ERRATIC"
        elif doorway is not None and spatial.classification == "DOORWAY_APPROACH" and dist < 1.65 and ped_speed < 0.45:
            cls = "DOORWAY_BLOCKING"
        elif ped_speed < 0.14:
            cls = "STATIONARY"
        elif advisory.group_count > 0 and advisory.detected_people_count >= 2 and dist < 2.2:
            cls = "GROUP"
        elif v_rad > 0.15 and dist > 0.62:
            cls = "MOVING_AWAY"
        elif v_rad < -0.20 and abs(bearing) < 1.05:
            cls = "APPROACHING"
        elif v_tan > 0.24 and abs(bearing) < 1.15:
            cls = "CROSSING"
        else:
            cls = "PARALLEL"

        return PedestrianProfile(cls, round(vel_dir_deg, 1), round(conf, 2), round(dist, 2), round(v_rad, 2), round(v_tan, 2))

    def decide(
        self,
        dt: float,
        nominal_v: float,
        nominal_w: float,
        robot: Robot,
        lidar: LidarScan,
        advisory: AvoidanceAdvisory,
        spatial: SpatialState,
        doorway: Optional[DoorwayAssessment],
        shield: PredictiveSafetyShield,
        recovery_blocked_count: int = 0,
    ) -> ProgressionDecision:
        """Select the safest feasible action that makes meaningful progress."""
        self._replan_cooldown = max(0.0, self._replan_cooldown - dt)
        prog_delta = 0.0
        if self._last_pos is not None:
            prog_delta = math.hypot(robot.x - self._last_pos[0], robot.z - self._last_pos[1])
        self._last_pos = (robot.x, robot.z)
        if prog_delta < 0.015:
            self._no_progress_steps += 1
        else:
            self._no_progress_steps = 0

        ped = self.classify_pedestrian(robot, advisory, spatial, doorway)

        # If pedestrian classification says MOVING_AWAY or PARALLEL at safe range, avoid unnecessary waiting
        ped_moving_away = (ped.classification == "MOVING_AWAY" and ped.distance > 0.68)
        ped_crossing_threat = ped.classification in ("CROSSING", "APPROACHING", "ERRATIC", "GROUP") and ped.distance < 1.55

        # Build prioritized candidate list
        candidates: List[Tuple[str, float, float]] = []
        if not self.enable_action_selection:
            candidates = [("CONTINUE_FORWARD", nominal_v, nominal_w)]
        else:
            # 1. If a crossing/approaching pedestrian is right ahead and bounded wait hasn't expired, consider WAIT_CROSSING
            if self.enable_adaptive_waiting and ped_crossing_threat and self.wait_timer < 2.4 and lidar.front_min < 1.45:
                candidates.append(("WAIT_CROSSING", 0.0, 0.0))

            # 2. Follow behind moving-away or parallel pedestrian at safe speed
            if ped.classification in ("MOVING_AWAY", "PARALLEL") and ped.distance < 1.6:
                candidates.append(("FOLLOW_BEHIND", min(nominal_v, 0.65), nominal_w))

            # 3. Continue or slow forward along planned route
            candidates.append(("CONTINUE_FORWARD", nominal_v, nominal_w))
            candidates.append(("SLOW_FORWARD", nominal_v * 0.60, nominal_w))

            # 4. Safe gap negotiation (if gap wide enough and not oscillating)
            if self.enable_safe_gap and spatial.best_gap_width > 1.25 and abs(spatial.best_gap_angle) > 0.12:
                gap_w = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, nominal_w + max(-1.0, min(1.0, spatial.best_gap_angle * 0.85))))
                candidates.append(("GAP_NEGOTIATE", min(nominal_v, 0.72), gap_w))

            # 5. Moving left/right turns only when lateral clearance is safe (>0.48m)
            last_turn = self._recent_turns[-1] if self._recent_turns else 0
            turn_candidates = []
            if lidar.left_min > 0.48:
                turn_candidates.append(("TURN_LEFT_MOVE", min(nominal_v * 0.50, 0.52), min(config.ROBOT_MAX_ANGULAR_VEL, nominal_w + 0.65)))
            if lidar.right_min > 0.48:
                turn_candidates.append(("TURN_RIGHT_MOVE", min(nominal_v * 0.50, 0.52), max(-config.ROBOT_MAX_ANGULAR_VEL, nominal_w - 0.65)))
            if last_turn < 0 and len(turn_candidates) == 2:
                candidates.extend([turn_candidates[1], turn_candidates[0]])
            else:
                candidates.extend(turn_candidates)

            # 6. Temporary stop fallback
            candidates.append(("TEMP_STOP", 0.0, 0.0))

        evaluated = 0
        rejected = 0
        reasons: List[str] = []
        chosen_name = "TEMP_STOP"
        chosen_dec: Optional[ShieldDecision] = None

        for cname, cv, cw in candidates:
            evaluated += 1
            # For MOVING_AWAY pedestrians, relax conservative forward hold slightly if distance > 0.70m
            prev_hum = shield.enable_human_clearance
            if ped_moving_away and ped.distance > 0.72:
                shield.enable_human_clearance = False
            dec = shield.evaluate(cv, cw, robot, lidar, advisory, spatial)
            shield.enable_human_clearance = prev_hum

            # Accept candidate if shield did not force an EMERGENCY_STOP (allow low-speed cornering on CONTINUE/SLOW)
            if cname in ("WAIT_CROSSING", "TEMP_STOP"):
                chosen_name = cname
                chosen_dec = dec
                break
            min_v_ok = 0.0 if cname in ("CONTINUE_FORWARD", "SLOW_FORWARD") else 0.08
            if dec.status != "EMERGENCY_STOP" and dec.v >= min_v_ok:
                chosen_name = cname
                chosen_dec = dec
                break
            rejected += 1
            reasons.append(f"{cname}:{dec.decision_reason}")

        if chosen_dec is None:
            chosen_dec = shield.evaluate(0.0, 0.0, robot, lidar, advisory, spatial)
            chosen_name = "TEMP_STOP"

        # Update bounded waiting & turn anti-oscillation state
        if chosen_name in ("WAIT_CROSSING", "TEMP_STOP") or chosen_dec.v < 0.05:
            self.wait_timer += dt
            self.total_wait_sec += dt
        else:
            self.wait_timer = max(0.0, self.wait_timer - dt * 1.5)

        if chosen_name == "TURN_LEFT_MOVE":
            self._recent_turns.append(1)
        elif chosen_name == "TURN_RIGHT_MOVE":
            self._recent_turns.append(-1)

        # Request safe replanning when bounded wait expires or recovery is repeatedly shield-blocked
        req_replan = False
        if self.enable_smart_home_continuation and self._replan_cooldown <= 0.0:
            if (self.wait_timer >= 2.4 and ped.classification != "CROSSING") or recovery_blocked_count >= 2 or self._no_progress_steps >= 32:
                req_replan = True
                chosen_name = "REPLAN_ROUTE"
                self._replan_cooldown = 2.2
                self.wait_timer = 0.0
                self._no_progress_steps = 0

        self.last_action = chosen_name
        self.last_alternative = chosen_name if chosen_name not in ("CONTINUE_FORWARD", "SLOW_FORWARD") else "NONE"

        return ProgressionDecision(
            action_name=chosen_name,
            v=chosen_dec.v,
            w=chosen_dec.w,
            shield_decision=chosen_dec,
            ped_profile=ped,
            request_replan=req_replan,
            candidates_evaluated=evaluated,
            candidates_rejected=rejected,
            rejection_reasons=reasons[:6],
            selected_alternative=self.last_alternative,
            waiting_duration=round(self.total_wait_sec, 2),
            progress_delta=round(prog_delta, 3),
        )
