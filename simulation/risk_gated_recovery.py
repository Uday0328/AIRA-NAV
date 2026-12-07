"""
Phase 21: Risk-Gated Recovery Intelligence Controller.

Replaces blind/hair-trigger recovery with an 8-state risk-gated architecture:
1. NORMAL_NAVIGATION
2. SAFE_WAITING
3. REPLANNING
4. RECOVERY_CANDIDATE_EVALUATION
5. VALIDATED_RECOVERY
6. RECOVERY_EXECUTION
7. RECOVERY_VERIFICATION
8. SAFE_HOLD

Every candidate recovery action is validated against clearances, swept-path
obstacle proximity, predicted pedestrian motion, and PredictiveSafetyShield.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import config
from simulation.lidar import LidarScan
from simulation.predictive_avoidance import AvoidanceAdvisory
from simulation.robot import Robot
from simulation.safety_shield import PredictiveSafetyShield
from simulation.spatial_intelligence import SpatialState


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RecoveryHistoryEntry:
    sim_time: float
    x: float
    z: float
    action: str
    yaw: float
    progress: float = 0.0
    succeeded: bool = False


class RiskGatedRecoveryController:
    """Risk-gated, swept-path-validated recovery controller with 8-state machine."""

    STATES = (
        "NORMAL_NAVIGATION",
        "SAFE_WAITING",
        "REPLANNING",
        "RECOVERY_CANDIDATE_EVALUATION",
        "VALIDATED_RECOVERY",
        "RECOVERY_EXECUTION",
        "RECOVERY_VERIFICATION",
        "SAFE_HOLD",
    )

    def __init__(self) -> None:
        # Ablation toggles
        self.enable_recovery: bool = True
        self.enable_gating: bool = True
        self.enable_history: bool = True
        self.enable_swept_path_check: bool = True
        self.enable_cooldown: bool = True

        self.state: str = "NORMAL_NAVIGATION"
        self.state_transitions: deque[Tuple[float, str, str, str]] = deque(maxlen=64)
        self.active: bool = False
        self.reason: str = "NONE"
        self.selected_action: str = "NONE"
        self.prev_failed_action: str = "NONE"
        self.previously_unsuccessful_used: bool = False
        self.needs_replan: bool = False

        self.recovery_count: int = 0
        self.recovery_successes: int = 0
        self.unnecessary_activations: int = 0
        self.recovery_collisions: int = 0
        self.shield_blocked_count: int = 0

        self._pos_history: deque[Tuple[float, float, float]] = deque(maxlen=120)
        self._history: deque[RecoveryHistoryEntry] = deque(maxlen=20)
        self._collision_streak: int = 0
        self._no_progress_steps: int = 0
        self._last_recovery_end: float = -10.0
        self._exec_timer: float = 0.0
        self._exec_v: float = 0.0
        self._exec_w: float = 0.0
        self._start_pos: Optional[Tuple[float, float]] = None
        self._verify_timer: float = 0.0
        self._safe_hold_timer: float = 0.0
        self._recent_actions: deque[str] = deque(maxlen=6)

    def reset(self) -> None:
        self.state = "NORMAL_NAVIGATION"
        self.state_transitions.clear()
        self.active = False
        self.reason = "NONE"
        self.selected_action = "NONE"
        self.prev_failed_action = "NONE"
        self.previously_unsuccessful_used = False
        self.needs_replan = False
        self.recovery_count = 0
        self.recovery_successes = 0
        self.unnecessary_activations = 0
        self.recovery_collisions = 0
        self.shield_blocked_count = 0
        self._pos_history.clear()
        self._history.clear()
        self._collision_streak = 0
        self._no_progress_steps = 0
        self._last_recovery_end = -10.0
        self._exec_timer = 0.0
        self._exec_v = 0.0
        self._exec_w = 0.0
        self._start_pos = None
        self._verify_timer = 0.0
        self._safe_hold_timer = 0.0
        self._recent_actions.clear()

    def _transition(self, sim_time: float, new_state: str, reason: str) -> None:
        if new_state != self.state:
            self.state_transitions.append((round(sim_time, 2), self.state, new_state, reason))
            self.state = new_state

    def update_telemetry(
        self,
        robot: Robot,
        sim_time: float,
        collided: bool = False,
        is_waiting: bool = False,
    ) -> None:
        self._pos_history.append((sim_time, robot.x, robot.z))
        if collided:
            self._collision_streak += 1
            if self.active:
                self.recovery_collisions += 1
        else:
            self._collision_streak = max(0, self._collision_streak - 1)

        if not is_waiting and robot.speed < 0.05:
            self._no_progress_steps += 1
        else:
            self._no_progress_steps = max(0, self._no_progress_steps - 2)

    def _swept_path_safe(self, v: float, w: float, lidar: LidarScan, duration: float = 0.45) -> bool:
        """Verify robot's swept path against static/dynamic LiDAR rays."""
        if not self.enable_swept_path_check:
            return True
        if v < -0.02 and (lidar.rear_min < 0.68 or min(float(lidar.left_min), float(lidar.right_min)) < 0.40):
            return False
        if abs(v) < 0.05 and abs(w) > 0.2 and min(float(lidar.left_min), float(lidar.right_min)) < 0.36:
            return False
        for t in (0.15, 0.30, duration):
            if abs(w) < 1e-3:
                px, pz = v * t, 0.0
            else:
                yt = w * t
                px = (v / w) * math.sin(yt)
                pz = (v / w) * (1.0 - math.cos(yt))
            for ang, dist, htype in zip(lidar.angles, lidar.distances, lidar.hit_types):
                d_val = float(dist)
                if d_val > 2.0:
                    continue
                lx, lz = d_val * math.cos(float(ang)), d_val * math.sin(float(ang))
                d0 = math.hypot(lx, lz)
                d_pred = math.hypot(px - lx, pz - lz)
                req = config.ROBOT_RADIUS + (0.24 if int(htype) == 2 else 0.04)
                if d_pred < d0 - 0.004 and d_pred < req:
                    return False
        return True

    def _detect_oscillation(self) -> bool:
        if len(self._recent_actions) < 4:
            return False
        acts = list(self._recent_actions)[-4:]
        return (acts[0], acts[1], acts[2], acts[3]) in (
            ("LEFT_TURN", "RIGHT_TURN", "LEFT_TURN", "RIGHT_TURN"),
            ("RIGHT_TURN", "LEFT_TURN", "RIGHT_TURN", "LEFT_TURN"),
        )

    def _is_failed_here(self, x: float, z: float, action: str, sim_time: float) -> bool:
        if not self.enable_history:
            return False
        for h in self._history:
            if (sim_time - h.sim_time) < 18.0 and math.hypot(x - h.x, z - h.z) < 0.80:
                if h.action == action and not h.succeeded:
                    return True
        return False

    def evaluate_trigger(
        self,
        robot: Robot,
        lidar: LidarScan,
        advisory: AvoidanceAdvisory,
        spatial: SpatialState,
        sim_time: float,
        is_waiting: bool,
        ped_motion_class: str,
        progression_requested: bool = False,
    ) -> bool:
        """Risk-gated activation: only activate on genuine deadlock or confirmed blockage."""
        if not self.enable_recovery:
            return False
        if self.active:
            return True

        cooldown_sec = 2.4 if self.enable_cooldown else 0.0
        if sim_time - self._last_recovery_end < cooldown_sec:
            return False

        # Safe waiting state: never activate recovery while legitimately waiting for crossing pedestrian/doorway
        if self.enable_gating:
            if is_waiting or ped_motion_class in ("MOVING_AWAY", "CROSSING"):
                self._transition(sim_time, "SAFE_WAITING", f"WAIT_{ped_motion_class}")
                return False
            if spatial.classification == "DOORWAY_APPROACH" and advisory.detected_people_count > 0:
                self._transition(sim_time, "SAFE_WAITING", "DOORWAY_OCCUPIED")
                return False

        trigger_reason = ""
        if self._collision_streak >= 4:
            self._collision_streak = 0
            trigger_reason = "COLLISION_LOCK"
        elif lidar.front_min < 0.43 and advisory.detected_people_count == 0 and self._no_progress_steps >= 18:
            trigger_reason = "CONFIRMED_BLOCKAGE"
        elif len(self._pos_history) >= 20:
            oldest_t, ox, oz = self._pos_history[0]
            window = 3.4 if self.enable_gating else 1.8
            if sim_time - oldest_t >= window and math.hypot(robot.x - ox, robot.z - oz) < 0.22:
                trigger_reason = "GENUINE_DEADLOCK"
        elif progression_requested and self._no_progress_steps >= 36:
            trigger_reason = "PROGRESSION_REQUEST"
        elif not self.enable_gating and self._no_progress_steps >= 14:
            trigger_reason = "UNGATED_SLOW"
            self.unnecessary_activations += 1

        if not trigger_reason:
            if not is_waiting and self.state == "SAFE_WAITING":
                self._transition(sim_time, "NORMAL_NAVIGATION", "CLEAR_TO_PROCEED")
            return False

        # Track if gated out unnecessary triggers vs real triggers
        self.reason = trigger_reason
        self._transition(sim_time, "RECOVERY_CANDIDATE_EVALUATION", trigger_reason)
        self.active = True
        self.recovery_count += 1
        self._start_pos = (robot.x, robot.z)
        self._pos_history.clear()
        self._no_progress_steps = 0
        return True

    def step(
        self,
        dt: float,
        sim_time: float,
        robot: Robot,
        lidar: LidarScan,
        advisory: AvoidanceAdvisory,
        spatial: SpatialState,
        shield: PredictiveSafetyShield,
        goal: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """Execute one step of the 8-state risk-gated recovery machine, always shielded."""
        # 1. Verification phase
        if self.state == "RECOVERY_VERIFICATION":
            self._verify_timer -= dt
            moved = math.hypot(robot.x - self._start_pos[0], robot.z - self._start_pos[1]) if self._start_pos else 0.0
            if self._history:
                self._history[-1].progress = round(moved, 3)
                if moved >= 0.25:
                    self._history[-1].succeeded = True
            if self._verify_timer <= 0.0 or moved >= 0.25:
                if moved >= 0.25:
                    self.recovery_successes += 1
                else:
                    self.needs_replan = True
                self.active = False
                self._last_recovery_end = sim_time
                self._transition(sim_time, "NORMAL_NAVIGATION", f"VERIFIED_MOVED_{moved:.2f}m")
                return (0.0, 0.0)
            sdec = shield.evaluate(0.25, 0.0, robot, lidar, advisory, spatial)
            return (sdec.v, sdec.w)

        # 2. Safe hold phase (when all recovery actions are unsafe)
        if self.state == "SAFE_HOLD":
            self._safe_hold_timer -= dt
            if self._safe_hold_timer <= 0.0:
                self.active = False
                self.needs_replan = True
                self._last_recovery_end = sim_time
                self._transition(sim_time, "REPLANNING", "SAFE_HOLD_COMPLETE")
            return (0.0, 0.0)

        # 3. Candidate evaluation phase
        if self.state == "RECOVERY_CANDIDATE_EVALUATION":
            gap_w = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, spatial.best_gap_angle * 1.4))
            goal_sign = 1.0
            if goal is not None:
                err = _wrap(math.atan2(goal[1] - robot.z, goal[0] - robot.x) - robot.yaw)
                goal_sign = 1.0 if err >= 0.0 else -1.0

            candidates: List[Tuple[str, float, float, float]] = [
                ("SAFE_FORWARD", 0.42, 0.0, 0.55),
                ("SLOW_FORWARD", 0.26, 0.0, 0.50),
                ("GAP_ESCAPE", 0.34, gap_w, 0.60),
                ("LEFT_TURN" if goal_sign >= 0 else "RIGHT_TURN", 0.08, 1.35 * goal_sign, 0.65),
                ("RIGHT_TURN" if goal_sign >= 0 else "LEFT_TURN", 0.08, -1.35 * goal_sign, 0.65),
                ("REVERSE_AND_TURN", -0.36, 0.22 * goal_sign, 0.55),
            ]

            oscillating = self._detect_oscillation()
            chosen: Optional[Tuple[str, float, float, float]] = None
            for cname, cv, cw, cdur in candidates:
                if self._is_failed_here(robot.x, robot.z, cname, sim_time):
                    self.prev_failed_action = cname
                    continue
                if oscillating and cname in ("LEFT_TURN", "RIGHT_TURN"):
                    continue
                if not self._swept_path_safe(cv, cw, lidar, duration=cdur):
                    continue
                sdec = shield.evaluate(cv, cw, robot, lidar, advisory, spatial)
                if sdec.status == "EMERGENCY_STOP":
                    self.shield_blocked_count += 1
                    continue
                chosen = (cname, sdec.v, sdec.w, cdur)
                break

            if chosen is None:
                # No safe movement available -> SAFE_HOLD and replan
                self.selected_action = "WAIT_AND_REEVALUATE"
                self._safe_hold_timer = 0.65
                self.needs_replan = True
                self._transition(sim_time, "SAFE_HOLD", "NO_SAFE_RECOVERY_CANDIDATE")
                return (0.0, 0.0)

            self.selected_action, self._exec_v, self._exec_w, self._exec_timer = chosen
            self._recent_actions.append(self.selected_action)
            self._history.append(RecoveryHistoryEntry(sim_time, robot.x, robot.z, self.selected_action, robot.yaw))
            self._transition(sim_time, "VALIDATED_RECOVERY", self.selected_action)
            self._transition(sim_time, "RECOVERY_EXECUTION", "EXECUTING")

        # 4. Execution phase (always passes through PredictiveSafetyShield)
        self._exec_timer -= dt
        sdec = shield.evaluate(self._exec_v, self._exec_w, robot, lidar, advisory, spatial)
        if sdec.status == "EMERGENCY_STOP":
            self.shield_blocked_count += 1
            self._safe_hold_timer = 0.45
            self._transition(sim_time, "SAFE_HOLD", "SHIELD_BLOCKED_EXECUTION")
            return (0.0, 0.0)

        if self._exec_timer <= 0.0:
            self._verify_timer = 0.35
            self._transition(sim_time, "RECOVERY_VERIFICATION", "VERIFY_PROGRESS")
        return (sdec.v, sdec.w)

    @property
    def recovery_success_rate(self) -> float:
        if self.recovery_count == 0:
            return 1.0
        return round(self.recovery_successes / max(1, self.recovery_count), 3)

    def get_telemetry(self) -> Dict[str, object]:
        return {
            "risk_recovery_state": self.state,
            "risk_recovery_action": self.selected_action,
            "risk_recovery_count": self.recovery_count,
            "risk_recovery_success_rate": self.recovery_success_rate,
            "unnecessary_recovery_activations": self.unnecessary_activations,
            "recovery_collisions": self.recovery_collisions,
            "risk_shield_blocked": self.shield_blocked_count,
            "state_transitions_count": len(self.state_transitions),
        }
