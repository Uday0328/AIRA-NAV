"""
Autonomous Recovery Controller for AIRA-NAV (Phase 18: Intelligent Recovery).

Detects and recovers from:
- Stagnation / stuck situations
- Oscillation (repeated left/right turning without progress)
- Dead ends (storing failed cells in dead-end memory)
- Collision-lock / brake-lock / narrow-passage blockages

Phase 18 upgrades:
- Tracks recovery history (locations, escape directions, failed maneuvers,
  duration, and meaningful progress between consecutive recoveries).
- Never repeats the same failed maneuver at the same location.
- Never reverses blindly into rear obstacles or approaching pedestrians.
- Escalates across situation-dependent maneuvers (SAFE_TURN, REVERSE_TURN,
  GAP_ESCAPE, BACKTRACK, REPLAN_NUDGE) and exposes rich recovery telemetry.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import config
from simulation.lidar import LidarScan
from simulation.robot import Robot


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RecoveryAttemptRecord:
    sim_time: float
    x: float
    z: float
    reason: str
    maneuver: str
    escape_yaw: float
    rear_min: float
    front_min: float


@dataclass
class RecoveryController:
    cell_size: float = 0.65
    active: bool = False
    reason: str = ""
    phase: str = "NONE"  # "REVERSE", "TURN", "ADVANCE", "NONE"
    phase_timer: float = 0.0
    target_escape_yaw: float = 0.0
    recovery_count: int = 0
    needs_replan: bool = False

    # Phase 18/19/20 recovery-history & safety fields
    enable_safety_checks: bool = True
    current_maneuver: str = "NONE"
    shield_blocked_count: int = 0
    recovery_successes: int = 0
    prev_failed_action: str = "NONE"
    recovery_attempt_here: int = 0
    recovery_duration: float = 0.0
    recovery_progress: float = 0.0
    repeated_recovery_warning: bool = False

    _pos_history: deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=120))
    _action_history: deque[int] = field(default_factory=lambda: deque(maxlen=config.OSCILLATION_HISTORY_LEN))
    _visit_counts: Dict[Tuple[int, int], int] = field(default_factory=dict)
    dead_end_cells: Set[Tuple[int, int]] = field(default_factory=set)
    _collision_streak: int = 0
    _brake_streak: int = 0
    _last_recovery_time: float = -10.0

    _recovery_history: deque[RecoveryAttemptRecord] = field(default_factory=lambda: deque(maxlen=16))
    _recovery_start_pos: Optional[Tuple[float, float]] = None
    _recovery_start_time: float = 0.0
    _last_safe_pose: Optional[Tuple[float, float, float]] = None
    _yielding_streak: int = 0

    def reset(self) -> None:
        self.active = False
        self.reason = ""
        self.phase = "NONE"
        self.phase_timer = 0.0
        self.needs_replan = False
        self.current_maneuver = "NONE"
        self.prev_failed_action = "NONE"
        self.recovery_attempt_here = 0
        self.recovery_duration = 0.0
        self.recovery_progress = 0.0
        self.repeated_recovery_warning = False
        self.shield_blocked_count = 0
        self.recovery_successes = 0
        self._collision_streak = 0
        self._brake_streak = 0
        self._last_recovery_time = -10.0
        self._yielding_streak = 0
        self._pos_history.clear()
        self._action_history.clear()
        self._visit_counts.clear()
        self.dead_end_cells.clear()
        self._recovery_history.clear()
        self._recovery_start_pos = None
        self._recovery_start_time = 0.0
        self._last_safe_pose = None

    def _cell(self, x: float, z: float) -> Tuple[int, int]:
        return (int(round(x / self.cell_size)), int(round(z / self.cell_size)))

    def get_revisit_density(self, x: float, z: float) -> float:
        c = self._cell(x, z)
        cnt = self._visit_counts.get(c, 0)
        return min(1.0, cnt / 35.0)

    def is_near_dead_end(self, x: float, z: float) -> bool:
        return self._cell(x, z) in self.dead_end_cells

    def update_telemetry(
        self,
        robot: Robot,
        sim_time: float,
        action_idx: int,
        collided: bool = False,
        is_yielding: bool = False,
    ) -> None:
        self._pos_history.append((sim_time, robot.x, robot.z))
        self._action_history.append(action_idx)
        c = self._cell(robot.x, robot.z)
        self._visit_counts[c] = self._visit_counts.get(c, 0) + 1

        if is_yielding:
            self._yielding_streak += 1
        else:
            self._yielding_streak = 0

        if collided:
            self._collision_streak += 1
        else:
            self._collision_streak = max(0, self._collision_streak - 1)

        if not is_yielding and (action_idx == 6 or robot.speed < 0.04):
            self._brake_streak += 1
        else:
            self._brake_streak = max(0, self._brake_streak - 2)

        # Record last safe pose when moving cleanly without collisions or recovery
        if not self.active and not collided and robot.speed > 0.25 and not is_yielding:
            if self._last_safe_pose is None or math.hypot(robot.x - self._last_safe_pose[0], robot.z - self._last_safe_pose[1]) > 0.9:
                self._last_safe_pose = (robot.x, robot.z, robot.yaw)

        if self.active and self._recovery_start_pos is not None:
            self.recovery_duration = max(0.0, sim_time - self._recovery_start_time)
            self.recovery_progress = math.hypot(
                robot.x - self._recovery_start_pos[0],
                robot.z - self._recovery_start_pos[1],
            )

    def _select_best_escape_yaw(self, robot: Robot, lidar: LidarScan, avoid_yaw: Optional[float] = None) -> float:
        """Find the widest LiDAR sector that avoids any previously failed escape yaw."""
        best_score = -1e9
        best_rel = float(lidar.free_space_angle)
        n = len(lidar.distances)
        for i in range(n):
            # Local 3-ray minimum clearance
            d_min = min(
                float(lidar.distances[(i - 1) % n]),
                float(lidar.distances[i]),
                float(lidar.distances[(i + 1) % n]),
            )
            rel = float(lidar.angles[i])
            cand_yaw = _wrap_angle(robot.yaw + rel)
            score = d_min
            # Slightly prefer forward-hemisphere escapes unless blocked
            score += 0.25 * math.cos(rel)
            if avoid_yaw is not None:
                yaw_diff = abs(_wrap_angle(cand_yaw - avoid_yaw))
                if yaw_diff < 0.85:
                    score -= 1.5
            if score > best_score:
                best_score = score
                best_rel = rel
        return _wrap_angle(robot.yaw + best_rel)

    def check_and_trigger(self, robot: Robot, lidar: LidarScan, sim_time: float, is_yielding: bool = False) -> bool:
        """Detect stagnation, oscillation, collision-lock, brake-lock, or dead-end trap."""
        if self.active:
            return True
        if sim_time - self._last_recovery_time < 1.3:
            return False

        # 0. Collision-streak or brake-lock detection
        if self._collision_streak >= 4:
            self._collision_streak = 0
            self._last_recovery_time = sim_time
            self._start_recovery(robot, lidar, "COLLISION_LOCK", sim_time)
            return True

        if self._brake_streak >= 22:
            self._brake_streak = 0
            self._last_recovery_time = sim_time
            self._start_recovery(robot, lidar, "BRAKE_LOCK", sim_time)
            return True

        # 1. Stagnation detection (suppress brief stagnation while legitimately yielding to a pedestrian)
        stagnation_window = 3.8 if is_yielding else 2.2
        if len(self._pos_history) >= 16:
            oldest_t, ox, oz = self._pos_history[0]
            if sim_time - oldest_t >= stagnation_window:
                moved = math.hypot(robot.x - ox, robot.z - oz)
                if moved < 0.24:
                    self._last_recovery_time = sim_time
                    self._start_recovery(robot, lidar, "STAGNATION", sim_time)
                    return True

        # 2. Oscillation detection (alternating Left/Right turns)
        if len(self._action_history) >= config.OSCILLATION_HISTORY_LEN:
            turns = list(self._action_history)
            osc_pairs = sum(
                1
                for i in range(len(turns) - 1)
                if {turns[i], turns[i + 1]} in ({1, 2}, {3, 4})
            )
            if osc_pairs >= 5:
                self._last_recovery_time = sim_time
                self._start_recovery(robot, lidar, "OSCILLATION", sim_time)
                return True

        # 3. Dead-end / narrow blockage trap
        if lidar.front_min < 0.55 and lidar.left_min < 0.65 and lidar.right_min < 0.65:
            self._last_recovery_time = sim_time
            self._start_recovery(robot, lidar, "DEAD_END", sim_time)
            return True

        return False

    def _start_recovery(self, robot: Robot, lidar: LidarScan, reason: str, sim_time: float = 0.0) -> None:
        self.active = True
        self.reason = reason
        self.recovery_count += 1
        self.needs_replan = True
        self._recovery_start_pos = (robot.x, robot.z)
        self._recovery_start_time = sim_time
        self.recovery_duration = 0.0
        self.recovery_progress = 0.0
        self.dead_end_cells.add(self._cell(robot.x, robot.z))

        # Check meaningful progress since last recovery
        prev_avoid_yaw: Optional[float] = None
        if self._recovery_history:
            last = self._recovery_history[-1]
            dist_since_last = math.hypot(robot.x - last.x, robot.z - last.z)
            self.recovery_progress = dist_since_last
            if dist_since_last < 0.75 and (sim_time - last.sim_time) < 16.0:
                self.recovery_attempt_here += 1
                self.prev_failed_action = last.maneuver
                prev_avoid_yaw = last.escape_yaw
            else:
                self.recovery_attempt_here = 1
                self.prev_failed_action = "NONE"
        else:
            self.recovery_attempt_here = 1
            self.prev_failed_action = "NONE"

        self.repeated_recovery_warning = self.recovery_attempt_here >= 2

        # Choose situation-dependent recovery maneuver without repeating a failed one
        rear_safe = lidar.rear_min > 0.58
        if self.recovery_attempt_here >= 3 and self._last_safe_pose is not None and self.prev_failed_action != "BACKTRACK":
            self.current_maneuver = "BACKTRACK"
            self.target_escape_yaw = math.atan2(
                self._last_safe_pose[1] - robot.z,
                self._last_safe_pose[0] - robot.x,
            )
            self.phase = "TURN"
            self.phase_timer = config.RECOVERY_TURN_SEC * 1.15
        elif self.recovery_attempt_here >= 2 and self.prev_failed_action != "GAP_ESCAPE":
            self.current_maneuver = "GAP_ESCAPE"
            self.target_escape_yaw = self._select_best_escape_yaw(robot, lidar, avoid_yaw=prev_avoid_yaw)
            self.phase = "TURN"
            self.phase_timer = config.RECOVERY_TURN_SEC
        elif rear_safe and self.prev_failed_action != "REVERSE_TURN" and reason in ("COLLISION_LOCK", "DEAD_END", "STAGNATION"):
            self.current_maneuver = "REVERSE_TURN"
            self.target_escape_yaw = self._select_best_escape_yaw(robot, lidar, avoid_yaw=prev_avoid_yaw)
            self.phase = "REVERSE"
            self.phase_timer = min(0.55, config.RECOVERY_REVERSE_SEC)
        else:
            self.current_maneuver = "SAFE_TURN"
            self.target_escape_yaw = self._select_best_escape_yaw(robot, lidar, avoid_yaw=prev_avoid_yaw)
            self.phase = "TURN"
            self.phase_timer = config.RECOVERY_TURN_SEC

        # On repeated recovery at same spot, also mark the cell ahead as dead-end so planner reroutes
        if self.repeated_recovery_warning:
            fx = robot.x + 0.65 * math.cos(robot.yaw)
            fz = robot.z + 0.65 * math.sin(robot.yaw)
            self.dead_end_cells.add(self._cell(fx, fz))

        self._recovery_history.append(
            RecoveryAttemptRecord(
                sim_time=sim_time,
                x=robot.x,
                z=robot.z,
                reason=reason,
                maneuver=self.current_maneuver,
                escape_yaw=self.target_escape_yaw,
                rear_min=float(lidar.rear_min),
                front_min=float(lidar.front_min),
            )
        )
        self._pos_history.clear()
        self._action_history.clear()

    def _rear_human_near(self, lidar: LidarScan, dist_thresh: float = 1.25) -> bool:
        for ang, dist, htype in zip(lidar.angles, lidar.distances, lidar.hit_types):
            if int(htype) == 2 and abs(float(ang)) > 2.05 and float(dist) < dist_thresh:
                return True
        return False

    def _front_human_near(self, lidar: LidarScan, dist_thresh: float = 0.95) -> bool:
        for ang, dist, htype in zip(lidar.angles, lidar.distances, lidar.hit_types):
            if int(htype) == 2 and abs(float(ang)) < 0.75 and float(dist) < dist_thresh:
                return True
        return False

    def step_recovery(self, robot: Robot, lidar: LidarScan, dt: float) -> Tuple[float, float]:
        """Return (target_v, target_w) for the active recovery manoeuvre with Phase 19 safety checks."""
        self.phase_timer -= dt
        self.recovery_duration += dt
        if self._recovery_start_pos is not None:
            self.recovery_progress = math.hypot(
                robot.x - self._recovery_start_pos[0],
                robot.z - self._recovery_start_pos[1],
            )

        braking_dist = (robot.speed * robot.speed) / (2.0 * config.ROBOT_EMERGENCY_DECEL) + 0.12

        if self.phase == "REVERSE":
            rear_unsafe = self.enable_safety_checks and (
                lidar.rear_min < max(0.55, braking_dist + 0.32) or self._rear_human_near(lidar)
            )
            if self.phase_timer <= 0.0 or lidar.rear_min < 0.48 or rear_unsafe:
                self.phase = "TURN"
                self.phase_timer = config.RECOVERY_TURN_SEC
                self.target_escape_yaw = self._select_best_escape_yaw(robot, lidar)
                return (0.0, 0.0)
            return (config.ROBOT_MAX_REVERSE_VEL * 0.75, 0.20)

        if self.phase == "TURN":
            err = _wrap_angle(self.target_escape_yaw - robot.yaw)
            if self.enable_safety_checks and min(float(lidar.left_min), float(lidar.right_min)) < 0.36:
                # Too tight to sweep-turn safely: hold until clear or gently pivot away from closer wall
                if self.phase_timer <= 0.0:
                    self.active = False
                    self.phase = "NONE"
                    self.reason = ""
                    self.needs_replan = True
                    return (0.0, 0.0)
                if lidar.front_min > 0.62 and not self._front_human_near(lidar):
                    return (0.18, 0.45 if lidar.left_min > lidar.right_min else -0.45)
                return (0.0, 0.0)

            if self.phase_timer <= 0.0 or abs(err) < 0.22:
                front_safe = lidar.front_min > 0.62 and (not self.enable_safety_checks or not self._front_human_near(lidar))
                if front_safe:
                    self.phase = "ADVANCE"
                    self.phase_timer = 0.45
                    return (0.40, 0.0)
                self.active = False
                self.phase = "NONE"
                self.reason = ""
                self.needs_replan = True
                return (0.0, 0.0)
            w = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, 2.1 * err))
            v = 0.08 if (lidar.front_min > 0.60 and not self._front_human_near(lidar)) else 0.0
            return (v, w)

        if self.phase == "ADVANCE":
            front_unsafe = self.enable_safety_checks and (lidar.front_min < 0.56 or self._front_human_near(lidar))
            if self.phase_timer <= 0.0 or lidar.front_min < 0.48 or front_unsafe:
                self.active = False
                self.phase = "NONE"
                self.reason = ""
                self.needs_replan = True
                return (0.0, 0.0)
            err = _wrap_angle(self.target_escape_yaw - robot.yaw)
            w = max(-1.1, min(1.1, 1.4 * err))
            return (0.45, w)

        self.active = False
        return (0.0, 0.0)

    def record_shield_block(self) -> None:
        self.shield_blocked_count += 1

    def record_recovery_outcome(self, moved_dist: float) -> None:
        if moved_dist >= 0.35:
            self.recovery_successes += 1

    @property
    def recovery_success_rate(self) -> float:
        if self.recovery_count == 0:
            return 1.0
        return round(self.recovery_successes / max(1, self.recovery_count), 3)

    def get_telemetry(self) -> Dict[str, object]:
        return {
            "recovery_active": self.active,
            "recovery_reason": self.reason or "NONE",
            "recovery_maneuver": self.current_maneuver,
            "recovery_count": self.recovery_count,
            "recovery_attempt": self.recovery_attempt_here,
            "prev_failed_action": self.prev_failed_action,
            "recovery_duration": round(self.recovery_duration, 2),
            "recovery_progress": round(self.recovery_progress, 2),
            "escape_direction_deg": round(math.degrees(self.target_escape_yaw), 1),
            "repeated_recovery_warning": self.repeated_recovery_warning,
            "shield_blocked_count": self.shield_blocked_count,
            "recovery_success_rate": self.recovery_success_rate,
        }
