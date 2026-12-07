"""
Phase 14: Adaptive Safety & Progress Controller for AIRA-NAV.

Balances safety, goal progress, predicted pedestrian behavior, adaptive speed,
intelligent waiting (with cooldown to prevent yield-brake-recovery loops),
and confidence-aware DQN/Planner coordination.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import config
from simulation.lidar import LidarScan
from simulation.predictive_avoidance import AvoidanceAdvisory


@dataclass
class AdaptiveDecision:
    use_yield: bool
    use_planner: bool
    speed_scale: float
    steering_bias: float
    reason: str


class AdaptiveSafetyProgressController:
    """Dynamically balances safety and forward progress without overly conservative stalls."""

    def __init__(
        self,
        enable_intelligent_waiting: bool = True,
        enable_adaptive_speed: bool = True,
        enable_progress_watchdog: bool = True,
    ) -> None:
        self.enable_intelligent_waiting = enable_intelligent_waiting
        self.enable_adaptive_speed = enable_adaptive_speed
        self.enable_progress_watchdog = enable_progress_watchdog

        self._yield_steps = 0
        self._yield_cooldown = 0
        self._planner_hold = 0
        self._no_progress_steps = 0
        self._last_wp_dist = float("inf")

    def reset(self) -> None:
        self._yield_steps = 0
        self._yield_cooldown = 0
        self._planner_hold = 0
        self._no_progress_steps = 0
        self._last_wp_dist = float("inf")

    def decide(
        self,
        lidar: LidarScan,
        advisory: AvoidanceAdvisory,
        dqn_confidence: float,
        goal_angle_err: float,
        wp_dist: float,
        goal_dist: float,
    ) -> AdaptiveDecision:
        if self._yield_cooldown > 0:
            self._yield_cooldown -= 1

        # 1. Progress watchdog: detect if DQN is drifting away from the next waypoint
        if wp_dist < self._last_wp_dist - 0.02:
            self._no_progress_steps = 0
        else:
            self._no_progress_steps += 1
        self._last_wp_dist = wp_dist

        # 2. Intelligent Waiting (justified by imminent approaching risk, bounded by cooldown)
        use_yield = False
        if self.enable_intelligent_waiting and self._yield_cooldown == 0:
            imminent = (
                advisory.recommended_behavior == "WAIT_FOR_PEDESTRIAN"
                and advisory.min_ttc < 0.72
                and advisory.min_separation < 0.68
            )
            if imminent:
                if self._yield_steps < 10:
                    self._yield_steps += 1
                    use_yield = True
                else:
                    # Exhausted patience: enter cooldown and steer/reroute around
                    self._yield_steps = 0
                    self._yield_cooldown = 25
            else:
                self._yield_steps = max(0, self._yield_steps - 1)

        if use_yield:
            return AdaptiveDecision(
                use_yield=True,
                use_planner=False,
                speed_scale=0.0,
                steering_bias=0.0,
                reason=advisory.explainable_reason,
            )

        # 3. Confidence-aware DQN vs Planner Assistance with adaptive early release
        stuck_progress = self.enable_progress_watchdog and self._no_progress_steps >= 8
        needs_planner = (
            dqn_confidence < 0.24
            or lidar.front_min < 0.68
            or stuck_progress
            or ((lidar.corridor_detected or lidar.narrow_passage) and abs(goal_angle_err) > 0.65)
        )
        if needs_planner and self._planner_hold <= 0:
            self._planner_hold = 8

        if self._planner_hold > 0:
            self._planner_hold -= 1
            if self._planner_hold <= 3 and lidar.front_min > 1.15 and abs(goal_angle_err) < 0.35 and dqn_confidence >= 0.24:
                self._planner_hold = 0

        use_planner = self._planner_hold > 0

        # 4. Adaptive Speed Control
        if self.enable_adaptive_speed:
            spd = 1.0
            if lidar.front_min < 1.15:
                spd = min(spd, max(0.32, (lidar.front_min - 0.35) / 0.80))
            if advisory.max_risk > 0.25:
                spd = min(spd, max(0.45, 1.0 - 0.55 * advisory.max_risk))
            if goal_dist < 1.2:
                spd = min(spd, max(0.45, goal_dist / 1.2))
            if abs(goal_angle_err) > 0.8:
                spd = min(spd, 0.65)
        else:
            spd = advisory.speed_scale

        return AdaptiveDecision(
            use_yield=False,
            use_planner=use_planner,
            speed_scale=max(0.28, min(1.0, spd)),
            steering_bias=advisory.steering_bias,
            reason=advisory.explainable_reason,
        )
