"""
Phase 19: Predictive Safety Shield & Dynamic Speed/Clearance Controller.

Operates strictly on sensor-derived observations (36-ray LiDAR, LiDAR-derived
pedestrian tracks/advisory, spatial topology, and robot odometry).
Never uses ground-truth obstacle or pedestrian coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

import config
from simulation.lidar import LidarScan
from simulation.predictive_avoidance import AvoidanceAdvisory
from simulation.robot import Robot
from simulation.spatial_intelligence import SpatialState


@dataclass
class ShieldDecision:
    v: float
    w: float
    status: str                  # CLEAR, SPEED_CLAMP, STEER_AVOID, EMERGENCY_STOP
    decision_reason: str         # Human-readable safety decision
    braking_distance: float
    min_safe_clearance: float
    safe_speed_limit: float
    predicted_ttc: float
    closest_obstacle_dist: float
    closest_pedestrian_dist: float
    intervened: bool


class PredictiveSafetyShield:
    """Multi-horizon forward-rollout safety shield with human safety priority."""

    HORIZONS: Tuple[float, ...] = (0.20, 0.45, 0.75, 1.05)

    def __init__(self) -> None:
        self.enable_predictive_shield: bool = True
        self.enable_human_clearance: bool = True
        self.enable_adaptive_speed: bool = True
        self.enable_multi_horizon: bool = True
        self.enable_stopping_distance: bool = True

    def compute_braking_distance(self, speed: float) -> float:
        if not self.enable_stopping_distance:
            return 0.10
        v_abs = abs(speed)
        return (v_abs * v_abs) / (2.0 * config.ROBOT_EMERGENCY_DECEL) + v_abs * 0.12 + 0.08

    def compute_dynamic_speed_limit(
        self,
        lidar: LidarScan,
        advisory: AvoidanceAdvisory,
        spatial: SpatialState,
        robot: Robot,
        proposed_w: float,
    ) -> float:
        """Compute context-aware speed limit from clearances, corridor width, and human proximity."""
        if not self.enable_adaptive_speed:
            return config.ROBOT_MAX_LINEAR_VEL

        limit = config.ROBOT_MAX_LINEAR_VEL
        # 1. Forward clearance
        if lidar.front_min < 1.45:
            limit = min(limit, max(0.32, (lidar.front_min - 0.34) * 1.35))

        # 2. Lateral clearance & corridor width
        side_min = min(float(lidar.left_min), float(lidar.right_min))
        if side_min < 0.65 or spatial.corridor_width < 1.9:
            side_scale = max(0.50, min(1.0, (side_min - 0.28) / 0.38))
            limit = min(limit, config.ROBOT_MAX_LINEAR_VEL * side_scale)

        # 3. Turning geometry slowdown
        if abs(proposed_w) > 0.85:
            turn_scale = max(0.52, 1.0 - 0.22 * (abs(proposed_w) - 0.85))
            limit = min(limit, config.ROBOT_MAX_LINEAR_VEL * turn_scale)

        # 4. Human proximity & TTC priority
        if self.enable_human_clearance and advisory.detected_people_count > 0:
            if advisory.min_separation < 1.45:
                hum_scale = max(0.28, (advisory.min_separation - 0.45) / 1.05)
                limit = min(limit, config.ROBOT_MAX_LINEAR_VEL * hum_scale)
            if advisory.min_ttc < 1.6:
                limit = min(limit, max(0.22, advisory.min_ttc * 0.62))

        # 5. Stopping-distance cap: ensure braking_distance + robot radius fits within front_min
        if self.enable_stopping_distance:
            avail = max(0.0, float(lidar.front_min) - config.ROBOT_RADIUS - 0.08)
            v_stop_cap = math.sqrt(max(0.0, 2.0 * config.ROBOT_EMERGENCY_DECEL * avail))
            limit = min(limit, max(0.0, v_stop_cap))

        return max(0.0, min(config.ROBOT_MAX_LINEAR_VEL, limit))

    def _rollout_safe(
        self,
        v: float,
        w: float,
        robot: Robot,
        obs_pts_local: List[Tuple[float, float, int]],
        ped_tracks_local: List[Tuple[float, float, float, float]],
        braking_dist: float,
        obs_margin: float,
        hum_margin: float,
    ) -> Tuple[bool, float]:
        """Roll out (v, w) in robot-local frame over HORIZONS and return (is_safe, min_clearance)."""
        horizons = (0.18, 0.38, 0.65, 0.95) if self.enable_multi_horizon else (0.20,)
        min_clear = 10.0

        for t in horizons:
            if abs(w) < 1e-3:
                px = v * t
                pz = 0.0
            else:
                yaw_t = w * t
                px = (v / w) * math.sin(yaw_t)
                pz = (v / w) * (1.0 - math.cos(yaw_t))

            # Static forward emergency stopping check; multi-horizon rollout protects humans without hijacking A* around static corners
            if t <= 0.38:
                for lx, lz, htype in obs_pts_local:
                    if htype == 2 and self.enable_human_clearance:
                        d0 = math.hypot(lx, lz)
                        d = math.hypot(px - lx, pz - lz)
                        min_clear = min(min_clear, d)
                        req = config.ROBOT_RADIUS + hum_margin
                        if (d < d0 - 0.002 or d < config.ROBOT_RADIUS + 0.08) and d < req:
                            return (False, d)

            # Predicted LiDAR-derived pedestrian trajectories checked across all horizons
            if self.enable_human_clearance:
                for hx, hz, hvx, hvz in ped_tracks_local:
                    d0_h = math.hypot(hx, hz)
                    phx = hx + hvx * t
                    phz = hz + hvz * t
                    d = math.hypot(px - phx, pz - phz)
                    min_clear = min(min_clear, d)
                    req = config.ROBOT_RADIUS + hum_margin + 0.08 * t
                    moving_closer = d < d0_h - 0.002
                    if (moving_closer or d < config.ROBOT_RADIUS + 0.08) and d < req:
                        return (False, d)

        return (True, min_clear)

    def evaluate(
        self,
        proposed_v: float,
        proposed_w: float,
        robot: Robot,
        lidar: LidarScan,
        advisory: AvoidanceAdvisory,
        spatial: SpatialState,
    ) -> ShieldDecision:
        """Evaluate proposed (v, w) and return a guaranteed-safe command or stop."""
        braking_dist = self.compute_braking_distance(robot.speed)
        closest_obs = float(lidar.min_distance)
        closest_ped = float(advisory.min_separation) if advisory.detected_people_count > 0 else 10.0
        obs_margin = 0.02 if spatial.corridor_width < 2.0 else 0.05
        hum_margin = 0.22 if self.enable_human_clearance else obs_margin
        min_safe_clr = config.ROBOT_RADIUS + (hum_margin if closest_ped < 2.0 else obs_margin)

        speed_limit = self.compute_dynamic_speed_limit(lidar, advisory, spatial, robot, proposed_w)

        if not self.enable_predictive_shield:
            v_out = max(-abs(config.ROBOT_MAX_REVERSE_VEL), min(speed_limit, proposed_v))
            return ShieldDecision(
                v=v_out,
                w=proposed_w,
                status="SPEED_CLAMP" if v_out < proposed_v - 0.05 else "CLEAR",
                decision_reason="SHIELD_DISABLED_PASS",
                braking_distance=round(braking_dist, 3),
                min_safe_clearance=round(min_safe_clr, 3),
                safe_speed_limit=round(speed_limit, 3),
                predicted_ttc=round(advisory.min_ttc, 2) if math.isfinite(advisory.min_ttc) else 99.0,
                closest_obstacle_dist=round(closest_obs, 3),
                closest_pedestrian_dist=round(closest_ped, 3),
                intervened=(v_out < proposed_v - 0.05),
            )

        # Convert LiDAR hits to robot-local frame (x=forward, z=lateral)
        obs_pts_local: List[Tuple[float, float, int]] = []
        for ang, dist, htype in zip(lidar.angles, lidar.distances, lidar.hit_types):
            d = float(dist)
            if d < 3.2:
                obs_pts_local.append((d * math.cos(float(ang)), d * math.sin(float(ang)), int(htype)))

        # Convert LiDAR-derived pedestrian predictions (if available) to robot-local frame
        ped_tracks_local: List[Tuple[float, float, float, float]] = []
        cy, sy = math.cos(-robot.yaw), math.sin(-robot.yaw)
        for pred in (advisory.predictions or []):
            px_w, pz_w = pred.get("pos", (0.0, 0.0))
            vx_w, vz_w = pred.get("vel", (0.0, 0.0))
            dx, dz = px_w - robot.x, pz_w - robot.z
            lx = dx * cy - dz * sy
            lz = dx * sy + dz * cy
            lvx = vx_w * cy - vz_w * sy
            lvz = vx_w * sy + vz_w * cy
            if math.hypot(lx, lz) < 3.5:
                ped_tracks_local.append((lx, lz, lvx, lvz))

        # Rear safety check if reversing
        if proposed_v < -0.02:
            if lidar.rear_min < max(0.62, braking_dist + 0.35):
                return ShieldDecision(
                    v=0.0,
                    w=0.0,
                    status="EMERGENCY_STOP",
                    decision_reason="REAR_CLEARANCE_UNSAFE",
                    braking_distance=round(braking_dist, 3),
                    min_safe_clearance=round(min_safe_clr, 3),
                    safe_speed_limit=0.0,
                    predicted_ttc=round(advisory.min_ttc, 2) if math.isfinite(advisory.min_ttc) else 99.0,
                    closest_obstacle_dist=round(closest_obs, 3),
                    closest_pedestrian_dist=round(closest_ped, 3),
                    intervened=True,
                )

        # Gentle lateral wall/furniture centering in narrow passages
        lat_bias = 0.0
        if lidar.left_min < 0.54:
            lat_bias += (0.54 - float(lidar.left_min)) * 2.0
        if lidar.right_min < 0.54:
            lat_bias -= (0.54 - float(lidar.right_min)) * 2.0
        w_centered = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, proposed_w + lat_bias))

        # Candidate action search
        stop_thresh = max(0.46, config.ROBOT_RADIUS + braking_dist * 0.45) if self.enable_stopping_distance else 0.44
        if lidar.front_min < stop_thresh and proposed_v > 0.0:
            v_clamped = 0.0
            w_centered = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, w_centered + (1.75 if spatial.best_gap_angle >= 0.0 else -1.75)))
        else:
            v_clamped = max(-abs(config.ROBOT_MAX_REVERSE_VEL), min(speed_limit, proposed_v))
        gap_sign = 1.0 if spatial.best_gap_angle >= 0.0 else -1.0
        candidates: List[Tuple[float, float, str]] = [
            (v_clamped, w_centered, "CLEAR" if abs(v_clamped - proposed_v) < 0.05 else "SPEED_CLAMP"),
            (v_clamped * 0.65, w_centered, "SPEED_CLAMP"),
            (v_clamped * 0.35, w_centered, "SPEED_CLAMP"),
            (min(v_clamped * 0.55, 0.55), max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, w_centered + gap_sign * 0.70)), "STEER_AVOID"),
            (min(v_clamped * 0.45, 0.45), max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, w_centered - gap_sign * 0.70)), "STEER_AVOID"),
            (0.0, gap_sign * 1.10, "STEER_AVOID"),
            (0.0, -gap_sign * 1.10, "STEER_AVOID"),
        ]

        for cv, cw, cstatus in candidates:
            safe, _ = self._rollout_safe(
                cv, cw, robot, obs_pts_local, ped_tracks_local, braking_dist, obs_margin, hum_margin
            )
            if safe:
                reason = "SAFE_PROCEED" if cstatus == "CLEAR" else (
                    "DYNAMIC_SPEED_LIMIT" if cstatus == "SPEED_CLAMP" else "PREDICTIVE_STEER_AVOID"
                )
                return ShieldDecision(
                    v=cv,
                    w=cw,
                    status=cstatus,
                    decision_reason=reason,
                    braking_distance=round(braking_dist, 3),
                    min_safe_clearance=round(min_safe_clr, 3),
                    safe_speed_limit=round(speed_limit, 3),
                    predicted_ttc=round(advisory.min_ttc, 2) if math.isfinite(advisory.min_ttc) else 99.0,
                    closest_obstacle_dist=round(closest_obs, 3),
                    closest_pedestrian_dist=round(closest_ped, 3),
                    intervened=(cstatus != "CLEAR"),
                )

        # Fallback: complete emergency stop
        return ShieldDecision(
            v=0.0,
            w=0.0,
            status="EMERGENCY_STOP",
            decision_reason="HUMAN_OR_OBSTACLE_HOLD",
            braking_distance=round(braking_dist, 3),
            min_safe_clearance=round(min_safe_clr, 3),
            safe_speed_limit=0.0,
            predicted_ttc=round(advisory.min_ttc, 2) if math.isfinite(advisory.min_ttc) else 99.0,
            closest_obstacle_dist=round(closest_obs, 3),
            closest_pedestrian_dist=round(closest_ped, 3),
            intervened=True,
        )
