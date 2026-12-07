"""
Phase 13: Predictive Human Intelligence & Socially Aware Avoidance for AIRA-NAV.

Implements LiDAR-only short-term tracking, multi-horizon trajectory prediction
(0.5s, 1.0s, 2.0s, 3.0s), 9-class human behavior classification, group-aware
navigation, adaptive social personal space, doorway occupancy estimation, and
ablation toggles (prediction, groups, social_space).

No hidden ground-truth positions or velocities are used in evaluate_from_lidar().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import config
from simulation.robot import Robot

PREDICTION_HORIZONS = (0.5, 1.0, 2.0, 3.0)


@dataclass
class LidarTrack:
    track_id: int
    x: float
    z: float
    vx: float = 0.0
    vz: float = 0.0
    ax: float = 0.0
    az: float = 0.0
    yaw: float = 0.0
    yaw_rate: float = 0.0
    age: int = 1
    missed: int = 0
    behavior: str = "STATIONARY"
    group_id: int = -1


@dataclass
class AvoidanceAdvisory:
    max_risk: float
    min_ttc: float
    min_separation: float
    collision_prob: float
    speed_scale: float
    steering_bias: float
    recommended_behavior: str = "PROCEED"
    explainable_reason: str = "SAFE PASSAGE AVAILABLE — RESUMING"
    estimated_wait_sec: float = 0.0
    detected_people_count: int = 0
    group_count: int = 0
    doorway_occupied: bool = False
    request_reroute: bool = False
    predictions: List[Dict] = field(default_factory=list)


class PredictiveAvoidance:
    """LiDAR-only multi-horizon predictor, behavior classifier, and social navigator."""

    def __init__(
        self,
        horizon_sec: float = 3.0,
        enable_prediction: bool = True,
        enable_groups: bool = True,
        enable_social_space: bool = True,
        social_space_base: float = 0.55,
    ) -> None:
        self.horizon_sec = horizon_sec
        self.enable_prediction = enable_prediction
        self.enable_groups = enable_groups
        self.enable_social_space = enable_social_space
        self.social_space_base = social_space_base

        self._tracks: Dict[int, LidarTrack] = {}
        self._next_track_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    @staticmethod
    def _cluster_lidar_hits(
        robot: Robot,
        angles: object,
        distances: object,
        hit_types: object,
    ) -> List[Tuple[float, float]]:
        """Group adjacent dynamic LiDAR rays (< 0.45m apart) into distinct agent centroids."""
        pts: List[Tuple[float, float]] = []
        for ang, dist, ht in zip(angles, distances, hit_types):
            if dist < config.LIDAR_MAX_RANGE - 0.1 and ht >= 2:
                pts.append((robot.x + float(dist) * math.cos(float(ang)), robot.z + float(dist) * math.sin(float(ang))))

        clusters: List[Tuple[float, float]] = []
        used = [False] * len(pts)
        for i, (px, pz) in enumerate(pts):
            if used[i]:
                continue
            used[i] = True
            sx, sz, cnt = px, pz, 1
            for j in range(i + 1, len(pts)):
                if not used[j] and (pts[j][0] - px) ** 2 + (pts[j][1] - pz) ** 2 < 0.45 ** 2:
                    used[j] = True
                    sx += pts[j][0]
                    sz += pts[j][1]
                    cnt += 1
            clusters.append((sx / cnt, sz / cnt))
        return clusters

    def _update_tracks(self, clusters: List[Tuple[float, float]], dt: float) -> List[LidarTrack]:
        matched_tracks = set()
        for cx, cz in clusters:
            best_tid = None
            best_d2 = 0.55 * 0.55
            for tid, tr in self._tracks.items():
                if tid in matched_tracks:
                    continue
                d2 = (cx - tr.x) ** 2 + (cz - tr.z) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_tid = tid

            if best_tid is not None and dt > 1e-4:
                tr = self._tracks[best_tid]
                raw_vx = max(-2.5, min(2.5, (cx - tr.x) / dt))
                raw_vz = max(-2.5, min(2.5, (cz - tr.z) / dt))
                alpha = 0.45
                nvx = (1.0 - alpha) * tr.vx + alpha * raw_vx
                nvz = (1.0 - alpha) * tr.vz + alpha * raw_vz
                tr.ax = max(-3.0, min(3.0, (nvx - tr.vx) / dt))
                tr.az = max(-3.0, min(3.0, (nvz - tr.vz) / dt))
                tr.vx, tr.vz = nvx, nvz
                tr.x, tr.z = cx, cz
                spd = math.hypot(nvx, nvz)
                if spd > 0.15:
                    nyaw = math.atan2(nvz, nvx)
                    dyaw = (nyaw - tr.yaw + math.pi) % (2.0 * math.pi) - math.pi
                    tr.yaw_rate = dyaw / dt
                    tr.yaw = nyaw
                else:
                    tr.yaw_rate = 0.0
                tr.age += 1
                tr.missed = 0
                matched_tracks.add(best_tid)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = LidarTrack(track_id=tid, x=cx, z=cz)
                matched_tracks.add(tid)

        # Prune stale tracks
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_tracks:
                tr.missed += 1
                if tr.missed > 4:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return [tr for tr in self._tracks.values() if tr.missed == 0]

    @staticmethod
    def _classify_behavior(
        tr: LidarTrack,
        robot: Robot,
        in_narrow: bool,
    ) -> Tuple[str, float]:
        """Classify human/obstacle movement pattern and return (behavior, approach_rate)."""
        dx, dz = tr.x - robot.x, tr.z - robot.z
        dist = max(1e-4, math.hypot(dx, dz))
        spd = math.hypot(tr.vx, tr.vz)

        if spd < 0.16:
            if in_narrow and dist < 1.85:
                return ("BLOCKING_DOORWAY", 0.0)
            return ("STATIONARY", 0.0)

        approach_rate = -(tr.vx * dx + tr.vz * dz) / dist
        rob_vx = math.cos(robot.yaw)
        rob_vz = math.sin(robot.yaw)
        align_dot = (tr.vx * rob_vx + tr.vz * rob_vz) / spd

        if abs(tr.yaw_rate) > 1.35:
            return ("TURNING_SUDDENLY", approach_rate)
        if in_narrow and dist < 2.2:
            return ("ROOM_TRANSITION", approach_rate)
        if approach_rate > 0.30:
            return ("APPROACHING", approach_rate)
        if approach_rate < -0.25:
            return ("MOVING_AWAY", approach_rate)
        if abs(align_dot) > 0.72:
            return ("PARALLEL", approach_rate)
        return ("CROSSING", approach_rate)

    def _detect_groups(self, tracks: List[LidarTrack]) -> int:
        if not self.enable_groups or len(tracks) < 2:
            for tr in tracks:
                tr.group_id = -1
            return 0
        gid = 0
        for tr in tracks:
            tr.group_id = -1
        for i, a in enumerate(tracks):
            if a.group_id != -1:
                continue
            members = [a]
            for j in range(i + 1, len(tracks)):
                b = tracks[j]
                if (a.x - b.x) ** 2 + (a.z - b.z) ** 2 <= 1.25 ** 2:
                    sa, sb = math.hypot(a.vx, a.vz), math.hypot(b.vx, b.vz)
                    if sa < 0.15 and sb < 0.15:
                        members.append(b)
                    elif sa > 0.15 and sb > 0.15:
                        if (a.vx * b.vx + a.vz * b.vz) / (sa * sb) > 0.45:
                            members.append(b)
            if len(members) >= 2:
                for m in members:
                    m.group_id = gid
                    m.behavior = "GROUP_WALKING"
                gid += 1
        return gid

    def evaluate_from_lidar(
        self,
        robot: Robot,
        angles: object,
        distances: object,
        hit_types: object,
        dt: float,
        in_narrow: bool = False,
    ) -> AvoidanceAdvisory:
        """Estimate multi-horizon trajectories, behaviors, and social avoidance purely from LiDAR."""
        clusters = self._cluster_lidar_hits(robot, angles, distances, hit_types)
        tracks = self._update_tracks(clusters, dt)
        group_count = self._detect_groups(tracks)

        predictions: List[Dict] = []
        max_risk = 0.0
        min_ttc = float("inf")
        min_sep = float("inf")
        steering_bias = 0.0
        doorway_occupied = False
        crossing_detected = False
        group_blocking = False

        rvx = robot.linear_vel * math.cos(robot.yaw)
        rvz = robot.linear_vel * math.sin(robot.yaw)

        # Adaptive personal-space buffer
        social_buf = (
            self.social_space_base + 0.35 * robot.speed
            if self.enable_social_space
            else 0.45
        )

        for tr in tracks:
            dx, dz = tr.x - robot.x, tr.z - robot.z
            dist = math.hypot(dx, dz)
            min_sep = min(min_sep, max(0.0, dist - robot.radius))

            beh, approach_rate = self._classify_behavior(tr, robot, in_narrow)
            if tr.group_id >= 0:
                beh = "GROUP_WALKING"
                if dist < 2.4:
                    group_blocking = True
            tr.behavior = beh
            if beh in ("BLOCKING_DOORWAY", "ROOM_TRANSITION") and dist < 2.0:
                doorway_occupied = True
            if beh == "CROSSING" and dist < 2.8:
                crossing_detected = True

            # Multi-horizon prediction (0.5s, 1.0s, 2.0s, 3.0s) with damped acceleration
            if self.enable_prediction:
                pts = [
                    (
                        tr.x + tr.vx * h + 0.25 * tr.ax * (h * min(h, 1.0)),
                        tr.z + tr.vz * h + 0.25 * tr.az * (h * min(h, 1.0)),
                    )
                    for h in PREDICTION_HORIZONS
                ]
                rel_vx, rel_vz = rvx - tr.vx, rvz - tr.vz
            else:
                pts = [(tr.x, tr.z)]
                rel_vx, rel_vz = rvx, rvz

            rel_sq = rel_vx * rel_vx + rel_vz * rel_vz
            ttc = float("inf")
            if rel_sq > 1e-4:
                t_cpa = max(0.0, min(self.horizon_sec, (dx * rel_vx + dz * rel_vz) / rel_sq))
                cpa = math.hypot(dx - rel_vx * t_cpa, dz - rel_vz * t_cpa)
                if cpa < robot.radius + 0.48:
                    ttc = t_cpa

            motion_factor = 0.30 if beh == "MOVING_AWAY" else (0.70 if beh == "STATIONARY" else 1.0)
            dist_risk = (social_buf + 0.55 - dist) / (social_buf + 0.55) if dist < (social_buf + 0.55) else 0.0
            ttc_risk = (config.TTC_CAUTION_SEC - ttc) / config.TTC_CAUTION_SEC if ttc < config.TTC_CAUTION_SEC else 0.0
            risk = max(0.0, min(1.0, max(dist_risk, ttc_risk) * motion_factor))

            if risk > max_risk:
                max_risk = risk
            if ttc < min_ttc and beh != "MOVING_AWAY":
                min_ttc = ttc

            rel_ang = (math.atan2(dz, dx) - robot.yaw + math.pi) % (2.0 * math.pi) - math.pi
            if risk > 0.20 and abs(rel_ang) < math.pi * 0.72:
                # Social rule: steer behind crossing pedestrians or away from approaching tracks
                steering_bias += (-1.0 if rel_ang > 0.0 else 1.0) * risk * (1.75 if self.enable_social_space else 1.25)

            cpa_t = min(ttc, 1.0) if ttc < 10.0 else 0.5
            predictions.append({
                "id": f"trk_{tr.track_id}",
                "kind": "lidar_track",
                "behavior": beh,
                "group_id": tr.group_id,
                "future_positions": [(tr.x, tr.z)] + pts,
                "conflict_point": (tr.x + tr.vx * cpa_t, tr.z + tr.vz * cpa_t),
                "conflict_radius": 0.45,
                "ttc": ttc,
                "cpa_dist": dist,
                "risk": risk,
            })

        steering_bias = max(-2.0, min(2.0, steering_bias))
        est_wait = 0.0
        req_reroute = False

        if doorway_occupied and min_sep < 0.65:
            speed_scale, behavior = 0.0, "WAIT_FOR_PEDESTRIAN"
            reason = "DOORWAY OCCUPIED — WAITING"
            est_wait = 0.9
        elif group_blocking and self.enable_groups and min_sep < 0.95:
            speed_scale, behavior = 0.55, "SLOW_DOWN"
            reason = "GROUP DETECTED — ALTERNATIVE ROUTE"
            req_reroute = True
            est_wait = 0.8
        elif min_ttc < 0.65 and min_sep < 0.55 and max_risk > 0.72:
            speed_scale, behavior = 0.0, "WAIT_FOR_PEDESTRIAN"
            reason = "WAITING FOR PEDESTRIAN"
            est_wait = max(0.4, min_ttc)
        elif crossing_detected and max_risk > 0.35:
            speed_scale, behavior = 0.55, ("STEER_LEFT" if steering_bias < -0.2 else "STEER_RIGHT")
            reason = "PERSON CROSSING — REDUCING SPEED"
        elif max_risk > 0.80 and min_sep < 0.50:
            speed_scale, behavior = 0.20, "EMERGENCY_STOP"
            reason = "WAITING FOR PEDESTRIAN"
        elif max_risk > 0.40:
            speed_scale, behavior = 0.65, ("STEER_LEFT" if steering_bias < -0.2 else "STEER_RIGHT")
            reason = "PERSON CROSSING — REDUCING SPEED"
        elif max_risk > 0.18:
            speed_scale, behavior = 0.85, "SLOW_DOWN"
            reason = "PERSON CROSSING — REDUCING SPEED"
        else:
            speed_scale, behavior = 1.0, "PROCEED"
            reason = "SAFE PASSAGE AVAILABLE — RESUMING"

        return AvoidanceAdvisory(
            max_risk=max_risk,
            min_ttc=min_ttc,
            min_separation=min_sep if min_sep < 100.0 else 10.0,
            collision_prob=max_risk,
            speed_scale=speed_scale,
            steering_bias=steering_bias,
            recommended_behavior=behavior,
            explainable_reason=reason,
            estimated_wait_sec=round(est_wait, 2),
            detected_people_count=len(tracks),
            group_count=group_count,
            doorway_occupied=doorway_occupied,
            request_reroute=req_reroute,
            predictions=predictions,
        )

    def evaluate(
        self,
        robot: Robot,
        humans: Iterable[object],
        dynamic_obstacles: Iterable[object] = (),
    ) -> AvoidanceAdvisory:
        """Ground-truth evaluation & 3D overlay helper (never used for LiDAR-only control)."""
        predictions: List[Dict] = []
        max_risk = 0.0
        min_ttc = float("inf")
        min_sep = float("inf")
        steering_bias = 0.0
        rvx = robot.linear_vel * math.cos(robot.yaw)
        rvz = robot.linear_vel * math.sin(robot.yaw)

        targets = []
        for h in humans:
            targets.append(("human", getattr(h, "agent_id", "h"), getattr(h, "x", 0.0), getattr(h, "z", 0.0), getattr(h, "vx", 0.0), getattr(h, "vz", 0.0), 0.34))
        for o in dynamic_obstacles:
            if getattr(o, "is_dynamic", False) and not getattr(o, "is_door", False):
                targets.append(("obstacle", getattr(o, "obs_id", "o"), getattr(o, "x", 0.0), getattr(o, "z", 0.0), getattr(o, "vx", 0.0), getattr(o, "vz", 0.0), getattr(o, "bounding_radius", 0.45)))

        for kind, tid, tx, tz, tvx, tvz, tr in targets:
            dx, dz = tx - robot.x, tz - robot.z
            dist = math.hypot(dx, dz)
            if dist > 7.5:
                continue
            min_sep = min(min_sep, max(0.0, dist - (robot.radius + tr)))
            pts = [(tx + tvx * h, tz + tvz * h) for h in (0.0,) + PREDICTION_HORIZONS]
            rel_vx, rel_vz = rvx - tvx, rvz - tvz
            rel_sq = rel_vx * rel_vx + rel_vz * rel_vz
            ttc = float("inf")
            if rel_sq > 1e-4:
                t_cpa = max(0.0, min(self.horizon_sec, (dx * rel_vx + dz * rel_vz) / rel_sq))
                if math.hypot(dx - rel_vx * t_cpa, dz - rel_vz * t_cpa) < robot.radius + tr + 0.25:
                    ttc = t_cpa
            risk = max(0.0, min(1.0, max((1.6 - dist) / 1.6 if dist < 1.6 else 0.0, (config.TTC_CAUTION_SEC - ttc) / config.TTC_CAUTION_SEC if ttc < config.TTC_CAUTION_SEC else 0.0)))
            max_risk = max(max_risk, risk)
            min_ttc = min(min_ttc, ttc)
            predictions.append({
                "id": tid,
                "kind": kind,
                "future_positions": pts,
                "conflict_point": (tx + tvx * min(ttc, 1.0), tz + tvz * min(ttc, 1.0)),
                "conflict_radius": 0.45,
                "ttc": ttc,
                "cpa_dist": dist,
                "risk": risk,
            })

        return AvoidanceAdvisory(
            max_risk=max_risk,
            min_ttc=min_ttc,
            min_separation=min_sep if min_sep < 100.0 else 10.0,
            collision_prob=max_risk,
            speed_scale=max(0.25, 1.0 - 0.6 * max_risk) if max_risk > 0.2 else 1.0,
            steering_bias=steering_bias,
            predictions=predictions,
        )
