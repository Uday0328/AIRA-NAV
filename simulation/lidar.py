"""
360-Degree LiDAR & Spatial Perception System for AIRA-NAV.

Performs accurate 2D raycasting across 36 rays (10-degree intervals) against
all static obstacles, dynamic obstacles, human agents, and world boundaries.
Computes sector clearances, risk estimation, corridor detection, narrow-passage
detection, and free-space heading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np

import config
from simulation.obstacles import Obstacle
from simulation.robot import Robot


@dataclass
class LidarScan:
    angles: np.ndarray            # World-frame ray angles (36,)
    relative_angles: np.ndarray   # Robot-frame ray angles in [-pi, pi) (36,)
    distances: np.ndarray         # Measured distances in meters (36,)
    hit_types: np.ndarray         # 0=free, 1=static, 2=dynamic_obs, 3=human
    front_min: float
    rear_min: float
    left_min: float
    right_min: float
    min_distance: float
    risk_score: float
    free_space_angle: float       # Best open direction relative to robot yaw
    corridor_detected: bool
    narrow_passage: bool
    dynamic_hits: int


def _ray_circle_intersect(
    ox: float, oz: float, dx: float, dz: float, cx: float, cz: float, r: float, max_d: float
) -> float:
    fx = ox - cx
    fz = oz - cz
    b = 2.0 * (fx * dx + fz * dz)
    c = fx * fx + fz * fz - r * r
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return max_d
    sq = math.sqrt(disc)
    t1 = (-b - sq) * 0.5
    if 0.0 < t1 < max_d:
        return t1
    t2 = (-b + sq) * 0.5
    if 0.0 < t2 < max_d:
        return t2
    return max_d


def _ray_obb_intersect(
    ox: float, oz: float, dx: float, dz: float, obs: Obstacle, max_d: float
) -> float:
    c = math.cos(-obs.yaw)
    s = math.sin(-obs.yaw)
    rx = ox - obs.x
    rz = oz - obs.z
    lox = rx * c - rz * s
    loz = rx * s + rz * c
    ldx = dx * c - dz * s
    ldz = dx * s + dz * c

    hw = obs.width * 0.5
    hd = obs.depth * 0.5

    tmin = 0.0
    tmax = max_d

    if abs(ldx) < 1e-8:
        if lox < -hw or lox > hw:
            return max_d
    else:
        inv_x = 1.0 / ldx
        t1 = (-hw - lox) * inv_x
        t2 = (hw - lox) * inv_x
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return max_d

    if abs(ldz) < 1e-8:
        if loz < -hd or loz > hd:
            return max_d
    else:
        inv_z = 1.0 / ldz
        t1 = (-hd - loz) * inv_z
        t2 = (hd - loz) * inv_z
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return max_d

    if 0.0 < tmin < max_d:
        return tmin
    return max_d


class LidarSensor:
    """360-degree multi-ray LiDAR perception and environment analyzer."""

    def __init__(
        self,
        num_rays: int = config.LIDAR_NUM_RAYS,
        max_range: float = config.LIDAR_MAX_RANGE,
    ) -> None:
        self.num_rays = num_rays
        self.max_range = max_range
        self.relative_angles = np.linspace(-math.pi, math.pi, num_rays, endpoint=False, dtype=np.float32)

    def scan(
        self,
        robot: Robot,
        obstacles: List[Obstacle],
        humans: Iterable[object],
        bounds: Tuple[float, float, float, float],
    ) -> LidarScan:
        ox, oz = robot.x, robot.z
        world_angles = self.relative_angles + robot.yaw
        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)
        distances = np.full(self.num_rays, self.max_range, dtype=np.float32)
        hit_types = np.zeros(self.num_rays, dtype=np.int32)

        # Broad-phase filter with squared-distance check
        max_r = self.max_range
        nearby_obs = [
            o
            for o in obstacles
            if (o.x - ox) * (o.x - ox) + (o.z - oz) * (o.z - oz) <= (max_r + o.bounding_radius) ** 2
        ]
        nearby_humans = [
            h
            for h in humans
            if (getattr(h, "x", 0.0) - ox) ** 2 + (getattr(h, "z", 0.0) - oz) ** 2 <= (max_r + 0.5) ** 2
        ]

        min_x, max_x, min_z, max_z = bounds

        for i in range(self.num_rays):
            dx = float(cos_a[i])
            dz = float(sin_a[i])
            best_d = max_r
            best_t = 0

            # World bounds
            if dx > 1e-6:
                d = (max_x - ox) / dx
                if 0.0 < d < best_d:
                    best_d, best_t = d, 1
            elif dx < -1e-6:
                d = (min_x - ox) / dx
                if 0.0 < d < best_d:
                    best_d, best_t = d, 1
            if dz > 1e-6:
                d = (max_z - oz) / dz
                if 0.0 < d < best_d:
                    best_d, best_t = d, 1
            elif dz < -1e-6:
                d = (min_z - oz) / dz
                if 0.0 < d < best_d:
                    best_d, best_t = d, 1

            # Obstacles
            for obs in nearby_obs:
                if obs.shape == "cylinder":
                    d = _ray_circle_intersect(ox, oz, dx, dz, obs.x, obs.z, obs.radius, best_d)
                else:
                    d = _ray_obb_intersect(ox, oz, dx, dz, obs, best_d)
                if d < best_d:
                    best_d = d
                    best_t = 2 if obs.is_dynamic else 1

            # Humans
            for h in nearby_humans:
                hx = getattr(h, "x", 0.0)
                hz = getattr(h, "z", 0.0)
                hr = getattr(h, "radius", 0.28)
                d = _ray_circle_intersect(ox, oz, dx, dz, hx, hz, hr, best_d)
                if d < best_d:
                    best_d = d
                    best_t = 3

            distances[i] = max(config.LIDAR_MIN_RANGE, best_d)
            hit_types[i] = best_t

        # Sector analysis (relative_angles runs -pi .. +pi, 0 is front)
        abs_rel = np.abs(self.relative_angles)
        front_mask = abs_rel <= (math.pi * 0.25)
        rear_mask = abs_rel >= (math.pi * 0.75)
        left_mask = (self.relative_angles < -math.pi * 0.25) & (self.relative_angles > -math.pi * 0.75)
        right_mask = (self.relative_angles > math.pi * 0.25) & (self.relative_angles < math.pi * 0.75)

        front_min = float(np.min(distances[front_mask]))
        rear_min = float(np.min(distances[rear_mask]))
        left_min = float(np.min(distances[left_mask]))
        right_min = float(np.min(distances[right_mask]))
        min_distance = float(np.min(distances))

        # Distance-based risk score [0, 1]
        if min_distance >= config.LIDAR_SAFE_DIST:
            risk_score = 0.0
        elif min_distance <= robot.radius + 0.15:
            risk_score = 1.0
        else:
            risk_score = float(
                np.clip(
                    (config.LIDAR_SAFE_DIST - min_distance) / (config.LIDAR_SAFE_DIST - robot.radius),
                    0.0,
                    1.0,
                )
            )

        # Free-space direction: smoothed max-clearance forward-biased ray
        forward_bias = 0.35 * np.cos(self.relative_angles)
        scores = distances + forward_bias
        best_idx = int(np.argmax(scores))
        free_space_angle = float(self.relative_angles[best_idx])

        # Corridor & narrow-passage detection
        corridor_detected = (left_min < 1.9 and right_min < 1.9 and front_min > 1.6)
        narrow_passage = (left_min < 1.05 and right_min < 1.05)

        dynamic_hits = int(np.sum(hit_types >= 2))

        return LidarScan(
            angles=world_angles,
            relative_angles=self.relative_angles,
            distances=distances,
            hit_types=hit_types,
            front_min=front_min,
            rear_min=rear_min,
            left_min=left_min,
            right_min=right_min,
            min_distance=min_distance,
            risk_score=risk_score,
            free_space_angle=free_space_angle,
            corridor_detected=corridor_detected,
            narrow_passage=narrow_passage,
            dynamic_hits=dynamic_hits,
        )
