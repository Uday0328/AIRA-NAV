"""
Collision Detection & Resolution for AIRA-NAV.

Uses exact circle-vs-OBB, circle-vs-cylinder, and circle-vs-human geometry
matching the robot's physical radius and obstacle footprints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from simulation.obstacles import Obstacle
from simulation.robot import Robot


@dataclass
class CollisionResult:
    collided: bool = False
    near_miss: bool = False
    min_clearance: float = 10.0
    collider_name: str = ""
    collider_type: str = ""  # "static", "dynamic", "human", "boundary"


def check_point_clearance(
    px: float,
    pz: float,
    radius: float,
    obstacles: Iterable[Obstacle],
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[bool, float, str]:
    """Check if a circle at (px, pz) with given radius is free of static/dynamic obstacles."""
    min_clear = 10.0
    hit_name = ""

    if bounds is not None:
        min_x, max_x, min_z, max_z = bounds
        b_clear = min(px - min_x, max_x - px, pz - min_z, max_z - pz) - radius
        if b_clear < min_clear:
            min_clear = b_clear
            if b_clear <= 0.0:
                hit_name = "Boundary"

    for obs in obstacles:
        dist = obs.distance_to_point(px, pz) - radius
        if dist < min_clear:
            min_clear = dist
            if dist <= 0.0:
                hit_name = obs.name

    return (min_clear <= 0.0, min_clear, hit_name)


def check_and_resolve_robot_collision(
    robot: Robot,
    obstacles: List[Obstacle],
    humans: Iterable[object],
    bounds: Tuple[float, float, float, float],
    near_miss_threshold: float = 0.22,
) -> CollisionResult:
    """Detect collisions & near misses for the robot and resolve penetration."""
    res = CollisionResult()
    r = robot.radius
    min_x, max_x, min_z, max_z = bounds

    # 1. World boundary clamping
    if robot.x - r < min_x:
        robot.x = min_x + r
        res.collided = True
        res.min_clearance = 0.0
        res.collider_name = "West Boundary"
        res.collider_type = "boundary"
    elif robot.x + r > max_x:
        robot.x = max_x - r
        res.collided = True
        res.min_clearance = 0.0
        res.collider_name = "East Boundary"
        res.collider_type = "boundary"

    if robot.z - r < min_z:
        robot.z = min_z + r
        res.collided = True
        res.min_clearance = 0.0
        res.collider_name = "North Boundary"
        res.collider_type = "boundary"
    elif robot.z + r > max_z:
        robot.z = max_z - r
        res.collided = True
        res.min_clearance = 0.0
        res.collider_name = "South Boundary"
        res.collider_type = "boundary"

    # 2. Obstacles (circle vs OBB / cylinder)
    for obs in obstacles:
        # Fast broad-phase check
        if abs(robot.x - obs.x) > obs.bounding_radius + r + 0.5:
            continue
        if abs(robot.z - obs.z) > obs.bounding_radius + r + 0.5:
            continue

        if obs.shape == "cylinder":
            dx = robot.x - obs.x
            dz = robot.z - obs.z
            dist = math.hypot(dx, dz)
            clearance = dist - (obs.radius + r)
            if clearance < res.min_clearance:
                res.min_clearance = clearance
            if clearance <= 0.0:
                res.collided = True
                res.collider_name = obs.name
                res.collider_type = "dynamic" if obs.is_dynamic else "static"
                if dist > 1e-5:
                    push = -(clearance) + 0.005
                    robot.x += (dx / dist) * push
                    robot.z += (dz / dist) * push
                robot.linear_vel *= 0.15
        else:
            # Transform robot center into obstacle local coordinates
            dx = robot.x - obs.x
            dz = robot.z - obs.z
            c = math.cos(-obs.yaw)
            s = math.sin(-obs.yaw)
            lx = dx * c - dz * s
            lz = dx * s + dz * c

            hw = obs.width * 0.5
            hd = obs.depth * 0.5
            cx = max(-hw, min(hw, lx))
            cz = max(-hd, min(hd, lz))
            diff_x = lx - cx
            diff_z = lz - cz
            dist = math.hypot(diff_x, diff_z)
            clearance = dist - r
            if clearance < res.min_clearance:
                res.min_clearance = clearance
            if clearance <= 0.0:
                res.collided = True
                res.collider_name = obs.name
                res.collider_type = "dynamic" if obs.is_dynamic else "static"
                if dist > 1e-5:
                    nx_l, nz_l = diff_x / dist, diff_z / dist
                    push = r - dist + 0.005
                else:
                    # Center inside box: push out along shallowest axis
                    px_pen = hw - abs(lx)
                    pz_pen = hd - abs(lz)
                    if px_pen < pz_pen:
                        nx_l = 1.0 if lx >= 0 else -1.0
                        nz_l = 0.0
                        push = px_pen + r + 0.005
                    else:
                        nx_l = 0.0
                        nz_l = 1.0 if lz >= 0 else -1.0
                        push = pz_pen + r + 0.005
                cw = math.cos(obs.yaw)
                sw = math.sin(obs.yaw)
                robot.x += (nx_l * cw - nz_l * sw) * push
                robot.z += (nx_l * sw + nz_l * cw) * push
                robot.linear_vel *= 0.15

    # 3. Human agents
    for h in humans:
        hx = getattr(h, "x", 0.0)
        hz = getattr(h, "z", 0.0)
        hr = getattr(h, "radius", 0.28)
        dx = robot.x - hx
        dz = robot.z - hz
        dist = math.hypot(dx, dz)
        clearance = dist - (r + hr)
        if clearance < res.min_clearance:
            res.min_clearance = clearance
        if clearance <= 0.0:
            res.collided = True
            res.collider_name = getattr(h, "name", "Human")
            res.collider_type = "human"
            if dist > 1e-5:
                push = -clearance + 0.01
                robot.x += (dx / dist) * push
                robot.z += (dz / dist) * push
            robot.linear_vel *= 0.1

    if not res.collided and res.min_clearance < near_miss_threshold:
        res.near_miss = True

    return res
