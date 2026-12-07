"""
3D Obstacle Definitions and Geometry Primitives for AIRA-NAV.

Provides exact 2D collision/LiDAR footprints paired with rich 3D visual
metadata so collision physics, LiDAR raycasting, path planning, and PyOpenGL
procedural rendering stay 100% synchronized.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Obstacle:
    """Represents a static or dynamic 3D obstacle in the world."""

    obs_id: str
    name: str
    category: str
    x: float
    z: float
    width: float
    depth: float
    height: float
    yaw: float = 0.0
    shape: str = "box"  # "box" or "cylinder"
    radius: float = 0.0
    color: Tuple[float, float, float] = (0.65, 0.68, 0.72)
    accent_color: Tuple[float, float, float] = (0.30, 0.35, 0.42)
    texture: str = "metal"
    is_dynamic: bool = False
    is_transparent: bool = False
    vx: float = 0.0
    vz: float = 0.0
    patrol_points: list[Tuple[float, float]] = field(default_factory=list)
    _patrol_idx: int = 0
    is_door: bool = False
    door_open: bool = False
    _door_timer: float = 0.0
    _door_period: float = 6.0
    _door_closed_pos: Tuple[float, float] = (0.0, 0.0)
    _door_open_pos: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.shape == "cylinder" and self.radius <= 0.0:
            self.radius = max(self.width, self.depth) * 0.5
        if self.is_door:
            self._door_closed_pos = (self.x, self.z)
            self._door_open_pos = (self.x + self.width * 0.9, self.z + self.depth * 0.9)

    @property
    def bounding_radius(self) -> float:
        if self.shape == "cylinder":
            return self.radius
        return 0.5 * math.hypot(self.width, self.depth)

    def get_corners_2d(self) -> list[Tuple[float, float]]:
        """Return the 4 world-space (x, z) corners of an oriented box."""
        hw = self.width * 0.5
        hd = self.depth * 0.5
        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        local = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
        return [(self.x + lx * c - lz * s, self.z + lx * s + lz * c) for lx, lz in local]

    def contains_point(self, px: float, pz: float, margin: float = 0.0) -> bool:
        """Check whether (px, pz) lies inside the obstacle footprint expanded by margin."""
        dx = px - self.x
        dz = pz - self.z
        if self.shape == "cylinder":
            return (dx * dx + dz * dz) <= (self.radius + margin) ** 2
        c = math.cos(-self.yaw)
        s = math.sin(-self.yaw)
        lx = dx * c - dz * s
        lz = dx * s + dz * c
        return abs(lx) <= (self.width * 0.5 + margin) and abs(lz) <= (self.depth * 0.5 + margin)

    def distance_to_point(self, px: float, pz: float) -> float:
        """Signed distance from (px, pz) to the obstacle boundary (negative if inside)."""
        dx = px - self.x
        dz = pz - self.z
        if self.shape == "cylinder":
            return math.hypot(dx, dz) - self.radius
        c = math.cos(-self.yaw)
        s = math.sin(-self.yaw)
        lx = abs(dx * c - dz * s) - self.width * 0.5
        lz = abs(dx * s + dz * c) - self.depth * 0.5
        outside = math.hypot(max(lx, 0.0), max(lz, 0.0))
        inside = min(max(lx, lz), 0.0)
        return outside + inside

    def update_dynamic(
        self,
        dt: float,
        bounds: Tuple[float, float, float, float] | None = None,
        robot_pos: Tuple[float, float] | None = None,
    ) -> None:
        """Update position for dynamic obstacles and opening/closing doors."""
        if self.is_door:
            self._door_timer += dt
            if self._door_timer >= self._door_period:
                self._door_timer = 0.0
                self.door_open = not self.door_open
            tx, tz = self._door_open_pos if self.door_open else self._door_closed_pos
            self.x += (tx - self.x) * min(1.0, 3.0 * dt)
            self.z += (tz - self.z) * min(1.0, 3.0 * dt)
            return

        if not self.is_dynamic:
            return

        # Yield / slow down if robot is directly in front of moving obstacle
        if robot_pos is not None:
            dx_r = robot_pos[0] - self.x
            dz_r = robot_pos[1] - self.z
            if dx_r * dx_r + dz_r * dz_r < 1.15 ** 2:
                return

        if self.patrol_points:
            tx, tz = self.patrol_points[self._patrol_idx]
            dx = tx - self.x
            dz = tz - self.z
            dist = math.hypot(dx, dz)
            speed = max(math.hypot(self.vx, self.vz), 0.55)
            if dist < 0.25:
                self._patrol_idx = (self._patrol_idx + 1) % len(self.patrol_points)
            else:
                self.vx = (dx / dist) * speed
                self.vz = (dz / dist) * speed
                self.yaw = math.atan2(self.vz, self.vx)
                self.x += self.vx * dt
                self.z += self.vz * dt
        else:
            self.x += self.vx * dt
            self.z += self.vz * dt
            if bounds is not None:
                min_x, max_x, min_z, max_z = bounds
                r = self.bounding_radius
                if self.x - r < min_x or self.x + r > max_x:
                    self.vx = -self.vx
                    self.x = max(min_x + r, min(max_x - r, self.x))
                if self.z - r < min_z or self.z + r > max_z:
                    self.vz = -self.vz
                    self.z = max(min_z + r, min(max_z - r, self.z))
