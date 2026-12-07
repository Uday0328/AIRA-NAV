"""
Dynamic Human Agents for AIRA-NAV.

Models realistic pedestrians (doctors, nurses, patients, students, workers,
shoppers, residents) with:
- Varied walking speeds
- Natural turning & random pauses
- Goal-directed waypoint navigation
- Personal-space repulsion & obstacle/robot avoidance
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple

import config
from simulation.obstacles import Obstacle
from simulation.robot import Robot

ROLE_COLORS = {
    "doctor": ((0.94, 0.96, 0.99), (0.20, 0.30, 0.45)),
    "nurse": ((0.22, 0.68, 0.78), (0.18, 0.45, 0.56)),
    "patient": ((0.62, 0.80, 0.92), (0.45, 0.55, 0.65)),
    "student": ((0.26, 0.48, 0.84), (0.18, 0.22, 0.30)),
    "teacher": ((0.48, 0.28, 0.36), (0.22, 0.22, 0.26)),
    "employee": ((0.25, 0.32, 0.44), (0.18, 0.20, 0.24)),
    "customer": ((0.82, 0.42, 0.28), (0.24, 0.28, 0.36)),
    "worker": ((0.95, 0.58, 0.12), (0.22, 0.26, 0.32)),
    "resident": ((0.35, 0.65, 0.48), (0.25, 0.25, 0.28)),
}


@dataclass
class HumanAgent:
    agent_id: str
    name: str
    role: str
    x: float
    z: float
    waypoints: List[Tuple[float, float]]
    speed: float = 1.0
    radius: float = 0.28
    yaw: float = 0.0
    vx: float = 0.0
    vz: float = 0.0
    walk_phase: float = 0.0
    pause_timer: float = 0.0
    group_id: int = -1
    _wp_idx: int = 0
    rng: random.Random = field(default_factory=random.Random)

    def __post_init__(self) -> None:
        self.shirt_color, self.pants_color = ROLE_COLORS.get(
            self.role, ((0.35, 0.55, 0.80), (0.20, 0.22, 0.28))
        )
        if self.waypoints:
            tx, tz = self.waypoints[0]
            self.yaw = math.atan2(tz - self.z, tx - self.x)

    def update(
        self,
        dt: float,
        obstacles: List[Obstacle],
        other_humans: List["HumanAgent"],
        robot: Robot,
        bounds: Tuple[float, float, float, float],
    ) -> None:
        if dt <= 0.0:
            return

        # Random natural pause
        if self.pause_timer > 0.0:
            self.pause_timer -= dt
            self.vx *= 0.8
            self.vz *= 0.8
            return

        if self.rng.random() < 0.004:
            self.pause_timer = self.rng.uniform(0.5, 1.8)
            return

        if not self.waypoints:
            return

        tx, tz = self.waypoints[self._wp_idx]
        dx = tx - self.x
        dz = tz - self.z
        dist = math.hypot(dx, dz)

        if dist < 0.45:
            # Non-looping adaptive destination choice + occasional pause
            if self.rng.random() < 0.55 and len(self.waypoints) > 2:
                self._wp_idx = self.rng.randrange(len(self.waypoints))
            else:
                self._wp_idx = (self._wp_idx + 1) % len(self.waypoints)
            if self.rng.random() < 0.18:
                self.pause_timer = self.rng.uniform(0.4, 1.4)
            tx, tz = self.waypoints[self._wp_idx]
            dx = tx - self.x
            dz = tz - self.z
            dist = max(1e-5, math.hypot(dx, dz))

        # Desired velocity toward waypoint
        des_vx = (dx / dist) * self.speed
        des_vz = (dz / dist) * self.speed

        # Group walking cohesion + personal-space repulsion from robot & other humans
        rep_x, rep_z = 0.0, 0.0
        for h in other_humans:
            if h is self:
                continue
            hx, hz = self.x - h.x, self.z - h.z
            hd = math.hypot(hx, hz)
            if 1e-4 < hd < config.HUMAN_PERSONAL_SPACE * 1.4:
                strength = (config.HUMAN_PERSONAL_SPACE * 1.4 - hd) * 2.2
                rep_x += (hx / hd) * strength
                rep_z += (hz / hd) * strength
            elif self.group_id >= 0 and h.group_id == self.group_id and 1.2 < hd < 3.5:
                # Gentle cohesion toward group partner
                rep_x -= (hx / hd) * 0.25
                rep_z -= (hz / hd) * 0.25

        rx, rz = self.x - robot.x, self.z - robot.z
        rd = math.hypot(rx, rz)
        if 1e-4 < rd < config.HUMAN_PERSONAL_SPACE * 1.7:
            strength = (config.HUMAN_PERSONAL_SPACE * 1.7 - rd) * 3.2
            rep_x += (rx / rd) * strength
            rep_z += (rz / rd) * strength

        # Static obstacle repulsion
        for obs in obstacles:
            if abs(obs.x - self.x) > obs.bounding_radius + 1.0:
                continue
            if abs(obs.z - self.z) > obs.bounding_radius + 1.0:
                continue
            od = obs.distance_to_point(self.x, self.z) - self.radius
            if od < 0.45:
                ox_dir = self.x - obs.x
                oz_dir = self.z - obs.z
                ol = max(1e-4, math.hypot(ox_dir, oz_dir))
                rep_x += (ox_dir / ol) * (0.45 - od) * 4.0
                rep_z += (oz_dir / ol) * (0.45 - od) * 4.0

        steer_vx = des_vx + rep_x
        steer_vz = des_vz + rep_z
        mag = math.hypot(steer_vx, steer_vz)
        if mag > self.speed:
            steer_vx = (steer_vx / mag) * self.speed
            steer_vz = (steer_vz / mag) * self.speed

        # Smooth velocity & natural turning
        blend = min(1.0, 5.0 * dt)
        self.vx += (steer_vx - self.vx) * blend
        self.vz += (steer_vz - self.vz) * blend

        nx = self.x + self.vx * dt
        nz = self.z + self.vz * dt

        # Keep inside bounds and outside solid obstacles
        min_x, max_x, min_z, max_z = bounds
        nx = max(min_x + self.radius, min(max_x - self.radius, nx))
        nz = max(min_z + self.radius, min(max_z - self.radius, nz))

        blocked = False
        for obs in obstacles:
            if abs(obs.x - nx) <= obs.bounding_radius + self.radius and abs(obs.z - nz) <= obs.bounding_radius + self.radius:
                if obs.contains_point(nx, nz, margin=self.radius):
                    blocked = True
                    break
        if not blocked:
            self.x = nx
            self.z = nz
        else:
            # Slide or pick next waypoint
            self._wp_idx = (self._wp_idx + 1) % len(self.waypoints)

        spd = math.hypot(self.vx, self.vz)
        if spd > 0.08:
            target_yaw = math.atan2(self.vz, self.vx)
            diff = (target_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
            self.yaw += diff * min(1.0, 7.0 * dt)
            self.walk_phase += spd * 6.0 * dt
