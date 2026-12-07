"""
Base Environment Interface & Automatic Reachability Verification for AIRA-NAV.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import config
from simulation.collision import check_point_clearance
from simulation.human_agents import HumanAgent
from simulation.obstacles import Obstacle


@dataclass
class LocationRecord:
    location_id: str
    env_id: str
    name: str
    category: str
    position: Tuple[float, float]
    reachable: bool = True
    selectable: bool = True


_ENV_CATEGORY_MAP: Dict[str, str] = {
    "hospital": "Medical",
    "college": "Academic",
    "classroom": "Classroom",
    "office": "Workspace",
    "supermarket": "Retail",
    "warehouse": "Logistics",
    "smart_home": "Residential",
    "extreme_maze": "Maze Zone",
}


@dataclass
class EnvironmentSpec:
    key: str
    label: str
    bounds: Tuple[float, float, float, float]  # (min_x, max_x, min_z, max_z)
    floor_texture: str
    start_pose: Tuple[float, float, float]     # (x, z, yaw)
    obstacles: List[Obstacle] = field(default_factory=list)
    named_destinations: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    human_routes: List[Tuple[str, List[Tuple[float, float]]]] = field(default_factory=list)
    locations: Dict[str, LocationRecord] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.locations and self.named_destinations:
            cat = _ENV_CATEGORY_MAP.get(self.key, "Zone")
            for name, pos in self.named_destinations.items():
                slug = name.lower().replace(" ", "_").replace("&", "and").replace("-", "_")
                loc_id = f"{self.key}.{slug}"
                self.locations[name] = LocationRecord(
                    location_id=loc_id,
                    env_id=self.key,
                    name=name,
                    category=cat,
                    position=(float(pos[0]), float(pos[1])),
                    reachable=True,
                    selectable=True,
                )

    def identify_location(self, x: float, z: float) -> LocationRecord | None:
        if not self.locations:
            return None
        return min(
            self.locations.values(),
            key=lambda loc: (loc.position[0] - x) ** 2 + (loc.position[1] - z) ** 2,
        )

    def get_selectable_locations(self) -> List[LocationRecord]:
        return [loc for loc in self.locations.values() if loc.reachable and loc.selectable]

    def spawn_humans(
        self,
        count: int,
        speed_range: Tuple[float, float] = (0.7, 1.2),
        seed: int = 42,
    ) -> List[HumanAgent]:
        rng = random.Random(seed)
        humans: List[HumanAgent] = []
        if not self.human_routes:
            return humans
        for i in range(count):
            role, route = self.human_routes[i % len(self.human_routes)]
            start_wp = route[i % len(route)]
            # Small jitter that stays clear of obstacles
            jx = start_wp[0] + rng.uniform(-0.25, 0.25)
            jz = start_wp[1] + rng.uniform(-0.25, 0.25)
            blocked, _, _ = check_point_clearance(jx, jz, 0.30, self.obstacles, self.bounds)
            if blocked:
                jx, jz = start_wp
            spd = rng.uniform(speed_range[0], speed_range[1])
            humans.append(
                HumanAgent(
                    agent_id=f"human_{i}",
                    name=f"{role.title()} #{i+1}",
                    role=role,
                    x=jx,
                    z=jz,
                    waypoints=list(route),
                    speed=spd,
                    rng=random.Random(seed + i * 31),
                )
            )
        return humans

    def is_point_reachable(
        self,
        target: Tuple[float, float],
        start: Tuple[float, float] | None = None,
        cell_size: float = 0.45,
    ) -> bool:
        """Verify using 8-connected grid BFS that target is reachable from start."""
        sx, sz = start if start is not None else (self.start_pose[0], self.start_pose[1])
        tx, tz = target
        min_x, max_x, min_z, max_z = self.bounds
        cols = int((max_x - min_x) / cell_size)
        rows = int((max_z - min_z) / cell_size)

        def to_cell(x: float, z: float) -> Tuple[int, int]:
            c = max(0, min(cols - 1, int((x - min_x) / cell_size)))
            r = max(0, min(rows - 1, int((z - min_z) / cell_size)))
            return (c, r)

        def to_world(c: int, r: int) -> Tuple[float, float]:
            return (min_x + (c + 0.5) * cell_size, min_z + (r + 0.5) * cell_size)

        static_obs = [o for o in self.obstacles if not o.is_dynamic]
        margin = config.ROBOT_RADIUS * 0.92

        sc = to_cell(sx, sz)
        tc = to_cell(tx, tz)

        # Target itself must not be inside an obstacle
        blocked_t, _, _ = check_point_clearance(tx, tz, margin, static_obs, self.bounds)
        if blocked_t:
            return False

        visited = set([sc])
        q = deque([sc])
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

        while q:
            cc, cr = q.popleft()
            if abs(cc - tc[0]) <= 1 and abs(cr - tc[1]) <= 1:
                return True
            for dc, dr in neighbors:
                nc, nr = cc + dc, cr + dr
                if not (0 <= nc < cols and 0 <= nr < rows) or (nc, nr) in visited:
                    continue
                wx, wz = to_world(nc, nr)
                blocked, _, _ = check_point_clearance(wx, wz, margin, static_obs, self.bounds)
                if not blocked:
                    visited.add((nc, nr))
                    q.append((nc, nr))
        return False

    def verify_all_destinations(self) -> Dict[str, bool]:
        """Return reachability status for every named destination."""
        return {name: self.is_point_reachable(pos) for name, pos in self.named_destinations.items()}

    def get_random_reachable_destination(self, rng: random.Random | None = None) -> Tuple[str, Tuple[float, float]]:
        r = rng or random.Random()
        items = list(self.named_destinations.items())
        r.shuffle(items)
        for name, pos in items:
            if math.hypot(pos[0] - self.start_pose[0], pos[1] - self.start_pose[1]) > 2.5:
                return name, pos
        return items[0]
