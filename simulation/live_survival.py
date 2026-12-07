"""
Live Survival Mode & Extreme Live Challenges for AIRA-NAV (Phase 10).

Supports:
- Difficulty presets: NORMAL, HARD, EXTREME, NIGHTMARE
- 4 Named Live Challenges:
    1. hospital_emergency (Challenge A - Hospital Emergency -> ICU)
    2. college_campus     (Challenge B - College Campus -> Robotics Lab)
    3. classroom_live     (Challenge C - Classroom -> Teacher Podium)
    4. warehouse_live     (Challenge D - Warehouse -> Loading Bay)
- Grouped pedestrians, opening/closing doors, crossing carts/trolleys/forklifts,
  and unexpected temporary blockages placed safely away from the robot.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import config
from environments.base_env import EnvironmentSpec
from simulation.collision import check_point_clearance
from simulation.obstacles import Obstacle
from simulation.robot import Robot

LIVE_CHALLENGES: Dict[str, Dict[str, object]] = {
    "hospital": {
        "env": "hospital",
        "destination": "ICU",
        "title": "Level 1 - Extreme Hospital Emergency",
    },
    "college": {
        "env": "college",
        "destination": "Robotics Lab",
        "title": "Level 2 - College Campus Rush",
    },
    "classroom": {
        "env": "classroom",
        "destination": "Teacher Podium",
        "title": "Level 3 - Classroom Navigation",
    },
    "office": {
        "env": "office",
        "destination": "Meeting Room B",
        "title": "Level 4 - Modern Office Traffic",
    },
    "supermarket": {
        "env": "supermarket",
        "destination": "Checkout Lane",
        "title": "Level 5 - Supermarket Crowds",
    },
    "warehouse": {
        "env": "warehouse",
        "destination": "Loading Bay",
        "title": "Level 6 - Warehouse Forklift Zone",
    },
    "smart_home": {
        "env": "smart_home",
        "destination": ["Living Room", "Kitchen", "Bedroom", "Home Study"],
        "title": "Level 7 - Smart Home Multi-Room",
    },
    # Backward-compatible Phase 10 aliases
    "hospital_emergency": {"env": "hospital", "destination": "ICU", "title": "Challenge A - Hospital Emergency"},
    "college_campus": {"env": "college", "destination": "Robotics Lab", "title": "Challenge B - College Campus"},
    "classroom_live": {"env": "classroom", "destination": "Teacher Podium", "title": "Challenge C - Classroom"},
    "warehouse_live": {"env": "warehouse", "destination": "Loading Bay", "title": "Challenge D - Warehouse"},
}


@dataclass
class LiveSurvivalController:
    difficulty: str = "NORMAL"
    enabled: bool = False
    challenge_name: str = ""
    blockage_timer: float = 0.0
    total_blockages_spawned: int = 0
    survival_time: float = 0.0
    _temp_obstacle_ids: List[str] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)

    @property
    def preset(self) -> dict:
        return config.SURVIVAL_PRESETS.get(self.difficulty, config.SURVIVAL_PRESETS["NORMAL"])

    def configure(
        self,
        difficulty: str,
        enabled: bool = True,
        seed: int = 42,
        challenge_name: str = "",
    ) -> None:
        self.difficulty = difficulty.upper() if difficulty.upper() in config.SURVIVAL_PRESETS else "NORMAL"
        self.enabled = enabled
        self.challenge_name = challenge_name
        self.blockage_timer = 0.0
        self.total_blockages_spawned = 0
        self.survival_time = 0.0
        self._temp_obstacle_ids.clear()
        self.rng = random.Random(seed)

    def spawn_dynamic_elements(
        self, env: EnvironmentSpec, seed: int = 42
    ) -> Tuple[List[Obstacle], list]:
        preset = self.preset
        humans = env.spawn_humans(
            count=preset["human_count"],
            speed_range=preset["human_speed_range"],
            seed=seed,
        )
        # Assign group IDs so subsets of humans walk in realistic pairs/groups
        for idx, h in enumerate(humans):
            h.group_id = idx // 2 if idx % 3 != 2 else -1

        obstacles = list(env.obstacles)
        existing_dyn = sum(1 for o in obstacles if o.is_dynamic)
        extra_needed = max(0, preset["dynamic_obstacles"] - existing_dyn)
        min_x, max_x, min_z, max_z = env.bounds

        # Add dynamic doors in doorway-like gaps when Live Survival is enabled
        if self.enabled:
            door_x = (min_x + max_x) * 0.5
            door_z = (min_z + max_z) * 0.5
            blocked, _, _ = check_point_clearance(door_x, door_z + 3.2, 0.5, obstacles, env.bounds)
            if not blocked:
                obstacles.append(
                    Obstacle(
                        obs_id="surv_door_1",
                        name="Automated Corridor Door",
                        category="door",
                        x=door_x,
                        z=door_z + 3.2,
                        width=1.15,
                        depth=0.18,
                        height=2.2,
                        color=(0.38, 0.58, 0.78),
                        is_dynamic=True,
                        is_door=True,
                        _door_period=5.5,
                    )
                )

        dyn_cats = {
            "hospital": ("wheelchair", "Moving Wheelchair", (0.28, 0.48, 0.72)),
            "college": ("cart", "Campus Bicycle", (0.25, 0.62, 0.48)),
            "classroom": ("chair", "Moved Chair", (0.45, 0.48, 0.54)),
            "office": ("cart", "Cleaning Cart", (0.22, 0.58, 0.84)),
            "supermarket": ("shopping_cart", "Moving Shopping Cart", (0.72, 0.75, 0.78)),
            "warehouse": ("forklift", "Moving Forklift", (0.92, 0.64, 0.14)),
            "smart_home": ("trolley", "Household Robot Cart", (0.62, 0.48, 0.34)),
        }
        cat, label, col = dyn_cats.get(env.key, ("cart", "Dynamic Cart", (0.88, 0.56, 0.22)))

        for i in range(extra_needed):
            for _ in range(30):
                px = self.rng.uniform(min_x + 2.0, max_x - 2.0)
                pz = self.rng.uniform(min_z + 2.0, max_z - 2.0)
                blocked, _, _ = check_point_clearance(px, pz, 0.60, obstacles, env.bounds)
                if not blocked:
                    tx = self.rng.uniform(min_x + 2.0, max_x - 2.0)
                    tz = self.rng.uniform(min_z + 2.0, max_z - 2.0)
                    obstacles.append(
                        Obstacle(
                            obs_id=f"surv_dyn_{i}",
                            name=f"{label} #{i+1}",
                            category=cat,
                            x=px,
                            z=pz,
                            width=0.72,
                            depth=0.48,
                            height=0.95,
                            color=col,
                            is_dynamic=True,
                            vx=self.rng.uniform(0.55, 1.05),
                            vz=0.0,
                            patrol_points=[(px, pz), (tx, tz)],
                        )
                    )
                    break

        return obstacles, humans

    def update(
        self,
        dt: float,
        env: EnvironmentSpec,
        obstacles: List[Obstacle],
        robot: Robot,
        goal: Tuple[float, float] | None,
    ) -> bool:
        """Update survival timer and spawn unexpected temporary blockages. Returns True if layout changed."""
        if not self.enabled:
            return False

        self.survival_time += dt
        interval = self.preset["blockage_interval"]
        if interval <= 0.0:
            return False

        self.blockage_timer += dt
        if self.blockage_timer < interval:
            return False

        self.blockage_timer = 0.0
        if len(self._temp_obstacle_ids) >= 3:
            old_id = self._temp_obstacle_ids.pop(0)
            obstacles[:] = [o for o in obstacles if o.obs_id != old_id]

        min_x, max_x, min_z, max_z = env.bounds
        for _ in range(30):
            bx = self.rng.uniform(min_x + 2.0, max_x - 2.0)
            bz = self.rng.uniform(min_z + 2.0, max_z - 2.0)
            if math.hypot(bx - robot.x, bz - robot.z) < 2.5:
                continue
            if goal is not None and math.hypot(bx - goal[0], bz - goal[1]) < 2.0:
                continue
            blocked, _, _ = check_point_clearance(bx, bz, 0.55, obstacles, env.bounds)
            if not blocked:
                obs_id = f"temp_block_{self.total_blockages_spawned}"
                self.total_blockages_spawned += 1
                self._temp_obstacle_ids.append(obs_id)
                obstacles.append(
                    Obstacle(
                        obs_id=obs_id,
                        name="Unexpected Blockage",
                        category="trolley",
                        x=bx,
                        z=bz,
                        width=0.90,
                        depth=0.60,
                        height=1.0,
                        color=(0.92, 0.32, 0.18),
                    )
                )
                return True
        return False
