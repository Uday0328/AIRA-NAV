"""
Level 7 - Smart Home Environment for AIRA-NAV.

Zones: Living Room, Kitchen, Dining Area, Bedroom, Hallways.
Features furniture, narrow doorways, household objects, and moving occupants.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def _wall(obs_id: str, x: float, z: float, w: float, d: float) -> Obstacle:
    return Obstacle(
        obs_id=obs_id, name="Home Wall", category="wall",
        x=x, z=z, width=w, depth=d, height=2.5,
        color=(0.94, 0.91, 0.85), accent_color=(0.68, 0.62, 0.54), texture="wall",
    )


def build_smart_home() -> EnvironmentSpec:
    bounds = (-11.0, 11.0, -9.0, 9.0)
    obstacles: List[Obstacle] = [
        _wall("sh_n", 0.0, -8.8, 22.0, 0.4),
        _wall("sh_s", 0.0, 8.8, 22.0, 0.4),
        _wall("sh_w", -10.8, 0.0, 0.4, 18.0),
        _wall("sh_e", 10.8, 0.0, 0.4, 18.0),

        # Interior partitions with doorways
        _wall("sh_p1", 0.0, -5.2, 0.25, 6.8),
        _wall("sh_p2", -6.8, -1.2, 7.6, 0.25),
        _wall("sh_p3", 6.8, -1.2, 7.6, 0.25),
        _wall("sh_p4", 0.0, 5.2, 0.25, 6.8),

        # Living Room (North-West)
        Obstacle("sh_sofa", "Living Room Sofa", "sofa", -7.5, -6.5, 2.8, 1.0, 0.88, color=(0.30, 0.48, 0.64)),
        Obstacle("sh_ctbl", "Coffee Table", "table", -5.2, -4.6, 1.5, 0.85, 0.48, color=(0.62, 0.44, 0.28)),
        Obstacle("sh_tv", "TV Console", "cupboard", -9.8, -4.6, 0.6, 2.2, 0.72, color=(0.24, 0.26, 0.30)),

        # Kitchen & Dining (North-East)
        Obstacle("sh_kcnt", "Kitchen Counter", "counter", 8.8, -6.8, 3.2, 0.9, 0.95, color=(0.86, 0.88, 0.90)),
        Obstacle("sh_fridge", "Smart Fridge", "fridge", 9.6, -3.5, 0.95, 0.95, 2.0, color=(0.74, 0.78, 0.82)),
        Obstacle("sh_dtable", "Dining Table", "table", 4.5, -5.2, 2.0, 1.1, 0.78, color=(0.68, 0.48, 0.30)),

        # Bedroom (South-West)
        Obstacle("sh_bed", "Master Bed", "bed", -7.4, 5.8, 2.3, 1.6, 0.92, color=(0.94, 0.94, 0.96), accent_color=(0.45, 0.58, 0.74)),
        Obstacle("sh_ward", "Wardrobe", "cupboard", -9.8, 2.0, 0.8, 2.2, 2.1, color=(0.56, 0.40, 0.26)),

        # Study / Guest Area (South-East)
        Obstacle("sh_desk", "Home Office Desk", "desk", 7.8, 6.4, 2.0, 0.85, 0.78, color=(0.64, 0.46, 0.28)),
        Obstacle("sh_chair", "Desk Chair", "chair", 7.8, 5.0, 0.6, 0.6, 0.92, color=(0.24, 0.26, 0.32)),
    ]

    named_destinations = {
        "Hallway": (0.0, 0.0),
        "Living Room": (-3.5, -6.2),
        "Kitchen": (6.8, -4.8),
        "Dining Area": (2.2, -5.2),
        "Bedroom": (-3.8, 5.2),
        "Home Study": (5.2, 5.4),
    }

    human_routes = [
        ("resident", [(-4.2, -3.0), (4.2, -3.0), (4.2, 2.5), (-4.2, 2.5)]),
        ("resident", [(1.8, -6.5), (1.8, 0.2), (-2.0, 0.2), (-2.0, 6.5)]),
        ("resident", [(5.8, 3.2), (2.0, 3.2), (2.0, -3.2), (5.8, -3.2)]),
    ]

    return EnvironmentSpec(
        key="smart_home",
        label="Level 7 - Smart Home",
        bounds=bounds,
        floor_texture="wood",
        start_pose=(-1.8, 0.2, 0.0),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
