"""
Level 4 - Modern Office Environment for AIRA-NAV.

Features workstations, glass-partitioned meeting rooms, office chairs,
reception desk, moving employees, and cleaning carts.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def build_office() -> EnvironmentSpec:
    bounds = (-14.0, 14.0, -10.5, 10.5)
    obstacles: List[Obstacle] = [
        Obstacle("o_n", "Wall", "wall", 0.0, -10.3, 28.0, 0.4, 2.7, color=(0.88, 0.90, 0.92)),
        Obstacle("o_s", "Wall", "wall", 0.0, 10.3, 28.0, 0.4, 2.7, color=(0.88, 0.90, 0.92)),
        Obstacle("o_w", "Wall", "wall", -13.8, 0.0, 0.4, 21.0, 2.7, color=(0.88, 0.90, 0.92)),
        Obstacle("o_e", "Wall", "wall", 13.8, 0.0, 0.4, 21.0, 2.7, color=(0.88, 0.90, 0.92)),

        # Glass-walled Meeting Rooms (North-East & South-East)
        Obstacle("o_glass1", "Glass Partition 1", "glass_partition", 4.5, -6.5, 0.16, 7.2, 2.4),
        Obstacle("o_glass2", "Glass Partition 2", "glass_partition", 9.8, -2.8, 7.6, 0.16, 2.4),
        Obstacle("o_glass3", "Glass Partition 3", "glass_partition", 4.5, 6.5, 0.16, 7.2, 2.4),
        Obstacle("o_glass4", "Glass Partition 4", "glass_partition", 9.8, 2.8, 7.6, 0.16, 2.4),

        # Meeting Room Tables
        Obstacle("o_meet1", "Conference Table 1", "table", 9.2, -6.6, 3.6, 1.5, 0.78, color=(0.35, 0.38, 0.44)),
        Obstacle("o_meet2", "Conference Table 2", "table", 9.2, 6.6, 3.6, 1.5, 0.78, color=(0.35, 0.38, 0.44)),

        # Reception (West)
        Obstacle("o_rec", "Office Reception", "counter", -10.5, 0.0, 1.2, 3.6, 1.05, color=(0.24, 0.32, 0.42)),
        Obstacle("o_sofa", "Lobby Sofa", "sofa", -11.5, -5.5, 2.2, 0.85, 0.82, color=(0.28, 0.46, 0.62)),

        # Workstations Pod (Center-West)
        Obstacle("o_ws1", "Workstation 1", "desk", -4.5, -5.5, 2.6, 1.2, 0.78, color=(0.82, 0.84, 0.86)),
        Obstacle("o_ws2", "Workstation 2", "desk", -4.5, -1.8, 2.6, 1.2, 0.78, color=(0.82, 0.84, 0.86)),
        Obstacle("o_ws3", "Workstation 3", "desk", -4.5, 2.2, 2.6, 1.2, 0.78, color=(0.82, 0.84, 0.86)),
        Obstacle("o_ws4", "Workstation 4", "desk", -4.5, 6.0, 2.6, 1.2, 0.78, color=(0.82, 0.84, 0.86)),

        # Office Chairs
        Obstacle("o_ch1", "Office Chair 1", "chair", -2.5, -5.5, 0.6, 0.6, 0.95, color=(0.18, 0.20, 0.24)),
        Obstacle("o_ch2", "Office Chair 2", "chair", -2.5, 2.2, 0.6, 0.6, 0.95, color=(0.18, 0.20, 0.24)),

        # Dynamic Cleaning Cart
        Obstacle(
            "o_clean", "Cleaning Cart", "cart", -0.5, 0.0, 0.85, 0.52, 0.95,
            color=(0.22, 0.58, 0.84), is_dynamic=True, vx=0.55, vz=0.0,
            patrol_points=[(-0.5, -8.0), (-0.5, 8.0)],
        ),
    ]

    named_destinations = {
        "Reception": (-8.5, 0.0),
        "Workstation North": (-1.8, -5.5),
        "Workstation South": (-1.8, 6.0),
        "Meeting Room A": (6.8, -6.6),
        "Meeting Room B": (6.8, 6.6),
        "Break Lounge": (-10.2, 6.8),
        "East Corridor": (2.2, 0.0),
    }

    human_routes = [
        ("employee", [(-8.0, -3.5), (1.5, -3.5), (1.5, 3.5), (-8.0, 3.5)]),
        ("employee", [(2.2, -8.2), (2.2, 8.2), (6.5, 8.2), (6.5, 4.5)]),
        ("employee", [(-7.5, -7.8), (1.5, -7.8), (1.5, -0.5), (-7.5, -0.5)]),
        ("worker", [(-10.5, 5.5), (-1.5, 5.5), (-1.5, 8.5), (-10.5, 8.5)]),
    ]

    return EnvironmentSpec(
        key="office",
        label="Level 4 - Modern Office",
        bounds=bounds,
        floor_texture="carpet",
        start_pose=(-11.5, -2.5, 0.0),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
