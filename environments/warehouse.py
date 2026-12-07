"""
Level 6 - Warehouse Environment for AIRA-NAV.

Features tall storage racks, pallets, crates, freight loading bays,
blind corners, moving forklifts, and warehouse workers.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def build_warehouse() -> EnvironmentSpec:
    bounds = (-15.0, 15.0, -12.0, 12.0)
    obstacles: List[Obstacle] = [
        Obstacle("w_n", "Wall", "wall", 0.0, -11.8, 30.0, 0.4, 3.2, color=(0.68, 0.70, 0.74)),
        Obstacle("w_s", "Wall", "wall", 0.0, 11.8, 30.0, 0.4, 3.2, color=(0.68, 0.70, 0.74)),
        Obstacle("w_w", "Wall", "wall", -14.8, 0.0, 0.4, 24.0, 3.2, color=(0.68, 0.70, 0.74)),
        Obstacle("w_e", "Wall", "wall", 14.8, 0.0, 0.4, 24.0, 3.2, color=(0.68, 0.70, 0.74)),

        # Storage Racks
        Obstacle("w_rk1", "Storage Rack A1", "rack", -7.0, -7.0, 6.5, 1.3, 2.8, color=(0.30, 0.46, 0.68), accent_color=(0.88, 0.52, 0.16)),
        Obstacle("w_rk2", "Storage Rack A2", "rack", -7.0, -2.5, 6.5, 1.3, 2.8, color=(0.30, 0.46, 0.68), accent_color=(0.88, 0.52, 0.16)),
        Obstacle("w_rk3", "Storage Rack B1", "rack", -7.0, 2.5, 6.5, 1.3, 2.8, color=(0.30, 0.46, 0.68), accent_color=(0.88, 0.52, 0.16)),
        Obstacle("w_rk4", "Storage Rack B2", "rack", -7.0, 7.0, 6.5, 1.3, 2.8, color=(0.30, 0.46, 0.68), accent_color=(0.88, 0.52, 0.16)),
        Obstacle("w_rk5", "Storage Rack C1", "rack", 4.5, -5.0, 6.0, 1.3, 2.8, color=(0.30, 0.46, 0.68), accent_color=(0.88, 0.52, 0.16)),
        Obstacle("w_rk6", "Storage Rack C2", "rack", 4.5, 0.0, 6.0, 1.3, 2.8, color=(0.30, 0.46, 0.68), accent_color=(0.88, 0.52, 0.16)),

        # Crates & Pallets in Loading Zone (South-East)
        Obstacle("w_cr1", "Freight Crate 1", "crate", 10.5, 6.5, 1.4, 1.4, 1.2, color=(0.74, 0.54, 0.30)),
        Obstacle("w_cr2", "Freight Crate 2", "crate", 6.2, 7.2, 1.6, 1.2, 1.0, color=(0.74, 0.54, 0.30)),
        Obstacle("w_cr3", "Pallet Stack", "crate", 11.2, -8.2, 1.5, 1.5, 1.3, color=(0.70, 0.50, 0.28)),

        # Moving Forklifts
        Obstacle(
            "w_fk1", "Moving Forklift 1", "forklift", -1.2, -9.5, 1.4, 0.9, 1.8,
            is_dynamic=True, vx=0.85, vz=0.0,
            patrol_points=[(-1.2, -9.5), (-1.2, 9.5)],
        ),
        Obstacle(
            "w_fk2", "Moving Forklift 2", "forklift", 10.2, 3.5, 1.4, 0.9, 1.8,
            is_dynamic=True, vx=0.75, vz=0.0,
            patrol_points=[(10.2, 3.5), (10.2, -5.5)],
        ),
    ]

    named_destinations = {
        "Dispatch Desk": (-12.5, 0.0),
        "Rack Aisle North": (-7.0, -4.8),
        "Rack Aisle South": (-7.0, 4.8),
        "East Staging": (4.5, -2.5),
        "Loading Bay": (11.5, 9.2),
        "Freight Gate": (12.2, -2.0),
    }

    human_routes = [
        ("worker", [(-12.2, -9.5), (8.5, -9.5), (8.5, 4.2), (-12.2, 4.2)]),
        ("worker", [(-1.5, 0.0), (8.5, 0.0), (8.5, 9.2), (-1.5, 9.2)]),
        ("worker", [(-12.2, 9.2), (-2.2, 9.2), (-2.2, -4.8), (-12.2, -4.8)]),
    ]

    return EnvironmentSpec(
        key="warehouse",
        label="Level 6 - Warehouse",
        bounds=bounds,
        floor_texture="concrete",
        start_pose=(-12.5, 0.0, 0.0),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
