"""
Level 5 - Supermarket Environment for AIRA-NAV.

Features long grocery aisles, refrigerated sections, checkout counters,
moving shopping carts, customers, and restocking pallets.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def build_supermarket() -> EnvironmentSpec:
    bounds = (-14.0, 14.0, -11.0, 11.0)
    obstacles: List[Obstacle] = [
        Obstacle("s_n", "Wall", "wall", 0.0, -10.8, 28.0, 0.4, 2.8, color=(0.92, 0.90, 0.86)),
        Obstacle("s_s", "Wall", "wall", 0.0, 10.8, 28.0, 0.4, 2.8, color=(0.92, 0.90, 0.86)),
        Obstacle("s_w", "Wall", "wall", -13.8, 0.0, 0.4, 22.0, 2.8, color=(0.92, 0.90, 0.86)),
        Obstacle("s_e", "Wall", "wall", 13.8, 0.0, 0.4, 22.0, 2.8, color=(0.92, 0.90, 0.86)),

        # Refrigerators along North wall
        Obstacle("s_fr1", "Dairy Refrigerator", "fridge", -6.5, -9.6, 5.5, 1.0, 2.2, color=(0.82, 0.92, 0.98)),
        Obstacle("s_fr2", "Frozen Foods", "fridge", 2.5, -9.6, 5.5, 1.0, 2.2, color=(0.82, 0.92, 0.98)),
        Obstacle("s_fr3", "Beverage Cooler", "fridge", 10.2, -9.6, 4.5, 1.0, 2.2, color=(0.82, 0.92, 0.98)),

        # Grocery Shelves (Aisles)
        Obstacle("s_sh1", "Aisle 1 Shelf", "shelf", -3.0, -4.5, 8.0, 0.9, 2.0, color=(0.84, 0.62, 0.36)),
        Obstacle("s_sh2", "Aisle 2 Shelf", "shelf", -3.0, -0.5, 8.0, 0.9, 2.0, color=(0.84, 0.62, 0.36)),
        Obstacle("s_sh3", "Aisle 3 Shelf", "shelf", -3.0, 3.5, 8.0, 0.9, 2.0, color=(0.84, 0.62, 0.36)),
        Obstacle("s_sh4", "Aisle 4 Shelf", "shelf", 7.2, -2.5, 5.2, 0.9, 2.0, color=(0.36, 0.68, 0.48)),
        Obstacle("s_sh5", "Aisle 5 Shelf", "shelf", 7.2, 2.0, 5.2, 0.9, 2.0, color=(0.36, 0.68, 0.48)),

        # Checkout Counters (South)
        Obstacle("s_chk1", "Checkout 1", "counter", -7.0, 8.2, 2.6, 0.9, 0.95, color=(0.24, 0.56, 0.78)),
        Obstacle("s_chk2", "Checkout 2", "counter", -1.5, 8.2, 2.6, 0.9, 0.95, color=(0.24, 0.56, 0.78)),
        Obstacle("s_chk3", "Checkout 3", "counter", 4.0, 8.2, 2.6, 0.9, 0.95, color=(0.24, 0.56, 0.78)),

        # Restocking Pallet
        Obstacle("s_pal1", "Restocking Pallet", "crate", 2.8, -2.5, 1.1, 0.9, 0.75, color=(0.76, 0.56, 0.32)),

        # Moving Shopping Carts
        Obstacle(
            "s_cart1", "Shopping Cart 1", "shopping_cart", -10.0, -2.5, 0.85, 0.55, 0.95,
            color=(0.72, 0.75, 0.78), is_dynamic=True, vx=0.55, vz=0.0,
            patrol_points=[(-10.0, -2.5), (2.0, -2.5)],
        ),
        Obstacle(
            "s_cart2", "Shopping Cart 2", "shopping_cart", 10.5, 5.8, 0.85, 0.55, 0.95,
            color=(0.72, 0.75, 0.78), is_dynamic=True, vx=0.55, vz=0.0,
            patrol_points=[(10.5, 5.8), (-10.0, 5.8)],
        ),
    ]

    named_destinations = {
        "Entrance": (-11.5, 8.2),
        "Dairy Section": (-6.5, -7.2),
        "Frozen Foods": (2.5, -7.2),
        "Aisle 2": (-3.0, 1.5),
        "Produce East": (11.2, 0.0),
        "Checkout Lane": (-4.2, 6.2),
    }

    human_routes = [
        ("customer", [(-10.5, -6.8), (10.5, -6.8), (10.5, 5.4), (-10.5, 5.4)]),
        ("customer", [(-9.5, 1.5), (2.5, 1.5), (2.5, -2.5), (-9.5, -2.5)]),
        ("worker", [(2.8, -6.5), (2.8, 5.5), (11.0, 5.5), (11.0, -6.5)]),
        ("customer", [(-9.5, 6.2), (6.5, 6.2), (6.5, 9.6), (-9.5, 9.6)]),
    ]

    return EnvironmentSpec(
        key="supermarket",
        label="Level 5 - Supermarket",
        bounds=bounds,
        floor_texture="supermarket_tile",
        start_pose=(-11.5, 8.2, -1.57),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
