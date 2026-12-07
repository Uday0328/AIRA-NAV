"""
Level 2 - College Campus Environment for AIRA-NAV.

Zones: Academic Hall, Robotics Lab, Central Library, Campus Walkway,
Student Gathering Plaza, Construction Zone.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def _wall(obs_id: str, x: float, z: float, w: float, d: float) -> Obstacle:
    return Obstacle(
        obs_id=obs_id, name="Campus Wall", category="wall",
        x=x, z=z, width=w, depth=d, height=2.8,
        color=(0.82, 0.80, 0.76), accent_color=(0.45, 0.42, 0.38), texture="wall",
    )


def build_college() -> EnvironmentSpec:
    bounds = (-15.0, 15.0, -12.0, 12.0)
    obstacles: List[Obstacle] = [
        _wall("c_n", 0.0, -11.8, 30.0, 0.4),
        _wall("c_s", 0.0, 11.8, 30.0, 0.4),
        _wall("c_w", -14.8, 0.0, 0.4, 24.0),
        _wall("c_e", 14.8, 0.0, 0.4, 24.0),

        # Academic Building & Robotics Lab (North Wing)
        _wall("c_nw1", -4.0, -7.8, 0.3, 7.6),
        _wall("c_nw2", 5.0, -7.8, 0.3, 7.6),
        _wall("c_nf1", -11.5, -4.0, 6.2, 0.3),
        _wall("c_nf2", -0.5, -4.0, 4.2, 0.3),
        _wall("c_nf3", 10.5, -4.0, 8.2, 0.3),

        # Library (South-West)
        _wall("c_sw1", -2.5, 7.8, 0.3, 7.6),
        _wall("c_sf1", -11.0, 4.0, 7.2, 0.3),

        # Robotics Lab Desks
        Obstacle("c_lab_d1", "Lab Bench 1", "desk", 0.5, -8.5, 2.8, 0.9, 0.85, color=(0.55, 0.60, 0.68)),
        Obstacle("c_lab_d2", "Lab Bench 2", "desk", 0.5, -6.4, 2.8, 0.9, 0.85, color=(0.55, 0.60, 0.68)),

        # Lecture Hall Tables (North-West)
        Obstacle("c_lec_1", "Lecture Table 1", "table", -9.8, -8.5, 2.6, 0.8, 0.78, color=(0.72, 0.56, 0.38)),
        Obstacle("c_lec_2", "Lecture Table 2", "table", -9.8, -6.5, 2.6, 0.8, 0.78, color=(0.72, 0.56, 0.38)),

        # Library Shelves & Study Tables (South-West)
        Obstacle("c_lib_s1", "Library Shelf 1", "shelf", -11.2, 8.8, 2.6, 0.65, 2.2, color=(0.52, 0.36, 0.24)),
        Obstacle("c_lib_s2", "Library Shelf 2", "shelf", -6.4, 8.8, 2.6, 0.65, 2.2, color=(0.52, 0.36, 0.24)),
        Obstacle("c_lib_t1", "Study Table", "table", -8.8, 6.2, 2.2, 1.0, 0.76, color=(0.68, 0.52, 0.34)),

        # Campus Courtyard Trees & Benches
        Obstacle("c_tree1", "Campus Oak 1", "tree", 2.0, 1.5, 1.2, 1.2, 3.2, shape="cylinder", radius=0.58),
        Obstacle("c_tree2", "Campus Oak 2", "tree", 9.5, 2.0, 1.2, 1.2, 3.2, shape="cylinder", radius=0.58),
        Obstacle("c_bench1", "Student Bench 1", "bench", 4.5, 0.2, 2.0, 0.65, 0.82, color=(0.62, 0.42, 0.24)),
        Obstacle("c_bench2", "Student Bench 2", "bench", 7.5, 5.5, 2.0, 0.65, 0.82, color=(0.62, 0.42, 0.24)),

        # Parked Bicycles & Construction Materials
        Obstacle("c_bike1", "Parked Bicycle Rack", "cart", -4.5, 1.8, 1.6, 0.65, 0.95, color=(0.24, 0.45, 0.68)),
        Obstacle("c_const1", "Construction Pallet", "crate", 11.2, 8.2, 1.8, 1.2, 0.85, color=(0.88, 0.54, 0.16)),
        Obstacle("c_const2", "Construction Barrier", "crate", 8.5, 8.6, 1.6, 0.5, 0.95, color=(0.92, 0.42, 0.12)),
    ]

    named_destinations = {
        "Main Entrance": (-12.5, 0.0),
        "Lecture Hall": (-8.2, -5.2),
        "Robotics Lab": (1.5, -5.2),
        "Dean Office": (9.5, -7.8),
        "Central Library": (-8.8, 7.4),
        "Student Plaza": (5.2, 2.6),
        "East Walkway": (11.5, 5.0),
    }

    human_routes = [
        ("student", [(-12.0, -1.2), (-2.0, -1.2), (6.0, -1.2), (12.0, -1.2), (12.0, 2.4), (-12.0, 2.4)]),
        ("student", [(-6.8, -5.5), (-6.8, 1.0), (-6.8, 5.2), (-1.5, 5.2), (-1.5, -1.5)]),
        ("teacher", [(1.5, -5.2), (1.5, -1.5), (8.5, -1.5), (8.5, -6.5)]),
        ("student", [(3.5, 7.5), (3.5, 2.0), (11.0, 2.0), (11.0, 6.2)]),
        ("worker", [(7.5, 6.8), (12.2, 6.8), (12.2, 4.2), (7.5, 4.2)]),
    ]

    return EnvironmentSpec(
        key="college",
        label="Level 2 - College Campus",
        bounds=bounds,
        floor_texture="concrete",
        start_pose=(-12.5, 0.0, 0.0),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
