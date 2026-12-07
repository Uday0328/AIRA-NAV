"""
Level 3 - Classroom Environment for AIRA-NAV.

Features narrow desk passages, teacher desk, blackboard, projector stand,
cupboards, student bags, and moving students/teachers.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def build_classroom() -> EnvironmentSpec:
    bounds = (-10.0, 10.0, -8.5, 8.5)
    obstacles: List[Obstacle] = [
        Obstacle("cl_n", "Wall", "wall", 0.0, -8.3, 20.0, 0.4, 2.6, color=(0.90, 0.88, 0.82)),
        Obstacle("cl_s", "Wall", "wall", 0.0, 8.3, 20.0, 0.4, 2.6, color=(0.90, 0.88, 0.82)),
        Obstacle("cl_w", "Wall", "wall", -9.8, 0.0, 0.4, 17.0, 2.6, color=(0.90, 0.88, 0.82)),
        Obstacle("cl_e", "Wall", "wall", 9.8, 0.0, 0.4, 17.0, 2.6, color=(0.90, 0.88, 0.82)),

        # Blackboard & Teacher Desk (North front)
        Obstacle("cl_board", "Blackboard", "wall", 0.0, -7.8, 7.5, 0.18, 2.1, color=(0.14, 0.30, 0.20)),
        Obstacle("cl_tdesk", "Teacher Desk", "desk", -4.2, -5.8, 2.2, 0.9, 0.82,
                 color=(0.64, 0.44, 0.26), accent_color=(0.25, 0.25, 0.28)),
        Obstacle("cl_proj", "Projector Stand", "trolley", 0.0, -4.6, 0.65, 0.65, 1.15, color=(0.30, 0.34, 0.40)),

        # Cupboards along West & East walls
        Obstacle("cl_cup1", "Storage Cupboard 1", "cupboard", -9.0, -3.0, 0.8, 2.4, 2.0, color=(0.66, 0.50, 0.34)),
        Obstacle("cl_cup2", "Storage Cupboard 2", "cupboard", -9.0, 2.5, 0.8, 2.4, 2.0, color=(0.66, 0.50, 0.34)),
        Obstacle("cl_cup3", "Book Cupboard", "cupboard", 9.0, 0.0, 0.8, 2.8, 2.0, color=(0.66, 0.50, 0.34)),
    ]

    # Grid of student desks creating narrow navigable aisles
    idx = 0
    for row_z in (-2.0, 0.8, 3.6, 6.2):
        for col_x in (-5.6, -2.0, 2.0, 5.6):
            idx += 1
            obstacles.append(
                Obstacle(
                    f"cl_desk_{idx}", f"Student Desk {idx}", "desk",
                    col_x, row_z, 1.45, 0.72, 0.76,
                    color=(0.74, 0.56, 0.36), accent_color=(0.30, 0.32, 0.36),
                )
            )
            if idx % 3 == 0:
                obstacles.append(
                    Obstacle(
                        f"cl_bag_{idx}", f"Student Bag {idx}", "crate",
                        col_x + 0.95, row_z + 0.15, 0.38, 0.32, 0.42,
                        color=(0.22, 0.38, 0.68),
                    )
                )

    named_destinations = {
        "Teacher Podium": (-1.8, -6.2),
        "Front Left Aisle": (-7.4, -3.2),
        "Center Aisle": (0.0, 2.2),
        "Back Row": (0.0, 7.2),
        "East Cupboard": (7.4, 0.0),
        "Back Right Corner": (7.4, 6.2),
    }

    human_routes = [
        ("teacher", [(-6.5, -5.0), (5.5, -5.0), (5.5, -6.4), (-6.5, -6.4)]),
        ("student", [(0.0, -3.4), (0.0, 7.2), (-3.8, 7.2), (-3.8, -3.4)]),
        ("student", [(3.8, -3.4), (3.8, 7.2), (7.4, 7.2), (7.4, -3.4)]),
        ("student", [(-7.4, 5.0), (-7.4, -3.4), (0.0, -3.4), (0.0, 5.0)]),
    ]

    return EnvironmentSpec(
        key="classroom",
        label="Level 3 - Classroom",
        bounds=bounds,
        floor_texture="wood",
        start_pose=(-7.4, 6.8, -1.57),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
