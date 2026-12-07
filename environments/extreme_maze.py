"""
Procedural 3D Maze & AIRA-NAV EXTREME AUTONOMOUS CHALLENGE Environment.

Generates large, complex, guaranteed-solvable 3D mazes with:
- Tall walls, narrow corridors, and tight doorways
- Multiple dead ends, U-shaped traps, and S-shaped passages
- Multiple intersections and alternative routes to the destination
- Randomized static obstacles + moving dynamic obstacles
- Four difficulty levels: EASY, MEDIUM, HARD, EXTREME
"""

from __future__ import annotations

import random
from typing import Dict, List, Set, Tuple

from environments.base_env import EnvironmentSpec
from simulation.collision import check_point_clearance
from simulation.obstacles import Obstacle

MAZE_PRESETS = {
    "EASY": {"cols": 7, "rows": 5, "cell_size": 3.4, "braid": 0.45, "extra_obs": 6, "moving": 2},
    "MEDIUM": {"cols": 9, "rows": 7, "cell_size": 3.2, "braid": 0.35, "extra_obs": 12, "moving": 4},
    "HARD": {"cols": 11, "rows": 9, "cell_size": 3.0, "braid": 0.25, "extra_obs": 18, "moving": 6},
    "EXTREME": {"cols": 13, "rows": 9, "cell_size": 2.9, "braid": 0.22, "extra_obs": 26, "moving": 8},
}


def _wall(obs_id: str, x: float, z: float, w: float, d: float, h: float = 2.8) -> Obstacle:
    return Obstacle(
        obs_id=obs_id,
        name="Maze Wall",
        category="wall",
        x=x,
        z=z,
        width=w,
        depth=d,
        height=h,
        color=(0.74, 0.78, 0.84),
        accent_color=(0.32, 0.38, 0.46),
        texture="wall",
    )


def _carve_braided_maze(cols: int, rows: int, braid_prob: float, rng: random.Random) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Return a set of open passages (undirected cell pairs) using randomized DFS + braiding."""
    visited: Set[Tuple[int, int]] = {(0, 0)}
    stack: List[Tuple[int, int]] = [(0, 0)]
    passages: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def add_passage(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        passages.add((min(a, b), max(a, b)))

    def neighbors(c: int, r: int) -> List[Tuple[int, int]]:
        out = []
        for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nc, nr = c + dc, r + dr
            if 0 <= nc < cols and 0 <= nr < rows:
                out.append((nc, nr))
        return out

    while stack:
        curr = stack[-1]
        unvisited = [n for n in neighbors(*curr) if n not in visited]
        if unvisited:
            nxt = rng.choice(unvisited)
            add_passage(curr, nxt)
            visited.add(nxt)
            stack.append(nxt)
        else:
            stack.pop()

    # Braid some dead ends to create multiple routes & intersections while keeping dead-end traps
    for r in range(rows):
        for c in range(cols):
            cell = (c, r)
            open_nbrs = [n for n in neighbors(c, r) if (min(cell, n), max(cell, n)) in passages]
            if len(open_nbrs) == 1 and rng.random() < braid_prob:
                closed_nbrs = [n for n in neighbors(c, r) if n not in open_nbrs]
                if closed_nbrs:
                    add_passage(cell, rng.choice(closed_nbrs))

    return passages


def build_extreme_maze(difficulty: str = "EXTREME", seed: int = 42) -> EnvironmentSpec:
    """Build a procedural 3D maze environment verified for reachability."""
    diff = difficulty.upper() if difficulty.upper() in MAZE_PRESETS else "EXTREME"
    cfg = MAZE_PRESETS[diff]
    cols, rows = cfg["cols"], cfg["rows"]
    cs = cfg["cell_size"]
    rng = random.Random(seed)

    half_w = (cols * cs) * 0.5
    half_h = (rows * cs) * 0.5
    bounds = (-half_w, half_w, -half_h, half_h)

    def cell_center(c: int, r: int) -> Tuple[float, float]:
        return (-half_w + (c + 0.5) * cs, -half_h + (r + 0.5) * cs)

    passages = _carve_braided_maze(cols, rows, cfg["braid"], rng)

    obstacles: List[Obstacle] = [
        _wall("mz_n", 0.0, -half_h + 0.18, cols * cs, 0.36),
        _wall("mz_s", 0.0, half_h - 0.18, cols * cs, 0.36),
        _wall("mz_w", -half_w + 0.18, 0.0, 0.36, rows * cs),
        _wall("mz_e", half_w - 0.18, 0.0, 0.36, rows * cs),
    ]

    wall_t = 0.28
    # Internal vertical walls between (c, r) and (c+1, r)
    wid = 0
    for r in range(rows):
        for c in range(cols - 1):
            a, b = (c, r), (c + 1, r)
            if (a, b) not in passages:
                wid += 1
                wx = -half_w + (c + 1) * cs
                wz = -half_h + (r + 0.5) * cs
                obstacles.append(_wall(f"mz_vw_{wid}", wx, wz, wall_t, cs + wall_t * 0.5))
            elif rng.random() < 0.22:
                # Narrow doorway pillar on one side of an open passage
                wid += 1
                wx = -half_w + (c + 1) * cs
                wz = -half_h + (r + 0.18) * cs
                obstacles.append(_wall(f"mz_door_{wid}", wx, wz, 0.32, cs * 0.32, h=2.5))

    # Internal horizontal walls between (c, r) and (c, r+1)
    for r in range(rows - 1):
        for c in range(cols):
            a, b = (c, r), (c, r + 1)
            if (a, b) not in passages:
                wid += 1
                wx = -half_w + (c + 0.5) * cs
                wz = -half_h + (r + 1) * cs
                obstacles.append(_wall(f"mz_hw_{wid}", wx, wz, cs + wall_t * 0.5, wall_t))

    start_pt = cell_center(0, 0)
    goal_pt = cell_center(cols - 1, rows - 1)
    mid_pt = cell_center(cols // 2, rows // 2)
    ne_pt = cell_center(cols - 1, 0)
    sw_pt = cell_center(0, rows - 1)
    ec_pt = cell_center(cols - 2, rows // 2)

    protected = [start_pt, goal_pt, mid_pt, ne_pt, sw_pt, ec_pt]

    # Add randomized irregular obstacles (crates, racks, S-bend / U-trap blockers)
    placed = 0
    for attempt in range(cfg["extra_obs"] * 8):
        if placed >= cfg["extra_obs"]:
            break
        px = rng.uniform(-half_w + 1.5, half_w - 1.5)
        pz = rng.uniform(-half_h + 1.5, half_h - 1.5)
        if any(((px - sx) ** 2 + (pz - sz) ** 2) < 1.8 ** 2 for sx, sz in protected):
            continue
        blocked, _, _ = check_point_clearance(px, pz, 0.65, obstacles, bounds)
        if not blocked:
            placed += 1
            if placed % 3 == 0:
                obstacles.append(
                    Obstacle(
                        f"mz_cyl_{placed}", f"Maze Pillar {placed}", "pillar",
                        px, pz, 0.56, 0.56, 1.8, shape="cylinder", radius=0.28,
                        color=(0.86, 0.54, 0.22),
                    )
                )
            else:
                obstacles.append(
                    Obstacle(
                        f"mz_crate_{placed}", f"Maze Obstacle {placed}", "crate",
                        px, pz, rng.uniform(0.55, 0.85), rng.uniform(0.55, 0.85), rng.uniform(0.9, 1.5),
                        yaw=rng.uniform(-0.6, 0.6), color=(0.76, 0.46, 0.26),
                    )
                )

    # Moving dynamic obstacles patrolling open cells
    dyn_placed = 0
    for i in range(cfg["moving"] * 6):
        if dyn_placed >= cfg["moving"]:
            break
        c = rng.randrange(1, cols - 1)
        r = rng.randrange(1, rows - 1)
        p1 = cell_center(c, r)
        if any(((p1[0] - sx) ** 2 + (p1[1] - sz) ** 2) < 1.8 ** 2 for sx, sz in protected):
            continue
        nbrs = []
        for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nc, nr = c + dc, r + dr
            if 0 <= nc < cols and 0 <= nr < rows:
                a, b = min((c, r), (nc, nr)), max((c, r), (nc, nr))
                if (a, b) in passages:
                    nbrs.append(cell_center(nc, nr))
        if nbrs:
            p2 = rng.choice(nbrs)
            dyn_placed += 1
            obstacles.append(
                Obstacle(
                    f"mz_dyn_{dyn_placed}", f"Moving Patrol Obstacle {dyn_placed}", "trolley",
                    p1[0], p1[1], 0.68, 0.48, 1.05,
                    color=(0.92, 0.34, 0.22), is_dynamic=True, vx=0.65, vz=0.0,
                    patrol_points=[p1, p2],
                )
            )

    named_destinations = {
        "North-West Start Zone": start_pt,
        "Extreme Challenge Goal": goal_pt,
        "Central Intersection": mid_pt,
        "North-East Sector": ne_pt,
        "South-West Sector": sw_pt,
        "East Approach": ec_pt,
    }

    # Human agents patrolling open corridors
    human_routes: List[Tuple[str, List[Tuple[float, float]]]] = [
        ("worker", [mid_pt, ne_pt, mid_pt, sw_pt]),
        ("worker", [ne_pt, goal_pt, mid_pt]),
    ]

    label = (
        "AIRA-NAV EXTREME AUTONOMOUS CHALLENGE"
        if diff == "EXTREME"
        else f"Procedural 3D Maze ({diff})"
    )

    spec = EnvironmentSpec(
        key="extreme_maze",
        label=label,
        bounds=bounds,
        floor_texture="concrete",
        start_pose=(start_pt[0], start_pt[1], 0.0),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
    # Guarantee 100% solvability by pruning any random extra obstacle that pinches a sole corridor
    reach = spec.verify_all_destinations()
    if not all(reach.values()):
        for idx in range(len(obstacles) - 1, -1, -1):
            if obstacles[idx].obs_id.startswith(("mz_crate_", "mz_cyl_", "mz_door_")):
                removed = obstacles.pop(idx)
                if all(spec.verify_all_destinations().values()):
                    break
                # Keep removed if still blocked, continue pruning offending blockers
        if not all(spec.verify_all_destinations().values()):
            obstacles[:] = [o for o in obstacles if not o.obs_id.startswith(("mz_crate_", "mz_cyl_", "mz_door_"))]
    return spec
