"""
A* and Dijkstra Global Path Planning for AIRA-NAV.

Builds an occupancy grid from environment obstacles inflated by the robot's
physical radius + safety margin, plans optimal paths via A* or Dijkstra, and
applies line-of-sight path smoothing.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from simulation.collision import check_point_clearance
from simulation.obstacles import Obstacle


class PathPlanner:
    """Grid-based A* and Dijkstra path planner with dynamic replanning."""

    def __init__(
        self,
        bounds: Tuple[float, float, float, float],
        cell_size: float = 0.32,
    ) -> None:
        self.bounds = bounds
        self.cell_size = cell_size
        min_x, max_x, min_z, max_z = bounds
        self.min_x = min_x
        self.min_z = min_z
        self.cols = max(4, int(math.ceil((max_x - min_x) / cell_size)))
        self.rows = max(4, int(math.ceil((max_z - min_z) / cell_size)))
        self.grid = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self._static_grid: Optional[np.ndarray] = None
        self._static_obs_count: int = -1
        self.replan_count = 0

    def build_occupancy_grid(
        self,
        obstacles: List[Obstacle],
        include_dynamic: bool = True,
        inflation: float = config.ROBOT_RADIUS + 0.04,
    ) -> None:
        static_obs = [o for o in obstacles if not o.is_dynamic]
        # Cache static occupancy grid so replanning in large mazes stays fast
        if self._static_grid is None or self._static_obs_count != len(static_obs):
            sg = np.zeros((self.rows, self.cols), dtype=np.uint8)
            for obs in static_obs:
                rad = obs.bounding_radius + inflation
                c0 = max(0, int((obs.x - rad - self.min_x) / self.cell_size))
                c1 = min(self.cols - 1, int((obs.x + rad - self.min_x) / self.cell_size))
                r0 = max(0, int((obs.z - rad - self.min_z) / self.cell_size))
                r1 = min(self.rows - 1, int((obs.z + rad - self.min_z) / self.cell_size))
                for r in range(r0, r1 + 1):
                    wz = self.min_z + (r + 0.5) * self.cell_size
                    for c in range(c0, c1 + 1):
                        wx = self.min_x + (c + 0.5) * self.cell_size
                        if obs.contains_point(wx, wz, margin=inflation):
                            sg[r, c] = 1
            self._static_grid = sg
            self._static_obs_count = len(static_obs)

        np.copyto(self.grid, self._static_grid)
        if include_dynamic:
            for obs in obstacles:
                if not obs.is_dynamic:
                    continue
                rad = obs.bounding_radius + inflation
                c0 = max(0, int((obs.x - rad - self.min_x) / self.cell_size))
                c1 = min(self.cols - 1, int((obs.x + rad - self.min_x) / self.cell_size))
                r0 = max(0, int((obs.z - rad - self.min_z) / self.cell_size))
                r1 = min(self.rows - 1, int((obs.z + rad - self.min_z) / self.cell_size))
                for r in range(r0, r1 + 1):
                    wz = self.min_z + (r + 0.5) * self.cell_size
                    for c in range(c0, c1 + 1):
                        wx = self.min_x + (c + 0.5) * self.cell_size
                        if obs.contains_point(wx, wz, margin=inflation):
                            self.grid[r, c] = 1

    def world_to_cell(self, x: float, z: float) -> Tuple[int, int]:
        c = max(0, min(self.cols - 1, int((x - self.min_x) / self.cell_size)))
        r = max(0, min(self.rows - 1, int((z - self.min_z) / self.cell_size)))
        return (c, r)

    def cell_to_world(self, c: int, r: int) -> Tuple[float, float]:
        return (
            self.min_x + (c + 0.5) * self.cell_size,
            self.min_z + (r + 0.5) * self.cell_size,
        )

    def _nearest_free_cell(self, cell: Tuple[int, int]) -> Tuple[int, int]:
        if self.grid[cell[1], cell[0]] == 0:
            return cell
        for rad in range(1, 6):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    nc, nr = cell[0] + dc, cell[1] + dr
                    if 0 <= nc < self.cols and 0 <= nr < self.rows and self.grid[nr, nc] == 0:
                        return (nc, nr)
        return cell

    def plan(
        self,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        algorithm: str = "astar",
        dead_end_cells: Optional[set[Tuple[int, int]]] = None,
        risk_points: Optional[List[Tuple[float, float, float]]] = None,
    ) -> List[Tuple[float, float]]:
        """Compute a route balancing length, static clearance, dead-ends, and predicted pedestrian risk."""
        sc = self._nearest_free_cell(self.world_to_cell(*start))
        gc = self._nearest_free_cell(self.world_to_cell(*goal))
        use_heuristic = algorithm.lower() != "dijkstra"
        dead_ends = dead_end_cells or set()

        risk_cells: Dict[Tuple[int, int], float] = {}
        if risk_points:
            for rx, rz, pen in risk_points:
                rc = self.world_to_cell(rx, rz)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nc, nr = rc[0] + dc, rc[1] + dr
                        if 0 <= nc < self.cols and 0 <= nr < self.rows:
                            risk_cells[(nc, nr)] = max(risk_cells.get((nc, nr), 0.0), pen)

        open_heap: list[Tuple[float, Tuple[int, int]]] = [(0.0, sc)]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {sc: 0.0}
        closed: set[Tuple[int, int]] = set()

        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
        )

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == gc:
                raw_cells = [current]
                while current in came_from:
                    current = came_from[current]
                    raw_cells.append(current)
                raw_cells.reverse()
                world_pts = [self.cell_to_world(c, r) for c, r in raw_cells]
                world_pts[-1] = goal
                return self._smooth_path(world_pts)

            if current in closed:
                continue
            closed.add(current)

            cc, cr = current
            for dc, dr, step_cost in neighbors:
                nc, nr = cc + dc, cr + dr
                if not (0 <= nc < self.cols and 0 <= nr < self.rows):
                    continue
                if self.grid[nr, nc] == 1 and (nc, nr) != gc:
                    continue
                # Prevent corner cutting on diagonals
                if dc != 0 and dr != 0:
                    if self.grid[cr, nc] == 1 or self.grid[nr, cc] == 1:
                        continue

                extra = (3.0 if (nc, nr) in dead_ends else 0.0) + risk_cells.get((nc, nr), 0.0)
                tentative_g = g_score[current] + step_cost + extra
                nxt = (nc, nr)
                if tentative_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    h = math.hypot(gc[0] - nc, gc[1] - nr) if use_heuristic else 0.0
                    heapq.heappush(open_heap, (tentative_g + h, nxt))

        return []

    def is_path_blocked(
        self,
        path: List[Tuple[float, float]],
        robot_pos: Tuple[float, float],
        lookahead_dist: float = 4.5,
    ) -> bool:
        """Return True only if an upcoming segment of path within lookahead_dist is blocked."""
        if len(path) < 2:
            return True
        checked = 0.0
        prev = robot_pos
        for pt in path:
            seg = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
            if not self._has_line_of_sight(prev, pt):
                return True
            checked += seg
            prev = pt
            if checked >= lookahead_dist:
                break
        return False

    def _has_line_of_sight(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> bool:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(2, int(dist / (self.cell_size * 0.5)))
        for i in range(1, steps):
            t = i / steps
            x = p1[0] + t * (p2[0] - p1[0])
            z = p1[1] + t * (p2[1] - p1[1])
            c, r = self.world_to_cell(x, z)
            if self.grid[r, c] == 1:
                return False
        return True

    def _smooth_path(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        smoothed = [pts[0]]
        idx = 0
        n = len(pts)
        while idx < n - 1:
            # Cap lookahead window to 18 nodes for O(N) smoothing speed in large mazes
            hi = min(n - 1, idx + 18)
            farthest = idx + 1
            for j in range(hi, idx + 1, -1):
                if self._has_line_of_sight(pts[idx], pts[j]):
                    farthest = j
                    break
            smoothed.append(pts[farthest])
            idx = farthest
        return smoothed
