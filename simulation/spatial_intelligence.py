"""
Phase 15: LiDAR-Based Autonomous Spatial Intelligence & Dynamic Occupancy Mapping.

Derives all spatial understanding purely from 360-degree LiDAR observations
and robot odometry (no hidden environment labels or ground-truth shortcuts):
- Corridor width & doorway clearance estimation
- Spatial topology classification (OPEN_SPACE, WIDE_CORRIDOR, NARROW_CORRIDOR,
  DOORWAY_APPROACH, JUNCTION, DEAD_END, BLOCKED_PASSAGE)
- Best navigable gap & safe waiting pocket selection
- Dynamic occupancy grid (-1=unexplored, 0=free, 1=occupied) with change
  detection, visit memory, exploration coverage %, and frontier target selection
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

import config
from simulation.lidar import LidarScan
from simulation.robot import Robot


@dataclass
class SpatialState:
    classification: str          # OPEN_SPACE, WIDE_CORRIDOR, NARROW_CORRIDOR, DOORWAY_APPROACH, JUNCTION, DEAD_END, BLOCKED_PASSAGE
    corridor_width: float        # Estimated lateral width (m)
    doorway_clearance: float     # Estimated forward passage width (m)
    best_gap_angle: float        # Relative angle (rad) to widest open LiDAR gap
    best_gap_width: float        # Estimated clearance of best gap (m)
    safe_wait_angle: float       # Relative angle toward safest nearby pocket
    exploration_coverage: float  # Percentage [0..100] of mapped world
    map_changes_detected: int    # Count of newly blocked cells detected in mapped area


class DynamicOccupancyMap:
    """LiDAR-updated 2D occupancy & exploration grid."""

    def __init__(self, bounds: Tuple[float, float, float, float], cell_size: float = 0.55) -> None:
        self.bounds = bounds
        self.cell_size = cell_size
        min_x, max_x, min_z, max_z = bounds
        self.min_x = min_x
        self.min_z = min_z
        self.cols = max(4, int(math.ceil((max_x - min_x) / cell_size)))
        self.rows = max(4, int(math.ceil((max_z - min_z) / cell_size)))
        self.grid = np.full((self.rows, self.cols), -1, dtype=np.int8)  # -1 unexplored, 0 free, 1 occupied
        self.visits = np.zeros((self.rows, self.cols), dtype=np.int16)
        self.change_count = 0
        self.failed_frontiers: List[Tuple[float, float]] = []

    def reset(self) -> None:
        self.grid.fill(-1)
        self.visits.fill(0)
        self.change_count = 0
        self.failed_frontiers.clear()

    def mark_failed_frontier(self, x: float, z: float) -> None:
        """Remember an unreachable or timed-out frontier so it is not re-selected."""
        if not self._is_failed_frontier(x, z, radius=0.6):
            self.failed_frontiers.append((x, z))
            if len(self.failed_frontiers) > 64:
                self.failed_frontiers.pop(0)

    def _is_failed_frontier(self, x: float, z: float, radius: float = 1.15) -> bool:
        return any(math.hypot(x - fx, z - fz) < radius for fx, fz in self.failed_frontiers)

    def world_to_cell(self, x: float, z: float) -> Tuple[int, int]:
        c = max(0, min(self.cols - 1, int((x - self.min_x) / self.cell_size)))
        r = max(0, min(self.rows - 1, int((z - self.min_z) / self.cell_size)))
        return (c, r)

    def cell_to_world(self, c: int, r: int) -> Tuple[float, float]:
        return (self.min_x + (c + 0.5) * self.cell_size, self.min_z + (r + 0.5) * self.cell_size)

    def update(self, robot: Robot, scan: LidarScan) -> int:
        """Ray-march LiDAR beams into the occupancy grid and detect newly blocked cells."""
        rc, rr = self.world_to_cell(robot.x, robot.z)
        self.visits[rr, rc] += 1
        self.grid[rr, rc] = 0
        new_changes = 0

        step = self.cell_size * 0.85
        for ang, dist in zip(scan.angles, scan.distances):
            d_end = min(float(dist), config.LIDAR_MAX_RANGE - 0.15)
            ca, sa = math.cos(float(ang)), math.sin(float(ang))
            d = step
            while d < d_end - self.cell_size * 0.4:
                wx = robot.x + d * ca
                wz = robot.z + d * sa
                c, r = self.world_to_cell(wx, wz)
                self.grid[r, c] = 0
                d += step
            if float(dist) < config.LIDAR_MAX_RANGE - 0.2:
                hx = robot.x + float(dist) * ca
                hz = robot.z + float(dist) * sa
                hc, hr = self.world_to_cell(hx, hz)
                if self.grid[hr, hc] == 0:
                    new_changes += 1
                self.grid[hr, hc] = 1

        self.change_count += new_changes
        return new_changes

    @property
    def coverage_pct(self) -> float:
        known = int(np.sum(self.grid >= 0))
        return 100.0 * known / max(1, self.grid.size)

    def select_frontier_target(self, robot: Robot) -> Optional[Tuple[float, float]]:
        """Select a reachable, low-visit free cell adjacent to unexplored space."""
        free_cells = np.argwhere(self.grid == 0)
        if len(free_cells) == 0:
            return None

        best_score = -1e9
        best_pt: Optional[Tuple[float, float]] = None
        # Sample up to 250 free cells for fast frontier selection
        stride = max(1, len(free_cells) // 250)
        for r, c in free_cells[::stride]:
            has_unexplored = False
            free_neighbors = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    val = self.grid[nr, nc]
                    if val == -1:
                        has_unexplored = True
                    elif val == 0:
                        free_neighbors += 1
            if not has_unexplored or free_neighbors < 2:
                continue
            wx, wz = self.cell_to_world(int(c), int(r))
            if self._is_failed_frontier(wx, wz):
                continue
            dist = math.hypot(wx - robot.x, wz - robot.z)
            if dist < 1.1:
                continue
            # Prefer reachable medium-range frontiers over distant corners behind obstacles
            score = -abs(dist - 3.0) * 0.65 - float(self.visits[r, c]) * 3.5 + free_neighbors * 0.35
            if score > best_score:
                best_score = score
                best_pt = (wx, wz)
        if best_pt is None and len(self.failed_frontiers) > 4:
            # Expire older failed frontiers so exploration can revisit newly opened space
            self.failed_frontiers = self.failed_frontiers[len(self.failed_frontiers) // 2 :]
        return best_pt

    @property
    def revisit_ratio(self) -> float:
        visited = int(np.sum(self.visits > 0))
        total_visits = int(np.sum(self.visits))
        if total_visits == 0:
            return 0.0
        return round(max(0.0, 1.0 - visited / total_visits), 3)


class SpatialIntelligence:
    """LiDAR-derived spatial topology analyzer and dynamic mapper."""

    def __init__(self, bounds: Tuple[float, float, float, float]) -> None:
        self.occ_map = DynamicOccupancyMap(bounds)

    def reset(self, bounds: Optional[Tuple[float, float, float, float]] = None) -> None:
        if bounds is not None:
            self.occ_map = DynamicOccupancyMap(bounds)
        else:
            self.occ_map.reset()

    def analyze(self, robot: Robot, scan: LidarScan, update_map: bool = True) -> SpatialState:
        changes = self.occ_map.update(robot, scan) if update_map else 0

        # Lateral corridor width estimation (left + right perpendicular rays)
        corridor_width = float(scan.left_min + scan.right_min)

        # Forward doorway clearance: measure lateral span of front-sector rays that clear > 1.8m
        rel = scan.relative_angles
        dists = scan.distances
        front_rays = [(float(a), float(d)) for a, d in zip(rel, dists) if abs(a) <= 0.70]
        open_front = [a for a, d in front_rays if d > 1.8]
        if len(open_front) >= 2:
            ang_span = max(open_front) - min(open_front)
            doorway_clearance = max(0.5, 2.0 * min(scan.front_min, 2.5) * math.sin(ang_span * 0.5))
        else:
            doorway_clearance = min(corridor_width, float(scan.front_min))

        # Best navigable gap (smoothed 3-ray window)
        n = len(dists)
        best_idx = 0
        best_val = -1.0
        for i in range(n):
            v = float(dists[(i - 1) % n] + dists[i] + dists[(i + 1) % n]) / 3.0
            # Mild forward preference so we don't spin backward unnecessarily
            v += 0.25 * math.cos(float(rel[i]))
            if v > best_val:
                best_val = v
                best_idx = i
        best_gap_angle = float(rel[best_idx])
        best_gap_width = float(dists[best_idx])

        # Safe waiting pocket (highest clearance outside direct front cone)
        side_indices = [i for i in range(n) if abs(float(rel[i])) > 0.65]
        safe_idx = max(side_indices, key=lambda i: float(dists[i])) if side_indices else best_idx
        safe_wait_angle = float(rel[safe_idx])

        # Spatial topology classification purely from LiDAR geometry
        if scan.front_min < 0.58 and scan.left_min < 0.72 and scan.right_min < 0.72:
            classification = "DEAD_END"
        elif scan.front_min < 0.70 and len(open_front) == 0:
            classification = "BLOCKED_PASSAGE"
        elif corridor_width < 1.55 and scan.front_min > 1.3:
            classification = "NARROW_CORRIDOR"
        elif doorway_clearance < 1.50 and scan.front_min > 1.4 and corridor_width > 1.8:
            classification = "DOORWAY_APPROACH"
        elif scan.left_min > 2.2 and scan.right_min > 2.2 and scan.front_min > 2.2:
            classification = "OPEN_SPACE"
        elif (scan.left_min > 2.0 or scan.right_min > 2.0) and scan.front_min > 1.5:
            classification = "JUNCTION"
        else:
            classification = "WIDE_CORRIDOR"

        return SpatialState(
            classification=classification,
            corridor_width=round(corridor_width, 2),
            doorway_clearance=round(doorway_clearance, 2),
            best_gap_angle=best_gap_angle,
            best_gap_width=round(best_gap_width, 2),
            safe_wait_angle=safe_wait_angle,
            exploration_coverage=round(self.occ_map.coverage_pct, 1),
            map_changes_detected=changes,
        )
