"""
User-Controlled Destination & Multi-Waypoint Mission Planner for AIRA-NAV.

Supports:
- Named destinations
- Manual coordinate selection
- Random reachable destination
- Multi-waypoint missions
- Mid-mission destination changes
- Stationary hold until user confirms destination
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from environments.base_env import EnvironmentSpec


@dataclass
class MissionPlanner:
    env: EnvironmentSpec
    waypoints: List[Tuple[str, Tuple[float, float]]] = field(default_factory=list)
    current_idx: int = 0
    confirmed: bool = False
    mission_status: str = "AWAITING_DESTINATION"  # AWAITING_DESTINATION, NAVIGATING, COMPLETED, FAILED

    @property
    def active_destination(self) -> Optional[Tuple[float, float]]:
        if not self.confirmed or self.current_idx >= len(self.waypoints):
            return None
        return self.waypoints[self.current_idx][1]

    @property
    def preview_destination(self) -> Optional[Tuple[float, float]]:
        if not self.waypoints or self.current_idx >= len(self.waypoints):
            return None
        return self.waypoints[self.current_idx][1]

    @property
    def ui_status(self) -> str:
        if self.mission_status == "COMPLETED":
            return "ARRIVED"
        if self.mission_status == "AWAITING_DESTINATION":
            return "WAITING"
        return self.mission_status

    def confirm_navigation(self, robot_pos: Tuple[float, float]) -> bool:
        pos = self.preview_destination
        if pos is None or not self.env.is_point_reachable(pos, start=robot_pos):
            return False
        self.confirmed = True
        self.mission_status = "NAVIGATING"
        return True

    def cancel_navigation(self) -> None:
        self.confirmed = False
        if self.mission_status != "COMPLETED":
            self.mission_status = "AWAITING_DESTINATION"

    @property
    def active_destination_name(self) -> str:
        if not self.waypoints or self.current_idx >= len(self.waypoints):
            return "None"
        return self.waypoints[self.current_idx][0]

    def set_named_destination(self, name: str, robot_pos: Tuple[float, float], confirm: bool = True) -> bool:
        if name not in self.env.named_destinations:
            return False
        pos = self.env.named_destinations[name]
        if not self.env.is_point_reachable(pos, start=robot_pos):
            return False
        self.waypoints = [(name, pos)]
        self.current_idx = 0
        self.confirmed = confirm
        self.mission_status = "NAVIGATING" if confirm else "AWAITING_DESTINATION"
        return True

    def set_manual_destination(
        self, x: float, z: float, robot_pos: Tuple[float, float], label: str = "Custom Point", confirm: bool = True
    ) -> bool:
        pos = (float(x), float(z))
        if not self.env.is_point_reachable(pos, start=robot_pos):
            return False
        self.waypoints = [(label, pos)]
        self.current_idx = 0
        self.confirmed = confirm
        self.mission_status = "NAVIGATING" if confirm else "AWAITING_DESTINATION"
        return True

    def set_random_destination(self, robot_pos: Tuple[float, float], seed: Optional[int] = None, confirm: bool = True) -> str:
        rng = random.Random(seed)
        name, pos = self.env.get_random_reachable_destination(rng)
        self.waypoints = [(name, pos)]
        self.current_idx = 0
        self.confirmed = confirm
        self.mission_status = "NAVIGATING" if confirm else "AWAITING_DESTINATION"
        return name

    def set_multi_waypoint_mission(
        self, names: List[str], robot_pos: Tuple[float, float], confirm: bool = True
    ) -> bool:
        pts: List[Tuple[str, Tuple[float, float]]] = []
        prev = robot_pos
        for name in names:
            if name not in self.env.named_destinations:
                return False
            pos = self.env.named_destinations[name]
            if not self.env.is_point_reachable(pos, start=prev):
                return False
            pts.append((name, pos))
            prev = pos
        if not pts:
            return False
        self.waypoints = pts
        self.current_idx = 0
        self.confirmed = confirm
        self.mission_status = "NAVIGATING" if confirm else "AWAITING_DESTINATION"
        return True

    def confirm_mission(self) -> None:
        if self.waypoints:
            self.confirmed = True
            self.mission_status = "NAVIGATING"

    def check_waypoint_reached(self, robot_x: float, robot_z: float, threshold: float = 0.65) -> bool:
        dest = self.active_destination
        if dest is None:
            return False
        if math.hypot(dest[0] - robot_x, dest[1] - robot_z) <= threshold:
            self.current_idx += 1
            if self.current_idx >= len(self.waypoints):
                self.mission_status = "COMPLETED"
                return True
        return False
