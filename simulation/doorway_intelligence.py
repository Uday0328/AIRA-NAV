"""
Phase 16: Dedicated Doorway & Passage Intelligence for AIRA-NAV.

Distinguishes doorway states purely from LiDAR geometry & temporal tracking:
- OPEN_DOORWAY
- OPENING_DOORWAY
- CLOSING_DOORWAY
- CLOSED_DOORWAY
- PEDESTRIAN_BLOCKED
- PARTIALLY_OBSTRUCTED
- INSUFFICIENT_CLEARANCE

Outputs crossing decisions (CROSS_NOW, WAIT_FOR_OPENING, ALIGN_APPROACH,
REROUTE_ALTERNATIVE) to prevent repeated failed doorway approaches and
endless waiting.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import config
from simulation.lidar import LidarScan
from simulation.predictive_avoidance import AvoidanceAdvisory
from simulation.spatial_intelligence import SpatialState


@dataclass
class DoorwayAssessment:
    state: str                 # OPEN_DOORWAY, OPENING_DOORWAY, CLOSING_DOORWAY, CLOSED_DOORWAY, PEDESTRIAN_BLOCKED, PARTIALLY_OBSTRUCTED, INSUFFICIENT_CLEARANCE
    usable_width: float        # meters
    traversable: bool
    crossing_decision: str     # CROSS_NOW, WAIT_FOR_OPENING, ALIGN_APPROACH, REROUTE_ALTERNATIVE
    estimated_clear_sec: float


@dataclass
class DoorwayIntelligence:
    min_robot_clearance: float = config.ROBOT_RADIUS * 2.0 + 0.08  # 0.76m minimum usable doorway
    _width_history: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    _wait_ticks: int = 0

    def reset(self) -> None:
        self._width_history.clear()
        self._wait_ticks = 0

    def assess(
        self,
        lidar: LidarScan,
        spatial: SpatialState,
        advisory: AvoidanceAdvisory,
    ) -> DoorwayAssessment:
        width = spatial.doorway_clearance
        self._width_history.append(width)

        # Temporal width trend (opening vs closing)
        trend = 0.0
        if len(self._width_history) >= 5:
            trend = self._width_history[-1] - self._width_history[0]

        traversable = width >= self.min_robot_clearance

        # Classify doorway state
        if advisory.doorway_occupied or (spatial.classification == "DOORWAY_APPROACH" and advisory.detected_people_count > 0 and advisory.min_separation < 1.2):
            state = "PEDESTRIAN_BLOCKED"
        elif lidar.front_min < 0.62 and width < 0.65:
            if trend > 0.15:
                state = "OPENING_DOORWAY"
            else:
                state = "CLOSED_DOORWAY"
        elif trend < -0.18 and width < 1.4:
            state = "CLOSING_DOORWAY"
        elif trend > 0.18 and width < 1.5:
            state = "OPENING_DOORWAY"
        elif not traversable:
            state = "INSUFFICIENT_CLEARANCE"
        elif width < 1.15 and lidar.front_min < 1.8:
            state = "PARTIALLY_OBSTRUCTED"
        else:
            state = "OPEN_DOORWAY"

        # Crossing decision
        if state in ("OPEN_DOORWAY", "OPENING_DOORWAY") and traversable:
            self._wait_ticks = 0
            decision = "CROSS_NOW"
            est_clear = 0.0
        elif state in ("PEDESTRIAN_BLOCKED", "CLOSED_DOORWAY", "CLOSING_DOORWAY"):
            self._wait_ticks += 1
            if self._wait_ticks >= 16:
                decision = "REROUTE_ALTERNATIVE"
                est_clear = 2.5
                self._wait_ticks = 0
            else:
                decision = "WAIT_FOR_OPENING"
                est_clear = 1.2
        elif state == "PARTIALLY_OBSTRUCTED":
            self._wait_ticks = 0
            decision = "ALIGN_APPROACH"
            est_clear = 0.3
        else:
            decision = "REROUTE_ALTERNATIVE"
            est_clear = 2.0

        return DoorwayAssessment(
            state=state,
            usable_width=round(width, 2),
            traversable=traversable,
            crossing_decision=decision,
            estimated_clear_sec=est_clear,
        )
