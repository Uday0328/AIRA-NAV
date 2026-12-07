"""
Curriculum Learning Controller for AIRA-NAV.

Gradually increases navigation distance, obstacle density, and dynamic
human traffic as the agent demonstrates mastery at each stage.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class CurriculumStage:
    stage_id: int
    name: str
    min_goal_dist: float
    max_goal_dist: float
    human_count: int
    dynamic_obstacles: bool
    promotion_threshold: float = 0.65


STAGES = (
    CurriculumStage(0, "Stage 0: Short-Range Static", 2.5, 6.5, 0, False, 0.70),
    CurriculumStage(1, "Stage 1: Medium Multi-Room", 5.5, 12.0, 2, False, 0.65),
    CurriculumStage(2, "Stage 2: Dynamic Obstacles", 7.0, 18.0, 5, True, 0.60),
    CurriculumStage(3, "Stage 3: Full Crowd Survival", 8.0, 24.0, 10, True, 0.60),
)


@dataclass
class CurriculumManager:
    current_stage_idx: int = 0
    window_size: int = 20
    history: deque[int] = field(default_factory=lambda: deque(maxlen=20))

    @property
    def stage(self) -> CurriculumStage:
        return STAGES[self.current_stage_idx]

    @property
    def rolling_success_rate(self) -> float:
        if not self.history:
            return 0.0
        return sum(self.history) / len(self.history)

    def record_episode(self, success: bool) -> bool:
        """Record episode outcome and return True if promoted to the next stage."""
        self.history.append(1 if success else 0)
        if (
            len(self.history) >= self.window_size
            and self.rolling_success_rate >= self.stage.promotion_threshold
            and self.current_stage_idx < len(STAGES) - 1
        ):
            self.current_stage_idx += 1
            self.history.clear()
            return True
        return False
