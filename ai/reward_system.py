"""
Reward Shaping System for AIRA-NAV Reinforcement Learning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RewardBreakdown:
    total: float
    progress: float
    alignment: float
    clearance: float
    terminal: float
    novelty: float


def compute_reward(
    prev_goal_dist: float,
    curr_goal_dist: float,
    goal_angle_error: float,
    min_clearance: float,
    collided: bool,
    near_miss: bool,
    reached_goal: bool,
    revisit_penalty: float = 0.0,
    action_idx: int = 0,
) -> RewardBreakdown:
    """Compute shaped RL reward encouraging fast, safe, goal-directed navigation."""
    if reached_goal:
        return RewardBreakdown(
            total=120.0, progress=0.0, alignment=0.0, clearance=0.0, terminal=120.0, novelty=0.0
        )

    if collided:
        return RewardBreakdown(
            total=-45.0, progress=0.0, alignment=0.0, clearance=0.0, terminal=-45.0, novelty=0.0
        )

    progress = 4.5 * (prev_goal_dist - curr_goal_dist)
    alignment = 0.14 * math.cos(goal_angle_error)

    clearance = 0.0
    if near_miss:
        clearance -= 2.2
    elif min_clearance < 0.65:
        clearance -= (0.65 - min_clearance) * 1.4

    # Slight time/reverse penalty to prevent stalling
    step_cost = -0.04
    if action_idx == 5:  # reverse
        step_cost -= 0.08
    elif action_idx == 6:  # brake
        step_cost -= 0.12

    novelty = -0.30 * revisit_penalty
    total = progress + alignment + clearance + novelty + step_cost
    return RewardBreakdown(
        total=float(total),
        progress=float(progress),
        alignment=float(alignment),
        clearance=float(clearance),
        terminal=0.0,
        novelty=float(novelty),
    )
