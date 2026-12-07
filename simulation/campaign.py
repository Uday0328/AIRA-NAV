"""
Sequential 7-Level Campaign Progression Manager for AIRA-NAV (Phase 11).

- Level 1 (hospital) is initially unlocked.
- Completing a level with zero collisions unlocks the next level (1 -> 7).
- Completed levels remain replayable.
- Supports Practice Mode and Live Survival Mode while saving progress locally.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import config

CAMPAIGN_LEVELS = (
    "hospital",
    "college",
    "classroom",
    "office",
    "supermarket",
    "warehouse",
    "smart_home",
)


@dataclass
class CampaignManager:
    save_path: Path = config.RESULTS_DIR / "campaign_progress.json"
    unlocked_level_idx: int = 0
    stats: Dict[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.load()

    def is_unlocked(self, level_key: str) -> bool:
        if level_key not in CAMPAIGN_LEVELS:
            return True
        return CAMPAIGN_LEVELS.index(level_key) <= self.unlocked_level_idx

    def record_completion(
        self,
        level_key: str,
        reached_goal: bool,
        collisions: int,
        survival_mode: bool = False,
        duration_sec: float = 0.0,
    ) -> bool:
        """Record a run and return True if a new level was unlocked."""
        entry = self.stats.setdefault(
            level_key,
            {"attempts": 0, "completions": 0, "zero_col_completions": 0, "live_completions": 0, "best_time_sec": None},
        )
        entry["attempts"] += 1
        unlocked_new = False
        if reached_goal:
            entry["completions"] += 1
            if survival_mode:
                entry["live_completions"] += 1
            if entry["best_time_sec"] is None or duration_sec < entry["best_time_sec"]:
                entry["best_time_sec"] = round(duration_sec, 2)
            if collisions == 0:
                entry["zero_col_completions"] += 1
                if level_key in CAMPAIGN_LEVELS:
                    idx = CAMPAIGN_LEVELS.index(level_key)
                    if idx == self.unlocked_level_idx and self.unlocked_level_idx < len(CAMPAIGN_LEVELS) - 1:
                        self.unlocked_level_idx += 1
                        unlocked_new = True
        self.save()
        return unlocked_new

    def save(self) -> None:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.save_path, "w", encoding="utf-8") as f:
            json.dump({"unlocked_level_idx": self.unlocked_level_idx, "stats": self.stats}, f, indent=2)

    def load(self) -> None:
        if self.save_path.exists():
            with open(self.save_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.unlocked_level_idx = int(data.get("unlocked_level_idx", 0))
            self.stats = data.get("stats", {})
