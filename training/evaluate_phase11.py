"""
Phase 11 Per-Level Live Survival Benchmark across ALL 7 Levels.

Evaluates Standalone DQN, Existing Hybrid (HYBRID), and Improved Live Survival
(LIVE_SURVIVAL) across all 7 levels with identical unseen seeds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.model_manager import ModelManager
from main import get_environment_builders
from simulation.live_survival import LIVE_CHALLENGES
from simulation.world import SimulationWorld


def run_level_trial(level_key: str, nav_mode: str, difficulty: str, seed: int, agent: DuelingDoubleDQNAgent, max_steps: int = 440) -> dict:
    ch = LIVE_CHALLENGES[level_key]
    env = get_environment_builders()[ch["env"]]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=difficulty, seed=seed)
    dest = ch["destination"]
    if isinstance(dest, list):
        world.set_multi_waypoint_destination(dest, confirm=True)
    else:
        world.set_destination(dest, confirm=True)

    lats = []
    reached = False
    for _ in range(max_steps):
        t0 = time.perf_counter()
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if info["done"]:
            reached = True
            break

    tel = world.get_telemetry()
    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "collisions": world.collision_events,
        "human_collisions": world.human_collisions,
        "other_collisions": max(0, world.collision_events - world.human_collisions),
        "near_misses": world.near_misses,
        "safety_dist": tel["avg_safety_distance"],
        "duration": world.sim_time,
        "recoveries": world.recovery.recovery_count,
        "replans": world.planner.replan_count,
        "latency_ms": float(np.mean(lats)),
    }


def evaluate_all_seven(trials_per_level: int = 20) -> None:
    agent = DuelingDoubleDQNAgent()
    mm = ModelManager()
    if (config.CHECKPOINTS_DIR / "dqn_latest.pt").exists():
        mm.load_checkpoint(agent, "dqn_latest.pt")

    levels = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    modes = ["DQN", "HYBRID", "LIVE_SURVIVAL"]
    diffs = ["HARD", "EXTREME", "NIGHTMARE"]

    report = {}
    for lvl in levels:
        n_trials = 50 if lvl in ("warehouse", "classroom", "smart_home") else trials_per_level
        report[lvl] = {}
        for mode in modes:
            runs = [
                run_level_trial(lvl, mode, diffs[i % 3], 4001 + i, agent)
                for i in range(n_trials)
            ]
            report[lvl][mode] = {
                "trials": n_trials,
                "arrival_rate": round(float(np.mean([r["reached"] for r in runs])), 3),
                "zero_col_rate": round(float(np.mean([r["zero_col"] for r in runs])), 3),
                "avg_human_col": round(float(np.mean([r["human_collisions"] for r in runs])), 2),
                "avg_other_col": round(float(np.mean([r["other_collisions"] for r in runs])), 2),
                "avg_near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 1),
                "avg_safety_dist": round(float(np.mean([r["safety_dist"] for r in runs])), 3),
                "avg_duration": round(float(np.mean([r["duration"] for r in runs])), 2),
                "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
                "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in runs])), 3),
            }
        print(
            f"[{lvl:11s} N={n_trials}] "
            f"DQN={report[lvl]['DQN']['arrival_rate']:.2f} | "
            f"HYB={report[lvl]['HYBRID']['arrival_rate']:.2f}(0Col={report[lvl]['HYBRID']['zero_col_rate']:.2f},Rep={report[lvl]['HYBRID']['avg_replans']:.1f}) | "
            f"LIVE={report[lvl]['LIVE_SURVIVAL']['arrival_rate']:.2f}(0Col={report[lvl]['LIVE_SURVIVAL']['zero_col_rate']:.2f},Rep={report[lvl]['LIVE_SURVIVAL']['avg_replans']:.1f})"
        )

    out_path = config.RESULTS_DIR / "phase11_7level_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Phase 11 7-level benchmark to {out_path}")


if __name__ == "__main__":
    evaluate_all_seven()
