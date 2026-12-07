"""
Phase 15 Comprehensive Benchmark & Ablation Suite for AIRA-NAV.

Compares OPTIMIZED_HYBRID, PHASE13_HYBRID, PHASE14_ADAPTIVE, and PHASE15_SPATIAL
across all 7 environments (NORMAL, HARD, EXTREME, NIGHTMARE), plus Smart Home
& Warehouse stress tests, Autonomous Exploration coverage, and Ablations.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.model_manager import ModelManager
from main import get_environment_builders
from simulation.live_survival import LIVE_CHALLENGES
from simulation.world import SimulationWorld


def _run(env_key: str, nav_mode: str, survival: str, seed: int, agent: DuelingDoubleDQNAgent, max_steps: int = 480) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    dest = LIVE_CHALLENGES[env_key]["destination"]
    if isinstance(dest, list):
        world.set_multi_waypoint_destination(dest, confirm=True)
        straight_dist = 18.0
    else:
        world.set_destination(dest, confirm=True)
        dp = env.named_destinations[dest]
        straight_dist = max(0.5, math.hypot(dp[0] - env.start_pose[0], dp[1] - env.start_pose[1]))

    reached = False
    wait_steps = 0
    min_clear = 10.0
    for _ in range(max_steps):
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        if world.last_controller_source == "PREDICTIVE_YIELD":
            wait_steps += 1
        if world.last_reading is not None:
            min_clear = min(min_clear, world.last_reading.lidar.min_distance)
        if info["done"]:
            reached = True
            break

    path_eff = min(1.0, straight_dist / max(world.robot.total_distance, straight_dist)) if reached else 0.0
    tel = world.get_telemetry()
    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "human_col": world.human_collisions,
        "non_human_col": max(0, world.collision_events - world.human_collisions),
        "near_misses": world.near_misses,
        "min_clear": round(min_clear, 3),
        "time_sec": world.sim_time,
        "wait_sec": round(wait_steps * 0.08, 2),
        "path_eff": path_eff,
        "replans": world.planner.replan_count,
        "recoveries": world.recovery.recovery_count,
        "dqn_pct": tel["dqn_pct"],
        "planner_pct": tel["planner_pct"],
        "inf_ms": agent.last_inference_ms,
        "exp_cov": tel["exploration_coverage"],
    }


def _agg(runs: List[dict]) -> dict:
    return {
        "trials": len(runs),
        "arrival_rate": round(float(np.mean([r["reached"] for r in runs])), 3),
        "zero_col_rate": round(float(np.mean([r["zero_col"] for r in runs])), 3),
        "human_collisions": round(float(np.mean([r["human_col"] for r in runs])), 3),
        "non_human_collisions": round(float(np.mean([r["non_human_col"] for r in runs])), 3),
        "near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 1),
        "min_clearance": round(float(np.mean([r["min_clear"] for r in runs])), 3),
        "avg_time_sec": round(float(np.mean([r["time_sec"] for r in runs])), 2),
        "avg_wait_sec": round(float(np.mean([r["wait_sec"] for r in runs])), 2),
        "avg_path_eff": round(float(np.mean([r["path_eff"] for r in runs])), 3),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "dqn_pct": round(float(np.mean([r["dqn_pct"] for r in runs])), 1),
        "planner_pct": round(float(np.mean([r["planner_pct"] for r in runs])), 1),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
        "avg_exp_cov_pct": round(float(np.mean([r["exp_cov"] for r in runs])), 1),
    }


def main() -> None:
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")
    proc = psutil.Process(os.getpid())

    envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    modes = ["OPTIMIZED_HYBRID", "PHASE13_HYBRID", "PHASE14_ADAPTIVE", "PHASE15_SPATIAL"]

    # 1. Per-Environment HARD Live Survival (N=8 paired unseen seeds each)
    hard_report = {}
    for lvl in envs:
        hard_report[lvl] = {}
        max_s = 900 if lvl == "smart_home" else 480
        for m in modes:
            hard_report[lvl][m] = _agg([_run(lvl, m, "HARD", 7001 + i, agent, max_steps=max_s) for i in range(8)])
        print(
            f"[HARD {lvl:11s}] OPT={hard_report[lvl]['OPTIMIZED_HYBRID']['arrival_rate']:.2f} | "
            f"P14={hard_report[lvl]['PHASE14_ADAPTIVE']['arrival_rate']:.2f} | "
            f"P15={hard_report[lvl]['PHASE15_SPATIAL']['arrival_rate']:.2f}(0Col={hard_report[lvl]['PHASE15_SPATIAL']['zero_col_rate']:.2f}, Wait={hard_report[lvl]['PHASE15_SPATIAL']['avg_wait_sec']:.2f}s)"
        )

    # 2. All 4 Difficulty Tiers (NORMAL, HARD, EXTREME, NIGHTMARE) across all 7 envs (N=14 each)
    tier_report = {}
    for diff in ("NORMAL", "HARD", "EXTREME", "NIGHTMARE"):
        tier_report[diff] = {}
        for m in ("PHASE14_ADAPTIVE", "PHASE15_SPATIAL"):
            runs = [_run(envs[i % 7], m, diff, 7101 + i, agent, max_steps=(900 if envs[i % 7] == "smart_home" else 480)) for i in range(14)]
            tier_report[diff][m] = _agg(runs)
        print(
            f"[TIER {diff:9s}] P14={tier_report[diff]['PHASE14_ADAPTIVE']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE14_ADAPTIVE']['zero_col_rate']:.2f}) | "
            f"P15={tier_report[diff]['PHASE15_SPATIAL']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE15_SPATIAL']['zero_col_rate']:.2f})"
        )

    # 3. Autonomous Exploration Mode check (Hospital, Warehouse, Smart Home)
    exp_report = {}
    for lvl in ("hospital", "warehouse", "smart_home"):
        w = SimulationWorld(get_environment_builders()[lvl](), agent=agent, nav_mode="EXPLORE", survival_difficulty="NORMAL", seed=7201)
        for _ in range(250):
            w.step(0.08, eval_mode=True)
        tel = w.get_telemetry()
        exp_report[lvl] = {"coverage_pct": tel["exploration_coverage"], "collisions": tel["collision_events"], "distance_m": round(w.robot.total_distance, 2)}
        print(f"[EXPLORE {lvl:10s}] Cov={exp_report[lvl]['coverage_pct']}% | Dist={exp_report[lvl]['distance_m']}m | Col={exp_report[lvl]['collisions']}")

    out_path = config.RESULTS_DIR / "phase15_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "live_hard_7env": hard_report,
                "difficulty_tiers": tier_report,
                "exploration": exp_report,
                "memory_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
            },
            f,
            indent=2,
        )
    print(f"Saved Phase 15 results to {out_path}")


if __name__ == "__main__":
    main()
