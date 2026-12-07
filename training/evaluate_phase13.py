"""
Phase 13 Rigorous Benchmarking & Ablation Suite for AIRA-NAV.

Compares DQN, HYBRID, OPTIMIZED_HYBRID, and PHASE13_HYBRID across all 7
environments and HARD / EXTREME / NIGHTMARE difficulties separately on paired
unseen seeds (5001+), plus controlled ablation tests disabling prediction,
group detection, and social-space modelling individually.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.model_manager import ModelManager
from main import get_environment_builders
from simulation.live_survival import LIVE_CHALLENGES
from simulation.world import SimulationWorld


def _run(
    env_key: str,
    nav_mode: str,
    survival: str,
    seed: int,
    agent: DuelingDoubleDQNAgent,
    max_steps: int = 480,
    enable_prediction: bool = True,
    enable_groups: bool = True,
    enable_social_space: bool = True,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    world.predictive.enable_prediction = enable_prediction
    world.predictive.enable_groups = enable_groups
    world.predictive.enable_social_space = enable_social_space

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
    min_ped_clear = 10.0
    for _ in range(max_steps):
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        if world.last_controller_source == "PREDICTIVE_YIELD":
            wait_steps += 1
        if world.last_advisory is not None:
            min_ped_clear = min(min_ped_clear, world.last_advisory.min_separation)
        if info["done"]:
            reached = True
            break

    path_eff = min(1.0, straight_dist / max(world.robot.total_distance, straight_dist)) if reached else 0.0
    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "human_col": world.human_collisions,
        "non_human_col": max(0, world.collision_events - world.human_collisions),
        "near_misses": world.near_misses,
        "min_ped_clear": round(min_ped_clear, 3),
        "travel_time": world.sim_time,
        "wait_time": round(wait_steps * 0.08, 2),
        "path_eff": path_eff,
        "replans": world.planner.replan_count,
        "recoveries": world.recovery.recovery_count,
        "inf_ms": agent.last_inference_ms,
    }


def _agg(runs: List[dict]) -> dict:
    return {
        "trials": len(runs),
        "arrival_rate": round(float(np.mean([r["reached"] for r in runs])), 3),
        "zero_col_rate": round(float(np.mean([r["zero_col"] for r in runs])), 3),
        "human_collisions": round(float(np.mean([r["human_col"] for r in runs])), 3),
        "non_human_collisions": round(float(np.mean([r["non_human_col"] for r in runs])), 3),
        "near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 1),
        "min_ped_clearance": round(float(np.mean([r["min_ped_clear"] for r in runs])), 3),
        "avg_travel_time": round(float(np.mean([r["travel_time"] for r in runs])), 2),
        "avg_wait_time": round(float(np.mean([r["wait_time"] for r in runs])), 2),
        "avg_path_eff": round(float(np.mean([r["path_eff"] for r in runs])), 3),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
    }


def main() -> None:
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")

    envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    modes = ["DQN", "HYBRID", "OPTIMIZED_HYBRID", "PHASE13_HYBRID"]

    # 1. Per-environment HARD Live Survival comparison (N=10 paired unseen seeds each)
    env_report = {}
    for lvl in envs:
        env_report[lvl] = {}
        max_s = 900 if lvl == "smart_home" else 480
        for m in modes:
            runs = [_run(lvl, m, "HARD", 5001 + i, agent, max_steps=max_s) for i in range(10)]
            env_report[lvl][m] = _agg(runs)
        print(
            f"[HARD {lvl:11s}] DQN={env_report[lvl]['DQN']['arrival_rate']:.2f} | "
            f"HYB={env_report[lvl]['HYBRID']['arrival_rate']:.2f}(0Col={env_report[lvl]['HYBRID']['zero_col_rate']:.2f}) | "
            f"OPT={env_report[lvl]['OPTIMIZED_HYBRID']['arrival_rate']:.2f}(0Col={env_report[lvl]['OPTIMIZED_HYBRID']['zero_col_rate']:.2f}) | "
            f"P13={env_report[lvl]['PHASE13_HYBRID']['arrival_rate']:.2f}(0Col={env_report[lvl]['PHASE13_HYBRID']['zero_col_rate']:.2f})"
        )

    # 2. Separate difficulty tiers: HARD, EXTREME, NIGHTMARE (N=14 paired unseen seeds each)
    tier_envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    tier_report = {}
    for diff in ("HARD", "EXTREME", "NIGHTMARE"):
        tier_report[diff] = {}
        for m in ("OPTIMIZED_HYBRID", "PHASE13_HYBRID"):
            runs = [
                _run(tier_envs[i % 7], m, diff, 5101 + i, agent, max_steps=(900 if tier_envs[i % 7] == "smart_home" else 480))
                for i in range(14)
            ]
            tier_report[diff][m] = _agg(runs)
        print(
            f"[TIER {diff:9s}] OPT={tier_report[diff]['OPTIMIZED_HYBRID']['arrival_rate']:.2f}(0Col={tier_report[diff]['OPTIMIZED_HYBRID']['zero_col_rate']:.2f}) | "
            f"P13={tier_report[diff]['PHASE13_HYBRID']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE13_HYBRID']['zero_col_rate']:.2f}, HumCol={tier_report[diff]['PHASE13_HYBRID']['human_collisions']:.2f})"
        )

    # 3. Ablation tests on PHASE13_HYBRID (N=12 paired seeds across Hospital/College/Office/Warehouse HARD)
    ab_envs = ["hospital", "college", "office", "warehouse"]
    ablations = {}
    configs = [
        ("full_phase13", True, True, True),
        ("no_prediction", False, True, True),
        ("no_groups", True, False, True),
        ("no_social_space", True, True, False),
    ]
    for name, ep, eg, es in configs:
        runs = [
            _run(ab_envs[i % 4], "PHASE13_HYBRID", "HARD", 5201 + i, agent, max_steps=480, enable_prediction=ep, enable_groups=eg, enable_social_space=es)
            for i in range(12)
        ]
        ablations[name] = _agg(runs)
        print(f"[ABLATION {name:15s}] SR={ablations[name]['arrival_rate']:.2f} | 0Col={ablations[name]['zero_col_rate']:.2f} | HumCol={ablations[name]['human_collisions']:.2f}")

    out_path = config.RESULTS_DIR / "phase13_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"env_hard": env_report, "difficulty_tiers": tier_report, "ablations": ablations}, f, indent=2)
    print(f"Saved Phase 13 results to {out_path}")


if __name__ == "__main__":
    main()
