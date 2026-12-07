"""
Phase 14 Comprehensive Benchmark & Ablation Suite for AIRA-NAV.

Compares DQN, HYBRID, OPTIMIZED_HYBRID, PHASE13_HYBRID, and PHASE14_ADAPTIVE
across all 7 environments (NORMAL, HARD, EXTREME, NIGHTMARE separated cleanly),
plus Smart Home 4-room, Warehouse forklift, and Adaptive-Controller ablations.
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
    enable_waiting: bool = True,
    enable_speed: bool = True,
    enable_watchdog: bool = True,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    world.adaptive.enable_intelligent_waiting = enable_waiting
    world.adaptive.enable_adaptive_speed = enable_speed
    world.adaptive.enable_progress_watchdog = enable_watchdog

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
        "estops": world._ctrl_counts["ebrake"],
        "dqn_pct": tel["dqn_pct"],
        "planner_pct": tel["planner_pct"],
        "predictive_pct": tel["predictive_pct"],
        "inf_ms": agent.last_inference_ms,
        "timeout": 0 if reached else 1,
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
        "avg_estops": round(float(np.mean([r["estops"] for r in runs])), 2),
        "dqn_pct": round(float(np.mean([r["dqn_pct"] for r in runs])), 1),
        "planner_pct": round(float(np.mean([r["planner_pct"] for r in runs])), 1),
        "predictive_pct": round(float(np.mean([r["predictive_pct"] for r in runs])), 1),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
        "timeout_count": int(sum(r["timeout"] for r in runs)),
    }


def main() -> None:
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")

    envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    modes = ["DQN", "HYBRID", "OPTIMIZED_HYBRID", "PHASE13_HYBRID", "PHASE14_ADAPTIVE"]

    # 1. Per-Environment Standard (NORMAL) & Live Survival (HARD)
    std_report = {}
    hard_report = {}
    for lvl in envs:
        std_report[lvl] = {}
        hard_report[lvl] = {}
        max_s = 900 if lvl == "smart_home" else 480
        for m in modes:
            std_report[lvl][m] = _agg([_run(lvl, m, "NORMAL", 6001 + i, agent, max_steps=max_s) for i in range(10)])
            hard_report[lvl][m] = _agg([_run(lvl, m, "HARD", 6101 + i, agent, max_steps=max_s) for i in range(10)])
        print(
            f"[STD  {lvl:11s}] P13={std_report[lvl]['PHASE13_HYBRID']['arrival_rate']:.2f} | "
            f"P14={std_report[lvl]['PHASE14_ADAPTIVE']['arrival_rate']:.2f}(0Col={std_report[lvl]['PHASE14_ADAPTIVE']['zero_col_rate']:.2f})"
        )
        print(
            f"[HARD {lvl:11s}] P13={hard_report[lvl]['PHASE13_HYBRID']['arrival_rate']:.2f} | "
            f"P14={hard_report[lvl]['PHASE14_ADAPTIVE']['arrival_rate']:.2f}(0Col={hard_report[lvl]['PHASE14_ADAPTIVE']['zero_col_rate']:.2f}, Wait={hard_report[lvl]['PHASE14_ADAPTIVE']['avg_wait_sec']:.2f}s)"
        )

    # 2. Separate EXTREME and NIGHTMARE Tiers (N=14 paired unseen seeds)
    tier_report = {}
    for diff in ("EXTREME", "NIGHTMARE"):
        tier_report[diff] = {}
        for m in ("OPTIMIZED_HYBRID", "PHASE13_HYBRID", "PHASE14_ADAPTIVE"):
            runs = [
                _run(envs[i % 7], m, diff, 6201 + i, agent, max_steps=(900 if envs[i % 7] == "smart_home" else 480))
                for i in range(14)
            ]
            tier_report[diff][m] = _agg(runs)
        print(
            f"[TIER {diff:9s}] OPT={tier_report[diff]['OPTIMIZED_HYBRID']['arrival_rate']:.2f} | "
            f"P13={tier_report[diff]['PHASE13_HYBRID']['arrival_rate']:.2f} | "
            f"P14={tier_report[diff]['PHASE14_ADAPTIVE']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE14_ADAPTIVE']['zero_col_rate']:.2f})"
        )

    # 3. Adaptive Controller Ablation Tests (N=12 paired seeds across Hospital/College/Warehouse/SmartHome HARD)
    ab_envs = ["hospital", "college", "warehouse", "smart_home"]
    ablations = {}
    for name, ew, es, ewd in (
        ("full_phase14", True, True, True),
        ("no_waiting", False, True, True),
        ("no_adaptive_speed", True, False, True),
        ("no_progress_watchdog", True, True, False),
    ):
        runs = [
            _run(ab_envs[i % 4], "PHASE14_ADAPTIVE", "HARD", 6301 + i, agent, max_steps=(900 if ab_envs[i % 4] == "smart_home" else 480), enable_waiting=ew, enable_speed=es, enable_watchdog=ewd)
            for i in range(12)
        ]
        ablations[name] = _agg(runs)
        print(f"[ABLATION {name:20s}] SR={ablations[name]['arrival_rate']:.2f} | 0Col={ablations[name]['zero_col_rate']:.2f} | HumCol={ablations[name]['human_collisions']:.2f}")

    out_path = config.RESULTS_DIR / "phase14_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"standard_normal": std_report, "live_hard": hard_report, "extreme_nightmare": tier_report, "ablations": ablations}, f, indent=2)
    print(f"Saved Phase 14 results to {out_path}")


if __name__ == "__main__":
    main()
