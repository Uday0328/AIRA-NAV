"""
Phase 16 Comprehensive Benchmark, Stress Test, Exploration & Ablation Suite.

Evaluates OPTIMIZED_HYBRID, PHASE14_ADAPTIVE, PHASE15_SPATIAL, and PHASE16_MULTIROOM
across all 7 environments, all 4 difficulty tiers (NORMAL, HARD, EXTREME, NIGHTMARE),
Smart Home HARD stress tests, multi-budget Exploration, and component ablations.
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


def _run(
    env_key: str,
    nav_mode: str,
    survival: str,
    seed: int,
    agent: DuelingDoubleDQNAgent,
    max_steps: int = 480,
    enable_doorway: bool = True,
    enable_speed: bool = True,
    enable_waiting: bool = True,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    world.adaptive.enable_adaptive_speed = enable_speed
    world.adaptive.enable_intelligent_waiting = enable_waiting
    if not enable_doorway:
        world.last_doorway = None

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
        if not enable_doorway:
            world.last_doorway = None
        if world.last_controller_source == "PREDICTIVE_YIELD":
            wait_steps += 1
        if world.last_reading is not None:
            min_clear = min(min_clear, world.last_reading.lidar.min_distance)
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
        "min_clear": round(min_clear, 3),
        "time_sec": world.sim_time,
        "wait_sec": round(wait_steps * 0.08, 2),
        "path_eff": path_eff,
        "replans": world.planner.replan_count,
        "recoveries": world.recovery.recovery_count,
        "inf_ms": agent.last_inference_ms,
        "wp_idx": world.mission.current_idx,
    }


def _agg(runs: List[dict]) -> dict:
    n = len(runs)
    sr = [r["reached"] for r in runs]
    zc = [r["zero_col"] for r in runs]
    sr_m = float(np.mean(sr))
    zc_m = float(np.mean(zc))
    sr_ci = float(1.96 * np.std(sr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    zc_ci = float(1.96 * np.std(zc, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "trials": n,
        "arrival_rate": round(sr_m, 3),
        "arrival_ci95": round(sr_ci, 3),
        "zero_col_rate": round(zc_m, 3),
        "zero_col_ci95": round(zc_ci, 3),
        "human_collisions": round(float(np.mean([r["human_col"] for r in runs])), 3),
        "non_human_collisions": round(float(np.mean([r["non_human_col"] for r in runs])), 3),
        "near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 1),
        "min_clearance": round(float(np.mean([r["min_clear"] for r in runs])), 3),
        "avg_time_sec": round(float(np.mean([r["time_sec"] for r in runs])), 2),
        "avg_wait_sec": round(float(np.mean([r["wait_sec"] for r in runs])), 2),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "avg_path_eff": round(float(np.mean([r["path_eff"] for r in runs])), 3),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
    }


def main() -> None:
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")
    proc = psutil.Process(os.getpid())

    envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    modes = ["OPTIMIZED_HYBRID", "PHASE14_ADAPTIVE", "PHASE15_SPATIAL", "PHASE16_MULTIROOM"]

    # 1. Per-Environment HARD (N=10) + Classroom/Warehouse N=30
    hard_report = {}
    for lvl in envs:
        hard_report[lvl] = {}
        n_tr = 30 if lvl in ("classroom", "warehouse") else 10
        max_s = 900 if lvl == "smart_home" else 480
        for m in modes:
            hard_report[lvl][m] = _agg([_run(lvl, m, "HARD", 8001 + i, agent, max_steps=max_s) for i in range(n_tr)])
        print(
            f"[HARD {lvl:11s} N={n_tr:2d}] OPT={hard_report[lvl]['OPTIMIZED_HYBRID']['arrival_rate']:.2f}({hard_report[lvl]['OPTIMIZED_HYBRID']['zero_col_rate']:.2f}) | "
            f"P15={hard_report[lvl]['PHASE15_SPATIAL']['arrival_rate']:.2f}({hard_report[lvl]['PHASE15_SPATIAL']['zero_col_rate']:.2f}) | "
            f"P16={hard_report[lvl]['PHASE16_MULTIROOM']['arrival_rate']:.2f}(0Col={hard_report[lvl]['PHASE16_MULTIROOM']['zero_col_rate']:.2f})"
        )

    # 2. All 4 Difficulty Tiers across 7 envs (N=21 each)
    tier_report = {}
    for diff in ("NORMAL", "HARD", "EXTREME", "NIGHTMARE"):
        tier_report[diff] = {}
        for m in ("PHASE15_SPATIAL", "PHASE16_MULTIROOM"):
            runs = [_run(envs[i % 7], m, diff, 8101 + i, agent, max_steps=(900 if envs[i % 7] == "smart_home" else 480)) for i in range(21)]
            tier_report[diff][m] = _agg(runs)
        print(
            f"[TIER {diff:9s}] P15={tier_report[diff]['PHASE15_SPATIAL']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE15_SPATIAL']['zero_col_rate']:.2f}) | "
            f"P16={tier_report[diff]['PHASE16_MULTIROOM']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE16_MULTIROOM']['zero_col_rate']:.2f})"
        )

    # 3. Dedicated Smart Home HARD Stress Test (N=15 unseen seeds, max_steps=1100)
    sh_runs = [_run("smart_home", "PHASE16_MULTIROOM", "HARD", 8201 + i, agent, max_steps=1100) for i in range(15)]
    sh_stress = _agg(sh_runs)
    sh_stress["avg_waypoints_completed"] = round(float(np.mean([4 if r["reached"] else r["wp_idx"] for r in sh_runs])), 2)
    print(f"[SMART HOME HARD N=15] SR={sh_stress['arrival_rate']:.2f} | 0Col={sh_stress['zero_col_rate']:.2f} | AvgWPs={sh_stress['avg_waypoints_completed']}/4")

    # 4. Multi-Budget Exploration across all 7 environments (250 / 500 / 750 steps)
    exp_report = {}
    for lvl in envs:
        w = SimulationWorld(get_environment_builders()[lvl](), agent=agent, nav_mode="EXPLORE", survival_difficulty="NORMAL", seed=8301)
        snapshots = {}
        for step_idx in range(1, 751):
            w.step(0.08, eval_mode=True)
            if step_idx in (250, 500, 750):
                tel = w.get_telemetry()
                snapshots[str(step_idx)] = {
                    "cov_pct": tel["exploration_coverage"],
                    "collisions": tel["collision_events"],
                    "dist_m": round(w.robot.total_distance, 1),
                    "revisit_ratio": tel["revisit_ratio"],
                }
        exp_report[lvl] = snapshots
        print(f"[EXPLORE {lvl:11s}] 250:{snapshots['250']['cov_pct']}% | 500:{snapshots['500']['cov_pct']}% | 750:{snapshots['750']['cov_pct']}% (Col={snapshots['750']['collisions']})")

    # 5. Component Ablations on PHASE16_MULTIROOM (N=12 paired seeds)
    ab_envs = ["hospital", "classroom", "warehouse", "smart_home"]
    ablations = {}
    for name, ed, es, ew in (
        ("full_phase16", True, True, True),
        ("no_doorway_intel", False, True, True),
        ("no_adaptive_speed", True, False, True),
        ("no_waiting", True, True, False),
    ):
        runs = [_run(ab_envs[i % 4], "PHASE16_MULTIROOM", "HARD", 8401 + i, agent, max_steps=(900 if ab_envs[i % 4] == "smart_home" else 480), enable_doorway=ed, enable_speed=es, enable_waiting=ew) for i in range(12)]
        ablations[name] = _agg(runs)
        print(f"[ABLATION {name:18s}] SR={ablations[name]['arrival_rate']:.2f} | 0Col={ablations[name]['zero_col_rate']:.2f}")

    out_path = config.RESULTS_DIR / "phase16_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "live_hard_7env": hard_report,
                "difficulty_tiers": tier_report,
                "smart_home_hard_stress": sh_stress,
                "exploration_multi_budget": exp_report,
                "ablations": ablations,
                "memory_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
            },
            f,
            indent=2,
        )
    print(f"Saved Phase 16 results to {out_path}")


if __name__ == "__main__":
    main()
