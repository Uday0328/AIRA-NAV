"""
Phase 17 Controlled Comparison, Smart Home 30-Trial Stress, Exploration & Ablations.

Compares OPTIMIZED_HYBRID, PHASE15_SPATIAL, PHASE16_MULTIROOM, and PHASE17_OPTIMIZED
across all 7 environments, all 4 difficulty tiers, 30 Smart Home HARD trials
with failure-cause classification, multi-budget Exploration, and ablations.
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
    enable_speed: bool = True,
    enable_watchdog: bool = True,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    world.adaptive.enable_adaptive_speed = enable_speed
    world.adaptive.enable_progress_watchdog = enable_watchdog

    dest = LIVE_CHALLENGES[env_key]["destination"]
    if isinstance(dest, list):
        world.set_multi_waypoint_destination(dest, confirm=True)
        total_wps = len(dest)
        straight_dist = 18.0
    else:
        world.set_destination(dest, confirm=True)
        total_wps = 1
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
    wps_done = total_wps if reached else world.mission.current_idx

    # Failure categorization for diagnostics
    fail_cause = "NONE"
    if not reached:
        if world.recovery.recovery_count >= 5:
            fail_cause = "repeated_recovery"
        elif wait_steps >= 45:
            fail_cause = "pedestrian_congestion"
        elif world.last_spatial and world.last_spatial.classification == "DOORWAY_APPROACH":
            fail_cause = "failed_to_cross_doorway"
        else:
            fail_cause = "timeout_in_transit"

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
        "wp_rate": wps_done / max(1, total_wps),
        "wps_done": wps_done,
        "fail_cause": fail_cause,
    }


def _agg(runs: List[dict]) -> dict:
    n = len(runs)
    sr = [r["reached"] for r in runs]
    zc = [r["zero_col"] for r in runs]
    return {
        "trials": n,
        "arrival_rate": round(float(np.mean(sr)), 3),
        "arrival_ci95": round(float(1.96 * np.std(sr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 3),
        "zero_col_rate": round(float(np.mean(zc)), 3),
        "zero_col_ci95": round(float(1.96 * np.std(zc, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 3),
        "human_collisions": round(float(np.mean([r["human_col"] for r in runs])), 3),
        "non_human_collisions": round(float(np.mean([r["non_human_col"] for r in runs])), 3),
        "near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 1),
        "min_clearance": round(float(np.mean([r["min_clear"] for r in runs])), 3),
        "avg_time_sec": round(float(np.mean([r["time_sec"] for r in runs])), 2),
        "avg_wait_sec": round(float(np.mean([r["wait_sec"] for r in runs])), 2),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "avg_path_eff": round(float(np.mean([r["path_eff"] for r in runs])), 3),
        "waypoint_rate": round(float(np.mean([r["wp_rate"] for r in runs])), 3),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
    }


def main() -> None:
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")
    proc = psutil.Process(os.getpid())

    envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]
    modes = ["OPTIMIZED_HYBRID", "PHASE15_SPATIAL", "PHASE16_MULTIROOM", "PHASE17_OPTIMIZED"]

    # 1. Per-Environment HARD (N=10, Classroom/Warehouse N=30)
    hard_report = {}
    for lvl in envs:
        hard_report[lvl] = {}
        n_tr = 30 if lvl in ("classroom", "warehouse") else 10
        max_s = 1000 if lvl == "smart_home" else 480
        for m in modes:
            hard_report[lvl][m] = _agg([_run(lvl, m, "HARD", 9001 + i, agent, max_steps=max_s) for i in range(n_tr)])
        print(
            f"[HARD {lvl:11s} N={n_tr:2d}] OPT={hard_report[lvl]['OPTIMIZED_HYBRID']['arrival_rate']:.2f}({hard_report[lvl]['OPTIMIZED_HYBRID']['zero_col_rate']:.2f}) | "
            f"P15={hard_report[lvl]['PHASE15_SPATIAL']['arrival_rate']:.2f}({hard_report[lvl]['PHASE15_SPATIAL']['zero_col_rate']:.2f}) | "
            f"P17={hard_report[lvl]['PHASE17_OPTIMIZED']['arrival_rate']:.2f}(0Col={hard_report[lvl]['PHASE17_OPTIMIZED']['zero_col_rate']:.2f}, Rep={hard_report[lvl]['PHASE17_OPTIMIZED']['avg_replans']:.1f})"
        )

    # 2. All 4 Difficulty Tiers (N=21 each)
    tier_report = {}
    for diff in ("NORMAL", "HARD", "EXTREME", "NIGHTMARE"):
        tier_report[diff] = {}
        for m in ("PHASE15_SPATIAL", "PHASE17_OPTIMIZED"):
            runs = [_run(envs[i % 7], m, diff, 9101 + i, agent, max_steps=(1000 if envs[i % 7] == "smart_home" else 480)) for i in range(21)]
            tier_report[diff][m] = _agg(runs)
        print(
            f"[TIER {diff:9s}] P15={tier_report[diff]['PHASE15_SPATIAL']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE15_SPATIAL']['zero_col_rate']:.2f}) | "
            f"P17={tier_report[diff]['PHASE17_OPTIMIZED']['arrival_rate']:.2f}(0Col={tier_report[diff]['PHASE17_OPTIMIZED']['zero_col_rate']:.2f})"
        )

    # 3. Dedicated Smart Home HARD 30-Trial Stress Test with Failure Breakdown
    sh_runs = [_run("smart_home", "PHASE17_OPTIMIZED", "HARD", 9201 + i, agent, max_steps=1100) for i in range(30)]
    sh_stress = _agg(sh_runs)
    causes: dict[str, int] = {}
    for r in sh_runs:
        causes[r["fail_cause"]] = causes.get(r["fail_cause"], 0) + 1
    sh_stress["failure_causes"] = causes
    sh_stress["avg_wps"] = round(float(np.mean([r["wps_done"] for r in sh_runs])), 2)
    print(f"[SMART HOME HARD N=30] SR={sh_stress['arrival_rate']:.2f} | 0Col={sh_stress['zero_col_rate']:.2f} | AvgWPs={sh_stress['avg_wps']}/4 | Causes={causes}")

    # 4. Multi-Budget Exploration Safety Check (250 / 500 / 750 steps)
    exp_report = {}
    for lvl in envs:
        w = SimulationWorld(get_environment_builders()[lvl](), agent=agent, nav_mode="EXPLORE", survival_difficulty="NORMAL", seed=9301)
        snaps = {}
        for s_idx in range(1, 751):
            w.step(0.08, eval_mode=True)
            if s_idx in (250, 500, 750):
                tel = w.get_telemetry()
                snaps[str(s_idx)] = {"cov_pct": tel["exploration_coverage"], "collisions": tel["collision_events"], "dist_m": round(w.robot.total_distance, 1), "revisit": tel["revisit_ratio"]}
        exp_report[lvl] = snaps
        print(f"[EXPLORE {lvl:11s}] 750:{snaps['750']['cov_pct']}% (Col={snaps['750']['collisions']})")

    # 5. Ablations on PHASE17_OPTIMIZED (N=12 paired seeds)
    ab_envs = ["hospital", "classroom", "warehouse", "smart_home"]
    ablations = {}
    for name, es, ewd in (("full_phase17", True, True), ("no_adaptive_speed", False, True), ("no_hysteresis_watchdog", True, False)):
        runs = [_run(ab_envs[i % 4], "PHASE17_OPTIMIZED", "HARD", 9401 + i, agent, max_steps=(1000 if ab_envs[i % 4] == "smart_home" else 480), enable_speed=es, enable_watchdog=ewd) for i in range(12)]
        ablations[name] = _agg(runs)
        print(f"[ABLATION {name:22s}] SR={ablations[name]['arrival_rate']:.2f} | 0Col={ablations[name]['zero_col_rate']:.2f}")

    out_path = config.RESULTS_DIR / "phase17_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "live_hard_7env": hard_report,
                "difficulty_tiers": tier_report,
                "smart_home_hard_30": sh_stress,
                "exploration": exp_report,
                "ablations": ablations,
                "memory_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
            },
            f,
            indent=2,
        )
    print(f"Saved Phase 17 results to {out_path}")


if __name__ == "__main__":
    main()
