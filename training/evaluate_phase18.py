"""
Phase 18 Controlled Comparison, Smart Home 50-Trial Stress, Exploration & Ablations.

Compares OPTIMIZED_HYBRID, PHASE15_SPATIAL, PHASE17_OPTIMIZED, and PHASE18_RECOVERY
across all 7 environments, all 4 difficulty tiers, 50 Smart Home HARD trials
with per-waypoint completion & failure-cause classification, multi-budget Exploration,
and ablations.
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
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)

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

    fail_cause = "NONE"
    if not reached:
        if world.recovery.recovery_count >= 3:
            fail_cause = "repeated_recovery"
        elif wait_steps > max_steps * 0.35 or (world.last_reading and world.last_reading.nearby_humans_count >= 1 and world.collision_events == 0):
            fail_cause = "pedestrian_congestion"
        elif world.collision_events >= 3:
            fail_cause = "collision_stuck"
        else:
            fail_cause = "timeout"

    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "human_col": world.human_collisions,
        "non_human_col": max(0, world.collision_events - world.human_collisions),
        "near_misses": world.near_misses,
        "min_clear": round(min_clear, 3),
        "time_sec": round(world.sim_time, 2),
        "wait_sec": round(wait_steps * 0.08, 2),
        "replans": world.planner.replan_count,
        "recoveries": world.recovery.recovery_count,
        "path_eff": round(path_eff, 3),
        "wps_done": wps_done,
        "total_wps": total_wps,
        "wp_rate": round(wps_done / max(1, total_wps), 3),
        "fail_cause": fail_cause,
        "inf_ms": round(world.agent.last_inference_ms, 3),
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

    builders = get_environment_builders()
    envs = [k for k in builders.keys() if k in LIVE_CHALLENGES]
    tiers = ["NORMAL", "HARD", "EXTREME", "NIGHTMARE"]
    modes = ["OPTIMIZED_HYBRID", "PHASE15_SPATIAL", "PHASE17_OPTIMIZED", "PHASE18_RECOVERY"]

    results: dict = {"tier_comparison": {}, "env_hard_comparison": {}, "smart_home_stress": {}, "exploration": {}, "ablations": {}, "system": {}}

    # 1. Controlled comparison across all 7 envs & 4 tiers (N=3 per env-tier = 21 trials/tier)
    for tier in tiers:
        results["tier_comparison"][tier] = {}
        for mode in modes:
            runs = []
            for e_idx, env_key in enumerate(envs):
                for s in range(3):
                    seed = 8100 + e_idx * 30 + s
                    r = _run(env_key, mode, tier, seed, agent, max_steps=(1000 if env_key == "smart_home" else 480))
                    runs.append(r)
                    if tier == "HARD":
                        results["env_hard_comparison"].setdefault(env_key, {}).setdefault(mode, []).append(r)
            results["tier_comparison"][tier][mode] = _agg(runs)
            a = results["tier_comparison"][tier][mode]
            print(f"[TIER {tier:9s}] {mode:18s} SR={a['arrival_rate']:.2f} 0Col={a['zero_col_rate']:.2f} HCol={a['human_collisions']:.2f} Rec={a['avg_recoveries']:.2f} Time={a['avg_time_sec']:.1f}s")

    for env_key in envs:
        for mode in modes:
            results["env_hard_comparison"][env_key][mode] = _agg(results["env_hard_comparison"][env_key][mode])

    # 2. Smart Home 50-trial HARD stress test with per-waypoint completion & failure breakdown
    for mode in ("PHASE15_SPATIAL", "PHASE17_OPTIMIZED", "PHASE18_RECOVERY"):
        sh_runs = [_run("smart_home", mode, "HARD", 9000 + i, agent, max_steps=1100) for i in range(50)]
        causes: dict[str, int] = {}
        for r in sh_runs:
            causes[r["fail_cause"]] = causes.get(r["fail_cause"], 0) + 1
        wp_reached = {f"wp{k}_rate": round(float(np.mean([1 if r["wps_done"] >= k else 0 for r in sh_runs])), 3) for k in range(1, 5)}
        agg = _agg(sh_runs)
        agg["failure_causes"] = causes
        agg["avg_wps_done"] = round(float(np.mean([r["wps_done"] for r in sh_runs])), 2)
        agg.update(wp_reached)
        results["smart_home_stress"][mode] = agg
        print(f"[SMART_HOME HARD N=50] {mode:18s} SR={agg['arrival_rate']:.2f} 0Col={agg['zero_col_rate']:.2f} AvgWPs={agg['avg_wps_done']}/4 WP1-4=({agg['wp1_rate']:.2f},{agg['wp2_rate']:.2f},{agg['wp3_rate']:.2f},{agg['wp4_rate']:.2f}) Causes={causes}")

    # 3. Exploration across all 7 envs (250, 500, 750 steps)
    for e_idx, env_key in enumerate(envs):
        results["exploration"][env_key] = {}
        for budget in (250, 500, 750):
            env = get_environment_builders()[env_key]()
            w = SimulationWorld(env=env, agent=agent, nav_mode="EXPLORE", survival_difficulty="HARD", seed=9300 + e_idx)
            for _ in range(budget):
                w.step(0.08, train_dqn=False, eval_mode=True)
            cov = round(w.spatial.occ_map.coverage_pct, 1)
            results["exploration"][env_key][str(budget)] = {"coverage_pct": cov, "collisions": w.collision_events, "revisit_ratio": w.spatial.occ_map.revisit_ratio}
        print(f"[EXPLORE {env_key:12s}] 250={results['exploration'][env_key]['250']['coverage_pct']}% 500={results['exploration'][env_key]['500']['coverage_pct']}% 750={results['exploration'][env_key]['750']['coverage_pct']}% (Col={results['exploration'][env_key]['750']['collisions']})")

    # 4. Ablations on Smart Home + Warehouse HARD (N=15 each)
    for abl_name, disable_history in [("PHASE18_FULL", False), ("ABL_NO_REC_HISTORY", True)]:
        abl_runs = []
        for env_key in ("smart_home", "warehouse", "classroom"):
            for i in range(10):
                env = get_environment_builders()[env_key]()
                w = SimulationWorld(env=env, agent=agent, nav_mode="PHASE18_RECOVERY", survival_difficulty="HARD", seed=9600 + i)
                if disable_history:
                    w.recovery._recovery_history.clear()
                    # Monkey-patch to disable anti-loop memory in ablation
                    orig_start = w.recovery._start_recovery
                    def _no_hist_start(robot, lidar, reason, sim_time=0.0, _orig=orig_start, _rc=w.recovery):
                        _rc._recovery_history.clear()
                        _rc.recovery_attempt_here = 0
                        _rc.prev_failed_action = "NONE"
                        return _orig(robot, lidar, reason, sim_time)
                    w.recovery._start_recovery = _no_hist_start
                dest = LIVE_CHALLENGES[env_key]["destination"]
                if isinstance(dest, list):
                    w.set_multi_waypoint_destination(dest, confirm=True)
                    total_wps = len(dest)
                else:
                    w.set_destination(dest, confirm=True)
                    total_wps = 1
                reached = False
                for _ in range(480):
                    info = w.step(0.08, train_dqn=False, eval_mode=True)
                    if info["done"]:
                        reached = True
                        break
                abl_runs.append({"reached": 1 if reached else 0, "zero_col": 1 if (reached and w.collision_events == 0) else 0, "human_col": w.human_collisions, "non_human_col": max(0, w.collision_events - w.human_collisions), "near_misses": w.near_misses, "min_clear": 0.5, "time_sec": round(w.sim_time, 2), "wait_sec": 0.0, "replans": w.planner.replan_count, "recoveries": w.recovery.recovery_count, "path_eff": 0.5, "wp_rate": round((total_wps if reached else w.mission.current_idx) / total_wps, 3), "inf_ms": round(w.agent.last_inference_ms, 3)})
        results["ablations"][abl_name] = _agg(abl_runs)
        print(f"[ABLATION {abl_name:18s}] SR={results['ablations'][abl_name]['arrival_rate']:.2f} 0Col={results['ablations'][abl_name]['zero_col_rate']:.2f} Rec={results['ablations'][abl_name]['avg_recoveries']:.2f}")

    proc = psutil.Process(os.getpid())
    results["system"]["ram_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
    out = Path(config.RESULTS_DIR) / "phase18_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Phase 18 results to {out} (RAM={results['system']['ram_mb']} MB)")


if __name__ == "__main__":
    main()
