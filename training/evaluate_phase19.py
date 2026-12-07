"""
Phase 19 Predictive Safety Assurance Evaluation, Stress Tests & Ablations.

Compares OPTIMIZED_HYBRID, PHASE15_SPATIAL, PHASE18_RECOVERY, and PHASE19_SAFE
across all 7 environments, all 4 difficulty tiers, 50 Smart Home HARD trials,
dedicated pedestrian-collision stress tests, safety ablations, and collision/near-miss reporting.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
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
    shield_cfg: dict | None = None,
    rec_safety: bool = True,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    world.recovery.enable_safety_checks = rec_safety
    if shield_cfg:
        for k, v in shield_cfg.items():
            setattr(world.safety_shield, k, v)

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
        if world.last_controller_source == "PREDICTIVE_YIELD" or (
            world.last_shield is not None and world.last_shield.status == "EMERGENCY_STOP"
        ):
            wait_steps += 1
        if world.last_reading is not None:
            min_clear = min(min_clear, world.last_reading.lidar.min_distance)
        if info["done"]:
            reached = True
            break

    path_eff = min(1.0, straight_dist / max(world.robot.total_distance, straight_dist)) if reached else 0.0
    wps_done = total_wps if reached else world.mission.current_idx
    tel = world.get_telemetry()

    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "human_col": world.human_collisions,
        "non_human_col": max(0, world.collision_events - world.human_collisions),
        "near_misses": world.near_misses,
        "min_clear": round(min_clear, 3),
        "avg_human_clear": tel["avg_human_clearance"],
        "time_sec": round(world.sim_time, 2),
        "wait_sec": round(wait_steps * 0.08, 2),
        "replans": world.planner.replan_count,
        "recoveries": world.recovery.recovery_count,
        "path_eff": round(path_eff, 3),
        "wps_done": wps_done,
        "total_wps": total_wps,
        "wp_rate": round(wps_done / max(1, total_wps), 3),
        "inf_ms": round(world.agent.last_inference_ms, 3),
        "events": world.safety_events,
    }


def _agg(runs: List[dict]) -> dict:
    n = len(runs)
    sr = [r["reached"] for r in runs]
    zc = [r["zero_col"] for r in runs]
    h_clears = [r["avg_human_clear"] for r in runs if r["avg_human_clear"] < 9.5]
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
        "avg_human_clearance": round(float(np.mean(h_clears)) if h_clears else 10.0, 3),
        "avg_time_sec": round(float(np.mean([r["time_sec"] for r in runs])), 2),
        "avg_wait_sec": round(float(np.mean([r["wait_sec"] for r in runs])), 2),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "avg_path_eff": round(float(np.mean([r["path_eff"] for r in runs])), 3),
        "waypoint_rate": round(float(np.mean([r["wp_rate"] for r in runs])), 3),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
    }


def main() -> None:
    t0 = time.perf_counter()
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")

    builders = get_environment_builders()
    envs = [k for k in builders.keys() if k in LIVE_CHALLENGES]
    tiers = ["NORMAL", "HARD", "EXTREME", "NIGHTMARE"]
    modes = ["OPTIMIZED_HYBRID", "PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE"]

    results: dict = {
        "tier_comparison": {},
        "env_hard_comparison": {},
        "smart_home_stress": {},
        "pedestrian_stress": {},
        "ablations": {},
        "system": {},
    }
    all_events: List[dict] = []

    # 1. All 7 environments x 4 difficulty tiers (paired unseen seeds, N=3 per env-tier = 21/tier)
    for tier in tiers:
        results["tier_comparison"][tier] = {}
        for mode in modes:
            runs = []
            for e_idx, env_key in enumerate(envs):
                for s in range(3):
                    seed = 19100 + e_idx * 30 + s
                    r = _run(env_key, mode, tier, seed, agent, max_steps=(1000 if env_key == "smart_home" else 480))
                    if mode == "PHASE19_SAFE":
                        all_events.extend(r["events"])
                    runs.append(r)
                    if tier == "HARD":
                        results["env_hard_comparison"].setdefault(env_key, {}).setdefault(mode, []).append(r)
            results["tier_comparison"][tier][mode] = _agg(runs)
            a = results["tier_comparison"][tier][mode]
            print(f"[TIER {tier:9s}] {mode:18s} SR={a['arrival_rate']:.2f} 0Col={a['zero_col_rate']:.2f} HCol={a['human_collisions']:.2f} OCol={a['non_human_collisions']:.2f} HClr={a['avg_human_clearance']:.2f}m")

    for env_key in envs:
        for mode in modes:
            results["env_hard_comparison"][env_key][mode] = _agg(results["env_hard_comparison"][env_key][mode])

    # 2. Smart Home HARD 50-trial stress test
    for mode in ("PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE"):
        sh_runs = [_run("smart_home", mode, "HARD", 19500 + i, agent, max_steps=1100) for i in range(50)]
        agg = _agg(sh_runs)
        agg["avg_wps_done"] = round(float(np.mean([r["wps_done"] for r in sh_runs])), 2)
        results["smart_home_stress"][mode] = agg
        print(f"[SMART_HOME HARD N=50] {mode:18s} SR={agg['arrival_rate']:.2f} 0Col={agg['zero_col_rate']:.2f} HCol={agg['human_collisions']:.2f} OCol={agg['non_human_collisions']:.2f} AvgWPs={agg['avg_wps_done']}/4")

    # 3. Dedicated pedestrian-collision stress test (NIGHTMARE crowd envs, N=20)
    for mode in ("PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE"):
        ped_envs = ["hospital", "supermarket", "classroom", "smart_home"]
        ped_runs = [_run(ped_envs[i % 4], mode, "NIGHTMARE", 19800 + i, agent, max_steps=(900 if ped_envs[i % 4] == "smart_home" else 480)) for i in range(20)]
        results["pedestrian_stress"][mode] = _agg(ped_runs)
        p = results["pedestrian_stress"][mode]
        print(f"[PED STRESS NIGHTMARE N=20] {mode:18s} SR={p['arrival_rate']:.2f} 0Col={p['zero_col_rate']:.2f} HCol={p['human_collisions']:.2f} HClr={p['avg_human_clearance']:.2f}m")

    # 4. Safety Ablations (Hospital, Warehouse, Smart Home HARD, N=15 each)
    abls = [
        ("PHASE19_FULL", {}, True),
        ("ABL_NO_SHIELD", {"enable_predictive_shield": False}, True),
        ("ABL_NO_HUMAN_CLR", {"enable_human_clearance": False}, True),
        ("ABL_NO_ADAPT_SPD", {"enable_adaptive_speed": False}, True),
        ("ABL_NO_MULTI_HORIZ", {"enable_multi_horizon": False}, True),
        ("ABL_NO_STOP_DIST", {"enable_stopping_distance": False}, True),
        ("ABL_NO_REC_SAFETY", {}, False),
    ]
    for name, scfg, rsafe in abls:
        abl_envs = ["hospital", "warehouse", "smart_home"]
        abl_runs = [_run(abl_envs[i % 3], "PHASE19_SAFE", "HARD", 19900 + i, agent, max_steps=(900 if abl_envs[i % 3] == "smart_home" else 480), shield_cfg=scfg, rec_safety=rsafe) for i in range(15)]
        results["ablations"][name] = _agg(abl_runs)
        ab = results["ablations"][name]
        print(f"[ABLATION {name:18s}] SR={ab['arrival_rate']:.2f} 0Col={ab['zero_col_rate']:.2f} HCol={ab['human_collisions']:.2f} OCol={ab['non_human_collisions']:.2f}")

    # 5. Collision & Near-Miss Report
    col_events = [e for e in all_events if e["event_type"] == "COLLISION"]
    nm_events = [e for e in all_events if e["event_type"] == "NEAR_MISS"]
    safety_report = {
        "total_collisions_logged": len(col_events),
        "total_near_misses_logged": len(nm_events),
        "collisions_by_type": dict(Counter(e["obstacle_type"] for e in col_events)),
        "collisions_by_controller": dict(Counter(e["active_controller"].split("(")[0] for e in col_events)),
        "collisions_by_shield": dict(Counter(e["shield_decision"] for e in col_events)),
        "near_misses_by_type": dict(Counter(e["obstacle_type"] for e in nm_events)),
        "sample_collisions": col_events[:25],
        "sample_near_misses": nm_events[:25],
    }

    proc = psutil.Process(os.getpid())
    results["system"]["ram_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
    results["system"]["eval_wall_sec"] = round(time.perf_counter() - t0, 1)

    res_path = Path(config.RESULTS_DIR) / "phase19_results.json"
    rep_path = Path(config.RESULTS_DIR) / "phase19_safety_report.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    rep_path.write_text(json.dumps(safety_report, indent=2), encoding="utf-8")
    print(f"Saved {res_path} and {rep_path} (RAM={results['system']['ram_mb']} MB, Wall={results['system']['eval_wall_sec']}s)")


if __name__ == "__main__":
    main()
