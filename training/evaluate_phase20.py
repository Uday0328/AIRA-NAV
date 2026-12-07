"""
Phase 20 Comprehensive Paired-Seed Evaluation, Stress Tests & Ablations.

Compares OPTIMIZED_HYBRID, PHASE15_SPATIAL, PHASE18_RECOVERY, PHASE19_SAFE,
and PHASE20_SAFE_PROGRESS across all 7 environments & 4 difficulty tiers,
Smart Home HARD (N=50), NIGHTMARE pedestrian stress test (N=30), and 6 ablations.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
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
    prog_cfg: dict | None = None,
    rec_integration: bool = True,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    world.enable_phase20_recovery = rec_integration
    if prog_cfg:
        for k, v in prog_cfg.items():
            setattr(world.safe_progression, k, v)

    dest = LIVE_CHALLENGES[env_key]["destination"]
    if isinstance(dest, list):
        world.set_multi_waypoint_destination(dest, confirm=True)
        total_wps = len(dest)
    else:
        world.set_destination(dest, confirm=True)
        total_wps = 1

    reached = False
    wait_steps = 0
    shield_interventions = 0
    steps_taken = 0
    min_clear = 10.0
    min_hum_clear = 10.0
    latencies: List[float] = []

    for _ in range(max_steps):
        t_step0 = time.perf_counter()
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        latencies.append((time.perf_counter() - t_step0) * 1000.0)
        steps_taken += 1
        if world.last_controller_source == "PREDICTIVE_YIELD" or (
            world.last_shield is not None and world.last_shield.status == "EMERGENCY_STOP"
        ):
            wait_steps += 1
        if world._shield_active:
            shield_interventions += 1
        if world.last_reading is not None:
            min_clear = min(min_clear, world.last_reading.lidar.min_distance)
        if world.last_advisory is not None and world.last_advisory.detected_people_count > 0:
            min_hum_clear = min(min_hum_clear, world.last_advisory.min_separation)
        if info["done"]:
            reached = True
            break

    wps_done = total_wps if reached else world.mission.current_idx
    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "human_col": world.human_collisions,
        "non_human_col": max(0, world.collision_events - world.human_collisions),
        "near_misses": world.near_misses,
        "min_obs_clear": round(min_clear, 3),
        "min_hum_clear": round(min_hum_clear, 3),
        "time_sec": round(world.sim_time, 2),
        "wait_sec": round(wait_steps * 0.08, 2),
        "unnecessary_stops": world.unnecessary_stops,
        "recoveries": world.recovery.recovery_count,
        "rec_success_rate": world.recovery.recovery_success_rate,
        "replans": world.planner.replan_count,
        "wps_done": wps_done,
        "total_wps": total_wps,
        "avg_dec_ms": round(float(np.mean(latencies)) if latencies else 0.0, 3),
        "peak_dec_ms": round(float(np.max(latencies)) if latencies else 0.0, 3),
        "shield_int_rate": round(shield_interventions / max(1, steps_taken), 3),
    }


def _agg(runs: List[dict]) -> dict:
    n = len(runs)
    sr = [r["reached"] for r in runs]
    zc = [r["zero_col"] for r in runs]
    h_clears = [r["min_hum_clear"] for r in runs if r["min_hum_clear"] < 9.5]
    return {
        "trials": n,
        "arrival_rate": round(float(np.mean(sr)), 3),
        "arrival_ci95": round(float(1.96 * np.std(sr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 3),
        "zero_col_rate": round(float(np.mean(zc)), 3),
        "zero_col_ci95": round(float(1.96 * np.std(zc, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 3),
        "human_collisions": round(float(np.mean([r["human_col"] for r in runs])), 3),
        "non_human_collisions": round(float(np.mean([r["non_human_col"] for r in runs])), 3),
        "near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 1),
        "min_human_clearance": round(float(np.mean(h_clears)) if h_clears else 10.0, 3),
        "min_obstacle_clearance": round(float(np.mean([r["min_obs_clear"] for r in runs])), 3),
        "avg_wps_done": round(float(np.mean([r["wps_done"] for r in runs])), 2),
        "avg_time_sec": round(float(np.mean([r["time_sec"] for r in runs])), 2),
        "avg_wait_sec": round(float(np.mean([r["wait_sec"] for r in runs])), 2),
        "unnecessary_stops": round(float(np.mean([r["unnecessary_stops"] for r in runs])), 1),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "recovery_success_rate": round(float(np.mean([r["rec_success_rate"] for r in runs])), 3),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_dec_ms": round(float(np.mean([r["avg_dec_ms"] for r in runs])), 3),
        "peak_dec_ms": round(float(np.max([r["peak_dec_ms"] for r in runs])), 3),
        "shield_intervention_rate": round(float(np.mean([r["shield_int_rate"] for r in runs])), 3),
    }


def main() -> None:
    t0 = time.perf_counter()
    agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(agent, "dqn_latest.pt")

    builders = get_environment_builders()
    envs = [k for k in builders.keys() if k in LIVE_CHALLENGES]
    tiers = ["NORMAL", "HARD", "EXTREME", "NIGHTMARE"]
    modes = ["OPTIMIZED_HYBRID", "PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE", "PHASE20_SAFE_PROGRESS"]

    results: dict = {
        "tier_comparison": {},
        "smart_home_stress": {},
        "nightmare_ped_stress": {},
        "ablations": {},
        "system": {},
    }

    # 1. Paired-seed benchmarks across all 7 envs x 4 tiers (N=3 per env-tier = 21/tier)
    for tier in tiers:
        results["tier_comparison"][tier] = {}
        for mode in modes:
            runs = []
            for e_idx, env_key in enumerate(envs):
                for s in range(3):
                    seed = 20100 + e_idx * 30 + s
                    runs.append(_run(env_key, mode, tier, seed, agent, max_steps=(1000 if env_key == "smart_home" else 480)))
            results["tier_comparison"][tier][mode] = _agg(runs)
            a = results["tier_comparison"][tier][mode]
            print(f"[TIER {tier:9s}] {mode:21s} SR={a['arrival_rate']:.2f} 0Col={a['zero_col_rate']:.2f} HCol={a['human_collisions']:.2f} OCol={a['non_human_collisions']:.2f} Wait={a['avg_wait_sec']:.1f}s Rec={a['avg_recoveries']:.2f}")

    # 2. Smart Home HARD 50-trial stress test
    for mode in ("PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE", "PHASE20_SAFE_PROGRESS"):
        sh_runs = [_run("smart_home", mode, "HARD", 20500 + i, agent, max_steps=1100) for i in range(50)]
        agg = _agg(sh_runs)
        results["smart_home_stress"][mode] = agg
        print(f"[SMART_HOME HARD N=50] {mode:21s} SR={agg['arrival_rate']:.2f} 0Col={agg['zero_col_rate']:.2f} HCol={agg['human_collisions']:.2f} OCol={agg['non_human_collisions']:.2f} WPs={agg['avg_wps_done']}/4")

    # 3. Dedicated NIGHTMARE pedestrian stress test (N=30 per controller)
    ped_envs = ["hospital", "supermarket", "classroom", "college", "office", "smart_home"]
    for mode in ("PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE", "PHASE20_SAFE_PROGRESS"):
        ped_runs = [_run(ped_envs[i % len(ped_envs)], mode, "NIGHTMARE", 20800 + i, agent, max_steps=(900 if ped_envs[i % len(ped_envs)] == "smart_home" else 480)) for i in range(30)]
        agg = _agg(ped_runs)
        results["nightmare_ped_stress"][mode] = agg
        print(f"[NIGHTMARE PED N=30]   {mode:21s} SR={agg['arrival_rate']:.2f} 0Col={agg['zero_col_rate']:.2f} HCol={agg['human_collisions']:.2f} HClr={agg['min_human_clearance']:.2f}m")

    # 4. Phase 20 Ablation Studies (Hospital, Warehouse, Smart Home HARD, N=15)
    abls = [
        ("PHASE20_FULL", {}, True),
        ("ABL_NO_ACTION_SEL", {"enable_action_selection": False}, True),
        ("ABL_NO_PED_CLASS", {"enable_ped_classification": False}, True),
        ("ABL_NO_ADAPT_WAIT", {"enable_adaptive_waiting": False}, True),
        ("ABL_NO_SAFE_GAP", {"enable_safe_gap": False}, True),
        ("ABL_NO_SH_CONT", {"enable_smart_home_continuation": False}, True),
        ("ABL_NO_REC_INTEG", {}, False),
    ]
    abl_envs = ["hospital", "warehouse", "smart_home"]
    for name, pcfg, rec_int in abls:
        abl_runs = [_run(abl_envs[i % 3], "PHASE20_SAFE_PROGRESS", "HARD", 20900 + i, agent, max_steps=(900 if abl_envs[i % 3] == "smart_home" else 480), prog_cfg=pcfg, rec_integration=rec_int) for i in range(15)]
        results["ablations"][name] = _agg(abl_runs)
        ab = results["ablations"][name]
        print(f"[ABLATION {name:18s}] SR={ab['arrival_rate']:.2f} 0Col={ab['zero_col_rate']:.2f} HCol={ab['human_collisions']:.2f} OCol={ab['non_human_collisions']:.2f}")

    proc = psutil.Process(os.getpid())
    results["system"]["ram_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
    results["system"]["eval_wall_sec"] = round(time.perf_counter() - t0, 1)

    out_path = Path(config.RESULTS_DIR) / "phase20_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path} (RAM={results['system']['ram_mb']} MB, Wall={results['system']['eval_wall_sec']}s)")


if __name__ == "__main__":
    main()
