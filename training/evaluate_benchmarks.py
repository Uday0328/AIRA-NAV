"""
50-Trial Comparative Benchmark & Stress Test Suite for AIRA-NAV.

Evaluates 4 configurations under identical seeds & starting conditions:
  A. Standalone DQN (DQN)
  B. Traditional A* (ASTAR)
  C. Existing Hybrid Navigation (HYBRID)
  D. Improved Hybrid Navigation (IMPROVED_HYBRID)

Reports mean, standard deviation, and 95% confidence intervals for all metrics,
plus unseen-seed stress testing in Extreme Challenge & Survival modes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import psutil
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.model_manager import ModelManager
from main import get_environment_builders
from simulation.world import SimulationWorld


def _stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n else 0.0
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": round(mean, 3),
        "std": round(std, 3),
        "ci95": round(ci95, 3),
        "median": round(float(np.median(arr)), 3) if n else 0.0,
        "p95": round(float(np.percentile(arr, 95)), 3) if n else 0.0,
        "p99": round(float(np.percentile(arr, 99)), 3) if n else 0.0,
        "max": round(float(np.max(arr)), 3) if n else 0.0,
    }


def run_eval_episode(
    env_name: str,
    nav_mode: str,
    survival: str,
    seed: int,
    agent: DuelingDoubleDQNAgent,
    max_steps: int = 420,
    maze_difficulty: str = "MEDIUM",
) -> dict:
    builders = get_environment_builders(maze_difficulty=maze_difficulty, maze_seed=seed)
    env = builders[env_name]()
    assert all(env.verify_all_destinations().values()), f"Unsolvable env {env_name} seed={seed}"

    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    dest_name = world.set_random_destination(seed=seed, confirm=True)
    dest_pos = env.named_destinations[dest_name]
    straight_dist = max(0.5, math.hypot(dest_pos[0] - env.start_pose[0], dest_pos[1] - env.start_pose[1]))

    t0 = time.perf_counter()
    reached = False
    step_latencies_ms: List[float] = []
    steps_taken = 0
    for _ in range(max_steps):
        ts0 = time.perf_counter()
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        step_latencies_ms.append((time.perf_counter() - ts0) * 1000.0)
        steps_taken += 1
        if info["done"]:
            reached = True
            break
    elapsed = time.perf_counter() - t0

    path_eff = min(1.0, straight_dist / max(world.robot.total_distance, straight_dist)) if reached else 0.0
    total_ctrl = max(1, world.dqn_steps + world.planner_interventions)
    lat_arr = np.asarray(step_latencies_ms, dtype=np.float64)
    return {
        "env": env_name,
        "nav_mode": nav_mode,
        "survival": survival,
        "seed": seed,
        "destination": dest_name,
        "reached_goal": 1.0 if reached else 0.0,
        "steps": float(steps_taken),
        "collision_events": float(world.collision_events),
        "collision_frames": float(world.collisions),
        "near_misses": float(world.near_misses),
        "path_length": round(world.robot.total_distance, 3),
        "sim_time_sec": round(world.sim_time, 2),
        "wall_time_sec": round(elapsed, 3),
        "path_efficiency": round(path_eff, 3),
        "replans": float(world.planner.replan_count),
        "recoveries": float(world.recovery.recovery_count),
        "recovery_success": 1.0 if (world.recovery.recovery_count > 0 and reached) else 0.0,
        "planner_intervention_rate": round(world.planner_interventions / total_ctrl, 3),
        "inference_ms": round(agent.last_inference_ms, 3),
        "step_lat_mean": round(float(np.mean(lat_arr)), 3),
        "step_lat_med": round(float(np.median(lat_arr)), 3),
        "step_lat_p95": round(float(np.percentile(lat_arr, 95)), 3),
        "step_lat_p99": round(float(np.percentile(lat_arr, 99)), 3),
        "step_lat_max": round(float(np.max(lat_arr)), 3),
    }


def benchmark(n_trials: int = 50, stress_only: bool = False) -> None:
    agent = DuelingDoubleDQNAgent()
    mm = ModelManager()
    ckpt = config.CHECKPOINTS_DIR / "dqn_latest.pt"
    if ckpt.exists():
        mm.load_checkpoint(agent, "dqn_latest.pt")

    proc = psutil.Process(os.getpid())
    envs = ["hospital", "college", "warehouse", "extreme_maze"]
    modes = ["DQN", "ASTAR", "HYBRID", "OPTIMIZED_HYBRID"]
    bench_path = config.RESULTS_DIR / "benchmark_results.json"

    if not stress_only:
        summaries = []
        runs_by_mode: Dict[str, List[dict]] = {}
        for mode in modes:
            runs = []
            for i in range(n_trials):
                seed = 1001 + i
                env_name = envs[i % len(envs)]
                runs.append(run_eval_episode(env_name, mode, "NORMAL", seed, agent, maze_difficulty="MEDIUM"))
            runs_by_mode[mode] = runs

            rec_runs = [r for r in runs if r["recoveries"] > 0]
            summary = {
                "nav_mode": mode,
                "trials": n_trials,
                "success_rate": _stats([r["reached_goal"] for r in runs]),
                "steps": _stats([r["steps"] for r in runs]),
                "collision_events": _stats([r["collision_events"] for r in runs]),
                "collision_severity_frames": _stats([r["collision_frames"] for r in runs]),
                "path_length": _stats([r["path_length"] for r in runs]),
                "sim_time_sec": _stats([r["sim_time_sec"] for r in runs]),
                "replans": _stats([r["replans"] for r in runs]),
                "recoveries": _stats([r["recoveries"] for r in runs]),
                "recovery_success_rate": round(sum(r["recovery_success"] for r in rec_runs) / max(1, len(rec_runs)), 3),
                "path_efficiency": _stats([r["path_efficiency"] for r in runs]),
                "inference_ms": _stats([r["inference_ms"] for r in runs]),
                "step_latency_ms": {
                    "mean": round(float(np.mean([r["step_lat_mean"] for r in runs])), 3),
                    "median": round(float(np.median([r["step_lat_med"] for r in runs])), 3),
                    "p95": round(float(np.percentile([r["step_lat_p95"] for r in runs], 95)), 3),
                    "p99": round(float(np.percentile([r["step_lat_p99"] for r in runs], 99)), 3),
                    "max": round(float(np.max([r["step_lat_max"] for r in runs])), 3),
                },
                "planner_intervention": _stats([r["planner_intervention_rate"] for r in runs]),
                "memory_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
            }
            summaries.append(summary)
            print(
                f"[{mode:16s}] SR={summary['success_rate']['mean']:.3f}±{summary['success_rate']['ci95']:.3f} | "
                f"ColEv={summary['collision_events']['mean']:.2f} | Replans={summary['replans']['mean']:.2f} | "
                f"StepLat={summary['step_latency_ms']['mean']:.2f}ms (p95={summary['step_latency_ms']['p95']:.2f}ms)"
            )

        # Paired statistical tests (OPTIMIZED_HYBRID vs HYBRID & DQN)
        stat_tests = {}
        opt_col = [r["collision_events"] for r in runs_by_mode["OPTIMIZED_HYBRID"]]
        hyb_col = [r["collision_events"] for r in runs_by_mode["HYBRID"]]
        opt_rep = [r["replans"] for r in runs_by_mode["OPTIMIZED_HYBRID"]]
        hyb_rep = [r["replans"] for r in runs_by_mode["HYBRID"]]
        opt_sr = [r["reached_goal"] for r in runs_by_mode["OPTIMIZED_HYBRID"]]
        dqn_sr = [r["reached_goal"] for r in runs_by_mode["DQN"]]
        t_col, p_col = stats.ttest_rel(opt_col, hyb_col)
        t_rep, p_rep = stats.ttest_rel(opt_rep, hyb_rep)
        t_sr, p_sr = stats.ttest_rel(opt_sr, dqn_sr)
        stat_tests["optimized_vs_hybrid_collisions"] = {"t": round(float(t_col), 3), "p": float(p_col)}
        stat_tests["optimized_vs_hybrid_replans"] = {"t": round(float(t_rep), 3), "p": float(p_rep)}
        stat_tests["optimized_vs_dqn_success"] = {"t": round(float(t_sr), 3), "p": float(p_sr)}

        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump({"trials_per_mode": n_trials, "envs": envs, "summaries": summaries, "statistical_tests": stat_tests}, f, indent=2)

    # Stress testing on unseen seeds (2001..2010) in EXTREME maze + survival difficulties
    stress_results = []
    for diff, surv in (("HARD", "HARD"), ("EXTREME", "EXTREME"), ("EXTREME", "NIGHTMARE")):
        s_runs = [
            run_eval_episode("extreme_maze", "IMPROVED_HYBRID", surv, 2001 + i, agent, max_steps=500, maze_difficulty=diff)
            for i in range(10)
        ]
        stress_results.append(
            {
                "maze_difficulty": diff,
                "survival": surv,
                "trials": 10,
                "success_rate": _stats([r["reached_goal"] for r in s_runs]),
                "collision_events": _stats([r["collision_events"] for r in s_runs]),
                "collision_frames": _stats([r["collision_frames"] for r in s_runs]),
                "replans": _stats([r["replans"] for r in s_runs]),
                "recoveries": _stats([r["recoveries"] for r in s_runs]),
            }
        )
        print(
            f"[STRESS {diff}/{surv}] SR={stress_results[-1]['success_rate']['mean']:.2f} | "
            f"ColEv={stress_results[-1]['collision_events']['mean']:.2f} | Replans={stress_results[-1]['replans']['mean']:.2f}"
        )

    stress_path = config.RESULTS_DIR / "stress_test_results.json"
    with open(stress_path, "w", encoding="utf-8") as f:
        json.dump({"unseen_seeds": list(range(2001, 2011)), "stress_tests": stress_results}, f, indent=2)
    print(f"Saved 50-trial benchmark to {bench_path} and stress tests to {stress_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--stress-only", action="store_true")
    args = p.parse_args()
    benchmark(n_trials=args.trials, stress_only=args.stress_only)
