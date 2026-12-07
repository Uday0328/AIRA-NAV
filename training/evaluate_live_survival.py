"""
100-Trial Phase 10 Live Survival Evaluation for AIRA-NAV.

Evaluates Standalone DQN, Existing Hybrid (HYBRID), and Improved Live
Survival AI (LIVE_SURVIVAL) across the 4 Live Challenges:
  - hospital_emergency
  - college_campus
  - classroom_live
  - warehouse_live
and difficulty levels (HARD, EXTREME, NIGHTMARE).

Strictly separates outcomes into:
  1. Safe Mission Completed (0 collisions)
  2. Mission Completed With Collision
  3. Mission Failed
  4. Mission Timed Out
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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


def run_live_trial(
    challenge_key: str,
    nav_mode: str,
    difficulty: str,
    seed: int,
    agent: DuelingDoubleDQNAgent,
    max_steps: int = 420,
) -> dict:
    ch = LIVE_CHALLENGES[challenge_key]
    builders = get_environment_builders()
    env = builders[ch["env"]]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=difficulty, seed=seed)
    world.set_destination(ch["destination"], confirm=True)

    dest_pos = env.named_destinations[ch["destination"]]
    straight_dist = max(0.5, math.hypot(dest_pos[0] - env.start_pose[0], dest_pos[1] - env.start_pose[1]))

    lats: List[float] = []
    reached = False
    for _ in range(max_steps):
        t0 = time.perf_counter()
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if info["done"]:
            reached = True
            break

    if reached and world.collision_events == 0:
        outcome = "Safe Mission Completed"
    elif reached:
        outcome = "Mission Completed With Collision"
    elif world.collision_events >= 10:
        outcome = "Mission Failed"
    else:
        outcome = "Mission Timed Out"

    path_eff = min(1.0, straight_dist / max(world.robot.total_distance, straight_dist)) if reached else 0.0
    tel = world.get_telemetry()
    return {
        "challenge": challenge_key,
        "nav_mode": nav_mode,
        "difficulty": difficulty,
        "seed": seed,
        "outcome": outcome,
        "reached": 1 if reached else 0,
        "safe_completed": 1 if outcome == "Safe Mission Completed" else 0,
        "collision_events": world.collision_events,
        "human_collisions": world.human_collisions,
        "near_misses": world.near_misses,
        "avg_safety_dist": tel["avg_safety_distance"],
        "path_efficiency": round(path_eff, 3),
        "sim_time_sec": round(world.sim_time, 2),
        "recoveries": world.recovery.recovery_count,
        "unnecessary_stops": world.unnecessary_stops,
        "replans": world.planner.replan_count,
        "decision_latency_ms": round(float(np.mean(lats)), 3),
    }


def evaluate_live_survival(n_trials: int = 100) -> None:
    agent = DuelingDoubleDQNAgent()
    mm = ModelManager()
    ckpt = config.CHECKPOINTS_DIR / "dqn_latest.pt"
    if ckpt.exists():
        mm.load_checkpoint(agent, "dqn_latest.pt")

    challenges = list(LIVE_CHALLENGES.keys())
    difficulties = ["HARD", "EXTREME", "NIGHTMARE"]
    modes = ["DQN", "HYBRID", "LIVE_SURVIVAL"]

    summaries = []
    for mode in modes:
        runs = []
        for i in range(n_trials):
            ch_key = challenges[i % len(challenges)]
            diff = difficulties[i % len(difficulties)]
            seed = 3001 + i
            runs.append(run_live_trial(ch_key, mode, diff, seed, agent))

        n = len(runs)
        outcomes = {
            "Safe Mission Completed": sum(1 for r in runs if r["outcome"] == "Safe Mission Completed"),
            "Mission Completed With Collision": sum(1 for r in runs if r["outcome"] == "Mission Completed With Collision"),
            "Mission Failed": sum(1 for r in runs if r["outcome"] == "Mission Failed"),
            "Mission Timed Out": sum(1 for r in runs if r["outcome"] == "Mission Timed Out"),
        }
        summary = {
            "nav_mode": mode,
            "trials": n,
            "completion_rate": round(sum(r["reached"] for r in runs) / n, 3),
            "safe_completion_rate": round(sum(r["safe_completed"] for r in runs) / n, 3),
            "outcomes": outcomes,
            "avg_collisions": round(float(np.mean([r["collision_events"] for r in runs])), 3),
            "avg_human_collisions": round(float(np.mean([r["human_collisions"] for r in runs])), 3),
            "avg_near_misses": round(float(np.mean([r["near_misses"] for r in runs])), 2),
            "avg_safety_distance": round(float(np.mean([r["avg_safety_dist"] for r in runs])), 3),
            "avg_route_efficiency": round(float(np.mean([r["path_efficiency"] for r in runs])), 3),
            "avg_completion_time_sec": round(float(np.mean([r["sim_time_sec"] for r in runs])), 2),
            "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
            "avg_unnecessary_stops": round(float(np.mean([r["unnecessary_stops"] for r in runs])), 2),
            "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
            "avg_decision_latency_ms": round(float(np.mean([r["decision_latency_ms"] for r in runs])), 3),
        }
        summaries.append(summary)
        print(
            f"[{mode:13s}] Comp={summary['completion_rate']:.3f} | SafeComp={summary['safe_completion_rate']:.3f} | "
            f"Col={summary['avg_collisions']:.2f} (Human={summary['avg_human_collisions']:.2f}) | "
            f"Lat={summary['avg_decision_latency_ms']:.2f}ms"
        )

    out_path = config.RESULTS_DIR / "live_survival_100.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"trials_per_mode": n_trials, "challenges": challenges, "summaries": summaries}, f, indent=2)
    print(f"Saved Live Survival 100-trial results to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=100)
    args = p.parse_args()
    evaluate_live_survival(n_trials=args.trials)
