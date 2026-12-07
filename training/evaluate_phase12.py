"""
Phase 12 Comprehensive Controlled Benchmark Suite for AIRA-NAV.

Evaluates on unseen seeds (4001+):
1. Old vs New Standalone DQN checkpoint comparison
2. 7-Environment Standard Navigation: DQN vs HYBRID vs OPTIMIZED_HYBRID
3. Smart Home 4-Room Sequential Mission (total + individual waypoint completion)
4. Live Survival Mode separated by difficulty: HARD, EXTREME, NIGHTMARE
"""

from __future__ import annotations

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


def _run_trial(
    env_key: str,
    nav_mode: str,
    survival: str,
    seed: int,
    agent: DuelingDoubleDQNAgent,
    max_steps: int = 480,
    multi_wp: list[str] | None = None,
    dest_name: str | None = None,
) -> dict:
    env = get_environment_builders()[env_key]()
    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=seed)
    if multi_wp:
        world.set_multi_waypoint_destination(multi_wp, confirm=True)
        total_wps = len(multi_wp)
        straight_dist = 18.0
    else:
        dname = dest_name or list(env.named_destinations.keys())[1 if len(env.named_destinations) > 1 else 0]
        world.set_destination(dname, confirm=True)
        total_wps = 1
        dp = env.named_destinations[dname]
        straight_dist = max(0.5, math.hypot(dp[0] - env.start_pose[0], dp[1] - env.start_pose[1]))

    reached = False
    for _ in range(max_steps):
        info = world.step(0.08, train_dqn=False, eval_mode=True)
        if info["done"]:
            reached = True
            break

    path_eff = min(1.0, straight_dist / max(world.robot.total_distance, straight_dist)) if reached else 0.0
    wps_done = total_wps if reached else world.mission.current_idx
    return {
        "reached": 1 if reached else 0,
        "zero_col": 1 if (reached and world.collision_events == 0) else 0,
        "human_col": world.human_collisions,
        "non_human_col": max(0, world.collision_events - world.human_collisions),
        "sim_time": world.sim_time,
        "path_eff": path_eff,
        "replans": world.planner.replan_count,
        "recoveries": world.recovery.recovery_count,
        "estops": world.unnecessary_stops,
        "inf_ms": agent.last_inference_ms,
        "timeout": 0 if reached else 1,
        "wp_rate": wps_done / max(1, total_wps),
    }


def _agg(runs: List[dict]) -> dict:
    n = len(runs)
    return {
        "trials": n,
        "arrival_rate": round(float(np.mean([r["reached"] for r in runs])), 3),
        "zero_col_rate": round(float(np.mean([r["zero_col"] for r in runs])), 3),
        "human_collisions": round(float(np.mean([r["human_col"] for r in runs])), 3),
        "non_human_collisions": round(float(np.mean([r["non_human_col"] for r in runs])), 3),
        "avg_time_sec": round(float(np.mean([r["sim_time"] for r in runs])), 2),
        "avg_path_eff": round(float(np.mean([r["path_eff"] for r in runs])), 3),
        "avg_replans": round(float(np.mean([r["replans"] for r in runs])), 2),
        "avg_recoveries": round(float(np.mean([r["recoveries"] for r in runs])), 2),
        "avg_estops": round(float(np.mean([r["estops"] for r in runs])), 2),
        "avg_inf_ms": round(float(np.mean([r["inf_ms"] for r in runs])), 3),
        "timeout_count": int(sum(r["timeout"] for r in runs)),
        "waypoint_rate": round(float(np.mean([r["wp_rate"] for r in runs])), 3),
    }


def main() -> None:
    new_agent = DuelingDoubleDQNAgent()
    ModelManager().load_checkpoint(new_agent, "dqn_latest.pt")

    old_agent = DuelingDoubleDQNAgent()
    old_ckpt = config.BACKUPS_DIR / "pre_phase12" / "checkpoints" / "dqn_latest.pt"
    if old_ckpt.exists():
        import torch
        pl = torch.load(old_ckpt, map_location=old_agent.device, weights_only=False)
        old_agent.online_net.load_state_dict(pl["online_state_dict"])

    envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]

    # 1. Old vs New Standalone DQN (short/medium unseen goals across 7 envs)
    old_runs = [_run_trial(envs[i % 7], "DQN", "NORMAL", 4001 + i, old_agent, max_steps=300) for i in range(14)]
    new_runs = [_run_trial(envs[i % 7], "DQN", "NORMAL", 4001 + i, new_agent, max_steps=300) for i in range(14)]
    print(f"[DQN Old vs New] Old SR={_agg(old_runs)['arrival_rate']:.3f} | New SR={_agg(new_runs)['arrival_rate']:.3f}")

    # 2. 7-Environment Standard Navigation (NORMAL)
    std_report = {}
    for lvl in envs:
        std_report[lvl] = {}
        dest = LIVE_CHALLENGES[lvl]["destination"]
        mwp = dest if isinstance(dest, list) else None
        dname = None if isinstance(dest, list) else dest
        max_s = 900 if mwp else 480
        for mode in ("DQN", "HYBRID", "OPTIMIZED_HYBRID"):
            runs = [_run_trial(lvl, mode, "NORMAL", 4001 + i, new_agent, max_steps=max_s, multi_wp=mwp, dest_name=dname) for i in range(10)]
            std_report[lvl][mode] = _agg(runs)
        print(
            f"[STD {lvl:11s}] DQN={std_report[lvl]['DQN']['arrival_rate']:.2f} | "
            f"HYB={std_report[lvl]['HYBRID']['arrival_rate']:.2f} | "
            f"OPT={std_report[lvl]['OPTIMIZED_HYBRID']['arrival_rate']:.2f}(0Col={std_report[lvl]['OPTIMIZED_HYBRID']['zero_col_rate']:.2f})"
        )

    # 3. Smart Home 4-Room Separate Evaluation (NORMAL & HARD, max_steps=950)
    sh_wps = ["Living Room", "Kitchen", "Bedroom", "Home Study"]
    sh_norm = _agg([_run_trial("smart_home", "OPTIMIZED_HYBRID", "NORMAL", 4101 + i, new_agent, max_steps=950, multi_wp=sh_wps) for i in range(10)])
    sh_hard = _agg([_run_trial("smart_home", "LIVE_SURVIVAL", "HARD", 4101 + i, new_agent, max_steps=950, multi_wp=sh_wps) for i in range(10)])
    print(f"[SMART HOME 4-RM] NORMAL SR={sh_norm['arrival_rate']:.2f} (WP={sh_norm['waypoint_rate']:.2f}) | HARD SR={sh_hard['arrival_rate']:.2f} (WP={sh_hard['waypoint_rate']:.2f})")

    # 4. Live Survival across HARD, EXTREME, NIGHTMARE (separated by difficulty)
    surv_report = {}
    surv_envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse"]
    for diff in ("HARD", "EXTREME", "NIGHTMARE"):
        runs = []
        for i in range(18):
            lvl = surv_envs[i % len(surv_envs)]
            dname = LIVE_CHALLENGES[lvl]["destination"]
            runs.append(_run_trial(lvl, "LIVE_SURVIVAL", diff, 4201 + i, new_agent, max_steps=480, dest_name=dname))
        surv_report[diff] = _agg(runs)
        print(f"[LIVE {diff:9s}] SR={surv_report[diff]['arrival_rate']:.2f} | 0Col={surv_report[diff]['zero_col_rate']:.2f} | HumCol={surv_report[diff]['human_collisions']:.2f} | NonHum={surv_report[diff]['non_human_collisions']:.2f}")

    out_path = config.RESULTS_DIR / "phase12_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dqn_comparison": {"old": _agg(old_runs), "new": _agg(new_runs)},
                "standard_7_env": std_report,
                "smart_home_4room": {"NORMAL": sh_norm, "HARD": sh_hard},
                "live_survival_by_difficulty": surv_report,
            },
            f,
            indent=2,
        )
    print(f"Saved Phase 12 benchmark results to {out_path}")


if __name__ == "__main__":
    main()
