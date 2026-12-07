"""
Structured Multi-Environment Curriculum Trainer for AIRA-NAV (Phase 12).

Trains the 48D Dueling Double DQN + PER across randomized environments
using training-only seeds (1..500, strictly separate from evaluation seeds 4001+).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.curriculum_learning import CurriculumManager
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.model_manager import ModelManager
from main import get_environment_builders
from simulation.collision import check_point_clearance
from simulation.world import SimulationWorld


def _pick_curriculum_goal(env, stage, rng: random.Random) -> tuple[str, tuple[float, float]]:
    sx, sz = env.start_pose[0], env.start_pose[1]
    if stage.stage_id == 0:
        # Stage 0: pick a reachable point 2.2..5.5m away in clear space so DQN learns goal-seeking & obstacle avoidance
        min_x, max_x, min_z, max_z = env.bounds
        for _ in range(40):
            gx = sx + rng.uniform(-5.2, 5.2)
            gz = sz + rng.uniform(-5.2, 5.2)
            d = math.hypot(gx - sx, gz - sz)
            if 2.2 <= d <= 5.5 and min_x + 1.0 < gx < max_x - 1.0 and min_z + 1.0 < gz < max_z - 1.0:
                blocked, _, _ = check_point_clearance(gx, gz, config.ROBOT_RADIUS + 0.15, env.obstacles, env.bounds)
                if not blocked and env.is_point_reachable((gx, gz), start=(sx, sz)):
                    return ("Stage0_Goal", (gx, gz))

    candidates = []
    for name, pos in env.named_destinations.items():
        d = math.hypot(pos[0] - sx, pos[1] - sz)
        if stage.min_goal_dist <= d <= stage.max_goal_dist:
            candidates.append((name, pos))
    if candidates:
        return rng.choice(candidates)
    name = rng.choice(list(env.named_destinations.keys()))
    return (name, env.named_destinations[name])


def train(episodes: int = 180, max_steps: int = 260, seed: int = 1) -> None:
    rng = random.Random(seed)
    builders = get_environment_builders()
    train_envs = ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"]

    agent = DuelingDoubleDQNAgent()
    curriculum = CurriculumManager()
    model_mgr = ModelManager()

    history = []
    best_sr = -1.0
    best_reward = -1e9
    t_start = time.perf_counter()

    for ep in range(1, episodes + 1):
        stage = curriculum.stage
        env_name = train_envs[(ep - 1) % len(train_envs)]
        env = builders[env_name]()
        surv_mode = "HARD" if stage.stage_id >= 3 else "NORMAL"
        ep_seed = seed + ep  # Strictly in 1..500 (unseen eval seeds are 4001+)

        world = SimulationWorld(env=env, agent=agent, nav_mode="DQN", survival_difficulty=surv_mode, seed=ep_seed)
        if stage.stage_id == 0:
            world.humans = []  # Clean static obstacle & goal-seeking mastery first

        dest_name, dest_pos = _pick_curriculum_goal(env, stage, rng)
        world.mission.set_manual_destination(dest_pos[0], dest_pos[1], (world.robot.x, world.robot.z), label=dest_name, confirm=True)
        world.initial_goal_dist = max(0.5, math.hypot(dest_pos[0] - world.robot.x, dest_pos[1] - world.robot.z))
        world.prev_goal_dist = world.initial_goal_dist
        world._replan_path()

        ep_reward = 0.0
        reached = False
        steps_taken = 0

        for _ in range(max_steps):
            info = world.step(0.08, train_dqn=True, eval_mode=False)
            ep_reward += info["reward"]
            steps_taken += 1
            if info["done"]:
                reached = True
                break

        agent.epsilon = max(config.EPSILON_END, agent.epsilon * 0.982)
        agent.episodes += 1
        promoted = curriculum.record_episode(reached)

        row = {
            "episode": ep,
            "env": env_name,
            "destination": dest_name,
            "stage": stage.stage_id,
            "stage_name": stage.name,
            "steps": steps_taken,
            "reward": round(ep_reward, 3),
            "reached_goal": reached,
            "collisions": world.collision_events,
            "near_misses": world.near_misses,
            "epsilon": round(agent.epsilon, 4),
            "rolling_success_rate": round(curriculum.rolling_success_rate, 3),
            "inference_ms": round(agent.last_inference_ms, 3),
        }
        history.append(row)

        if curriculum.rolling_success_rate > best_sr or (curriculum.rolling_success_rate == best_sr and ep_reward > best_reward):
            best_sr = curriculum.rolling_success_rate
            best_reward = ep_reward
            model_mgr.save_checkpoint(agent, "dqn_best.pt", metadata=row)

        if ep % 20 == 0 or ep == episodes or promoted:
            print(
                f"Ep {ep:03d}/{episodes} | Env={env_name:11s} | Stg={stage.stage_id} | "
                f"Rew={ep_reward:7.1f} | Goal={str(reached):5s} | Col={world.collision_events} | "
                f"Eps={agent.epsilon:.3f} | SR={curriculum.rolling_success_rate:.2f}"
            )

    model_mgr.save_checkpoint(agent, "dqn_latest.pt", metadata=history[-1] if history else {})
    out_path = config.TRAINING_DIR / "training_history.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "env": "multi_env_7",
                "episodes": episodes,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"Training complete in {time.perf_counter() - t_start:.1f}s. Saved {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=180)
    p.add_argument("--max-steps", type=int, default=260)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    train(episodes=args.episodes, max_steps=args.max_steps, seed=args.seed)
