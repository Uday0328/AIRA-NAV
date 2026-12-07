"""
Foundation Tests for AIRA-NAV (Phases 1-7).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.dqn_agent import DuelingDoubleDQNAgent, build_state_vector
from ai.model_manager import ModelManager
from ai.neural_network import DuelingDQN
from ai.prioritized_replay import PrioritizedReplayBuffer
from environments.hospital import build_hospital
from simulation.collision import check_and_resolve_robot_collision
from simulation.lidar import LidarSensor
from simulation.path_planning import PathPlanner
from simulation.predictive_avoidance import PredictiveAvoidance
from simulation.recovery_controller import RecoveryController
from simulation.robot import Robot
from simulation.world import SimulationWorld


def test_robot_differential_drive_and_wheels() -> None:
    robot = Robot(0.0, 0.0, 0.0)
    robot.apply_action(0)  # FORWARD
    for _ in range(30):
        robot.step(0.05)
    assert robot.x > 0.5
    assert math.isclose(robot.left_wheel_angle, robot.right_wheel_angle, rel_tol=1e-4)

    robot.apply_action(3)  # TURN_LEFT
    for _ in range(20):
        robot.step(0.05)
    assert robot.right_wheel_angle != robot.left_wheel_angle


def test_lidar_and_collision() -> None:
    env = build_hospital()
    robot = Robot(*env.start_pose)
    lidar = LidarSensor()
    scan = lidar.scan(robot, env.obstacles, [], env.bounds)
    assert scan.distances.shape == (config.LIDAR_NUM_RAYS,)
    assert np.all(scan.distances >= config.LIDAR_MIN_RANGE)
    assert np.all(scan.distances <= config.LIDAR_MAX_RANGE)

    res = check_and_resolve_robot_collision(robot, env.obstacles, [], env.bounds)
    assert not res.collided


def test_hospital_solvability_and_astar() -> None:
    env = build_hospital()
    reach = env.verify_all_destinations()
    assert all(reach.values()), f"Unreachable destinations: {reach}"

    planner = PathPlanner(env.bounds)
    planner.build_occupancy_grid(env.obstacles)
    path = planner.plan((env.start_pose[0], env.start_pose[1]), env.named_destinations["ICU"])
    assert len(path) >= 2


def test_dqn_state_per_and_checkpoint(tmp_path: Path) -> None:
    env = build_hospital()
    robot = Robot(*env.start_pose)
    lidar = LidarSensor()
    scan = lidar.scan(robot, env.obstacles, [], env.bounds)
    state, _, _ = build_state_vector(robot, scan, 5.0, 0.0, 16.5)
    assert state.shape == (config.STATE_DIM,)

    agent = DuelingDoubleDQNAgent()
    action, conf, q_vals = agent.select_action(state, eval_mode=True)
    assert 0 <= action < config.ACTION_DIM
    assert 0.0 <= conf <= 1.0
    assert q_vals.shape == (config.ACTION_DIM,)

    per = PrioritizedReplayBuffer(capacity=128)
    for i in range(40):
        per.add(state, action, 1.0, state, False)
    b = per.sample(16)
    assert b[0].shape == (16, config.STATE_DIM)

    mm = ModelManager(checkpoints_dir=tmp_path)
    mm.save_checkpoint(agent, "test_ckpt.pt", {"test": True})
    agent2 = DuelingDoubleDQNAgent()
    meta = mm.load_checkpoint(agent2, "test_ckpt.pt")
    assert meta["test"] is True


def test_recovery_and_predictive_avoidance() -> None:
    world = SimulationWorld(build_hospital(), nav_mode="HYBRID")
    world.set_destination("Nurse Station", confirm=True)
    for _ in range(40):
        world.step(0.05)
    assert world.robot.total_distance > 0.2
    assert world.last_advisory is not None

    rec = RecoveryController()
    assert rec.get_revisit_density(0.0, 0.0) == 0.0
