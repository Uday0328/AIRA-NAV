"""
Dueling Double DQN Agent & 48-Dimensional State Builder for AIRA-NAV.

State Vector Specification (48 dimensions):
  [0..35]  : 36-ray 360-degree LiDAR distances normalized to [0, 1]
  [36]     : Normalized distance to goal (min(dist / 25.0, 1.0))
  [37]     : cos(goal_angle_error) relative to robot heading
  [38]     : sin(goal_angle_error) relative to robot heading
  [39]     : Normalized linear velocity (linear_vel / ROBOT_MAX_LINEAR_VEL)
  [40]     : Normalized angular velocity (angular_vel / ROBOT_MAX_ANGULAR_VEL)
  [41]     : Normalized front sector minimum clearance
  [42]     : Normalized overall minimum obstacle clearance
  [43]     : Navigation progress delta clipped to [-1, 1]
  [44]     : Visited-location revisit density in [0, 1]
  [45]     : Dead-end indicator (1.0 if dead-end/trapped, else 0.0)
  [46]     : Corridor / narrow-passage indicator (1.0 narrow, 0.5 corridor, 0.0 open)
  [47]     : Combined LiDAR + predictive collision risk in [0, 1]
"""

from __future__ import annotations

import math
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import config
from ai.neural_network import DuelingDQN
from ai.prioritized_replay import PrioritizedReplayBuffer
from simulation.lidar import LidarScan
from simulation.robot import Robot


def build_state_vector(
    robot: Robot,
    lidar_scan: LidarScan,
    goal_x: float,
    goal_z: float,
    prev_goal_dist: float,
    revisit_density: float = 0.0,
    dead_end_flag: float = 0.0,
    predictive_risk: float = 0.0,
) -> Tuple[np.ndarray, float, float]:
    """Construct and validate the exact 48-dimensional DQN state vector."""
    state = np.zeros(config.STATE_DIM, dtype=np.float32)

    # [0..35] Normalized 360-degree LiDAR
    state[0:36] = np.clip(lidar_scan.distances / config.LIDAR_MAX_RANGE, 0.0, 1.0)

    # Goal geometry
    dx = goal_x - robot.x
    dz = goal_z - robot.z
    goal_dist = math.hypot(dx, dz)
    goal_world_ang = math.atan2(dz, dx)
    angle_err = (goal_world_ang - robot.yaw + math.pi) % (2.0 * math.pi) - math.pi

    state[36] = min(goal_dist / 25.0, 1.0)
    state[37] = math.cos(angle_err)
    state[38] = math.sin(angle_err)

    # Kinematics
    state[39] = float(np.clip(robot.linear_vel / config.ROBOT_MAX_LINEAR_VEL, -1.0, 1.0))
    state[40] = float(np.clip(robot.angular_vel / config.ROBOT_MAX_ANGULAR_VEL, -1.0, 1.0))

    # Proximity & progress
    state[41] = min(lidar_scan.front_min / config.LIDAR_MAX_RANGE, 1.0)
    state[42] = min(lidar_scan.min_distance / config.LIDAR_MAX_RANGE, 1.0)
    state[43] = float(np.clip((prev_goal_dist - goal_dist) * 2.0, -1.0, 1.0))

    # Memory & local environment structure
    state[44] = float(np.clip(revisit_density, 0.0, 1.0))
    state[45] = float(np.clip(dead_end_flag, 0.0, 1.0))
    if lidar_scan.narrow_passage:
        state[46] = 1.0
    elif lidar_scan.corridor_detected:
        state[46] = 0.5
    else:
        state[46] = 0.0
    state[47] = float(np.clip(max(lidar_scan.risk_score, predictive_risk), 0.0, 1.0))

    assert state.shape == (config.STATE_DIM,), f"Expected state dim {config.STATE_DIM}, got {state.shape}"
    return state, goal_dist, angle_err


class DuelingDoubleDQNAgent:
    """Dueling Double DQN with Prioritized Experience Replay and Confidence Scoring."""

    def __init__(
        self,
        state_dim: int = config.STATE_DIM,
        action_dim: int = config.ACTION_DIM,
        lr: float = config.LEARNING_RATE,
        gamma: float = config.GAMMA,
        device: str | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.online_net = DuelingDQN(state_dim, action_dim).to(self.device)
        self.target_net = DuelingDQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss(reduction="none")
        self.replay = PrioritizedReplayBuffer(state_dim=state_dim)

        self.epsilon = config.EPSILON_START
        self.train_steps = 0
        self.episodes = 0
        self.last_inference_ms = 0.0

    @torch.no_grad()
    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> Tuple[int, float, np.ndarray]:
        """Select action and return (action_idx, confidence_in_[0,1], q_values)."""
        t0 = time.perf_counter()
        state_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        q_vals = self.online_net(state_t).squeeze(0).cpu().numpy()
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

        # Confidence from softmax probability of best action
        q_shifted = q_vals - np.max(q_vals)
        probs = np.exp(q_shifted / 1.5)
        probs /= np.sum(probs)
        confidence = float(np.max(probs))

        if not eval_mode and np.random.random() < self.epsilon:
            action = int(np.random.randint(self.action_dim))
        else:
            action = int(np.argmax(q_vals))

        return action, confidence, q_vals

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay.add(state, action, reward, next_state, done)

    def train_step(self, batch_size: int = config.BATCH_SIZE) -> float | None:
        if len(self.replay) < batch_size:
            return None

        states, actions, rewards, next_states, dones, weights, tree_indices = self.replay.sample(batch_size)

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).unsqueeze(1).to(self.device)
        rewards_t = torch.from_numpy(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).unsqueeze(1).to(self.device)
        weights_t = torch.from_numpy(weights).unsqueeze(1).to(self.device)

        q_pred = self.online_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            # Double DQN: online net selects best next action, target net evaluates it
            next_actions = self.online_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states_t).gather(1, next_actions)
            q_target = rewards_t + (1.0 - dones_t) * self.gamma * next_q

        td_errors = q_target - q_pred
        per_sample_loss = self.loss_fn(q_pred, q_target)
        loss = (weights_t * per_sample_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 5.0)
        self.optimizer.step()

        self.replay.update_priorities(tree_indices, td_errors.detach().squeeze(1).cpu().numpy())
        self._soft_update_target()
        self.train_steps += 1
        return float(loss.item())

    def _soft_update_target(self, tau: float = config.TARGET_UPDATE_TAU) -> None:
        for t_param, o_param in zip(self.target_net.parameters(), self.online_net.parameters()):
            t_param.data.copy_(tau * o_param.data + (1.0 - tau) * t_param.data)

    def decay_epsilon(self) -> None:
        self.epsilon = max(config.EPSILON_END, self.epsilon * config.EPSILON_DECAY)
        self.episodes += 1
