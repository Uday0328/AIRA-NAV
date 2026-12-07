"""
Prioritized Experience Replay (PER) with SumTree and Importance-Sampling Weights.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

import config


class SumTree:
    """Binary segment tree for O(log N) prioritized sampling."""

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)
        self.write_idx = 0
        self.size = 0

    @property
    def total_priority(self) -> float:
        return float(self.tree[0])

    def add(self, priority: float) -> int:
        data_idx = self.write_idx
        tree_idx = data_idx + self.capacity - 1
        self.update(tree_idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return data_idx

    def update(self, tree_idx: int, priority: float) -> None:
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get_leaf(self, value: float) -> Tuple[int, float, int]:
        parent = 0
        while True:
            left = 2 * parent + 1
            right = left + 1
            if left >= len(self.tree):
                leaf_idx = parent
                break
            if value <= self.tree[left]:
                parent = left
            else:
                value -= self.tree[left]
                parent = right
        data_idx = leaf_idx - self.capacity + 1
        return leaf_idx, float(self.tree[leaf_idx]), data_idx


class PrioritizedReplayBuffer:
    """Proportional Prioritized Experience Replay with annealed beta."""

    def __init__(
        self,
        capacity: int = config.REPLAY_CAPACITY,
        state_dim: int = config.STATE_DIM,
        alpha: float = config.PER_ALPHA,
        beta_start: float = config.PER_BETA_START,
        beta_end: float = config.PER_BETA_END,
        beta_frames: int = config.PER_BETA_FRAMES,
    ) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_frames = max(1, int(beta_frames))
        self.frame = 1
        self.max_priority = 1.0
        self.eps = 1e-5

        self.tree = SumTree(self.capacity)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)

    def __len__(self) -> int:
        return self.tree.size

    @property
    def beta(self) -> float:
        frac = min(1.0, self.frame / self.beta_frames)
        return self.beta_start + frac * (self.beta_end - self.beta_start)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        priority = self.max_priority ** self.alpha
        data_idx = self.tree.add(priority)
        self.states[data_idx] = state
        self.actions[data_idx] = action
        self.rewards[data_idx] = reward
        self.next_states[data_idx] = next_state
        self.dones[data_idx] = 1.0 if done else 0.0

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        total = max(self.tree.total_priority, 1e-8)
        segment = total / batch_size
        beta = self.beta
        self.frame += 1

        tree_indices = np.zeros(batch_size, dtype=np.int64)
        data_indices = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float64)

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            val = np.random.uniform(a, b)
            t_idx, prio, d_idx = self.tree.get_leaf(val)
            d_idx = max(0, min(self.tree.size - 1, d_idx))
            tree_indices[i] = t_idx
            data_indices[i] = d_idx
            priorities[i] = max(prio, self.eps)

        probs = priorities / total
        weights = (self.tree.size * probs) ** (-beta)
        weights = (weights / np.max(weights)).astype(np.float32)

        return (
            self.states[data_indices],
            self.actions[data_indices],
            self.rewards[data_indices],
            self.next_states[data_indices],
            self.dones[data_indices],
            weights,
            tree_indices,
        )

    def update_priorities(self, tree_indices: np.ndarray, td_errors: np.ndarray) -> None:
        for t_idx, err in zip(tree_indices, td_errors):
            prio = (abs(float(err)) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, prio)
            self.tree.update(int(t_idx), prio)
