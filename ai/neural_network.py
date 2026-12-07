"""
Dueling Deep Q-Network Architecture for AIRA-NAV.

Takes the 48-dimensional perception + navigation state vector and outputs
Q-values for the 7 discrete differential-drive actions via separate Value V(s)
and Advantage A(s, a) streams.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import config


class DuelingDQN(nn.Module):
    """Dueling Q-Network with LayerNorm-stabilized feature trunk."""

    def __init__(
        self,
        state_dim: int = config.STATE_DIM,
        action_dim: int = config.ACTION_DIM,
        hidden_dims: tuple[int, ...] = config.HIDDEN_DIMS,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        layers: list[nn.Module] = []
        in_dim = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU(inplace=True))
            in_dim = h
        self.feature_net = nn.Sequential(*layers)

        self.value_stream = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.dim() == 1:
            state = state.unsqueeze(0)
        features = self.feature_net(state)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))
