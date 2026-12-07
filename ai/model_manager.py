"""
Checkpoint & Model Persistence Manager for AIRA-NAV.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

import config


class ModelManager:
    """Handles saving, loading, and listing trained DQN checkpoints."""

    def __init__(self, checkpoints_dir: Path = config.CHECKPOINTS_DIR) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        agent: Any,
        filename: str = "dqn_latest.pt",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        path = self.checkpoints_dir / filename
        payload = {
            "online_state_dict": agent.online_net.state_dict(),
            "target_state_dict": agent.target_net.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "epsilon": agent.epsilon,
            "train_steps": agent.train_steps,
            "episodes": agent.episodes,
            "state_dim": agent.state_dim,
            "action_dim": agent.action_dim,
            "metadata": metadata or {},
        }
        torch.save(payload, path)
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": path.name,
                    "epsilon": agent.epsilon,
                    "train_steps": agent.train_steps,
                    "episodes": agent.episodes,
                    **(metadata or {}),
                },
                f,
                indent=2,
            )
        return path

    def load_checkpoint(self, agent: Any, filename: str = "dqn_latest.pt") -> Dict[str, Any]:
        path = self.checkpoints_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location=agent.device, weights_only=False)
        agent.online_net.load_state_dict(payload["online_state_dict"])
        agent.target_net.load_state_dict(payload["target_state_dict"])
        if "optimizer_state_dict" in payload:
            agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        agent.epsilon = float(payload.get("epsilon", config.EPSILON_END))
        agent.train_steps = int(payload.get("train_steps", 0))
        agent.episodes = int(payload.get("episodes", 0))
        return payload.get("metadata", {})

    def list_checkpoints(self) -> list[Path]:
        return sorted(self.checkpoints_dir.glob("*.pt"))
