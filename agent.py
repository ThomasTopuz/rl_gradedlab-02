"""Load the submitted Double DQN policy without executing the training notebook.

    from agent import load_agent
    agent = load_agent()
    actions = agent.select_action(states)

The training implementation is in DQN_lands_on_the_moon updated.ipynb.
This module needs only numpy, torch and the saved checkpoint for inference.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent / "artifacts/optuna/selected/main_best.pt"
)


class DQNAgent:
    """Greedy inference using the trained network and its saved architecture."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
        self.device = torch.device(device)
        saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.config = saved["config"]
        layers, width = [], 8
        for _ in range(self.config["n_hidden_layers"]):
            layers.extend([nn.Linear(width, self.config["hidden_size"]), nn.ReLU()])
            width = self.config["hidden_size"]
        layers.append(nn.Linear(width, 4))
        self.online = nn.Sequential(*layers).to(self.device)
        self.online.load_state_dict(saved["online"])
        self.online.eval()
        self.online.requires_grad_(False)

    @classmethod
    def load(cls, checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
        return cls(checkpoint, device)

    @torch.inference_mode()
    def select_action(self, states):
        """Return an integer for (8,) states or integer actions for (N, 8)."""
        states = np.asarray(states, dtype=np.float32)
        single = states.ndim == 1
        if states.ndim not in (1, 2) or states.shape[-1] != 8:
            raise ValueError("Expected states with shape (8,) or (N, 8)")
        batch = states[None, :] if single else states
        actions = self.online(
            torch.as_tensor(batch, device=self.device)
        ).argmax(dim=1).cpu().numpy()
        return int(actions[0]) if single else actions


def load_agent(checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
    """Load on CPU by default; paths are relative to this module, not the cwd."""
    return DQNAgent.load(checkpoint, device)
