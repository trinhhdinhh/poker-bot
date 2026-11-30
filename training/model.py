"""Q-network: MLP over concat(state features, action features) -> expected return in big blinds.

Shared by training and bot/policy.py. Saved to results/checkpoints/ with ENCODING_VERSION so the bot
refuses a model trained on a different feature layout.

- `QNetwork`: the MLP. `q_values(states, actions)` scores many (state, action) rows at once.
- `best_choice(model, obs, events)`: score every legal menu action for one decision and pick the argmax.
- `save_checkpoint` / `load_checkpoint`: a .pt file holding the weights plus the layout they were trained on.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from bot.adapter import Observation
from features.actions import ACTION_SIZE, MenuChoice, encode_action, legal_menu
from features.encoding import ENCODING_VERSION, STATE_SIZE, encode_state

INPUT_SIZE = STATE_SIZE + ACTION_SIZE
DEFAULT_HIDDEN = (512, 512, 256)


class QNetwork(nn.Module):
    def __init__(self, hidden: Sequence[int] = DEFAULT_HIDDEN):
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        width = INPUT_SIZE
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, INPUT_SIZE] = concat(state, action) -> [B] expected return in big blinds."""
        return self.net(x).squeeze(-1)


def build_inputs(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """One state [S] with k candidate actions [k, A] -> network rows [k, S + A]."""
    return np.concatenate([np.broadcast_to(state, (len(actions), state.shape[0])), actions], axis=1)


@torch.inference_mode()
def best_choice(model: QNetwork, obs: Observation, events: Sequence[dict],
                device: str = "cpu") -> tuple[MenuChoice, np.ndarray]:
    """Score every legal menu action; return the best one and all the Q-values (big blinds)."""
    menu = legal_menu(obs)
    state = encode_state(obs, events)
    actions = np.stack([encode_action(c, obs) for c in menu])
    q = model(torch.from_numpy(build_inputs(state, actions)).to(device)).cpu().numpy()
    return menu[int(q.argmax())], q


def save_checkpoint(path: str | Path, model: QNetwork, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": model.hidden, "encoding_version": ENCODING_VERSION,
                "state_size": STATE_SIZE, "action_size": ACTION_SIZE, "meta": meta}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[QNetwork, dict]:
    """Load a model; refuses one trained on a different feature layout (it would see garbage)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if (ckpt.get("encoding_version"), ckpt.get("state_size"), ckpt.get("action_size")) != \
            (ENCODING_VERSION, STATE_SIZE, ACTION_SIZE):
        raise ValueError(f"{path}: trained on encoding v{ckpt.get('encoding_version')} "
                         f"({ckpt.get('state_size')}+{ckpt.get('action_size')} inputs); this code is "
                         f"v{ENCODING_VERSION} ({STATE_SIZE}+{ACTION_SIZE}). Retrain or check out matching code.")
    model = QNetwork(ckpt["hidden"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})


class QPolicy:
    """A trained network as a `bot.policy.Policy`: argmax Q over the legal menu (epsilon: random instead)."""

    def __init__(self, model: QNetwork, epsilon: float = 0.0, seed: Optional[int] = None, device: str = "cpu"):
        import random
        self.model, self.epsilon, self.device = model, epsilon, device
        self.rng = random.Random(seed)

    def act(self, obs: Observation, events: Sequence[dict]):
        if self.epsilon and self.rng.random() < self.epsilon:
            choice = self.rng.choice(legal_menu(obs))
        else:
            choice, _ = best_choice(self.model, obs, events, self.device)
        return choice.kind, choice.target
