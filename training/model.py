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
from features.encoding import ENCODING_VERSION, STATE_SIZE, SUPPORTED_VERSIONS, encode_state, state_size

INPUT_SIZE = STATE_SIZE + ACTION_SIZE
DEFAULT_HIDDEN = (512, 512, 256)


class QNetwork(nn.Module):
    def __init__(self, hidden: Sequence[int] = DEFAULT_HIDDEN, encoding_version: int = ENCODING_VERSION):
        super().__init__()
        self.hidden = tuple(hidden)
        self.encoding_version = encoding_version
        layers: list[nn.Module] = []
        width = state_size(encoding_version) + ACTION_SIZE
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
def best_choice(model: QNetwork, obs: Observation, events: Sequence[dict], device: str = "cpu",
                profiles: Optional[dict] = None) -> tuple[MenuChoice, np.ndarray]:
    """Score every legal menu action; return the best one and all the Q-values. `profiles` (opponent id ->
    agents.profiles.profile_vector) is used by version-2 models and ignored by version-1 ones."""
    menu = legal_menu(obs)
    state = encode_state(obs, events, profiles, version=getattr(model, "encoding_version", ENCODING_VERSION))
    actions = np.stack([encode_action(c, obs) for c in menu])
    q = model(torch.from_numpy(build_inputs(state, actions)).to(device)).cpu().numpy()
    return menu[int(q.argmax())], q


def save_checkpoint(path: str | Path, model: QNetwork, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    version = getattr(model, "encoding_version", ENCODING_VERSION)
    torch.save({"state_dict": model.state_dict(), "hidden": model.hidden, "encoding_version": version,
                "state_size": state_size(version), "action_size": ACTION_SIZE, "meta": meta}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[QNetwork, dict]:
    """Load a model; refuses one trained on a different feature layout (it would see garbage)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    version = ckpt.get("encoding_version")
    if version not in SUPPORTED_VERSIONS or ckpt.get("state_size") != state_size(version)             or ckpt.get("action_size") != ACTION_SIZE:
        raise ValueError(f"{path}: trained on encoding v{version} ({ckpt.get('state_size')}+{ckpt.get('action_size')} "
                         f"inputs); this code supports v{SUPPORTED_VERSIONS} ({[state_size(v) for v in SUPPORTED_VERSIONS]}"
                         f"+{ACTION_SIZE}). Retrain or check out matching code.")
    model = QNetwork(ckpt["hidden"], version).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})


class QPolicy:
    """A trained network as a `bot.policy.Policy`: argmax Q over the legal menu (epsilon: random instead).
    It profiles opponents as it plays (agents/profiles.py) and gives version-2 models those profiles."""

    def __init__(self, model: QNetwork, epsilon: float = 0.0, seed: Optional[int] = None, device: str = "cpu"):
        import random
        from agents.profiles import OpponentTracker
        self.model, self.epsilon, self.device = model, epsilon, device
        self.rng = random.Random(seed)
        self.tracker = OpponentTracker(me="")

    def observe(self, obs: Observation, events: Sequence[dict]) -> None:
        self.tracker.me = obs.player_id
        self.tracker.observe(obs, events)

    def profiles(self, obs: Observation) -> dict:
        from agents.profiles import profile_vector
        return {p.id: profile_vector(self.tracker.stats.get(p.id)) for p in obs.players if p.id != obs.player_id}

    def act(self, obs: Observation, events: Sequence[dict]):
        self.observe(obs, events)
        if self.epsilon and self.rng.random() < self.epsilon:
            choice = self.rng.choice(legal_menu(obs))
        else:
            choice, _ = best_choice(self.model, obs, events, self.device, self.profiles(obs))
        return choice.kind, choice.target


def upgrade_to_v2(old: QNetwork) -> QNetwork:
    """A version-2 network that behaves exactly like a version-1 one: the old weights are copied to where each input
    moved (opponent slots grew by agents.profiles.PROFILE_SIZE) and the new profile inputs start with zero weight,
    so training only has to learn how to use them."""
    from agents.profiles import PROFILE_SIZE
    from features import encoding as enc
    if getattr(old, "encoding_version", 1) != 1:
        raise ValueError("expects a version-1 network")
    new = QNetwork(old.hidden, 2)
    before = enc._CARDS + enc._CARD_SUMMARY + enc._STREET + enc._TABLE + enc._MONEY  # inputs ahead of the opponents
    slots = enc.MAX_PLAYERS - 1
    mapping = list(range(before))
    for k in range(slots):
        mapping += [before + k * (enc._OPP + PROFILE_SIZE) + f for f in range(enc._OPP)]
    shift = slots * PROFILE_SIZE
    tail_start = before + slots * enc._OPP
    mapping += [i + shift for i in range(tail_start, state_size(1) + ACTION_SIZE)]
    with torch.no_grad():
        for p_new, p_old in zip(new.parameters(), old.parameters()):
            if p_new.shape == p_old.shape:
                p_new.copy_(p_old)
        first_new, first_old = new.net[0].weight, old.net[0].weight
        first_new.zero_()
        first_new[:, mapping] = first_old
    return new.eval()
