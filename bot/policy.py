"""Decide an action.

A Policy sees exactly what a player sees: the `Observation` and the hand's betting events
(`HandHistory.events` live, `HoldemHand.events` offline -- same shape). The same objects therefore
play on the server (bot/client.py) and in offline matches / training (eval/, training/); the
rule-based bots in agents/ implement this interface too.

`ModelPolicy` loads the DMC Q-network (training/model.py), scores Q(state, action) for every legal
menu action (features/), and plays the argmax. If the model fails on a decision, it falls back to a
rule bot from agents/ (call/raise when equity beats pot odds, else fold/check).
"""
from __future__ import annotations

from typing import Optional, Protocol, Sequence

from bot.action_map import CALL, CHECK
from bot.adapter import Observation

Decision = tuple[str, Optional[int]]  # (fold|check|call|raise, raise target or None)


class Policy(Protocol):
    def act(self, obs: Observation, events: Sequence[dict]) -> Decision: ...


class CheckCallPolicy:
    """Check when free, otherwise call. Never raises, so it can't make sizing mistakes."""

    def act(self, obs: Observation, events: Sequence[dict]) -> Decision:
        return (CHECK, None) if obs.to_call == 0 else (CALL, None)


class ModelPolicy:
    """The trained DMC network: argmax Q over the legal menu actions (features/ + training/model.py).

    If the model fails on a decision for any reason, `fallback` (a rule bot from agents/) decides instead,
    so a bad state never costs us a timeout. Loading refuses a model trained on another feature layout."""

    def __init__(self, path: str, fallback: Optional[Policy] = None):
        from training.model import best_choice, load_checkpoint  # torch is only needed when a model is used
        self.model, self.meta = load_checkpoint(path, "cpu")
        self._best_choice = best_choice
        self.fallback = fallback or CheckCallPolicy()
        self.failures = 0

    def act(self, obs: Observation, events: Sequence[dict]) -> Decision:
        try:
            choice, _ = self._best_choice(self.model, obs, events)
            return choice.kind, choice.target
        except Exception:
            self.failures += 1
            return self.fallback.act(obs, events)
