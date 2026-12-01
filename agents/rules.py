"""Rule-based bots: opponents for DMC training, baselines for eval/, and the live bot's fallback.

Every bot implements `bot.policy.Policy` -- `act(obs, events) -> (kind, target)` -- so the same object
plays in the offline engine (eval/match.py, training/) and on the real server (bot/client.py).

- `RandomAgent`: a random legal menu action (same menu the network chooses from).
- `CallingStation`: always check/call (bot.policy.CheckCallPolicy).
- `RuleAgent`: a preflop chart on the Chen score + postflop Monte Carlo equity vs pot odds, with a
  bluffing rate and a bet size. `PRESETS` gives distinct styles (tight/loose x passive/aggressive), so
  the network meets varied opponents instead of only itself. `make_agent(name, seed)` builds any of them.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Optional, Sequence

from agents.strength import chen_score, equity
from bot.action_map import CALL, CHECK, FOLD, RAISE
from bot.adapter import Observation
from bot.policy import CheckCallPolicy, Decision
from features.actions import legal_menu, to_decision

MAX_EQUITY_OPPONENTS = 4  # more opponents than this are treated as 4 (keeps equity fast)


class RandomAgent:
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def act(self, obs: Observation, events: Sequence[dict]) -> Decision:
        return to_decision(self.rng.choice(legal_menu(obs)))


CallingStation = CheckCallPolicy


@dataclass(frozen=True)
class Style:
    open_chen: float      # preflop: enter an unraised pot (limp / check) with at least this score
    raise_chen: float     # preflop: open-raise with at least this
    call_chen: float      # preflop: call a raise with at least this
    reraise_chen: float   # preflop: re-raise with at least this
    value_equity: float   # postflop: bet / raise for value at or above this equity
    call_margin: float    # postflop: call when equity >= pot odds + this
    bluff: float          # postflop: chance to bet when checked to with a weak hand
    bet_size: float       # postflop bet / raise size, as a fraction of the pot
    samples: int = 150    # Monte Carlo samples per postflop decision
    preflop_raise_pot: float = 0.0  # >0: preflop raises are this many pots instead of 3x (copies of real bots)


PRESETS: dict[str, Style] = {
    # Copies of real class bots from the 2026-11-30 practice round, tuned so agents/profiles.py measures them
    # like their originals (see tests/test_profiles.py and practice_round_notes):
    "shover":    Style(open_chen=1, raise_chen=9, call_chen=2, reraise_chen=12, value_equity=0.45,
                       call_margin=-0.10, bluff=0.30, bet_size=25.0, preflop_raise_pot=25.0),   # 'G model A'
    "overbettor": Style(open_chen=1, raise_chen=9, call_chen=3, reraise_chen=13, value_equity=0.45,
                        call_margin=-0.08, bluff=0.40, bet_size=4.0, preflop_raise_pot=4.0),     # 'G'
    "aggressor": Style(open_chen=4, raise_chen=5, call_chen=6, reraise_chen=9, value_equity=0.50,
                       call_margin=-0.04, bluff=0.40, bet_size=1.2, preflop_raise_pot=1.2),       # gerald, 'G Model R'
    "tag":    Style(open_chen=7, raise_chen=9,  call_chen=9,  reraise_chen=11, value_equity=0.62,
                    call_margin=0.05, bluff=0.10, bet_size=0.75),
    "lag":    Style(open_chen=5, raise_chen=6,  call_chen=7,  reraise_chen=9,  value_equity=0.55,
                    call_margin=0.00, bluff=0.30, bet_size=1.0),
    "rock":   Style(open_chen=9, raise_chen=11, call_chen=11, reraise_chen=13, value_equity=0.72,
                    call_margin=0.08, bluff=0.00, bet_size=0.5),
    "maniac": Style(open_chen=2, raise_chen=4,  call_chen=3,  reraise_chen=7,  value_equity=0.45,
                    call_margin=-0.05, bluff=0.50, bet_size=1.5),
}


class RuleAgent:
    def __init__(self, style: Style, seed: Optional[int] = None):
        self.style = style
        self.rng = random.Random(seed)

    def act(self, obs: Observation, events: Sequence[dict]) -> Decision:
        if len(obs.hole_cards) != 2:
            return (CHECK, None) if obs.to_call == 0 else (FOLD, None)
        if not obs.board:
            return self._preflop(obs)
        return self._postflop(obs)

    @staticmethod
    def _passive(obs: Observation, willing: bool) -> Decision:
        if obs.to_call == 0:
            return CHECK, None
        return (CALL, None) if willing else (FOLD, None)

    def _preflop(self, obs: Observation) -> Decision:
        s, bb = self.style, max(obs.big_blind, 1)
        chen = chen_score(obs.hole_cards)
        raised = obs.current_bet > bb
        if raised:
            if chen >= s.reraise_chen:
                return RAISE, self._preflop_target(obs, 3 * obs.current_bet)
            # Calling a raise costs more the bigger it is: demand a bit more per 5 BB we must put in.
            return self._passive(obs, chen >= s.call_chen + obs.to_call / bb / 5)
        if chen >= s.raise_chen:
            limpers = sum(1 for p in obs.dealt_in if p.bet == obs.current_bet and p.id != obs.player_id)
            return RAISE, self._preflop_target(obs, 3 * bb + bb * max(limpers - 1, 0))
        return self._passive(obs, chen >= s.open_chen)

    def _preflop_target(self, obs: Observation, default: int) -> int:
        if self.style.preflop_raise_pot <= 0:
            return default
        return obs.current_bet + int(self.style.preflop_raise_pot * (obs.pot + obs.to_call))

    def _postflop(self, obs: Observation) -> Decision:
        s = self.style
        opponents = min(len(obs.active_opponents), MAX_EQUITY_OPPONENTS)
        eq = equity(obs.hole_cards, obs.board, opponents, s.samples, self.rng)
        to_call, pot = obs.to_call, obs.pot
        bet_to = obs.current_bet + int(s.bet_size * (pot + to_call))
        if to_call == 0:
            if eq >= s.value_equity or self.rng.random() < s.bluff:
                return RAISE, bet_to
            return CHECK, None
        if eq >= s.value_equity + 0.15:
            return RAISE, bet_to
        pot_odds = to_call / (pot + to_call)
        return (CALL, None) if eq >= pot_odds + s.call_margin else (FOLD, None)


AGENT_NAMES = ("random", "station", *PRESETS)


def make_agent(name: str, seed: Optional[int] = None, samples: Optional[int] = None):
    """Build a rule-based bot by name: random | station | tag | lag | rock | maniac.
    `samples` overrides the Monte Carlo equity samples (fewer = faster, noisier; training uses ~50)."""
    if name == "random":
        return RandomAgent(seed)
    if name == "station":
        return CallingStation()
    if name in PRESETS:
        style = PRESETS[name] if samples is None else replace(PRESETS[name], samples=samples)
        return RuleAgent(style, seed)
    raise ValueError(f"Unknown agent {name!r}; choose from {AGENT_NAMES}")
