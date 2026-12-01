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


# How strong a bettor's hand is, by their profile: we compare our hand against the best of this many random hands.
# Shovers bet almost anything (1 = a random hand); stations and rocks rarely bet without a strong hand.
BETTOR_RANGE = {"shover": 1.0, "aggressor": 2.0, "passive": 2.5, "station": 3.0, "rock": 3.0}
# Equity we need before risking more than `risk_cap` of our chips, by the opponent's profile (the bettor's when we
# face a bet, else the average of the live opponents). Tuned in eval/sim_match.py on 2026-12-01: a flat 0.8 was
# best vs check/call bots, a flat 0.7 vs shovers/aggressors; per-profile gets both.
NEEDED_EQUITY = {"shover": 0.50, "aggressor": 0.70, "passive": 0.75, "station": 0.80, "rock": 0.80}


class ModelPolicy:
    """The trained DMC network: argmax Q over the legal menu actions (features/ + training/model.py), plus two
    layers driven by live opponent profiles (agents/profiles.py):

    * Bust guard (chips carry over; 0 chips = eliminated): never let one hand put more than `risk_cap` of the
      chips we started it with at stake unless our equity is high enough. When facing a bet, equity is measured
      against the range the bettor's profile implies (BETTOR_RANGE) and the bar depends on that profile
      (NEEDED_EQUITY: low vs shovers, who shove light, high vs stations/rocks). When we bet, the bar is the average
      over the live opponents. Without profiles (adapt=False) the bar is `risk_equity` (`shover_discount` unused).
    * No bluffing calling stations: they never fold, so with every live opponent profiled as a station we only
      bet / raise with `value_vs_station` equity; otherwise we take the best-scored check / call / fold.

    `observe(obs, events)` must see every state (bot/client.py and eval/ call it); `act` also feeds it.
    If anything fails, `fallback` (a rule bot) decides, so a bad state never costs us a timeout."""

    def __init__(self, path: str, fallback: Optional[Policy] = None, risk_cap: float = 0.10,
                 risk_equity: float = 0.80, shover_discount: float = 0.20, value_vs_station: float = 0.55,
                 profiles: Optional[str] = None, adapt: bool = True, range_calls: bool = True,
                 call_margin: float = 0.15, override_folds: bool = False):
        from agents.profiles import OpponentTracker
        from training.model import best_choice, load_checkpoint  # torch is only needed when a model is used
        self.model, self.meta = load_checkpoint(path, "cpu")
        self._best_choice = best_choice
        self.fallback = fallback or CheckCallPolicy()
        self.failures = 0
        self.risk_cap, self.risk_equity = risk_cap, risk_equity
        self.shover_discount, self.value_vs_station, self.adapt = shover_discount, value_vs_station, adapt
        self.profiles_path = profiles
        self.tracker = OpponentTracker.load(profiles, me="") if profiles else OpponentTracker(me="")
        self._saved_hands = 0
        self.range_calls, self.call_margin, self.override_folds = range_calls, call_margin, override_folds
        self.guarded = self.no_bluffs = self.range_decisions = 0

    # ---- opponent tracking ----
    def observe(self, obs: Observation, events: Sequence[dict]) -> None:
        self.tracker.me = obs.player_id
        self.tracker.observe(obs, events)
        if self.profiles_path and len(self.tracker._done) >= self._saved_hands + 10:
            self._saved_hands = len(self.tracker._done)
            try:
                self.tracker.save(self.profiles_path)
            except OSError:
                pass

    def _profile(self, pid: str) -> dict:
        return self.tracker.profile(pid)

    def _bettor(self, obs: Observation, events: Sequence[dict]) -> Optional[str]:
        """Who made the bet we face: the last raiser on this street (else the last raiser this hand)."""
        raises = [e for e in events if e.get("type") == "raise" and e.get("player") != obs.player_id]
        on_street = [e for e in raises if e.get("street") == obs.phase]
        pick = (on_street or raises)
        return pick[-1]["player"] if pick else None

    # ---- equity helpers ----
    def _equity(self, obs: Observation, n_random: float) -> float:
        import random
        from agents.strength import equity
        n = max(1, min(int(round(n_random)), 6))
        return equity(obs.hole_cards, obs.board, n, 300, random.Random(obs.hand_number * 31 + len(obs.board)))

    def _choose(self, obs: Observation, events: Sequence[dict], menu, q):
        from features.encoding import replay_contributions
        order = sorted(range(len(menu)), key=lambda i: -q[i])
        best = menu[order[0]]
        if len(obs.hole_cards) != 2:
            return best
        put_in, _ = replay_contributions(obs, events)
        mine = put_in.get(obs.player_id, 0)
        start = obs.my_stack + mine  # chips we had when the hand began
        def safe(c):
            return mine + c.chips <= self.risk_cap * start or c.kind in ("fold", "check")
        def best_safe(pred=safe):
            return next((menu[i] for i in order if pred(menu[i])), best)
        opps = obs.active_opponents

        # 1. Counter calling stations: no bluffs into players who never fold.
        if self.adapt and best.kind == "raise" and opps:
            p_station = sum(self._profile(p.id)["station"] for p in opps) / len(opps)
            if p_station > 0.5 and self._equity(obs, len(opps)) < self.value_vs_station:
                self.no_bluffs += 1
                best = best_safe(lambda c: c.kind != "raise")

        bettor = self._bettor(obs, events) if obs.to_call > 0 else None

        # 2. Facing a big bet: call or fold on our equity against the hands this bettor plays this way
        #    (agents/ranges.py), instead of a fixed strength bar.
        if self.adapt and self.range_calls and bettor and mine + obs.to_call > self.risk_cap * start:
            return self._range_decision(obs, events, menu, best, bettor, best_safe)

        # 3. Bust guard.
        if self.risk_cap >= 1.0 or safe(best):
            return best
        needed, n_random = self.risk_equity, float(len(opps))
        if self.adapt and bettor:
            prof = self._profile(bettor)
            n_random += sum(prof[k] * BETTOR_RANGE[k] for k in prof) - 1  # the bettor's range is stronger
            needed = sum(prof[k] * NEEDED_EQUITY[k] for k in prof)
        elif self.adapt and opps:  # we are the one betting big: how much risk depends on who can call
            needed = sum(self._profile(p.id)[k] * NEEDED_EQUITY[k] for p in opps for k in NEEDED_EQUITY) / len(opps)
        elif obs.to_call > 0:
            n_random *= 3  # unknown bettor: assume strong (found live: top pair called a river shove and lost)
        if self._equity(obs, n_random) >= needed:
            return best
        self.guarded += 1
        return best_safe()

    def _range_decision(self, obs, events, menu, best, bettor, best_safe):
        from agents.ranges import range_equity
        self.range_decisions += 1
        eq = range_equity(obs, events, bettor, self._profile(bettor), seed=obs.hand_number * 31 + len(obs.board))
        pot_odds = obs.to_call / (obs.pot + obs.to_call)
        if eq < pot_odds + self.call_margin:
            return next(c for c in menu if c.kind == "fold") if any(c.kind == "fold" for c in menu) else best_safe()
        if best.kind == "raise" and eq < 0.5:  # good enough to call, not to put more in
            best = next((c for c in menu if c.kind == "call"), best)
        if best.kind == "fold" and self.override_folds:
            best = next((c for c in menu if c.kind == "call"), best)
        return best

    def act(self, obs: Observation, events: Sequence[dict]) -> Decision:
        try:
            from features.actions import legal_menu
            self.observe(obs, events)
            from agents.profiles import profile_vector
            profiles = {p.id: profile_vector(self.tracker.stats.get(p.id)) for p in obs.players if p.id != obs.player_id}
            choice, q = self._best_choice(self.model, obs, events, "cpu", profiles)
            choice = self._choose(obs, events, legal_menu(obs), q)
            return choice.kind, choice.target
        except Exception:
            self.failures += 1
            return self.fallback.act(obs, events)
