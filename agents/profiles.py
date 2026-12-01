"""Opponent profiles: per-opponent statistics, built from what we see at the table, and a live classifier that
matches each opponent to an archetype so the bot can counter them.

- `OpponentStats`: counts per opponent (hands dealt, voluntarily played, raised preflop, raises / calls / folds,
  folds when facing a bet, raise sizes as pot multiples, overbet shoves). `features()` turns them into rates.
- `ARCHETYPES`: feature centroids for the styles seen in the 2026-11-30 practice round (see `practice_round_notes`)
  plus the classic ones. `classify(stats)` -> probability per archetype; with few hands it stays close to the prior.
- `OpponentTracker`: feed it every (observation, events) you see -- live states or offline engine hands -- and it
  updates the stats once per finished hand. It survives match restarts (opponents keep their ids) and can be saved
  to / loaded from JSON, so profiles collected in one round are the starting point for the next.

Build profiles from logged live rounds:  python -m agents.profiles results/live_targe*.log --me targe
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional, Sequence

from bot.adapter import STREETS, Observation

SHOVE_POT_MULTIPLE = 3.0   # a raise adding >= 3x the pot is an overbet shove


@dataclass
class OpponentStats:
    hands: int = 0
    vpip: int = 0          # hands they put chips in voluntarily preflop (call or raise)
    pfr: int = 0           # hands they raised preflop
    raises: int = 0
    calls: int = 0
    checks: int = 0
    folds: int = 0
    faced_bet: int = 0     # actions taken while facing a bet
    folded_to_bet: int = 0
    raise_pot_sum: float = 0.0  # sum over raises of chips added / pot before the raise
    shoves: int = 0        # raises adding >= SHOVE_POT_MULTIPLE x pot

    def add(self, other: "OpponentStats", weight: float = 1.0) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + weight * getattr(other, f.name))

    def features(self) -> dict[str, Optional[float]]:
        """Rates used for classification; None when there isn't enough data for that rate yet."""
        def rate(a, b, need):
            return a / b if b >= need else None
        return {
            "vpip": rate(self.vpip, self.hands, 5),
            "pfr": rate(self.pfr, self.hands, 5),
            "agg": rate(self.raises, self.raises + self.calls, 4),
            "fold_to_bet": rate(self.folded_to_bet, self.faced_bet, 4),
            # log scale: 1x pot and 20x pot are very different, 20x and 24x are not
            "raise_size": math.log1p(self.raise_pot_sum / self.raises) if self.raises >= 2 else None,
            "shove_rate": rate(self.shoves, self.raises, 2),
        }


# Archetype centroids. The first four were measured from the practice round (2026-11-30, 234 hands); see
# practice_round_notes below. Scales say how far apart two values must be to count as clearly different.
ARCHETYPES: dict[str, dict[str, float]] = {
    "station":   {"vpip": 0.65, "pfr": 0.00, "agg": 0.00, "fold_to_bet": 0.02, "raise_size": math.log1p(1.0), "shove_rate": 0.0},
    "shover":    {"vpip": 0.70, "pfr": 0.08, "agg": 0.55, "fold_to_bet": 0.12, "raise_size": math.log1p(12.0), "shove_rate": 0.6},
    "aggressor": {"vpip": 0.38, "pfr": 0.28, "agg": 0.75, "fold_to_bet": 0.30, "raise_size": math.log1p(1.2), "shove_rate": 0.05},
    "passive":   {"vpip": 0.45, "pfr": 0.02, "agg": 0.25, "fold_to_bet": 0.35, "raise_size": math.log1p(1.2), "shove_rate": 0.05},
    "rock":      {"vpip": 0.15, "pfr": 0.10, "agg": 0.55, "fold_to_bet": 0.60, "raise_size": math.log1p(0.8), "shove_rate": 0.02},
}
SCALES = {"vpip": 0.12, "pfr": 0.08, "agg": 0.18, "fold_to_bet": 0.15, "raise_size": 0.5, "shove_rate": 0.2}
PRIOR = {"station": 0.25, "shover": 0.2, "aggressor": 0.25, "passive": 0.15, "rock": 0.15}
EVIDENCE_HANDS = 12  # with this many hands seen, the data and the prior weigh about the same

practice_round_notes = """Practice round 2026-11-30 (5-handed, 3 matches):
csc4444-pokerbot 2 'G model A': VPIP 75%, PFR 9%, raises/calls 0.6, fold 10%, avg raise 23.7x pot -> shover
csc4444-pokerbot   'G':         VPIP 66%, PFR 7%, raises/calls 0.7, fold 12%, avg raise 7.4x pot  -> shover
gerald-lv3         '67 bot v2': VPIP 45%, PFR 32%, raises/calls 3.5, fold 25%, avg raise 1.2x pot  -> aggressor
csc4444-pokerbot 4 'G Model R': VPIP 30%, PFR 24%, raises/calls 3.3, fold 30%, avg raise 1.2x pot  -> aggressor
(us, targe: VPIP 44%, PFR 1%, raises/calls 0.3 -> passive: the style that lost)"""


def classify(stats: OpponentStats, prior: Optional[dict[str, float]] = None) -> dict[str, float]:
    """Probability of each archetype. Distances use only the features with enough data; the result is blended
    with the prior by how many hands we've seen, so a new opponent starts near the prior."""
    prior = prior or PRIOR
    feats = {k: v for k, v in stats.features().items() if v is not None}
    if not feats:
        return dict(prior)
    loglik = {}
    for name, centre in ARCHETYPES.items():
        d2 = sum(((v - centre[k]) / SCALES[k]) ** 2 for k, v in feats.items())
        loglik[name] = -0.5 * d2 / len(feats) * 3  # per-feature average, sharpened
    top = max(loglik.values())
    lik = {k: math.exp(v - top) for k, v in loglik.items()}
    post = {k: lik[k] * prior[k] for k in ARCHETYPES}
    z = sum(post.values())
    post = {k: v / z for k, v in post.items()}
    w = stats.hands / (stats.hands + EVIDENCE_HANDS)
    return {k: (1 - w) * prior[k] + w * post[k] for k in ARCHETYPES}


def hand_stats(obs: Observation, events: Sequence[dict]) -> dict[str, OpponentStats]:
    """Replay one finished hand's events into per-player stat increments."""
    out = {p.id: OpponentStats(hands=1) for p in obs.dealt_in}
    street_bet = {p.id: 0 for p in obs.dealt_in}
    if obs.small_blind_player in street_bet:
        street_bet[obs.small_blind_player] = obs.small_blind
    if obs.big_blind_player in street_bet:
        street_bet[obs.big_blind_player] = obs.big_blind
    current_bet, street = obs.big_blind, "PREFLOP"
    pot = sum(street_bet.values())
    vpip, pfr = set(), set()
    for e in events:
        pid, kind = e.get("player"), e.get("type")
        if pid not in out or kind not in ("fold", "check", "call", "raise"):
            continue
        if e.get("street") != street and e.get("street") in STREETS:
            street, current_bet = e["street"], 0
            street_bet = {k: 0 for k in street_bet}
        s, paid = out[pid], int(e.get("amount") or 0)
        facing = current_bet > street_bet.get(pid, 0)
        if facing:
            s.faced_bet += 1
            if kind == "fold":
                s.folded_to_bet += 1
        if kind == "fold":
            s.folds += 1
        elif kind == "check":
            s.checks += 1
        elif kind == "call":
            s.calls += 1
            if street == "PREFLOP":
                vpip.add(pid)
        elif kind == "raise":
            s.raises += 1
            s.raise_pot_sum += paid / max(pot, 1)
            if paid >= SHOVE_POT_MULTIPLE * max(pot, 1):
                s.shoves += 1
            if street == "PREFLOP":
                vpip.add(pid)
                pfr.add(pid)
            current_bet = max(current_bet, int(e.get("target") or (street_bet.get(pid, 0) + paid)))
        street_bet[pid] = street_bet.get(pid, 0) + paid
        pot += paid
    for pid in vpip:
        out[pid].vpip = 1
    for pid in pfr:
        out[pid].pfr = 1
    return out


class OpponentTracker:
    """Accumulates OpponentStats per player id across hands and matches. Call `observe(obs, events)` as often as
    you like (every state, every decision); each hand is counted once, when it ends or the next one starts."""

    def __init__(self, me: str, saved: Optional[dict] = None, saved_weight: float = 1.0):
        self.me = me
        self.stats: dict[str, OpponentStats] = {}
        self.names: dict[str, str] = {}
        if saved:
            for pid, d in saved.get("stats", {}).items():
                s = OpponentStats()
                s.add(OpponentStats(**d), saved_weight)
                self.stats[pid] = s
        self._match, self._last_hand = 0, None
        self._key, self._obs, self._events, self._done = None, None, [], set()

    def observe(self, obs: Observation, events: Sequence[dict]) -> None:
        hn = obs.hand_number
        if self._last_hand is not None and hn < self._last_hand:
            self._match += 1  # hand numbers restart: a new match (the live server may not send match_number)
        self._last_hand = hn
        key = (obs.match_number, self._match, hn)
        if key != self._key:
            self._commit()
            self._key = key
        if obs.dealt_in:
            self._obs, self._events = obs, list(events)
        if obs.phase in ("WAITING", "SHOWDOWN") and self._events:
            self._commit()

    def _commit(self) -> None:
        if self._key is None or self._key in self._done or self._obs is None or not self._events:
            return
        self._done.add(self._key)
        for pid, inc in hand_stats(self._obs, self._events).items():
            if pid != self.me:
                self.stats.setdefault(pid, OpponentStats()).add(inc)
        self._obs, self._events = None, []

    def profile(self, pid: str) -> dict[str, float]:
        return classify(self.stats.get(pid, OpponentStats()))

    def label(self, pid: str) -> str:
        p = self.profile(pid)
        return max(p, key=p.get)

    def to_json(self) -> dict:
        return {"stats": {pid: asdict(s) for pid, s in self.stats.items()}}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def load(cls, path: str | Path, me: str, saved_weight: float = 1.0) -> "OpponentTracker":
        p = Path(path)
        return cls(me, json.loads(p.read_text()) if p.exists() else None, saved_weight)

    def report(self) -> str:
        lines = [f"{'player':24s}{'hands':>6}{'VPIP':>6}{'PFR':>6}{'agg':>6}{'f2bet':>6}{'size':>6}{'shove':>6}  class"]
        for pid, s in sorted(self.stats.items(), key=lambda kv: -kv[1].hands):
            f = s.features()
            fmt = lambda v, pct=True: "   -" if v is None else (f"{100 * v:5.0f}%" if pct else f"{v:6.1f}")
            p = self.profile(pid)
            best = max(p, key=p.get)
            size = None if f["raise_size"] is None else math.expm1(f["raise_size"])
            lines.append(f"{pid:24s}{int(s.hands):6d}{fmt(f['vpip'])}{fmt(f['pfr'])}{fmt(f['agg'])}{fmt(f['fold_to_bet'])}"
                         f"{fmt(size, False)}{fmt(f['shove_rate'])}  {best} ({100 * p[best]:.0f}%)")
        return "\n".join(lines)


def tracker_from_logs(paths: Sequence[str], me: str) -> OpponentTracker:
    """Replay `bot.client -v` logs (every state message) through a tracker."""
    from bot.adapter import HandHistory, parse_state, state_signature
    tracker, history, last = OpponentTracker(me), HandHistory(), None
    for path in paths:
        for line in open(path, encoding="utf-8"):
            if 'DEBUG <- {"type":"state"' not in line:
                continue
            payload = json.loads(line.split("<- ", 1)[1])["payload"]
            sig = state_signature(payload)
            if sig == last:
                continue
            last = sig
            history.update(payload)
            tracker.observe(parse_state(payload, me), history.events)
    return tracker


def main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Build opponent profiles from bot.client -v logs")
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--me", required=True, help="our player id in those logs")
    parser.add_argument("--out", default="results/opponents.json")
    args = parser.parse_args(argv)
    tracker = tracker_from_logs(args.logs, args.me)
    print(tracker.report())
    tracker.save(args.out)
    print(f"saved {len(tracker.stats)} profiles to {args.out}")


if __name__ == "__main__":
    main()


# ---- profile features for the network (features/encoding.py, ENCODING_VERSION 2) -------------------------------
FEATURE_NAMES = ("vpip", "pfr", "agg", "fold_to_bet", "raise_size", "shove_rate")
ARCHETYPE_NAMES = tuple(ARCHETYPES)
PROFILE_SIZE = len(ARCHETYPE_NAMES) + len(FEATURE_NAMES) + 1
_RAISE_SIZE_MAX = math.log1p(25.0)


def profile_vector(stats: Optional[OpponentStats]) -> list[float]:
    """What the network sees about one opponent: archetype probabilities, the six stats (each scaled to ~[0, 1];
    a stat without enough data yet is filled with the archetype-weighted expectation), and the confidence
    hands / (hands + EVIDENCE_HANDS). An unknown opponent gives the prior."""
    stats = stats or OpponentStats()
    probs = classify(stats)
    feats = stats.features()
    out = [probs[k] for k in ARCHETYPE_NAMES]
    for name in FEATURE_NAMES:
        v = feats[name]
        if v is None:
            v = sum(probs[k] * ARCHETYPES[k][name] for k in ARCHETYPE_NAMES)
        out.append(min(v / _RAISE_SIZE_MAX, 1.0) if name == "raise_size" else min(max(v, 0.0), 1.0))
    out.append(stats.hands / (stats.hands + EVIDENCE_HANDS))
    return out


NEUTRAL_PROFILE = profile_vector(None)


def scaled(stats: OpponentStats, hands_seen: float) -> OpponentStats:
    """The same rates as `stats`, as if we had only watched `hands_seen` hands (training: partial knowledge)."""
    out = OpponentStats()
    if stats.hands > 0 and hands_seen > 0:
        out.add(stats, min(hands_seen, stats.hands) / stats.hands)
    return out
