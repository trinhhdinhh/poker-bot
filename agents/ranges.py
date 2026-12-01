"""What hands a bettor can hold, given how they played this hand -- for the live bot's big call/fold decisions.

The fixed bust-guard bar (bot/policy.py NEEDED_EQUITY) asks "is our hand strong enough in general?". This asks
"against the hands THIS opponent bets like this with, does calling win more than it costs?":

1. Candidate hands: a random sample of the bettor's possible hole cards (none of our cards / the board).
2. Weight each candidate by how likely the opponent's copy bot (agents/rules.py PRESETS, one per archetype in
   agents/profiles.py) would have made each of the bettor's actions this hand with it -- preflop on the Chen
   score, postflop on the equity that bot computes. The archetype probabilities from the live profile mix the
   copies, so a 70% shover / 30% aggressor bettor gets a 70/30 blend of their ranges.
3. Our equity = Monte Carlo against a hand drawn from that weighted range (+ random hands for other live players).

`range_equity(obs, events, bettor, profile)` is the entry point. ~0.1-0.3 s per decision (server limit 5 s).
"""
from __future__ import annotations

import random
from typing import Mapping, Sequence

from agents.rules import PRESETS, Style
from agents.strength import chen_score, equity
from bot.adapter import Card, Observation
from engine.cards import FULL_DECK
from engine.evaluator import evaluate
from features.encoding import replay_contributions

# The copy bot whose play stands in for each archetype. Stations almost never raise, so a station that does
# raise is treated like a rock (strong hands only).
STYLE_FOR: dict[str, str] = {"shover": "shover", "aggressor": "aggressor", "passive": "tag",
                             "station": "rock", "rock": "rock"}
FLOOR = 0.05            # real bots are not their copies: an "impossible" action still keeps a little weight
BOARD_SIZE = {"FLOP": 3, "TURN": 4, "RIVER": 5}


def _likelihood(style: Style, kind: str, street: str, facing: bool, chen: float, eq: float, pot_odds: float,
                to_call_bb: float) -> float:
    """P(the copy bot takes `kind` with this hand), from the decision rules in agents/rules.py RuleAgent."""
    if street == "PREFLOP":
        if kind == "raise":
            return 1.0 if chen >= (style.reraise_chen if facing else style.raise_chen) else FLOOR
        if kind == "call" and facing:
            return 1.0 if chen >= style.call_chen + to_call_bb / 5 else FLOOR
        if kind == "call":  # a limp
            return 1.0 if chen >= style.open_chen else FLOOR
        return 1.0
    if kind == "raise":
        if facing:
            return 1.0 if eq >= style.value_equity + 0.15 else FLOOR
        return 1.0 if eq >= style.value_equity else max(style.bluff, FLOOR)
    if kind == "call":
        return 1.0 if eq >= pot_odds + style.call_margin else FLOOR
    if kind == "check":  # checking means it did not value bet (it may have bluffed, so it is soft)
        return (1.0 - style.bluff) if eq < style.value_equity else max(FLOOR, 0.2)
    return 1.0


def bettor_range(obs: Observation, events: Sequence[dict], bettor: str, profile: Mapping[str, float],
                 rng: random.Random, candidates: int = 200, samples: int = 24) -> tuple[list, list[float]]:
    """(candidate hole-card pairs, weights) for `bettor`, from their actions this hand."""
    dead = set(obs.hole_cards) | set(obs.board)
    deck = [c for c in FULL_DECK if c not in dead]
    combos = [(deck[i], deck[j]) for i in range(len(deck)) for j in range(i + 1, len(deck))]
    hands = rng.sample(combos, min(candidates, len(combos)))

    # Replay the hand: for each of the bettor's actions, the street, whether they faced a bet, pot odds, and how
    # many opponents they had.
    _, pots_before = replay_contributions(obs, events)
    folded: set[str] = set()
    n_players = len(obs.dealt_in)
    raised_on: dict[str, bool] = {}
    street_bet: dict[str, int] = {}   # chips each player has in on the current street (for to_call)
    cur_street, cur_bet = None, 0
    spots = []
    for e, pot in zip(events, pots_before):
        street, kind, who = e.get("street"), e.get("type"), e.get("player")
        if street != cur_street:
            cur_street, street_bet = street, {}
            cur_bet = obs.big_blind if street == "PREFLOP" else 0
            if street == "PREFLOP":
                street_bet = {obs.small_blind_player: obs.small_blind, obs.big_blind_player: obs.big_blind}
        to_call = max(cur_bet - street_bet.get(who, 0), 0)
        if who == bettor and kind in ("raise", "call", "check"):
            facing = raised_on.get(street, False) if street == "PREFLOP" else to_call > 0
            spots.append((kind, street, facing, to_call / max(pot + to_call, 1), to_call / max(obs.big_blind, 1),
                          max(1, min(n_players - len(folded) - 1, 4))))
        paid = int(e.get("amount") or 0)
        street_bet[who] = street_bet.get(who, 0) + paid
        if kind == "raise":
            raised_on[street] = True
            cur_bet = max(cur_bet, int(e.get("target", street_bet[who])))
        if kind == "fold":
            folded.add(who)

    styles = {k: PRESETS[STYLE_FOR[k]] for k in profile if k in STYLE_FOR}
    eq_cache: dict[tuple, float] = {}
    weights = []
    for h in hands:
        chen = chen_score(h)
        w = 0.0
        for arche, style in styles.items():
            lik = 1.0
            for kind, street, facing, odds, call_bb, n_opp in spots:
                eq = 0.0
                if street != "PREFLOP":
                    key = (h, street, n_opp)
                    if key not in eq_cache:
                        eq_cache[key] = equity(h, obs.board[:BOARD_SIZE[street]], n_opp, samples, rng)
                    eq = eq_cache[key]
                lik *= _likelihood(style, kind, street, facing, chen, eq, odds, call_bb)
            w += profile[arche] * lik
        weights.append(w)
    return hands, weights


def range_equity(obs: Observation, events: Sequence[dict], bettor: str, profile: Mapping[str, float],
                 samples: int = 400, seed: int = 0) -> float:
    """Our share of the pot against `bettor`'s weighted range plus random hands for the other live opponents."""
    rng = random.Random(seed)
    hands, weights = bettor_range(obs, events, bettor, profile, rng)
    if sum(weights) <= 0:
        weights = [1.0] * len(hands)
    others = max(0, min(len(obs.active_opponents) - 1, 3))
    hole, board = list(obs.hole_cards), list(obs.board)
    known = set(hole) | set(board)
    deck = [c for c in FULL_DECK if c not in known]
    need_board = 5 - len(board)
    total = 0.0
    for h in rng.choices(hands, weights, k=samples):
        rest = [c for c in deck if c not in h]
        draw = rng.sample(rest, need_board + 2 * others)
        full = board + draw[:need_board]
        mine = evaluate(hole + full)
        opp = [evaluate(list(h) + full)] + [evaluate(draw[need_board + 2 * k:need_board + 2 * k + 2] + full)
                                            for k in range(others)]
        best = max(opp)
        if mine > best:
            total += 1.0
        elif mine == best:
            total += 1.0 / (1 + sum(s == best for s in opp))
    return total / samples
