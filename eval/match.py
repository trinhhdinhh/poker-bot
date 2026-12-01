"""Offline matches between bots (DMC model vs rule-based, always-call, random, older checkpoints);
report win rate in mbb/hand with a 95% confidence interval, rotating seats.

Any `bot.policy.Policy` can play. Decisions go through `bot.action_map.to_server_action` exactly as on
the live server, so a bot that plays cleanly here sends only legal moves there too.

Run: python -m eval.match tag lag rock station random [--hands 5000] [--seed 0]
"""
from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from typing import Sequence

from bot.action_map import to_server_action
from bot.policy import Policy
from engine.holdem import HoldemHand


def play_hand(players: Sequence[Policy], button: int, rng: random.Random, hand_number: int = 1,
              allin_ev: bool = False, stacks=None, player_ids=None) -> list[float]:
    """One hand, players[seat] acting for each seat. Returns chips won/lost per seat.
    allin_ev=True scores a hand that ended with cards still to come by expected pot share (see `allin_adjusted`)."""
    hand = HoldemHand(len(players), button, rng, hand_number=hand_number, player_ids=player_ids,
                      **({"stack": stacks} if stacks else {}))
    while not hand.is_over:
        seat = hand.current_seat
        obs = hand.observation(seat)
        kind, target = players[seat].act(obs, list(hand.events))
        move = to_server_action(obs, kind, target)
        hand.act_or_call(move["action"], move.get("amount", 0))
    for seat, p in enumerate(players):  # let profiling policies see how the hand ended
        observe = getattr(p, "observe", None)
        if observe is not None:
            observe(hand.observation(seat), list(hand.events))
    return allin_adjusted(hand) if allin_ev else hand.results()


def allin_adjusted(hand: HoldemHand, samples: int = 300) -> list[float]:
    """Expected results over the board cards still to come when the betting ended (exact on the turn, sampled
    earlier), instead of the one board that was dealt. Same expectation, far less luck: for evaluation only."""
    k = hand.runout_from
    if k is None or k >= 5 or sum(not f for f in hand.folded) < 2:
        return [float(r) for r in hand.results()]
    from engine.cards import FULL_DECK
    known = set(hand.board[:k]) | {c for cards in hand.hole_cards for c in cards}
    deck = [c for c in FULL_DECK if c not in known]
    if 5 - k == 1:
        runouts = [[c] for c in deck]
    else:
        rng = random.Random(hash(tuple(hand.board)))
        runouts = [rng.sample(deck, 5 - k) for _ in range(samples)]
    dealt, totals = hand.board, [0.0] * hand.n
    try:
        for rest in runouts:
            hand.board = dealt[:k] + rest
            for s, r in enumerate(hand.results()):
                totals[s] += r
    finally:
        hand.board = dealt
    return [t / len(runouts) for t in totals]


@dataclass
class Score:
    hands: int = 0
    total_bb: float = 0.0
    total_sq: float = 0.0

    def add(self, bb: float) -> None:
        self.hands += 1
        self.total_bb += bb
        self.total_sq += bb * bb

    @property
    def mbb_per_hand(self) -> float:
        return 1000 * self.total_bb / self.hands if self.hands else 0.0

    @property
    def ci95(self) -> float:
        """Half-width of the 95% confidence interval, in mbb/hand."""
        if self.hands < 2:
            return math.inf
        mean = self.total_bb / self.hands
        var = (self.total_sq - self.hands * mean * mean) / (self.hands - 1)
        return 1000 * 1.96 * math.sqrt(max(var, 0.0) / self.hands)


def play_match(players: dict[str, Policy], hands: int, seed: int = 0, big_blind: int = 20) -> dict[str, Score]:
    """`hands` hands with every named player at the table. Seats are reshuffled every hand and the button
    rotates, so nobody keeps a positional edge."""
    rng = random.Random(seed)
    names = list(players)
    scores = {name: Score() for name in names}
    for h in range(hands):
        order = names[:]
        rng.shuffle(order)
        results = play_hand([players[n] for n in order], h % len(order), rng, hand_number=h + 1)
        for name, chips in zip(order, results):
            scores[name].add(chips / big_blind)
    return scores


def report(scores: dict[str, Score]) -> str:
    lines = [f"{'bot':<12}{'mbb/hand':>10}{'± 95%':>10}{'hands':>8}"]
    for name, s in sorted(scores.items(), key=lambda kv: -kv[1].mbb_per_hand):
        lines.append(f"{name:<12}{s.mbb_per_hand:>10.0f}{s.ci95:>10.0f}{s.hands:>8}")
    return "\n".join(lines)


def main(argv=None) -> None:
    from agents.rules import AGENT_NAMES, make_agent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bots", nargs="+", help=f"bot names, from {AGENT_NAMES} (repeat a name for copies)")
    parser.add_argument("--hands", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if len(args.bots) < 2:
        parser.error("need at least 2 bots")
    players, counts = {}, {}
    for i, name in enumerate(args.bots):
        counts[name] = counts.get(name, 0) + 1
        label = name if args.bots.count(name) == 1 else f"{name}#{counts[name]}"
        players[label] = make_agent(name, seed=args.seed * 100 + i)
    start = time.perf_counter()
    scores = play_match(players, args.hands, args.seed)
    print(report(scores))
    print(f"{args.hands} hands in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()


# ---- paired ("duplicate") evaluation ---------------------------------------------------------------------
# Card luck dominates poker results, so comparing two bots on different cards needs huge samples. Instead each
# deal (a fixed deck) is played once per seat with the candidate in that seat, and the same with a baseline bot
# (e.g. tag), against identically seeded opponents. Per deal, candidate minus baseline cancels most of the luck.

# + our bot = a 6-handed table like the 2026-11-30 practice round (copies of the real class bots + a starter bot)
EVAL_OPPONENTS = ("shover", "overbettor", "aggressor", "aggressor", "station")


def deal_stacks(deal: int, n: int) -> tuple[int, ...]:
    """Uneven mid-match stacks for a deal (fixed per deal), drawn like training's PoolConfig."""
    r = random.Random(deal * 7 + 1)
    return tuple(min(6000, max(41, int(1000 * r.lognormvariate(0, 0.6)))) for _ in range(n))


def play_deal(policy: Policy, deal: int, opponents: Sequence[str] = EVAL_OPPONENTS, samples: int = 100,
              uneven: bool = False) -> list[float]:
    """Play deal `deal` (fixed deck and button) once with `policy` in each seat; returns its result per seat in BB.
    Opponents are rebuilt with seeds that depend only on (deal, seat, opponent), so every bot meets the same ones."""
    from agents.rules import make_agent
    n = len(opponents) + 1
    out = []
    for seat in range(n):
        players: list[Policy] = []
        others = iter(enumerate(opponents))
        for s in range(n):
            if s == seat:
                players.append(policy)
            else:
                j, name = next(others)
                players.append(make_agent(name, seed=(deal * 101 + seat) * 11 + j, samples=samples))
        ids = tuple("me" if s == seat else f"{opponents[j]}{j}" for s, j in
                    zip(range(n), [None if s == seat else (s if s < seat else s - 1) for s in range(n)]))
        results = play_hand(players, deal % n, random.Random(deal), hand_number=deal, allin_ev=True,
                            stacks=deal_stacks(deal, n) if uneven else None, player_ids=ids)
        out.append(results[seat] / 20)  # big blind = 20
    return out


@dataclass
class PairedScore:
    diff_mbb: float      # candidate minus baseline, mbb/hand
    ci95: float          # half-width of the 95% CI of diff_mbb
    candidate_mbb: float
    baseline_mbb: float
    deals: int

    @property
    def lower_bound(self) -> float:
        return self.diff_mbb - self.ci95


def paired_score(candidate: Sequence[Sequence[float]], baseline: Sequence[Sequence[float]]) -> PairedScore:
    """Per-deal lists of per-seat results (BB) for both bots, same deals in the same order."""
    diffs = [sum(c) / len(c) - sum(b) / len(b) for c, b in zip(candidate, baseline)]
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else math.inf
    cand = sum(sum(c) / len(c) for c in candidate) / n
    base = sum(sum(b) / len(b) for b in baseline) / n
    return PairedScore(1000 * mean, 1000 * 1.96 * math.sqrt(var / n), 1000 * cand, 1000 * base, n)
