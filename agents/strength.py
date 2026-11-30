"""Hand-strength helpers for the rule-based bots (not used by the network's features).

- `chen_score(hole)`: Bill Chen's quick preflop score, -1 (72o) .. 20 (AA). Rough but instant.
- `equity(hole, board, n_opponents, samples, rng)`: Monte Carlo share of the pot against that many
  random hands, with the rest of the board dealt at random. Uses engine/evaluator.py, so it ranks
  hands exactly like the server.
"""
from __future__ import annotations

import math
import random
from typing import Sequence

from bot.adapter import Card
from engine.cards import FULL_DECK
from engine.evaluator import evaluate

_HIGH_CARD_POINTS = {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}


def chen_score(hole: Sequence[Card]) -> float:
    a, b = sorted(hole, key=lambda c: c.rank, reverse=True)
    score = _HIGH_CARD_POINTS.get(a.rank, a.rank / 2)
    if a.rank == b.rank:
        return max(score * 2, 5.0)
    if a.suit == b.suit:
        score += 2
    gap = a.rank - b.rank - 1
    score -= (0, 1, 2, 4)[gap] if gap < 4 else 5
    if gap <= 1 and a.rank < 12:
        score += 1  # small connectors / one-gappers can make straights both ways
    return float(math.ceil(score))


def equity(hole: Sequence[Card], board: Sequence[Card], n_opponents: int, samples: int,
           rng: random.Random) -> float:
    """Expected share of the pot (wins + split shares) / samples. 1.0 when there are no opponents."""
    if n_opponents <= 0:
        return 1.0
    known = set(hole) | set(board)
    deck = [c for c in FULL_DECK if c not in known]
    need_board = 5 - len(board)
    need = need_board + 2 * n_opponents
    hole, board = list(hole), list(board)
    total = 0.0
    for _ in range(samples):
        draw = rng.sample(deck, need)
        full_board = board + draw[:need_board]
        mine = evaluate(hole + full_board)
        best_other, ties = None, 0
        for k in range(n_opponents):
            s = evaluate(draw[need_board + 2 * k:need_board + 2 * k + 2] + full_board)
            if best_other is None or s > best_other:
                best_other, ties = s, (1 if s == mine else 0)
            elif s == best_other and s == mine:
                ties += 1
        if mine > best_other:
            total += 1.0
        elif mine == best_other:
            total += 1.0 / (ties + 1)
    return total / samples
