"""Offline simulation of a whole server match (rules since 2026-11-21): chips carry over between hands, a player
at 0 chips is out, the match ends after `hands` hands or when one player is left; highest chip total wins.

Hand-by-hand evaluation (eval/match.py) scores chips per hand with fresh stacks, which hides the risk of busting.
This measures what the tournament actually rewards: final chips, win rate and bust rate over many matches.

Run: python -m eval.sim_match [--matches 300] [--workers 18]
"""
from __future__ import annotations

import argparse
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Sequence

from eval.match import play_hand

START = 1000


def simulate_match(us, opponents: Sequence, seed: int, hands: int = 100) -> dict:
    """`us` and `opponents` are Policies; seat 0 is us. Returns our final chips, rank (1 = winner), busted."""
    rng = random.Random(seed)
    players = [us, *opponents]
    ids = ("us", *(f"opp{i}" for i in range(len(opponents))))  # stable ids, so profiling works across hands
    chips = [START] * len(players)
    button = rng.randrange(len(players))
    for h in range(hands):
        alive = [i for i, c in enumerate(chips) if c > 0]
        if len(alive) < 2 or chips[0] == 0:
            break
        while chips[button % len(players)] == 0:
            button += 1
        b = alive.index(button % len(players))
        results = play_hand([players[i] for i in alive], b, rng, hand_number=h + 1,
                            stacks=tuple(chips[i] for i in alive), player_ids=tuple(ids[i] for i in alive))
        for i, r in zip(alive, results):
            chips[i] += int(r)
        button += 1
    rank = 1 + sum(c > chips[0] for c in chips[1:])
    return {"chips": chips[0], "rank": rank, "busted": chips[0] == 0, "won": rank == 1}


def _one(args):
    make_us, opp_names, seed = args
    import torch
    torch.set_num_threads(1)
    from agents.rules import make_agent
    us = make_us()
    opps = [make_agent(n, seed=seed * 10 + i, samples=100) for i, n in enumerate(opp_names)]
    return simulate_match(us, opps, seed)


def summarize(results: list[dict]) -> str:
    chips = [r["chips"] for r in results]
    return (f"avg chips {statistics.mean(chips):6.0f}  median {statistics.median(chips):5.0f}  "
            f"win {100 * sum(r['won'] for r in results) / len(results):4.0f}%  "
            f"bust {100 * sum(r['busted'] for r in results) / len(results):4.0f}%")


def run(make_us: Callable, opp_names: Sequence[str], matches: int, workers: int, seed0: int = 0) -> list[dict]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_one, [(make_us, tuple(opp_names), seed0 + i) for i in range(matches)], chunksize=4))
