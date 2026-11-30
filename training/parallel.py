"""Parallel self-play and evaluation: a pool of worker processes, each running its own `Actor`.

Measured on an Ultra 9 275HX: 1 process ~900 hands/s, 16 ~9,300, 22 ~9,900 (laptop clocks drop and E-cores
are slower, so ~18 workers is the sweet spot). The learner (GPU) runs in the main process meanwhile.

Weights reach the workers through shared memory: the pool holds CPU copies of the current network and the
older snapshots (`share_memory()`), workers receive them once at start, and the main process overwrites them
in place between iterations (the workers are idle then, so they never see half-written weights).
Samples come back as float16 to halve the inter-process traffic.

`n_workers=0` runs every task inline in this process (tests, debugging) with the same API.
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from training.dmc import Actor, CollectStats, PoolConfig
from training.model import QNetwork


def _run_task(actor: Actor, models: list[QNetwork], task: tuple):
    kind = task[0]
    if kind == "collect":
        _, n_old, hands, eps = task
        x, y, stats = actor.collect(models[:1 + n_old], hands, eps)
        return x.astype(np.float16), y, stats
    if kind == "eval":  # play fixed deals with the current network ("model") or a rule bot (e.g. "tag")
        from agents.rules import make_agent
        from eval.match import play_deal
        from training.model import QPolicy
        _, who, deals = task
        policy = QPolicy(models[0]) if who == "model" else make_agent(who, seed=7, samples=100)
        return [play_deal(policy, d) for d in deals]
    raise ValueError(kind)


def _worker(wid: int, seed: int, config: PoolConfig, n_tables: int, models: list[QNetwork], tasks, results):
    torch.set_num_threads(1)  # one core per worker
    actor = Actor(config, n_tables=n_tables, seed=seed * 1000 + wid)
    while True:
        item = tasks.get()
        if item is None:
            return
        tag, task = item
        try:
            results.put((tag, _run_task(actor, models, task), None))
        except Exception as exc:  # report, don't hang the main process
            results.put((tag, None, f"worker {wid}: {type(exc).__name__}: {exc}"))


class WorkerPool:
    def __init__(self, n_workers: int, config: PoolConfig, hidden: Sequence[int], max_old: int,
                 n_tables: int = 64, seed: int = 0):
        self.n_workers, self.max_old = n_workers, max_old
        self.models = [QNetwork(hidden).eval() for _ in range(1 + max_old)]
        for m in self.models:
            m.share_memory()
        self.n_old, self._snapshots = 0, 0
        if n_workers == 0:
            self._actor = Actor(config, n_tables=n_tables, seed=seed)
            self.procs = []
            return
        ctx = mp.get_context("spawn")
        self.tasks, self.results = ctx.Queue(), ctx.Queue()
        self.procs = [ctx.Process(target=_worker, args=(w, seed, config, n_tables, self.models, self.tasks,
                                                       self.results), daemon=True) for w in range(n_workers)]
        for p in self.procs:
            p.start()

    # ---- weights ----
    @torch.no_grad()
    def set_current(self, state_dict: dict) -> None:
        self.models[0].load_state_dict(state_dict)  # copies in place: the shared memory stays shared

    @torch.no_grad()
    def add_snapshot(self) -> None:
        """The current network joins the older-opponents pool (oldest replaced once max_old is reached)."""
        if self.max_old == 0:
            return
        slot = 1 + self._snapshots % self.max_old
        self.models[slot].load_state_dict(self.models[0].state_dict())
        self._snapshots += 1
        self.n_old = min(self._snapshots, self.max_old)

    # ---- running tasks ----
    def _map(self, tasks: list[tuple], during: Optional[Callable[[], object]] = None) -> tuple[list, object]:
        """Run tasks on the workers (in order of results), calling `during()` in this process meanwhile."""
        if self.n_workers == 0:
            extra = during() if during else None
            return [_run_task(self._actor, self.models, t) for t in tasks], extra
        for i, t in enumerate(tasks):
            self.tasks.put((i, t))
        extra = during() if during else None
        out = [None] * len(tasks)
        for _ in tasks:
            i, res, err = self.results.get()
            if err:
                raise RuntimeError(err)
            out[i] = res
        return out, extra

    def collect(self, hands: int, epsilon: float, chunk: int = 500,
                during: Optional[Callable[[], object]] = None):
        """Play `hands` hands split into chunks (more chunks than workers, so fast cores take more).
        Returns (x float16, y, merged stats, result of `during`)."""
        sizes = [chunk] * (hands // chunk) + ([hands % chunk] if hands % chunk else [])
        parts, extra = self._map([("collect", self.n_old, n, epsilon) for n in sizes], during)
        stats = CollectStats()
        for _, _, s in parts:
            stats.merge(s)
        x = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        return x, y, stats, extra

    def play_deals(self, who: str, deals: Sequence[int], chunk: int = 50) -> list[list[float]]:
        """Paired-evaluation results (eval.match.play_deal) for `who` = "model" or a rule bot name."""
        deals = list(deals)
        parts, _ = self._map([("eval", who, deals[i:i + chunk]) for i in range(0, len(deals), chunk)])
        return [r for part in parts for r in part]

    def close(self) -> None:
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
