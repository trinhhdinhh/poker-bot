"""Deep Monte Carlo (DMC) self-play, in the style of DouZero.

Each episode is ONE hand (the server gives every player a fresh stack each hand, so hands are independent).
1. `Actor.collect` plays hands in engine/ with an epsilon-greedy policy over Q(state, action), recording
   (state features, action features) for every decision of the *learner* seats.
2. When the hand ends, each decision is labelled with that seat's Monte Carlo return:
   chips won minus chips put in, in big blinds.
3. `Learner` fits Q(state, action) to those returns with mean-squared error.

Opponents (`PoolConfig`): every seat of every hand is drawn independently -- the current network (a learner
seat, recorded), an older checkpoint (frozen, not recorded), or a rule bot from agents/ (calling stations
weighted up, since the class starter bot and the server's demo bots are pure check/call). At least one
seat per hand is a learner. Tables are 6-handed like the class tournament, with some 3-5 handed hands mixed in.

Speed: one forward pass costs about the same for 5 rows as for 100, so the actor runs many tables at once
and scores all their pending decisions in one batch per model.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch import nn

from agents.rules import make_agent
from bot.action_map import to_server_action
from engine.holdem import BIG_BLIND, HoldemHand
from features.actions import MenuChoice, encode_action, legal_menu
from agents.profiles import OpponentStats, hand_stats, profile_vector, scaled
from features.encoding import encode_state
from training.model import INPUT_SIZE, QNetwork, build_inputs

LEARNER, OLD, RULE = "learner", "old", "rule"


@dataclass
class PoolConfig:
    p_self: float = 0.4        # seat is the current network (learns)
    p_rule: float = 0.4        # seat is a rule bot
    p_old: float = 0.2         # seat is an older checkpoint (falls back to p_self while none exist)
    # Weighted toward copies of the real class bots seen in the 2026-11-30 practice round (agents/rules.py).
    rule_weights: dict = field(default_factory=lambda: {"aggressor": 3, "shover": 2, "overbettor": 1.5,
                                                        "station": 1, "tag": 1, "lag": 0.5, "rock": 0.5,
                                                        "maniac": 0.5, "random": 0.5})
    table_size: int = 6        # class tournament: 6 players per table
    small_table_frac: float = 0.35  # share of hands played 2..table_size-1 handed (players bust out)
    # Chips carry over between hands on the server (rule change 2026-11-21), so stacks vary during a match.
    equal_stack_frac: float = 0.3  # share of hands where everyone has the starting 1000 (start of a match)
    stack_sigma: float = 0.6       # otherwise each stack = 1000 * lognormal(0, sigma) ...
    min_stack: int = 41            # ... clipped to [min_stack, max_stack]. >2 BB: see engine's short-blind gap
    max_stack: int = 6000
    # Reward. "chips": chips won in big blinds (what a single hand pays). "bust": chips, minus bust_penalty_bb
    # when the seat busts (elimination is permanent). "log": log_scale * ln((end + floor) /
    # (start + floor)) of our stack -- losing half costs more than winning half gains and busting is a disaster,
    # which is what a match with eliminations rewards (Kelly-style). floor keeps a bust finite.
    reward: str = "chips"
    log_floor: int = 100
    log_scale: float = 10.0
    bust_penalty_bb: float = 50.0
    unknown_frac: float = 0.2  # share of opponents the network knows nothing about (profile = prior)
    max_seen: int = 200        # otherwise it has "watched" them for 5..max_seen hands  # reward "bust": chips won in BB, minus this when the seat ends the hand at 0 chips
    rule_samples: int = 50     # Monte Carlo samples for rule bots' equity (speed vs. accuracy)


@dataclass
class Seat:
    kind: str                  # learner | old | rule
    agent: object = None       # the rule bot (rule seats)
    model_index: int = 0       # 0 = current network, 1.. = older checkpoints
    name: str = ""


@dataclass
class _Table:
    hand: HoldemHand
    seats: list[Seat]
    records: dict = field(default_factory=dict)  # seat -> list of input rows (the chosen (state, action))
    ids: tuple = ()                               # player id per seat
    profiles: dict = field(default_factory=dict)  # player id -> profile_vector, as the other seats know it


@dataclass
class _Pending:
    table: _Table
    seat: int
    menu: list[MenuChoice]
    rows: np.ndarray           # [len(menu), INPUT_SIZE]


@dataclass
class CollectStats:
    hands: int = 0
    decisions: int = 0
    learner_seats: int = 0
    learner_bb: float = 0.0    # summed results of learner seats, in big blinds
    seconds: float = 0.0
    by_opponent: dict = field(default_factory=dict)  # rule bot name -> [hands present, learner bb in those hands]
    min_return: float = 0.0

    def merge(self, other: "CollectStats") -> None:
        self.hands += other.hands
        self.decisions += other.decisions
        self.learner_seats += other.learner_seats
        self.learner_bb += other.learner_bb
        self.seconds += other.seconds  # core-seconds when merging parallel chunks
        for name, (n, bb) in other.by_opponent.items():
            entry = self.by_opponent.setdefault(name, [0, 0.0])
            entry[0] += n
            entry[1] += bb

    @property
    def learner_mbb_per_hand(self) -> float:
        return 1000 * self.learner_bb / self.learner_seats if self.learner_seats else 0.0


class Actor:
    def __init__(self, config: Optional[PoolConfig] = None, n_tables: int = 128, seed: int = 0,
                 device: str = "cpu"):
        self.config = config or PoolConfig()
        self.n_tables = n_tables
        self.device = device
        self.rng = random.Random(seed)
        names = list(self.config.rule_weights)
        # One instance per rule bot is enough: they keep no per-hand state, only their own RNG.
        self.rule_agents = {n: make_agent(n, seed=seed * 1000 + i, samples=self.config.rule_samples)
                            for i, n in enumerate(names)}
        self._rule_names, self._rule_w = names, [self.config.rule_weights[n] for n in names]
        # What each kind of player (rule bot name, "learner", "old") really does, measured from every hand played.
        # Each table shows the network a partial view of it (as if it had watched each opponent for 0-200 hands).
        self.type_stats: dict[str, OpponentStats] = {}

    # ---- table setup --------------------------------------------------------------------------------
    def _draw_seat(self, n_old: int) -> Seat:
        c, r = self.config, self.rng.random()
        if r < c.p_rule:
            name = self.rng.choices(self._rule_names, self._rule_w)[0]
            return Seat(RULE, self.rule_agents[name], name=name)
        if r < c.p_rule + c.p_old and n_old:
            return Seat(OLD, model_index=1 + self.rng.randrange(n_old), name="old")
        return Seat(LEARNER, name="learner")

    def _new_table(self, n_old: int) -> _Table:
        c = self.config
        n = c.table_size
        if c.table_size > 2 and self.rng.random() < c.small_table_frac:
            n = self.rng.randint(2, c.table_size - 1)
        seats = [self._draw_seat(n_old) for _ in range(n)]
        if not any(s.kind == LEARNER for s in seats):
            seats[self.rng.randrange(n)] = Seat(LEARNER, name="learner")
        if self.rng.random() < c.equal_stack_frac:
            stacks = (1000,) * n
        else:
            stacks = tuple(min(c.max_stack, max(c.min_stack, int(1000 * self.rng.lognormvariate(0, c.stack_sigma))))
                           for _ in range(n))
        ids = tuple(f"s{i}" for i in range(n))
        hand = HoldemHand(n, self.rng.randrange(n), self.rng, stack=stacks, player_ids=ids)
        profiles = {}
        for pid, spec in zip(ids, seats):
            seen = 0 if self.rng.random() < self.config.unknown_frac else self.rng.randint(5, self.config.max_seen)
            profiles[pid] = profile_vector(scaled(self.type_stats.get(spec.name, OpponentStats()), seen))
        return _Table(hand, seats, ids=ids, profiles=profiles)

    # ---- playing ------------------------------------------------------------------------------------
    def _advance(self, t: _Table) -> Optional[_Pending]:
        """Play rule bots and forced moves until a network must decide, or the hand ends (None)."""
        hand = t.hand
        while not hand.is_over:
            seat = hand.current_seat
            spec = t.seats[seat]
            obs = hand.observation(seat)
            if spec.kind == RULE:
                kind, target = spec.agent.act(obs, hand.events)
                move = to_server_action(obs, kind, target)
                hand.act_or_call(move["action"], move.get("amount", 0))
                continue
            menu = legal_menu(obs)
            if len(menu) == 1:  # nothing to decide (e.g. only a check is possible): not worth a sample
                _apply(hand, menu[0])
                continue
            state = encode_state(obs, hand.events, t.profiles)
            rows = build_inputs(state, np.stack([encode_action(c, obs) for c in menu]))
            return _Pending(t, seat, menu, rows)
        return None

    def _finish(self, t: _Table, xs: list, ys: list, stats: CollectStats) -> None:
        results = t.hand.results()
        for pid, inc in hand_stats(t.hand.observation(0), t.hand.events).items():
            name = t.seats[t.ids.index(pid)].name
            total = self.type_stats.setdefault(name, OpponentStats())
            total.add(inc)
            if total.hands > 4000:  # keep it recent (the learner's own style drifts)
                self.type_stats[name] = scaled(total, 3000)
        stats.hands += 1
        rule_names = {s.name for s in t.seats if s.kind == RULE}
        for seat, spec in enumerate(t.seats):
            if spec.kind != LEARNER:
                continue
            ret = results[seat] / BIG_BLIND
            stats.learner_seats += 1
            target = ret
            if self.config.reward == "bust" and t.hand.starting_stacks[seat] + results[seat] == 0:
                target = ret - self.config.bust_penalty_bb
            elif self.config.reward == "log":
                start, f = t.hand.starting_stacks[seat], self.config.log_floor
                target = self.config.log_scale * math.log((start + results[seat] + f) / (start + f))
            stats.min_return = min(stats.min_return, ret)
            stats.learner_bb += ret
            for name in rule_names:
                entry = stats.by_opponent.setdefault(name, [0, 0.0])
                entry[0] += 1
                entry[1] += ret
            rows = t.records.get(seat)
            if rows:
                xs.append(np.stack(rows))
                ys.append(np.full(len(rows), target, dtype=np.float32))

    @torch.inference_mode()
    def collect(self, models: list[QNetwork], n_hands: int, epsilon: float) -> tuple[np.ndarray, np.ndarray, CollectStats]:
        """Play `n_hands` hands. models[0] is the current network (learner seats); models[1:] are older
        checkpoints. Returns inputs X [N, INPUT_SIZE], Monte Carlo returns y [N] (big blinds), and stats."""
        start = time.perf_counter()
        for m in models:
            m.eval()
        n_old = len(models) - 1
        stats, xs, ys = CollectStats(), [], []
        tables = [self._new_table(n_old) for _ in range(min(self.n_tables, n_hands))]
        started = len(tables)
        while tables:
            pending: list[_Pending] = []
            alive: list[_Table] = []
            for t in tables:
                while True:
                    p = self._advance(t)
                    if p is not None:
                        pending.append(p)
                        alive.append(t)
                        break
                    self._finish(t, xs, ys, stats)
                    if started >= n_hands:
                        break
                    t = self._new_table(n_old)
                    started += 1
            tables = alive
            if not pending:
                continue
            # Score every pending decision, one batch per model.
            by_model: dict[int, list[_Pending]] = {}
            for p in pending:
                by_model.setdefault(p.table.seats[p.seat].model_index, []).append(p)
            for index, group in by_model.items():
                rows = torch.from_numpy(np.concatenate([p.rows for p in group])).to(self.device)
                q = models[index](rows).float().cpu().numpy()
                offset = 0
                for p in group:
                    k = len(p.menu)
                    learner = p.table.seats[p.seat].kind == LEARNER
                    if learner and self.rng.random() < epsilon:
                        choice = self.rng.randrange(k)
                    else:
                        choice = int(q[offset:offset + k].argmax())
                    offset += k
                    if learner:
                        p.table.records.setdefault(p.seat, []).append(p.rows[choice])
                        stats.decisions += 1
                    _apply(p.table.hand, p.menu[choice])
        stats.seconds = time.perf_counter() - start
        if xs:
            return np.concatenate(xs), np.concatenate(ys), stats
        return np.zeros((0, INPUT_SIZE), np.float32), np.zeros(0, np.float32), stats


def _apply(hand: HoldemHand, choice: MenuChoice) -> None:
    """Play a menu choice in the engine (menu targets are always legal, see tests/test_features.py)."""
    hand.act_or_call(choice.kind, choice.target or 0)


class ReplayBuffer:
    """The most recent `capacity` (input, return) samples. DMC is on-policy-ish: keep it a few iterations deep.
    Inputs are stored as float16 (one-hots and small scaled numbers: no meaningful precision lost)."""

    def __init__(self, capacity: int, seed: int = 0):
        self.x = np.zeros((capacity, INPUT_SIZE), np.float16)
        self.y = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        for i in range(0, len(x), self.capacity):  # handles batches bigger than the buffer
            xb, yb = x[i:i + self.capacity], y[i:i + self.capacity]
            n = len(xb)
            idx = (self.pos + np.arange(n)) % self.capacity
            self.x[idx], self.y[idx] = xb, yb
            self.pos = (self.pos + n) % self.capacity
            self.size = min(self.size + n, self.capacity)

    def sample(self, batch: int) -> tuple[np.ndarray, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=batch)
        return self.x[idx], self.y[idx]


class Learner:
    """Fits Q(state, action) to Monte Carlo returns with MSE (Adam, gradient clipping)."""

    def __init__(self, model: QNetwork, lr: float = 3e-4, batch_size: int = 1024, device: str = "cpu",
                 max_grad_norm: float = 10.0):
        self.model, self.batch_size, self.device, self.max_grad_norm = model, batch_size, device, max_grad_norm
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.steps = 0

    def train(self, buffer: ReplayBuffer, updates: int) -> float:
        """`updates` minibatch steps sampled from the buffer; returns the mean loss."""
        if buffer.size == 0 or updates <= 0:
            return float("nan")
        self.model.train()
        total = 0.0
        for _ in range(updates):
            xb, yb = buffer.sample(self.batch_size)
            x = torch.from_numpy(xb).to(self.device).float()
            y = torch.from_numpy(yb).to(self.device)
            loss = self.loss_fn(self.model(x), y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            total += loss.item()
            self.steps += 1
        self.model.eval()
        return total / updates
