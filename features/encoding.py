"""State encoding, SHARED by training and the live bot -- the translation layer between the game and the network.

`encode_state(obs, events)` turns an `Observation` (from engine/ during training, from bot/adapter.py
live) plus the hand's betting events (`HoldemHand.events` / `HandHistory.events`, same shape) into a
fixed-size float32 vector. Layout, in order (sizes in brackets):

- cards [104]: one-hot 52 for our hole cards, one-hot 52 for the board (no bucketing)
- card summary [17]: our best made-hand category (one-hot 9, all zero preflop), pocket pair, suited,
  high / low hole rank, board paired, most cards of one suit on the board, connectedness of the hole cards,
  whether a hole card plays in our best hand (we're not just "playing the board")
- street [4] one-hot
- table [MAX_PLAYERS + 6]: our position from the button (one-hot), position as a fraction, players dealt in,
  still in the hand, still able to act, players left to act after us this round (approx.), are we SB / BB
- money [9]: pot, to_call, our stack, our street bet, current bet, min raise (big blinds / 50), pot odds,
  stack-to-pot ratio (clipped), what we've put in this hand
- opponents [(MAX_PLAYERS-1) x (8 + 12)]: one slot per opponent in seat order after us (the next player to act
  first): present, folded, all-in, stack, street bet, put in this hand, raises this hand, last aggressor this street,
  then (version 2) that opponent's profile: agents.profiles.profile_vector (archetype probabilities, 6 stats,
  confidence). Version 1 = the same layout without the profile part.
- history [HISTORY_LEN x 14]: the last HISTORY_LEN events, most recent first: present, street one-hot,
  actor is us, actor's seat offset from us, type one-hot (fold/check/call/raise), chips paid in BB/50,
  chips paid as a fraction of the pot before the action, raise-to target as a fraction of that pot
- summary [6]: raises on each street (/4), events this hand (/20), are we the last aggressor

Any change to this file changes the input layout and invalidates trained models (bump ENCODING_VERSION).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from bot.adapter import STREETS, SUITS, Card, Observation
from engine.evaluator import evaluate
from agents.profiles import NEUTRAL_PROFILE, PROFILE_SIZE
from features.actions import STACK_SCALE_BB

ENCODING_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)  # 1 = without opponent profiles (models trained before 2026-12-01 still load)

MAX_PLAYERS = 10      # table size the layout supports (server allows 20; extra opponents are dropped)
HISTORY_LEN = 16      # betting events kept, most recent first
EVENT_TYPES = ("fold", "check", "call", "raise")

_CARDS, _CARD_SUMMARY, _STREET = 104, 17, 4
_TABLE, _MONEY, _OPP, _EVENT, _SUMMARY = MAX_PLAYERS + 6, 9, 8, 14, 6


def state_size(version: int = 2) -> int:
    opp = _OPP + (PROFILE_SIZE if version >= 2 else 0)
    return _CARDS + _CARD_SUMMARY + _STREET + _TABLE + _MONEY + (MAX_PLAYERS - 1) * opp + HISTORY_LEN * _EVENT + _SUMMARY


STATE_SIZE = state_size(ENCODING_VERSION)

_SUIT_INDEX = {s: i for i, s in enumerate(SUITS)}


def card_index(card: Card) -> int:
    """0..51: suit-major, rank 2 first."""
    return _SUIT_INDEX[card.suit] * 13 + (card.rank - 2)


def _money(x: float, bb: int) -> float:
    return x / bb / STACK_SCALE_BB


def replay_contributions(obs: Observation, events: Sequence[dict]) -> tuple[dict, list[int]]:
    """Chips each player has put in this hand (blinds + every event's `amount`), and the pot before each
    event. The server's `amount` is chips actually paid (raises carry the street total as `target`)."""
    put_in: dict[str, int] = {p.id: 0 for p in obs.players}
    if obs.small_blind_player in put_in:
        put_in[obs.small_blind_player] += obs.small_blind
    if obs.big_blind_player in put_in:
        put_in[obs.big_blind_player] += obs.big_blind
    pot = sum(put_in.values())
    pots_before = []
    for e in events:
        pots_before.append(pot)
        paid = int(e.get("amount") or 0)
        if e.get("player") in put_in:
            put_in[e["player"]] += paid
        pot += paid
    return put_in, pots_before


def _card_summary(hole: Sequence[Card], board: Sequence[Card]) -> list[float]:
    v = [0.0] * _CARD_SUMMARY
    if len(hole) == 2:
        cards = list(hole) + list(board)
        if len(cards) >= 5:
            score = evaluate(cards)
            v[score[0]] = 1.0
            # On the river, if the board alone is just as good, our hole cards don't play.
            v[16] = float(len(board) < 5 or evaluate(board) != score)
        a, b = hole
        v[9] = float(a.rank == b.rank)
        v[10] = float(a.suit == b.suit)
        v[11] = (max(a.rank, b.rank) - 2) / 12
        v[12] = (min(a.rank, b.rank) - 2) / 12
        gap = abs(a.rank - b.rank)
        v[15] = max(0.0, 1.0 - gap / 5) if gap else 0.0  # 1.0 = connectors, 0 = pair or 5+ apart
    if board:
        ranks = [c.rank for c in board]
        v[13] = float(len(set(ranks)) < len(ranks))
        v[14] = max(sum(c.suit == s for c in board) for s in SUITS) / 5
    return v


def encode_state(obs: Observation, events: Sequence[dict], profiles: Optional[Mapping[str, Sequence[float]]] = None,
                 version: int = ENCODING_VERSION) -> np.ndarray:
    """`profiles`: opponent id -> agents.profiles.profile_vector (version 2 only; unknown ids get the prior)."""
    size = state_size(version)
    opp_size = _OPP + (PROFILE_SIZE if version >= 2 else 0)
    v = np.zeros(size, dtype=np.float32)
    bb = max(obs.big_blind, 1)
    i = 0

    # ---- cards ----
    for c in obs.hole_cards:
        v[i + card_index(c)] = 1.0
    i += 52
    for c in obs.board:
        v[i + card_index(c)] = 1.0
    i += 52
    v[i:i + _CARD_SUMMARY] = _card_summary(obs.hole_cards, obs.board)
    i += _CARD_SUMMARY

    # ---- street ----
    if obs.phase in STREETS:
        v[i + STREETS.index(obs.phase)] = 1.0
    i += _STREET

    # ---- table ----
    dealt = list(obs.dealt_in)
    ids = [p.id for p in dealt]
    n = len(dealt)
    me = ids.index(obs.player_id) if obs.player_id in ids else None
    pos = obs.position
    if pos is not None and pos < MAX_PLAYERS:
        v[i + pos] = 1.0
    j = i + MAX_PLAYERS
    if pos is not None and n > 1:
        v[j] = pos / (n - 1)
    live = [p for p in dealt if not p.folded]
    can_act = [p for p in live if not p.all_in]
    v[j + 1] = n / MAX_PLAYERS
    v[j + 2] = len(live) / MAX_PLAYERS
    v[j + 3] = len(can_act) / MAX_PLAYERS
    if me is not None:  # opponents after us in seat order who can still act (they may get to respond)
        after = [dealt[(me + k) % n] for k in range(1, n)]
        v[j + 4] = sum(1 for p in after if not p.folded and not p.all_in) / MAX_PLAYERS
    v[j + 5] = float(obs.small_blind_player == obs.player_id) + 2.0 * float(obs.big_blind_player == obs.player_id)
    v[j + 5] /= 2.0
    i += _TABLE

    # ---- money ----
    put_in, pots_before = replay_contributions(obs, events)
    pot, to_call = obs.pot, obs.to_call
    v[i + 0] = _money(pot, bb)
    v[i + 1] = _money(to_call, bb)
    v[i + 2] = _money(obs.my_stack, bb)
    v[i + 3] = _money(obs.my_bet, bb)
    v[i + 4] = _money(obs.current_bet, bb)
    v[i + 5] = _money(obs.minimum_raise, bb)
    v[i + 6] = to_call / (pot + to_call) if pot + to_call else 0.0
    v[i + 7] = min(obs.my_stack / max(pot, 1), 20.0) / 20.0
    v[i + 8] = _money(put_in.get(obs.player_id, 0), bb)
    i += _MONEY

    # ---- per-player aggression, from the events ----
    raises_by: dict[str, int] = {}
    street_aggressor = None
    for e in events:
        if e.get("type") == "raise":
            raises_by[e.get("player")] = raises_by.get(e.get("player"), 0) + 1
            if e.get("street") == obs.phase:
                street_aggressor = e.get("player")

    # ---- opponents, seat order after us ----
    if me is not None:
        for k in range(1, min(n, MAX_PLAYERS)):
            p = dealt[(me + k) % n]
            s = i + (k - 1) * opp_size
            v[s:s + _OPP] = (1.0, float(p.folded), float(p.all_in), _money(p.stack, bb), _money(p.bet, bb),
                             _money(put_in.get(p.id, 0), bb), min(raises_by.get(p.id, 0), 4) / 4,
                             float(street_aggressor == p.id))
            if version >= 2:
                v[s + _OPP:s + opp_size] = (profiles or {}).get(p.id, NEUTRAL_PROFILE)
    i += (MAX_PLAYERS - 1) * opp_size

    # ---- betting history, most recent first ----
    for slot, idx in enumerate(range(len(events) - 1, max(len(events) - 1 - HISTORY_LEN, -1), -1)):
        e, pot_before = events[idx], max(pots_before[idx], 1)
        s = i + slot * _EVENT
        v[s] = 1.0
        if e.get("street") in STREETS:
            v[s + 1 + STREETS.index(e["street"])] = 1.0
        actor = e.get("player")
        v[s + 5] = float(actor == obs.player_id)
        if me is not None and actor in ids:
            v[s + 6] = ((ids.index(actor) - me) % n) / MAX_PLAYERS
        if e.get("type") in EVENT_TYPES:
            v[s + 7 + EVENT_TYPES.index(e["type"])] = 1.0
        paid = int(e.get("amount") or 0)
        v[s + 11] = _money(paid, bb)
        v[s + 12] = paid / pot_before
        if e.get("type") == "raise" and "target" in e:
            v[s + 13] = int(e["target"]) / pot_before  # raise-to size (street total) as a pot fraction
    i += HISTORY_LEN * _EVENT

    # ---- summary ----
    for e in events:
        if e.get("type") == "raise" and e.get("street") in STREETS:
            v[i + STREETS.index(e["street"])] += 0.25
    v[i:i + 4] = np.minimum(v[i:i + 4], 1.0)
    v[i + 4] = min(len(events), 20) / 20
    v[i + 5] = float(street_aggressor == obs.player_id)
    i += _SUMMARY

    assert i == size
    return v
