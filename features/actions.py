"""Action menu and action encoding, SHARED by training and the live bot.

DMC scores Q(state, action) for each legal menu action and picks the best one.
Menu: fold, check/call, raise to 1/2 pot, raise to pot, raise to 2x pot, all-in.
- `legal_menu(obs)`: the menu entries that are legal here, each with the exact street-total target the
  server expects. Sizes below the minimum raise are bumped up to it; sizes at or above our stack are
  dropped (the all-in entry covers them); entries that land on the same target are merged.
- `encode_action(choice, obs)`: the action's input features (one-hot over the menu + its real size).
- `to_decision(choice)`: `(kind, target)` for `bot.action_map.to_server_action` / the engine.
Opponents' off-menu sizes are kept as real pot fractions in the betting-history features.

"Raise to X pot" means: call first, then raise by X times the pot that would then be in the middle,
so target = current_bet + X * (pot + to_call). With no bet to face that is simply a bet of X * pot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from bot.action_map import CALL, CHECK, FOLD, RAISE, legal_actions
from bot.adapter import Observation

FOLD_A, CHECK_CALL, RAISE_HALF, RAISE_POT, RAISE_2POT, ALL_IN = range(6)
MENU = (FOLD_A, CHECK_CALL, RAISE_HALF, RAISE_POT, RAISE_2POT, ALL_IN)
MENU_NAMES = ("fold", "check/call", "raise 1/2 pot", "raise pot", "raise 2x pot", "all-in")
POT_FRACTIONS = {RAISE_HALF: 0.5, RAISE_POT: 1.0, RAISE_2POT: 2.0}

STACK_SCALE_BB = 50.0  # money features are in big blinds / 50 (the starting stack), so mostly in [0, 1]
ACTION_SIZE = len(MENU) + 3


@dataclass(frozen=True)
class MenuChoice:
    action: int            # menu index (FOLD_A ... ALL_IN)
    kind: str              # fold | check | call | raise (bot/action_map.py vocabulary)
    target: Optional[int]  # raise target (street total) for raises, else None
    chips: int             # chips this action adds to the pot right now


def legal_menu(obs: Observation) -> list[MenuChoice]:
    """Legal menu entries for the player to act, in menu order. Never empty when it's our turn.

    Folding is left out when checking is free (it can never be better, and the server-side mapper turns
    it into a check anyway), so the network never wastes a choice on it."""
    legal = legal_actions(obs)
    to_call = obs.to_call
    choices: list[MenuChoice] = []
    if to_call > 0:
        choices.append(MenuChoice(FOLD_A, FOLD, None, 0))
    choices.append(MenuChoice(CHECK_CALL, CALL if to_call > 0 else CHECK, None, min(to_call, obs.my_stack)))
    if not legal.can_raise:
        return choices
    seen: set[int] = set()
    for action, fraction in POT_FRACTIONS.items():
        target = obs.current_bet + int(round(fraction * (obs.pot + to_call)))
        target = max(target, legal.min_target)
        if target >= legal.max_target or target in seen:
            continue  # all-in covers it / same size as a smaller entry
        seen.add(target)
        choices.append(MenuChoice(action, RAISE, target, target - obs.my_bet))
    choices.append(MenuChoice(ALL_IN, RAISE, legal.max_target, legal.max_target - obs.my_bet))
    return choices


def to_decision(choice: MenuChoice) -> tuple[str, Optional[int]]:
    """`(kind, target)` as returned by a Policy; `bot.action_map.to_server_action` makes it a message."""
    return choice.kind, choice.target


def encode_action(choice: MenuChoice, obs: Observation) -> np.ndarray:
    """One-hot menu index, then the real size: chips added in (big blinds / 50), chips added as a
    fraction of the pot, and as a fraction of the chips we have left. Collapsed entries (e.g. half pot
    bumped up to the min raise) keep their menu slot but show their true size."""
    v = np.zeros(ACTION_SIZE, dtype=np.float32)
    v[choice.action] = 1.0
    bb = max(obs.big_blind, 1)
    v[len(MENU)] = choice.chips / bb / STACK_SCALE_BB
    v[len(MENU) + 1] = choice.chips / max(obs.pot, 1)
    v[len(MENU) + 2] = choice.chips / max(obs.my_stack, 1)
    return v
