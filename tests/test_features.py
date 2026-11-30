"""features/: the translation layer between game states and the Q-network."""
import random

import numpy as np

from bot.action_map import legal_actions, to_server_action
from bot.adapter import Card, HandHistory, encode_state as adapter_encode, parse_state
from engine.bench import random_move
from engine.holdem import HoldemHand
from features.actions import (ACTION_SIZE, ALL_IN, CHECK_CALL, FOLD_A, RAISE_HALF, RAISE_POT,
                              encode_action, legal_menu, to_decision)
from features.encoding import STATE_SIZE, card_index, encode_state, replay_contributions
from tests.factories import card, make_state, player


def random_hands(count, seed=0):
    """Yield (hand, seat) at every decision of `count` random hands with 2-9 players."""
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(2, 9)
        hand = HoldemHand(n, rng.randrange(n), rng)
        while not hand.is_over:
            yield hand, hand.current_seat
            hand.act(*random_move(hand, rng))


def test_card_index_is_a_bijection():
    from engine.cards import FULL_DECK
    assert sorted(card_index(c) for c in FULL_DECK) == list(range(52))


def test_state_vector_shape_and_cards():
    obs = parse_state(make_state(), "a")
    v = encode_state(obs, [])
    assert v.shape == (STATE_SIZE,) and v.dtype == np.float32
    assert v[card_index(Card(14, "spades"))] == 1 and v[card_index(Card(13, "spades"))] == 1
    assert v[:52].sum() == 2 and v[52:104].sum() == 0  # no board preflop
    assert np.isfinite(v).all()


def test_adapter_encode_state_uses_features():
    payload = make_state()
    h = HandHistory()
    h.update(payload)
    obs = parse_state(payload, "a")
    assert np.array_equal(adapter_encode(obs, h), encode_state(obs, h.events))


def test_encoding_is_finite_bounded_and_deterministic_over_random_hands():
    for hand, seat in random_hands(200):
        obs, events = hand.observation(seat), list(hand.events)
        v = encode_state(obs, events)
        assert v.shape == (STATE_SIZE,) and np.isfinite(v).all()
        assert v.min() >= 0 and v.max() < 50  # nothing explodes (pot fractions can exceed 1)
        assert np.array_equal(v, encode_state(obs, events))


def test_replayed_contributions_add_up_to_the_pot():
    for hand, seat in random_hands(300, seed=1):
        obs = hand.observation(seat)
        put_in, _ = replay_contributions(obs, hand.events)
        assert sum(put_in.values()) == obs.pot
        assert [put_in[pid] for pid in hand.player_ids] == hand.contributed


def test_menu_preflop_facing_the_big_blind():
    obs = parse_state(make_state(), "a")  # SB facing BB: pot 30, to_call 10
    menu = legal_menu(obs)
    assert [c.action for c in menu][:2] == [FOLD_A, CHECK_CALL]
    assert menu[-1].action == ALL_IN and menu[-1].target == 1000
    half = next(c for c in menu if c.action == RAISE_HALF)
    assert half.target == 40  # 20 + 0.5 * (30 + 10)
    pot = next(c for c in menu if c.action == RAISE_POT)
    assert pot.target == 60   # 20 + 1.0 * 40


def test_menu_drops_fold_when_check_is_free_and_raises_when_impossible():
    state = make_state(phase="FLOP", current_bet=0, pot=60, community_cards=[card(2, "hearts"), card(7, "clubs"), card(12, "diamonds")],
                       players=[player("a", bet=0), player("b", bet=0, stack=0, all_in=True, hidden=True),
                                player("c", folded=True, bet=0, hidden=True)])
    menu = legal_menu(parse_state(state, "a"))
    assert [to_decision(c) for c in menu] == [("check", None)]  # only opponent is all-in: no raising


def test_menu_collapses_sizes_into_min_raise_and_all_in():
    # Short stack: 30 behind + 10 posted = all-in to 40, which is also the min raise and the 1/2-pot size.
    state = make_state(players=[player("a", stack=30, bet=10), player("b", hidden=True), player("c", bet=0, hidden=True)])
    menu = legal_menu(parse_state(state, "a"))
    assert [c.action for c in menu] == [FOLD_A, CHECK_CALL, ALL_IN]
    assert len({c.target for c in menu if c.target}) == sum(1 for c in menu if c.target)  # no duplicate sizes


def test_every_menu_choice_is_legal_and_unchanged_by_the_mapper():
    """Hands played only with menu actions: every entry maps to exactly the server move it names
    (the mapper never has to repair it), and the engine accepts the one we play."""
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randint(2, 9)
        hand = HoldemHand(n, rng.randrange(n), rng)
        while not hand.is_over:
            obs = hand.observation(hand.current_seat)
            legal, menu = legal_actions(obs), legal_menu(obs)
            assert len({c.target for c in menu if c.target}) == sum(1 for c in menu if c.target)
            moves = []
            for choice in menu:
                kind, target = to_decision(choice)
                move = to_server_action(obs, kind, target)
                assert move["action"] == kind and move.get("amount") == target
                if target is not None:
                    assert legal.min_target <= target <= legal.max_target
                v = encode_action(choice, obs)
                assert v.shape == (ACTION_SIZE,) and v[:6].sum() == 1 and np.isfinite(v).all()
                moves.append(move)
            move = rng.choice(moves)
            hand.act(move["action"], move.get("amount", 0))  # raises ValueError if illegal
