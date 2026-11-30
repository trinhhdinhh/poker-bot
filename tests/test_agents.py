"""agents/: rule-based bots, and eval/match.py which plays them against each other."""
import random

import pytest

from agents.rules import AGENT_NAMES, PRESETS, RuleAgent, make_agent
from agents.strength import chen_score, equity
from bot.adapter import Card, parse_state
from eval.match import play_hand, play_match
from tests.factories import card, make_state, player


def c(text):
    ranks = {"A": 14, "K": 13, "Q": 12, "J": 11, "T": 10}
    suits = {"s": "spades", "h": "hearts", "d": "diamonds", "c": "clubs"}
    return Card(ranks.get(text[0]) or int(text[0]), suits[text[1]])


def test_chen_score_extremes_and_order():
    assert chen_score([c("As"), c("Ad")]) == 20
    assert chen_score([c("7s"), c("2d")]) == -1
    assert chen_score([c("2s"), c("2d")]) == 5
    assert chen_score([c("As"), c("Ks")]) > chen_score([c("As"), c("Kd")]) > chen_score([c("9s"), c("4d")])


def test_equity_known_values():
    rng = random.Random(0)
    assert 0.80 < equity([c("As"), c("Ad")], [], 1, 3000, rng) < 0.90       # AA vs a random hand ~ 85%
    assert equity([c("As"), c("Ad")], [], 0, 10, rng) == 1.0
    # Royal flush on board-made nuts: we can't lose.
    nuts = equity([c("As"), c("Ks")], [c("Qs"), c("Js"), c("Ts")], 3, 200, rng)
    assert nuts == 1.0
    # Everyone plays the board's royal flush: always a split.
    board = [c("As"), c("Ks"), c("Qs"), c("Js"), c("Ts")]
    assert equity([c("2d"), c("3c")], board, 1, 100, rng) == pytest.approx(0.5)


def test_make_agent_knows_every_name():
    for name in AGENT_NAMES:
        make_agent(name, seed=1)
    with pytest.raises(ValueError):
        make_agent("nope")


def test_rule_agent_raises_aces_and_folds_trash_to_a_raise():
    agent = RuleAgent(PRESETS["tag"], seed=0)
    aces = make_state(players=[player("a", stack=990, bet=10, cards=[card(14, "spades"), card(14, "hearts")]),
                               player("b", hidden=True), player("c", bet=0, hidden=True)])
    assert agent.act(parse_state(aces, "a"), [])[0] == "raise"
    trash = make_state(current_bet=100,
                       players=[player("a", stack=990, bet=10, cards=[card(7, "spades"), card(2, "hearts")]),
                                player("b", stack=900, bet=100, hidden=True), player("c", bet=0, hidden=True)])
    assert agent.act(parse_state(trash, "a"), []) == ("fold", None)


def test_every_bot_plays_full_hands_legally():
    """The engine raises ValueError on any illegal move, so finishing many hands proves legality."""
    rng = random.Random(5)
    for h in range(60):
        names = [rng.choice(AGENT_NAMES) for _ in range(rng.randint(2, 7))]
        bots = [make_agent(name, seed=h * 10 + i) for i, name in enumerate(names)]
        assert sum(play_hand(bots, rng.randrange(len(bots)), rng)) == 0


def test_rule_bots_beat_random_and_calling_station():
    names = ("tag", "rock", "random", "station")
    scores = play_match({n: make_agent(n, seed=i) for i, n in enumerate(names)}, hands=1500, seed=11)
    assert abs(sum(s.total_bb for s in scores.values())) < 1e-6  # zero-sum
    for good in ("tag", "rock"):
        for bad in ("random", "station"):
            assert scores[good].mbb_per_hand > scores[bad].mbb_per_hand
