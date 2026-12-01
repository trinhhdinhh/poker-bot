"""agents/profiles.py: opponent stats, classification, and the profile-aware live policy."""
import json
import random

import torch

from agents.profiles import ARCHETYPES, OpponentStats, OpponentTracker, classify, hand_stats
from agents.rules import make_agent
from bot.action_map import to_server_action
from bot.adapter import parse_state
from engine.holdem import HoldemHand
from tests.factories import make_state


def stats_like(vpip, pfr, agg, f2b, size, shove, hands=200):
    raises = 100
    return OpponentStats(hands=hands, vpip=vpip * hands, pfr=pfr * hands, raises=raises * agg,
                         calls=raises * (1 - agg), faced_bet=100, folded_to_bet=100 * f2b,
                         raise_pot_sum=raises * agg * size, shoves=raises * agg * shove)


def test_practice_round_bots_classify_as_measured():
    assert max(classify(stats_like(0.76, 0.09, 0.38, 0.22, 24.1, 0.84)).items(), key=lambda kv: kv[1])[0] == "shover"
    assert max(classify(stats_like(0.45, 0.32, 0.78, 0.44, 1.2, 0.0)).items(), key=lambda kv: kv[1])[0] == "aggressor"
    assert max(classify(stats_like(0.65, 0.0, 0.0, 0.0, 1.0, 0.0)).items(), key=lambda kv: kv[1])[0] == "station"


def test_new_opponent_starts_at_the_prior():
    p = classify(OpponentStats())
    assert abs(sum(p.values()) - 1) < 1e-9 and max(p.values()) < 0.5


def test_tracker_counts_each_hand_once_across_repeats_and_match_restarts():
    rng = random.Random(1)
    t = OpponentTracker(me="p0")
    for match in range(2):
        for hn in range(1, 6):  # hand numbers restart for the second match
            hand = HoldemHand(3, hn % 3, rng, hand_number=hn)
            while not hand.is_over:
                seat = hand.current_seat
                t.observe(hand.observation(seat), hand.events)  # many observations per hand
                hand.act("check" if hand.legal_actions().can_check else "call")
            t.observe(hand.observation(0), hand.events)
            t.observe(hand.observation(0), hand.events)
    assert "p0" not in t.stats
    assert t.stats["p1"].hands == 10 and t.stats["p2"].hands == 10


def test_hand_stats_reads_preflop_raises_and_folds_to_bets():
    obs = parse_state(make_state(phase="WAITING", current_turn=None), "a")  # dealer c, SB a, BB b
    events = [
        {"type": "raise", "player": "c", "amount": 60, "target": 60, "street": "PREFLOP"},
        {"type": "fold", "player": "a", "street": "PREFLOP"},
        {"type": "call", "player": "b", "amount": 40, "street": "PREFLOP"},
        {"type": "check", "player": "b", "street": "FLOP"},
        {"type": "raise", "player": "c", "amount": 1000, "target": 1000, "street": "FLOP"},
        {"type": "fold", "player": "b", "street": "FLOP"},
    ]
    s = hand_stats(obs, events)
    assert (s["c"].vpip, s["c"].pfr, s["c"].raises, s["c"].shoves) == (1, 1, 2, 1)
    assert (s["a"].faced_bet, s["a"].folded_to_bet) == (1, 1)
    assert (s["b"].vpip, s["b"].faced_bet, s["b"].folded_to_bet) == (1, 2, 1)


def test_copies_of_practice_bots_are_recognised():
    names = ["shover", "aggressor", "station", "tag"]
    bots = [make_agent(n, seed=i, samples=20) for i, n in enumerate(names)]
    t = OpponentTracker(me="nobody")
    rng = random.Random(3)
    for h in range(150):
        hand = HoldemHand(4, h % 4, rng, player_ids=tuple(names), hand_number=h + 1)
        while not hand.is_over:
            s = hand.current_seat
            o = hand.observation(s)
            m = to_server_action(o, *bots[s].act(o, hand.events))
            hand.act_or_call(m["action"], m.get("amount", 0))
        t.observe(hand.observation(0), hand.events)
    assert t.label("shover") == "shover"
    assert t.label("aggressor") == "aggressor"
    assert t.label("station") == "station"


def test_tracker_save_and_load(tmp_path):
    t = OpponentTracker(me="x")
    t.stats["bot"] = stats_like(0.76, 0.09, 0.38, 0.22, 24.1, 0.84)
    t.save(tmp_path / "p.json")
    back = OpponentTracker.load(tmp_path / "p.json", me="x")
    assert back.label("bot") == "shover"
    assert set(json.loads((tmp_path / "p.json").read_text())["stats"]) == {"bot"}


def test_profile_aware_policy_plays_full_matches(tmp_path):
    from bot.policy import ModelPolicy
    from eval.sim_match import simulate_match
    from training.model import QNetwork, save_checkpoint
    torch.manual_seed(0)
    save_checkpoint(tmp_path / "m.pt", QNetwork((32, 32)))
    us = ModelPolicy(str(tmp_path / "m.pt"), profiles=str(tmp_path / "opp.json"))
    opps = [make_agent(n, seed=i, samples=20) for i, n in enumerate(["shover", "aggressor", "station"])]
    r = simulate_match(us, opps, seed=5, hands=40)
    assert us.failures == 0 and r["rank"] >= 1
    assert us.tracker.stats  # it profiled the opponents


def test_profiles_go_into_the_opponent_slots_of_encoding_v2():
    import numpy as np
    from agents.profiles import NEUTRAL_PROFILE, PROFILE_SIZE, profile_vector
    from features import encoding as enc
    obs = parse_state(make_state(), "a")  # seat order a, b, c: b is the first opponent slot, c the second
    shover = profile_vector(stats_like(0.76, 0.09, 0.38, 0.22, 24.1, 0.84))
    v = enc.encode_state(obs, [], profiles={"b": shover})
    assert len(enc.encode_state(obs, [], version=1)) == enc.state_size(1)
    assert len(v) == enc.state_size(2) == enc.state_size(1) + (enc.MAX_PLAYERS - 1) * PROFILE_SIZE
    base = enc._CARDS + enc._CARD_SUMMARY + enc._STREET + enc._TABLE + enc._MONEY
    slot = enc._OPP + PROFILE_SIZE
    assert np.allclose(v[base + enc._OPP:base + slot], shover)                       # b: its profile
    assert np.allclose(v[base + slot + enc._OPP:base + 2 * slot], NEUTRAL_PROFILE)   # c: unknown -> prior
    assert v[base] == 1 and v[base + slot] == 1                                      # both slots present


def test_upgraded_v1_network_answers_exactly_like_the_original():
    import numpy as np
    from training.model import QNetwork, best_choice, upgrade_to_v2
    torch.manual_seed(1)
    old = QNetwork((16, 16), 1)
    new = upgrade_to_v2(old)
    rng = random.Random(2)
    for _ in range(20):
        hand = HoldemHand(5, 0, rng)
        while not hand.is_over:
            o = hand.observation(hand.current_seat)
            _, q1 = best_choice(old, o, hand.events)
            _, q2 = best_choice(new, o, hand.events, profiles={"p2": [0.7] * 12})
            assert np.allclose(q1, q2, atol=1e-4)
            hand.act("check" if hand.legal_actions().can_check else "call")


def test_actor_learns_what_each_bot_type_does():
    from training.dmc import Actor, PoolConfig
    from training.model import QNetwork
    actor = Actor(PoolConfig(rule_samples=10), n_tables=8, seed=4)
    actor.collect([QNetwork((16, 16))], n_hands=80, epsilon=0.2)
    assert actor.type_stats["learner"].hands > 0
    assert sum(s.hands for s in actor.type_stats.values()) >= 80 * 2


def test_bettor_range_follows_the_copy_bots_preflop_rules():
    from agents.ranges import bettor_range
    from agents.strength import chen_score
    from agents.rules import PRESETS
    obs = parse_state(make_state(), "a")
    events = [{"type": "raise", "player": "c", "amount": 60, "target": 60, "street": "PREFLOP"}]  # c opens
    hands, w = bettor_range(obs, events, "c", {"rock": 1.0}, random.Random(0), candidates=300)
    strong = [wi for h, wi in zip(hands, w) if chen_score(h) >= PRESETS["rock"].raise_chen]
    weak = [wi for h, wi in zip(hands, w) if chen_score(h) < PRESETS["rock"].raise_chen]
    assert strong and weak and min(strong) == 1.0 and max(weak) < 0.1


def test_range_equity_is_higher_against_a_loose_raiser_than_a_rock():
    from agents.ranges import range_equity
    from tests.factories import card
    me = [card(12, "hearts"), card(12, "clubs")]  # QQ
    state = make_state(players=[
        {**make_state()["players"][0], "hole_cards": me},
        make_state()["players"][1], make_state()["players"][2]])
    obs = parse_state(state, "a")
    events = [{"type": "raise", "player": "c", "amount": 1000, "target": 1000, "street": "PREFLOP"}]
    vs_loose = range_equity(obs, events, "c", {"aggressor": 1.0}, samples=400, seed=1)
    vs_rock = range_equity(obs, events, "c", {"rock": 1.0}, samples=400, seed=1)
    assert vs_loose > vs_rock + 0.05
