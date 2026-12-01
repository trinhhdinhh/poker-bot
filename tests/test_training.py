"""training/: the Q-network, DMC self-play and the learner (small, fast settings)."""
import random

import numpy as np
import pytest
import torch

from bot.policy import ModelPolicy
from eval.match import play_hand
from features.encoding import ENCODING_VERSION
from tests.factories import make_state
from bot.adapter import parse_state
from training.dmc import Actor, Learner, PoolConfig, ReplayBuffer
from training.model import INPUT_SIZE, QNetwork, QPolicy, best_choice, load_checkpoint, save_checkpoint


def small_net():
    torch.manual_seed(0)
    return QNetwork((32, 32))


def test_network_scores_every_legal_action():
    obs = parse_state(make_state(), "a")
    choice, q = best_choice(small_net(), obs, [])
    assert q.shape == (6,) and np.isfinite(q).all()  # fold, call, 3 sizes, all-in
    assert choice.kind in ("fold", "call", "raise")


def test_checkpoint_roundtrip_and_version_check(tmp_path):
    net = small_net()
    save_checkpoint(tmp_path / "m.pt", net, iteration=3)
    loaded, meta = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(4, INPUT_SIZE)
    assert torch.allclose(net(x), loaded(x)) and meta["iteration"] == 3

    ckpt = torch.load(tmp_path / "m.pt", weights_only=False)
    ckpt["encoding_version"] = ENCODING_VERSION + 1
    torch.save(ckpt, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="encoding"):
        load_checkpoint(tmp_path / "old.pt")


def test_actor_collects_labelled_samples():
    actor = Actor(PoolConfig(rule_samples=10), n_tables=16, seed=1)
    x, y, stats = actor.collect([small_net()], n_hands=60, epsilon=0.2)
    assert stats.hands == 60 and stats.learner_seats >= 60  # at least one learner per hand
    assert x.shape == (stats.decisions, INPUT_SIZE) and y.shape == (stats.decisions,)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert (y >= -300).all()  # nobody loses more than their stack (at most 6000 chips = 300 BB)


def test_actor_uses_old_models_and_tables_of_varied_size():
    actor = Actor(PoolConfig(p_self=0.3, p_rule=0.3, p_old=0.4, small_table_frac=0.5, rule_samples=10),
                  n_tables=8, seed=2)
    x, y, stats = actor.collect([small_net(), small_net()], n_hands=40, epsilon=0.0)
    assert stats.hands == 40 and len(x) > 0


def test_learner_fits_a_fixed_target():
    """Sanity: the learner can drive the loss down on a small fixed dataset."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((512, INPUT_SIZE)).astype(np.float32)
    y = (x[:, 0] * 3 + 1).astype(np.float32)
    buf = ReplayBuffer(1000)
    buf.add(x, y)
    learner = Learner(small_net(), lr=1e-3, batch_size=128)
    first = learner.train(buf, 5)
    for _ in range(20):
        last = learner.train(buf, 20)
    assert last < first / 5


def test_replay_buffer_wraps():
    buf = ReplayBuffer(10)
    buf.add(np.ones((25, INPUT_SIZE), np.float32), np.arange(25, dtype=np.float32))
    assert buf.size == 10 and sorted(buf.y.tolist()) == list(range(15, 25))


def test_trained_models_play_legal_hands_and_load_in_the_live_policy(tmp_path):
    net = small_net()
    save_checkpoint(tmp_path / "m.pt", net)
    live = ModelPolicy(str(tmp_path / "m.pt"))
    rng = random.Random(4)
    for h in range(30):
        bots = [QPolicy(net, epsilon=0.3, seed=h), live, QPolicy(net)]
        assert sum(play_hand(bots, h % 3, rng)) == 0
    assert live.failures == 0


def test_worker_pool_inline_collects_and_snapshots():
    from training.parallel import WorkerPool
    pool = WorkerPool(0, PoolConfig(rule_samples=10), (32, 32), max_old=2, n_tables=8)
    pool.set_current(small_net().state_dict())
    pool.add_snapshot()
    assert pool.n_old == 1
    x, y, stats, extra = pool.collect(50, 0.1, chunk=20, during=lambda: "trained")
    assert stats.hands == 50 and x.dtype == np.float16 and len(x) == len(y) and extra == "trained"
    deals = pool.play_deals("tag", range(3), chunk=2)
    assert len(deals) == 3 and all(len(d) == 6 for d in deals)


def test_paired_eval_is_deterministic_and_zero_for_identical_bots():
    from agents.rules import make_agent
    from eval.match import paired_score, play_deal
    a = [play_deal(make_agent("tag", seed=7, samples=20), d, samples=20) for d in range(4)]
    b = [play_deal(make_agent("tag", seed=7, samples=20), d, samples=20) for d in range(4)]
    assert a == b
    assert paired_score(a, b).diff_mbb == 0


def test_allin_adjustment_keeps_chips_balanced():
    from eval.match import play_hand
    rng = random.Random(9)
    for h in range(40):
        bots = [QPolicy(small_net(), epsilon=1.0, seed=h * 3 + i) for i in range(4)]  # random play: many all-ins
        assert abs(sum(play_hand(bots, h % 4, rng, allin_ev=True))) < 1e-6


def test_log_stack_reward_is_bounded_and_punishes_busting():
    import math
    actor = Actor(PoolConfig(rule_samples=10, reward="log"), n_tables=8, seed=3)
    x, y, stats = actor.collect([small_net()], n_hands=60, epsilon=0.5)
    floor = 10 * math.log(100 / (6000 + 100))  # busting from the biggest stack
    assert len(y) and (y >= floor - 1e-4).all() and (y <= 10 * math.log(36100 / 1100)).all()
    chips = Actor(PoolConfig(rule_samples=10, reward="chips"), n_tables=8, seed=3)
    _, y2, _ = chips.collect([small_net()], n_hands=60, epsilon=0.5)
    assert len(y2)  # the old chip reward still works
