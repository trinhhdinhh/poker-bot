# CLAUDE.md

## Project
AI course group project: a poker bot trained with **Deep Monte Carlo (DMC) reinforcement learning**
(self-play + a neural Q-network, in the style of DouZero) that plays on the class server
**Bayou Poker Server** (https://github.com/binaya07/ai-poker-server).
The only goal is to win on that server. We train directly on No-Limit Hold'em — no toy games
(Kuhn, Leduc, etc.).

## The target game (from the server — this is what the bot must actually play)
- **No-Limit Texas Hold'em**, multiplayer. **Class tournament (decided in class): 6 players per table, 1 deck,
  1000 chips, blinds 10/20.** Train mainly 6-handed; the server allows up to 20 seats.
- The class starter bot (`scripts/student_bot.py`) and the server's demo bots are pure check/call, so expect
  many passive opponents: keep calling stations prominent in the training pool.
- Starting stack **1000**, blinds **10/20** → 50 big blinds deep **at the start of the match only**.
  ⚠️ **Rules changed in the server on 2026-11-21 (commit `41778b9`, "starting stack remains unchanged"):** chips
  now **carry over between hands**; a player at 0 chips is **out** (not dealt in); the match ends after `max_hands`
  (default 100) or when one player has chips; **highest chip total wins**. Everything below that says "fresh stack
  every hand" (engine defaults, training, eval) predates this and is **TODO: train with varied stack sizes** — see
  "Rule change" under Build order.
- **Turn timeout: 5 s by default** (`turn_timeout_seconds` in the server's `config.toml`; the class server may differ).
  On timeout the server checks if legal, otherwise folds.
  → All training happens **offline**. At play time the bot only encodes the state and runs one small forward pass.
- Disconnecting folds a live hand; rejoining with the same id keeps the seat and closes the old socket (code 4001).

## How it works
1. **Features** turn a game state into a fixed-size vector (raw cards, money in big blinds, position,
   betting history) and each menu action into its own vector. No card bucketing — the network learns it.
2. **Offline training (DMC)**: bots play hands against each other in `engine/`. Each hand is one episode
   (training still assumes stacks reset every hand — outdated, see the rule change above). Every decision is labelled with that seat's final
   chip result for the hand (in big blinds), and a network Q(state, action) is fitted to those returns
   with MSE. Actors explore with epsilon-greedy. Opponents: mostly the current network, plus rule-based
   bots and older checkpoints.
3. **Live play**: the bot builds the same features from server JSON, scores every legal menu action
   with the network, plays the best one, and maps it to a legal server action. No learning at play time.

## Repo layout
| Path | Purpose |
|---|---|
| `bot/` | **Live server client** — connects to the server and plays |
| `features/` | State + action encoding and the action menu, **shared by training and the bot** (the translation layer) |
| `agents/` | Rule-based bots: training opponents, eval baselines, live fallback |
| `engine/` | Offline No-Limit Hold'em simulator matching the server's rules (runs self-play) |
| `training/` | DMC self-play, the Q-network, and the training entry point |
| `eval/` | Offline matches between bots, win rate in mbb/hand |
| `tests/` | Unit tests + an integration test against the real server |
| `results/checkpoints/` | Trained models (`.pt`) — git-ignored |

### `bot/` (done: connection infrastructure, see build step 1)
- `client.py` — WebSocket loop. `BotSession` (no I/O, unit-tested) dedupes repeated broadcasts, tracks
  `pending`, runs the policy under a 2 s timeout, falls back after rejections; `BotClient` owns the
  socket and reconnects. Run: `python -m bot.client group-1 [--url ...] [--hands N] [--policy tag] [--model best.pt] [-v]` (`--policy`
  picks a rule bot from `agents/`, default `tag`; with `--model` the trained network plays and `--policy` is its fallback).
- `adapter.py` — server JSON → `Observation` (hole cards, board, pot, to-call, position, stacks) and
  `HandHistory` built from successive states; `encode_state` will call `features/`.
- `policy.py` — `Policy` interface: `act(obs, events) -> (kind, target)`, where `events` is the hand's betting
  log (`HandHistory.events` live, `HoldemHand.events` offline), so any policy plays both offline and live.
  `CheckCallPolicy`, and `ModelPolicy(path, fallback)`: the trained network, with a rule bot taking over on any error.
- `action_map.py` — menu action → a **legal** server action (clamps raise sizes, handles all-ins).

### `features/` (done: the translation layer, see build step 3)
- `encoding.py` — `encode_state(obs, events)` → float32 vector of `STATE_SIZE` (452): one-hot hole cards and
  board (52 each), a small card summary (made-hand category, pair/suited/ranks, board texture), street,
  position and player counts, money in big blinds / 50 (pot, to-call, stacks, bets, pot odds, SPR), one slot per
  opponent in seat order after us (padded to `MAX_PLAYERS` = 10), the last `HISTORY_LEN` = 16 events (most recent
  first; sizes as pot fractions), and per-street raise counts. `replay_contributions` rebuilds chips put in
  per player from blinds + events. Carries `ENCODING_VERSION` (now 1). `bot/adapter.encode_state` just calls it.
- `actions.py` — menu (fold, check/call, raise ½ pot, pot, 2× pot, all-in). `legal_menu(obs)` → `MenuChoice`s
  with exact street-total targets ("raise X pot" = `current_bet + X·(pot + to_call)`); sizes below the min raise
  are bumped up, sizes ≥ all-in are dropped, duplicates merged, fold omitted when checking is free.
  `encode_action(choice, obs)` → one-hot + real size (`ACTION_SIZE` = 9). `to_decision(choice)` → `(kind, target)`.
- Verified: `tests/test_features.py` (menu targets are always legal and pass through `to_server_action`
  unchanged; contributions sum to the pot) and `tests/test_engine_vs_server.py` (engine and server JSON give
  **byte-identical** vectors at every decision).

### `agents/` (done)
- `strength.py` — `chen_score(hole)` (preflop, -1..20) and `equity(hole, board, n_opp, samples, rng)`
  (Monte Carlo vs random hands, server-identical evaluator).
- `rules.py` — every bot implements `Policy`. `RandomAgent` (random legal menu action), `CallingStation`,
  and `RuleAgent(Style)`: Chen-score preflop chart + postflop equity vs pot odds, with a bluff rate and bet
  size. `PRESETS`: `tag`, `lag`, `rock`, `maniac`. `make_agent(name, seed)` builds any of them.
  Cost: equity bots make ~150-sample MC calls per postflop decision (6 bots: ~300 hands/s vs ~4,000 for the
  engine alone) — lower `samples` or use fewer rule seats if they bottleneck training.

### `engine/`
- `holdem.py` — `HoldemHand(n_players, button, rng)`: one hand with server rules, built on **PokerKit**
  (cash-game mode, so folding when a check is free is allowed, as on the server). Our seats 0..n-1 ↔
  PokerKit indices via `seat_of`/`index_of`. We deal and burn from our own seeded deck in the server's
  order. API: `current_seat`, `legal_actions()` (→ `bot.action_map.Legal`), `act("fold|check|call|bet|raise",
  amount)` (amount = street total; illegal → `ValueError`, nothing changes), `events` (same shape as
  `bot.adapter.HandHistory.events`), `observation(seat)` (→ `bot.adapter.Observation`), `results()` (chips
  per seat = the DMC reward). `results()` settles pots **ourselves**, layer by layer like the server, because
  PokerKit hands out odd chips differently. PokerKit's showdown automations are off (they were 76% of run time):
  the hand is over when betting ends, and we deal any remaining board ourselves. `minimum_raise` is also
  tracked by us, as the server does. Speed: ~4,000 hands/s at 6 players (`python -m engine.bench`).
- `cards.py` — `FULL_DECK`, `shuffled_deck(rng)`, `to_pk(card)`. `evaluator.py` — 7-card hand score, identical
  to the server's `evaluate_best_hand` (used by `results()` and the rule-based bot).
- `bench.py` — `random_move` (random legal player) and `python -m engine.bench` (hands/s).
- Verified by `tests/test_engine_vs_server.py`: random hands in our engine and the server's `app/engine.py`
  side by side, compared after every action (state, events, observations via `parse_state`, legal moves,
  accepted/rejected moves, final results). Longer run: `ENGINE_STRESS_HANDS=20000 pytest tests/test_engine_vs_server.py`.

### `training/` (done: first version, see build step 4)
- `model.py` — `QNetwork` MLP: concat(state 452, action 9) → expected return in big blinds (hidden 512-512-256).
  `best_choice(model, obs, events)` scores the legal menu and takes the argmax. `save_checkpoint` /
  `load_checkpoint` store `ENCODING_VERSION` + input sizes and refuse a mismatch. `QPolicy` = a model as a `Policy`.
- `dmc.py` — `Actor.collect(models, n_hands, epsilon)` plays many tables at once (default 128) and scores all
  pending network decisions in one batch per model (a forward pass costs about the same for 5 rows as for 100).
  Seats are drawn per hand from `PoolConfig`: 40% current network (learner seats, recorded, epsilon-greedy),
  40% rule bots (station weighted 3×), 20% older snapshots. 6-handed, with 20% of hands 3-5 handed. Forced moves
  (one legal option) are played without recording. Each learner decision is labelled with that seat's result in
  BB. `ReplayBuffer` (recent samples) + `Learner` (Adam, MSE, grad clipping). Loss is in BB², ~5,000 is normal
  (all-in pots make the returns noisy); watch the eval number instead.
- `parallel.py` — `WorkerPool`: worker processes (default 18), each with its own `Actor`. Weights go to the workers
  through shared memory (copied in place between iterations); samples come back as float16. `n_workers=0` runs inline.
  Measured on the Ultra 9 275HX: 1 process ~900 hands/s, 16 ~9,300, 22 ~9,900 (laptop clocks drop, E-cores slower).
- `train.py` — each iteration the workers play `--hands-per-iter` (30k) hands while the GPU learner trains on the
  previous iteration's samples (`samples × reuse / batch` steps), then the new weights go out. `--max-minutes` stops
  the run in time (it budgets one more iteration + final eval + save). Snapshot to the old-opponent pool every 25 iters.
  **Evaluation is paired** (`eval.match.play_deal` / `paired_score`): 4,000 fixed deals × 6 seats at the class-style
  table (station, station, tag, lag, rock), played by the network and by `tag` (tag's results computed once per run),
  all-in hands scored by expected pot share. Reported as "vs tag" = network − tag in mbb/hand ± 95% CI (~±550).
  `best.pt` is replaced only when the CI's lower bound beats the best so far. Log: `results/logs/train_<run>.csv`.
  Run: `python -m training.train --max-minutes 60 [--resume results/checkpoints/latest.pt]` (`--help` for all knobs).

### `eval/`
- `match.py` — `play_hand(policies, button, rng)` (decisions go through `to_server_action`, as live) and
  `play_match({name: policy}, hands, seed)` → mbb/hand ± 95% CI, seats reshuffled every hand.
  Paired evaluation: `play_deal(policy, deal)` plays one fixed deal once per seat against identically seeded
  opponents; `paired_score(candidate, baseline)` → difference ± CI. `play_hand(..., allin_ev=True)` scores hands
  that ended all-in with cards to come by expected pot share (`allin_adjusted`; uses `HoldemHand.runout_from`).
  Run: `python -m eval.match tag lag rock maniac station random --hands 5000`. Done for rule bots; the DMC
  model plugs in as another `Policy`.

## Build order
| Step | What | Done when |
|---|---|---|
| 1 | `bot/` connection + rule-based policy | Plays full sessions on a local server, no illegal moves or timeouts (connection ✅, rule bots ✅ in `agents/`; wire one in as the live fallback TODO) |
| 2 | `engine/` | Hands resolve exactly like on the server; fast enough for self-play ✅ |
| 3 | `features/` | Unit-tested; the same `Observation` gives the same vector from engine and from server JSON ✅ |
| 4 | `training/` | DMC loss goes down; checkpoints saved (pipeline ✅; real training runs TODO) |
| 5 | `eval/` | Trained bot beats the rule-based and always-call bots offline (harness ✅, rule bots beat random/station) |
| 6 | Load the model in `bot/policy.py` (rule-based stays as fallback) | Beats the demo bots on the local server (loading ✅ `--model`) |

**Rule change TODO (found 2026-11-28):** the trained model (15M hands, all 50 BB stacks) has never seen
other stack sizes, and on the live server it shoved its stack in hand 4 and was eliminated. Needed: per-seat
starting stacks in `HoldemHand` (+ an engine-vs-server test with carried-over stacks), training tables with
varied/uneven stacks (and fewer than 6 players as people bust), possibly a survival-aware reward, and the client
should stop waiting for hands once we're eliminated.

Steps 1 and 2–3 can be built in parallel. Start small (3 players, small MLP, short runs) and scale up.

## Server protocol (essentials)
- Connect: `ws://localhost:8000/ws` (Docker: `ws://poker-server:8000/ws`).
- Join: `{"type":"join","player_id":"group-X","name":"..."}` — one socket = one player.
- Act only when `state.payload.current_turn == our id`. Wait for the next `state` message, not the action_result's embedded state.
- Action: `{"type":"action","action":"check|call|fold|bet|raise","amount":N}`
  - `amount` for bet/raise = **total for this street**, not extra chips. Integer only.
  - Min raise target = `current_bet + minimum_raise`. Max = `my.bet + my.stack` (all-in = raise to max; no separate all-in action).
  - `check` only if `my.bet == current_bet`. `bet` only if `current_bet == 0` (`raise` also works as an opening bet).
  - To-call = `current_bet - my.bet`.
- Cards: `{"rank":2-14,"suit":"hearts|diamonds|clubs|spades"}`; hidden = `"?"`. Use rank/suit, never `label`.
- Use `hand_number` to reset per-hand memory. `last_action` is only the latest event, not full history —
  **the client must build its own betting history** from successive states if the policy needs it.
- Invalid actions are rejected without changing anything. Never retry the same invalid move; fall back to call/check/fold.

## Key design decisions
- **Training and the bot must use the same `features/` code.** If the encoding differs even slightly, the
  network sees garbage with no error. Never duplicate feature logic in `bot/`. Models are saved with
  `ENCODING_VERSION`; the bot refuses a model whose version doesn't match.
- **Engine and live play must produce the same `Observation`.** Write `features/` against `Observation`
  (from `bot/adapter.py`) and have `engine/` produce it too, so there is one encoding path.
- Action menu: fold, check/call, ½ pot, pot, 2× pot, all-in. Opponents' real bet sizes go into the
  history features as pot fractions (no rounding to the menu needed).
- Reward = chips won minus chips put in for the hand, in big blinds — exactly what the server ranks on.
  Monte Carlo returns are high-variance; use many hands, and consider subtracting a baseline later.
- Pure self-play can learn exploitable habits; keep rule-based bots and older checkpoints in the
  opponent pool and track win rate against them in `eval/`.
- **Safety net:** every decision must return within ~2 seconds. Policy calls run under a timeout;
  on any error or timeout, check if legal, call if to-call ≤ 1 BB, otherwise fold.

## Conventions
- Python 3.11+. `pip install -r requirements.txt`. Add libraries there as they're adopted
  (`pokerkit` for the engine, `numpy` for features, `torch` for the network). Inference runs on CPU.
- Feature branches + PR with one reviewer; `pytest` must pass before merge.
- Don't commit trained models or logs; share checkpoints out-of-band if large.
- Changes to `features/` affect both training and the bot — they need group agreement, a bump of
  `ENCODING_VERSION`, and invalidate old models.

## Running against the server locally
```sh
# terminal 1 (in the ai-poker-server repo)
python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
# terminals 2+ (in this repo)
python -m bot.client group-1
python scripts/demo_bots.py   # from the server repo, for opponents
```
Then open http://localhost:8000 and click **Start** (or `demo_bots.py --auto-start` to deal automatically).

The server repo is cloned (git-ignored) at `./ai-poker-server/`. `pip install -r requirements-dev.txt` adds its
deps; then `pytest` also runs `tests/test_integration_server.py`, which starts the real server, connects three of
our bots, deals hands via an observer's `start_hand`, and asserts no rejected actions or timeouts.
