"""Training entry point: run DMC self-play in parallel and save model checkpoints to results/checkpoints/.

Run:    python -m training.train --max-minutes 60          # stops itself in time (finishes the last eval + save)
Quick:  python -m training.train --iters 3 --hands-per-iter 2000 --workers 4 --eval-deals 100
Resume: python -m training.train --resume results/checkpoints/latest.pt

Each iteration, --workers processes (training/parallel.py) play --hands-per-iter hands with the current network
against rule bots and older snapshots, while the learner (GPU) trains on the previous iteration's samples. Then the
new weights go to the workers. Every --snapshot-every iterations the network joins the old-opponent pool.

Evaluation (every --eval-every iterations) is PAIRED: --eval-deals fixed deals, each played once per seat at the
class-style 6-handed table (station, station, tag, lag, rock), by the network and by the `tag` rule bot (computed
once), with all-in hands scored by expected pot share. "vs tag" = network minus tag in mbb/hand, with a 95% CI;
most card luck cancels. best.pt is replaced only when the lower end of that CI beats the best so far, so a lucky
evaluation can't promote a worse model. latest.pt is saved every --checkpoint-every iterations and at the end.
Log: results/logs/train_<run>.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import time
from pathlib import Path

import torch

from eval.match import paired_score
from training.dmc import Learner, PoolConfig, ReplayBuffer
from training.model import DEFAULT_HIDDEN, QNetwork, load_checkpoint, save_checkpoint
from training.parallel import WorkerPool

RESULTS = Path(__file__).resolve().parent.parent / "results"
EVAL_DEAL_OFFSET = 10_000_000  # eval deals never coincide with anything else seeded by small numbers


def epsilon_at(it: int, start: float, end: float, decay_iters: int) -> float:
    if decay_iters <= 0:
        return end
    return end + (start - end) * max(0.0, 1 - it / decay_iters)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=100_000, help="upper bound; --max-minutes usually stops first")
    parser.add_argument("--max-minutes", type=float, default=None, help="wall-clock budget for the whole run")
    parser.add_argument("--hands-per-iter", type=int, default=30_000)
    parser.add_argument("--workers", type=int, default=max(1, min(18, (os.cpu_count() or 2) - 4)))
    parser.add_argument("--tables", type=int, default=64, help="hands played at once inside each worker")
    parser.add_argument("--chunk", type=int, default=500, help="hands per work item")
    parser.add_argument("--hidden", type=int, nargs="+", default=list(DEFAULT_HIDDEN))
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--buffer", type=int, default=1_000_000, help="replay buffer capacity (samples)")
    parser.add_argument("--reuse", type=float, default=2.0, help="average times each new sample is trained on")
    parser.add_argument("--eps-start", type=float, default=0.2)
    parser.add_argument("--eps-end", type=float, default=0.03)
    parser.add_argument("--eps-decay-iters", type=int, default=150)
    parser.add_argument("--p-self", type=float, default=0.4)
    parser.add_argument("--p-rule", type=float, default=0.4)
    parser.add_argument("--p-old", type=float, default=0.2)
    parser.add_argument("--rule-samples", type=int, default=50)
    parser.add_argument("--reward", choices=("chips", "bust", "log"), default="chips")
    parser.add_argument("--bust-penalty", type=float, default=50.0, help="big blinds, for --reward bust")
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--max-old", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-deals", type=int, default=4000, help="deals per evaluation (x6 seats)")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="learner device")
    parser.add_argument("--out", default=str(RESULTS / "checkpoints"))
    parser.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"), help="name for the log file")
    parser.add_argument("--resume", default=None, help="checkpoint to continue from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fresh-best", action="store_true",
                        help="with --resume: start the best.pt comparison over (e.g. after a rules/training change)")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    deadline = started + args.max_minutes * 60 if args.max_minutes else math.inf
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    start_iter, best_lower = 0, -math.inf
    if args.resume:
        model, meta = load_checkpoint(args.resume, args.device)
        start_iter, best_lower = meta.get("iteration", 0), meta.get("best_lower", -math.inf)
        if args.fresh_best:
            best_lower = -math.inf
        print(f"Resumed from {args.resume} at iteration {start_iter}")
    else:
        model = QNetwork(args.hidden).to(args.device)
    model.eval()

    config = PoolConfig(p_self=args.p_self, p_rule=args.p_rule, p_old=args.p_old, rule_samples=args.rule_samples,
                        reward=args.reward, bust_penalty_bb=args.bust_penalty)
    pool = WorkerPool(args.workers, config, model.hidden, args.max_old, n_tables=args.tables, seed=args.seed)
    pool.set_current(model.state_dict())
    learner = Learner(model, lr=args.lr, batch_size=args.batch_size, device=args.device)
    buffer = ReplayBuffer(args.buffer, seed=args.seed)

    log_path = RESULTS / "logs" / f"train_{args.run}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["iter", "minutes", "total_hands", "epsilon", "samples", "hands_per_s", "loss", "train_mbb",
              "vs_tag_mbb", "vs_tag_ci", "model_mbb", "tag_mbb", "best"]
    log_file = open(log_path, "a", newline="")
    log = csv.DictWriter(log_file, fieldnames=fields)
    if log_path.stat().st_size == 0:
        log.writeheader()

    eval_deals = range(EVAL_DEAL_OFFSET, EVAL_DEAL_OFFSET + args.eval_deals)
    t0 = time.perf_counter()
    baseline = pool.play_deals("tag", eval_deals) if args.eval_deals else None
    print(f"Training: learner on {args.device}, {args.workers} workers; tag baseline on {args.eval_deals} deals "
          f"in {time.perf_counter() - t0:.0f}s; log: {log_path}", flush=True)

    def evaluate():
        return paired_score(pool.play_deals("model", eval_deals), baseline)

    total_hands, pending_updates, it, iter_seconds, eval_seconds = 0, 0, start_iter, None, 0.0
    try:
        while it < start_iter + args.iters:
            # Stop early enough to finish one more iteration, a final eval and the save inside the budget.
            remaining = deadline - time.perf_counter()
            if iter_seconds is not None and remaining < iter_seconds + eval_seconds + 15:
                print("Time budget reached; stopping.", flush=True)
                break
            it += 1
            t_iter = time.perf_counter()
            eps = epsilon_at(it, args.eps_start, args.eps_end, args.eps_decay_iters)
            updates = pending_updates
            x, y, stats, loss = pool.collect(args.hands_per_iter, eps, args.chunk,
                                             during=lambda: learner.train(buffer, updates))
            buffer.add(x, y)
            pending_updates = math.ceil(len(x) * args.reuse / args.batch_size)
            pool.set_current(model.state_dict())  # the network trained during this collection
            total_hands += stats.hands
            play_seconds = time.perf_counter() - t_iter

            row = {"iter": it, "total_hands": total_hands, "epsilon": round(eps, 4), "samples": len(x),
                   "hands_per_s": round(stats.hands / play_seconds), "loss": round(loss, 2) if loss == loss else "",
                   "train_mbb": round(stats.learner_mbb_per_hand)}
            line = (f"it {it:4d}  {total_hands / 1e6:6.2f}M hands  {row['hands_per_s']:5d}/s  eps {eps:.3f}  "
                    f"loss {loss:7.1f}  train {row['train_mbb']:+6d} mbb/h")
            if it % args.snapshot_every == 0:
                pool.add_snapshot()
            evaluated = False
            if args.eval_deals and it % args.eval_every == 0:
                t_eval = time.perf_counter()
                s = evaluate()
                eval_seconds, evaluated = time.perf_counter() - t_eval, True
                row.update(vs_tag_mbb=round(s.diff_mbb), vs_tag_ci=round(s.ci95), model_mbb=round(s.candidate_mbb),
                           tag_mbb=round(s.baseline_mbb))
                line += f"  | vs tag {s.diff_mbb:+6.0f} +/- {s.ci95:.0f}  (model {s.candidate_mbb:+.0f})"
                if s.lower_bound > best_lower:
                    best_lower = s.lower_bound
                    save_checkpoint(out / "best.pt", model, iteration=it, best_lower=best_lower,
                                    vs_tag_mbb=s.diff_mbb, vs_tag_ci=s.ci95, total_hands=total_hands)
                    row["best"] = 1
                    line += "  BEST"
            if it % args.checkpoint_every == 0:
                save_checkpoint(out / "latest.pt", model, iteration=it, best_lower=best_lower)
            iter_seconds = time.perf_counter() - t_iter - (eval_seconds if evaluated else 0)
            row["minutes"] = round((time.perf_counter() - started) / 60, 2)
            log.writerow(row)
            log_file.flush()
            print(line, flush=True)
    except KeyboardInterrupt:
        print("Interrupted.", flush=True)
    finally:
        save_checkpoint(out / "latest.pt", model, iteration=it, best_lower=best_lower)
        if args.eval_deals and it > start_iter:
            try:
                s = evaluate()
                print(f"Final: {total_hands / 1e6:.2f}M hands in {(time.perf_counter() - started) / 60:.1f} min; "
                      f"latest vs tag {s.diff_mbb:+.0f} +/- {s.ci95:.0f} mbb/h (model {s.candidate_mbb:+.0f}, "
                      f"tag {s.baseline_mbb:+.0f}); best.pt lower bound {best_lower:+.0f}", flush=True)
                if s.lower_bound > best_lower:
                    save_checkpoint(out / "best.pt", model, iteration=it, best_lower=s.lower_bound,
                                    vs_tag_mbb=s.diff_mbb, vs_tag_ci=s.ci95, total_hands=total_hands)
                    print("Final model is the new best.pt", flush=True)
            except Exception as exc:
                print(f"Final evaluation failed: {exc}", flush=True)
        pool.close()
        log_file.close()


if __name__ == "__main__":
    main()
