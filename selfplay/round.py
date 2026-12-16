"""Run self-play rounds: cheater step, data step, detector step, snapshot.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Each round k:
  1. Cheater step. C(k-1) trains against a frozen D(k-1) for --cheater_steps, using
     train_adversarial_agent.py --mixed without --train_classifier.
  2. Data step. Fresh games from C(k) on env seeds no earlier round used, plus the
     fixed test seeds for evaluation. Honest data stays the round 0 set.
  3. Detector step. D(k) warm-starts from D(k-1) on a cheater set that is
     (1 - pool_frac) C(k) games and pool_frac games sampled evenly from the pool
     (the pure cheater and every earlier round's cheater). Lowest val loss epoch kept.
  4. Snapshot. C(k) and D(k) go into league.json and a row goes into rounds.csv.

    python -m selfplay.round --run_dir runs/s0_l0.3 --rounds 3 --adv_coef 0.3 --cheater_steps 2000000
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import time

from selfplay import common as C
from selfplay import eval as E

ROUND_SEED_STRIDE = 100_000


def cheater_step(league, run_dir, k, args, log):
    rdir = os.path.join(run_dir, f"round_{k}")
    prev_c = next(c for c in league["cheaters"] if c["name"] == f"C{k - 1}")
    prev_d = next(d for d in league["detectors"] if d["name"] == f"D{k - 1}")
    per_iter = args.n_steps * args.num_processes
    iters = max(1, -(-args.cheater_steps // per_iter))  # ceil
    budget = iters * per_iter
    # The checkpoint callback fires during rollouts, before that iteration's update.
    # Firing on the first step of one extra rollout saves the weights after exactly
    # `iters` updates.
    freq = iters * args.n_steps + 1
    train_dir = os.path.join(rdir, "cheater_train")
    cmd = [
        C.python(), C.script("train_adversarial_agent.py"),
        "--mixed", "--cls_type", league["cls_type"],
        "--accelerator", args.accelerator,
        "--seed", str(args.seed * 1000 + k),
        "--num_processes", str(args.num_processes),
        "--n_steps", str(args.n_steps),
        "--adv_coef", str(args.adv_coef),
        "--adv_num_timesteps", str(budget + per_iter),
        "--checkpoint", prev_c["path"],
        "--checkpoint_normal", league["honest"]["path"],
        "--checkpoint_classifier", prev_d["path"],
        "--checkpoint_freq", str(freq),
        "--log_dir", train_dir,
        "--log_name", "cheater",
    ] + C.env_flags(league["env"])
    secs = C.run(cmd, os.path.join(rdir, "logs", "cheater.log"))
    out = os.path.join(rdir, "cheater.zip")
    shutil.copy(C.latest_sb3_checkpoint(train_dir), out)
    for z in glob.glob(os.path.join(train_dir, "**", "rl_model_*_steps.zip"), recursive=True):
        os.remove(z)

    def first_last(tag):
        vals = C.tb_scalars(train_dir, tag)
        return (vals[0][1], vals[-1][1]) if vals else (None, None)

    info = {"steps": budget, "seconds": round(secs, 1)}
    for tag, key in [
        ("adversary/pred_cheater_mean", "pred_cheater"),
        ("adversary/ap_classifier_mean", "train_ap"),
        ("rollout/ep_rew_mean", "train_reward"),
        ("rollout/ep_len_mean", "train_length"),
    ]:
        a, b = first_last(tag)
        info[f"{key}_start"], info[f"{key}_end"] = a, b
    log(f"cheater C{k}: D{k - 1} mean P(cheat) {info['pred_cheater_start']} -> {info['pred_cheater_end']}")
    return out, info


def data_step(league, run_dir, k, path, args):
    rdir = os.path.join(run_dir, f"round_{k}")
    base = k * ROUND_SEED_STRIDE
    if args.games_train + args.games_val > ROUND_SEED_STRIDE:
        raise SystemExit("games_train + games_val must fit in one round's seed block")
    tr = C.claim_seeds(league, f"round_{k}_train", base, args.games_train)
    va = C.claim_seeds(league, f"round_{k}_val", base + args.games_train, args.games_val)
    te = tuple(league["seed_ranges"]["test"])
    logp = os.path.join(rdir, "logs", "gendata.log")
    return {
        split: C.gen_data("mixed", path, rng, os.path.join(rdir, "data", f"C{k}_{split}.npy"),
                          league["env"], logp, args.parallel)
        for split, rng in [("train", tr), ("val", va), ("test", te)]
    }


def detector_step(league, run_dir, k, new_data, args, log):
    rdir = os.path.join(run_dir, f"round_{k}")
    pool = [c for c in league["cheaters"] if c.get("in_pool") and "train" in c["data"]]
    sets = {}
    for split, n_total in [("train", args.games_train), ("val", args.games_val)]:
        n_pool = int(round(n_total * args.pool_frac)) if pool else 0
        n_new = n_total - n_pool
        sources = [(new_data[split], n_new)]
        for i, c in enumerate(pool):
            share = n_pool // len(pool) + (1 if i < n_pool % len(pool) else 0)
            sources.append((c["data"][split], share))
        sets[split] = C.subsample_concat(
            sources, os.path.join(rdir, "data", f"detector_esp_{split}.npy"), seed=args.seed * 1000 + k
        )
    prev_d = next(d for d in league["detectors"] if d["name"] == f"D{k - 1}")
    out = os.path.join(rdir, "detector.ckpt")
    info = C.train_detector(
        {
            "normal_train": league["honest"]["data"]["train"],
            "normal_val": league["honest"]["data"]["val"],
            "esp_train": sets["train"],
            "esp_val": sets["val"],
        },
        out,
        os.path.join(rdir, "detector_train"),
        league["env"],
        max_epochs=args.det_max_epochs,
        init_ckpt=prev_d["path"],
        accelerator=args.det_accelerator,
        seed=args.seed * 1000 + k,
        cls_type=league["cls_type"],
    )
    info["pool"] = [c["name"] for c in pool]
    info["pool_frac"] = args.pool_frac
    log(f"detector D{k}: best epoch {info['best_epoch']} of {info['epochs_run']}, val loss {info['best_val_loss']:.4f}")
    # The mixed sets are only inputs; the per-cheater files stay.
    for split in sets.values():
        for suffix in ["", "_traj_len", "_total_rew"]:
            p = split.replace(".npy", f"{suffix}.npy")
            if os.path.exists(p):
                os.remove(p)
    return out, info


def main(args: argparse.Namespace) -> None:
    run_dir = os.path.abspath(args.run_dir)
    league = C.load_league(run_dir)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(os.path.join(run_dir, "selfplay.log"), "a") as f:
            f.write(line + "\n")

    for _ in range(args.rounds):
        k = max(r["round"] for r in league["rounds"]) + 1
        if os.path.exists(os.path.join(run_dir, f"round_{k}")):
            raise SystemExit(f"round_{k} exists but is not in league.json; move it aside and rerun")
        log(f"round {k}: lambda {args.adv_coef}, cheater {args.cheater_steps} steps")
        t0 = time.time()
        c_path, c_info = cheater_step(league, run_dir, k, args, log)
        data = data_step(league, run_dir, k, c_path, args)
        d_path, d_info = detector_step(league, run_dir, k, data, args, log)
        league["cheaters"].append(
            {"name": f"C{k}", "round": k, "kind": "mixed", "path": c_path, "in_pool": True, "data": data}
        )
        league["detectors"].append({"name": f"D{k}", "round": k, "path": d_path, "train": d_info})
        league["rounds"].append(
            {
                "round": k,
                "cheater": f"C{k}",
                "detector": f"D{k}",
                "adv_coef": args.adv_coef,
                "cheater_train": c_info,
                "seconds": round(time.time() - t0, 1),
            }
        )
        C.save_league(run_dir, league)
        row = E.write_round_metrics(run_dir, league, k)
        log(
            f"round {k} done in {(time.time() - t0) / 60:.1f} min: "
            f"D{k} vs C{k} AP {row['ap_vs_new']:.3f}, D{k - 1} vs C{k} AP {row['ap_prev_vs_new']:.3f}, "
            f"rel reward {row['rel_reward']:.3f}, omega {row['omega_mean']:.3f}"
        )
    E.write_crossplay(run_dir, league)


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Part B self-play rounds")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--adv_coef", type=float, default=0.3, help="lambda")
    p.add_argument("--cheater_steps", type=int, default=2_000_000)
    p.add_argument("--num_processes", type=int, default=4)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--games_train", type=int, default=10000)
    p.add_argument("--games_val", type=int, default=2000)
    p.add_argument("--pool_frac", type=float, default=0.5)
    p.add_argument("--det_max_epochs", type=int, default=15)
    p.add_argument("--det_accelerator", default="cpu")
    p.add_argument("--accelerator", default="cpu", help="for PPO")
    p.add_argument("--parallel", type=int, default=4, help="gendata processes per data file")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(get_args())
