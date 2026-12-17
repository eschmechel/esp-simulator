"""Self-play rounds that pick up inside a round after an interruption.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Same rounds as `selfplay.round`, same steps, same seeds, same files. The difference is a
small `progress.json` in the round's folder. It records each part as it finishes: the
cheater step, each data file, the detector step. When a rented machine is taken back in
the middle of a round and the job runs again, finished parts are checked and reused, and
only the part that was cut off is redone. Leftovers of that part are moved aside, never
deleted. Cheater training saves along the way (see train_resume.py), so a cut there costs
the minutes since its last save, not the whole step.

A part is reused only if its files pass a check: the cheater file is a whole zip, each data
file loads and has one row per game. Settings are stored too, and a round started with other
settings is refused.

    python round_resume.py --run_dir runs/s0_l0.3 --rounds 3 --adv_coef 0.3 --cheater_steps 2000000
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
import zipfile

sys.path.insert(0, os.environ.get("SELFPLAY_REPO", "/app"))

import numpy as np  # noqa: E402

from selfplay import common as C  # noqa: E402
from selfplay import eval as E  # noqa: E402
from selfplay import round as R  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_resume as T  # noqa: E402

KEYS = ["adv_coef", "cheater_steps", "num_processes", "n_steps", "games_train", "games_val",
        "pool_frac", "det_max_epochs", "seed"]
SIDES = ["", "_traj_len", "_total_rew"]


def mark(text: str) -> None:
    # The supervisor reads these lines as progress.
    print(f"[chain] finished: {text}", flush=True)


def save(path: str, st: dict) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(st, f, indent=1)
    os.replace(path + ".tmp", path)


def aside(rdir: str, paths: list[str], stamp: str) -> None:
    for p in paths:
        if os.path.exists(p):
            dst = os.path.join(rdir, f"aside_{stamp}", os.path.relpath(p, rdir))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            print(f"[chain] moving leftover {p} to {dst}", flush=True)
            os.rename(p, dst)


def zip_ok(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def data_ok(path: str, games: int) -> bool:
    try:
        return all(len(np.load(path.replace(".npy", f"{s}.npy"), mmap_mode="r")) == games for s in SIDES)
    except Exception:
        return False


def cheater_step(league, run_dir, k, args, log):
    """`selfplay.round.cheater_step` with saves along the way: same call, same seed, same result when uncut."""
    rdir = os.path.join(run_dir, f"round_{k}")
    prev_c = next(c for c in league["cheaters"] if c["name"] == f"C{k - 1}")
    prev_d = next(d for d in league["detectors"] if d["name"] == f"D{k - 1}")
    per_iter = args.n_steps * args.num_processes
    iters = max(1, -(-args.cheater_steps // per_iter))  # ceil
    train_dir = os.path.join(rdir, "cheater_train")
    base = [
        C.python(), C.script("train_adversarial_agent.py"),
        "--mixed", "--cls_type", league["cls_type"],
        "--accelerator", args.accelerator,
        "--num_processes", str(args.num_processes),
        "--n_steps", str(args.n_steps),
        "--adv_coef", str(args.adv_coef),
        "--checkpoint_normal", league["honest"]["path"],
    ] + C.env_flags(league["env"])
    ts = T.train(base, train_dir, "cheater", iters, args.n_steps, args.num_processes, args.seed * 1000 + k,
                 prev_c["path"], prev_d["path"], False, os.path.join(rdir, "logs", "cheater.log"),
                 f"round {k} cheater training")
    out = os.path.join(rdir, "cheater.zip")
    shutil.copy(ts["c"], out)
    T.clean(ts, train_dir)
    info = {"steps": iters * per_iter, "seconds": ts["seconds"]}
    for tag, key in [
        ("adversary/pred_cheater_mean", "pred_cheater"),
        ("adversary/ap_classifier_mean", "train_ap"),
        ("rollout/ep_rew_mean", "train_reward"),
        ("rollout/ep_len_mean", "train_length"),
    ]:
        info[f"{key}_start"], info[f"{key}_end"] = T.first_last(ts, tag)
    if T.cuts(ts):
        info["picked_up_at_updates"] = T.cuts(ts)
    log(f"cheater C{k}: D{k - 1} mean P(cheat) {info['pred_cheater_start']} -> {info['pred_cheater_end']}")
    return out, info


def data_step(league, rdir, k, c_path, args, st, st_path, stamp):
    """`selfplay.round.data_step`, one file at a time, skipping files that are already whole."""
    base = k * R.ROUND_SEED_STRIDE
    if args.games_train + args.games_val > R.ROUND_SEED_STRIDE:
        raise SystemExit("games_train + games_val must fit in one round's seed block")
    tr = C.claim_seeds(league, f"round_{k}_train", base, args.games_train)
    va = C.claim_seeds(league, f"round_{k}_val", base + args.games_train, args.games_val)
    te = tuple(league["seed_ranges"]["test"])
    done = st.setdefault("data", {})
    out = {}
    for split, rng in [("train", tr), ("val", va), ("test", te)]:
        path = os.path.join(rdir, "data", f"C{k}_{split}.npy")
        games = rng[1] - rng[0] + 1
        if done.get(split) == path and data_ok(path, games):
            print(f"[chain] round {k}: {split} data already whole, reusing it", flush=True)
        else:
            done.pop(split, None)
            aside(rdir, sorted(glob.glob(os.path.join(rdir, "data", f"C{k}_{split}*.npy"))), stamp)
            C.gen_data("mixed", c_path, rng, path, league["env"], os.path.join(rdir, "logs", "gendata.log"), args.parallel)
            if not data_ok(path, games):
                raise RuntimeError(f"{path} does not hold {games} games")
            done[split] = path
            save(st_path, st)
            mark(f"round {k} {split} data")
        out[split] = path
    return out


def main(args) -> None:
    run_dir = os.path.abspath(args.run_dir)
    league = C.load_league(run_dir)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(os.path.join(run_dir, "selfplay.log"), "a") as f:
            f.write(line + "\n")

    for _ in range(args.rounds):
        k = max(r["round"] for r in league["rounds"]) + 1
        rdir = os.path.join(run_dir, f"round_{k}")
        st_path = os.path.join(rdir, "progress.json")
        settings = {key: getattr(args, key) for key in KEYS}
        stamp = str(int(time.time()))
        if os.path.exists(st_path):
            with open(st_path) as f:
                st = json.load(f)
            if st.get("settings") != settings:
                raise SystemExit(f"round_{k} was started with other settings; move it aside and rerun")
            log(f"round {k}: picking up after an interruption")
        elif os.path.exists(rdir):
            raise SystemExit(f"round_{k} exists but is not in league.json; move it aside and rerun")
        else:
            os.makedirs(rdir)
            st = {"settings": settings, "seconds": 0.0}
            save(st_path, st)
            log(f"round {k}: lambda {args.adv_coef}, cheater {args.cheater_steps} steps")
        t0, before = time.time(), st.get("seconds", 0.0)

        def tick():
            st["seconds"] = round(before + time.time() - t0, 1)
            save(st_path, st)

        c = st.get("cheater")
        if c and zip_ok(c["path"]):
            c_path, c_info = c["path"], c["info"]
            print(f"[chain] round {k}: cheater step already finished, reusing {c_path}", flush=True)
        else:
            st.pop("cheater", None)
            st.pop("data", None)
            # Training that saved along the way goes on from its last save; anything else is a leftover.
            keep = T.has_progress(os.path.join(rdir, "cheater_train"))
            aside(rdir, [os.path.join(rdir, n) for n in ("cheater.zip", "data", "detector_train", "detector.ckpt")]
                  + ([] if keep else [os.path.join(rdir, "cheater_train"), os.path.join(rdir, "logs", "cheater.log")]), stamp)
            c_path, c_info = cheater_step(league, run_dir, k, args, log)
            if not zip_ok(c_path):
                raise RuntimeError(f"{c_path} is not a whole zip")
            st["cheater"] = {"path": c_path, "info": c_info}
            tick()
            mark(f"round {k} cheater step")

        data = data_step(league, rdir, k, c_path, args, st, st_path, stamp)
        tick()

        aside(rdir, [os.path.join(rdir, "detector_train"), os.path.join(rdir, "detector.ckpt")]
              + sorted(glob.glob(os.path.join(rdir, "data", "detector_esp_*.npy"))), stamp)
        d_path, d_info = R.detector_step(league, run_dir, k, data, args, log)
        tick()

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
                "seconds": st["seconds"],
            }
        )
        C.save_league(run_dir, league)
        row = E.write_round_metrics(run_dir, league, k)
        log(
            f"round {k} done in {st['seconds'] / 60:.1f} min: "
            f"D{k} vs C{k} AP {row['ap_vs_new']:.3f}, D{k - 1} vs C{k} AP {row['ap_prev_vs_new']:.3f}, "
            f"rel reward {row['rel_reward']:.3f}, omega {row['omega_mean']:.3f}"
        )
        mark(f"round {k}")
    E.write_crossplay(run_dir, league)


if __name__ == "__main__":
    main(R.get_args())
