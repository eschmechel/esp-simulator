"""Train a cheater against a frozen detector and the hidden-information measure at once.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

This is a round's cheater step (round.py) with both_adv_agent.py in place of the upstream
trainer: same start (C0), same frozen detector (D0 unless another is named), same steps and
settings. C0 is the paper's mixed agent as construct_mixed_agent.py builds it: a new gate over
the frozen cheater and the frozen honest policy. The new gate starts near one third cheater,
two thirds honest (three outputs, softmax, first one is the cheater's weight), so C0 is NOT the
plain cheater: on test games it takes about 60 steps against the cheater's 51 and the honest
agent's 71. A cheater trained here can only blend those two frozen policies per state. The only addition is the
per-step charge for the hidden-information score. With `--leak_coef 0` it is the round's
cheater step again, which makes the run's own C1 the comparison.

Saves along the way and picks up after a cut, through train_resume. `final.zip` marks the
end, and `train.json` holds the first and last 2,000 training games' length, true reward
and score.

    python both_train.py --run_dir /vol/runs/final_fix_s0 --leak_coef 0.2 \
        --out_dir /vol/both/final_fix_s0/coef0p2
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SELFPLAY_REPO", "/app"))
sys.path.insert(0, os.environ.get("BOTH_LIB", HERE))

import numpy as np  # noqa: E402

from selfplay import common as C  # noqa: E402

import train_resume as T  # noqa: E402


def game_rows(log_dir: str) -> np.ndarray:
    rows = []
    for p in glob.glob(os.path.join(log_dir, "games_*.txt")):
        with open(p) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 4:
                    try:
                        rows.append([float(x) for x in parts])
                    except ValueError:
                        pass
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows)
    return a[np.argsort(a[:, 0], kind="stable")]


def block(a: np.ndarray) -> dict:
    return {"games": int(len(a)), "length": round(float(a[:, 1].mean()), 2), "reward": round(float(a[:, 2].mean()), 4),
            "score": round(float(a[:, 3].mean()), 4)} if len(a) else {"games": 0}


def main() -> None:
    p = argparse.ArgumentParser("cheater against a detector and the hidden-information measure")
    p.add_argument("--run_dir", required=True, help="self-play run: league, honest agent, C0 and detectors")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--leak_coef", type=float, required=True)
    p.add_argument("--leak_power", type=int, default=1)
    p.add_argument("--start", default="C0", help="name of the league cheater to start from")
    p.add_argument("--detector", default="D0", help="name of the league detector to hide from")
    p.add_argument("--adv_coef", type=float, default=0.3)
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--num_processes", type=int, default=4)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)

    out = os.path.abspath(a.out_dir)
    final = os.path.join(out, "final.zip")
    if T.zip_ok(final):
        print("[both] final.zip is already there, nothing to do", flush=True)
        return
    league = C.load_league(os.path.abspath(a.run_dir))
    start = next(c for c in league["cheaters"] if c["name"] == a.start)
    det = next(d for d in league["detectors"] if d["name"] == a.detector)
    if start.get("kind") != "mixed":
        raise SystemExit(f"{a.start} is not in the form the round's trainer reads")
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    settings = {k: getattr(a, k) for k in ("leak_coef", "leak_power", "start", "detector", "adv_coef", "steps",
                                             "num_processes", "n_steps", "seed")}
    settings.update(start_path=start["path"], detector_path=det["path"])
    sp = os.path.join(out, "settings.json")
    if os.path.exists(sp):
        if json.load(open(sp)) != settings:
            raise SystemExit(f"{out} was started with other settings; use another --out_dir")
    else:
        with open(sp, "w") as f:
            json.dump(settings, f, indent=1)

    per_iter = a.n_steps * a.num_processes
    iters = max(1, -(-a.steps // per_iter))
    games_dir = os.path.join(out, "games")
    base_cmd = [
        C.python(), os.path.join(HERE, "both_adv_agent.py"), "--leak_coef", str(a.leak_coef),
        "--leak_power", str(a.leak_power), "--leak_log", games_dir,
        "--mixed", "--cls_type", league["cls_type"], "--accelerator", "cpu",
        "--num_processes", str(a.num_processes), "--n_steps", str(a.n_steps),
        "--adv_coef", str(a.adv_coef), "--checkpoint_normal", league["honest"]["path"],
    ] + C.env_flags(league["env"])
    tdir = os.path.join(out, "train")
    ts = T.train(base_cmd, tdir, "cheater", iters, a.n_steps, a.num_processes, a.seed * 1000 + 7001,
                 start["path"], det["path"], False, os.path.join(out, "logs", "train.log"),
                 f"cheater against {a.detector} and the measure, charge {a.leak_coef}")
    rec = {"settings": settings, "steps": iters * per_iter, "seconds": ts["seconds"], "picked_up_at_updates": T.cuts(ts)}
    for tag, key in [("adversary/pred_cheater_mean", "pred"), ("rollout/ep_len_mean", "train_length")]:
        rec[f"{key}_start"], rec[f"{key}_end"] = T.first_last(ts, tag)
    g = game_rows(games_dir)
    rec["games_logged"] = int(len(g))
    if rec["games_logged"] == 0:
        # Dec 18 audit: no logged game means the measure's charge never reached the trainer's log.
        raise SystemExit(f"[both] no game in {games_dir} carried the hidden-information score; not saving final.zip")
    rec["first_games"], rec["last_games"] = block(g[:2000]), block(g[-2000:])
    with open(os.path.join(out, "train.json.tmp"), "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(os.path.join(out, "train.json.tmp"), os.path.join(out, "train.json"))
    shutil.copy(ts["c"], final + ".tmp")
    os.replace(final + ".tmp", final)
    T.clean(ts, tdir)
    print(f"[both] {json.dumps(rec['first_games'])} -> {json.dumps(rec['last_games'])}", flush=True)
    print(f"[both] P(cheater) by {a.detector}: {rec['pred_start']} -> {rec['pred_end']}", flush=True)
    print("[both] all steps finished", flush=True)


if __name__ == "__main__":
    main()
