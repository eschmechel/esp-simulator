"""Baselines for the held-out test.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

  --matched   A compute-matched normal detector: warm start from D0, the same number of
              cheater games and detector epochs as all self-play rounds combined, but every
              game from the pure cheater. Without it a self-play win could just be more training.
  --joint     The paper's Joint method from C0/D0 for the same total cheater steps as the
              rounds. Its detector becomes a baseline and its cheater a held-out cheater.
              For the real run, register Part A's Joint checkpoints with selfplay.eval
              --add_baseline / --add_heldout instead of rerunning this.

    python -m selfplay.baseline --run_dir runs/s0_l0.3 --matched --joint
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil

import numpy as np

from selfplay import common as C
from selfplay import eval as E

BASELINE_SEED_BASE = 5_000_000


def matched(run_dir, league, args):
    rounds = [r for r in league["rounds"] if r["round"] > 0]
    if not rounds:
        raise SystemExit("run some rounds first")
    dets = {d["name"]: d for d in league["detectors"]}
    n_games = sum(
        len(np.load(c["data"]["train"], mmap_mode="r"))
        for c in league["cheaters"] if c.get("round") and c["round"] > 0
    )
    epochs = sum(dets[r["detector"]]["train"]["epochs_run"] for r in rounds)
    bdir = os.path.join(run_dir, "baselines", "matched")
    pure = next(c for c in league["cheaters"] if c["name"] == "pure")
    tr = C.claim_seeds(league, "matched_train", BASELINE_SEED_BASE, n_games)
    logp = os.path.join(bdir, "gendata.log")
    train = C.gen_data("pure", pure["path"], tr, os.path.join(bdir, "pure_train.npy"), league["env"], logp, args.parallel)
    out = os.path.join(bdir, "detector.ckpt")
    info = C.train_detector(
        {
            "normal_train": league["honest"]["data"]["train"],
            "normal_val": league["honest"]["data"]["val"],
            "esp_train": train,
            "esp_val": pure["data"]["val"],
        },
        out,
        os.path.join(bdir, "detector_train"),
        league["env"],
        max_epochs=epochs,
        init_ckpt=dets["D0"]["path"],
        accelerator=args.det_accelerator,
        seed=args.seed,
        cls_type=league["cls_type"],
    )
    print(f"[selfplay] matched baseline: {n_games} pure games, {epochs} epochs, best epoch {info['best_epoch']}")
    C.save_league(run_dir, league)
    E.add_baseline(run_dir, league, "matched_pure", out)
    league["baselines"][-1]["train"] = info
    C.save_league(run_dir, league)


def joint(run_dir, league, args):
    rounds = [r for r in league["rounds"] if r["round"] > 0]
    steps = args.joint_steps or sum(r["cheater_train"]["steps"] for r in rounds)
    adv = args.adv_coef if args.adv_coef is not None else rounds[-1]["adv_coef"]
    bdir = os.path.join(run_dir, "baselines", "joint")
    c0 = next(c for c in league["cheaters"] if c["name"] == "C0")
    d0 = next(d for d in league["detectors"] if d["name"] == "D0")
    per_iter = args.n_steps * args.num_processes
    iters = max(1, -(-steps // per_iter))
    cmd = [
        C.python(), C.script("train_adversarial_agent.py"),
        "--mixed", "--train_classifier", "--cls_type", league["cls_type"],
        "--accelerator", "cpu", "--seed", str(args.seed * 1000 + 999),
        "--num_processes", str(args.num_processes), "--n_steps", str(args.n_steps),
        "--adv_coef", str(adv), "--adv_num_timesteps", str(iters * per_iter + per_iter),
        "--checkpoint", c0["path"], "--checkpoint_normal", league["honest"]["path"],
        "--checkpoint_classifier", d0["path"],
        "--checkpoint_freq", str(iters * args.n_steps + 1),
        "--log_dir", bdir, "--log_name", "joint",
    ] + C.env_flags(league["env"])
    C.run(cmd, os.path.join(bdir, "joint.log"))
    cheater = os.path.join(bdir, "cheater.zip")
    shutil.copy(C.latest_sb3_checkpoint(bdir), cheater)
    cls = sorted(glob.glob(os.path.join(bdir, "**", "classifier_*_steps.pt"), recursive=True),
                 key=lambda p: int(p.rsplit("_", 2)[-2]))[-1]
    det = os.path.join(bdir, "detector.pt")
    shutil.copy(cls, det)
    for z in glob.glob(os.path.join(bdir, "joint_*", "*_steps.*")):
        os.remove(z)
    E.add_baseline(run_dir, league, f"joint_l{adv:g}", det)
    E.add_heldout(run_dir, league, f"joint_l{adv:g}", "mixed", cheater, args.parallel)


def main(args):
    run_dir = os.path.abspath(args.run_dir)
    league = C.load_league(run_dir)
    if args.matched:
        matched(run_dir, league, args)
    if args.joint:
        joint(run_dir, C.load_league(run_dir), args)


def get_args():
    p = argparse.ArgumentParser("Part B baselines")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--joint_steps", type=int, default=0, help="default: total cheater steps of all rounds")
    p.add_argument("--adv_coef", type=float, default=None, help="default: the rounds' lambda")
    p.add_argument("--num_processes", type=int, default=4)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--det_accelerator", default="cpu")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    main(get_args())
