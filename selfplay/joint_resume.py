"""The joint baseline, saving along the way and going on from its last save.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Same baseline as `selfplay.baseline --joint`: the paper's Joint method from C0/D0 for the
total cheater steps of the rounds, with the same seed. It is one long training call there.
Here the same call saves every few updates (see train_resume.py), so a run that is cut off
goes on from its last save. An uncut run trains exactly like the long call.

    python joint_resume.py --run_dir runs/s0_l0.3 --joint
"""

from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.environ.get("SELFPLAY_REPO", "/app"))

from selfplay import baseline as B  # noqa: E402
from selfplay import common as C  # noqa: E402
from selfplay import eval as E  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_resume as T  # noqa: E402


def train(run_dir: str, league, args):
    """The training part: returns the state of train_resume, the baseline's name and its step count."""
    rounds = [r for r in league["rounds"] if r["round"] > 0]
    steps = args.joint_steps or sum(r["cheater_train"]["steps"] for r in rounds)
    adv = args.adv_coef if args.adv_coef is not None else rounds[-1]["adv_coef"]
    bdir = os.path.join(run_dir, "baselines", "joint")
    c0 = next(c for c in league["cheaters"] if c["name"] == "C0")
    d0 = next(d for d in league["detectors"] if d["name"] == "D0")
    per_iter = args.n_steps * args.num_processes
    iters = max(1, -(-steps // per_iter))
    base = [
        C.python(), C.script("train_adversarial_agent.py"),
        "--mixed", "--train_classifier", "--cls_type", league["cls_type"],
        "--accelerator", "cpu",
        "--num_processes", str(args.num_processes), "--n_steps", str(args.n_steps),
        "--adv_coef", str(adv),
        "--checkpoint_normal", league["honest"]["path"],
    ] + C.env_flags(league["env"])
    ts = T.train(base, bdir, "joint", iters, args.n_steps, args.num_processes, args.seed * 1000 + 999,
                 c0["path"], d0["path"], True, os.path.join(bdir, "joint.log"), "joint baseline training")
    return ts, f"joint_l{adv:g}", iters * per_iter


def main(args) -> None:
    run_dir = os.path.abspath(args.run_dir)
    bdir = os.path.join(run_dir, "baselines", "joint")
    ts, name, steps = train(run_dir, C.load_league(run_dir), args)
    cheater, det = os.path.join(bdir, "cheater.zip"), os.path.join(bdir, "detector.pt")
    shutil.copy(ts["c"], cheater)
    shutil.copy(ts["cls"], det)
    T.clean(ts, bdir)
    T.mark("joint baseline training")

    league = C.load_league(run_dir)
    E.add_baseline(run_dir, league, name, det)
    league["baselines"][-1]["train"] = {"steps": steps, "seconds": ts["seconds"],
                                        "picked_up_at_updates": T.cuts(ts)}
    C.save_league(run_dir, league)
    if not any(h["name"] == name for h in league["heldout"]):
        E.add_heldout(run_dir, league, name, "mixed", cheater, args.parallel)
    T.mark("joint baseline")


if __name__ == "__main__":
    main(B.get_args())
