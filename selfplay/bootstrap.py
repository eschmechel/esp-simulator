"""Round 0: register the Part A agents and detector in a new league.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Point it at the Part A seed 0 files and it writes runs/<run_id>/league.json. Anything
missing is made here: the mixed agent C0 (construct_mixed_agent.py), the honest and pure
cheater data (gendata_classifier.py) and the detector D0 (train_classifier.py).

    python -m selfplay.bootstrap --run_dir runs/s0_l0.3 \
        --honest output/honest_s0_1/rl_model_32800000_steps.zip \
        --pure output/cheater_s0_1/rl_model_32800000_steps.zip \
        --mixed output/mixed_s0_1/rl_model_mixed.zip \
        --detector output/cls_s0/lightning_logs/version_1/checkpoints/epoch=7-step=20000.ckpt \
        --data_dir output/data_s0
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import shutil

from selfplay import common as C


def main(args: argparse.Namespace) -> None:
    run_dir = os.path.abspath(args.run_dir)
    if os.path.exists(C.league_path(run_dir)) and not args.force:
        raise SystemExit(f"{C.league_path(run_dir)} exists, pass --force to overwrite")
    os.makedirs(run_dir, exist_ok=True)
    r0 = os.path.join(run_dir, "round_0")
    env = C.env_from_args(args)
    logs = os.path.join(r0, "logs")

    league = {
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "env": env,
        "seed": args.seed,
        "cls_type": "trajectory",
        "seed_ranges": {},
        "honest": {},
        "cheaters": [],
        "detectors": [],
        "heldout": [],
        "rounds": [],
    }

    n_tr, n_va, n_te = args.games_train, args.games_val, args.games_test
    tr = C.claim_seeds(league, "base_train", C.HONEST_TRAIN[0], n_tr)
    va = C.claim_seeds(league, "base_val", C.HONEST_VAL[0], n_va)
    te = C.claim_seeds(league, "test", C.TEST[0], n_te)

    def data_file(kind: str, split: str) -> str:
        label = "noncheater" if kind == "honest" else "cheater"
        if args.data_dir:
            p = os.path.join(args.data_dir, f"{split}_{label}.npy")
            if os.path.exists(p):
                return os.path.abspath(p)
        return ""

    def make(kind, ckpt, split, rng, name):
        existing = data_file(kind, split) if kind in ("honest", "pure") else ""
        if existing:
            return existing
        out = os.path.join(r0, "data", f"{name}_{split}.npy")
        return C.gen_data(kind, ckpt, rng, out, env, os.path.join(logs, f"gendata_{name}.log"), args.parallel)

    honest = os.path.abspath(args.honest)
    pure = os.path.abspath(args.pure)
    league["honest"] = {
        "path": honest,
        "data": {s: make("honest", honest, s, r, "honest") for s, r in [("train", tr), ("val", va), ("test", te)]},
    }
    league["cheaters"].append(
        {
            "name": "pure",
            "round": None,
            "kind": "pure",
            "path": pure,
            "in_pool": True,
            "data": {s: make("pure", pure, s, r, "pure") for s, r in [("train", tr), ("val", va), ("test", te)]},
        }
    )

    # C0: the mixed agent, built if not given.
    if args.mixed:
        mixed = os.path.abspath(args.mixed)
    else:
        build_dir = os.path.join(r0, "build_mixed")
        C.run(
            [
                C.python(), C.script("construct_mixed_agent.py"),
                "--accelerator", "cpu", "--seed", str(args.seed), "--num_processes", "1",
                "--checkpoint", pure, "--checkpoint_normal", honest,
                "--log_dir", build_dir, "--log_name", "mixed",
            ] + C.env_flags(env),
            os.path.join(logs, "construct_mixed.log"),
        )
        mixed = os.path.join(r0, "cheater.zip")
        shutil.copy(glob.glob(os.path.join(build_dir, "mixed_*", "rl_model_mixed.zip"))[0], mixed)
        shutil.rmtree(build_dir)
    league["cheaters"].append(
        {
            "name": "C0",
            "round": 0,
            "kind": "mixed",
            "path": mixed,
            "in_pool": args.c0_in_pool,
            "data": {"test": make("mixed", mixed, "test", te, "C0")},
        }
    )
    if args.c0_in_pool:
        c = league["cheaters"][-1]
        c["data"]["train"] = make("mixed", mixed, "train", tr, "C0")
        c["data"]["val"] = make("mixed", mixed, "val", va, "C0")

    # D0: the Part A detector, trained here if not given.
    if args.detector:
        det, det_info = os.path.abspath(args.detector), {"source": "given"}
    else:
        det = os.path.join(r0, "detector.ckpt")
        det_info = C.train_detector(
            {
                "normal_train": league["honest"]["data"]["train"],
                "normal_val": league["honest"]["data"]["val"],
                "esp_train": league["cheaters"][0]["data"]["train"],
                "esp_val": league["cheaters"][0]["data"]["val"],
            },
            det,
            os.path.join(r0, "detector_train"),
            env,
            max_epochs=args.det_max_epochs,
            accelerator=args.det_accelerator,
            seed=args.seed,
        )
    league["detectors"].append({"name": "D0", "round": 0, "path": det, "train": det_info})
    league["rounds"].append({"round": 0, "cheater": "C0", "detector": "D0"})

    C.save_league(run_dir, league)
    print(f"[selfplay] wrote {C.league_path(run_dir)}")


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Part B round 0")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--honest", required=True, help="honest PPO checkpoint (never retrained)")
    p.add_argument("--pure", required=True, help="pure cheater PPO checkpoint")
    p.add_argument("--mixed", default="", help="rl_model_mixed.zip; built from --pure/--honest if empty")
    p.add_argument("--detector", default="", help="detector .ckpt; trained here if empty")
    p.add_argument("--data_dir", default="", help="Part A data dir with {train,val,test}_{noncheater,cheater}.npy")
    p.add_argument("--games_train", type=int, default=10000)
    p.add_argument("--games_val", type=int, default=2000)
    p.add_argument("--games_test", type=int, default=2000)
    p.add_argument("--c0_in_pool", action="store_true", help="also put C0's games in the detector pool")
    p.add_argument("--det_max_epochs", type=int, default=15)
    p.add_argument("--det_accelerator", default="cpu")
    p.add_argument("--parallel", type=int, default=4, help="gendata processes per data file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    C.add_env_args(p)
    return p.parse_args()


if __name__ == "__main__":
    main(get_args())
