"""Evaluation for the self-play league: per-round metrics, the cross-play matrix and
the held-out test.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

All detector scores are on the fixed test seeds (12000 onward), so rounds compare.

    # rebuild rounds.csv and the cross-play matrix
    python -m selfplay.eval --run_dir runs/s0_l0.3

    # register a held-out cheater (never enters the pool) and a baseline detector
    python -m selfplay.eval --run_dir runs/s0_l0.3 --add_heldout optimal optimal ""
    python -m selfplay.eval --run_dir runs/s0_l0.3 --add_heldout joint_l0.3 mixed path/to/rl_model.zip
    python -m selfplay.eval --run_dir runs/s0_l0.3 --add_baseline joint_det path/to/classifier.pt

    # score every detector against the held-out set
    python -m selfplay.eval --run_dir runs/s0_l0.3 --heldout
"""

from __future__ import annotations

import argparse
import csv
import functools
import os
import sys
from types import SimpleNamespace

import numpy as np

from selfplay import common as C


@functools.lru_cache(maxsize=None)
def _detector(path: str, grid: int, cls_type: str):
    return C.load_detector(path, {"grid_size": grid}, cls_type)


@functools.lru_cache(maxsize=None)
def _scores(det_path: str, data_path: str, grid: int, cls_type: str) -> np.ndarray:
    return C.detector_scores(_detector(det_path, grid, cls_type), data_path)


def score(league, det_path: str, cheater_test: str) -> dict[str, float]:
    grid, cls = league["env"]["grid_size"], league["cls_type"]
    honest = _scores(det_path, league["honest"]["data"]["test"], grid, cls)
    cheat = _scores(det_path, cheater_test, grid, cls)
    return C.binary_metrics(cheat, honest)


def mean_omega(league, cheater_path: str, n_games: int = 100) -> float:
    """Mean ESP weight ω the mixed policy puts on the pure cheater, per step, over test seeds."""
    import torch

    from esp_simulator.policies import ItemFarmPPO

    if C.SCRIPTS not in sys.path:
        sys.path.insert(0, C.SCRIPTS)
    from utils.environments import make_env  # upstream helper

    ns = SimpleNamespace(**league["env"], cheater=False, mixed=True, interactive=False)
    env = make_env(ns)
    model = ItemFarmPPO.load(cheater_path, device="cpu")
    pol = model.policy
    start = league["seed_ranges"]["test"][0]
    weights = []
    for s in range(start, start + n_games):
        obs, _ = env.reset(seed=s)
        done = False
        while not done:
            with torch.no_grad():
                obs_t = pol.obs_to_tensor(obs)[0]
                feats = pol.extract_features(obs_t, pol.pi_features_extractor)
                latent = pol.mlp_extractor.forward_actor(feats)
                w = torch.softmax(pol.action_net(latent), dim=-1)[0, 0].item()
            weights.append(w)
            action, _ = model.predict(obs, deterministic=False)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
    env.close()
    return float(np.mean(weights))


def _by_name(items, name):
    return next(x for x in items if x["name"] == name)


ROUND_FIELDS = [
    "round", "adv_coef",
    "ap_vs_new", "auroc_vs_new", "fpr90_vs_new",
    "ap_prev_vs_new", "ap_vs_pure", "auroc_vs_pure",
    "cheater_reward", "honest_reward", "pure_reward", "rel_reward",
    "cheater_length", "omega_mean",
    "train_pred_start", "train_pred_end",
    "det_epochs_run", "det_best_epoch", "det_best_val_loss",
    "minutes",
]


def write_round_metrics(run_dir: str, league, k: int) -> dict:
    """Compute round k's row, store it in league.json and rewrite rounds.csv."""
    rnd = next(r for r in league["rounds"] if r["round"] == k)
    ck = _by_name(league["cheaters"], f"C{k}")
    dk = _by_name(league["detectors"], f"D{k}")
    dprev = _by_name(league["detectors"], f"D{k - 1}")
    pure = _by_name(league["cheaters"], "pure")

    new = score(league, dk["path"], ck["data"]["test"])
    prev = score(league, dprev["path"], ck["data"]["test"])
    vs_pure = score(league, dk["path"], pure["data"]["test"])
    r_c = C.game_stats(ck["data"]["test"])
    r_h = C.game_stats(league["honest"]["data"]["test"])
    r_p = C.game_stats(pure["data"]["test"])
    denom = r_p["reward_mean"] - r_h["reward_mean"]
    ct = rnd.get("cheater_train", {})
    row = {
        "round": k,
        "adv_coef": rnd.get("adv_coef"),
        "ap_vs_new": new["ap"],
        "auroc_vs_new": new["auroc"],
        "fpr90_vs_new": new["fpr_at_tpr90"],
        "ap_prev_vs_new": prev["ap"],
        "ap_vs_pure": vs_pure["ap"],
        "auroc_vs_pure": vs_pure["auroc"],
        "cheater_reward": r_c["reward_mean"],
        "honest_reward": r_h["reward_mean"],
        "pure_reward": r_p["reward_mean"],
        "rel_reward": (r_c["reward_mean"] - r_h["reward_mean"]) / denom if denom else float("nan"),
        "cheater_length": r_c["length_mean"],
        "omega_mean": mean_omega(league, ck["path"]),
        "train_pred_start": ct.get("pred_cheater_start"),
        "train_pred_end": ct.get("pred_cheater_end"),
        "det_epochs_run": dk["train"].get("epochs_run"),
        "det_best_epoch": dk["train"].get("best_epoch"),
        "det_best_val_loss": dk["train"].get("best_val_loss"),
        "minutes": round(rnd.get("seconds", 0) / 60, 1),
    }
    rnd["metrics"] = row
    C.save_league(run_dir, league)
    rows = [r["metrics"] for r in sorted(league["rounds"], key=lambda r: r["round"]) if "metrics" in r]
    with open(os.path.join(run_dir, "rounds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROUND_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return row


def write_crossplay(run_dir: str, league) -> list[list]:
    """AP of every detector D(i) against every cheater with test data. Rows: detectors."""
    cheaters = [c for c in league["cheaters"] if "test" in c["data"]]
    dets = league["detectors"]
    matrix = []
    long_rows = []
    for d in dets:
        row = [d["name"]]
        for c in cheaters:
            m = score(league, d["path"], c["data"]["test"])
            row.append(round(m["ap"], 4))
            long_rows.append({"detector": d["name"], "cheater": c["name"], **m})
        matrix.append(row)
    with open(os.path.join(run_dir, "crossplay_ap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detector \\ cheater"] + [c["name"] for c in cheaters])
        w.writerows(matrix)
    with open(os.path.join(run_dir, "crossplay_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["detector", "cheater", "ap", "auroc", "fpr_at_tpr90"])
        w.writeheader()
        w.writerows(long_rows)
    return matrix


def add_heldout(run_dir: str, league, name: str, kind: str, path: str, parallel: int) -> None:
    if any(h["name"] == name for h in league["heldout"]):
        raise SystemExit(f"held-out cheater {name} already registered")
    te = tuple(league["seed_ranges"]["test"])
    out = os.path.join(run_dir, "heldout", f"{name}_test.npy")
    C.gen_data(kind, os.path.abspath(path) if path else "", te, out, league["env"],
               os.path.join(run_dir, "heldout", "gendata.log"), parallel)
    league["heldout"].append({"name": name, "kind": kind, "path": path, "data": {"test": out}})
    C.save_league(run_dir, league)


def add_baseline(run_dir: str, league, name: str, path: str) -> None:
    league.setdefault("baselines", [])
    league["baselines"] = [b for b in league["baselines"] if b["name"] != name]
    league["baselines"].append({"name": name, "path": os.path.abspath(path)})
    C.save_league(run_dir, league)


def write_heldout(run_dir: str, league) -> list[dict]:
    """Score D0, the final self-play detector, every baseline (and every round's detector)
    against each held-out cheater."""
    dets = [(d["name"], d["path"]) for d in league["detectors"]]
    dets += [(b["name"], b["path"]) for b in league.get("baselines", [])]
    rows = []
    for name, path in dets:
        for h in league["heldout"]:
            m = score(league, path, h["data"]["test"])
            g = C.game_stats(h["data"]["test"])
            rows.append({"detector": name, "heldout": h["name"], **m,
                         "cheater_reward": g["reward_mean"], "cheater_length": g["length_mean"]})
    with open(os.path.join(run_dir, "heldout.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["detector", "heldout", "ap", "auroc", "fpr_at_tpr90",
                                          "cheater_reward", "cheater_length"])
        w.writeheader()
        w.writerows(rows)
    return rows


def main(args: argparse.Namespace) -> None:
    run_dir = os.path.abspath(args.run_dir)
    league = C.load_league(run_dir)
    if args.add_heldout:
        add_heldout(run_dir, league, *args.add_heldout, parallel=args.parallel)
    if args.add_baseline:
        add_baseline(run_dir, league, *args.add_baseline)
    if args.heldout:
        for r in write_heldout(run_dir, league):
            print(f"{r['detector']:>12} vs {r['heldout']:<14} AP {r['ap']:.3f}  AUROC {r['auroc']:.3f}  "
                  f"FPR@90TPR {r['fpr_at_tpr90']:.3f}")
        return
    if args.add_heldout or args.add_baseline:
        return
    for r in league["rounds"]:
        if r["round"] > 0:
            write_round_metrics(run_dir, league, r["round"])
    for row in write_crossplay(run_dir, league):
        print(row)


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Part B evaluation")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--add_heldout", nargs=3, metavar=("NAME", "KIND", "CHECKPOINT"),
                   help="KIND is pure, mixed or optimal; CHECKPOINT is ignored for optimal")
    p.add_argument("--add_baseline", nargs=2, metavar=("NAME", "CHECKPOINT"))
    p.add_argument("--heldout", action="store_true", help="score detectors on the held-out set")
    p.add_argument("--parallel", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    main(get_args())
