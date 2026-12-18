"""Refit a finished run's detectors several times, to test the "narrowing" result properly.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Why (Dec 18 audit). The finding "the self-play detector D3 scores 0.02 to 0.07 AP below the
plain baseline D0 on cheats neither has seen" rests on one fit of each detector, and D1..D3
picked their best pass on their own cheater's validation games only, which leans them toward
that cheater. This script refits D0 and every round's detector from the run's saved games:

  --select mix   best pass picked on validation games with the same cheater mix as training
  --select own   the earlier rule, for a like-for-like comparison

each `--fits` times with different seeds, and scores every fit on the run's test games and on
the unseen-cheat test games. It reports the mean and the fit-to-fit spread, and the D(last) - D0
gap on unseen cheats for every pair of fits. No cheater is retrained and no game is played.

The cheaters themselves were trained against the original detectors, so this isolates the
detector side of the result. Scores here are still on the old test games (seeds 12000-13999):
for final numbers pass the saved fits to fresh_games.py with --cnn name=<fit>.ckpt.

    python selfplay/refit_detectors.py --run_dir /data/modal-partb/runs/final_fix_s0 \
        --unseen_dir /data/modal-partb/unseen/final_fix_s0 --vol_root /data/modal-partb \
        --out_dir /data/refit/final_fix_s0 --fits 3
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", os.path.dirname(HERE))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def say(text: str) -> None:
    print(f"[refit] {time.strftime('%H:%M:%S')} {text}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser("Refit a run's detectors several times and compare them on unseen cheats")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--unseen_dir", default="", help="an unseen_test.py output folder: its data/*_test.npy are scored too")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vol_root", default="", help="where Modal's /vol lives on this machine")
    ap.add_argument("--fits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--pool_frac", type=float, default=0.5)
    ap.add_argument("--select", nargs="+", choices=["mix", "own"], default=["mix", "own"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cut", type=int, default=0, help="trial runs: at most this many games per file and 2 passes")
    a = ap.parse_args()
    import partb_stats as PS

    PS.write_run_config(a.out_dir, __file__, vars(a))
    import fix_detector as F

    with open(os.path.join(a.run_dir, "league.json")) as f:
        lg = PS.remap_league(json.load(f), a.vol_root)
    grid = lg["env"]["grid_size"]
    by = {c["name"]: c for c in lg["cheaters"]}
    honest, pure = lg["honest"], by["pure"]
    rounds = sorted(c["round"] for c in lg["cheaters"] if c["name"].startswith("C") and c.get("round") and "train" in c["data"])
    epochs = 2 if a.cut else a.epochs

    def cap(src: list[tuple[str, int]]) -> list[tuple[str, int]]:
        return [(p, min(k, a.cut)) for p, k in src] if a.cut else src

    def plan(k: int, select: str) -> tuple[list, list, str | list]:
        """Training and validation sources for D(k), as fix_loop (k = 0) and fix_detector.detector_step do."""
        if k == 0:
            n = 2 * F.rows(by[f"C{rounds[0]}"]["data"]["train"])
            cheat = F.spread(F.train_files(pure), n)
            return F.spread(F.train_files(honest), sum(x for _, x in cheat)), cheat, pure["data"]["val"]
        new = by[f"C{k}"]["data"]
        pool = [c for c in lg["cheaters"] if c.get("in_pool") and "train" in c["data"] and (c.get("round") is None or c["round"] < k)]
        n_new = F.rows(new["train"])
        n_pool = int(round(n_new * a.pool_frac / (1 - a.pool_frac))) if pool else 0
        cheat = [(new["train"], n_new)]
        for c in pool:
            cheat += F.spread(F.train_files(c), n_pool // len(pool))
        val: str | list = new["val"]
        if select == "mix" and n_pool:
            pv = [c for c in pool if "val" in c["data"]]
            n_val = int(round(F.rows(new["val"]) * a.pool_frac / (1 - a.pool_frac)))
            val = [(new["val"], None)] + [(c["data"]["val"], min(F.rows(c["data"]["val"]), n_val // len(pv))) for c in pv]
        return F.spread(F.train_files(honest), sum(x for _, x in cheat)), cheat, val

    fits_dir = os.path.join(a.out_dir, "fits")
    os.makedirs(fits_dir, exist_ok=True)
    made: dict[str, list[str]] = {}
    for k in [0] + rounds:
        for select in (["mix"] if k == 0 else a.select):  # D0 has one cheater, so both rules are the same
            name = f"D{k}_{select}" if k else "D0"
            made[name] = []
            for i in range(a.fits):
                out = os.path.join(fits_dir, f"{name}_fit{i}.ckpt")
                side = out.replace(".ckpt", ".json")
                hon, cheat, val = plan(k, select)
                want = {"detector": name, "fit": i, "epochs": epochs, "seed": 100_000 + 1000 * i + k, "cut": a.cut,
                        "honest": [[p, n] for p, n in cap(hon)], "cheat": [[p, n] for p, n in cap(cheat)],
                        "val": val if isinstance(val, str) else [[p, n] for p, n in val]}
                if os.path.exists(out) and os.path.exists(side):
                    with open(side) as f:
                        if json.load(f)["plan"] != want:
                            raise SystemExit(f"{out} was fitted with another plan; use a new --out_dir")
                else:
                    info = F.fit(cap(hon), cap(cheat), honest["data"]["val"], val, out, grid, epochs, want["seed"], a.threads,
                                 f"{name} fit {i}")
                    with open(side + ".tmp", "w") as f:
                        json.dump({"plan": want, "train": info}, f, indent=1)
                    os.replace(side + ".tmp", side)
                    say(f"{name} fit {i}: best pass {info['best_epoch'] + 1} of {epochs}, val loss {info['best_val_loss']:.4f}")
                made[name].append(out)

    # Test sets: the run's own cheaters, then the unseen cheats.
    sets = {c["name"]: c["data"]["test"] for c in lg["cheaters"] if "test" in c["data"]}
    unseen = []
    if a.unseen_dir:
        for p in sorted(glob.glob(os.path.join(a.unseen_dir, "data", "*_test.npy"))):
            n = os.path.basename(p)[: -len("_test.npy")]
            if n not in sets and not n.startswith("honest"):
                sets[n] = p
                unseen.append(n)
    missing = [p for p in list(sets.values()) + [honest["data"]["test"]] if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"test files not found: {missing}")
    ap_of: dict[str, list[dict[str, float]]] = {}
    for name, paths in made.items():
        ap_of[name] = []
        for p in paths:
            sh = F.scores(p, honest["data"]["test"], grid)
            row = {}
            for n, t in sets.items():
                sc = F.scores(p, t, grid)
                row[n] = PS.average_precision(np.r_[np.ones(len(sc)), np.zeros(len(sh))], np.r_[sc, sh])
            if unseen:
                row["unseen_mean"] = float(np.mean([row[n] for n in unseen]))
            ap_of[name].append(row)
        say(f"{name} scored")

    def stat(vals: list[float]) -> dict:
        return {"mean": round(float(np.mean(vals)), 4), "sd_over_fits": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}

    res = {"run": a.run_dir, "fits": a.fits, "epochs": epochs, "unseen_sets": unseen, "trial_cut": a.cut,
           "ap": {name: {n: stat([r[n] for r in rows]) for n in rows[0]} for name, rows in ap_of.items()}, "gaps": {}}
    if unseen and rounds:
        last = rounds[-1]
        for select in a.select:
            d = [x["unseen_mean"] - y["unseen_mean"] for x, y in itertools.product(ap_of[f"D{last}_{select}"], ap_of["D0"])]
            res["gaps"][f"D{last}_{select}_minus_D0_on_unseen"] = {**stat(d), "pairs_of_fits": len(d),
                                                                  "pairs_below_zero": int(sum(v < 0 for v in d))}
        res["gaps"]["D0_fit_to_fit_on_unseen"] = stat([r["unseen_mean"] for r in ap_of["D0"]])
    path = os.path.join(a.out_dir, "refit.json")
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(path + ".tmp", path)
    for name in ap_of:
        row = res["ap"][name]
        say(f"{name:>8}: " + "  ".join(f"{n} {row[n]['mean']:.3f}" + (f"+-{row[n]['sd_over_fits']:.3f}" if row[n]["sd_over_fits"] is not None else "")
                                         for n in (["unseen_mean"] if unseen else []) + [c for c in sets if c not in unseen]))
    for k, v in res["gaps"].items():
        say(f"{k}: {v}")
    say(f"wrote {path}")
    say("all steps finished")


if __name__ == "__main__":
    main()
