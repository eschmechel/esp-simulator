"""A hidden-information test that needs no training and no honest reference games.

leak_test.py gives every game a raw number `num`: how much the player closed in on the items it
had not seen yet, minus what chance allows given what it had seen. For an honest player the
average of `num` is exactly zero, whatever its way of exploring, because its moves cannot depend
on where the unseen items are. (The z score in leak_test.py divides each game's `num` by that
game's own summed spread. That division leans it upward on honest games, because closing in on
hidden items reveals them sooner and less spread piles up. So the z score needs honest games to
calibrate. The raw number does not.)

So the test for one player is a one-sided t test over that player's own games: is the average of
`num` above zero? Nothing is fitted, and no honest games are needed to set the cutoff.

This script reads the per-game numbers leak_test.py already saved and reports, for groups of
5, 10, 20 and 50 games per player (or `--sizes`; groups are drawn with replacement from a
set's games, so sizes near the set's own size lean on the same games more than once):
  - how often honest players are flagged at the t table's 1% cutoff (should be near 1%)
  - how often each cheat type is caught at that cutoff
  - the same with the cutoff set from honest games, next to the baseline CNN detector set the
    same way, and the two added together
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
from scipy import stats

N_FEATS = 44  # leak_test.FEATS; the last six are num0, var0, num1, var1, num2, var2
NUM_COL = {0: 38, 1: 40, 2: 42}
SIZES = (5, 10, 20, 50)
GROUPS = 4000


def tstat(x: np.ndarray) -> np.ndarray:
    """x: groups x n. The t statistic of each group's mean against zero."""
    n = x.shape[1]
    sd = x.std(1, ddof=1)
    return x.mean(1) / np.maximum(sd / np.sqrt(n), 1e-12)


def main() -> None:
    global SIZES
    ap = argparse.ArgumentParser("t test on the raw hidden-information number")
    ap.add_argument("--leak_dir", required=True, help="a leak_test.py output folder")
    ap.add_argument("--out_name", default="leak_ttest.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="*", default=list(SIZES), help="games per player to try")
    a = ap.parse_args()
    SIZES = tuple(a.sizes)
    t0 = time.time()

    feats = {}
    for p in sorted(glob.glob(os.path.join(a.leak_dir, "data", "*_feat.npy"))):
        f = np.load(p)
        assert f.ndim == 2 and f.shape[1] == N_FEATS, f"{p}: {f.shape}, expected {N_FEATS} columns"
        feats[os.path.basename(p)[: -len("_feat.npy")]] = f.astype(np.float64)
    assert "honest_test" in feats, "no honest_test games in this folder"
    tests = [k for k in feats if k.endswith("_test")]
    cheats = [k for k in tests if k != "honest_test"]
    sc = np.load(os.path.join(a.leak_dir, "scores_fit0.npz"))
    cnn = {k: sc[f"cnn_D0|{k[:-5]}"] for k in tests if f"cnn_D0|{k[:-5]}" in sc.files}
    if "cnn_D0|honest" in sc.files:
        cnn["honest_test"] = sc["cnn_D0|honest"]

    out = {"what": __doc__.strip().split("\n")[0], "leak_dir": a.leak_dir, "groups_per_set": GROUPS,
           "raw": {}, "sizes": {}}
    for name, f in feats.items():
        out["raw"][name] = {"games": int(len(f))}
        for k, c in NUM_COL.items():
            x = f[:, c]
            out["raw"][name][f"power{k}"] = {
                "mean": round(float(x.mean()), 4), "se": round(float(x.std(ddof=1) / np.sqrt(len(x))), 4),
                "mean_over_se": round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2),
                "skew": round(float(stats.skew(x)), 3)}

    rng = np.random.default_rng(a.seed)
    for n in SIZES:
        res = {"t_cutoff_1pct": round(float(stats.t.ppf(0.99, n - 1)), 3), "t_cutoff_0.1pct": round(float(stats.t.ppf(0.999, n - 1)), 3)}
        idx = {name: rng.integers(0, len(feats[name]), size=(GROUPS, n)) for name in feats}
        for k, c in NUM_COL.items():
            t = {name: tstat(feats[name][:, c][idx[name]]) for name in feats}
            cut, cut2 = stats.t.ppf(0.99, n - 1), stats.t.ppf(0.999, n - 1)
            cal = float(np.quantile(t["honest_test"], 0.99))
            r = {"honest_flagged_at_table_1pct": {name: round(float((t[name] > cut).mean()), 4) for name in feats if name.startswith("honest")},
                 "honest_flagged_at_table_0.1pct": {name: round(float((t[name] > cut2).mean()), 4) for name in feats if name.startswith("honest")},
                 "caught_at_table_1pct": {name: round(float((t[name] > cut).mean()), 4) for name in cheats},
                 "caught_at_table_0.1pct": {name: round(float((t[name] > cut2).mean()), 4) for name in cheats},
                 "cutoff_set_on_honest": round(cal, 3),
                 "caught_at_honest_1pct": {name: round(float((t[name] > cal).mean()), 4) for name in cheats}}
            if k == 1 and "honest_test" in cnn:
                # the baseline CNN on the same groups: mean score per group, cutoff from honest groups
                m = {name: cnn[name][idx[name]].mean(1) for name in tests if name in cnn}
                ccut = float(np.quantile(m["honest_test"], 0.99))
                r["cnn_D0_caught_at_honest_1pct"] = {name: round(float((m[name] > ccut).mean()), 4) for name in cheats if name in m}
                # both together: each put on the honest groups' scale, then added
                zt = {name: (t[name] - t["honest_test"].mean()) / t["honest_test"].std() for name in m}
                zc = {name: (m[name] - m["honest_test"].mean()) / m["honest_test"].std() for name in m}
                both = {name: zt[name] + zc[name] for name in m}
                bcut = float(np.quantile(both["honest_test"], 0.99))
                r["cnn_D0_plus_t_caught_at_honest_1pct"] = {name: round(float((both[name] > bcut).mean()), 4) for name in cheats if name in m}
            res[f"power{k}"] = r
        out["sizes"][str(n)] = res

    out["seconds"] = round(time.time() - t0, 1)
    path = os.path.join(a.leak_dir, a.out_name)
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(path + ".tmp", path)

    print("[ttest] raw number on honest games (mean, standard error):")
    for name in feats:
        if name.startswith("honest"):
            print(f"[ttest]   {name}: " + ", ".join(f"power {k}: {out['raw'][name][f'power{k}']['mean']:+.3f} ({out['raw'][name][f'power{k}']['se']:.3f}), skew {out['raw'][name][f'power{k}']['skew']:+.2f}" for k in NUM_COL))
    for n in SIZES:
        r = out["sizes"][str(n)]["power1"]
        print(f"\n[ttest] {n} games per player, power 1. Honest flagged at the table's 1%: {r['honest_flagged_at_table_1pct']}, at 0.1%: {r['honest_flagged_at_table_0.1pct']}")
        print(f"[ttest]   {'set':24s} {'t, table 1%':>12s} {'t, table 0.1%':>14s} {'t, honest 1%':>13s} {'CNN, honest 1%':>15s} {'both':>6s}")
        for name in cheats:
            c = r.get("cnn_D0_caught_at_honest_1pct", {}).get(name, float("nan"))
            b = r.get("cnn_D0_plus_t_caught_at_honest_1pct", {}).get(name, float("nan"))
            print(f"[ttest]   {name:24s} {r['caught_at_table_1pct'][name]:12.3f} {r['caught_at_table_0.1pct'][name]:14.3f} {r['caught_at_honest_1pct'][name]:13.3f} {c:15.3f} {b:6.3f}")
    print(f"\n[ttest] wrote {path}")
    print("[ttest] all steps finished")


if __name__ == "__main__":
    main()
