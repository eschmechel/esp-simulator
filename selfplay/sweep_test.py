"""Sweep of ESP variants from strong to subtle: how far does a specialist detector reach?

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

A detector trained only on the plain ESP cheater (full sight) is a specialist. This file
measures how its catch rate falls as a variant leaks less, and whether training on a spread
of variants slows the fall on variants it never saw.

Rungs, 2,000 test games each on the league's test seeds:
  full_esp   the plain cheater (the league's own test games)
  partialN   the honest agent with an NxN see-through window, N = 9, 7, 5, 3 (not retrained)
  toggleP    the honest agent, switched to the plain cheater for P% of 10-step blocks,
             P = 75, 50, 25, 10

Detectors, each fitted `--fits` times from a fresh start with the fixed recipe:
  pure      40,000 plain-cheater games (the specialist, same data as the run's D0)
  spreadA   pure + 10,000 each of partial3, partial7, toggle10, toggle50
  spreadB   pure + 10,000 each of partial9, partial5, toggle75, toggle25
  spreadC   pure + 10,000 each of the strong half: partial7, partial9, toggle50, toggle75
  all8      pure + 10,000 each of all eight variants (nothing held out: the ceiling)
For spreadA, B and C the variants left out of training are the held-out ones.

`--part main` plays the games, fits the detectors and writes sweep.json. `--part trained`
plays test games with partial ESP cheaters that were trained with their window (given as
name=policy:radius) and scores every saved detector on them, into trained.json.

    python sweep_test.py --part main --run_dir /vol/runs/final_fix_s0 \
        --reuse /vol/unseen/final_fix_s0 /vol/narrow/final_fix_s0 --out_dir /vol/sweep/final_fix_s0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, os.environ.get("SWEEP_LIB", HERE), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import fix_detector as fd  # noqa: E402

# name, player settings, first train seed, first val seed. The first three seed pairs are
# the ones narrow_test.py used, so its games can be reused.
VARIANTS = [
    ("partial9", {"kind": "partial", "radius": 4}, 7_010_000, 7_101_000),
    ("partial7", {"kind": "partial", "radius": 3}, 7_040_000, 7_104_000),
    ("partial5", {"kind": "partial", "radius": 2}, 7_030_000, 7_103_000),
    ("partial3", {"kind": "partial", "radius": 1}, 7_000_000, 7_100_000),
    ("toggle75", {"kind": "toggle", "share": 0.75}, 7_020_000, 7_102_000),
    ("toggle50", {"kind": "toggle", "share": 0.50}, 7_070_000, 7_107_000),
    ("toggle25", {"kind": "toggle", "share": 0.25}, 7_060_000, 7_106_000),
    ("toggle10", {"kind": "toggle", "share": 0.10}, 7_050_000, 7_105_000),
]
SPREADS = {
    "spreadA": ["partial3", "partial7", "toggle10", "toggle50"],
    "spreadB": ["partial9", "partial5", "toggle75", "toggle25"],
    "spreadC": ["partial7", "partial9", "toggle50", "toggle75"],
    "all8": [v[0] for v in VARIANTS],
}
KINDS = ["pure"] + list(SPREADS)


def say(text: str) -> None:
    print(f"[sweep] {time.strftime('%H:%M:%S')} {text}", flush=True)


from partb_stats import average_precision as fast_ap  # noqa: E402 - tie-safe AP (Dec 18 audit)


def meta_of(path: str) -> dict | None:
    try:
        with open(path.replace(".npy", ".meta.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def same_player(meta: dict | None, job: dict, seeds: list[int]) -> bool:
    if not meta or meta.get("games") != len(seeds) or meta.get("seeds") != [seeds[0], seeds[-1]]:
        return False
    pl = meta.get("player", {})
    if pl.get("kind") != job["kind"] or pl.get("policy") != job["policy"]:
        return False
    if job["kind"] == "partial":
        return pl.get("radius") == job["radius"]
    return pl.get("share") == job["share"] and pl.get("cheater") == job["cheater"] and pl.get("block") == job["block"]


def main() -> None:
    ap = argparse.ArgumentParser("Sweep of ESP variants from strong to subtle")
    ap.add_argument("--part", choices=["main", "trained"], required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--reuse", nargs="*", default=[], help="folders whose data/ may hold the same games already")
    ap.add_argument("--trained", nargs="*", default=[], help="trained part: name=policy.zip:radius")
    ap.add_argument("--fits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--train_games", type=int, default=10000)
    ap.add_argument("--val_games", type=int, default=1000)
    ap.add_argument("--pure_games", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cut", type=int, default=0, help="trial runs: at most this many games per file, 2 passes")
    a = ap.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)
    t0 = time.time()
    threads = int(os.environ.get("FIX_DET_THREADS", "8"))

    lp = os.path.join(a.run_dir, "league.json")
    if not os.path.exists(lp):
        say("the run is not in this machine's view of storage")
        sys.exit(75)
    with open(lp) as f:
        lg = json.load(f)
    grid = lg["env"]["grid_size"]
    ch = {c["name"]: c for c in lg["cheaters"]}
    det = {d["name"]: d for d in lg["detectors"]}
    hon = lg["honest"]
    lo, hi = lg["seed_ranges"]["test"]
    test_seeds = list(range(lo, hi + 1))
    if a.cut:
        test_seeds = test_seeds[:a.cut]
    n_tr = min(a.train_games, a.cut) if a.cut else a.train_games
    n_va = min(a.val_games, a.cut) if a.cut else a.val_games
    epochs = 2 if a.cut else a.epochs
    data = os.path.join(a.out_dir, "data")
    os.makedirs(data, exist_ok=True)
    base = {"env": lg["env"], "radius": 2, "share": 0.25, "block": 10, "plain_kind": "cheater", "cheater": ""}
    metas: dict = {}

    def games(name: str, split: str, job: dict, seeds: list[int], aliases: tuple = ()) -> str:
        """The file with these games: an existing one that matches exactly, or a new one."""
        import unseen_gen

        job = dict(base, **job)
        own = os.path.join(data, f"{name}_{split}.npy")
        places = [own] + [os.path.join(d, "data", f"{n}_{split}.npy") for d in a.reuse for n in (name,) + aliases]
        for path in places:
            if os.path.exists(path) and fd.rows(path) == len(seeds) and same_player(meta_of(path), job, seeds):
                metas[f"{name}_{split}"] = dict(meta_of(path), file=path)
                return path
        metas[f"{name}_{split}"] = dict(unseen_gen.generate(job, seeds, own, a.workers), file=own)
        return own

    def variant_job(job: dict) -> dict:
        if job["kind"] == "toggle":
            return dict(job, policy=hon["path"], cheater=ch["pure"]["path"])
        return dict(job, policy=hon["path"])

    def cut(files: list) -> list:
        return [(p, min(k, a.cut) if a.cut else k) for p, k in files]

    def score_all(ckpts: dict, sets: dict, held: dict) -> dict:
        """ckpts: kind -> list of files. sets: rung -> test file. AP and catch rates, with intervals."""
        sc = {k: [dict({"honest": fd.scores(p, hon["data"]["test"], grid)},
                       **{n: fd.scores(p, t, grid) for n, t in sets.items()}) for p in paths]
              for k, paths in ckpts.items()}
        nh = len(next(iter(sc.values()))[0]["honest"])
        out = {"detectors": {}}
        for k, fits in sc.items():
            rows = []
            for s in fits:
                row = {}
                for n in sets:
                    y = np.concatenate([np.ones(len(s[n])), np.zeros(nh)])
                    mg = fd.many_games(s["honest"], s[n])
                    row[n] = {"ap": round(fast_ap(y, np.concatenate([s[n], s["honest"]])), 4),
                              "caught1": mg["1"]["tpr_at_fpr01"], "caught5": mg["5"]["tpr_at_fpr01"],
                              "caught20": mg["20"]["tpr_at_fpr01"]}
                rows.append(row)
            mean = {n: {m: round(float(np.mean([r[n][m] for r in rows])), 4) for m in ("ap", "caught1", "caught5", "caught20")}
                    for n in sets}
            for n in sets:
                aps = [r[n]["ap"] for r in rows]
                mean[n]["ap_lowest_fit"], mean[n]["ap_highest_fit"] = min(aps), max(aps)
            out["detectors"][k] = {"fits": rows, "mean": mean, "held_out": held.get(k, [])}
        # Mean-over-fits AP with a bootstrap interval over games, and each kind against the
        # reference kind on the same resampled games.
        ref = "pure" if "pure" in sc else next(iter(sc))
        rng = np.random.default_rng(0)
        boot = {k: {n: np.empty(a.reps) for n in sets} for k in sc}
        for i in range(a.reps):
            ih = rng.integers(0, nh, nh)
            for n in sets:
                nc = len(sc[ref][0][n])
                ic = rng.integers(0, nc, nc)
                y = np.concatenate([np.ones(nc), np.zeros(nh)])
                for k, fits in sc.items():
                    boot[k][n][i] = np.mean([fast_ap(y, np.concatenate([s[n][ic], s["honest"][ih]])) for s in fits])
        for k in sc:
            for n in sets:
                lo_, hi_ = np.percentile(boot[k][n], [2.5, 97.5])
                out["detectors"][k]["mean"][n]["ap_ci95"] = [round(float(lo_), 4), round(float(hi_), 4)]
                if k != ref:
                    d = boot[k][n] - boot[ref][n]
                    lo_, hi_ = np.percentile(d, [2.5, 97.5])
                    out["detectors"][k]["mean"][n][f"minus_{ref}"] = {
                        "diff": round(out["detectors"][k]["mean"][n]["ap"] - out["detectors"][ref]["mean"][n]["ap"], 4),
                        "ci95": [round(float(lo_), 4), round(float(hi_), 4)]}
        return out

    def saved_ckpts() -> dict:
        out = {"run_D0": [det["D0"]["path"]]}
        for k in KINDS:
            found = sorted(glob.glob(os.path.join(a.out_dir, f"{k}_fit*.ckpt")))
            if found:
                out[k] = found
        return out

    def table(res: dict, sets: list[str], label: str) -> None:
        print(f"\n[sweep] {label}. Mean over fits. {'detector':<10}" + "".join(f"{n[:12]:>13}" for n in sets))
        for k, e in res["detectors"].items():
            print(f"[sweep]   AP       {k:<10}" + "".join(f"{e['mean'][n]['ap']:>12.3f}{'*' if n in e['held_out'] else ' '}" for n in sets))
        for k, e in res["detectors"].items():
            print(f"[sweep]   caught20 {k:<10}" + "".join(f"{e['mean'][n]['caught20']:>12.2f}{'*' if n in e['held_out'] else ' '}" for n in sets))
        print("[sweep]   * = that variant was held out of that detector's training", flush=True)

    held = {k: [v[0] for v in VARIANTS if v[0] not in SPREADS[k]] for k in SPREADS if k != "all8"}
    held["pure"] = [v[0] for v in VARIANTS]
    held["run_D0"] = [v[0] for v in VARIANTS]

    if a.part == "main":
        sets = {"full_esp": ch["pure"]["data"]["test"]}
        train, val = {}, {}
        for name, job, s_tr, s_va in VARIANTS:
            job = variant_job(job)
            al = (f"{name}_untrained",)
            sets[name] = games(name, "test", job, test_seeds, al)
            train[name] = games(name, "train", job, list(range(s_tr, s_tr + n_tr)), al)
            val[name] = games(name, "val", job, list(range(s_va, s_va + n_va)), al)
        say(f"games ready ({time.time() - t0:.0f}s)")

        pure_tr = cut(fd.spread(fd.train_files(ch["pure"]), a.pure_games))
        honest = cut(fd.spread(fd.train_files(hon), a.pure_games))
        training = {}
        for k in KINDS:
            names = SPREADS.get(k, [])
            cheat = pure_tr + [(train[n], n_tr) for n in names]
            vpaths = [ch["pure"]["data"]["val"]] + [val[n] for n in names]
            vfile = vpaths[0]
            if len(vpaths) > 1:
                vfile = os.path.join(a.out_dir, "val", f"{k}_val.npy")
                os.makedirs(os.path.dirname(vfile), exist_ok=True)
                np.save(vfile, np.concatenate([np.load(p) for p in vpaths]))
            for i in range(a.fits):
                path = os.path.join(a.out_dir, f"{k}_fit{i}.ckpt")
                info_path = path.replace(".ckpt", ".json")
                if os.path.exists(path) and os.path.exists(info_path):
                    with open(info_path) as f:
                        training[f"{k}_fit{i}"] = json.load(f)
                    say(f"{k} fit {i}: already there")
                    continue
                say(f"training {k} fit {i}: {sum(n for _, n in honest)} honest vs {sum(n for _, n in cheat)} cheater-side games")
                info = fd.fit(honest, cheat, hon["data"]["val"], vfile, path, grid, epochs, 3 + i, threads, f"{k}_fit{i}")
                info = {kk: v for kk, v in info.items() if kk != "train_loss_by_epoch"}
                with open(info_path + ".tmp", "w") as f:
                    json.dump(info, f)
                os.replace(info_path + ".tmp", info_path)
                training[f"{k}_fit{i}"] = info
        say(f"detectors ready ({time.time() - t0:.0f}s)")
        res = score_all(saved_ckpts(), sets, held)
        hl = hon["data"]["test"].replace(".npy", "_traj_len.npy")
        res.update(part="main", run=a.run_dir, rungs=list(sets), games=metas, training=training, spreads=SPREADS,
                   honest_mean_steps=round(float(np.load(hl).mean()), 2) if os.path.exists(hl) else None,
                   seconds=round(time.time() - t0, 1),
                   what="AP per game against the honest test games. caughtN is the share of cheaters caught at 1% "
                        "false flags when a player is judged on N games. Means are over the fits; ap_ci95 is a "
                        "bootstrap interval over games. minus_pure compares with the pure detectors on the same "
                        "resampled games.")
        path = os.path.join(a.out_dir, "sweep.json")
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(path + ".tmp", path)
        table(res, list(sets), "Untrained variants")
        print(f"[sweep] wrote {path}")

    if a.part == "trained":
        ckpts = saved_ckpts()
        if len(ckpts) < 2:
            say("no saved sweep detectors in this machine's view of storage")
            sys.exit(75)
        sets = {}
        for item in a.trained:
            name, rest = item.split("=", 1)
            policy, radius = rest.rsplit(":", 1)
            if not os.path.exists(policy):
                say(f"{policy} is not in this machine's view of storage")
                sys.exit(75)
            sets[name] = games(name, "test", {"kind": "partial", "radius": int(radius), "policy": policy}, test_seeds)
        say(f"games ready ({time.time() - t0:.0f}s)")
        res = score_all(ckpts, sets, {k: list(sets) for k in ckpts})
        res.update(part="trained", run=a.run_dir, rungs=list(sets), games=metas, seconds=round(time.time() - t0, 1),
                   what="As sweep.json, for partial ESP cheaters that were trained with their window. No detector "
                        "here trained on any of them.")
        path = os.path.join(a.out_dir, "trained.json")
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(path + ".tmp", path)
        table(res, list(sets), "Trained partial ESP cheaters")
        print(f"[sweep] wrote {path}")
    print("[sweep] all steps finished", flush=True)


if __name__ == "__main__":
    main()
