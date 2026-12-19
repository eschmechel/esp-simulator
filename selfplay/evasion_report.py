"""Evasion-cost tables from per-game scores. numpy only, no training, no games played.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Input: one .npz whose keys are "<detector>|<player>", each a vector with one score per game
(higher = more cheater-like), plus "steps|<player>" and "reward|<player>" with the game length and
the true reward. `fresh_games.py` writes that file for new games; `--from_leak` reads the older
`scores_fit0.npz` + `data/` layout that leak_test.py wrote.

For every player it reports, with intervals from resampling games:
  - steps and reward per game, and the share of the full cheater's edge it keeps;
  - for every detector, games-per-player n and false-flag rate: the share of such players caught.
    The cutoff comes from honest calibration games and the false-flag rate is measured on other
    honest games (partb_stats.catch_at_fpr). A rate the calibration games cannot resolve is
    marked, not hidden: 200,000 calibration games resolve 1% up to 200 games per player and 0.1%
    up to 20. 0.01% is printed but never resolved at that size.
Two baselines need no trained detector or cheater and are always added:
  - detectors "perf_steps" (flag fast players) and "perf_reward" (flag high scorers);
  - the mixing cheater: plays the full cheat in a share p of games and honest play in the rest.
    Its edge kept is p by construction. A trained hider only counts as adaptive where it sits
    above this line.

    python selfplay/evasion_report.py --scores /data/fresh/final_fix_s0/scores.npz \
        --out /data/fresh/final_fix_s0/evasion.json --full full_esp \
        --trained_against evade_c03=stat_num1 both_c02=cnn_D0,stat_num1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_stats as PS  # noqa: E402

NS = (5, 10, 20, 50, 100, 200, 400)
FPRS = (0.01, 0.001, 0.0001)
MIX = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def load_scores(path: str) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    for key in z.files:
        det, player = key.split("|", 1)
        out.setdefault(det, {})[player] = np.asarray(z[key], dtype=np.float64)
    return out


def load_leak_layout(folder: str) -> dict[str, dict[str, np.ndarray]]:
    """scores_fit0.npz and data/<player>_test_{traj_len,total_rew}.npy as leak_test.py leaves them."""
    out = load_scores(os.path.join(folder, "scores_fit0.npz"))
    steps, reward = {}, {}
    for f in sorted(glob.glob(os.path.join(folder, "data", "*_test_traj_len.npy"))):
        player = os.path.basename(f)[: -len("_test_traj_len.npy")]
        steps[player] = np.load(f).astype(np.float64)
        reward[player] = np.load(f.replace("_traj_len.npy", "_total_rew.npy")).astype(np.float64)
    out["steps"], out["reward"] = steps, reward
    return out


def interval(x: np.ndarray, fn, rng: np.random.Generator, reps: int) -> list[float]:
    vals = [fn(x[rng.integers(0, x.size, x.size)]) for _ in range(reps)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def edge_kept(h: np.ndarray, full: np.ndarray, p: np.ndarray, rng: np.random.Generator, reps: int, sign: float) -> dict:
    """(honest - player) / (honest - full cheater) for steps (sign +1), the reverse for reward (sign -1)."""
    def one(hh, ff, pp):
        den = sign * (hh.mean() - ff.mean())
        return float(sign * (hh.mean() - pp.mean()) / den) if den != 0 else float("nan")

    vals = [one(h[rng.integers(0, h.size, h.size)], full[rng.integers(0, full.size, full.size)], p[rng.integers(0, p.size, p.size)])
            for _ in range(reps)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"value": round(one(h, full, p), 4), "interval": [round(float(lo), 4), round(float(hi), 4)]}


def main() -> None:
    ap = argparse.ArgumentParser("Evasion-cost tables from per-game scores")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", help="npz from fresh_games.py")
    src.add_argument("--from_leak", help="a leak_test.py output folder (scores_fit0.npz and data/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--honest_cal", default="honest_cal", help="player whose games set the cutoffs")
    ap.add_argument("--honest_test", default="honest_test", help="player whose games measure the false-flag rate")
    ap.add_argument("--full", default="full_esp", help="the full cheater: its edge is 100%%")
    ap.add_argument("--trained_against", nargs="*", default=[], help="player=detector[,detector]: which scores a hider was charged on")
    ap.add_argument("--honest_like", nargs="*", default=[], help="players that are honest agents of another kind: "
                                                                 "their caught rate is a false-flag rate")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sc = load_scores(a.scores) if a.scores else load_leak_layout(a.from_leak)
    rng = np.random.default_rng(a.seed)
    notes = []

    steps, reward = sc.pop("steps"), sc.pop("reward")
    scored_by_detector = set().union(*[set(rows) for rows in sc.values()]) if sc else set()
    sc["perf_steps"] = {p: -v for p, v in steps.items()}
    sc["perf_reward"] = dict(reward)

    # Honest calibration and test games. Old score files have one honest set: split it in two
    # halves and say so, because 1,000 games cannot support 20-game groups without repeats.
    provisional = False
    ap_honest: dict[str, np.ndarray] = {}  # the honest games AP is taken against, in board order
    for det, rows in sc.items():
        if a.honest_cal not in rows or a.honest_test not in rows:
            if "honest" not in rows:
                raise SystemExit(f"{det}: no honest games ({a.honest_cal}/{a.honest_test} or honest)")
            h = rows["honest"]
            perm = np.random.default_rng(12345).permutation(h.size)  # same split for every detector
            rows[a.honest_cal], rows[a.honest_test] = h[perm[: h.size // 2]], h[perm[h.size // 2:]]
            ap_honest[det] = h  # AP keeps the whole honest set, as every earlier number did
            provisional = True
        else:
            ap_honest[det] = rows[a.honest_test]
    if provisional:
        notes.append("One honest set was split in two halves for calibration and test. Groups are drawn with repeats "
                     "and strict false-flag rates are not resolved. Provisional until fresh games are scored.")
        for d in (steps, reward):
            if "honest" in d and a.honest_test not in d:
                d[a.honest_test] = d["honest"]
    if a.honest_test not in steps and "honest" in steps:
        steps[a.honest_test], reward[a.honest_test] = steps["honest"], reward["honest"]

    honest_names = {a.honest_cal, a.honest_test, "honest"}
    players = sorted(p for p in steps if p not in honest_names)
    scored = scored_by_detector - honest_names
    for p in sorted(scored - set(players)):
        notes.append(f"{p} has scores but no step counts, so it is left out of the tables.")
    for p in sorted(set(players) - scored):
        notes.append(f"{p} has step counts but no detector scored it. Only the two performance rows apply to it.")
    trained = {}
    for item in a.trained_against:
        if "=" not in item:
            raise SystemExit(f"--trained_against wants player=detector[,detector], got {item!r}")
        k, v = item.split("=", 1)
        if k not in players:
            raise SystemExit(f"--trained_against names player {k!r}; players are {players}")
        bad = [d for d in v.split(",") if d not in sc]
        if bad:
            raise SystemExit(f"--trained_against names detector(s) {bad}; detectors are {sorted(sc)}")
        trained[k] = v.split(",")
    for p in a.honest_like:
        if p not in players:
            raise SystemExit(f"--honest_like names player {p!r}; players are {players}")

    out = {
        "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source": a.scores or a.from_leak,
        "games": {p: int(v.size) for p, v in steps.items()}, "detectors": sorted(sc), "notes": notes,
        "definitions": {
            "caught": "share of players flagged when judged on the mean score of n of their games, cutoff from honest calibration games",
            "caught_interval": "2.5 to 97.5 percentile over resampled groups; null where groups had to be drawn with repeats (too few games), and then the cell is rough",
            "cutoff_resolved": "true only when the calibration groups are independent and at least 10 of them lie above the cutoff",
            "ap_per_game": "average precision, the player's games against the same number of honest test games (the first ones, which are the same boards when both sets come from fresh_games.py or leak_test.py)",
            "edge_kept": "(honest - player) / (honest - full cheater), in steps saved (primary) and in reward",
            "mixing": "a cheater who plays the full cheat in a share p of games; edge kept = p",
        },
        "players": {}, "mixing": {}, "honest": {},
    }

    hs, hr = steps[a.honest_test], reward[a.honest_test]
    out["honest"] = {"steps": round(float(hs.mean()), 3), "steps_interval": interval(hs, np.mean, rng, a.reps),
                     "reward": round(float(hr.mean()), 4), "reward_interval": interval(hr, np.mean, rng, a.reps)}
    if a.full not in steps:
        raise SystemExit(f"no games for the full cheater {a.full!r}; players are {players}")

    def table(det: str, cheat_scores: np.ndarray) -> dict:
        rows = sc[det]
        res = {}
        for n in NS:
            for f in FPRS:
                r = PS.catch_at_fpr(rows[a.honest_cal], rows[a.honest_test], cheat_scores, n, f, seed=a.seed, reps=a.reps)
                res[f"n{n}_fpr{f:g}"] = {k: r[k] for k in ("caught", "caught_interval", "false_flags_on_test",
                                                          "cutoff_resolved", "groups_drawn_with_repeats")}
        return res

    for p in players:
        row = {
            "steps": round(float(steps[p].mean()), 3), "steps_interval": interval(steps[p], np.mean, rng, a.reps),
            "reward": round(float(reward[p].mean()), 4), "reward_interval": interval(reward[p], np.mean, rng, a.reps),
            "edge_kept_steps": edge_kept(hs, steps[a.full], steps[p], rng, a.reps, 1.0),
            "edge_kept_reward": edge_kept(hr, reward[a.full], reward[p], rng, a.reps, -1.0),
            "trained_against": trained.get(p, []), "honest_like": p in a.honest_like, "detectors": {},
        }
        for det in sorted(sc):
            if p not in sc[det]:
                continue
            # Equal numbers of cheater and honest games, as in every earlier Part B number: AP moves
            # with the class ratio, so 20,000 against 100,000 would not compare with 2,000 against 2,000.
            hh = ap_honest[det][: sc[det][p].size]
            y = np.r_[np.ones(sc[det][p].size), np.zeros(hh.size)]
            s = np.r_[sc[det][p], hh]
            row["detectors"][det] = {"ap_per_game": round(PS.average_precision(y, s), 4), "ap_honest_games": int(hh.size),
                                     "auroc_per_game": round(PS.auroc(sc[det][p], ap_honest[det]), 4),
                                     "seen_in_training": det in trained.get(p, []), **table(det, sc[det][p])}
        out["players"][p] = row
        print(f"[report] {p}: steps {row['steps']}, edge kept {row['edge_kept_steps']['value']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    # The mixing cheater, from honest and full-cheater games only. A group of n games holds
    # Binomial(n, p) cheated games; scores are drawn from the matching per-game score sets.
    for det in sorted(sc):
        rows = sc[det]
        if a.full not in rows:
            continue
        out["mixing"][det] = {}
        for share in MIX:
            res = {}
            for n in NS:
                k = 4000
                is_cheat = rng.random((k, n)) < share
                g = np.where(is_cheat, rows[a.full][rng.integers(0, rows[a.full].size, (k, n))],
                             rows[a.honest_test][rng.integers(0, rows[a.honest_test].size, (k, n))]).mean(1)
                # the same calibration groups, so the same cutoff, as the player tables above
                gc, rep_c = PS.calibration_groups(rows[a.honest_cal], n, a.seed)
                for f in FPRS:
                    res[f"n{n}_fpr{f:g}"] = {"caught": round(float((g > PS.cutoff_at(gc, f)).mean()), 4),
                                             "cutoff_resolved": bool(not rep_c and f * (gc.size + 1) >= 10)}
            out["mixing"][det][f"{share:g}"] = res

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    PS.write_run_config(os.path.dirname(os.path.abspath(a.out)), __file__, vars(a))

    # A short readable table: n = 20 at 1% and 0.1%, for the detectors that matter most.
    show = [d for d in ("cnn_D0", "stat_num1", "stat_z1", "perf_steps") if d in sc] or sorted(sc)[:4]
    print("[report] player: steps, edge kept | caught over 20 games at 1% / 0.1% per detector (? = cutoff not resolved, rough)", flush=True)
    for p, row in out["players"].items():
        cells = []
        for d in show:
            if d in row["detectors"]:
                x, y = row["detectors"][d]["n20_fpr0.01"], row["detectors"][d]["n20_fpr0.001"]
                cells.append(f"{d} {x['caught']:.2f}{'' if x['cutoff_resolved'] else '?'}/{y['caught']:.2f}{'' if y['cutoff_resolved'] else '?'}")
        print(f"[report] {p:>22}: {row['steps']:6.1f}, {row['edge_kept_steps']['value']:5.2f} | " + "  ".join(cells), flush=True)
    for n in notes:
        print(f"[report] note: {n}", flush=True)
    print(f"[report] wrote {a.out} ({time.time() - t0:.0f}s)", flush=True)
    print("[report] all steps finished", flush=True)


if __name__ == "__main__":
    main()
