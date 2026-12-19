"""Test a run's final detector on cheats it never trained on.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The question: does a detector that went through the self-play rounds catch new kinds of
cheating better than a detector that only ever saw the plain ESP cheater? Both are made with
the same recipe (fix_detector.py) and the same number of games, so the rounds are the only
difference. In the rerun's league that is its last detector against its D0.

Cheats in the test, 2,000 games each on the test seeds, none seen by any detector:

  partial ESP   a see-through sight window of 5x5 or 7x7 cells (unseen_env.py), played by a
                cheater trained for it (unseen_train.py) and by an untrained one
  toggle        the honest agent, switched to the ESP cheater for 25% or 50% of each game
  other runs    round cheaters and held-out cheaters saved by the first 100M run and by the
                pilot run. The pilot's agents are weaker, so their games differ in more than
                the cheat. For a rerun on the pilot agents, swap the two with --old_tag,
                --old_what, --other_tag and --other_what.

For reference the table also has the rerun's own cheaters, which its detectors did train on.

Writes `<out_dir>/unseen_metrics.json`. Reads the runs, writes only under `--out_dir`. Safe
to run again: game files that exist are kept.

    python unseen_test.py --run_dir /vol/runs/final_fix_s0 --old /vol/runs/final_s0 \
        --pilot /vol/runs/pilot_s0 --partial_dir /vol/unseen/final_fix_s0/partial5 \
        --out_dir /vol/unseen/final_fix_s0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import fix_detector as fd  # noqa: E402
import unseen_gen  # noqa: E402


def load(run_dir: str) -> dict | None:
    path = os.path.join(run_dir, "league.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def entry(items: list[dict], name: str) -> dict | None:
    return next((x for x in items if x["name"] == name), None)


def play_stats(test_path: str) -> dict | None:
    rew, ln = test_path.replace(".npy", "_total_rew.npy"), test_path.replace(".npy", "_traj_len.npy")
    if not (os.path.exists(rew) and os.path.exists(ln)):
        return None
    return {"mean_reward": round(float(np.load(rew).mean()), 4), "mean_steps": round(float(np.load(ln).mean()), 2)}


def ap_diff(s_a: tuple, s_b: tuple, reps: int = 1000, seed: int = 0) -> dict:
    """AP of detector A minus detector B on the same resampled games. Each is (cheater, honest) scores."""
    from sklearn.metrics import average_precision_score

    (ca, ha), (cb, hb) = s_a, s_b
    y = np.concatenate([np.ones(len(ca)), np.zeros(len(ha))])
    rng = np.random.default_rng(seed)
    d = np.empty(reps)
    for i in range(reps):
        ic, ih = rng.integers(0, len(ca), len(ca)), rng.integers(0, len(ha), len(ha))
        d[i] = (average_precision_score(y, np.concatenate([ca[ic], ha[ih]]))
                - average_precision_score(y, np.concatenate([cb[ic], hb[ih]])))
    full = (average_precision_score(y, np.concatenate([ca, ha]))
            - average_precision_score(y, np.concatenate([cb, hb])))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": round(float(full), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "share_of_resamples_above_0": round(float((d > 0).mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser("Test the final detector on unseen cheats")
    ap.add_argument("--run_dir", required=True, help="the run whose detectors are tested")
    ap.add_argument("--old", default="", help="an earlier run on the same base agents")
    ap.add_argument("--pilot", default="", help="a run on other base agents")
    ap.add_argument("--old_tag", default="first100M", help="short name of --old in the tables")
    ap.add_argument("--old_what", default="first 100M run", help="how --old is described")
    ap.add_argument("--other_tag", default="pilot", help="short name of --pilot in the tables")
    ap.add_argument("--other_what", default="pilot run", help="how --pilot is described")
    ap.add_argument("--partial_dir", default="", help="folder of unseen_train.py with final.zip")
    ap.add_argument("--partial_radius", type=int, default=2, help="the radius that cheater trained at")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", default="", help="default: the league's test seeds")
    ap.add_argument("--check_games", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3, help="rounds the run must have finished")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)

    t0 = time.time()
    league = load(a.run_dir)
    if league is None or entry(league["detectors"], f"D{a.rounds}") is None:
        print(f"[unseen] {a.run_dir} has no D{a.rounds} in this view of storage", flush=True)
        sys.exit(75)
    grid = league["env"]["grid_size"]
    honest, pure = league["honest"]["path"], entry(league["cheaters"], "pure")["path"]
    honest_test = league["honest"]["data"]["test"]
    lo, hi = league["seed_ranges"]["test"]
    seeds = unseen_gen.parse_seeds(a.seeds) if a.seeds else list(range(lo, hi + 1))
    data = os.path.join(a.out_dir, "data")
    os.makedirs(data, exist_ok=True)
    env = league["env"]
    notes = []

    # ---------------------------------------------------------------- 1. games
    def games(name: str, job: dict, which: list[int] | None = None) -> str:
        out = os.path.join(data, f"{name}_test.npy")
        want = which or seeds
        if os.path.exists(out) and fd.rows(out) == len(want):
            print(f"[unseen] {name}: games already there", flush=True)
        else:
            base = {"env": env, "radius": 2, "share": 0.25, "block": 10, "plain_kind": "cheater", "cheater": ""}
            unseen_gen.generate(dict(base, **job), want, out, a.workers)
        return out

    # This file's own game loop against the repo's: the plain cheater on the first test seeds
    # should come out as the saved games did.
    n_check = min(a.check_games, len(seeds))
    check = games("check_pure", {"kind": "plain", "policy": pure}, list(range(lo, lo + n_check)))
    saved = np.load(entry(league["cheaters"], "pure")["data"]["test"], mmap_mode="r")[:n_check]
    mine = np.load(check)
    same = int(sum(np.allclose(mine[i], saved[i]) for i in range(n_check)))
    print(f"[unseen] check: {same} of {n_check} plain-cheater games match the saved ones exactly", flush=True)
    seeds_match = seeds[:n_check] == list(range(lo, lo + n_check))

    trained = os.path.join(a.partial_dir, "final.zip") if a.partial_dir else ""
    if os.environ.get("UNSEEN_REQUIRE_PARTIAL") and not os.path.exists(trained):
        # The training finished, so a missing file means this container has an old view of storage.
        print(f"[unseen] {trained} is not in this view of storage", flush=True)
        sys.exit(75)
    r = a.partial_radius
    new = []  # (name, label, path)
    if trained and os.path.exists(trained):
        for rad in sorted({r, 3}):
            side = 2 * rad + 1
            label = f"partial ESP {side}x{side}, trained" + ("" if rad == r else f" at {2 * r + 1}x{2 * r + 1}")
            new.append((f"partial{side}_trained", label, games(f"partial{side}_trained", {"kind": "partial", "radius": rad, "policy": trained})))
    else:
        notes.append("no trained partial ESP cheater was found, so only untrained ones are in the test")
    init = pure
    if a.partial_dir and os.path.exists(os.path.join(a.partial_dir, "train.json")):
        with open(os.path.join(a.partial_dir, "train.json")) as f:
            init = json.load(f)["init"]
    for rad in sorted({r, 3}):
        side = 2 * rad + 1
        new.append((f"partial{side}_untrained", f"partial ESP {side}x{side}, untrained",
                    games(f"partial{side}_untrained", {"kind": "partial", "radius": rad, "policy": init})))
    for share in (0.25, 0.5):
        pct = int(share * 100)
        new.append((f"toggle{pct}", f"toggle, cheating in {pct}% of blocks",
                    games(f"toggle{pct}", {"kind": "toggle", "policy": honest, "cheater": pure, "share": share})))
    print(f"[unseen] finished: games ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- 2. who is scored
    cheaters = [(n, lab, p, "new") for n, lab, p in new]
    for tag, run, what in ((a.old_tag, a.old, a.old_what), (a.other_tag, a.pilot, a.other_what)):
        other = load(run) if run else None
        if other is None:
            continue
        for c in other["cheaters"]:
            if c["name"].startswith("C") and c["name"] != "C0" and os.path.exists(c["data"]["test"]):
                cheaters.append((f"{tag}_{c['name']}", f"{what}, round {c['name'][1:]} cheater", c["data"]["test"], "other_run"))
        for h in other.get("heldout", []):
            if os.path.exists(h["data"]["test"]):
                cheaters.append((f"{tag}_{h['name']}", f"{what}, held-out {h['name']}", h["data"]["test"], "other_run"))
        if run == a.pilot:
            p = entry(other["cheaters"], "pure")
            cheaters.append((f"{tag}_pure", f"{what}, plain ESP cheater", p["data"]["test"], "other_run"))
    for c in league["cheaters"]:
        if os.path.exists(c["data"]["test"]):
            cheaters.append((f"own_{c['name']}", f"this run, {c['name']}", c["data"]["test"], "trained_on"))

    last = f"D{a.rounds}"
    detectors = [(f"rerun_{d['name']}", d["path"]) for d in league["detectors"] if os.path.exists(d["path"])]
    old = load(a.old) if a.old else None
    if old is not None:
        detectors += [(f"{a.old_tag}_{d['name']}", d["path"]) for d in old["detectors"] if os.path.exists(d["path"])]
        detectors += [(f"{a.old_tag}_{b['name']}", b["path"]) for b in old.get("baselines", [])
                      if b["path"].endswith(".ckpt") and os.path.exists(b["path"])]

    # ---------------------------------------------------------------- 3. scores
    table = fd.table(detectors, [(n, p) for n, _, p, _ in cheaters], honest_test, grid)
    final, base = f"rerun_{last}", "rerun_D0"
    sh = {d: fd.scores(dict(detectors)[d], honest_test, grid) for d in (final, base)}
    versus = {}
    for n, _, p, _ in cheaters:
        sc = {d: fd.scores(dict(detectors)[d], p, grid) for d in (final, base)}
        versus[n] = ap_diff((sc[final], sh[final]), (sc[base], sh[base]), a.reps)
    print(f"[unseen] finished: scores ({time.time() - t0:.0f}s)", flush=True)

    play = {"honest": play_stats(honest_test)}
    for n, _, p, _ in cheaters:
        play[n] = play_stats(p)
    metas = {}
    for n, _, p in new:
        with open(p.replace(".npy", ".meta.json")) as f:
            metas[n] = json.load(f)

    out = {
        "run": a.run_dir, "final_detector": final, "baseline_detector": base,
        "what": "per-game AP and per-player scores of every detector against every cheater's test games; "
                "final_minus_baseline is AP(final) - AP(baseline) with a bootstrap interval over games",
        "test_seeds": [seeds[0], seeds[-1]], "honest_test": honest_test,
        "loop_check": {"games": n_check, "identical_to_saved": same, "same_seeds": seeds_match},
        "cheaters": {n: {"label": lab, "group": g, "test": p} for n, lab, p, g in cheaters},
        "play": play, "new_games": metas, "notes": notes,
        "table": table, "final_minus_baseline": versus,
        "seconds": round(time.time() - t0, 1),
    }
    path = os.path.join(a.out_dir, "unseen_metrics.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)

    print(f"\n[unseen] per-game AP. baseline = {base} (plain cheater only), final = {final}. 20 = share caught at 1% "
          f"false flags over 20 games per player", flush=True)
    print(f"{'cheater':<28}{'reward':>8}{'steps':>7}{'base':>8}{'final':>8}{'diff':>8}  {'95% interval':<18}{'base20':>8}{'final20':>8}")
    for n, _, _, g in cheaters:
        b, f_ = table[base][n], table[final][n]
        v, pl = versus[n], play[n] or {}
        print(f"{n:<28}{pl.get('mean_reward', float('nan')):>8.3f}{pl.get('mean_steps', float('nan')):>7.1f}"
              f"{b['per_game']['ap']:>8.3f}{f_['per_game']['ap']:>8.3f}{v['diff']:>+8.3f}  "
              f"{str(v['ci95']):<18}{b['per_player']['20']['tpr_at_fpr01']:>8.3f}{f_['per_player']['20']['tpr_at_fpr01']:>8.3f}  {g}")
    print(f"honest games: {play['honest']}")
    for note in notes:
        print(f"[unseen] note: {note}")
    print(f"[unseen] wrote {path}")
    print("[unseen] all steps finished", flush=True)


if __name__ == "__main__":
    main()
