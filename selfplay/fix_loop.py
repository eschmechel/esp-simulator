"""Rerun the self-play rounds with the fixed detector step, on a finished run's base agents.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The first loop's detectors memorised their games (see fix_test.py), so its cheaters trained
against weak detectors. This rerun puts the fix inside the loop: each round's cheater trains
against a detector made with the fixed recipe, then the next detector is made the same way.

It reads a finished run (`--src`) and writes only under `--run_dir`:

  1. league.json that points at the source run's honest agent, pure cheater, mixed agent C0
     and their saved games. Nothing is copied or replayed.
  2. D0 again, with the fixed recipe: honest games against pure-cheater games.
  3. The rounds, through fix_round.py. A round picks up inside itself after an interruption.
  4. Scores: rounds.csv, crossplay_ap.csv and fix_metrics.json, which adds scores per player
     over several games and the source run's old detectors against the new cheaters.

Safe to run again after an interruption.

    python fix_loop.py --run_dir /vol/runs/final_fix_s0 --src /vol/runs/final_s0 \
        --honest_more A.npy B.npy C.npy --honest_more_seeds 6000000-6029999
"""

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.environ.get("SELFPLAY_REPO", "/app")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def sh(cmd: list[str]) -> None:
    print(f"[chain] {time.strftime('%H:%M:%S')} $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def mark(text: str) -> None:
    # The supervisor reads these lines as progress.
    print(f"[chain] finished: {text}", flush=True)


def aside(path: str) -> None:
    if os.path.exists(path):
        dst = f"{path}.aside_{int(time.time())}"
        print(f"[chain] moving unfinished {path} to {dst}", flush=True)
        os.rename(path, dst)


def storage_is_old(path: str, max_age_s: float, now: float) -> str:
    """Same check as chain.py: an old supervisor status file means this machine's view of storage is old."""
    try:
        if not os.path.exists(path):
            return ""
        with open(path) as f:
            first = f.readline().strip()
        if not first.startswith("checked "):
            return ""
        import calendar
        age = now - calendar.timegm(time.strptime(first[len("checked "):], "%Y-%m-%d %H:%M:%SZ"))
        return f"the supervisor's status file is {int(age)} s old" if age > max_age_s else ""
    except Exception:
        return ""


def load(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def save(path: str, obj) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(path + ".tmp", path)


def build_league(a, run: str) -> dict:
    src = load(os.path.join(a.src, "league.json"))
    by = {c["name"]: c for c in src["cheaters"]}
    lo, hi = (int(v) for v in a.honest_more_seeds.split("-"))
    ranges = {k: src["seed_ranges"][k] for k in ("base_train", "base_val", "test", "matched_train")}
    ranges["fix_honest_more"] = [lo, hi]
    pure = dict(by["pure"], data=dict(by["pure"]["data"], train_more=[os.path.join(a.src, "baselines", "matched", "pure_train.npy")]))
    c0 = dict(by["C0"], in_pool=False, data={"test": by["C0"]["data"]["test"]})
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_run": a.src,
        "note": "rounds rerun with the fixed detector step (fix_detector.py); round 0 files belong to the source run",
        "env": src["env"], "seed": src["seed"], "cls_type": src["cls_type"], "seed_ranges": ranges,
        "honest": {"path": src["honest"]["path"], "data": dict(src["honest"]["data"], train_more=list(a.honest_more))},
        "cheaters": [pure, c0], "detectors": [], "heldout": [], "rounds": [],
    }


def files_of(lg: dict) -> list[str]:
    out = [lg["honest"]["path"]] + [v for k, v in lg["honest"]["data"].items() if k != "train_more"]
    out += lg["honest"]["data"]["train_more"]
    for c in lg["cheaters"]:
        out += [c["path"]] + [v for k, v in c["data"].items() if k != "train_more"] + c["data"].get("train_more", [])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--src", required=True, help="finished run to take the base agents and round 0 games from")
    p.add_argument("--honest_more", nargs="+", required=True, help="extra honest game files of the same honest agent")
    p.add_argument("--honest_more_seeds", required=True, help="game seeds of those files, as lo-hi")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--adv_coef", type=float, default=0.3)
    p.add_argument("--cheater_steps", type=int, default=2_000_000)
    p.add_argument("--num_processes", type=int, default=4)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--games_train", type=int, default=20000)
    p.add_argument("--games_val", type=int, default=2000)
    p.add_argument("--det_max_epochs", type=int, default=40)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val_select", choices=["mix", "own"], default=None,
                   help="cheater side of a round detector's validation games: the training mix, or only that "
                        "round's own cheater as in the runs before Dec 18. Default: $FIX_VAL_SELECT, else mix")
    a = p.parse_args()
    a.val_select = a.val_select or os.environ.get("FIX_VAL_SELECT") or "mix"
    if a.val_select not in ("mix", "own"):
        raise SystemExit(f"FIX_VAL_SELECT must be mix or own, not {a.val_select!r}")
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.run_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)
    run, py = os.path.abspath(a.run_dir), sys.executable
    a.src = os.path.abspath(a.src)
    why = storage_is_old(os.environ.get("CHAIN_STATUS_FILE", "/vol/watch/status.txt"),
                         float(os.environ.get("CHAIN_STATUS_MAX_AGE_S", "900")), time.time())
    if why:
        print(f"[chain] not starting: this machine's view of storage is out of date ({why})", flush=True)
        sys.exit(75)

    import fix_detector as F
    from selfplay import common as C

    lp = os.path.join(run, "league.json")
    lg = load(lp)
    if lg is None:
        # Round 0 here is only the new D0. A folder left by a cut start is moved aside.
        aside(os.path.join(run, "round_0"))
        os.makedirs(os.path.join(run, "round_0"), exist_ok=True)
        lg = build_league(a, run)
        missing = [f for f in files_of(lg) if not os.path.exists(f)]
        if missing:
            print(f"[chain] not starting: files missing from this machine's view of storage: {missing[:5]}", flush=True)
            sys.exit(75)
        for name, rng in [("fix_honest_more", lg["seed_ranges"]["fix_honest_more"])]:
            for other, o in lg["seed_ranges"].items():
                if other != name and C.ranges_overlap(tuple(rng), tuple(o)):
                    raise SystemExit(f"seed range {name} {rng} overlaps {other} {o}")
        pure = lg["cheaters"][0]
        n = 2 * a.games_train
        cheat = F.spread(F.train_files(pure), n)
        honest = F.spread(F.train_files(lg["honest"]), sum(k for _, k in cheat))
        print(f"[chain] {time.strftime('%H:%M:%S')} $ D0 with the fixed recipe: {sum(k for _, k in honest)} honest vs "
              f"{sum(k for _, k in cheat)} pure-cheater games, {a.det_max_epochs} passes", flush=True)
        det = os.path.join(run, "round_0", "detector.ckpt")
        info = F.fit(honest, cheat, lg["honest"]["data"]["val"], pure["data"]["val"], det, lg["env"]["grid_size"],
                     a.det_max_epochs, a.seed * 1000, int(os.environ.get("FIX_DET_THREADS", "8")), "D0")
        lg["detectors"].append({"name": "D0", "round": 0, "path": det, "train": info})
        lg["rounds"].append({"round": 0, "cheater": "C0", "detector": "D0"})
        save(lp, lg)
        mark(f"D0 with the fixed recipe, best pass {info['best_epoch'] + 1} of {info['epochs_run']}, val loss {info['best_val_loss']:.4f}")

    done = max(r["round"] for r in load(lp)["rounds"])
    if done < a.rounds:
        nxt = os.path.join(run, f"round_{done + 1}")
        if not os.path.exists(os.path.join(nxt, "progress.json")):
            aside(nxt)
        # One rule per run: a run whose earlier rounds picked their best pass one way must not go on
        # the other way without anyone noticing. Records from before Dec 18 carry no field: they are "own".
        had = sorted({str(d.get("train", {}).get("val_select_asked", d.get("train", {}).get("val_select", "own")))
                      for d in load(lp)["detectors"] if d.get("round", 0) >= 1})
        if had and had != [a.val_select]:
            raise SystemExit(f"[chain] this run's finished rounds used --val_select {'/'.join(had)}, and this start says "
                             f"{a.val_select}. Pass --val_select {had[0]} to finish it the same way, or start a new run folder.")
        os.environ["FIX_VAL_SELECT"] = a.val_select  # read by fix_detector.detector_step in the round process
        sh([py, "-u", os.path.join(HERE, "fix_round.py"), "--run_dir", run, "--rounds", str(a.rounds - done),
            "--adv_coef", str(a.adv_coef), "--cheater_steps", str(a.cheater_steps),
            "--num_processes", str(a.num_processes), "--n_steps", str(a.n_steps), "--seed", str(a.seed),
            "--games_train", str(a.games_train), "--games_val", str(a.games_val),
            "--det_max_epochs", str(a.det_max_epochs), "--parallel", str(a.parallel)])

    lg = load(lp)
    grid = lg["env"]["grid_size"]
    cheaters = [(c["name"], c["data"]["test"]) for c in lg["cheaters"] if "test" in c["data"]]
    dets = [(d["name"], d["path"]) for d in lg["detectors"]]
    src = load(os.path.join(a.src, "league.json"))
    old = [("old_" + d["name"], d["path"]) for d in src["detectors"]]
    old += [("old_" + b["name"], b["path"]) for b in src.get("baselines", [])]
    old = [(n, pth) for n, pth in old if os.path.exists(pth)]
    res = {
        "run": run, "source_run": a.src, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "what": "new_detectors are this rerun's. old_detectors are the source run's, scored on this rerun's cheaters. "
                "per_player keys are the number of games averaged per player.",
        "new_detectors": F.table(dets, cheaters, lg["honest"]["data"]["test"], grid),
        "old_detectors": F.table(old, cheaters, lg["honest"]["data"]["test"], grid),
        "detector_training": {d["name"]: {k: d["train"].get(k) for k in ("best_epoch", "epochs_run", "best_val_loss", "games_honest", "games_cheater", "pool")}
                              for d in lg["detectors"]},
    }
    save(os.path.join(run, "fix_metrics.json"), res)
    for name in ["rounds.csv", "crossplay_ap.csv"]:
        path = os.path.join(run, name)
        if os.path.exists(path):
            print(f"[chain] ---- {name}", flush=True)
            print(open(path).read(), flush=True)
    print("[chain] ---- score per game (AP) and share of cheaters caught at 1% false flags over 20 games", flush=True)
    for part in ("new_detectors", "old_detectors"):
        for d, row in res[part].items():
            print(f"[chain] {d:>18}: " + "  ".join(
                f"{c} {v['per_game']['ap']:.3f}/{v['per_player']['20']['tpr_at_fpr01']:.2f}" for c, v in row.items()), flush=True)
    print("[chain] all steps finished", flush=True)


if __name__ == "__main__":
    main()
