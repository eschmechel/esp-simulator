"""Get a new seed's base agents ready for the rerun loop (fix_loop.py).

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

fix_loop.py reads a "source run": a league with the honest agent, the plain cheater, the
mixed agent C0 and their round 0 games, plus 30,000 more plain-cheater games and 30,000 more
honest games. For seed 0 those came out of the first full run. For a new seed this script
makes just those pieces and skips the old loop's rounds:

  1. copies each agent's last checkpoint to the snapshot folder,
  2. runs bootstrap (league.json, round 0 games, C0, the old-recipe D0),
  3. plays the extra plain-cheater games (the "matched" games of baseline.py, same seeds),
  4. plays the extra honest games (same seeds as fix_test.py).

Safe to run again: a file that is whole is kept.

    python seed_prep.py --run_dir /vol/runs/final_s1 --tag s1 --seed 1 \
        --honest_dir /vol/base64/honest_s1 --pure_dir /vol/base64/cheater_s1
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

REPO = os.environ.get("SELFPLAY_REPO", "/app")
sys.path.insert(0, REPO)

MATCHED_BASE = 5_000_000
HONEST_BASE = 6_000_000
CHUNK = 10_000
CHUNKS = 3


def say(*a) -> None:
    print(f"[prep] {time.strftime('%H:%M:%S')}", *a, flush=True)


def zip_ok(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def newest(folder: str) -> tuple[str | None, int]:
    found = []
    for path in glob.glob(os.path.join(folder, "rl_model_*_steps.zip")):
        m = re.search(r"rl_model_(\d+)_steps\.zip$", path)
        if m:
            found.append((int(m.group(1)), path))
    for steps, path in sorted(found, reverse=True):
        if zip_ok(path):
            return path, steps
    return None, 0


def whole(path: str, n: int) -> bool:
    import numpy as np

    try:
        return all(len(np.load(path.replace(".npy", f"{s}.npy"), mmap_mode="r")) == n
                   for s in ("", "_traj_len", "_total_rew"))
    except Exception:
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--tag", required=True, help="short name of the seed in file names, like s1")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--honest_dir", required=True)
    p.add_argument("--pure_dir", required=True)
    p.add_argument("--snap_dir", default="/vol/base64_snap")
    p.add_argument("--steps", type=int, default=100_000_000, help="steps each agent must have reached")
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--chunk", type=int, default=CHUNK, help="games per extra file (trial runs: smaller)")
    a = p.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.run_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)
    run = os.path.abspath(a.run_dir)

    snap = {}
    os.makedirs(a.snap_dir, exist_ok=True)
    for agent, folder in (("honest", a.honest_dir), ("cheater", a.pure_dir)):
        dst = os.path.join(a.snap_dir, f"{agent}_{a.tag}_final.zip")
        if not zip_ok(dst):
            src, steps = newest(folder)
            if src is None or steps < a.steps:
                say(f"not starting: {agent} is at {steps} steps in this machine's view of storage, needs {a.steps}")
                sys.exit(75)
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            say(f"copied {src} to {dst}")
        snap[agent] = dst

    lp = os.path.join(run, "league.json")
    if not os.path.exists(lp):
        r0 = os.path.join(run, "round_0")
        if os.path.exists(r0):
            dst = f"{r0}.aside_{int(time.time())}"
            say(f"moving unfinished {r0} to {dst}")
            os.rename(r0, dst)
        cmd = [sys.executable, "-m", "selfplay.bootstrap", "--run_dir", run, "--honest", snap["honest"],
               "--pure", snap["cheater"], "--games_train", "10000", "--games_val", "2000", "--games_test", "2000",
               "--det_max_epochs", "15", "--seed", str(a.seed), "--parallel", str(a.parallel)]
        say("$", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=REPO)
    with open(lp) as f:
        lg = json.load(f)

    from selfplay import common as C

    n = a.chunk * CHUNKS
    matched = (MATCHED_BASE, MATCHED_BASE + n - 1)
    more = [(HONEST_BASE + i * CHUNK, HONEST_BASE + i * CHUNK + a.chunk - 1) for i in range(CHUNKS)]
    for name, rng in [("matched_train", matched)] + [(f"fix_honest_more{i}", r) for i, r in enumerate(more)]:
        for other, o in lg["seed_ranges"].items():
            if other != "matched_train" and C.ranges_overlap(tuple(rng), tuple(o)):
                raise SystemExit(f"seed range {name} {rng} overlaps {other} {o}")

    pure = next(c for c in lg["cheaters"] if c["name"] == "pure")
    out = os.path.join(run, "baselines", "matched", "pure_train.npy")
    if whole(out, n):
        say(f"{out}: already whole, kept")
    else:
        t = time.time()
        C.gen_data("pure", pure["path"], matched, out, lg["env"], os.path.join(run, "baselines", "matched", "gendata.log"), a.parallel)
        say(f"plain-cheater games {matched[0]}-{matched[1]}: played in {time.time() - t:.0f}s")
    if lg["seed_ranges"].get("matched_train") != list(matched):
        lg["seed_ranges"]["matched_train"] = list(matched)
        with open(lp + ".tmp", "w") as f:
            json.dump(lg, f, indent=2)
        os.replace(lp + ".tmp", lp)

    for i, rng in enumerate(more):
        out = os.path.join(run, "fix_data", f"honest_more{i}.npy")
        if whole(out, a.chunk):
            say(f"{out}: already whole, kept")
            continue
        t = time.time()
        C.gen_data("honest", lg["honest"]["path"], rng, out, lg["env"], os.path.join(run, "fix_data", "gendata.log"), a.parallel)
        if not whole(out, a.chunk):
            raise SystemExit(f"{out} is not whole after generation")
        say(f"honest games {rng[0]}-{rng[1]}: played in {time.time() - t:.0f}s")
    say("all steps finished")


if __name__ == "__main__":
    main()
