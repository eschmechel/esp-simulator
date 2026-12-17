"""Run Part B end to end on one pair of base agents. Safe to run again after an interruption.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Order: bootstrap, rounds, matched baseline, joint baseline, held-out scoring. Each step is
skipped when league.json shows it finished. A folder left by a step that was cut off is
moved aside (never deleted) before the step runs again. Rounds and the joint baseline are
the exceptions: they run through round_resume.py and joint_resume.py, which carry on from
where they were cut off.

    python chain.py --run_dir /vol/runs/pilot_s0 --honest H.zip --pure C.zip --rounds 3
"""

import argparse
import json
import os
import subprocess
import sys
import time


def sh(cmd: list[str]) -> None:
    print(f"[chain] {time.strftime('%H:%M:%S')} $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def aside(path: str) -> None:
    if os.path.exists(path):
        dst = f"{path}.aside_{int(time.time())}"
        print(f"[chain] moving unfinished {path} to {dst}", flush=True)
        os.rename(path, dst)


def league(run: str):
    p = os.path.join(run, "league.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--honest", required=True)
    p.add_argument("--pure", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--adv_coef", type=float, default=0.3)
    p.add_argument("--cheater_steps", type=int, default=2_000_000)
    p.add_argument("--num_processes", type=int, default=4)
    p.add_argument("--games_train", type=int, default=10000)
    p.add_argument("--games_val", type=int, default=2000)
    p.add_argument("--games_test", type=int, default=2000)
    p.add_argument("--det_max_epochs", type=int, default=15)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip_optimal", action="store_true")
    a = p.parse_args()
    run, py = os.path.abspath(a.run_dir), sys.executable
    par = ["--parallel", str(a.parallel)]
    sizes = ["--games_train", str(a.games_train), "--games_val", str(a.games_val)]
    det = ["--det_max_epochs", str(a.det_max_epochs)]

    if league(run) is None:
        aside(os.path.join(run, "round_0"))
        sh([py, "-m", "selfplay.bootstrap", "--run_dir", run, "--honest", a.honest, "--pure", a.pure,
            "--games_test", str(a.games_test), "--seed", str(a.seed)] + sizes + det + par)

    done = max(r["round"] for r in league(run)["rounds"])
    if done < a.rounds:
        # round_resume.py keeps progress.json in the round's folder and picks up inside the
        # round. A folder without that file comes from a run that cannot be picked up.
        nxt = os.path.join(run, f"round_{done + 1}")
        if not os.path.exists(os.path.join(nxt, "progress.json")):
            aside(nxt)
        sh([py, "-u", os.path.join(HERE, "round_resume.py"), "--run_dir", run, "--rounds", str(a.rounds - done),
            "--adv_coef", str(a.adv_coef), "--cheater_steps", str(a.cheater_steps),
            "--num_processes", str(a.num_processes), "--seed", str(a.seed)] + sizes + det + par)

    lg = league(run)
    if "matched_pure" not in [b["name"] for b in lg.get("baselines", [])]:
        aside(os.path.join(run, "baselines", "matched"))
        if "matched_train" in lg["seed_ranges"]:
            del lg["seed_ranges"]["matched_train"]
            with open(os.path.join(run, "league.json"), "w") as f:
                json.dump(lg, f, indent=2)
        sh([py, "-m", "selfplay.baseline", "--run_dir", run, "--matched", "--seed", str(a.seed)] + par)

    joint = f"joint_l{a.adv_coef:g}"
    if joint not in [h["name"] for h in league(run)["heldout"]]:
        # joint_resume.py saves along the way and goes on from its last save. A folder without
        # its progress file comes from a run that cannot be picked up.
        jdir = os.path.join(run, "baselines", "joint")
        if not os.path.exists(os.path.join(jdir, "train_progress.json")):
            aside(jdir)
        sh([py, "-u", os.path.join(HERE, "joint_resume.py"), "--run_dir", run, "--joint", "--num_processes", str(a.num_processes),
            "--seed", str(a.seed)] + par)

    if not a.skip_optimal and "optimal" not in [h["name"] for h in league(run)["heldout"]]:
        try:
            sh([py, "-m", "selfplay.eval", "--run_dir", run, "--add_heldout", "optimal", "optimal", "none"] + par)
        except subprocess.CalledProcessError as e:
            print(f"[chain] optimal held-out cheater failed ({e.returncode}), going on without it", flush=True)

    sh([py, "-m", "selfplay.eval", "--run_dir", run])
    sh([py, "-m", "selfplay.eval", "--run_dir", run, "--heldout"])
    for name in ["rounds.csv", "crossplay_ap.csv", "heldout.csv"]:
        path = os.path.join(run, name)
        if os.path.exists(path):
            print(f"[chain] ---- {name}", flush=True)
            print(open(path).read(), flush=True)
    print("[chain] all steps finished", flush=True)


REPO = os.environ.get("SELFPLAY_REPO", "/app")
HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    main()
