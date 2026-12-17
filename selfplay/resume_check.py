"""Check round_resume.py on real training: cut one round off three times, compare with a clean run.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Takes a finished small run, copies it twice and adds one round to each copy. Copy A runs
straight through. Copy B is killed during cheater training, during the second data file and
during detector training, and started again each time. The check passes when B finishes,
reuses the parts it had finished, and ends with whole files. It also reports whether B's
files match A's byte for byte.

    python resume_check.py /vol/code /vol/chain_test/run /vol/resume_check
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

CODE, SRC, T = sys.argv[1], sys.argv[2], sys.argv[3]
ARGS = ("--rounds 1 --adv_coef 0.3 --cheater_steps 16384 --num_processes 4 --seed 0 "
        "--games_train 200 --games_val 60 --det_max_epochs 1 --parallel 4").split()


def say(msg):
    print(f"[check] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def start(run):
    out = open(f"{T}/{run}.out", "a")
    return subprocess.Popen([sys.executable, "-u", f"{CODE}/round_resume.py", "--run_dir", f"{T}/{run}"] + ARGS,
                            cwd="/app", stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def text(path):
    return open(path, errors="replace").read() if os.path.exists(path) else ""


def wait_text(run, needle, proc, limit=1500):
    t0 = time.time()
    while time.time() - t0 < limit:
        if needle in text(f"{T}/{run}.out"):
            return True
        if proc.poll() is not None:
            return needle in text(f"{T}/{run}.out")
        time.sleep(1)
    return False


def kill(proc, why):
    alive = proc.poll() is None
    if alive:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    say(f"killed B {why}" if alive else f"B had already ended (code {proc.returncode}) {why}")
    time.sleep(3)
    return alive


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    if os.path.exists(T):
        os.rename(T, f"{T}.old_{int(time.time())}")
    for run in ("a", "b"):
        shutil.copytree(SRC, f"{T}/{run}")
    k = max(r["round"] for r in json.load(open(f"{T}/a/league.json"))["rounds"]) + 1
    rd = f"round_{k}"
    say(f"adding round {k} to two copies of {SRC}")
    ok = True
    pa = start("a")

    # 1. during cheater training
    pb = start("b")
    t0 = time.time()
    while not os.path.exists(f"{T}/b/{rd}/logs/cheater.log") and time.time() - t0 < 300:
        time.sleep(1)
    time.sleep(40)
    in_cheater = f"finished: round {k} cheater step" not in text(f"{T}/b.out")
    ok &= kill(pb, "during cheater training") and in_cheater
    # 2. during the second data file
    pb = start("b")
    ok &= wait_text("b", f"finished: round {k} train data", pb)
    time.sleep(4)
    in_val = f"finished: round {k} val data" not in text(f"{T}/b.out")
    ok &= kill(pb, "during the val data file") and in_val
    # 3. during detector training
    pb = start("b")
    ok &= wait_text("b", f"finished: round {k} test data", pb)
    time.sleep(4)
    ok &= kill(pb, "during detector training")
    # 4. to the end
    pb = start("b")
    code_b, code_a = pb.wait(), pa.wait()
    say(f"exit codes: A {code_a}, B {code_b}")
    ok &= code_a == 0 and code_b == 0

    out_b = text(f"{T}/b.out")
    reuse = {
        "cheater step reused": out_b.count("cheater step already finished, reusing"),
        "train data reused": out_b.count("train data already whole, reusing"),
        "val data reused": out_b.count("val data already whole, reusing"),
        "cheater training runs": out_b.count("train_adversarial_agent.py"),
        "leftovers moved aside": out_b.count("moving leftover"),
    }
    say(f"B: {reuse}")
    ok &= reuse["cheater step reused"] == 2 and reuse["train data reused"] == 2 and reuse["val data reused"] == 1
    ok &= reuse["cheater training runs"] == 2

    same = {}
    for run in ("a", "b"):
        lg = json.load(open(f"{T}/{run}/league.json"))
        rounds = [r["round"] for r in lg["rounds"]]
        ok &= rounds[-1] == k and len(rounds) == len(set(rounds))
        c = next(c for c in lg["cheaters"] if c["name"] == f"C{k}")
        for split, games in (("train", 200), ("val", 60), ("test", None)):
            p = c["data"][split]
            n = [len(np.load(p.replace(".npy", f"{s}.npy"), mmap_mode="r")) for s in ("", "_traj_len", "_total_rew")]
            say(f"{run} {split}: rows {n}, sha {sha(p)}")
            ok &= len(set(n)) == 1 and (games is None or n[0] == games)
            same.setdefault(split, []).append(sha(p))
        d = next(d for d in lg["detectors"] if d["name"] == f"D{k}")
        ok &= os.path.exists(d["path"]) and os.path.exists(c["path"])
        say(f"{run} round record: {json.dumps(lg['rounds'][-1])[:400]}")
        say(f"{run} detector: {json.dumps(d['train'])[:300]}")
        rows = text(f"{T}/{run}/rounds.csv").strip().splitlines()
        say(f"{run} rounds.csv last row: {rows[-1] if rows else '-'}")
    say("data files equal in A and B: " + ", ".join(f"{s} {'yes' if len(set(v)) == 1 else 'no'}" for s, v in same.items()))
    say(f"aside folders in B: {[n for n in os.listdir(f'{T}/b/{rd}') if n.startswith('aside_')]}")
    print(f"[check] RESULT: {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
