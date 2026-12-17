"""Check train_resume.py on real training.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Three parts, each on copies of a finished small run:

  cheater  One cheater step three ways: the old one-call code (A), the new code uncut (B),
           the new code killed twice after a save (C). Passes when A and B end with the same
           policy weights and C finishes all its updates from its saves.
  joint    The joint baseline's training the same three ways, cut once. Policy and detector
           weights are compared.
  chain    chain.py with the joint baseline taken out of a finished run: killed during joint
           training, run again. Passes when the second call goes on from the save and the
           chain ends with the baseline and its held-out cheater registered.

    python train_check.py /vol/code/new /vol/chain_test/run /vol/train_check/cheater cheater
"""

import glob
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
import zipfile

REPO = os.environ.get("SELFPLAY_REPO", "/app")


def say(msg):
    print(f"[check] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def zip_ok(path):
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def ns(**kw):
    a = dict(adv_coef=0.3, cheater_steps=49152, num_processes=4, n_steps=2048, games_train=200, games_val=60,
             pool_frac=0.5, det_max_epochs=1, det_accelerator="cpu", accelerator="cpu", parallel=8, seed=0,
             joint_steps=32768, matched=False, joint=True)
    a.update(kw)
    return types.SimpleNamespace(**a)


def worker(mode, run_dir, code):
    sys.path.insert(0, REPO)
    sys.path.insert(0, code)
    from selfplay import baseline as B, common as C, round as R
    league = C.load_league(run_dir)
    k = max(r["round"] for r in league["rounds"]) + 1
    log = lambda m: print(m, flush=True)  # noqa: E731
    if mode == "cheater_old":
        out, info = R.cheater_step(league, run_dir, k, ns(), log)
    elif mode == "cheater_new":
        import round_resume as RR
        out, info = RR.cheater_step(league, run_dir, k, ns(), log)
    elif mode == "joint_old":
        try:
            B.joint(run_dir, league, ns(adv_coef=None))
        except SystemExit as e:  # the held-out cheater of the source run is still registered
            print(f"joint_old: {e}", flush=True)
        out, info = os.path.join(run_dir, "baselines", "joint", "cheater.zip"), {}
    elif mode == "joint_new":
        import joint_resume as JR
        import train_resume as T
        ts, name, steps = JR.train(run_dir, league, ns(adv_coef=None))
        out, info = ts["c"], {"cls": ts["cls"], "cuts": T.cuts(ts), "name": name, "steps": steps, "m": ts["m"]}
    print("WORKER RESULT " + json.dumps({"out": out, "info": info}), flush=True)


def start(mode, run, code, t, save_iters=None):
    env = dict(os.environ)
    if save_iters:
        env["SELFPLAY_SAVE_ITERS"] = str(save_iters)
    out = open(f"{t}/{os.path.basename(run)}.out", "a")
    return subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--worker", mode, run, code], cwd=REPO, env=env,
                            stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def kill(proc, why):
    alive = proc.poll() is None
    if alive:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    say(f"killed {why}" if alive else f"had already ended (code {proc.returncode}) {why}")
    time.sleep(3)
    return alive


def wait_save(seg_dir, with_cls, proc, limit=1200):
    """Wait until the segment holds a whole save. False if the process ended first."""
    t0 = time.time()
    while time.time() - t0 < limit:
        for z in glob.glob(os.path.join(seg_dir, "**", "rl_model_*_steps.zip"), recursive=True):
            cls = os.path.join(os.path.dirname(z), "classifier_" + os.path.basename(z)[len("rl_model_"):-len(".zip")] + ".pt")
            if zip_ok(z) and (not with_cls or zip_ok(cls)):
                return True
        if proc.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def result(t, run):
    lines = [x for x in open(f"{t}/{run}.out", errors="replace").read().splitlines() if x.startswith("WORKER RESULT ")]
    return json.loads(lines[-1][len("WORKER RESULT "):]) if lines else None


def weights(path, member="policy.pth"):
    import torch
    if member:
        with zipfile.ZipFile(path) as z:
            return torch.load(io.BytesIO(z.read(member)), map_location="cpu")
    sd = torch.load(path, map_location="cpu")
    return sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd


def same(p, q):
    import torch
    return list(p.keys()) == list(q.keys()) and all(torch.equal(p[k], q[k]) for k in p)


def fresh(t, src, names):
    if os.path.exists(t):
        os.rename(t, f"{t}.old_{int(time.time())}")
    for n in names:
        shutil.copytree(src, f"{t}/{n}")


def part_cheater(code, src, t):
    fresh(t, src, "abc")
    k = max(r["round"] for r in json.load(open(f"{t}/a/league.json"))["rounds"]) + 1
    td = f"{t}/c/round_{k}/cheater_train"
    ok = True
    pa, pb = start("cheater_old", f"{t}/a", code, t), start("cheater_new", f"{t}/b", code, t, 2)
    pc = start("cheater_new", f"{t}/c", code, t, 2)
    ok &= wait_save(f"{td}/seg_0", False, pc) and kill(pc, "C after its first save")
    pc = start("cheater_new", f"{t}/c", code, t, 2)
    ok &= wait_save(f"{td}/seg_1", False, pc) and kill(pc, "C after the first save of its second start")
    pc = start("cheater_new", f"{t}/c", code, t, 2)
    codes = [p.wait() for p in (pa, pb, pc)]
    say(f"exit codes A, B, C: {codes}")
    ok &= codes == [0, 0, 0]
    ra, rb, rc = (result(t, n) for n in "abc")
    say(f"A info: {json.dumps(ra and ra['info'])}")
    say(f"B info: {json.dumps(rb and rb['info'])}")
    say(f"C info: {json.dumps(rc and rc['info'])}")
    if not (ra and rb and rc):
        return False
    wa, wb, wc = (weights(r["out"]) for r in (ra, rb, rc))
    ab = same(wa, wb)
    say(f"policy weights equal, old code vs new code uncut: {ab}")
    say(f"policy weights equal, uncut vs cut twice (expected to differ): {same(wb, wc)}")
    st = json.load(open(f"{td}/train_progress.json"))
    say(f"C state: done {st['done']} of {st['iters']}, save every {st['m']}, segments "
        + json.dumps([{x: s.get(x) for x in ('from_iter', 'seed', 'cut', 'gained')} for s in st['segments']]))
    ok &= ab and st["done"] == st["iters"] == 6 and rc["info"].get("picked_up_at_updates") == [2, 4]
    ok &= "picked_up_at_updates" not in rb["info"] and rb["info"]["steps"] == ra["info"]["steps"]
    left = glob.glob(f"{t}/c/round_{k}/cheater_train/seg_*/**/*_steps.*", recursive=True)
    say(f"C saves left after cleaning: {len(left)}, keep folder: {sorted(os.listdir(td + '/keep'))}")
    ok &= not left and zip_ok(rc["out"])
    return ok


def part_joint(code, src, t):
    fresh(t, src, "abc")
    for n in "abc":
        os.rename(f"{t}/{n}/baselines/joint", f"{t}/{n}/baselines/joint_src")
    td = f"{t}/c/baselines/joint"
    ok = True
    pa, pb = start("joint_old", f"{t}/a", code, t), start("joint_new", f"{t}/b", code, t, 2)
    pc = start("joint_new", f"{t}/c", code, t, 2)
    ok &= wait_save(f"{td}/seg_0", True, pc) and kill(pc, "C after its first save")
    pc = start("joint_new", f"{t}/c", code, t, 2)
    codes = [p.wait() for p in (pa, pb, pc)]
    say(f"exit codes A, B, C: {codes}")
    ok &= codes == [0, 0, 0]
    ra, rb, rc = (result(t, n) for n in "abc")
    say(f"B info: {json.dumps(rb and rb['info'])}")
    say(f"C info: {json.dumps(rc and rc['info'])}")
    if not (ra and rb and rc):
        return False
    pol = same(weights(ra["out"]), weights(rb["out"]))
    det = same(weights(f"{t}/a/baselines/joint/detector.pt", None), weights(rb["info"]["cls"], None))
    say(f"old code vs new code uncut: policy weights equal {pol}, detector weights equal {det}")
    say(f"uncut vs cut once (expected to differ): policy {same(weights(rb['out']), weights(rc['out']))}, "
        f"detector {same(weights(rb['info']['cls'], None), weights(rc['info']['cls'], None))}")
    ok &= pol and det and rb["info"]["cuts"] == [] and rc["info"]["cuts"] == [2] and zip_ok(rc["out"]) and zip_ok(rc["info"]["cls"])
    return ok


def part_chain(code, src, t):
    fresh(t, src, "d")
    run = f"{t}/d"
    lg = json.load(open(f"{run}/league.json"))
    name = [h["name"] for h in lg["heldout"] if h["name"].startswith("joint_")][0]
    lg["heldout"] = [h for h in lg["heldout"] if h["name"] != name]
    lg["baselines"] = [b for b in lg["baselines"] if b["name"] != name]
    json.dump(lg, open(f"{run}/league.json", "w"), indent=2)
    cmd = [sys.executable, "-u", f"{code}/chain.py", "--run_dir", run, "--honest", lg["honest"]["path"],
           "--pure", next(c for c in lg["cheaters"] if c["name"] == "pure")["path"],
           "--rounds", "1", "--adv_coef", "0.3", "--cheater_steps", "16384", "--num_processes", "4",
           "--games_train", "200", "--games_val", "60", "--games_test", "60", "--det_max_epochs", "1", "--parallel", "8"]
    # This job's own view of the status file ages while the check runs, so the two real calls
    # switch the out-of-date-storage check off. A call with an old status file comes first and
    # must end at once with code 75 and leave the run folder alone.
    old_status = f"{t}/old_status.txt"
    with open(old_status, "w") as f:
        f.write("checked 2020-01-01 00:00:00Z\n")
    before = sorted(os.listdir(run))
    r = subprocess.run(cmd, cwd=REPO, env=dict(os.environ, CHAIN_STATUS_FILE=old_status), capture_output=True, text=True)
    say(f"call with an old status file ended with code {r.returncode}: {r.stdout.strip()[:160]}")
    stale_ok = r.returncode == 75 and "not starting" in r.stdout and sorted(os.listdir(run)) == before
    env = dict(os.environ, SELFPLAY_SAVE_ITERS="1", CHAIN_STATUS_FILE=f"{t}/no_such_file")

    def go():
        return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=open(f"{t}/d.out", "a"), stderr=subprocess.STDOUT, start_new_session=True)

    p = go()
    ok = wait_save(f"{run}/baselines/joint/seg_0", True, p) and kill(p, "the chain after the joint baseline's first save")
    p = go()
    code_ = p.wait()
    out = open(f"{t}/d.out", errors="replace").read()
    say(f"second chain call ended with code {code_}")
    for line in out.splitlines():
        if line.startswith("[chain]") and "----" not in line:
            say("  " + line[:230])
    lg = json.load(open(f"{run}/league.json"))
    b = [b for b in lg["baselines"] if b["name"] == name]
    h = [h for h in lg["heldout"] if h["name"] == name]
    say(f"baseline entry: {json.dumps(b)[:400]}")
    ok &= code_ == 0 and len(b) == 1 and len(h) == 1 and b[0]["train"]["picked_up_at_updates"] == [1]
    ok &= out.count("moving unfinished") == 1 and "was cut off, 1 of 2 updates are saved" in out and "[chain] all steps finished" in out
    rows = open(f"{run}/heldout.csv").read().strip().splitlines()
    say(f"heldout.csv rows: {len(rows) - 1}, with the joint cheater: {sum(1 for r in rows if name in r)}")
    ok &= any(name in r for r in rows)
    return ok and stale_ok


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        code, src, t, part = sys.argv[1:5]
        good = {"cheater": part_cheater, "joint": part_joint, "chain": part_chain}[part](code, src, t)
        print(f"[check] RESULT {part}: {'PASS' if good else 'FAIL'}", flush=True)
        sys.exit(0 if good else 1)
