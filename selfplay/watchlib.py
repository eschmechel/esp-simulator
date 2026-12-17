"""Supervisor logic for long runs on Modal: watch, stop what fails, start what comes next.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

One small CPU container runs `run()` and looks at the shared volume every couple of minutes.

- Base-agent training (honest, pure cheater): stopped if its log stops growing or if the
  policy falls apart (episodes back at the step limit after having learned). When a run ends
  short of the final step count it is started again from its newest checkpoint.
- When both agents pass the pilot mark their checkpoints are copied aside and the Part B
  chain starts on that copy. If the cheater falls apart before the mark, the copy is taken
  at its best-reward checkpoint instead, as the paper picks checkpoints.
- Part B on the final agents starts only if an approval file exists.

Everything it knows is in <watch_dir>/state.json, so a replaced container carries on.
`ops` hides Modal, which keeps `step()` testable with fakes.
"""

import glob
import json
import os
import re
import shutil
import time
import traceback
import zipfile

ROW = re.compile(r"\|\s+(ep_len_mean|ep_rew_mean|fps|total_timesteps)\s+\|\s+([-+0-9.eE]+)")
TERMINAL = ("done", "collapsed", "stalled", "failed", "paused_budget")
ROUND_DONE = re.compile(r"^\[[-\d: ]+\] round \d+ done in ")


def stamp(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(t))


def parse_logs(paths: list[str]) -> list[tuple]:
    """(steps, ep_len, ep_rew, fps) per PPO iteration, sorted by steps. A restart overwrites older rows."""
    rows = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        cur = {}
        with open(p, errors="replace") as f:
            for line in f:
                m = ROW.search(line)
                if not m:
                    continue
                cur[m.group(1)] = float(m.group(2))
                if m.group(1) == "total_timesteps":
                    if "ep_len_mean" in cur and "ep_rew_mean" in cur:
                        rows[int(cur["total_timesteps"])] = (cur["ep_len_mean"], cur["ep_rew_mean"], cur.get("fps", 0.0))
                    cur = {}
    return [(s,) + rows[s] for s in sorted(rows)]


def rolling(vals: list[float], w: int) -> list[float]:
    return [sum(vals[i - w : i]) / w for i in range(w, len(vals) + 1)]


def health(rows: list[tuple], w: int = 30, min_steps: int = 15_000_000) -> dict:
    out = {"n": len(rows)}
    if not rows:
        return out
    out.update(steps=rows[-1][0], ep_len=rows[-1][1], ep_rew=rows[-1][2], fps=rows[-1][3])
    if len(rows) < w + 10:
        return out
    lens = rolling([r[1] for r in rows], w)
    rews = rolling([r[2] for r in rows], w)
    i_best = max(range(len(rews)), key=lambda i: rews[i])
    out.update(
        cur_len=round(lens[-1], 1), cur_rew=round(rews[-1], 3), best_len=round(min(lens), 1),
        best_rew=round(rews[i_best], 3), best_rew_steps=rows[i_best + w - 1][0],
    )
    back_at_limit = lens[-1] >= 450 and min(lens) <= 350
    reward_gone = rews[i_best] >= 2.5 and rews[-1] <= 0.6 * rews[i_best]
    out["collapsed"] = bool(rows[-1][0] >= min_steps and (back_at_limit or reward_gone))
    return out


def checkpoints(folder: str) -> dict[int, str]:
    out = {}
    for p in glob.glob(os.path.join(folder, "rl_model_*_steps.zip")):
        m = re.search(r"rl_model_(\d+)_steps\.zip$", p)
        if m:
            out[int(m.group(1))] = p
    return out


def zip_ok(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def newest(paths: list[str]) -> tuple[float, int]:
    latest, total = 0.0, 0
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in files:
                    try:
                        st = os.stat(os.path.join(root, f))
                        latest, total = max(latest, st.st_mtime), total + st.st_size
                    except OSError:
                        pass
        elif os.path.exists(p):
            st = os.stat(p)
            latest, total = max(latest, st.st_mtime), total + st.st_size
    return latest, total


START = re.compile(r"^=== \S+ start ")
CHAIN_CMD = re.compile(r"^\[chain\] \d\d:\d\d:\d\d \$ (.*)$")
CHAIN_DONE = re.compile(r"^\[chain\] finished: (.*)$")


def count_starts(paths: list[str]) -> int:
    """How many times a job's command began, over all its logs. Modal's own reruns show up here too."""
    n = 0
    for p in paths:
        if os.path.exists(p):
            with open(p, errors="replace") as f:
                n += sum(1 for line in f if START.match(line))
    return n


def rounds_done(log_path: str) -> int:
    """How many times a Part B job's log says a round finished."""
    if not os.path.exists(log_path):
        return 0
    with open(log_path, errors="replace") as f:
        return sum(1 for line in f if ROUND_DONE.match(line))


def idle_starts(log_path: str) -> int:
    """Starts of a Part B job since its log last showed a new step begun or a part of a round finished.

    0 means it moved on since its last start. 3 means the same work was begun four times in a row.
    """
    n, seen = 0, set()
    if not os.path.exists(log_path):
        return 0
    with open(log_path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if START.match(line):
                n += 1
                continue
            m = CHAIN_CMD.match(line) or CHAIN_DONE.match(line)
            if m and m.group(1) not in seen:
                seen.add(m.group(1))
                n = 0
    return n


def cont_script(agent: str, flag: str, name: str, cfg: dict) -> str:
    c = cfg["cont"]
    return (
        f"PYTHONPATH=/app/scripts/grid_world python {cfg['code_dir']}/guarded.py {c['stale_s']} /vol/logs/{name}.log -- "
        f"python -u {cfg['code_dir']}/train_base.py {flag} --accelerator gpu --seed 0 --num_processes 64 "
        f"--num_timesteps {cfg['final_steps']} --checkpoint_freq 25000 --log_dir {cfg['base_dir']} --log_name {agent}_s0"
    )


def partb_script(pb: dict, honest: str, pure: str, cfg: dict) -> str:
    return (
        f"python {cfg['code_dir']}/guarded.py {pb['stale_s']} /vol/logs/{pb['name']}.log {pb['run_dir']} -- "
        f"python -u {cfg['code_dir']}/chain.py --run_dir {pb['run_dir']} --honest {honest} --pure {pure} {pb['args']}"
    )


def copy_pair(state: dict, cfg: dict, steps: dict[str, int], tag: str):
    """Copy one checkpoint per agent into the snapshot folder. Returns the paths, or None if a file is not whole yet."""
    os.makedirs(cfg["snap_dir"], exist_ok=True)
    out = {}
    for agent, r in state["base"].items():
        src = checkpoints(r["dir"]).get(steps[agent])
        if not src or not zip_ok(src):
            return None
        dst = os.path.join(cfg["snap_dir"], f"{agent}_s0_{tag}.zip")
        shutil.copyfile(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        out[agent] = dst
    return out


def confirmed(job: dict, res) -> bool:
    """True once the same call has looked ended on enough polls in a row: 2 with a result, 4 with only an error."""
    seen = job.get("ended_seen")
    n = seen[1] + 1 if isinstance(seen, list) and seen[0] == job["call"] else 1
    job["ended_seen"] = [job["call"], n]
    clean = isinstance(res, dict) and res.get("code") is not None
    return n >= (2 if clean else 4)


def step(state: dict, cfg: dict, ops) -> None:
    now = ops.now()

    def started() -> None:
        # Save right after starting a job, so a replaced supervisor does not start it twice.
        save(state, cfg, now)
        ops.commit()

    def note(msg: str) -> None:
        state["events"].append(f"{stamp(now)} {msg}")
        print(f"[watch] {msg}", flush=True)

    def stop(call: str) -> None:
        # A call that already ended can refuse the cancel. That must not break the rest of the poll.
        try:
            ops.cancel(call)
        except Exception as e:
            print(f"[watch] cancel of {call} failed: {type(e).__name__}: {e}", flush=True)

    def failed_start(job: dict, res, code) -> bool:
        """True for a call that died right at its start, while the job still has a start retry left.

        A new container can see an older copy of the volume than the one the job needs. Such a
        call ends within seconds and has done no work. It gets `launch_retries` more tries in total,
        each after `launch_wait_s`, so the idle container is gone and the next one is new.
        """
        secs = res.get("seconds") if isinstance(res, dict) else None
        quick = code not in (0, 97, None) and secs is not None and secs < cfg.get("launch_quick_s", 120)
        return quick and job.get("launch_fails", 0) < cfg.get("launch_retries", 2)

    def retry_due(job: dict, label: str, res, code) -> bool:
        if "retry_at" not in job:
            job["retry_at"] = now + cfg.get("launch_wait_s", 1500)
            note(f"{label}: ended after {res.get('seconds')}s with code {code}, a failed start. "
                 f"Start retry {job.get('launch_fails', 0) + 1} of {cfg.get('launch_retries', 2)} at {stamp(job['retry_at'])}")
        return now >= job["retry_at"]

    every, pilot, final = cfg["ckpt_every"], cfg["pilot_steps"], cfg["final_steps"]

    # ---------------- spend: stop everything at the cap the user agreed to
    bud = cfg["budget"]
    sp = state.setdefault("spend", {"est": bud["spent_at_start"], "t": now, "billed": None, "billed_t": 0})
    rate = bud["rates"]["watch"]
    rate += bud["rates"]["gpu"] * sum(r["status"] == "running" for r in state["base"].values())
    rate += bud["rates"]["cpu"] * sum(j["status"] == "running" for j in state["partb"].values())
    sp["est"] += rate * max(0.0, now - sp["t"]) / 3600
    sp["t"] = now
    if now - sp["billed_t"] >= bud["billing_every_s"]:
        billed = ops.billed()
        if billed is not None and billed >= max(sp["billed"] or 0.0, 0.8 * bud["spent_at_start"]):
            # Modal's own figure wins over the running estimate. It can trail by a few minutes.
            sp.update(billed=round(billed, 3), billed_t=now, est=billed + bud["lag_usd"])
    # The cap can be raised without a new supervisor config: a number in <watch_dir>/cap_usd wins.
    # Only the person paying decides that number, so nothing in here ever writes the file.
    cap = bud["cap_usd"]
    try:
        with open(os.path.join(cfg["watch_dir"], "cap_usd")) as f:
            v = float(f.read().strip())
        if v > 0:
            cap = v
    except (OSError, ValueError):
        pass
    if cap != state.get("cap_usd", bud["cap_usd"]):
        note(f"spending cap is now ${cap:.2f} USD")
    state["cap_usd"] = cap
    warn = bud.get("warn_usd")
    if warn and sp["est"] >= warn and not state.get("spend_warned"):
        state["spend_warned"] = True
        note(f"SPEND WARNING: spend passed ${warn:.2f} USD (about ${sp['est']:.2f} now). Everything stops at ${cap:.2f} USD.")
    if state.get("over_budget") and sp["est"] < cap:
        # The cap was raised after a pause. Each stopped job goes on from what it saved.
        state["over_budget"] = False
        for label, job in list(state["base"].items()) + list(state["partb"].items()):
            if job["status"] == "paused_budget":
                job["status"] = "resume"
        note(f"spend is about ${sp['est']:.2f} USD, under the ${cap:.2f} cap again. Stopped jobs go on from where they stopped.")
    if sp["est"] >= cap and not state.get("over_budget"):
        state["over_budget"] = True
        for label, job in list(state["base"].items()) + list(state["partb"].items()):
            if job["status"] == "running":
                stop(job["call"])
                job["status"] = "paused_budget"
                note(f"{label}: stopped at the spending cap")
        note(f"spend is about ${sp['est']:.2f} USD, at the ${cap:.2f} cap. Everything is stopped until the user says more.")

    # ---------------- base-agent training
    for agent, r in state["base"].items():
        h = health(parse_logs(r["logs"]))
        r["health"] = h
        cks = checkpoints(r["dir"])
        r["latest"] = max(cks) if cks else 0
        size = newest(r["logs"])[1]
        if size != r.get("size"):
            r["size"], r["seen_at"] = size, now
        r.setdefault("seen_at", now)
        if r["status"] == "resume":
            if r["latest"] >= final:
                r["status"] = "done"
                note(f"{agent}: finished at {r['latest']} steps")
                continue
            name = f"base64_{agent}_s0_to{final // 1_000_000}m"
            call = ops.spawn("gpu", name, cont_script(agent, r["flag"], name, cfg), cfg["cont"]["timeout_s"], cfg["cont"]["threads"])
            log = f"/vol/logs/{name}.log"
            if log not in r["logs"]:
                r["logs"].append(log)
            r.update(call=call, status="running", spawn_latest=r["latest"], seen_at=now)
            r.pop("ended_seen", None)
            note(f"{agent}: going on after the spending pause from {r['latest']} steps as {call}")
            started()
            continue
        if r["status"] != "running":
            continue
        verdict, res = ops.poll(r["call"])
        if verdict == "running":
            r.pop("ended_seen", None)
            # Modal can take a container back and run the same call again. That restart never
            # passes through this supervisor, so it is counted from the log.
            n = count_starts(r["logs"])
            if n > r.get("starts_seen", n):
                r["idle_starts"] = 0 if r["latest"] > r.get("starts_latest", -1) else r.get("idle_starts", 0) + 1
                r["starts_latest"] = r["latest"]
            r["starts_seen"] = n
            r.setdefault("starts_latest", r["latest"])
            if r.get("idle_starts", 0) >= cfg.get("max_idle_starts", 3):
                stop(r["call"])
                r["status"] = "failed"
                note(f"{agent}: stopped, it began {r['idle_starts'] + 1} times in a row without saving a new checkpoint (stuck at {r['latest']} steps)")
                continue
            if h.get("collapsed"):
                stop(r["call"])
                r["status"] = "collapsed"
                note(f"{agent}: stopped, the policy fell apart (episode length {h['cur_len']} after a best of "
                     f"{h['best_len']}; best reward {h['best_rew']} near {h['best_rew_steps']} steps)")
            elif now - r["seen_at"] > cfg["base_stale_s"]:
                stop(r["call"])
                r["status"] = "stalled"
                note(f"{agent}: stopped, no new log lines for {int(now - r['seen_at'])}s at {r['latest']} saved steps")
            continue
        # The call has ended. Act on a later look, so the container's last files are visible
        # and one odd answer from the API cannot start a duplicate run.
        if not confirmed(r, res):
            continue
        code = res.get("code") if isinstance(res, dict) else None
        err = res.get("error") if isinstance(res, dict) else None
        if r["latest"] >= final:
            r["status"] = "done"
            note(f"{agent}: finished at {r['latest']} steps")
        elif h.get("collapsed"):
            r["status"] = "collapsed"
            note(f"{agent}: ended and the policy had fallen apart, not restarting")
        elif code == 97:
            r["status"] = "stalled"
            note(f"{agent}: its own guard stopped it (no output), not restarting")
        elif failed_start(r, res, code):
            if retry_due(r, agent, res, code):
                name = f"base64_{agent}_s0_to{final // 1_000_000}m"
                call = ops.spawn("gpu", name, cont_script(agent, r["flag"], name, cfg), cfg["cont"]["timeout_s"], cfg["cont"]["threads"])
                log = f"/vol/logs/{name}.log"
                if log not in r["logs"]:
                    r["logs"].append(log)
                r.update(call=call, launch_fails=r.get("launch_fails", 0) + 1, seen_at=now)
                r.pop("ended_seen", None)
                r.pop("retry_at", None)
                note(f"{agent}: started again after a failed start, continuing to {final} as {call}")
                started()
        elif r["spawns"] >= cfg["max_spawns"] or (r["spawns"] > 0 and r["latest"] - r["spawn_latest"] < every):
            r["status"] = "failed"
            note(f"{agent}: ended with code {code} {err or ''} at {r['latest']} steps without progress, not restarting")
        else:
            name = f"base64_{agent}_s0_to{final // 1_000_000}m"
            call = ops.spawn("gpu", name, cont_script(agent, r["flag"], name, cfg), cfg["cont"]["timeout_s"], cfg["cont"]["threads"])
            log = f"/vol/logs/{name}.log"
            if log not in r["logs"]:
                r["logs"].append(log)
            r.update(call=call, spawns=r["spawns"] + 1, spawn_latest=r["latest"], seen_at=now)
            r.pop("ended_seen", None)
            note(f"{agent}: previous call ended (code {code}) at {r['latest']} steps, continuing to {final} as {call}")
            started()

    base = state["base"]

    # ---------------- copy of the pilot agents
    snap = state["snap"]
    if snap["steps"] is None and not snap.get("held"):
        want = None
        if all(pilot in checkpoints(r["dir"]) for r in base.values()):
            want = pilot
        else:
            short = [r for r in base.values() if r["status"] in TERMINAL and r["latest"] < pilot]
            if any(r["status"] in ("stalled", "failed") for r in short):
                snap["held"] = True
                note("pilot copy held: a run stopped before the pilot mark without falling apart. Needs a look.")
            elif short:
                s = min(r["health"].get("best_rew_steps", 0) for r in short) // every * every
                while s > 0 and not all(s in checkpoints(r["dir"]) for r in base.values()):
                    s -= every
                if s > 0:
                    want = s
                else:
                    snap["held"] = True
                    note("pilot copy held: no checkpoint both agents share. Needs a look.")
        if want:
            files = copy_pair(state, cfg, {a: want for a in base}, str(want))
            if files:
                snap.update(steps=want, files=files)
                note(f"copied both agents at {want} steps to {cfg['snap_dir']}")
                # A job started before this commit gets a volume without the copies.
                ops.commit()

    # ---------------- Part B on the pilot copy
    pb = state["partb"]["pilot"]
    if pb["status"] == "waiting" and snap["steps"] is not None and not state.get("over_budget"):
        script = partb_script(pb, snap["files"]["honest"], snap["files"]["cheater"], cfg)
        pb.update(call=ops.spawn("cpu", pb["name"], script, pb["timeout_s"], pb["threads"]), status="running", seen_at=now, script=script)
        note(f"Part B on the {snap['steps']}-step copy started as {pb['call']}")
        started()

    # ---------------- Part B on the final agents, only with the approval file
    fb = state["partb"]["final"]
    if fb["status"] == "hold" and os.path.exists(cfg["approve_file"]):
        fb["status"] = "approved"
        note("Part B on the final agents approved")
    if fb["status"] == "approved" and all(r["status"] == "done" for r in base.values()) and not state.get("over_budget"):
        files = copy_pair(state, cfg, {a: r["latest"] for a, r in base.items()}, "final")
        if files:
            ops.commit()
            script = partb_script(fb, files["honest"], files["cheater"], cfg)
            fb.update(call=ops.spawn("cpu", fb["name"], script, fb["timeout_s"], fb["threads"]), status="running", seen_at=now, script=script)
            note(f"Part B on the final agents started as {fb['call']}")
            started()

    for key, job in state["partb"].items():
        if job["status"] == "resume":
            # Same script as before. The chain skips what it finished and a round picks up inside itself.
            job.update(call=ops.spawn("cpu", job["name"], job["script"], job["timeout_s"], job["threads"]), status="running", seen_at=now)
            job.pop("ended_seen", None)
            note(f"Part B ({key}): going on after the spending pause as {job['call']}")
            started()
            continue
        if job["status"] != "running":
            continue
        if job.get("swap", {}).get("stopped_at"):
            if now - job["swap"]["stopped_at"] >= cfg.get("swap_wait_s", 100) and not state.get("over_budget"):
                job.update(call=ops.spawn("cpu", job["name"], job["script"], job["timeout_s"], job["threads"]), seen_at=now)
                job.pop("ended_seen", None)
                job.pop("swap")
                note(f"Part B ({key}): started again as {job['call']} after the finished round, on the current code")
                started()
            continue
        sig = list(newest([os.path.join(cfg.get("log_dir", "/vol/logs"), job["name"] + ".log"), job["run_dir"]]))
        if sig != job.get("sig"):
            job["sig"], job["seen_at"] = sig, now
        verdict, res = ops.poll(job["call"])
        if verdict == "running":
            job.pop("ended_seen", None)
            job["idle_starts"] = idle_starts(os.path.join(cfg.get("log_dir", "/vol/logs"), job["name"] + ".log"))
            if job["idle_starts"] >= cfg.get("max_idle_starts", 3):
                stop(job["call"])
                job["status"] = "failed"
                note(f"Part B ({key}): stopped, the same step began {job['idle_starts'] + 1} times in a row without finishing")
                continue
            if now - job["seen_at"] > job["supervisor_stale_s"]:
                stop(job["call"])
                job["status"] = "stalled"
                note(f"Part B ({key}): stopped, nothing written for {int(now - job['seen_at'])}s")
                continue
            # A job keeps the code it began with. A file named swap_<key> in the watch folder asks for
            # one restart right after the job's next finished round, so the rest of it runs on the
            # code that is in the code folder now. Nothing of a finished round is lost that way.
            req = os.path.join(cfg["watch_dir"], f"swap_{key}")
            if os.path.exists(req):
                log_path = os.path.join(cfg.get("log_dir", "/vol/logs"), job["name"] + ".log")
                seen = {"starts": count_starts([log_path]), "rounds": rounds_done(log_path)}
                asked = job.setdefault("swap", seen)
                if seen["starts"] != asked["starts"]:
                    os.replace(req, req + ".done")
                    job.pop("swap")
                    note(f"Part B ({key}): it began again since the swap was asked for, so it already runs the current code. Request dropped")
                elif seen["rounds"] > asked["rounds"]:
                    # Stop now, start at a later poll: by then the stopped machine is gone, and the
                    # new one gets a current view of storage with the finished round in it.
                    stop(job["call"])
                    asked["stopped_at"] = now
                    os.replace(req, req + ".done")
                    note(f"Part B ({key}): a round finished, stopped it to start it again on the current code")
                    started()
            continue
        if not confirmed(job, res):
            continue
        code = res.get("code") if isinstance(res, dict) else None
        if failed_start(job, res, code) and not state.get("over_budget"):
            if retry_due(job, f"Part B ({key})", res, code):
                job.update(call=ops.spawn("cpu", job["name"], job["script"], job["timeout_s"], job["threads"]),
                           launch_fails=job.get("launch_fails", 0) + 1, seen_at=now)
                job.pop("ended_seen", None)
                job.pop("retry_at", None)
                note(f"Part B ({key}): started again after a failed start as {job['call']}")
                started()
            continue
        if code not in (0, 97) and job.get("spawns", 0) < cfg["partb_respawns"] and not state.get("over_budget"):
            # The chain skips the steps it already finished, so one more try is cheap.
            job["spawns"] = job.get("spawns", 0) + 1
            job.update(call=ops.spawn("cpu", job["name"], job["script"], job["timeout_s"], job["threads"]), seen_at=now)
            job.pop("ended_seen", None)
            note(f"Part B ({key}): ended with code {code}, started again as {job['call']} to pick up where it stopped")
            started()
            continue
        job["status"] = "done" if code == 0 else ("stalled" if code == 97 else "failed")
        job["result"] = {k: v for k, v in res.items() if k != "tail"} if isinstance(res, dict) else None
        note(f"Part B ({key}): ended with code {code}, status {job['status']}")


def finished(state: dict) -> bool:
    base_over = all(r["status"] in TERMINAL for r in state["base"].values())
    pilot = state["partb"]["pilot"]
    pilot_over = pilot["status"] in TERMINAL or (pilot["status"] == "waiting" and state["snap"].get("held"))
    final_over = state["partb"]["final"]["status"] in TERMINAL + ("hold",)
    if state.get("over_budget"):
        # Everything was stopped at the cap. Polling on would only spend more. A new supervisor
        # picks the saved state up again once the cap file holds a higher number.
        return True
    return base_over and pilot_over and final_over


def status_text(state: dict, now: float) -> str:
    lines = [f"checked {stamp(now)}"]
    for agent, r in state["base"].items():
        h = r.get("health", {})
        lines.append(
            f"{agent}: {r['status']}, log at {h.get('steps', 0):,} steps, saved {r.get('latest', 0):,}, "
            f"ep_len {h.get('ep_len')}, ep_rew {h.get('ep_rew')}, fps {h.get('fps')}, "
            f"30-iter len {h.get('cur_len')} (best {h.get('best_len')}), rew {h.get('cur_rew')} (best {h.get('best_rew')} "
            f"near {h.get('best_rew_steps')}), restarts by supervisor {r['spawns'] + r.get('launch_fails', 0)}, starts in its logs {r.get('starts_seen', '-')}, "
            f"starts in a row without a new checkpoint {r.get('idle_starts', 0)}, last log change {stamp(r.get('seen_at', now))}"
        )
    lines.append(f"pilot copy: {state['snap']}")
    sp = state.get("spend", {})
    lines.append(f"spend this month, USD: about {sp.get('est', 0):.2f} (Modal's last figure {sp.get('billed')}), over cap: {bool(state.get('over_budget'))}, cap {state.get('cap_usd')}, "
                 f"passed the warning mark: {bool(state.get('spend_warned'))}")
    for key, job in state["partb"].items():
        lines.append(f"Part B {key}: {job['status']} {job.get('call') or ''} last change {stamp(job['seen_at']) if job.get('seen_at') else '-'}, "
                     f"starts in a row without progress {job.get('idle_starts', 0)}")
    lines.append("events:")
    lines += [f"  {e}" for e in state["events"][-40:]]
    return "\n".join(lines) + "\n"


def save(state: dict, cfg: dict, now: float) -> None:
    os.makedirs(cfg["watch_dir"], exist_ok=True)
    tmp = os.path.join(cfg["watch_dir"], "state.json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, os.path.join(cfg["watch_dir"], "state.json"))
    with open(os.path.join(cfg["watch_dir"], "status.txt"), "w") as f:
        f.write(status_text(state, now))


def run(initial: dict, cfg: dict, ops, max_polls: int = 10**9) -> dict:
    ops.reload()
    path = os.path.join(cfg["watch_dir"], "state.json")
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
        print("[watch] carrying on from the saved state", flush=True)
    else:
        state = initial
    for _ in range(max_polls):
        try:
            ops.reload()
            step(state, cfg, ops)
            save(state, cfg, ops.now())
            ops.commit()
        except Exception:
            print("[watch] poll failed:\n" + traceback.format_exc(), flush=True)
        if finished(state):
            print("[watch] nothing left to watch", flush=True)
            break
        ops.sleep(cfg["poll_s"])
    return state
