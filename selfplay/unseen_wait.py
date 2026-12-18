"""Waiter for the unseen-cheat test: runs the training job, then the test once the rerun ends.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Runs in a quarter-core Modal container (modal_unseen.py). Everything that touches Modal or
the clock comes in through `ops`, so the logic can be tried with a fake one.

It starts the partial ESP training right away, starts it again a few times if it ends
without `final.zip`, waits until the rerun's log shows its last line, then starts the test.
It stops its own jobs when the month's spend reaches the cap, and never touches another job.
Status goes to `<watch_dir>/status.txt` every poll.

cfg keys: watch_dir, train {name, script, timeout_s, threads, done_file}, test {name, script,
timeout_s, threads, done_file}, rerun {log, marker, state}, cap_usd, cap_file, lag_usd,
billing_every_s, burn_usd_per_h, poll_s, max_spawns, give_up_s.
"""

from __future__ import annotations

import json
import os
import time

STOPPED = ("failed", "stalled", "collapsed", "paused_budget")


def stamp(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(t))


def cap(cfg: dict) -> float:
    try:
        with open(cfg["cap_file"]) as f:
            return float(f.read().strip())
    except (OSError, ValueError, KeyError):
        return float(cfg["cap_usd"])


def rerun_state(cfg: dict) -> str:
    """finished, stopped:<why>, or running."""
    r = cfg["rerun"]
    try:
        with open(r["log"], errors="replace") as f:
            if r["marker"] in f.read():
                return "finished"
    except OSError:
        pass
    try:
        with open(r["state"]) as f:
            status = json.load(f)["partb"]["final"]["status"]
        if status in STOPPED:
            return f"stopped:{status}"
    except (OSError, ValueError, KeyError):
        pass
    return "running"


def status_text(state: dict, now: float) -> str:
    lines = [f"checked {stamp(now)}", f"overall: {state['status']}"]
    for key in ("train", "test"):
        j = state[key]
        lines.append(f"{key}: {j['status']} {j.get('call') or ''} starts {j['spawns']}, last result {j.get('result')}")
    sp = state["spend"]
    lines.append(f"spend this month, USD: about {sp.get('est', 0):.2f} (Modal's last figure {sp.get('billed')}), cap {sp.get('cap')}")
    lines.append(f"rerun: {state.get('rerun')}")
    lines.append("events:")
    lines += [f"  {e}" for e in state["events"][-30:]]
    return "\n".join(lines) + "\n"


def save(state: dict, cfg: dict, now: float) -> None:
    os.makedirs(cfg["watch_dir"], exist_ok=True)
    tmp = os.path.join(cfg["watch_dir"], "state.json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, os.path.join(cfg["watch_dir"], "state.json"))
    with open(os.path.join(cfg["watch_dir"], "status.txt"), "w") as f:
        f.write(status_text(state, now))


def step(state: dict, cfg: dict, ops) -> None:
    now = ops.now()

    def note(msg: str) -> None:
        state["events"].append(f"{stamp(now)} {msg}")
        print(f"[wait] {msg}", flush=True)

    def start(key: str) -> None:
        j, c = state[key], cfg[key]
        script = c["script"]
        if key == "test" and state["train"]["status"] == "done":
            # The test then refuses to run from a view of storage that lacks the trained cheater.
            script = "export UNSEEN_REQUIRE_PARTIAL=1\n" + script
        j.pop("ended_seen", None)
        j["call"] = ops.spawn(c["name"], script, c["timeout_s"], c["threads"])
        j["spawns"] += 1
        j["status"], j["started_at"] = "running", now
        note(f"{key}: started as {j['call']} (start {j['spawns']})")
        # Saved at once, so a waiter that is replaced right now does not start the job twice.
        save(state, cfg, now)
        ops.commit()

    def follow(key: str) -> None:
        j, c = state[key], cfg[key]
        kind, res = ops.poll(j["call"])
        if kind == "running":
            return
        j["result"] = {k: v for k, v in res.items() if k != "tail"} if isinstance(res, dict) else None
        code = res.get("code") if isinstance(res, dict) else None
        if code == 0 and os.path.exists(c["done_file"]):
            j["status"] = "done"
            note(f"{key}: finished")
        elif code == 0 and not j.get("ended_seen"):
            # Its files can take a moment to show up here. Look once more at the next check.
            j["ended_seen"] = now
        elif j["spawns"] < cfg["max_spawns"]:
            j["status"] = "retry"
            note(f"{key}: ended with code {code} and no result file, starting it again at the next check")
        else:
            j["status"] = "failed"
            note(f"{key}: ended with code {code} after {j['spawns']} starts, giving up on it")

    # Spend first: at the cap this waiter stops its own jobs and ends.
    sp = state["spend"]
    if now - sp.get("read_at", 0) >= cfg["billing_every_s"]:
        billed = ops.billed()
        if billed is not None:
            sp.update(billed=round(billed, 3), read_at=now)
    sp["cap"] = cap(cfg)
    if sp.get("billed") is not None:
        sp["est"] = sp["billed"] + cfg["lag_usd"] + cfg["burn_usd_per_h"] * (now - sp["read_at"]) / 3600
        if sp["est"] >= sp["cap"]:
            for key in ("train", "test"):
                if state[key]["status"] == "running":
                    ops.cancel(state[key]["call"])
                    state[key]["status"] = "paused_budget"
            state["status"] = "paused_budget"
            note(f"spend is about ${sp['est']:.2f} USD against a cap of ${sp['cap']:.2f}. Stopped this waiter's jobs")
            return

    train, test = state["train"], state["test"]
    if train["status"] in ("pending", "retry"):
        start("train")
    elif train["status"] == "running":
        follow("train")

    if test["status"] == "pending" and train["status"] in ("done", "failed"):
        state["rerun"] = rerun_state(cfg)
        if state["rerun"] == "finished":
            start("test")
        elif state["rerun"].startswith("stopped"):
            state["status"] = "rerun_stopped"
            note(f"the rerun was stopped ({state['rerun']}), so the test did not start")
            return
    elif test["status"] == "retry":
        start("test")
    elif test["status"] == "running":
        follow("test")

    if test["status"] in ("done", "failed"):
        state["status"] = "done" if test["status"] == "done" else "test_failed"
        note(f"over: test {test['status']}, training {train['status']}")
    elif now - state["started_at"] > cfg["give_up_s"]:
        for key in ("train", "test"):
            if state[key]["status"] == "running":
                ops.cancel(state[key]["call"])
                state[key]["status"] = "stopped"
        state["status"] = "gave_up"
        note("waited past the limit, stopped")


def run(cfg: dict, ops, max_polls: int = 10**9) -> dict:
    ops.reload()
    path = os.path.join(cfg["watch_dir"], "state.json")
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
        state["events"].append(f"{stamp(ops.now())} waiter container started again, carrying on")
    else:
        blank = {"status": "pending", "call": None, "spawns": 0, "result": None}
        state = {"status": "waiting", "started_at": ops.now(), "train": dict(blank), "test": dict(blank),
                 "spend": {}, "rerun": None, "events": []}
    for _ in range(max_polls):
        if state["status"] != "waiting":
            break
        ops.reload()
        step(state, cfg, ops)
        save(state, cfg, ops.now())
        ops.commit()
        if state["status"] != "waiting":
            break
        ops.sleep(cfg["poll_s"])
    return {"status": state["status"], "train": state["train"]["status"], "test": state["test"]["status"]}
