"""Pipeline waiter: runs a list of jobs in dependency order and stops them at the spending cap.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Runs in a quarter-core Modal container (modal_pipe.py). Everything that touches Modal or the
clock comes in through `ops`, so the logic can be tried with a fake one.

A stage starts when every stage it needs is done and every file it needs exists. A stage
whose `done_file` is already there is not run. A stage that
ends with code 75 (its machine had an old view of storage) is started again after a wait and
that does not count against its starts. Any other failure is retried until `max_spawns`; then
the stage is failed and everything that needs it is blocked. Other stages carry on. At the
cap the waiter stops its own running jobs and ends. It never touches another job.

cfg keys: watch_dir, stages [{name, target [app, fn], script, timeout_s, threads, done_file,
needs [stage names], needs_files [paths], usd_per_h, max_spawns, no_retry_codes, adopt}], limits {"app/fn": most jobs at once},
cap_usd, cap_file, lag_usd, billing_every_s, poll_s, max_spawns, stale_wait_s, max_stale,
give_up_s. A file `<watch_dir>/more_stages.json` (a list of stages) is read at every check
and its new stages are added, so work can be queued behind a running pipeline.
"""

from __future__ import annotations

import json
import os
import time

STALE_CODE = 75
OVER = ("done", "failed", "blocked")


def stamp(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(t))


def cap(cfg: dict) -> float:
    try:
        with open(cfg["cap_file"]) as f:
            return float(f.read().strip())
    except (OSError, ValueError, KeyError):
        return float(cfg["cap_usd"])


def status_text(state: dict, cfg: dict, now: float) -> str:
    lines = [f"checked {stamp(now)}", f"overall: {state['status']}"]
    for st in cfg["stages"]:
        j = state["stages"][st["name"]]
        extra = f" {j['call']}" if j.get("call") and j["status"] == "running" else ""
        res = j.get("result") or {}
        tail = f", last result code {res.get('code')} after {res.get('seconds')}s" if res else ""
        lines.append(f"{st['name']}: {j['status']}{extra}, starts {j['spawns']}{tail}")
    sp = state["spend"]
    lines.append(f"spend this month, USD: about {sp.get('est', 0):.2f} (Modal's last figure {sp.get('billed')}), cap {sp.get('cap')}")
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
        f.write(status_text(state, cfg, now))


def add_more(state: dict, cfg: dict) -> None:
    """Stages queued later, from more_stages.json. A stage whose name is known is left as it is."""
    try:
        with open(os.path.join(cfg["watch_dir"], "more_stages.json")) as f:
            more = json.load(f)
    except (OSError, ValueError):
        more = []
    known = {s["name"] for s in cfg["stages"]}
    for st in more:
        if isinstance(st, dict) and st.get("name") and st["name"] not in known:
            cfg["stages"].append(st)
            known.add(st["name"])
            state["events"].append(f"{stamp(time.time())} {st['name']}: added to the pipeline")
    for st in cfg["stages"]:
        if st["name"] not in state["stages"]:
            # "adopt" names a call that is already running this stage's script: it is followed, not started twice.
            call = st.get("adopt")
            state["stages"][st["name"]] = {"status": "running" if call else "pending", "call": call,
                                           "spawns": 1 if call else 0, "stale": 0, "result": None}


def step(state: dict, cfg: dict, ops) -> None:
    now = ops.now()
    add_more(state, cfg)
    jobs = state["stages"]

    def note(msg: str) -> None:
        state["events"].append(f"{stamp(now)} {msg}")
        print(f"[pipe] {msg}", flush=True)

    def key(st: dict) -> str:
        return "/".join(st["target"])

    def running_on(k: str) -> int:
        return sum(1 for s in cfg["stages"] if key(s) == k and jobs[s["name"]]["status"] == "running")

    def start(st: dict) -> None:
        j = jobs[st["name"]]
        checks = "".join(f'test -e "{p}" || {{ echo "[pipe] {p} is not in this machine\'s view of storage"; exit {STALE_CODE}; }}\n'
                         for p in st.get("needs_files", []))
        j.pop("ended_seen", None)
        j["call"] = ops.spawn(st["target"], st["name"], checks + st["script"], st["timeout_s"], st["threads"])
        j["spawns"] += 1
        j["status"], j["started_at"] = "running", now
        note(f"{st['name']}: started as {j['call']} (start {j['spawns']})")
        save(state, cfg, now)
        ops.commit()

    def follow(st: dict) -> None:
        j = jobs[st["name"]]
        kind, res = ops.poll(j["call"])
        if kind == "running":
            j.pop("ended_polls", None)
            return
        # One odd answer from Modal must not restart a job: wait for the same answer twice.
        j["ended_polls"] = j.get("ended_polls", 0) + 1
        if j["ended_polls"] < 2:
            return
        j.pop("ended_polls", None)
        j["result"] = {k: v for k, v in res.items() if k != "tail"} if isinstance(res, dict) else None
        code = res.get("code") if isinstance(res, dict) else None
        if code == 0 and (not st.get("done_file") or os.path.exists(st["done_file"])):
            j["status"] = "done"
            j["ended_at"] = now
            note(f"{st['name']}: finished")
        elif code == 0 and now - j.setdefault("ended_seen", now) < 600:
            pass  # its files can take a moment to show up here
        elif code == STALE_CODE and j.get("stale", 0) < cfg["max_stale"]:
            j["stale"] = j.get("stale", 0) + 1
            j["spawns"] -= 1
            j["status"], j["not_before"] = "retry", now + cfg["stale_wait_s"]
            note(f"{st['name']}: its machine had an old view of storage, starting it again in {cfg['stale_wait_s']}s")
        elif code in st.get("no_retry_codes", []):
            j["status"] = "failed"
            j["ended_at"] = now
            note(f"{st['name']}: ended with code {code}, which is not tried again")
        elif j["spawns"] < st.get("max_spawns", cfg["max_spawns"]):
            j["status"], j["not_before"] = "retry", now + cfg["poll_s"]
            note(f"{st['name']}: ended with code {code}, starting it again")
        else:
            j["status"] = "failed"
            j["ended_at"] = now
            note(f"{st['name']}: ended with code {code} after {j['spawns']} starts, giving up on it")

    # Spend first: at the cap this waiter stops its own jobs and ends.
    sp = state["spend"]
    if now - sp.get("read_at", 0) >= cfg["billing_every_s"]:
        billed = ops.billed()
        if billed is not None:
            sp.update(billed=round(billed, 3), read_at=now)
    sp["cap"] = cap(cfg)
    if sp.get("billed") is not None:
        burn = sum(s.get("usd_per_h", 0.506) for s in cfg["stages"] if jobs[s["name"]]["status"] == "running")
        sp["est"] = sp["billed"] + cfg["lag_usd"] + burn * (now - sp["read_at"]) / 3600
        if sp["est"] >= sp["cap"]:
            for s in cfg["stages"]:
                if jobs[s["name"]]["status"] == "running":
                    ops.cancel(jobs[s["name"]]["call"])
                    jobs[s["name"]]["status"] = "paused_budget"
            state["status"] = "paused_budget"
            note(f"spend is about ${sp['est']:.2f} USD against a cap of ${sp['cap']:.2f}. Stopped this pipeline's jobs")
            return

    for st in cfg["stages"]:
        j = jobs[st["name"]]
        if j["status"] == "running":
            follow(st)
    for st in cfg["stages"]:
        j = jobs[st["name"]]
        if j["status"] not in ("pending", "retry"):
            continue
        needs = [jobs[n]["status"] if n in jobs else "missing" for n in st.get("needs", [])]
        if any(s in ("failed", "blocked", "missing") for s in needs):
            j["status"] = "blocked"
            note(f"{st['name']}: blocked, a stage it needs did not finish")
            continue
        if any(s != "done" for s in needs) or now < j.get("not_before", 0):
            continue
        if j["status"] == "pending" and st.get("done_file") and os.path.exists(st["done_file"]):
            j["status"] = "done"
            note(f"{st['name']}: its result is already there, not run again")
            continue
        if not all(os.path.exists(p) for p in st.get("needs_files", [])):
            continue
        limit = cfg.get("limits", {}).get(key(st))
        if limit is not None and running_on(key(st)) >= limit:
            continue
        start(st)

    left = [s["name"] for s in cfg["stages"] if jobs[s["name"]]["status"] not in OVER]
    if not left:
        bad = [s["name"] for s in cfg["stages"] if jobs[s["name"]]["status"] != "done"]
        state["status"] = "done" if not bad else "ended_with_failures"
        note("over: every stage finished" if not bad else f"over: not finished: {', '.join(bad)}")
    elif now - state["started_at"] > cfg["give_up_s"]:
        for s in cfg["stages"]:
            if jobs[s["name"]]["status"] == "running":
                ops.cancel(jobs[s["name"]]["call"])
                jobs[s["name"]]["status"] = "stopped"
        state["status"] = "gave_up"
        note("waited past the limit, stopped")


def run(cfg: dict, ops, max_polls: int = 10**9, max_seconds: float = 20 * 3600) -> dict:
    ops.reload()
    t0 = ops.now()
    path = os.path.join(cfg["watch_dir"], "state.json")
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
        state["events"].append(f"{stamp(ops.now())} waiter container started again, carrying on")
    else:
        state = {"status": "waiting", "started_at": ops.now(), "stages": {}, "spend": {}, "events": []}
    add_more(state, cfg)
    for _ in range(max_polls):
        if state["status"] != "waiting":
            break
        ops.reload()
        step(state, cfg, ops)
        save(state, cfg, ops.now())
        ops.commit()
        if state["status"] != "waiting":
            break
        if ops.now() - t0 > max_seconds:
            # A container lives 24 h at most: hand over to a new one before that.
            state["events"].append(f"{stamp(ops.now())} handing over to a new waiter container")
            save(state, cfg, ops.now())
            ops.commit()
            ops.again(cfg)
            return {"status": "handed_over"}
        ops.sleep(cfg["poll_s"])
    return {"status": state["status"], "stages": {k: v["status"] for k, v in state["stages"].items()}}
