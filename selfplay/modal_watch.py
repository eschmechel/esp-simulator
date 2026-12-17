"""Supervisor for the long Part B runs on Modal. The logic is in watchlib.py.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Two functions:

- `cpu8` runs one bash script like `partb.job8`, with a 24 h limit for the full Part B chain.
- `watch` is a quarter-core container that polls the volume and the running calls, stops a
  run that stalls or falls apart, and starts what comes next. It needs the Modal API, so it
  is the one function here without `restrict_modal_access`. It runs only code from this repo.

    modal deploy selfplay/modal_watch.py
"""

import os

import modal

IMAGE_ID = os.environ.get("PARTB_IMAGE_ID", "im-gnvkMcJLN9nSys0qsWVUIl")

app = modal.App("partb-watch")
image = modal.Image.from_id(IMAGE_ID)
vol = modal.Volume.from_name("partb", create_if_missing=True)


def _run(name: str, script: str, timeout_s: int, threads: int) -> dict:
    import subprocess
    import time

    os.makedirs("/vol/logs", exist_ok=True)
    log = f"/vol/logs/{name}.log"
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    start = time.time()
    with open(log, "a") as f:
        f.write(f"\n=== {name} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n")
        f.flush()
        try:
            code = subprocess.run(
                ["bash", "-c", script], cwd="/app", stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout_s
            ).returncode
        except subprocess.TimeoutExpired:
            code = -9
        seconds = time.time() - start
        f.write(f"\n=== {name} end code={code} seconds={seconds:.0f} ===\n")
    with open(log, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 6000))
        tail = f.read().decode("utf-8", "replace")
    return {"name": name, "code": code, "seconds": round(seconds), "tail": tail}


@app.function(
    image=image, volumes={"/vol": vol}, cpu=(8.0, 8.0), memory=16384, timeout=24 * 3600,
    restrict_modal_access=True, serialized=True, max_containers=3,
)
def cpu8(name: str, script: str, timeout_s: int = 3600, threads: int = 2) -> dict:
    """8 physical cores, 16 GiB, up to 24 h."""
    return _run(name, script, timeout_s, threads)


@app.function(
    image=image, volumes={"/vol": vol}, cpu=(0.25, 1.0), memory=1024, timeout=24 * 3600,
    serialized=True, max_containers=2,
    retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=30.0),
)
def watch(initial: dict, cfg: dict, max_polls: int = 10**9) -> dict:
    import sys
    import time

    import modal

    sys.path.insert(0, cfg["code_dir"])
    import watchlib

    env = cfg["environment"]
    volume = modal.Volume.from_name(cfg["volume"], environment_name=env)
    targets = {k: modal.Function.from_name(a, f, environment_name=env) for k, (a, f) in cfg["targets"].items()}
    transient = {"ConnectionError", "InternalError", "ServiceError", "InternalFailure", "ClientClosed", "AuthError",
                 "GRPCError", "StreamTerminatedError", "DeadlineExceededError", "OSError", "ConnectionResetError"}

    class Ops:
        now = staticmethod(time.time)
        sleep = staticmethod(time.sleep)

        def reload(self):
            volume.reload()

        def commit(self):
            volume.commit()

        def poll(self, call_id):
            try:
                res = modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError:
                return "running", None
            except Exception as e:
                if type(e).__name__ in transient:
                    raise
                return "ended", {"code": None, "error": f"{type(e).__name__}: {e}"[:300]}
            return "ended", res if isinstance(res, dict) else {"code": None, "error": repr(res)[:300]}

        def cancel(self, call_id):
            modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)

        def spawn(self, kind, name, script, timeout_s, threads):
            return targets[kind].spawn(name, script, timeout_s, threads).object_id

    return watchlib.run(initial, cfg, Ops(), max_polls)
