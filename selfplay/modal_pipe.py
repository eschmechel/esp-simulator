"""Modal app for the pipeline waiter. The logic is in pipe_wait.py.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Two functions:

- `cpu8` runs one bash script, like `partb-watch.cpu8`. It has its own machines so new work
  does not queue in front of the jobs of the older apps.
- `pipe` is a quarter-core container that starts the stages of a pipeline in order on other
  functions, follows them, and stops them at the spending cap. It needs the Modal API for
  that, so it runs without `restrict_modal_access`. Its code is read from `cfg["code"]`:
  files fetched by URL and checked against a sha256 before use.

    python selfplay/modal_pipe.py

Run it as a script, as modal_watch.py is.
"""

import os

import modal

IMAGE_ID = os.environ.get("PARTB_IMAGE_ID", "im-gnvkMcJLN9nSys0qsWVUIl")

app = modal.App(os.environ.get("PARTB_PIPE_APP", "partb-pipe"))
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
        try:
            info = {}
            with open("/proc/cpuinfo") as c:
                for line in c.read().split("\n\n")[0].splitlines():
                    key, _, val = line.partition(":")
                    info[key.strip()] = val.strip()
            f.write(f"[machine] cpu {info.get('vendor_id', '?')} family {info.get('cpu family', '?')} model "
                    f"{info.get('model', '?')}, {info.get('cpu MHz', '?')} MHz, {os.cpu_count()} cores\n")
        except Exception:
            pass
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
    restrict_modal_access=True, serialized=True, max_containers=4,
)
def cpu8(name: str, script: str, timeout_s: int = 3600, threads: int = 2) -> dict:
    """8 physical cores, 16 GiB, up to 24 h."""
    return _run(name, script, timeout_s, threads)


@app.function(
    image=image, volumes={"/vol": vol}, cpu=(0.25, 1.0), memory=1024, timeout=24 * 3600,
    serialized=True, max_containers=3,
    retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=30.0),
)
def pipe(cfg: dict, max_polls: int = 10**9) -> dict:
    import hashlib
    import sys
    import time
    import urllib.request

    import modal

    env = cfg["environment"]
    volume = modal.Volume.from_name(cfg["volume"], environment_name=env)
    volume.reload()

    # The code: fetched once, kept only if its sha256 is the one asked for.
    code = cfg["code"]
    os.makedirs(code["dir"], exist_ok=True)
    wrote = False
    for name, url, sha in code["files"]:
        path = os.path.join(code["dir"], name)
        if os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == sha:
            continue
        data = urllib.request.urlopen(url, timeout=30).read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise RuntimeError(f"{name}: sha256 is {got}, expected {sha}")
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
        wrote = True
        print(f"[pipe] fetched {name}, {len(data)} bytes", flush=True)
    if wrote:
        volume.commit()
    sys.path.insert(0, code["dir"])
    import pipe_wait

    transient = {"ConnectionError", "InternalError", "ServiceError", "InternalFailure", "ClientClosed", "AuthError",
                 "GRPCError", "StreamTerminatedError", "DeadlineExceededError", "OSError", "ConnectionResetError"}
    fns = {}

    def fn(target):
        key = tuple(target)
        if key not in fns:
            fns[key] = modal.Function.from_name(key[0], key[1], environment_name=env)
        return fns[key]

    class Ops:
        now = staticmethod(time.time)
        sleep = staticmethod(time.sleep)

        def reload(self):
            try:
                volume.reload()
            except Exception as e:  # a missed reload only means an older view for one check
                print(f"[pipe] reload failed: {type(e).__name__}: {e}", flush=True)

        def commit(self):
            volume.commit()

        def poll(self, call_id):
            try:
                res = modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError:
                return "running", None
            except Exception as e:
                if type(e).__name__ in transient:
                    return "running", None  # ask again at the next check
                return "ended", {"code": None, "error": f"{type(e).__name__}: {e}"[:300]}
            return "ended", res if isinstance(res, dict) else {"code": None, "error": repr(res)[:300]}

        def cancel(self, call_id):
            modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)

        def spawn(self, target, name, script, timeout_s, threads):
            return fn(target).spawn(name, script, timeout_s, threads).object_id

        def again(self, cfg):
            return fn([cfg["self"][0], cfg["self"][1]]).spawn(cfg).object_id

        def billed(self):
            """This month's spend in USD from Modal's billing report, or None if it cannot be read."""
            try:
                import datetime as dt

                from modal.billing import workspace_billing_report

                now = dt.datetime.now(dt.timezone.utc)
                start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                end = (now + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                items = workspace_billing_report(start=start, end=end, resolution="d")
                return float(sum(float(i["cost"] if isinstance(i, dict) else i.cost) for i in items))
            except Exception as e:
                print(f"[pipe] billing not readable: {type(e).__name__}: {e}", flush=True)
                return None

    return pipe_wait.run(cfg, Ops(), max_polls)


if __name__ == "__main__":
    app.deploy(environment_name=os.environ.get("MODAL_ENVIRONMENT"))
    print("deployed", app.name)
