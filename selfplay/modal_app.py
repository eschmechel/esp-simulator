"""Run Part B steps on Modal CPU containers.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The image holds this repo at /app with a plain CPU build of torch 2.6.0 (the ROCm pin in
pyproject.toml is for the homelab). It is built once from `modal/Dockerfile` and referenced
by id. Everything a run writes goes to the `partb` Volume under /vol, so a container can be
replaced without losing a finished round.

Deploy once, then start jobs detached from any machine that is logged in to Modal:

    modal deploy selfplay/modal_app.py
    python - <<'EOF'
    import modal
    job = modal.Function.from_name("partb", "job4")
    call = job.spawn("round_s0", "python -m selfplay.round --run_dir /vol/runs/s0 --rounds 3", 6 * 3600)
    print(call.object_id)
    EOF

Each job runs one bash script from /app and appends its output to /vol/logs/<name>.log.
`timeout_s` stops a job that runs away, so a mistake cannot eat the month's credit.
"""

import os

import modal

IMAGE_ID = os.environ.get("PARTB_IMAGE_ID", "im-gnvkMcJLN9nSys0qsWVUIl")

app = modal.App("partb")
image = modal.Image.from_id(IMAGE_ID)
vol = modal.Volume.from_name("partb", create_if_missing=True)


def _run(name: str, script: str, timeout_s: int, threads: int) -> dict:
    import subprocess
    import time

    os.makedirs("/vol/logs", exist_ok=True)
    log = f"/vol/logs/{name}.log"
    env = dict(os.environ)
    # os.cpu_count() reports the host's cores, not the container's share. Without this
    # torch starts one thread per host core and they fight over the few we rent.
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


_common = dict(image=image, volumes={"/vol": vol}, restrict_modal_access=True, serialized=True, max_containers=6)


# cpu=(request, limit): without the limit a container may burst 16 cores past its request,
# and Modal bills the higher of request and use. The first test (gendata with 8 workers
# of 4 threads each) cost about 1.5x the list-rate estimate.
@app.function(cpu=(8.0, 8.0), memory=16384, timeout=12 * 3600, **_common)
def job8(name: str, script: str, timeout_s: int = 3600, threads: int = 4) -> dict:
    """8 physical cores, 16 GiB. For data generation with --parallel 8 and for full rounds."""
    return _run(name, script, timeout_s, threads)


@app.function(cpu=(4.0, 4.0), memory=8192, timeout=12 * 3600, **_common)
def job4(name: str, script: str, timeout_s: int = 3600, threads: int = 2) -> dict:
    """4 physical cores, 8 GiB. Enough for one PPO run with 4 envs."""
    return _run(name, script, timeout_s, threads)
