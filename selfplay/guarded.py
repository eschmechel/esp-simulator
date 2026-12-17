"""Run a command and stop it if it goes quiet.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

A hung job on a rented machine keeps billing until its timeout. This wrapper watches files
the job writes (a log, a run folder) and kills the job when none of them has changed for
`stale_seconds`. Exit code 97 means the guard stopped it.

    python guarded.py 600 /vol/logs/run.log -- python train.py ...
"""

import os
import signal
import subprocess
import sys
import time


def newest(paths: list[str]) -> float:
    latest = 0.0
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in files:
                    try:
                        latest = max(latest, os.path.getmtime(os.path.join(root, f)))
                    except OSError:
                        pass
        elif os.path.exists(p):
            latest = max(latest, os.path.getmtime(p))
    return latest


def main() -> None:
    stale = int(sys.argv[1])
    sep = sys.argv.index("--")
    watch, cmd = sys.argv[2:sep], sys.argv[sep + 1 :]
    proc = subprocess.Popen(cmd, start_new_session=True)
    start = time.time()
    while True:
        try:
            sys.exit(proc.wait(timeout=60))
        except subprocess.TimeoutExpired:
            pass
        quiet = time.time() - max(newest(watch), start)
        if quiet > stale:
            print(f"[guard] nothing written for {quiet:.0f}s (limit {stale}s), stopping the job", flush=True)
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(20)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            sys.exit(97)


if __name__ == "__main__":
    main()
