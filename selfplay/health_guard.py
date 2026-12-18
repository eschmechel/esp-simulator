"""Run a base-agent training and stop it if the policy falls apart.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Same rule as the supervisor's (watchlib.health): past 15M steps, a policy whose games are
back at the length limit, or whose reward fell to 60% of its best, has collapsed. Training
on would only burn GPU time. Exit code 98 means this guard stopped the job.

    python health_guard.py /vol/logs/run.log /vol/code -- python train_base.py ...

The second argument is the folder that holds watchlib.py.
"""

import os
import signal
import subprocess
import sys
import time


def main() -> None:
    log, lib = sys.argv[1], sys.argv[2]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    sys.path.insert(0, lib)
    import watchlib

    proc = subprocess.Popen(cmd)  # same process group, so a guard around this one stops both
    while True:
        try:
            sys.exit(proc.wait(timeout=120))
        except subprocess.TimeoutExpired:
            pass
        try:
            h = watchlib.health(watchlib.parse_logs([log]))
        except Exception as e:  # a log that cannot be read must not stop a healthy run
            print(f"[health] could not read {log}: {type(e).__name__}", flush=True)
            continue
        if h.get("collapsed"):
            print(f"[health] the policy collapsed at {h.get('steps')} steps (game length {h.get('cur_len')}, best "
                  f"{h.get('best_len')}; reward {h.get('cur_rew')}, best {h.get('best_rew')}), stopping the job", flush=True)
            proc.send_signal(signal.SIGTERM)
            time.sleep(20)
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            sys.exit(98)


if __name__ == "__main__":
    main()
