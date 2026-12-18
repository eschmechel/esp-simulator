"""Modal app for the unseen-cheat test's waiter. The logic is in unseen_wait.py.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

One function, `wait`: a quarter-core container that starts the partial ESP training on
`partb-watch.cpu8`, waits for the rerun to end, starts the test, and stops its own jobs at
the spending cap. It needs the Modal API to start and stop those jobs, so it runs without
`restrict_modal_access`. It runs only code from this repo, read from `cfg["code_dir"]`.

    python selfplay/modal_unseen.py

Run it as a script, as modal_watch.py is.
"""

import os

import modal

IMAGE_ID = os.environ.get("PARTB_IMAGE_ID", "im-gnvkMcJLN9nSys0qsWVUIl")

app = modal.App(os.environ.get("PARTB_UNSEEN_APP", "partb-unseen"))
image = modal.Image.from_id(IMAGE_ID)
vol = modal.Volume.from_name("partb", create_if_missing=True)


@app.function(
    image=image, volumes={"/vol": vol}, cpu=(0.25, 1.0), memory=1024, timeout=24 * 3600,
    serialized=True, max_containers=1,
    retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=30.0),
)
def wait(cfg: dict, max_polls: int = 10**9) -> dict:
    import sys
    import time

    import modal

    env = cfg["environment"]
    volume = modal.Volume.from_name(cfg["volume"], environment_name=env)
    volume.reload()  # the code below may have been written moments ago
    sys.path.insert(0, cfg["code_dir"])
    import unseen_wait

    target = modal.Function.from_name(cfg["target"][0], cfg["target"][1], environment_name=env)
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

        def spawn(self, name, script, timeout_s, threads):
            return target.spawn(name, script, timeout_s, threads).object_id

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
                print(f"[wait] billing not readable: {type(e).__name__}: {e}", flush=True)
                return None

    return unseen_wait.run(cfg, Ops(), max_polls)


if __name__ == "__main__":
    app.deploy(environment_name=os.environ.get("MODAL_ENVIRONMENT"))
    print("deployed partb-unseen")
