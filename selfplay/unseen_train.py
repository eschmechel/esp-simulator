"""Train a partial ESP cheater: PPO in the limited-sight environment, from a trained agent.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The ESP cheater was trained with the whole board in view, so with sight cut to a window it
plays worse than it could. This trains it on in unseen_env.PartialEspEnv with plain PPO, no
detector in the loop, with the PPO settings saved in the starting agent's file.

Checkpoints go to `--out_dir`. If the folder already holds one, training continues from the
newest until `--steps` in total, so a replaced container loses minutes. `final.zip` marks the
end.

    python unseen_train.py --init cheater.zip --league league.json --radius 2 \
        --steps 4000000 --out_dir /vol/unseen/x/partial5
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from esp_simulator.policies.item_farm_ppo import ItemFarmPPO  # noqa: E402

import unseen_env  # noqa: E402

TRAIN_SEED = 7_000_000  # far from every seed range a league uses for games


def _readable(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def latest_checkpoint(folder: str) -> tuple[str | None, int]:
    found = []
    for path in glob.glob(os.path.join(folder, "rl_model_*_steps.zip")):
        m = re.search(r"rl_model_(\d+)_steps\.zip$", path)
        if m:
            found.append((int(m.group(1)), path))
    for steps, path in sorted(found, reverse=True):
        if _readable(path):
            return path, steps
        print(f"[unseen_train] skipping unreadable checkpoint {path}", flush=True)
    return None, 0


def main() -> None:
    ap = argparse.ArgumentParser("Train a partial ESP cheater")
    ap.add_argument("--init", required=True, help="the trained agent to start from")
    ap.add_argument("--league", required=True, help="a league.json, read for the environment settings")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--num_envs", type=int, default=8)
    ap.add_argument("--save_every", type=int, default=262_144, help="steps between checkpoints")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)

    final = os.path.join(a.out_dir, "final.zip")
    if os.path.exists(final) and _readable(final):
        print("[unseen_train] final.zip is already there, nothing to do", flush=True)
        return
    with open(a.league) as f:
        env_cfg = json.load(f)["env"]
    os.makedirs(a.out_dir, exist_ok=True)
    ckpt, done = latest_checkpoint(a.out_dir)

    radius = a.radius
    seed = TRAIN_SEED if ckpt is None else TRAIN_SEED + 1000 + done // 1000
    vec_env = make_vec_env(
        lambda: unseen_env.make_partial(env_cfg, radius), n_envs=a.num_envs, seed=seed, vec_env_cls=SubprocVecEnv
    )
    if ckpt is None:
        print(f"[unseen_train] starting from {a.init}, radius {radius}, {a.steps} steps, env seed {seed}", flush=True)
        model = ItemFarmPPO.load(a.init, env=vec_env, device="cpu")
        remaining = a.steps
    else:
        print(f"[unseen_train] picking up from {ckpt} at {done} steps, env seed {seed}", flush=True)
        model = ItemFarmPPO.load(ckpt, env=vec_env, device="cpu")
        remaining = a.steps - done
    model.tensorboard_log = None
    model.verbose = 1
    with open(os.path.join(a.out_dir, "train.json"), "w") as f:
        json.dump({"init": a.init, "radius": radius, "steps": a.steps, "num_envs": a.num_envs,
                   "lr": str(model.learning_rate), "n_steps": model.n_steps, "batch_size": model.batch_size,
                   "n_epochs": model.n_epochs, "ent_coef": model.ent_coef, "gamma": model.gamma}, f, indent=1)

    if remaining > 0:
        model.learn(
            total_timesteps=remaining,
            callback=CheckpointCallback(save_freq=max(1, a.save_every // a.num_envs), save_path=a.out_dir),
            reset_num_timesteps=ckpt is None,
        )
        model.save(os.path.join(a.out_dir, f"rl_model_{model.num_timesteps}_steps"))
    vec_env.close()
    last, steps = latest_checkpoint(a.out_dir)
    tmp = final + ".tmp"
    shutil.copyfile(last, tmp)
    os.replace(tmp, final)
    print(f"[unseen_train] finished at {steps} steps, saved {final}", flush=True)


if __name__ == "__main__":
    main()
