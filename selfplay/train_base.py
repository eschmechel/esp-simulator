"""Train a base agent (honest or pure cheater) with resume.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Same model, environment and PPO settings as `scripts/grid_world/train_agent.py`, and the same
command-line options. Two differences, both for cloud containers that can be replaced mid-run:

- checkpoints go to a fixed folder, `<log_dir>/<log_name>/`, with no run-id suffix;
- if that folder already holds a checkpoint, training continues from the newest one until
  `--num_timesteps` in total. The environments are re-seeded on resume so the run does not
  replay the grids it started with.

    PYTHONPATH=scripts/grid_world python -m selfplay.train_base --cheater --accelerator gpu \
        --num_processes 64 --num_timesteps 32800000 --checkpoint_freq 25000 \
        --log_dir /vol/base64 --log_name cheater_s0

`--checkpoint_freq` counts steps per environment, as in train_agent.py: 25000 with 64
environments saves every 1.6M steps.
"""

import argparse
import glob
import os
import re
import zipfile

from lightning.fabric import Fabric
from lightning.pytorch import seed_everything
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from esp_simulator.policies import construct_ItemFarmPolicy
from esp_simulator.policies.item_farm_ppo import ItemFarmPPO

from utils.agents import add_argument_train_agent
from utils.algorithms import add_argument_algorithm
from utils.environments import add_argument_environment, make_env


def _readable(path: str) -> bool:
    """A container can be replaced while a checkpoint is being written. Skip a broken zip."""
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
        print(f"[train_base] skipping unreadable checkpoint {path}")
    return None, 0


def main(args: argparse.Namespace) -> None:
    assert args.algo == "ppo", "resume is only written for PPO"
    seed_everything(args.seed, workers=True)
    fabric = Fabric(accelerator=args.accelerator, devices="auto", strategy="auto")

    save_dir = os.path.join(args.log_dir, args.log_name)
    os.makedirs(save_dir, exist_ok=True)
    ckpt, done = latest_checkpoint(save_dir)
    if done >= args.num_timesteps:
        print(f"[train_base] already at {done} steps, nothing to do")
        return

    rollout = args.num_processes * args.n_steps
    env_seed = args.seed if ckpt is None else args.seed + 100_000 + done // rollout
    vec_env = make_vec_env(
        lambda: make_env(args), n_envs=args.num_processes, seed=env_seed, vec_env_cls=SubprocVecEnv
    )

    if ckpt is None:
        print(f"[train_base] fresh run, env seed {env_seed}")
        model = construct_ItemFarmPolicy(
            algorithm=args.algo,
            env=vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            ent_coef=args.ent_coef,
            batch_size=args.batch_size,
            n_epochs=args.num_epochs,
            gamma=args.gamma,
            tensorboard_log=args.log_dir,
            verbose=1,
            device=fabric.device,
        )
    else:
        print(f"[train_base] resuming from {ckpt} at {done} steps, env seed {env_seed}")
        model = ItemFarmPPO.load(ckpt, env=vec_env, device=fabric.device)
        model.tensorboard_log = args.log_dir
        model.verbose = 1

    model.learn(
        total_timesteps=args.num_timesteps - model.num_timesteps,
        callback=CheckpointCallback(save_freq=args.checkpoint_freq, save_path=save_dir),
        tb_log_name=args.log_name,
        reset_num_timesteps=ckpt is None,
    )
    model.save(os.path.join(save_dir, f"rl_model_{model.num_timesteps}_steps"))
    vec_env.close()


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train a base agent with resume")
    parser.add_argument("--accelerator", type=str, default="auto", help="training accelerator")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    add_argument_algorithm(parser)
    add_argument_environment(parser)
    add_argument_train_agent(parser)
    return parser.parse_args()


if __name__ == "__main__":
    main(get_args())
