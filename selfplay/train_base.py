"""Train a base agent (honest or pure cheater) with resume.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Same model, environment and PPO settings as `scripts/grid_world/train_agent.py`, and the same
command-line options. Two differences, both for cloud containers that can be replaced mid-run:

- checkpoints go to a fixed folder, `<log_dir>/<log_name>/`, with no run-id suffix;
- if that folder already holds a checkpoint, training continues from the newest one until
  `--num_timesteps` in total. The environments are re-seeded on resume so the run does not
  replay the grids it started with.

Added in the Dec 18 audit. Every start and every finished save is written to `progress.json`
(and the start to `run_config/`) in that folder. A folder whose record says a checkpoint was
saved, but where no readable checkpoint is in view, refuses to start over (exit 75) unless
`--allow_fresh` is passed. A resume refuses when `--seed`, `--cheater` or a PPO setting differs
from what the folder was trained with. `--align_checkpoints` moves saves to just after a
rollout's update, so a resume loses a few steps per environment, not most of a rollout; it is
off by default because it changes the step counts in checkpoint names (25000 becomes 24577 per
environment), which the Modal watcher reads as exact multiples of 1.6M.

    PYTHONPATH=scripts/grid_world python -m selfplay.train_base --cheater --accelerator gpu \
        --num_processes 64 --num_timesteps 32800000 --checkpoint_freq 25000 \
        --log_dir /vol/base64 --log_name cheater_s0

`--checkpoint_freq` counts steps per environment, as in train_agent.py: 25000 with 64
environments saves every 1.6M steps.
"""

import argparse
import glob
import json
import os
import re
import sys
import time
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


def read_progress(save_dir: str) -> dict:
    try:
        with open(os.path.join(save_dir, "progress.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"segments": []}


def saved_setting(ckpt: str, key: str):
    """A setting as the checkpoint itself stores it. `load(..., env=...)` overwrites n_envs with
    the new env's, so that one can only be compared before loading."""
    try:
        with zipfile.ZipFile(ckpt) as z, z.open("data") as f:
            return json.load(f).get(key)
    except Exception:  # noqa: BLE001
        return None


class RecordedCheckpoints(CheckpointCallback):
    """CheckpointCallback that also notes each finished save in progress.json, so a later start
    can tell "nothing was ever saved here" from "the saved files are not in view"."""

    def __init__(self, *args, on_save=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._on_save = on_save

    def _on_step(self) -> bool:
        out = super()._on_step()
        if self._on_save is not None and self.n_calls % self.save_freq == 0:
            try:
                self._on_save(int(self.num_timesteps))
            except Exception as e:  # noqa: BLE001 - a missed note must never stop training
                print(f"[train_base] could not note the save in progress.json: {e!r}", flush=True)
        return out


def write_progress(save_dir: str, prog: dict) -> None:
    path = os.path.join(save_dir, "progress.json")
    with open(path + ".tmp", "w") as f:
        json.dump(prog, f, indent=1)
    os.replace(path + ".tmp", path)


def main(args: argparse.Namespace) -> None:
    assert args.algo == "ppo", "resume is only written for PPO"
    fabric = Fabric(accelerator=args.accelerator, devices="auto", strategy="auto")

    save_dir = os.path.join(args.log_dir, args.log_name)
    os.makedirs(save_dir, exist_ok=True)
    ckpt, done = latest_checkpoint(save_dir)
    prog = read_progress(save_dir)
    # The furthest point this folder is known to have saved: a start from a checkpoint, a noted
    # save, or a finished run.
    known = max([max(s.get("start_steps", 0), s.get("saved_steps", 0), s.get("end_steps", 0)) for s in prog["segments"]] + [0])
    leftovers = glob.glob(os.path.join(save_dir, "rl_model_*_steps.zip"))
    if ckpt is not None and args.allow_fresh:
        raise SystemExit(f"[train_base] --allow_fresh, but {ckpt} is readable. Move the old checkpoints out of "
                         f"{save_dir} first if a new run from zero is really meant; nothing was started.")
    if ckpt is None and (known > 0 or leftovers):
        # Dec 18 audit: a folder that has saved a checkpoint before must not quietly start a second
        # run from zero in the same place (storage not yet in view, or files moved). Nor must a
        # folder with checkpoint files and no record at all. A folder whose recorded starts all
        # died before a save finished has nothing to lose: it starts over, and a half-written
        # first checkpoint does not block it.
        if args.allow_fresh:
            # Old checkpoint files that come back into view later must not be taken for this run's.
            if leftovers:
                aside = os.path.join(save_dir, f"set_aside_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
                os.makedirs(aside, exist_ok=True)
                for f in leftovers:
                    os.replace(f, os.path.join(aside, os.path.basename(f)))
                print(f"[train_base] --allow_fresh: moved {len(leftovers)} old checkpoint file(s) to {aside}", flush=True)
            print(f"[train_base] --allow_fresh: starting from zero in {save_dir}; the earlier record is kept under 'earlier'", flush=True)
            prog = {"segments": [], "earlier": prog.get("earlier", []) + [prog["segments"]]}
            known = 0
        elif known > 0 or not prog["segments"] or len(leftovers) > 1:
            # One unreadable file after starts that never noted a save is a save cut off mid-write.
            # More than one means saves did finish, perhaps under code that did not note them.
            print(f"[train_base] {save_dir} has {len(leftovers)} checkpoint file(s) and a record of saves up to "
                  f"{known} steps, but no readable checkpoint. Not starting from zero. Pass --allow_fresh to do that on purpose.",
                  flush=True)
            sys.exit(75)
    if ckpt is not None and done < known:
        print(f"[train_base] newest readable checkpoint is at {done} steps but this folder is on record at {known}. "
              "Storage may be out of date. Not going back.", flush=True)
        sys.exit(75)
    if ckpt is not None and prog["segments"]:
        last = prog["segments"][-1]
        for name, mine in (("seed", int(args.seed)), ("cheater", bool(args.cheater))):
            if name in last and last[name] != mine:
                raise SystemExit(f"[train_base] --{name} {mine} differs from this folder's earlier start ({last[name]}); not resuming")
    if ckpt is not None:
        n_saved = saved_setting(ckpt, "n_envs")
        if n_saved is not None and int(n_saved) != args.num_processes:
            raise SystemExit(f"[train_base] --num_processes {args.num_processes} differs from the checkpoint's {n_saved}; not resuming")
    if done >= args.num_timesteps:
        print(f"[train_base] already at {done} steps, nothing to do")
        return

    rollout = args.num_processes * args.n_steps
    # Fresh run: the paper's seeding (env seeds seed .. seed + n_envs - 1). On resume the env state
    # is gone, so new seeds are used: a block per rollout, far from every game-seed range in use,
    # with no two resumes sharing an env seed. torch and numpy also get a new seed per resume.
    env_seed = args.seed if ckpt is None else args.seed + 10**9 + (done // rollout) * args.num_processes
    seed_everything(args.seed if ckpt is None else args.seed + done, workers=True)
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
        # The checkpoint carries its own settings. Say so if the command line disagrees.
        # (num_processes is compared above, before the load replaces the saved value.)
        for name, mine, theirs in [("n_steps", args.n_steps, model.n_steps),
                                   ("batch_size", args.batch_size, model.batch_size), ("num_epochs", args.num_epochs, model.n_epochs),
                                   ("gamma", args.gamma, model.gamma), ("ent_coef", args.ent_coef, model.ent_coef)]:
            if mine != theirs:
                raise SystemExit(f"[train_base] --{name} {mine} differs from the checkpoint's {theirs}; not resuming")

    # A save in the middle of a rollout loses that rollout's steps on resume (the buffer is not
    # saved), and a save on the last step of a rollout loses the whole rollout, because the save
    # happens before the update. A save just past a rollout's end loses only the few steps since
    # (the save point drifts one step further into the rollout with every save).
    # Off by default: it changes the step counts in checkpoint names, and the loss it avoids is
    # at most one rollout (131,072 steps at 64 x 2048) per resume.
    save_freq = args.checkpoint_freq
    if args.align_checkpoints and save_freq >= args.n_steps and save_freq % args.n_steps != 1:
        save_freq = (save_freq // args.n_steps) * args.n_steps + 1
        print(f"[train_base] checkpoint every {save_freq} steps per env (asked {args.checkpoint_freq}), "
              "so a resume loses a few steps per env, not a rollout")

    prog["segments"].append({
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "start_steps": int(done),
        "from_checkpoint": ckpt, "env_seed": int(env_seed), "seed": int(args.seed), "cheater": bool(args.cheater),
        "target_steps": int(args.num_timesteps), "save_freq": int(save_freq), "device": str(fabric.device),
    })
    write_progress(save_dir, prog)
    try:
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(save_dir, __file__, vars(args), {"start_steps": int(done), "env_seed": int(env_seed)})
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)

    def note_save(steps: int) -> None:
        prog["segments"][-1]["saved_steps"] = steps
        write_progress(save_dir, prog)

    model.learn(
        total_timesteps=args.num_timesteps - model.num_timesteps,
        callback=RecordedCheckpoints(save_freq=save_freq, save_path=save_dir, on_save=note_save),
        tb_log_name=args.log_name,
        reset_num_timesteps=ckpt is None,
    )
    model.save(os.path.join(save_dir, f"rl_model_{model.num_timesteps}_steps"))
    prog["segments"][-1]["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prog["segments"][-1]["end_steps"] = int(model.num_timesteps)
    write_progress(save_dir, prog)
    vec_env.close()


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train a base agent with resume")
    parser.add_argument("--accelerator", type=str, default="auto", help="training accelerator")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--allow_fresh", action="store_true",
                        help="start from zero even though this folder has a record of an earlier save")
    parser.add_argument("--align_checkpoints", action="store_true",
                        help="save just after a rollout's update (changes the step counts in checkpoint names)")
    add_argument_algorithm(parser)
    add_argument_environment(parser)
    add_argument_train_agent(parser)
    return parser.parse_args()


if __name__ == "__main__":
    main(get_args())
