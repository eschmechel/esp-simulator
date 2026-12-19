"""Train an ESP cheater that is paid to hide from the hidden-information measure.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

leak_test.py scores a player by how much faster it closes in on items an honest player
could not have seen than chance allows. A cheater that knows about that score can try to
dodge it. This trains one: the full-sight cheater plays in its own environment, and each
step's piece of the score, times `--coef`, is taken off its reward. The piece is exactly
the per-step term leak_test.leak_stat adds up (weighting `--power`, 1 by default), worked
out from a shadow copy of the honest view, so the sum over a game is the game's `num`.

For a player that does not use hidden information the pieces average zero, so the charge
costs it nothing. The full-sight cheater pays about 1.36 a game at power 1 on the 100M
run, against a reward edge over the honest agent of about 0.10. So a coef near 0.07 is
where hiding and cheating break even.

Plain PPO from the starting agent, no detector in the loop. Checkpoints and resume work as
in unseen_train.py. `final.zip` marks the end, and `train_log.json` holds the game length,
true reward and score during training.

    python evade_train.py --init pure.zip --league league.json --coef 0.1 \
        --steps 3000000 --out_dir /vol/evade/x/coef0p1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, os.environ.get("SWEEP_LIB", HERE), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import gymnasium as gym  # noqa: E402


def _empty_dist(w: int, h: int):
    import leak_test

    return leak_test.empty_dist(w, h)


class LeakPenalty(gym.Wrapper):
    """Takes coef times the step's hidden-information term off the reward.

    Sits outside every other wrapper, so `total_reward` in the final info stays the game's
    true reward. The final info also gets `leak_sum`, the game's `num` at this weighting.
    """

    def __init__(self, env, coef: float, power: int = 1, sight: str = "exact"):
        super().__init__(env)
        self.coef = float(coef)
        self.power = int(power)
        # Dec 19: the charge can use the server's estimate of the view (noisy_sight.py) in place
        # of the exact one. "exact" is the earlier behaviour, unchanged.
        self.sight = sight
        self._seed0, self._episode = None, 0

    def _state(self) -> int:
        u = self.env.unwrapped
        return (int(u.agent_pos[0]) * self._h + int(u.agent_pos[1])) * 4 + int(u.agent_dir)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        u = self.env.unwrapped
        w, h = u.grid.width, u.grid.height
        cells, self._tab = _empty_dist(w, h)
        self._h = h
        self._cx = np.array([c[0] for c in cells])
        self._cy = np.array([c[1] for c in cells])
        where = {c: i for i, c in enumerate(cells)}
        self._items = [(int(x), int(y)) for x, y in u.items]
        self._rows = np.array([where[it] for it in self._items], dtype=int)
        self._ix = np.array([it[0] for it in self._items], dtype=int)
        self._iy = np.array([it[1] for it in self._items], dtype=int)
        self._left = np.ones(len(self._items), dtype=bool)
        if self.sight == "exact":
            self._sv = None
            self._known = u.view_mask.copy()
        else:
            import noisy_sight

            # Its own generator, from the first seed this env was reset with and the episode
            # count, so the game's random stream is never touched.
            if self._seed0 is None:
                self._seed0 = int(kwargs.get("seed") or 0)
            self._episode += 1
            self._sv = noisy_sight.ServerSight(self.sight, [self._seed0, self._episode])
            self._known = self._sv.view(u)
        self._s = self._state()
        self.leak_sum = 0.0
        return obs, info

    def step(self, action):
        u = self.env.unwrapped
        uns = ~self._known[self._cx, self._cy]  # inner cells the honest view has not shown yet
        unk = self._left & ~self._known[self._ix, self._iy]  # items still out there, unseen
        ns, m = int(uns.sum()), int(unk.sum())
        s0 = self._s
        obs, reward, term, trunc, info = self.env.step(action)
        s1 = self._state()
        d = 0.0
        if m > 0 and ns > 1:
            g0 = self._tab[:, s0]
            x = (g0 - self._tab[:, s1]) / (1.0 + g0) ** self.power
            d = float(x[self._rows[unk]].sum() - m * x[uns].mean())
        self._known |= u.view_mask if self._sv is None else self._sv.view(u)
        px, py = int(u.agent_pos[0]), int(u.agent_pos[1])
        self._left &= ~((self._ix == px) & (self._iy == py))
        self._s = s1
        self.leak_sum += d
        if term or trunc:
            info = dict(info)
            info["leak_sum"] = self.leak_sum
        return obs, float(reward) - self.coef * d, term, trunc, info


def make_env(env_cfg: dict, coef: float, power: int = 1, sight: str = "exact"):
    import unseen_env

    return LeakPenalty(unseen_env.make_plain(env_cfg, "cheater"), coef, power, sight)


def main() -> None:
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from esp_simulator.policies.item_farm_ppo import ItemFarmPPO

    import unseen_train

    ap = argparse.ArgumentParser("Train a cheater that hides from the hidden-information measure")
    ap.add_argument("--init", required=True, help="the full-sight cheater to start from")
    ap.add_argument("--league", required=True, help="a league.json, read for the environment settings")
    ap.add_argument("--coef", type=float, required=True, help="how much of the score comes off the reward")
    ap.add_argument("--power", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--num_envs", type=int, default=8)
    ap.add_argument("--save_every", type=int, default=262_144, help="steps between checkpoints")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed: environments, torch and numpy")
    ap.add_argument("--sight", default="exact", help="the view the charge is computed from: a noisy_sight model "
                                                     "(exact = the true view, as before Dec 19)")
    a = ap.parse_args()
    import noisy_sight

    if a.sight not in noisy_sight.MODELS:
        raise SystemExit(f"--sight must be one of {noisy_sight.MODELS}")
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)

    final = os.path.join(a.out_dir, "final.zip")
    if os.path.exists(final) and unseen_train._readable(final):
        print("[evade] final.zip is already there, nothing to do", flush=True)
        return
    with open(a.league) as f:
        env_cfg = json.load(f)["env"]
    os.makedirs(a.out_dir, exist_ok=True)
    ckpt, done = unseen_train.latest_checkpoint(a.out_dir)

    coef, power = a.coef, a.power
    settings = {"init": a.init, "coef": coef, "power": power, "steps": a.steps, "num_envs": a.num_envs, "seed": a.seed,
                "sight": a.sight}
    train_json = os.path.join(a.out_dir, "train.json")
    if ckpt is not None:
        # Dec 18 audit: picking a run up with other settings would quietly mix two experiments.
        try:
            with open(train_json) as f:
                before = json.load(f)
        except (OSError, ValueError):
            raise SystemExit(f"[evade] {a.out_dir} has checkpoints but no readable train.json; not picking up")
        # Only what defines the experiment is compared. --steps may be raised to train longer, and
        # --init is a path, which is spelled differently on Modal (/vol/...) and on the homelab.
        old = {"seed": 0, "sight": "exact"}  # what a train.json from before these options meant
        diff = {k: (before.get(k, old.get(k)), settings[k]) for k in ("coef", "power", "num_envs", "seed", "sight")
                if before.get(k, old.get(k)) != settings[k]}
        if diff:
            raise SystemExit(f"[evade] settings differ from the run in {a.out_dir} (saved, asked): {diff}; not picking up")
        for k in ("init", "steps"):
            if before.get(k) != settings[k]:
                print(f"[evade] note: --{k} was {before.get(k)!r} at the last start and is {settings[k]!r} now", flush=True)
    # Seed 0 keeps the env seeds of the runs before the audit. Other seeds get their own block.
    base = unseen_train.TRAIN_SEED + 500_000 + a.seed * 10_000
    seed = base if ckpt is None else base + 1_000 + done // 1000
    import torch

    torch.manual_seed(a.seed * 1_000_003 + done)
    np.random.seed((a.seed * 1_000_003 + done) % (2**32))
    vec_env = make_vec_env(lambda: make_env(env_cfg, coef, power, a.sight), n_envs=a.num_envs, seed=seed,
                           vec_env_cls=SubprocVecEnv)
    if ckpt is None:
        print(f"[evade] starting from {a.init}, coef {coef}, power {power}, {a.steps} steps, env seed {seed}", flush=True)
        model = ItemFarmPPO.load(a.init, env=vec_env, device="cpu")
        remaining = a.steps
    else:
        print(f"[evade] picking up from {ckpt} at {done} steps, env seed {seed}", flush=True)
        model = ItemFarmPPO.load(ckpt, env=vec_env, device="cpu")
        remaining = a.steps - done
    model.tensorboard_log = None
    model.verbose = 0
    with open(train_json, "w") as f:
        json.dump({**settings, "env_seed_first_start": base,
                   "lr": str(model.learning_rate), "n_steps": model.n_steps, "batch_size": model.batch_size,
                   "n_epochs": model.n_epochs, "ent_coef": model.ent_coef, "gamma": model.gamma}, f, indent=1)

    log_path = os.path.join(a.out_dir, "train_log.json")
    rows = []
    if ckpt is not None and os.path.exists(log_path):
        try:
            with open(log_path) as f:
                rows = [r for r in json.load(f) if r["steps"] <= done]
        except Exception:
            rows = []

    class Watch(BaseCallback):
        """Every 200 finished games: mean length, true reward and score, to the log and a file."""

        def __init__(self):
            super().__init__()
            self.buf, self.t0 = [], time.time()

        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                if "leak_sum" in info:
                    self.buf.append((info["total_step"], info["total_reward"], info["leak_sum"]))
            if len(self.buf) >= 200:
                b = np.array(self.buf, dtype=float)
                self.buf = []
                row = {"steps": int(self.num_timesteps), "games": len(b), "length": round(float(b[:, 0].mean()), 2),
                       "reward": round(float(b[:, 1].mean()), 4), "leak": round(float(b[:, 2].mean()), 4),
                       "leak_se": round(float(b[:, 2].std() / np.sqrt(len(b))), 4)}
                rows.append(row)
                if len(rows) % 10 == 1:
                    fps = (self.num_timesteps - (done if ckpt else 0)) / max(time.time() - self.t0, 1e-9)
                    print(f"[evade] {row['steps']} steps: length {row['length']}, reward {row['reward']}, "
                          f"score {row['leak']} (+-{row['leak_se']}), {fps:.0f} steps/s", flush=True)
                    tmp = log_path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(rows, f)
                    os.replace(tmp, log_path)
            return True

    if remaining > 0:
        model.learn(
            total_timesteps=remaining,
            # just past a rollout's end, so a pick-up loses a few steps per env and not a whole rollout
            callback=CallbackList([CheckpointCallback(
                save_freq=max(1, a.save_every // a.num_envs // model.n_steps) * model.n_steps + 1, save_path=a.out_dir), Watch()]),
            reset_num_timesteps=ckpt is None,
        )
        model.save(os.path.join(a.out_dir, f"rl_model_{model.num_timesteps}_steps"))
    vec_env.close()
    with open(log_path + ".tmp", "w") as f:
        json.dump(rows, f)
    os.replace(log_path + ".tmp", log_path)
    last, steps = unseen_train.latest_checkpoint(a.out_dir)
    tmp = final + ".tmp"
    shutil.copyfile(last, tmp)
    os.replace(tmp, final)
    print(f"[evade] finished at {steps} steps, saved {final}", flush=True)
    print("[evade] all steps finished", flush=True)


if __name__ == "__main__":
    main()
