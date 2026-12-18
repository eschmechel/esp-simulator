"""The round's cheater training with a charge for the hidden-information measure on top.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

`scripts/grid_world/train_adversarial_agent.py` runs unchanged, with one difference: the
cheater's environment is wrapped in evade_train.LeakPenalty. So the cheater pays twice.
At a game's end the frozen detector's verdict comes off its reward (the upstream
`--adv_coef`), and at every step `--leak_coef` times that step's piece of the
hidden-information score comes off too. The honest agent's environment is left alone.

Takes every flag of the upstream script, plus:

    --leak_coef 0.2     how much of the score comes off the reward
    --leak_power 1      the score's distance weighting
    --leak_log DIR      one line per finished game: time, length, true reward, score

    python both_adv_agent.py --mixed --cls_type trajectory --adv_coef 0.3 --leak_coef 0.2 ...
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
SCRIPTS = os.path.join(REPO, "scripts", "grid_world")
for p in (os.environ.get("SWEEP_LIB", HERE), HERE, REPO, SCRIPTS):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import gymnasium as gym  # noqa: E402


class GameLog(gym.Wrapper):
    """Appends a line per finished game to a file of this process. Changes nothing else."""

    def __init__(self, env, log_dir: str):
        super().__init__(env)
        self._dir, self._f, self._n = log_dir, None, 0

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if (term or trunc) and "leak_sum" in info:
            if self._f is None:
                os.makedirs(self._dir, exist_ok=True)
                self._f = open(os.path.join(self._dir, f"games_{os.getpid()}.txt"), "a")
            self._f.write(f"{time.time():.1f} {info['total_step']} {info['total_reward']:.5f} {info['leak_sum']:.5f}\n")
            self._n += 1
            if self._n % 20 == 0:
                self._f.flush()
        return obs, reward, term, trunc, info


def _pop(flag: str, default: str | None) -> str | None:
    """Take `flag value` out of the command line, so the upstream parser never sees it."""
    if flag not in sys.argv:
        return default
    i = sys.argv.index(flag)
    value = sys.argv[i + 1]
    del sys.argv[i : i + 2]
    return value


def main() -> None:
    coef = float(_pop("--leak_coef", "0"))
    power = int(_pop("--leak_power", "1"))
    log_dir = _pop("--leak_log", None)

    import evade_train
    import train_adversarial_agent as TA

    inner = TA.make_env

    def make_env(args, *a, **kw):
        env = inner(args, *a, **kw)
        # The honest agent's games (neither flag set) feed the detector's batch and are not charged.
        if getattr(args, "mixed", False) or getattr(args, "cheater", False):
            env = evade_train.LeakPenalty(env, coef, power)
            if log_dir:
                env = GameLog(env, log_dir)
        return env

    TA.make_env = make_env
    print(f"[both] hidden-information charge {coef} (power {power}) on top of the detector's", flush=True)
    TA.main(TA.get_args())


if __name__ == "__main__":
    main()
