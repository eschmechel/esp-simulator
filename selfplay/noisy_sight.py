"""What the server believes the player could see: exact, or with the errors a real game has.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Why (Dec 19). The hidden-information measure in leak_test.leak_stat is built on the exact
honest view: which cells the player had seen by each step. A real anti-cheat server never has
that. It estimates sight lines, usually generously (a potentially-visible set that ignores some
walls or reaches further than the real view), sometimes with random misses, sometimes late.
If "a cheater that hides from the measure gives up its edge" only holds with exact sight
lines, the result says little about real games. This module supplies the server's view under
a few error models, so the same measure can be computed, and trained against, with each.

Models (name: what the server marks as seen on a step):
  exact     the true view (the game's own view_mask): the measure as before
  nowalls   the true 3x3 window ahead, ignoring walls (a sight check that skips occlusion)
  wide5     a 5x5 window ahead, ignoring walls: a generous estimate, as a PVS gives
  flip10    the server misjudges 10% of the board's cells, drawn once per game: a misjudged
            cell is never counted seen when the player sees it, or is counted seen as soon as
            it comes into the 5x5 window ahead (half of the misjudged cells each way)
  flip30    the same at 30%
  lag3      the true view of 3 steps earlier (the server hears late); nothing for the first 3

nowalls and wide5 are always a superset of the true view: they never call a seen cell unseen,
so honest players are not flagged for approaching what they saw, but a cheater can steer to
items the server wrongly thinks it saw and go unscored. That is the error a cheat can exploit.
The flip models are random per game and unknown to the player, so a cheat cannot aim at them;
they only blur the measure. (A first version drew fresh noise every step, and the cells it
added at random piled up in the running union: at 30% it marked about half again the true
seen area as seen, a random generous estimate. Drawing once per game keeps the error near p.)
lag3 under-counts sight, which makes honest players look worse; cutoffs come from honest games
scored the same way, so that shows as lost power, not as false flags.

The random models draw from their own generator, seeded per game, and never from the game's.
"""

from __future__ import annotations

import numpy as np

MODELS = ("exact", "nowalls", "wide5", "flip10", "flip30", "lag3")
DIR_TO_VEC = ((1, 0), (0, 1), (-1, 0), (0, -1))  # minigrid: right, down, left, up


def window(pos, direction: int, size: int, w: int, h: int) -> np.ndarray:
    """The size x size window ahead of the agent, as item_farm._update_highlight_mask lays it
    out (the agent sits in the middle of the back row), without any occlusion."""
    fx, fy = DIR_TO_VEC[int(direction)]
    rx, ry = -fy, fx
    out = np.zeros((w, h), dtype=bool)
    px, py = int(pos[0]), int(pos[1])
    for j in range(size):          # j = 0 is the far row, size - 1 the agent's own row
        for i in range(size):
            x = px + fx * (size - 1) - rx * (size // 2) - fx * j + rx * i
            y = py + fy * (size - 1) - ry * (size // 2) - fy * j + ry * i
            if 0 <= x < w and 0 <= y < h:
                out[x, y] = True
    return out


class ServerSight:
    """The server's per-step view for one game. Call view(u) once at reset and once after every
    step, with the unwrapped env; it returns that step's mask (not the running union)."""

    def __init__(self, model: str, seed) -> None:
        if model not in MODELS:
            raise ValueError(f"unknown sight model {model!r}; known: {MODELS}")
        self.model = model
        self.rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), 23, MODELS.index(model)])
        self.hist: list[np.ndarray] = []

    def view(self, u) -> np.ndarray:
        true = np.asarray(u.view_mask, dtype=bool)
        w, h = true.shape
        m = self.model
        if m == "exact":
            return true.copy()
        if m == "nowalls":
            return window(u.agent_pos, u.agent_dir, 3, w, h) | true
        if m == "wide5":
            return window(u.agent_pos, u.agent_dir, 5, w, h) | true
        if m in ("flip10", "flip30"):
            p = 0.1 if m == "flip10" else 0.3
            if not hasattr(self, "_miss"):
                r = self.rng.random((w, h))  # once per game
                self._miss, self._phantom = r < p / 2, (r >= p / 2) & (r < p)
            win = window(u.agent_pos, u.agent_dir, 5, w, h)
            return (true & ~self._miss) | (win & self._phantom)
        # lag3
        self.hist.append(true.copy())
        return self.hist[-4].copy() if len(self.hist) > 3 else np.zeros_like(true)
