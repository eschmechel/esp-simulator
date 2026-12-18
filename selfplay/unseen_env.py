"""Environments for the unseen-cheat test: partial ESP and the plain ones.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The honest agent sees a 3x3 patch in front of it and remembers what it has seen. The ESP
cheater sees the whole board from the first step. `PartialEspEnv` sits between the two: on
top of the honest view, every cell within `esp_radius` of the agent is revealed, through
walls, and stays remembered. Radius 2 is a 5x5 window, radius 3 is 7x7.

No detector in any run has trained on games from this environment.
"""

from __future__ import annotations

import os
import sys

REPO = os.environ.get("SELFPLAY_REPO", "/app")
sys.path.insert(0, REPO)

from esp_simulator.environments.item_farm import BaseItemFarmEnv  # noqa: E402
from esp_simulator.environments.wrapper import (  # noqa: E402
    ImgScaleWrapper,
    ObsSelectionWrapper,
    VisualizeFinalStatusWrapper,
)

KEYS = ["image", "direction", "item", "time"]


class PartialEspEnv(BaseItemFarmEnv):
    """Honest sight plus a see-through window of `esp_radius` cells around the agent."""

    def __init__(self, *args, esp_radius: int = 2, **kwargs):
        self.esp_radius = int(esp_radius)
        super().__init__(*args, **kwargs)

    def _update_highlight_mask(self) -> None:
        super()._update_highlight_mask()
        x, y = int(self.agent_pos[0]), int(self.agent_pos[1])
        r = self.esp_radius
        self.highlight_mask[max(0, x - r): x + r + 1, max(0, y - r): y + r + 1] = True


def _base_kwargs(env: dict) -> dict:
    return dict(
        grid_size=env["grid_size"],
        agent_start_pos=None,
        agent_start_dir=None,
        max_steps=env["max_steps"],
        agent_view_size=env["agent_view_size"],
        num_items=env["num_items"],
        num_walls=env["num_walls"],
        num_lavas=env["num_lavas"],
        render_mode="rgb_array",
    )


def _wrap(base, keys: list[str]):
    return VisualizeFinalStatusWrapper(ObsSelectionWrapper(ImgScaleWrapper(base), keys))


def make_partial(env: dict, radius: int):
    """Partial ESP. Observation keys are the same as the honest and cheater agents use."""
    return _wrap(PartialEspEnv(esp_radius=radius, is_cheater=False, is_mixed=False, **_base_kwargs(env)), KEYS)


def make_plain(env: dict, kind: str):
    """The repo's own environment, built as scripts/grid_world/utils/environments.py does.

    kind: honest, cheater, or mixed (honest `image` plus the full-sight `image_cheater`).
    """
    base = BaseItemFarmEnv(is_cheater=kind == "cheater", is_mixed=kind == "mixed", **_base_kwargs(env))
    return _wrap(base, KEYS + (["image_cheater"] if kind == "mixed" else []))
