"""Shared helpers for the self-play scripts: the league manifest, subprocess calls,
seed ranges, TensorBoard parsing and detector metrics.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO_ROOT, "scripts", "grid_world")

# Env flags shared by every upstream script. Stored once in league.json so every
# subprocess sees the same game.
ENV_KEYS = ["grid_size", "max_steps", "agent_view_size", "num_items", "num_walls", "num_lavas"]
ENV_DEFAULTS = {
    "grid_size": 11,
    "max_steps": -1,
    "agent_view_size": 3,
    "num_items": 5,
    "num_walls": 10,
    "num_lavas": 10,
}

# Fixed splits from Part A. Round data never touches these.
HONEST_TRAIN = (0, 9999)
HONEST_VAL = (10000, 11999)
TEST = (12000, 13999)


# ---------------------------------------------------------------- league


def league_path(run_dir: str) -> str:
    return os.path.join(run_dir, "league.json")


def load_league(run_dir: str) -> dict[str, Any]:
    with open(league_path(run_dir)) as f:
        return json.load(f)


def save_league(run_dir: str, league: dict[str, Any]) -> None:
    tmp = league_path(run_dir) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(league, f, indent=2)
    os.replace(tmp, league_path(run_dir))


def env_flags(env: dict[str, Any]) -> list[str]:
    flags = []
    for k in ENV_KEYS:
        flags += [f"--{k}", str(env.get(k, ENV_DEFAULTS[k]))]
    return flags


def add_env_args(parser) -> None:
    for k in ENV_KEYS:
        parser.add_argument(f"--{k}", type=int, default=ENV_DEFAULTS[k])


def env_from_args(args) -> dict[str, int]:
    return {k: getattr(args, k) for k in ENV_KEYS}


# ---------------------------------------------------------------- seeds


def ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def claim_seeds(league: dict[str, Any], name: str, start: int, count: int) -> tuple[int, int]:
    """Reserve an env seed range and assert it overlaps nothing claimed before."""
    rng = (start, start + count - 1)
    for other_name, other in league.setdefault("seed_ranges", {}).items():
        if ranges_overlap(rng, tuple(other)):
            raise RuntimeError(f"seed range {name} {rng} overlaps {other_name} {other}")
    league["seed_ranges"][name] = list(rng)
    return rng


def seed_str(rng) -> str:
    return f"{rng[0]}-{rng[1]}"


# ---------------------------------------------------------------- subprocess


def run(cmd: list[str], log_path: str, cwd: str = REPO_ROOT) -> float:
    """Run a command, tee nothing, append to a log file. Raises on failure."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    start = time.time()
    with open(log_path, "a") as log:
        log.write(f"\n$ {shlex.join(cmd)}\n")
        log.flush()
        print(f"[selfplay] {shlex.join(cmd[1:3])} ... (log: {log_path})", flush=True)
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}), see {log_path}")
    return elapsed


def script(name: str) -> str:
    return os.path.join(SCRIPTS, name)


def python() -> str:
    return os.environ.get("SELFPLAY_PYTHON", sys.executable)


KIND_FLAGS = {"honest": [], "pure": ["--cheater"], "mixed": ["--mixed"], "optimal": ["--optimal", "--cheater"]}


def gen_data(
    kind: str,
    checkpoint: str,
    rng: tuple[int, int],
    out_path: str,
    env: dict[str, Any],
    log_path: str,
    parallel: int = 1,
    accelerator: str = "cpu",
) -> str:
    """Play one game per env seed in rng with a policy and save the detector input.

    Splits the seed range over `parallel` gendata_classifier.py processes and
    concatenates the results in seed order, so the output matches a single run.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lo, hi = rng
    n = hi - lo + 1
    parallel = max(1, min(parallel, n))
    bounds = np.linspace(lo, hi + 1, parallel + 1).astype(int)
    parts, procs = [], []
    base_cmd = [python(), script("gendata_classifier.py"), "--accelerator", accelerator] + KIND_FLAGS[kind]
    if kind != "optimal":
        base_cmd += ["--checkpoint", checkpoint]
    base_cmd += env_flags(env)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as log:
        for i in range(parallel):
            a, b = int(bounds[i]), int(bounds[i + 1]) - 1
            part = out_path.replace(".npy", f".part{i}.npy") if parallel > 1 else out_path
            parts.append(part)
            cmd = base_cmd + ["--seed_envs", f"{a}-{b}", "--output_path", part]
            log.write(f"\n$ {shlex.join(cmd)}\n")
            log.flush()
            procs.append(subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT))
        print(f"[selfplay] gendata {kind} {seed_str(rng)} x{parallel} -> {out_path}", flush=True)
        codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"gendata failed ({codes}), see {log_path}")
    if parallel > 1:
        for suffix in ["", "_traj_len", "_total_rew"]:
            arrs = [np.load(p.replace(".npy", f"{suffix}.npy")) for p in parts]
            np.save(out_path.replace(".npy", f"{suffix}.npy"), np.concatenate(arrs))
            for p in parts:
                os.remove(p.replace(".npy", f"{suffix}.npy"))
    return out_path


def subsample_concat(sources: list[tuple[str, int]], out_path: str, seed: int) -> str:
    """Write a .npy made of n random rows from each (path, n) source, plus its side files."""
    rs = np.random.default_rng(seed)
    cols = {"": [], "_traj_len": [], "_total_rew": []}
    for path, n in sources:
        if n <= 0:
            continue
        x = np.load(path)
        idx = rs.choice(len(x), size=min(n, len(x)), replace=False)
        cols[""].append(x[idx])
        for suffix in ["_traj_len", "_total_rew"]:
            side = path.replace(".npy", f"{suffix}.npy")
            if os.path.exists(side):
                cols[suffix].append(np.load(side)[idx])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, np.concatenate(cols[""]))
    for suffix in ["_traj_len", "_total_rew"]:
        if cols[suffix] and len(cols[suffix]) == len(cols[""]):
            np.save(out_path.replace(".npy", f"{suffix}.npy"), np.concatenate(cols[suffix]))
    return out_path


# ---------------------------------------------------------------- tensorboard


def tb_scalars(log_dir: str, tag: str) -> list[tuple[int, float]]:
    """All (step, value) pairs for a tag across every event file under log_dir."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out = []
    for ev in sorted(glob.glob(os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True)):
        acc = EventAccumulator(ev, size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags().get("scalars", []):
            out += [(e.step, e.value) for e in acc.Scalars(tag)]
    return sorted(out)


def latest_sb3_checkpoint(log_dir: str) -> str:
    paths = glob.glob(os.path.join(log_dir, "**", "rl_model_*_steps.zip"), recursive=True)
    if not paths:
        raise FileNotFoundError(f"no rl_model_*_steps.zip under {log_dir}")
    return max(paths, key=lambda p: int(re.search(r"rl_model_(\d+)_steps", p).group(1)))


def train_detector(
    data: dict[str, str],
    out_ckpt: str,
    work_dir: str,
    env: dict[str, Any],
    max_epochs: int,
    init_ckpt: str = "",
    accelerator: str = "cpu",
    seed: int = 0,
    cls_type: str = "trajectory",
    num_workers: int = 0,
) -> dict[str, Any]:
    """Train a detector with train_classifier.py and keep the lowest-val-loss epoch.

    data has keys normal_train, normal_val, esp_train, esp_val. With init_ckpt the
    weights are loaded and training starts at epoch 0 (no --resume_train), which is
    the warm start the outline asks for.
    """
    import shutil

    cmd = [
        python(), script("train_classifier.py"),
        "--accelerator", accelerator,
        "--seed", str(seed),
        "--cls_type", cls_type,
        "--max_epochs", str(max_epochs),
        "--num_workers", str(num_workers),
        "--log_dir", work_dir,
        "--dataset_normal_train", data["normal_train"],
        "--dataset_normal_val", data["normal_val"],
        "--dataset_esp_train", data["esp_train"],
        "--dataset_esp_val", data["esp_val"],
    ] + env_flags(env)
    if init_ckpt:
        cmd += ["--checkpoint", init_ckpt]
    # Each call gets a fresh work_dir, so there is exactly one lightning_logs/version_0.
    elapsed = run(cmd, os.path.join(work_dir, "train.log"))
    version_dir = sorted(glob.glob(os.path.join(work_dir, "lightning_logs", "version_*")))[-1]
    val = [v for _, v in tb_scalars(version_dir, "val/loss")]
    if not val:
        raise RuntimeError(f"no val/loss logged under {version_dir}")
    best_epoch = int(np.argmin(val))
    ckpts = glob.glob(os.path.join(version_dir, "checkpoints", f"epoch={best_epoch}-step=*.ckpt"))
    if len(ckpts) != 1:
        raise RuntimeError(f"expected one checkpoint for epoch {best_epoch}, found {ckpts}")
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    shutil.copy(ckpts[0], out_ckpt)
    # Keep disk use flat: only the chosen epoch survives.
    shutil.rmtree(os.path.join(version_dir, "checkpoints"), ignore_errors=True)
    return {
        "best_epoch": best_epoch,
        "best_val_loss": float(val[best_epoch]),
        "val_loss_by_epoch": [float(v) for v in val],
        "epochs_run": len(val),
        "seconds": round(elapsed, 1),
    }


# ---------------------------------------------------------------- detector metrics


def load_detector(path: str, env: dict[str, Any], cls_type: str = "trajectory", features_dim: int = 64):
    import torch

    from esp_simulator.models.item_farm import (
        ItemFarmAntiCheater,
        ItemFarmRewardAntiCheater,
        ItemFarmTrajectoryLengthAntiCheater,
    )

    grid = env.get("grid_size", ENV_DEFAULTS["grid_size"])
    if cls_type == "trajectory":
        model = ItemFarmAntiCheater(grid_size=grid, features_dim=features_dim)
    elif cls_type == "length":
        model = ItemFarmTrajectoryLengthAntiCheater(grid_size=grid)
    else:
        model = ItemFarmRewardAntiCheater(grid_size=grid)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    model.load_state_dict(ckpt)
    model.eval()
    return model


def detector_scores(model, data_path: str, batch: int = 512) -> np.ndarray:
    """Logits of the detector on every game in a .npy data file."""
    import torch

    data = np.load(data_path).astype(np.float32)
    outs = []
    with torch.no_grad():
        for i in range(0, len(data), batch):
            outs.append(model(torch.from_numpy(data[i : i + batch])).reshape(-1).numpy())
    return np.concatenate(outs) if outs else np.zeros(0)


def binary_metrics(score_cheater: np.ndarray, score_honest: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y = np.concatenate([np.ones_like(score_cheater), np.zeros_like(score_honest)])
    s = np.concatenate([score_cheater, score_honest])
    fpr, tpr, _ = roc_curve(y, s)
    # FPR on honest games at the first threshold that catches 90% of cheaters.
    idx = int(np.searchsorted(tpr, 0.9, side="left"))
    fpr90 = float(fpr[min(idx, len(fpr) - 1)])
    return {
        "ap": float(average_precision_score(y, s)),
        "auroc": float(roc_auc_score(y, s)),
        "fpr_at_tpr90": fpr90,
    }


def game_stats(data_path: str) -> dict[str, float]:
    rew = np.load(data_path.replace(".npy", "_total_rew.npy"))
    length = np.load(data_path.replace(".npy", "_traj_len.npy"))
    return {
        "reward_mean": float(rew.mean()),
        "length_mean": float(length.mean()),
        "n_games": int(len(rew)),
    }
