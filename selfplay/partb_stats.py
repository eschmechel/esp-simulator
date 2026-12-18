"""Shared scoring and record-keeping helpers for the Part B scripts. numpy only.

Added after the Dec 18 audit. Three things live here so every script does them the same way:

1. average_precision: AP that is correct when scores tie. The older per-script `fast_ap` sorted
   with the cheaters listed first, so a tied block counted as "all cheaters, then all honest" and
   AP came out too high for scores with many ties (tree outputs, counts, clipped probabilities).
   This version treats a tied block as one threshold, the same definition scikit-learn uses.

2. catch_at_fpr: "share of cheaters caught at a fixed false-flag rate" with the cutoff set on one
   set of honest games (calibration) and the false-flag rate measured on a different set (test).
   Groups of n games are formed without repeats whenever there are enough games, and the result
   carries an interval from resampling games.

3. write_run_config: a small json beside every output saying what code, settings, seeds and
   library versions produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np


# ---------------------------------------------------------------------------------------------
# AP
# ---------------------------------------------------------------------------------------------
def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision, cheater = 1. Tied scores share one threshold (scikit-learn's definition)."""
    y = np.asarray(y).astype(np.float64).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    if y.size == 0 or y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), ss.size - 1]  # last index of each tied block
    tps = np.cumsum(yy)[last]
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the ROC curve from the rank sum; ties count half."""
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    both = np.concatenate([pos, neg])
    order = np.argsort(both, kind="stable")
    ranks = np.empty(both.size, dtype=np.float64)
    sb = both[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sb) != 0) + 1]
    ends = np.r_[starts[1:], sb.size]
    for a, b in zip(starts, ends):
        ranks[order[a:b]] = (a + b + 1) / 2.0  # average 1-based rank of the tied block
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


# ---------------------------------------------------------------------------------------------
# groups of n games and catch rate at a fixed false-flag rate
# ---------------------------------------------------------------------------------------------
def group_means(x: np.ndarray, n: int, rng: np.random.Generator, max_groups: int = 20000) -> tuple[np.ndarray, bool]:
    """Mean score over groups of n games ("one player's n games").

    Without repeats when the games allow at least 200 groups: shuffle, cut into len(x)//n groups.
    Otherwise falls back to drawing with repeats and says so in the second return value.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    k = x.size // n
    if k >= 200:
        k = min(k, max_groups)
        idx = rng.permutation(x.size)[: k * n].reshape(k, n)
        return x[idx].mean(1), False
    return x[rng.integers(0, x.size, (min(max_groups, 4000), n))].mean(1), True


def cutoff_at(h_groups: np.ndarray, fpr: float) -> float:
    """Cutoff from calibration groups so that a new honest group is flagged (score > cutoff) with
    probability at most `fpr`: the ceil((1 - fpr) * (N + 1))-th smallest calibration score. With too
    few groups for the rate asked, this is the largest calibration score."""
    h = np.sort(np.asarray(h_groups, dtype=np.float64))
    rank = int(np.ceil((1.0 - fpr) * (h.size + 1)))
    return float(h[min(rank, h.size) - 1])


def catch_at_fpr(
    honest_cal: np.ndarray,
    honest_test: np.ndarray,
    cheat: np.ndarray,
    n: int,
    fpr: float,
    seed: int = 0,
    reps: int = 200,
) -> dict:
    """Catch rate for players judged on the mean of n games, at a target false-flag rate.

    honest_cal sets the cutoff, honest_test measures the false-flag rate actually obtained, cheat
    gives the catch rate. The three arrays must come from different games. Each set is cut into
    groups of n once; the interval is the 2.5 to 97.5 percentile over `reps` resamples of those
    groups (all three sets, cutoff refit each time). Where a set was too small for groups without
    repeats, the groups overlap and the interval is too narrow: `groups_drawn_with_repeats` says so.
    """
    rng = np.random.default_rng(seed)
    gc, rep_c = group_means(np.asarray(honest_cal, dtype=np.float64), n, rng)
    gt, rep_t = group_means(np.asarray(honest_test, dtype=np.float64), n, rng)
    gx, rep_x = group_means(np.asarray(cheat, dtype=np.float64), n, rng)
    cut = cutoff_at(gc, fpr)
    fp, tp = float((gt > cut).mean()), float((gx > cut).mean())
    rank = min(int(np.ceil((1.0 - fpr) * (gc.size + 1))), gc.size) - 1
    boots = np.empty((reps, 2))
    for i in range(reps):
        c = np.partition(gc[rng.integers(0, gc.size, gc.size)], rank)[rank]
        boots[i, 0] = (gt[rng.integers(0, gt.size, gt.size)] > c).mean()
        boots[i, 1] = (gx[rng.integers(0, gx.size, gx.size)] > c).mean()
    lo, hi = np.percentile(boots[:, 1], [2.5, 97.5])
    flo, fhi = np.percentile(boots[:, 0], [2.5, 97.5])
    return {
        "n_games": n,
        "target_fpr": fpr,
        "cutoff": cut,
        "false_flags_on_test": round(fp, 5),
        "false_flags_interval": [round(float(flo), 5), round(float(fhi), 5)],
        "caught": round(tp, 4),
        "caught_interval": [round(float(lo), 4), round(float(hi), 4)],
        "calibration_groups": int(gc.size),
        "test_groups": int(gt.size),
        "cheater_groups": int(gx.size),
        # fewer than 10 calibration groups above the cutoff means the cutoff itself is a guess
        "cutoff_resolved": bool(fpr * (gc.size + 1) >= 10),
        "groups_drawn_with_repeats": bool(rep_c or rep_t or rep_x),
    }


# ---------------------------------------------------------------------------------------------
# reading a Modal run on another machine
# ---------------------------------------------------------------------------------------------
def remap_league(league, vol_root: str):
    """Rewrite every '/vol/...' path inside a league.json (any depth) to live under vol_root."""
    if not vol_root:
        return league

    def walk(x):
        if isinstance(x, str):
            return os.path.join(vol_root, x[len("/vol/"):]) if x.startswith("/vol/") else x
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(league)


# ---------------------------------------------------------------------------------------------
# run records
# ---------------------------------------------------------------------------------------------
def _sha(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _git_sha(repo: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "torch", "stable_baselines3", "gymnasium", "minigrid", "lightning", "sklearn", "scipy"):
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = __import__(name)
            except Exception:  # noqa: BLE001 - a missing library is itself worth recording
                out[name] = None
                continue
        out[name] = getattr(mod, "__version__", "unknown")
    return out


def _cpu() -> str | None:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def write_run_config(out_dir: str, script: str, args: dict | None = None, extra: dict | None = None) -> str:
    """Append one record to out_dir/run_config.json: what ran, with which settings, on what.

    One record per start, so a run that was stopped and picked up again shows every segment.
    `script` is the path of the calling file (pass __file__); its hash and the hashes of the other
    Part B files beside it are stored, because on Modal the code runs from loose copies, not a clone.
    """
    here = os.path.dirname(os.path.abspath(script))
    repo = os.environ.get("SELFPLAY_REPO", os.path.dirname(here))
    gpu = None
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        except Exception:  # noqa: BLE001
            gpu = "unknown"
    rec = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": os.path.abspath(script),
        "script_sha256": _sha(script),
        "argv": sys.argv,
        "args": {k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)) for k, v in (args or {}).items()},
        "git_sha": _git_sha(repo),
        "code_sha256": {f: _sha(os.path.join(here, f)) for f in sorted(os.listdir(here)) if f.endswith(".py")},
        "versions": _versions(),
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu,
        "host": platform.node(),
        "env": {k: os.environ[k] for k in sorted(os.environ) if k.endswith("_LIB") or k in ("SELFPLAY_REPO", "FIX_DET_THREADS", "OMP_NUM_THREADS")},
    }
    if extra:
        rec["extra"] = extra
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "run_config.json")
    try:
        with open(path) as f:
            recs = json.load(f)
        if not isinstance(recs, list):
            recs = [recs]
    except (OSError, ValueError):
        recs = []
    recs.append(rec)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(recs, f, indent=1)
    os.replace(tmp, path)
    return path
