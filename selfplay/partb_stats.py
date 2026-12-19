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

3. write_run_config: a small json in <output folder>/run_config/ for every start, saying what
   code, settings, seeds and library versions produced the output.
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
def group_means(x: np.ndarray, n: int, rng: np.random.Generator, min_groups: int = 200,
                max_groups: int | None = 20000) -> tuple[np.ndarray, bool]:
    """Mean score over groups of n games ("one player's n games").

    Without repeats when the games allow at least `min_groups` groups: shuffle, cut into
    len(x)//n groups. Otherwise falls back to 4,000 groups drawn with repeats and says so in the
    second return value. Groups drawn with repeats overlap, so nothing estimated from them is
    independent: callers must not report intervals or "resolved" cutoffs from them.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    k = x.size // n
    if k >= min_groups:
        if max_groups is not None:
            k = min(k, max_groups)
        idx = rng.permutation(x.size)[: k * n].reshape(k, n)
        return x[idx].mean(1), False
    return x[rng.integers(0, x.size, (4000, n))].mean(1), True


def calibration_groups(honest_cal: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, bool]:
    """The calibration groups for n games per player. One fixed grouping per (games, n, seed), so
    every table that quotes a cutoff for this n uses the same cutoff. All games are used."""
    return group_means(honest_cal, n, np.random.default_rng([seed, n, 1]), min_groups=200, max_groups=None)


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
    groups of n once (calibration: at least 200 groups, all games used; test and cheater: at least
    30). The interval is the 2.5 to 97.5 percentile over `reps` resamples of those groups, cutoff
    refit each time.

    Where a set is too small for groups without repeats, groups are drawn with repeats, and then:
    the cutoff is never marked resolved, and no interval is given, because overlapping groups
    make both look far more certain than they are (checked on simulated scores: such an interval
    covered the truth 41% of the time). Treat those cells as rough.
    """
    rng = np.random.default_rng([seed, n, 2])
    gc, rep_c = calibration_groups(np.asarray(honest_cal, dtype=np.float64), n, seed)
    gt, rep_t = group_means(np.asarray(honest_test, dtype=np.float64), n, rng, min_groups=30)
    gx, rep_x = group_means(np.asarray(cheat, dtype=np.float64), n, rng, min_groups=30)
    cut = cutoff_at(gc, fpr)
    fp, tp = float((gt > cut).mean()), float((gx > cut).mean())
    repeats = bool(rep_c or rep_t or rep_x)
    ci = fci = None
    if not repeats:
        rank = min(int(np.ceil((1.0 - fpr) * (gc.size + 1))), gc.size) - 1
        boots = np.empty((reps, 2))
        for i in range(reps):
            c = np.partition(gc[rng.integers(0, gc.size, gc.size)], rank)[rank]
            boots[i, 0] = (gt[rng.integers(0, gt.size, gt.size)] > c).mean()
            boots[i, 1] = (gx[rng.integers(0, gx.size, gx.size)] > c).mean()
        lo, hi = np.percentile(boots[:, 1], [2.5, 97.5])
        flo, fhi = np.percentile(boots[:, 0], [2.5, 97.5])
        ci, fci = [round(float(lo), 4), round(float(hi), 4)], [round(float(flo), 5), round(float(fhi), 5)]
    return {
        "n_games": n,
        "target_fpr": fpr,
        "cutoff": cut,
        "false_flags_on_test": round(fp, 5),
        "false_flags_interval": fci,
        "caught": round(tp, 4),
        "caught_interval": ci,
        "calibration_groups": int(gc.size),
        "test_groups": int(gt.size),
        "cheater_groups": int(gx.size),
        # Resolved = no set was drawn with repeats, and the cutoff's rank leaves about 10 calibration
        # groups at or above it.
        "cutoff_resolved": bool(not repeats and fpr * (gc.size + 1) >= 10),
        "groups_drawn_with_repeats": repeats,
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
    """Write one record of this start into out_dir/run_config/: what ran, with which settings, on what.

    One file per start (UTC time and process id in the name), so a run that was stopped and picked
    up again shows every segment, parts that share a folder cannot overwrite each other, and a
    machine with an out-of-date view of shared storage cannot drop earlier records. `script` is
    the path of the calling file (pass __file__); its hash and the hashes of the other Part B
    files beside it are stored, because on Modal the code runs from loose copies, not a clone.
    """
    here = os.path.dirname(os.path.abspath(script))
    repo = os.environ.get("SELFPLAY_REPO", os.path.dirname(here))
    torch = sys.modules.get("torch")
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
        # which torch build, without touching the GPU (the trainers log the device they use)
        "torch_build": {"cuda": getattr(torch.version, "cuda", None), "hip": getattr(torch.version, "hip", None)} if torch is not None else None,
        "host": platform.node(),
        "env": {k: os.environ[k] for k in sorted(os.environ) if k.endswith("_LIB") or k in ("SELFPLAY_REPO", "FIX_DET_THREADS", "FIX_VAL_SELECT", "OMP_NUM_THREADS")},
    }
    if extra:
        rec["extra"] = extra
    folder = os.path.join(out_dir, "run_config")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.path.basename(script)[:-3]}_"
                                f"{platform.node()}_{os.getpid()}_{os.urandom(3).hex()}.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, path)
    return path
