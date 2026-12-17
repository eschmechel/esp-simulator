"""Adversarial training that saves along the way and goes on from its last save.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

`train_adversarial_agent.py` runs unchanged. The only thing that differs from one long call
is `--checkpoint_freq`: with a value of `m * n_steps + 1` the script saves after every `m`
updates, and its last save holds the weights after exactly the planned number of updates.
A run that is never cut off therefore trains exactly like one long call with the same seed.

When a run is cut off (a rented machine is taken back, a spending pause), the next call
finds the newest whole save, keeps a copy, and starts the script again from it for the
updates that are left. Two things differ from an uncut run in that case, and both are
written into the record: the games in play at the cut are dropped and new ones start, with
a new seed, and a detector that is being trained (the joint baseline) starts again with a
fresh optimizer state. The policy's optimizer state is in the save and is kept.

State lives in `<train_dir>/train_progress.json`.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import sys
import time
import zipfile

sys.path.insert(0, os.environ.get("SELFPLAY_REPO", "/app"))

from selfplay import common as C  # noqa: E402

RESUME_SEED = 100_003
STATE = "train_progress.json"


def mark(text: str) -> None:
    # The supervisor reads these lines as progress.
    print(f"[chain] finished: {text}", flush=True)


def _save(path: str, st: dict) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(st, f, indent=1)
    os.replace(path + ".tmp", path)


def _copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def zip_ok(path: str) -> bool:
    """True for a whole zip. SB3 saves and torch.save files are both zips."""
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def pick_save_iters(iters: int, want: int = 35) -> int:
    """How many updates between saves: the largest divisor of `iters` up to `want`.

    It has to divide `iters`, or the last save would not land on the last update. When the
    only divisors are tiny the run keeps one save at the end, like one long call.
    """
    env = os.environ.get("SELFPLAY_SAVE_ITERS")
    if env:
        m = int(env)
        if m < 1 or iters % m:
            raise SystemExit(f"SELFPLAY_SAVE_ITERS={m} does not divide {iters} updates")
        return m
    best = max(d for d in range(1, min(want, iters) + 1) if iters % d == 0)
    return best if best >= 5 else iters


def has_progress(train_dir: str) -> bool:
    return os.path.exists(os.path.join(train_dir, STATE))


def _harvest(st: dict, seg: dict, train_dir: str, n_steps: int, envs: int, with_cls: bool) -> int:
    """Fold a segment's newest whole save into the state. Returns the updates gained."""
    m = st["m"]
    unit = (m * n_steps + 1) * envs  # the script's step counter at its j-th save is j * unit
    left = st["iters"] - seg["from_iter"]
    found = []
    for z in glob.glob(os.path.join(seg["dir"], "**", "rl_model_*_steps.zip"), recursive=True):
        steps = int(re.search(r"rl_model_(\d+)_steps", z).group(1))
        if steps % unit == 0 and 0 < (steps // unit) * m <= left:
            found.append((steps // unit, z, os.path.join(os.path.dirname(z), f"classifier_{steps}_steps.pt")))
    for j, z, cls in sorted(found, reverse=True):
        if zip_ok(z) and (not with_cls or zip_ok(cls)):
            done = seg["from_iter"] + j * m
            keep_c = os.path.join(train_dir, "keep", f"c_{done}.zip")
            _copy(z, keep_c)
            st["c"] = keep_c
            if with_cls:
                keep_d = os.path.join(train_dir, "keep", f"cls_{done}.pt")
                _copy(cls, keep_d)
                st["cls"] = keep_d
            st["done"] = done
            seg["saved_at"] = os.path.getmtime(z)
            return j * m
    return 0


def train(base_cmd: list[str], train_dir: str, log_name: str, iters: int, n_steps: int, envs: int, seed: int,
          start_c: str, start_cls: str, with_cls: bool, log_path: str, label: str) -> dict:
    """Run `iters` updates of adversarial training, going on from a save if there is one.

    `base_cmd` is the script call without --seed, --checkpoint, --checkpoint_classifier,
    --adv_num_timesteps, --checkpoint_freq, --log_dir and --log_name. Returns the state:
    `c` is the final policy file, `cls` the final detector file when `with_cls`.
    """
    per_iter = n_steps * envs
    sp = os.path.join(train_dir, STATE)
    os.makedirs(train_dir, exist_ok=True)
    if os.path.exists(sp):
        with open(sp) as f:
            st = json.load(f)
        if (st["iters"], st["start_c"], st["start_cls"], st["seed"]) != (iters, start_c, start_cls, seed):
            raise SystemExit(f"{train_dir} was started with other settings; move it aside and rerun")
        seg = st["segments"][-1] if st["segments"] else None
        if seg and seg.get("open"):
            gained = _harvest(st, seg, train_dir, n_steps, envs, with_cls)
            seg.update(open=False, cut=True, gained=gained)
            if gained:
                st["seconds"] = round(st["seconds"] + max(0.0, seg["saved_at"] - seg["t0"]), 1)
            _save(sp, st)
            print(f"[chain] {label}: was cut off, {st['done']} of {iters} updates are saved, going on from there", flush=True)
            if gained:
                mark(f"{label} up to update {st['done']} of {iters}")
    else:
        m = pick_save_iters(iters)
        if iters // m > n_steps:
            # The j-th save is taken j steps into a rollout, so there can be at most n_steps of them.
            m = iters
        st = {"iters": iters, "m": m, "seed": seed, "done": 0, "start_c": start_c,
              "start_cls": start_cls, "c": start_c, "cls": start_cls, "segments": [], "seconds": 0.0}
        _save(sp, st)

    while st["done"] < iters:
        left = iters - st["done"]
        seg = {"dir": os.path.join(train_dir, f"seg_{len(st['segments'])}"), "from_iter": st["done"],
               "seed": seed if st["done"] == 0 else seed + RESUME_SEED + st["done"], "open": True, "t0": time.time()}
        st["segments"].append(seg)
        _save(sp, st)
        cmd = base_cmd + [
            "--seed", str(seg["seed"]),
            "--checkpoint", st["c"],
            "--checkpoint_classifier", st["cls"],
            # One extra rollout, so the last save (taken at the start of a rollout) comes after the last update.
            "--adv_num_timesteps", str((left + 1) * per_iter),
            "--checkpoint_freq", str(st["m"] * n_steps + 1),
            "--log_dir", seg["dir"],
            "--log_name", log_name,
        ]
        secs = C.run(cmd, log_path)
        gained = _harvest(st, seg, train_dir, n_steps, envs, with_cls)
        if gained != left:
            raise RuntimeError(f"{label}: the script ended but its newest save is at update {st['done']} of {iters}")
        seg.update(open=False, cut=False, gained=gained)
        st["seconds"] = round(st["seconds"] + secs, 1)
        _save(sp, st)
    return st


def cuts(st: dict) -> list[int]:
    """The update counts this run was picked up from after a cut. Empty for an uncut run."""
    return [s["from_iter"] + s.get("gained", 0) for s in st["segments"] if s.get("cut")]


def first_last(st: dict, tag: str):
    """First and last logged value of a tensorboard tag over the segments that count."""
    segs = [s for s in st["segments"] if s.get("gained")]
    if not segs:
        return None, None
    a, b = C.tb_scalars(segs[0]["dir"], tag), C.tb_scalars(segs[-1]["dir"], tag)
    return (a[0][1] if a else None), (b[-1][1] if b else None)


def clean(st: dict, train_dir: str) -> None:
    """Remove the saves that are no longer needed. The final files in keep/ stay."""
    final = {st["c"], st["cls"]}
    paths = glob.glob(os.path.join(train_dir, "seg_*", "**", "*_steps.*"), recursive=True)
    paths += glob.glob(os.path.join(train_dir, "keep", "*"))
    for p in paths:
        if p not in final and os.path.isfile(p):
            os.remove(p)
