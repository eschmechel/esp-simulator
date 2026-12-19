"""Detector training for the self-play loop, with the fix from fix_test.py.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The first loop gave each round's detector 10,000 honest games and 10,000 cheater-side games
and it memorised them within two passes. fix_test.py showed what helps: 4 times the games,
each game shown in a random one of its 8 turns and flips, a fresh start each round, more
passes, and keeping the pass with the lowest validation loss. This file is that recipe as a
function the loop can call.

It does not set thread environment variables: the loop's other steps (PPO, game
generation) inherit the environment and must keep their own thread counts.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get("SELFPLAY_REPO", "/app"))

from esp_simulator.models.item_farm import ItemFarmAntiCheater  # noqa: E402

RECIPE = {"lr": 1e-3, "weight_decay": 1e-4, "batch": 128, "turns_and_flips": True, "init": "fresh"}


def rows(path: str) -> int:
    return len(np.load(path, mmap_mode="r"))


def spread(paths: list[str], n: int) -> list[tuple[str, int]]:
    """The first n games over a list of files, in order."""
    out, left = [], n
    for p in paths:
        if left <= 0:
            break
        k = min(left, rows(p))
        out.append((p, k))
        left -= k
    return out


def take(sources: list[tuple[str, int | None]]) -> torch.Tensor:
    xs = []
    for path, n in sources:
        d = np.load(path, mmap_mode="r")
        xs.append(torch.from_numpy(np.asarray(d if n is None else d[:n]).astype(np.float32)))  # None = the whole file
    return torch.cat(xs)


def turn_flip(xb: torch.Tensor) -> torch.Tensor:
    """Each map in a random one of its 8 turns and flips."""
    t = torch.randint(0, 8, (len(xb),))
    out = torch.empty_like(xb)
    for j in range(8):
        m = t == j
        if m.any():
            r = torch.rot90(xb[m], j // 2, (2, 3))
            out[m] = torch.flip(r, (3,)) if j % 2 else r
    return out


def fit(honest: list, cheat: list, val_honest: str, val_cheat, out_path: str, grid: int,
        epochs: int, seed: int, threads: int, label: str, balance_val: bool = False) -> dict:
    """Train one detector from a fresh start and save the pass with the lowest validation loss.

    `honest` and `cheat` are lists of (file, number of games). `val_cheat` is one file, or a list
    of (file, number of games) when the validation cheaters should be a mix (Dec 18 audit: a
    detector trained on several cheaters must not pick its best pass on one of them alone). With
    `balance_val` the validation loss weights the two classes equally, so a larger cheater side
    does not tilt it; detector_step asks for that when it validates on a mix. It is off by default
    so that every other caller (sweep_test, narrow_test, diverse_group, D0, --val_select own)
    picks its best pass exactly as it did before the audit.
    The saved file is a plain {"state_dict": ...}, which train_adversarial_agent.py and
    selfplay.common both load.
    """
    torch.set_num_threads(max(1, threads))
    torch.manual_seed(seed)
    t0 = time.time()
    xh, xc = take(honest), take(cheat)
    x = torch.cat([xh, xc])
    y = torch.cat([torch.zeros(len(xh)), torch.ones(len(xc))])
    w = torch.where(y > 0, torch.tensor(len(xh) / len(xc)), torch.tensor(1.0))
    val_cheat_src = [(val_cheat, None)] if isinstance(val_cheat, str) else list(val_cheat)
    xvh, xvc = take([(val_honest, None)]), take(val_cheat_src)
    xv, yv = torch.cat([xvh, xvc]), torch.cat([torch.zeros(len(xvh)), torch.ones(len(xvc))])
    wv = torch.where(yv > 0, torch.tensor(len(xvh) / len(xvc)), torch.tensor(1.0)) if balance_val else None
    net = ItemFarmAntiCheater(grid_size=grid, features_dim=64)
    opt = torch.optim.Adam(net.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    bs, n = min(RECIPE["batch"], len(x)), len(x)
    best = (1e9, -1, None)
    tr_curve, va_curve = [], []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot, cnt = 0.0, 0
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            loss = (nn.functional.binary_cross_entropy_with_logits(net(turn_flip(x[b])), y[b], reduction="none") * w[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            cnt += len(b)
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(xv[i:i + 2048]) for i in range(0, len(xv), 2048)])
            if wv is None:  # the pre-audit expression, kept as it was
                vl = float(nn.functional.binary_cross_entropy_with_logits(logits, yv))
            else:
                vl = float((nn.functional.binary_cross_entropy_with_logits(logits, yv, reduction="none") * wv).sum() / wv.sum())
        tr_curve.append(round(tot / cnt, 4))
        va_curve.append(round(vl, 4))
        if vl < best[0]:
            best = (vl, ep, {k: v.clone() for k, v in net.state_dict().items()})
        # One line per pass: the stall guard reads the log as a sign of life.
        print(f"[fixdet] {label}: pass {ep + 1} of {epochs}, train loss {tr_curve[-1]}, val loss {va_curve[-1]}, "
              f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"state_dict": best[2]}, out_path + ".tmp")
    os.replace(out_path + ".tmp", out_path)
    return {
        "best_epoch": best[1], "best_val_loss": float(best[0]), "val_loss_by_epoch": va_curve,
        "train_loss_by_epoch": tr_curve, "epochs_run": epochs, "seconds": round(time.time() - t0, 1),
        "games_honest": len(xh), "games_cheater": len(xc), "recipe": dict(RECIPE, passes=epochs),
        "honest_files": [[p, k] for p, k in honest], "cheater_files": [[p, k] for p, k in cheat],
        "val_honest_file": val_honest, "val_cheater_files": [[p, k] for p, k in val_cheat_src],
        "val_games_honest": len(xvh), "val_games_cheater": len(xvc), "val_classes_balanced": bool(balance_val),
        "torch_seed": seed,
    }


def train_files(entry: dict) -> list[str]:
    """A league entry's training games: its first file and any extra ones."""
    return [entry["data"]["train"]] + list(entry["data"].get("train_more", []))


def detector_step(league, run_dir, k, new_data, args, log):
    """Drop-in for selfplay.round.detector_step.

    Cheater side: all of this round's new games, plus pool games in even shares from the pure
    cheater and every earlier round's cheater. Honest side: as many honest games as the
    cheater side has. Validation: the honest val games, and on the cheater side the same mix
    as training (this round's cheater val games plus pool val games in the same shares). Pass
    --val_select own to get the earlier behaviour, where only this round's cheater was used and
    the choice of best pass leaned toward it.
    """
    rdir = os.path.join(run_dir, f"round_{k}")
    pool = [c for c in league["cheaters"] if c.get("in_pool") and "train" in c["data"]]
    n_new = rows(new_data["train"])
    n_pool = int(round(n_new * args.pool_frac / (1 - args.pool_frac))) if pool and args.pool_frac < 1 else 0
    cheat = [(new_data["train"], n_new)]
    for c in pool:
        cheat += spread(train_files(c), n_pool // len(pool))
    n_cheat = sum(k_ for _, k_ in cheat)
    honest = spread(train_files(league["honest"]), n_cheat)
    out = os.path.join(rdir, "detector.ckpt")
    val_select = getattr(args, "val_select", None) or os.environ.get("FIX_VAL_SELECT", "mix")
    if val_select not in ("mix", "own"):
        raise SystemExit(f"FIX_VAL_SELECT must be mix or own, not {val_select!r}")
    val_cheat = new_data["val"]
    if val_select == "mix" and n_pool:
        pool_val = [c for c in pool if "val" in c["data"]]
        n_val_pool = int(round(rows(new_data["val"]) * args.pool_frac / (1 - args.pool_frac)))
        share = [(c["data"]["val"], min(rows(c["data"]["val"]), n_val_pool // len(pool_val))) for c in pool_val] if pool_val else []
        share = [(p, n) for p, n in share if n > 0]
        if share:
            val_cheat = [(new_data["val"], None)] + share
    mixed = not isinstance(val_cheat, str)
    info = fit(honest, cheat, league["honest"]["data"]["val"], val_cheat, out, league["env"]["grid_size"],
               args.det_max_epochs, args.seed * 1000 + k, int(os.environ.get("FIX_DET_THREADS", "8")), f"D{k}",
               balance_val=mixed)
    info["val_select"] = val_select if mixed or val_select == "own" else "own (no pool validation games, so mix fell back)"
    info["val_select_asked"] = val_select
    info["pool"] = [c["name"] for c in pool]
    info["pool_frac"] = args.pool_frac
    log(f"detector D{k}: best pass {info['best_epoch'] + 1} of {info['epochs_run']}, val loss {info['best_val_loss']:.4f}, "
        f"{info['games_honest']} honest vs {info['games_cheater']} cheater games")
    return out, info


# ---------------------------------------------------------------- per-player scores


def scores(path: str, data_path: str, grid: int) -> np.ndarray:
    net = ItemFarmAntiCheater(grid_size=grid, features_dim=64)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
    net.eval()
    x = take([(data_path, None)])
    with torch.no_grad():
        return torch.cat([net(x[i:i + 2048]).reshape(-1) for i in range(0, len(x), 2048)]).numpy()


def metrics(s_c: np.ndarray, s_h: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y = np.concatenate([np.ones(len(s_c)), np.zeros(len(s_h))])
    s = np.concatenate([s_c, s_h])
    fpr, tpr, _ = roc_curve(y, s)
    i90 = int(np.searchsorted(tpr, 0.9, side="left"))
    i01 = max(int(np.searchsorted(fpr, 0.01, side="right")) - 1, 0)
    return {
        "ap": round(float(average_precision_score(y, s)), 4),
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "fpr_at_tpr90": round(float(fpr[min(i90, len(fpr) - 1)]), 4),
        "tpr_at_fpr01": round(float(tpr[i01]), 4),
    }


def many_games(sh: np.ndarray, sc: np.ndarray, seed: int = 0) -> dict:
    """Score a player on the mean over n of their games instead of one game."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in (1, 5, 10, 20):
        a = sh[rng.integers(0, len(sh), (4000, n))].mean(1)
        b = sc[rng.integers(0, len(sc), (4000, n))].mean(1)
        out[str(n)] = metrics(b, a)
    return out


def table(detectors: list[tuple[str, str]], cheaters: list[tuple[str, str]], honest_test: str, grid: int) -> dict:
    """Every detector against every cheater's test games: per game, and per player over n games."""
    out = {}
    for d_name, d_path in detectors:
        sh = scores(d_path, honest_test, grid)
        out[d_name] = {}
        for c_name, c_test in cheaters:
            sc = scores(d_path, c_test, grid)
            out[d_name][c_name] = {"per_game": metrics(sc, sh), "per_player": many_games(sh, sc)}
    return out
