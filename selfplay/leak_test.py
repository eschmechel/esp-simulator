"""A detector built on what ESP is: acting on things an honest player could not know yet.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The run's own detector is a small CNN on one picture per game: the order in which cells
were last visited, and the starting board. The sweep showed its limit: it scores full ESP
well, falls off as the cheat leaks less, and what it trains on moves little.

This file tests a different input. For every game it rebuilds what an honest player would
have known at each step (the cells its 3x3 view has covered so far) and measures how the
player moved relative to items that were still outside that knowledge. An honest player
closes in on an unseen item by luck. A player with extra sight does it on purpose, whether
the extra sight is the whole board, a small window, or on for a few steps at a time.

Three small tree models are trained on the same two players as the run's D0 (honest and the
plain ESP cheater), from per-game numbers only:
  eff    how well the game went: steps, reward, steps against the best route, and the like
  leak   movement relative to unseen items only, as rates that do not depend on game length
  all    both, plus how much of the board was explored
They are then scored on every rung of the sweep, the self-play cheaters C1 to C3 and any
trained partial ESP cheaters, none of which they saw, next to the CNN detectors on the very
same games.

    python leak_test.py --run_dir /vol/runs/final_fix_s0 --out_dir /vol/leak/final_fix_s0 \
        --cnn_dir /vol/sweep/final_fix_s0 --extra partial5_trained=/vol/x/final.zip:2
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, os.environ.get("SWEEP_LIB", HERE), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

WALL, LAVA = 2, 9  # minigrid OBJECT_TO_IDX
DX, DY = (1, 0, -1, 0), (0, 1, 0, -1)  # minigrid DIR_TO_VEC
FAR = 10**6

EFF = ["steps", "reward", "l_ratio", "lava", "f_fwd", "f_left", "f_right", "f_blocked", "picked",
       "seg_ratio_mean", "seg_ratio_max", "seg_ratio_first", "revisit"]
LEAK = ["app_unk_explore", "ret_unk_explore", "mean_du_explore", "app_unk_all", "divert_share",
        "pre_eff_mean", "pre_eff_min", "pre_eff_max", "pre_eff_weighted", "pre_eff_first",
        "n_pre_mean", "known_at_prev_share", "greedy_unknown_share", "nearest_overall_share"]
REST = ["explore_share", "app_known", "both_share", "d_sight_mean", "delay_mean", "post_eff_mean",
        "known_end", "known_rate"]
ZS = ["z0", "z1", "z2"]
RAW = ["num0", "var0", "num1", "var1", "num2", "var2"]  # the parts of the z scores, to add up over a player's games
FEATS = EFF + LEAK + REST + ZS + RAW
GROUPS = {"eff": EFF, "leak": LEAK + ZS, "all": EFF + LEAK + REST + ZS}


def say(text: str) -> None:
    print(f"[leak] {time.strftime('%H:%M:%S')} {text}", flush=True)


# ---------------------------------------------------------------- per-game numbers


def dist_to(wall: np.ndarray, target: tuple[int, int]) -> np.ndarray:
    """Fewest actions from every (x, y, facing) to step onto `target`. Walls block."""
    w, h = wall.shape
    out = np.full((w, h, 4), FAR, dtype=np.int64)
    q: deque = deque()
    for d in range(4):
        out[target[0], target[1], d] = 0
        q.append((target[0], target[1], d))
    while q:
        x, y, d = q.popleft()
        c = out[x, y, d] + 1
        for p in ((d + 1) % 4, (d - 1) % 4):  # a turn brought the player to this facing
            if out[x, y, p] > c:
                out[x, y, p] = c
                q.append((x, y, p))
        px, py = x - DX[d], y - DY[d]  # a step forward brought the player to this cell
        if 0 <= px < w and 0 <= py < h and not wall[px, py] and out[px, py, d] > c:
            out[px, py, d] = c
            q.append((px, py, d))
    return out


_EMPTY: dict = {}


def empty_dist(w: int, h: int) -> tuple[list, np.ndarray]:
    """Action distances on a board with only the outer wall: (inner cells, table[cell, state])."""
    if (w, h) not in _EMPTY:
        wall = np.zeros((w, h), dtype=bool)
        wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
        cells = [(x, y) for x in range(1, w - 1) for y in range(1, h - 1)]
        _EMPTY[(w, h)] = (cells, np.stack([dist_to(wall, c).reshape(-1) for c in cells]).astype(np.float64))
    return _EMPTY[(w, h)]


def leak_stat(tr: dict, unk: np.ndarray) -> list[float]:
    """The no-training test. Returns num and var for three weightings, in the order of RAW.

    Before each step an honest player knows which inner cells it has not seen (S) and how
    many items are still out there unseen (m), and nothing else about where they are: the
    board is dealt at random, so those m items are equally likely to sit on any m cells of S.
    Its action cannot depend on where they really are. So take any number per cell that is
    fixed by the player's position, facing and action, here "how much closer did this action
    bring me to the cell", times a weight for how near the cell is. Summed over the real
    unseen items it has a known average and spread under honest play: m times the average
    over S, and the spread of drawing m cells from S without putting them back. Step by step
    the differences from that average add up to `num`, the spreads to `var`, and
    num / sqrt(var) is a z score: about 0 give or take 1 for any honest player, however it
    explores, and above 0 for a player steering toward items it should not know about.
    """
    w, h = tr["state"].shape
    cells, tab = empty_dist(w, h)
    where = {c: i for i, c in enumerate(cells)}
    pos = np.asarray(tr["pos"], dtype=int)
    dirs = np.asarray(tr["dirs"], dtype=int)
    T = len(tr["acts"])
    g = tab[:, (pos[:, 0] * h + pos[:, 1]) * 4 + dirs]  # cells, T+1
    gain = g[:, :-1] - g[:, 1:]
    seen = np.asarray(tr["seen"], dtype=bool)[:T]
    uns = ~seen[:, [c[0] for c in cells], [c[1] for c in cells]].T  # cells, T
    ns = uns.sum(0).astype(float)
    m = unk.sum(1).astype(float)
    ok = (m > 0) & (ns > 1)
    rows = [where[(int(x), int(y))] for x, y in tr["items"]]
    out = []
    for power in (0, 1, 2):
        x = gain / (1.0 + g[:, :-1]) ** power
        mean = (x * uns).sum(0) / np.maximum(ns, 1)
        var = np.maximum((x * x * uns).sum(0) / np.maximum(ns, 1) - mean ** 2, 0.0)
        got = (x[rows, :].T * unk).sum(1)
        v = m * var * (ns - m) / np.maximum(ns - 1, 1)
        out += [float((got - m * mean)[ok].sum()), float(v[ok].sum())]
    return out


def leak_raw(tr: dict, seen, kn) -> list[float]:
    """leak_stat with another record of what the player had seen (noisy_sight.py, Dec 19).

    `seen` (T+1, x, y) is the running union of the server's view, `kn` (T+1, items) whether
    each item's cell is in it. With the trace's own seen and kn this equals the RAW part of
    features(tr): the same items still on the board, the same steps."""
    items = [(int(x), int(y)) for x, y in tr["items"]]
    pos = np.asarray(tr["pos"], dtype=int)
    T = len(tr["acts"])
    pick = np.full(len(items), T + 1)
    for i, (x, y) in enumerate(items):
        hit = np.flatnonzero((pos[1:, 0] == x) & (pos[1:, 1] == y))
        if len(hit):
            pick[i] = hit[0] + 1
    rem = pick[None, :] > np.arange(T)[:, None]
    unk = rem & ~np.asarray(kn, dtype=bool)[:T]
    return leak_stat(dict(tr, seen=seen), unk)


def _mean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else np.nan


def features(tr: dict) -> np.ndarray:
    """One game's numbers, in the order of FEATS.

    tr: state (the starting board), items [(x, y)], pos (T+1, 2), dirs (T+1), acts (T),
    kn (T+1, items): whether an honest player would have seen each item's cell by then,
    kcount (T+1): how many cells it would have seen, seen (T+1, x, y): which ones, reward, optimal.
    """
    wall = tr["state"] == WALL
    items = [(int(x), int(y)) for x, y in tr["items"]]
    n = len(items)
    pos = np.asarray(tr["pos"], dtype=int)
    dirs = np.asarray(tr["dirs"], dtype=int)
    acts = np.asarray(tr["acts"], dtype=int)
    kn = np.asarray(tr["kn"], dtype=bool)
    kc = np.asarray(tr["kcount"], dtype=float)
    T = len(acts)

    dist = np.stack([dist_to(wall, it) for it in items])  # items, x, y, facing
    d = dist[:, pos[:, 0], pos[:, 1], dirs].T.astype(float)  # (T+1, items)
    d[d >= FAR] = np.nan

    pick = np.full(n, T + 1)
    for i, (x, y) in enumerate(items):
        hit = np.flatnonzero((pos[1:, 0] == x) & (pos[1:, 1] == y))
        if len(hit):
            pick[i] = hit[0] + 1
    rem = pick[None, :] > np.arange(T)[:, None]  # still on the board before step t
    unk, knw = rem & ~kn[:T], rem & kn[:T]

    def nearest(mask: np.ndarray, rows: slice) -> np.ndarray:
        return np.where(mask & ~np.isnan(d[rows]), d[rows], np.inf).min(1)

    with np.errstate(invalid="ignore"):
        du = nearest(unk, slice(1, T + 1)) - nearest(unk, slice(0, T))
        dk = nearest(knw, slice(1, T + 1)) - nearest(knw, slice(0, T))
    has_u, has_k = unk.any(1), knw.any(1)
    explore, both = has_u & ~has_k, has_u & has_k

    def rate(cond: np.ndarray, where: np.ndarray) -> float:
        where = where & ~np.isnan(du if cond is None else cond.astype(float))
        return float(cond[where].mean()) if where.any() else np.nan

    with np.errstate(invalid="ignore"):
        app_u, ret_u, app_k = du < 0, du > 0, dk < 0
    ok_u, ok_k = ~np.isnan(du), ~np.isnan(dk)

    pre_eff, pre_gain, n_pre, known_prev, d_sight, delay, post_eff = [], [], [], [], [], [], []
    seg_ratio, greedy_unk, nearest_all = [], [], []
    prev = 0
    for i in np.argsort(pick, kind="stable"):
        p = int(pick[i])
        if p > T:
            break
        seen = int(np.argmax(kn[:, i])) if kn[:, i].any() else p
        s = min(max(seen, prev), p)
        left = [j for j in range(n) if pick[j] > prev]
        known_prev.append(float(seen <= prev))
        n_pre.append(s - prev)
        gain = d[prev, i] - d[s, i]
        pre_gain.append(gain)
        pre_eff.append(gain / (s - prev) if s > prev else np.nan)
        d_sight.append(d[s, i])
        delay.append(p - s)
        post_eff.append(d[s, i] / (p - s) if p > s else np.nan)
        seg_ratio.append((p - prev) / d[prev, i] if d[prev, i] > 0 else np.nan)
        greedy_unk.append(float(not kn[prev, i] and any(kn[prev, j] for j in left if j != i)))
        nearest_all.append(float(d[prev, i] <= np.nanmin(d[prev, left])))
        prev = p

    moved = (pos[1:] != pos[:-1]).any(1)
    lava_cells = np.argwhere(tr["state"] == LAVA)
    lava = sum(bool(((pos[:, 0] == x) & (pos[:, 1] == y)).any()) for x, y in lava_cells)
    cells = len({(int(x), int(y)) for x, y in pos})
    opt = tr["optimal"]
    sum_pre = float(np.sum(n_pre)) if n_pre else 0.0
    f = {
        "steps": T,
        "reward": tr["reward"],
        "l_ratio": T / opt if opt and opt > 0 else np.nan,
        "lava": lava,
        "f_fwd": float((acts == 2).mean()),
        "f_left": float((acts == 0).mean()),
        "f_right": float((acts == 1).mean()),
        "f_blocked": float(((acts == 2) & ~moved).mean()),
        "picked": int((pick <= T).sum()),
        "seg_ratio_mean": _mean(seg_ratio),
        "seg_ratio_max": float(np.nanmax(seg_ratio)) if len(seg_ratio) and not np.all(np.isnan(seg_ratio)) else np.nan,
        "seg_ratio_first": seg_ratio[0] if seg_ratio else np.nan,
        "revisit": 1.0 - cells / (moved.sum() + 1.0),
        "app_unk_explore": float(app_u[explore & ok_u].mean()) if (explore & ok_u).any() else np.nan,
        "ret_unk_explore": float(ret_u[explore & ok_u].mean()) if (explore & ok_u).any() else np.nan,
        "mean_du_explore": float(du[explore & ok_u].mean()) if (explore & ok_u).any() else np.nan,
        "app_unk_all": float(app_u[has_u & ok_u].mean()) if (has_u & ok_u).any() else np.nan,
        "divert_share": float((app_u & ~app_k)[both & ok_u & ok_k].mean()) if (both & ok_u & ok_k).any() else np.nan,
        "pre_eff_mean": _mean(pre_eff),
        "pre_eff_min": float(np.nanmin(pre_eff)) if len(pre_eff) and not np.all(np.isnan(pre_eff)) else np.nan,
        "pre_eff_max": float(np.nanmax(pre_eff)) if len(pre_eff) and not np.all(np.isnan(pre_eff)) else np.nan,
        "pre_eff_weighted": float(np.nansum(pre_gain) / sum_pre) if sum_pre > 0 else np.nan,
        "pre_eff_first": pre_eff[0] if pre_eff else np.nan,
        "n_pre_mean": _mean(n_pre),
        "known_at_prev_share": _mean(known_prev),
        "greedy_unknown_share": _mean(greedy_unk),
        "nearest_overall_share": _mean(nearest_all),
        "explore_share": float(explore.mean()),
        "app_known": float(app_k[has_k & ok_k].mean()) if (has_k & ok_k).any() else np.nan,
        "both_share": float(both.mean()),
        "d_sight_mean": _mean(d_sight),
        "delay_mean": _mean(delay),
        "post_eff_mean": _mean(post_eff),
        "known_end": kc[-1] / wall.size,
        "known_rate": (kc[-1] - kc[0]) / T,
    }
    raw = leak_stat(tr, unk)
    f.update(zip(RAW, raw))
    for i, k in enumerate(ZS):
        f[k] = raw[2 * i] / np.sqrt(raw[2 * i + 1]) if raw[2 * i + 1] > 0 else 0.0
    return np.array([f[k] for k in FEATS], dtype=np.float32)


class Trace:
    """Follows one game from the outside: the honest view at each step, and the player's facing.

    With `sight` (a list of noisy_sight models) it also keeps the server's view under each
    model, from its own generator seeded by `seed`; the game itself is not touched."""

    def __init__(self, env, sight=(), seed=0):
        self.u = env.unwrapped
        self.items = [(int(x), int(y)) for x, y in self.u.items]
        self.known = self.u.view_mask.copy()
        self.kn, self.kcount, self.dirs, self.seen = [], [], [], []
        self.servers = {}
        if sight:
            import noisy_sight

            for m in sight:
                sv = noisy_sight.ServerSight(m, seed)
                k = sv.view(self.u)
                self.servers[m] = {"sv": sv, "known": k, "seen": [], "kn": []}
        self._note()

    def _note(self) -> None:
        self.seen.append(self.known.copy())
        self.kn.append([bool(self.known[x, y]) for x, y in self.items])
        self.kcount.append(int(self.known.sum()))
        self.dirs.append(int(self.u.agent_dir))
        for s in self.servers.values():
            s["seen"].append(s["known"].copy())
            s["kn"].append([bool(s["known"][x, y]) for x, y in self.items])

    def step(self) -> None:
        self.known |= self.u.view_mask
        for s in self.servers.values():
            s["known"] |= s["sv"].view(self.u)
        self._note()

    def sight_raw(self, tr: dict) -> np.ndarray:
        """(models, 6): num and var at the three weightings, per sight model, in RAW's order."""
        return np.array([leak_raw(tr, s["seen"], s["kn"]) for s in self.servers.values()], dtype=np.float64)

    def done(self, reward: float) -> dict:
        u = self.u
        pos = [tuple(int(v) for v in u.agent_start_pos_cur)] + [tuple(int(v) for v in p) for p in u.log_agent_pos]
        return {"state": np.asarray(u.state_init), "items": self.items, "pos": pos, "dirs": self.dirs,
                "acts": [int(a) for a in u.log_action], "kn": self.kn, "kcount": self.kcount, "seen": self.seen,
                "reward": float(reward), "optimal": int(u.optimal_steps)}


def _worker(job: dict) -> dict:
    """unseen_gen._worker with the trace added. Same seeds, same sampling, same games."""
    import torch

    torch.set_num_threads(1)
    from esp_simulator.policies.item_farm_ppo import ItemFarmPPO

    import unseen_env

    env_cfg, kind = job["env"], job["kind"]
    if kind == "partial":
        env = unseen_env.make_partial(env_cfg, job["radius"])
    elif kind == "toggle":
        env = unseen_env.make_plain(env_cfg, "mixed")
    else:
        env = unseen_env.make_plain(env_cfg, job["plain_kind"])
    main = ItemFarmPPO.load(job["policy"], device="cpu")
    cheat = ItemFarmPPO.load(job["cheater"], device="cpu") if kind == "toggle" else None
    # A self-play cheater blends an honest and a full-sight policy, so it reads both pictures.
    keys = unseen_env.KEYS + (["image_cheater"] if kind == "plain" and job["plain_kind"] == "mixed" else [])

    maps, lens, rews, feats, sights = [], [], [], [], []
    sight = list(job.get("sight") or [])
    for seed in job["seeds"]:
        main.set_random_seed(0)
        if cheat is not None:
            cheat.set_random_seed(0)
            sched = np.random.default_rng([int(seed), 7]).random(512) < job["share"]
        noise = np.random.default_rng([int(seed), 11]) if job.get("eps", 0) > 0 else None
        obs, _ = env.reset(seed=int(seed))
        tr = Trace(env, sight, [int(seed)])
        step = 0
        while True:
            if cheat is not None and sched[(step // job["block"]) % len(sched)]:
                o = {k: obs[k] for k in unseen_env.KEYS}
                o["image"] = obs["image_cheater"]
                action, _ = cheat.predict(o)
            else:
                action, _ = main.predict({k: obs[k] for k in keys})
            if noise is not None and noise.random() < job["eps"]:
                action = noise.integers(0, env.action_space.n)  # a clumsier honest player (fresh_games.py)
            obs, _, term, trunc, info = env.step(int(action))
            tr.step()
            step += 1
            if term or trunc:
                maps.append(info["visual_status"])
                lens.append(info["total_step"])
                rews.append(info["total_reward"])
                rec = tr.done(info["total_reward"])
                feats.append(features(rec))
                if sight:
                    sights.append(tr.sight_raw(rec))
                break
    out = {"maps": np.stack(maps), "lens": np.array(lens), "rews": np.array(rews), "feats": np.stack(feats)}
    if sight:
        out["sight"] = np.stack(sights).astype(np.float32)  # games, models, 6
    return out


def play(job: dict, seeds: list[int], out: str, workers: int) -> dict:
    """Play `seeds`, save the pictures and the per-game numbers, return the averages."""
    t0 = time.time()
    parts = [seeds[i::workers] for i in range(workers)]
    jobs = [dict(job, seeds=p) for p in parts if p]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(_worker, jobs)
    order = np.argsort(np.concatenate([np.array(j["seeds"]) for j in jobs]), kind="stable")
    keys = ("maps", "lens", "rews", "feats") + (("sight",) if job.get("sight") else ())
    cat = {k: np.concatenate([r[k] for r in res])[order] for k in keys}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out.replace(".npy", "_traj_len.npy"), cat["lens"])
    np.save(out.replace(".npy", "_total_rew.npy"), cat["rews"])
    np.save(out.replace(".npy", "_feat.npy"), cat["feats"])
    if "sight" in cat:  # noisy_sight models, in the order of job["sight"]
        np.save(out.replace(".npy", "_sight.npy"), cat["sight"])
    meta = {"player": {k: v for k, v in job.items() if k != "env"}, "seeds": [seeds[0], seeds[-1]],
            "games": len(seeds), "mean_reward": round(float(cat["rews"].mean()), 4),
            "mean_steps": round(float(cat["lens"].mean()), 2), "seconds": round(time.time() - t0, 1)}
    with open(out.replace(".npy", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    tmp = out + ".tmp.npy"
    np.save(tmp, cat["maps"])
    os.replace(tmp, out)  # the pictures go last: their presence marks the set as complete
    say(f"{os.path.basename(out)}: {meta['games']} games, reward {meta['mean_reward']}, steps {meta['mean_steps']}, {meta['seconds']}s")
    return meta


# ---------------------------------------------------------------- the test


from partb_stats import average_precision as fast_ap  # noqa: E402 - tie-safe AP (Dec 18 audit)


def auc(sc: np.ndarray, sh: np.ndarray) -> float:
    """Share of (cheater, honest) pairs the score orders correctly. NaN counts as lowest."""
    from scipy.stats import rankdata

    a, b = np.nan_to_num(sc, nan=-1e9), np.nan_to_num(sh, nan=-1e9)
    r = rankdata(np.concatenate([a, b]))
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def main() -> None:
    ap = argparse.ArgumentParser("Detector on the use of information an honest player lacks")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cnn_dir", default="", help="a sweep folder: its pure_fit*.ckpt and spreadC_fit*.ckpt are scored too")
    ap.add_argument("--extra", nargs="*", default=[], help="more test players: name=policy.zip:radius (radius 0 = full sight, mixed = a self-play cheater's form)")
    ap.add_argument("--train_games", type=int, default=10000)
    ap.add_argument("--val_games", type=int, default=2000)
    ap.add_argument("--fits", type=int, default=3)
    ap.add_argument("--reps", type=int, default=300, help="resamples for the comparison with cnn_D0")
    ap.add_argument("--out_name", default="leak.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cut", type=int, default=0, help="trial runs: at most this many games per set")
    a = ap.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)
    t0 = time.time()

    import fix_detector as fd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sweep_test import VARIANTS

    lp = os.path.join(a.run_dir, "league.json")
    if not os.path.exists(lp):
        say("the run is not in this machine's view of storage")
        sys.exit(75)
    with open(lp) as f:
        lg = json.load(f)
    grid = lg["env"]["grid_size"]
    ch = {c["name"]: c for c in lg["cheaters"]}
    det = {d["name"]: d for d in lg["detectors"]}
    hon = lg["honest"]
    sr = lg["seed_ranges"]

    def rng_of(key: str, n: int) -> list[int]:
        lo, hi = sr[key]
        s = list(range(lo, hi + 1))[:n]
        return s[:a.cut] if a.cut else s

    base = {"env": lg["env"], "radius": 2, "share": 0.25, "block": 10, "plain_kind": "cheater", "cheater": ""}
    j_hon = dict(base, kind="plain", plain_kind="honest", policy=hon["path"])
    j_pure = dict(base, kind="plain", plain_kind="cheater", policy=ch["pure"]["path"])
    tests = {"full_esp": j_pure}
    for name, job, _, _ in VARIANTS:
        tests[name] = dict(base, **job, policy=hon["path"], cheater=ch["pure"]["path"] if job["kind"] == "toggle" else "")
    for c in sorted(ch):
        if c.startswith("C") and c[1:].isdigit() and int(c[1:]) >= 1:
            tests[f"selfplay_{c}"] = dict(base, kind="plain", policy=ch[c]["path"],
                                          plain_kind="mixed" if ch[c].get("kind") == "mixed" else "cheater")
    for item in a.extra:
        name, rest = item.split("=", 1)
        policy, radius = rest.rsplit(":", 1)
        if not os.path.exists(policy):
            say(f"{policy} is not in this machine's view of storage, left out")
            continue
        if radius == "mixed":  # a policy in the self-play cheaters' form, which reads both pictures
            tests[name] = dict(base, kind="plain", plain_kind="mixed", policy=policy)
            continue
        tests[name] = (dict(base, kind="partial", radius=int(radius), policy=policy) if int(radius) > 0
                       else dict(base, kind="plain", plain_kind="cheater", policy=policy))

    data = os.path.join(a.out_dir, "data")
    metas: dict = {}

    def games(name: str, split: str, job: dict, seeds: list[int]) -> str:
        path = os.path.join(data, f"{name}_{split}.npy")
        fp = path.replace(".npy", "_feat.npy")
        mp_ = path.replace(".npy", ".meta.json")
        if os.path.exists(path) and os.path.exists(fp) and os.path.exists(mp_) and fd.rows(fp) == len(seeds):
            with open(mp_) as f:
                metas[f"{name}_{split}"] = json.load(f)
            return path
        metas[f"{name}_{split}"] = play(job, seeds, path, a.workers)
        return path

    files = {
        "honest_train": games("honest", "train", j_hon, rng_of("base_train", a.train_games)),
        "pure_train": games("full_esp", "train", j_pure, rng_of("base_train", a.train_games)),
        "honest_val": games("honest", "val", j_hon, rng_of("base_val", a.val_games)),
        "pure_val": games("full_esp", "val", j_pure, rng_of("base_val", a.val_games)),
        "honest_test": games("honest", "test", j_hon, rng_of("test", 10**9)),
    }
    sets = {n: games(n, "test", j, rng_of("test", 10**9)) for n, j in tests.items()}
    say(f"games ready ({time.time() - t0:.0f}s)")

    # The replayed games must be the run's own games, or the CNN comparison means nothing.
    check = {}
    pairs = [(files["honest_test"], hon["data"]["test"]), (sets["full_esp"], ch["pure"]["data"]["test"])]
    pairs += [(sets[f"selfplay_{c}"], ch[c]["data"]["test"]) for c in ch if f"selfplay_{c}" in sets]
    for mine, theirs in pairs:
        x, y = np.load(mine), np.load(theirs, mmap_mode="r")
        k = len(x)
        check[os.path.basename(mine)] = {"games": k, "identical_to_the_run's": int((np.abs(x - np.asarray(y[:k])).reshape(k, -1).max(1) < 1e-9).sum())}
    say(f"replay check: {check}")

    def feat(path: str) -> np.ndarray:
        return np.load(path.replace(".npy", "_feat.npy"))

    col = {k: i for i, k in enumerate(FEATS)}
    xtr = np.concatenate([feat(files["honest_train"]), feat(files["pure_train"])])
    ytr = np.concatenate([np.zeros(fd.rows(files["honest_train"])), np.ones(fd.rows(files["pure_train"]))])

    # scores[detector] = list over fits of {set: scores}
    scores: dict = {}
    for g, names in GROUPS.items():
        idx = [col[k] for k in names]
        fits = []
        for i in range(a.fits):
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                               early_stopping=True, validation_fraction=0.1, random_state=i)
            m.fit(xtr[:, idx], ytr)
            row = {"honest": m.decision_function(feat(files["honest_test"])[:, idx]),
                   "honest_val": m.decision_function(feat(files["honest_val"])[:, idx]),
                   "pure_val": m.decision_function(feat(files["pure_val"])[:, idx])}
            row.update({n: m.decision_function(feat(p)[:, idx]) for n, p in sets.items()})
            fits.append(row)
        scores[f"tree_{g}"] = fits
        say(f"tree_{g}: {a.fits} fits on {len(names)} numbers per game ({time.time() - t0:.0f}s)")

    # the z scores need no training: the score is the number itself
    for k in ZS:
        row = {"honest": feat(files["honest_test"])[:, col[k]], "honest_val": feat(files["honest_val"])[:, col[k]],
               "pure_val": feat(files["pure_val"])[:, col[k]]}
        row.update({n: feat(p)[:, col[k]] for n, p in sets.items()})
        scores[f"stat_{k}"] = [row]

    cnn = {"cnn_D0": [det["D0"]["path"]]}
    last = max((d for d in det if d[1:].isdigit()), key=lambda d: int(d[1:]))
    if last != "D0":
        cnn[f"cnn_{last}"] = [det[last]["path"]]
    if a.cnn_dir:
        for k in ("pure", "spreadC", "all8"):
            found = sorted(glob.glob(os.path.join(a.cnn_dir, f"{k}_fit*.ckpt")))
            if found:
                cnn[f"cnn_{k}"] = found
    for k, paths in cnn.items():
        fits = []
        for p in paths:
            row = {"honest": fd.scores(p, files["honest_test"], grid), "honest_val": fd.scores(p, files["honest_val"], grid),
                   "pure_val": fd.scores(p, files["pure_val"], grid)}
            row.update({n: fd.scores(p, t, grid) for n, t in sets.items()})
            fits.append(row)
        scores[k] = fits
    say(f"CNN detectors scored ({time.time() - t0:.0f}s)")

    def z(row: dict, n: str) -> np.ndarray:
        """Standardised on the validation games of the two training players."""
        v = np.concatenate([row["honest_val"], row["pure_val"]])
        return (row[n] - v.mean()) / (v.std() + 1e-9)

    # the last three pairs are controls: does any second detector help as much as one built on hidden information?
    for pair in (("cnn_D0", "tree_leak"), ("cnn_D0", "tree_all"), ("cnn_D0", "stat_z1"), ("tree_eff", "stat_z1"),
                 ("cnn_D0", "tree_eff"), ("cnn_D0", "cnn_pure"), ("cnn_D0", f"cnn_{last}")):
        if pair[0] not in scores or pair[1] not in scores or pair[0] == pair[1]:
            continue
        x, y = scores[pair[0]][0], scores[pair[1]][0]
        scores["+".join(pair)] = [{n: z(x, n) + z(y, n) for n in ["honest"] + list(sets)}]

    out = {"detectors": {}}
    for k, fits in scores.items():
        rows = []
        for s in fits:
            row = {}
            for n in sets:
                yy = np.concatenate([np.ones(len(s[n])), np.zeros(len(s["honest"]))])
                mg = fd.many_games(s["honest"], s[n])
                row[n] = {"ap": round(fast_ap(yy, np.concatenate([s[n], s["honest"]])), 4), "auroc": round(auc(s[n], s["honest"]), 4),
                          "caught1": mg["1"]["tpr_at_fpr01"], "caught5": mg["5"]["tpr_at_fpr01"], "caught20": mg["20"]["tpr_at_fpr01"]}
            rows.append(row)
        out["detectors"][k] = {"fits": len(rows), "mean": {n: {m: round(float(np.mean([r[n][m] for r in rows])), 4)
                                                                 for m in ("ap", "auroc", "caught1", "caught5", "caught20")} for n in sets}}

    # Each detector against cnn_D0 on the cheat types it never trained on, with the same resampled games for both.
    new = [n for n in sets if n != "full_esp" and not n.startswith("partial3")]
    np.savez_compressed(os.path.join(a.out_dir, "scores_fit0.npz"),
                        **{f"{k}|{n}": np.asarray(fits[0][n], dtype=np.float32) for k, fits in scores.items() for n in ["honest"] + list(sets)})
    rng = np.random.default_rng(0)
    base = scores["cnn_D0"][0]
    nh = len(base["honest"])
    draws = [(rng.integers(0, nh, nh), {n: rng.integers(0, len(base[n]), len(base[n])) for n in new},
              rng.integers(0, nh, (2000, 20)), {n: rng.integers(0, len(base[n]), (2000, 20)) for n in new}) for _ in range(a.reps)]

    def resampled(sc: dict) -> np.ndarray:
        rows = []
        for ih, ic, gh, gc in draws:
            h = sc["honest"][ih]
            line = np.quantile(h[gh].mean(1), 0.99)
            aps, c20 = [], []
            for n in new:
                c = sc[n][ic[n]]
                aps.append(fast_ap(np.concatenate([np.ones(len(c)), np.zeros(len(h))]), np.concatenate([c, h])))
                c20.append(float((c[gc[n]].mean(1) > line).mean()))
            rows.append(aps + c20)
        return np.array(rows)

    ref = resampled(base)
    out["vs_cnn_D0"] = {"types": new, "reps": a.reps}
    for k, fits in scores.items():
        r = resampled(fits[0])
        e = {}
        for tag, cols in (("ap", slice(0, len(new))), ("caught20", slice(len(new), None))):
            d = r[:, cols].mean(1) - ref[:, cols].mean(1)
            e[tag] = {"mean_new_types": round(float(r[:, cols].mean()), 4), "minus_cnn_D0": round(float(d.mean()), 4),
                      "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)],
                      "types_above_cnn_D0": int((r[:, cols].mean(0) > ref[:, cols].mean(0)).sum())}
        out["vs_cnn_D0"][k] = e
    say(f"compared with cnn_D0 on {len(new)} cheat types, {a.reps} resamples ({time.time() - t0:.0f}s)")

    fh = feat(files["honest_test"])
    out["numbers"] = {"honest": {k: round(float(np.nanmean(fh[:, col[k]])), 4) for k in FEATS}}
    out["one_number_auroc"] = {}
    for n, p in sets.items():
        fc = feat(p)
        out["numbers"][n] = {k: round(float(np.nanmean(fc[:, col[k]])), 4) for k in FEATS}
        out["one_number_auroc"][n] = {k: round(auc(fc[:, col[k]], fh[:, col[k]]), 4) for k in FEATS}
    # how the z scores behave on honest games: the theory says mean 0, and 1% of games above 2.33 if the spread is 1
    out["stat_honest"] = {k: {"mean": round(float(fh[:, col[k]].mean()), 4), "sd": round(float(fh[:, col[k]].std()), 4),
                              "share_above_2.33": round(float((fh[:, col[k]] > 2.326).mean()), 4)} for k in ZS}
    out["stat_sets"] = {n: {k: {"mean": round(float(feat(p)[:, col[k]].mean()), 4), "sd": round(float(feat(p)[:, col[k]].std()), 4),
                                "share_above_2.33": round(float((feat(p)[:, col[k]] > 2.326).mean()), 4)} for k in ZS}
                        for n, p in sets.items()}
    out.update(run=a.run_dir, rungs=list(sets), games=metas, replay_check=check, groups=GROUPS,
               trained_on=f"{fd.rows(files['honest_train'])} honest and {fd.rows(files['pure_train'])} plain ESP games, the seeds D0 started from",
               seconds=round(time.time() - t0, 1),
               what="AP and AUROC per game against the honest test games. caughtN is the share of cheaters caught at 1% "
                    "false flags when a player is judged on N games. tree_* are gradient-boosted trees on per-game numbers, "
                    "trained on honest and plain ESP games only. cnn_* are the picture detectors on the same games. "
                    "stat_z* are the no-training test: how much more the player closed in on items it had not seen "
                    "than chance allows, as a z score, with nearer cells weighted by 1/(1+distance)^0, 1 or 2. "
                    "one_number_auroc is each number alone: 0.5 is no signal, above 0.5 means higher for the cheater.")
    path = os.path.join(a.out_dir, a.out_name)
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)

    names = list(sets)
    for metric in ("ap", "caught5", "caught20"):
        print(f"\n[leak] {metric:<9}{'':<18}" + "".join(f"{n[:11]:>12}" for n in names))
        for k, e in out["detectors"].items():
            print(f"[leak]   {k:<24}" + "".join(f"{e['mean'][n][metric]:>12.3f}" for n in names))
    print(f"\n[leak] mean over the {len(new)} cheat types no detector here trained on, and the gap to cnn_D0 (first fit of each)")
    for k, e in out["vs_cnn_D0"].items():
        if isinstance(e, dict) and "ap" in e:
            print(f"[leak]   {k:<24} AP {e['ap']['mean_new_types']:.3f} ({e['ap']['minus_cnn_D0']:+.3f}, {e['ap']['ci95'][0]:+.3f} to {e['ap']['ci95'][1]:+.3f})"
                  f"   caught20 {e['caught20']['mean_new_types']:.3f} ({e['caught20']['minus_cnn_D0']:+.3f}, {e['caught20']['ci95'][0]:+.3f} to {e['caught20']['ci95'][1]:+.3f})"
                  f"   above cnn_D0 on {e['ap']['types_above_cnn_D0']} of {len(new)} by AP")
    print(f"\n[leak] z scores on honest games: {out['stat_honest']}")
    print(f"\n[leak] wrote {path}")
    print("[leak] all steps finished", flush=True)


if __name__ == "__main__":
    main()
