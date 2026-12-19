"""Checks for noisy_sight.py and leak_raw on the real game (no torch, no trained policy).

    SELFPLAY_REPO=$PWD python selfplay/tests/test_noisy_sight.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get("SELFPLAY_REPO", os.path.dirname(HERE))
for p in (os.path.join(REPO, "scripts", "grid_world"), REPO, HERE):
    sys.path.insert(0, p)

import leak_test as LT  # noqa: E402
import noisy_sight as NS  # noqa: E402
from esp_simulator.environments.item_farm import BaseItemFarmEnv  # noqa: E402

ENV = dict(size=11, agent_view_size=3, num_items=5, num_walls=10, num_lavas=10, max_steps=484)


def make(cheater: bool):
    try:
        return BaseItemFarmEnv(is_cheater=cheater, **ENV)
    except TypeError:  # constructor names differ: fall back to unseen_env's own builder
        import unseen_env

        cfg = {"grid_size": 11, "max_steps": 484, "agent_view_size": 3, "num_items": 5, "num_walls": 10, "num_lavas": 10}
        return unseen_env.make_plain(cfg, "cheater" if cheater else "honest")


def game(seed: int, sight, greedy: bool):
    env = make(cheater=greedy)
    env.reset(seed=seed)
    tr = LT.Trace(env, sight, [seed])
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    supers = True
    steps = 0
    while True:
        if greedy and rng.random() < 0.8:  # shortest way to the nearest item, seen or not: a crude cheater
            wall = np.asarray(u.state_init) == LT.WALL
            here = tuple(int(v) for v in u.agent_pos)
            left = [(int(x), int(y)) for x, y in u.items if (int(x), int(y)) != here and u.grid.get(int(x), int(y)) is not None]
            if left:
                tabs = [LT.dist_to(wall, it) for it in left]
                d0 = int(u.agent_dir)
                fx, fy = NS.DIR_TO_VEC[d0]
                nx, ny = here[0] + fx, here[1] + fy
                fwd = (nx, ny) if not wall[nx, ny] else here
                nxt = {0: (here, (d0 - 1) % 4), 1: (here, (d0 + 1) % 4), 2: (fwd, d0)}
                a = min(nxt, key=lambda k: min(t[nxt[k][0][0], nxt[k][0][1], nxt[k][1]] for t in tabs))
            else:
                a = int(rng.integers(0, 3))
        else:
            a = int(rng.integers(0, 3))
        _, _, term, trunc, info = env.step(a)
        tr.step()
        steps += 1
        for m in ("nowalls", "wide5"):
            if m in tr.servers:
                supers &= bool((tr.servers[m]["known"] >= tr.known).all())
        if term or trunc:
            return tr, tr.done(info["total_reward"]), supers, steps


# 1. exact model reproduces features() bit for bit; supersets hold; replay is not disturbed
models = list(NS.MODELS)
diffs, supers_all = [], True
for seed in range(40):
    tr, rec, sup, steps = game(seed, models, greedy=bool(seed % 2))
    f = LT.features(rec)
    raw_feat = f[[LT.FEATS.index(k) for k in LT.RAW]]
    raw_exact = tr.sight_raw(rec)[models.index("exact")]
    diffs.append(np.abs(raw_feat - raw_exact).max())
    supers_all &= sup
    tr2, rec2, _, steps2 = game(seed, [], greedy=bool(seed % 2))
    assert steps2 == steps and rec2["pos"] == rec["pos"], "sight models changed the game"
print("exact model vs features(): largest gap", max(diffs))
assert max(diffs) < 1e-4, diffs
assert supers_all, "nowalls/wide5 must contain the true view"
print("nowalls and wide5 always contain the true view; games unchanged with sight on")

# 2. window(3) at the agent covers the game's own view_mask
env = make(False)
for seed in range(30):
    env.reset(seed=seed)
    u = env.unwrapped
    for _ in range(40):
        win = NS.window(u.agent_pos, u.agent_dir, 3, *u.view_mask.shape)
        assert (win >= u.view_mask).all(), (seed, u.agent_pos, u.agent_dir)
        env.step(int(np.random.default_rng(seed).integers(0, 3)))
print("window(3) covers the true view")

# 3. noise is per game and repeatable; lag is empty for the first 3 views
a = NS.ServerSight("flip30", [5]); b = NS.ServerSight("flip30", [5]); c = NS.ServerSight("flip30", [6])
env.reset(seed=1); u = env.unwrapped
va, vb, vc = a.view(u), b.view(u), c.view(u)
assert (va == vb).all() and not (va == vc).all()
lag = NS.ServerSight("lag3", [1])
assert not any(lag.view(u).any() for _ in range(3)) and lag.view(u).any() == u.view_mask.any()
print("noise repeatable per game, lag ok")

# 3b. the flip models' running union is off by about p of the cells, not more
for m, pz in (("flip10", 0.1), ("flip30", 0.3)):
    wrong, area = 0, 0
    for seed in range(40):
        tr, rec, _, _ = game(seed, [m], greedy=False)
        server, true = tr.servers[m]["known"], tr.known
        wrong += int((server != true).sum())
        area += int((server | true).sum())
    print(f"{m}: cells judged wrong in the end {wrong / area:.3f} of the cells either one saw")
    assert wrong / area < pz + 0.05, (m, wrong / area)

# 4. separation: the crude cheater scores above honest-like random play under each model
zs = {m: [[], []] for m in models}
for seed in range(200, 320):
    for g in (0, 1):
        tr, rec, _, _ = game(seed, models, greedy=bool(g))
        r = tr.sight_raw(rec)
        for i, m in enumerate(models):
            zs[m][g].append(r[i, 2] / np.sqrt(r[i, 3]) if r[i, 3] > 0 else 0.0)
for m in models:
    print(f"{m:>8}: z1 random walk {np.mean(zs[m][0]):+.2f}, crude cheater {np.mean(zs[m][1]):+.2f}")
assert np.mean(zs["exact"][1]) > np.mean(zs["exact"][0]) + 0.5
print("ok")

# 5. evade_train's charge under each model equals the measure under the same model
import evade_train as ET  # noqa: E402
import unseen_env  # noqa: E402

cfg = {"grid_size": 11, "max_steps": 484, "agent_view_size": 3, "num_items": 5, "num_walls": 10, "num_lavas": 10}
worst = 0.0
for m in models:
    for seed in range(6):
        env = ET.make_env(cfg, coef=0.1, power=1, sight=m)
        env.reset(seed=seed)
        # the same server noise in the trace: [first seed, episode 1]
        tr = LT.Trace(env, [m], [seed, 1])
        rng = np.random.default_rng(seed)
        while True:
            _, _, term, trunc, info = env.step(int(rng.integers(0, 3)))
            tr.step()
            if term or trunc:
                rec = tr.done(info["total_reward"])
                num1 = tr.sight_raw(rec)[0, 2]
                worst = max(worst, abs(info["leak_sum"] - num1))
                break
print("evade charge vs measure, largest gap over models:", worst)
assert worst < 1e-6, worst
print("all ok")
