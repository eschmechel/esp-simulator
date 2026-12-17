"""Test of the detector fix on a finished run's saved cheaters.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The round loop gave each detector the same 10,000 honest games and 10,000 cheater-side
games, and the detector memorised them within two passes. This script tests the fix
without retraining any cheater:

  1. Play 30,000 more honest games and 30,000 more games for each round cheater, on game
     seeds no other step used. With the saved 10,000 that is 4 times the games.
  2. Retrain the round detectors on them, showing each game in a random one of its 8
     turns and flips, for more passes, keeping the pass with the lowest validation loss.
  3. Score old and new detectors on the run's fixed test games, per game and per player
     (mean score over n games).

It reads the run folder (default /vol/runs/pilot_s0) and writes only under FIX_OUT
(default /vol/fixtest/pilot_s0). A restart skips game files that are already whole.
"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_detector import Net, load_det, logits, metrics  # noqa: E402

R = os.environ.get("FIX_RUN", "/vol/runs/pilot_s0")
OUT = os.environ.get("FIX_OUT", "/vol/fixtest/pilot_s0")
QUICK = os.environ.get("FIX_QUICK") == "1"
CHUNK = 200 if QUICK else 10_000
CHUNKS = 3
HONEST_BASE = 6_000_000
CHEAT_BASE = 7_000_000
ROUNDS = (1, 2, 3)
T0 = time.time()


def say(*a):
    print(f"[fix {time.time() - T0:6.0f}s]", *a, flush=True)


def old(name, split):
    if name == "matched":
        return f"{R}/baselines/matched/pure_train.npy"
    if name in ("honest", "pure", "C0"):
        return f"{R}/round_0/data/{name}_{split}.npy"
    return f"{R}/round_{name[1:]}/data/{name}_{split}.npy"


def new(name, i):
    return f"{OUT}/data/{name}_more{i}.npy"


def seed_range(name, i):
    base = HONEST_BASE if name == "honest" else CHEAT_BASE + int(name[1:]) * 100_000
    return (base + i * 10_000, base + i * 10_000 + CHUNK - 1)


def whole(path, n):
    try:
        return all(
            len(np.load(path.replace(".npy", f"{s}.npy"), mmap_mode="r")) == n
            for s in ("", "_traj_len", "_total_rew")
        )
    except Exception:
        return False


# ------------------------------------------------------------------ 1. more games
def generate(league, res):
    from selfplay import common as C

    claimed = {k: tuple(v) for k, v in league["seed_ranges"].items()}
    plan = [(name, i) for i in range(CHUNKS) for name in ["honest"] + [f"C{k}" for k in ROUNDS]]
    for name, i in plan:
        rng = seed_range(name, i)
        for other, o in claimed.items():
            if C.ranges_overlap(rng, o):
                raise SystemExit(f"seed range {name} {rng} overlaps {other} {o}")
    ckpt = {"honest": league["honest"]["path"]}
    for c in league["cheaters"]:
        ckpt[c["name"]] = c["path"]
    res["seeds"] = {f"{name}_more{i}": list(seed_range(name, i)) for name, i in plan}
    res.setdefault("generated", {})
    for name, i in plan:
        out, rng = new(name, i), seed_range(name, i)
        if whole(out, CHUNK):
            say(f"{name} games {rng[0]}-{rng[1]}: already whole, kept")
            continue
        t = time.time()
        C.gen_data("honest" if name == "honest" else "mixed", ckpt[name], rng, out, league["env"],
                   f"{OUT}/logs/gendata.log", parallel=8)
        if not whole(out, CHUNK):
            raise SystemExit(f"{out} is not whole after generation")
        res["generated"][f"{name}_more{i}"] = round(time.time() - t)
        say(f"{name} games {rng[0]}-{rng[1]}: played in {time.time() - t:.0f}s")


def stats(path):
    d = np.load(path, mmap_mode="r")
    ln = np.load(path.replace(".npy", "_traj_len.npy")).astype(np.float64).reshape(-1)
    rw = np.load(path.replace(".npy", "_total_rew.npy")).astype(np.float64).reshape(-1)
    return {"games": int(len(d)), "len_mean": round(float(ln.mean()), 2), "rew_mean": round(float(rw.mean()), 4),
            "nan": int(np.isnan(np.asarray(d)).sum())}


def boards(path):
    d = np.load(path, mmap_mode="r")
    return {np.asarray(r).tobytes() for r in d[:, 1]}


def data_checks():
    out = {"old": {}, "new": {}}
    for name in ["honest"] + [f"C{k}" for k in ROUNDS]:
        out["old"][name] = stats(old(name, "train"))
        for i in range(CHUNKS):
            out["new"][f"{name}_more{i}"] = stats(new(name, i))
    test_boards = boards(old("honest", "test")) | boards(old("honest", "val"))
    shared = {}
    for name in ["honest"] + [f"C{k}" for k in ROUNDS]:
        b = set()
        for i in range(CHUNKS):
            b |= boards(new(name, i))
        shared[name] = len(b & test_boards)
    out["new_boards_also_in_val_or_test"] = shared
    return out


# ------------------------------------------------------------------ 2. retraining
def take(sources):
    xs = []
    for path, n in sources:
        d = np.load(path, mmap_mode="r")
        xs.append(torch.from_numpy(np.asarray(d[:n] if n else d).astype(np.float32)))
    return torch.cat(xs)


def turn_flip(xb):
    """Each map in a random one of its 8 turns and flips."""
    t = torch.randint(0, 8, (len(xb),))
    out = torch.empty_like(xb)
    for j in range(8):
        m = t == j
        if m.any():
            r = torch.rot90(xb[m], j // 2, (2, 3))
            out[m] = torch.flip(r, (3,)) if j % 2 else r
    return out


def many_games(sh, sc, seed=0):
    """Score a player on the mean over n of their games instead of one game."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in (1, 5, 10, 20):
        a = sh[rng.integers(0, len(sh), (4000, n))].mean(1)
        b = sc[rng.integers(0, len(sc), (4000, n))].mean(1)
        out[n] = metrics(b, a)
    return out


TESTS = ["pure", "C0", "C1", "C2", "C3"]


def score_all(net_fn, per_player_for):
    sh = net_fn(old("honest", "test"))
    per_game, per_player = {}, {}
    for c in TESTS:
        sc = net_fn(old(c, "test"))
        per_game[c] = metrics(sc, sh)
        if c in per_player_for:
            per_player[c] = many_games(sh, sc)
    return per_game, per_player


def fit(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg.get("seed", 0))
    t0 = time.time()
    xh, xc = take(cfg["honest"]), take(cfg["cheat"])
    x = torch.cat([xh, xc])
    y = torch.cat([torch.zeros(len(xh)), torch.ones(len(xc))])
    w = torch.where(y > 0, torch.tensor(len(xh) / len(xc)), torch.tensor(1.0))
    xvh, xvc = take([(old("honest", "val"), None)]), take([(old(cfg["val"], "val"), None)])
    xv, yv = torch.cat([xvh, xvc]), torch.cat([torch.zeros(len(xvh)), torch.ones(len(xvc))])
    net = Net(0)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    bs, N = cfg["batch"], len(x)
    best = (1e9, -1, None)
    tr_curve, va_curve = [], []
    for ep in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(N)
        tot, cnt = 0.0, 0
        for i in range(0, N - bs + 1, bs):
            b = perm[i:i + bs]
            xb = turn_flip(x[b]) if cfg.get("aug") else x[b]
            loss = (nn.functional.binary_cross_entropy_with_logits(net(xb), y[b], reduction="none") * w[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            cnt += len(b)
        net.eval()
        with torch.no_grad():
            vl = float(nn.functional.binary_cross_entropy_with_logits(net(xv), yv))
        tr_curve.append(round(tot / cnt, 4))
        va_curve.append(round(vl, 4))
        if vl < best[0]:
            best = (vl, ep, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    net.eval()
    os.makedirs(f"{OUT}/detectors", exist_ok=True)
    torch.save({"state_dict": best[2], "cfg": cfg}, f"{OUT}/detectors/{cfg['name']}.pt")

    def net_fn(path):
        xt = take([(path, None)])
        with torch.no_grad():
            return torch.cat([net(xt[i:i + 2048]) for i in range(0, len(xt), 2048)]).numpy()

    per_game, per_player = score_all(net_fn, TESTS)
    return {
        "name": cfg["name"], "games_honest": len(xh), "games_cheater": len(xc), "turns_and_flips": bool(cfg.get("aug")),
        "batch": bs, "lr": cfg["lr"], "epochs": cfg["epochs"], "best_epoch": best[1],
        "best_val_loss": round(best[0], 4), "train_loss": tr_curve, "val_loss": va_curve,
        "per_game": per_game, "per_player": per_player, "seconds": round(time.time() - t0),
    }


def configs():
    def H(n_chunks):
        return [(old("honest", "train"), None)] + [(new("honest", i), None) for i in range(n_chunks)]

    def Ck(k, n_chunks):
        return [(old(f"C{k}", "train"), None)] + [(new(f"C{k}", i), None) for i in range(n_chunks)]

    def pool(k, total):
        """Even shares of the pure cheater and every earlier round's cheater, as the loop does."""
        names = ["pure"] + [f"C{j}" for j in range(1, k)]
        share = total // len(names)
        out = []
        for nm in names:
            if nm == "pure":
                out += [(old("pure", "train"), min(share, 10_000))]
                if share > 10_000:
                    out += [(old("matched", "train"), share - 10_000)]
            else:
                j, left = int(nm[1:]), share
                for path, _ in Ck(j, CHUNKS):
                    if left <= 0:
                        break
                    out.append((path, min(left, 10_000)))
                    left -= 10_000
        return out

    base = dict(batch=128, lr=1e-3, wd=1e-4, aug=True)
    cs = []
    for k in ROUNDS:
        # the loop's own mix at 4 times the size: half new cheater, half pool
        cs.append(dict(name=f"D{k}_fix_loop_mix_4x", honest=H(3), cheat=Ck(k, 1) + pool(k, 20_000),
                       val=f"C{k}", epochs=40, **base))
        # only this round's cheater, all 40,000 of its games
        cs.append(dict(name=f"D{k}_fix_new_cheater_only", honest=H(3), cheat=Ck(k, 3), val=f"C{k}", epochs=40, **base))
    cs.append(dict(name="D3_fix_all_cheaters", honest=H(3), cheat=Ck(3, 3) + pool(3, 40_000), val="C3",
                   epochs=40, **base))
    # how the score moves with the number of games, round 3 cheater
    cs.append(dict(name="C3_curve_10k_flips", honest=H(0), cheat=Ck(3, 0), val="C3", epochs=80, **base))
    cs.append(dict(name="C3_curve_20k_flips", honest=H(1), cheat=Ck(3, 1), val="C3", epochs=60, **base))
    cs.append(dict(name="C3_curve_40k_no_flips", honest=H(3), cheat=Ck(3, 3), val="C3", epochs=40,
                   batch=128, lr=1e-3, wd=1e-4, aug=False))
    if QUICK:
        cs = cs[:2] + cs[6:7]
        for c in cs:
            c["epochs"] = 2
    return cs


def main():
    os.makedirs(f"{OUT}/data", exist_ok=True)
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    need = [old("honest", s) for s in ("train", "val", "test")] + [old("pure", "train"), old("matched", "train")]
    need += [old(c, "test") for c in TESTS] + [old(f"C{k}", s) for k in ROUNDS for s in ("train", "val")]
    need += [f"{R}/round_{k}/cheater.zip" for k in ROUNDS] + [f"{R}/round_{k}/detector.ckpt" for k in (0, 1, 2, 3)]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        say("these files are not in this machine's view of storage, stopping:", missing[:5])
        raise SystemExit(75)
    with open(f"{R}/league.json") as fh:
        league = json.load(fh)
    res = {"run": R, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if os.path.exists(f"{OUT}/out.json"):
        try:
            with open(f"{OUT}/out.json") as fh:
                prev = json.load(fh)
            res["generated"] = prev.get("generated", {})
            res["earlier_starts"] = prev.get("earlier_starts", []) + [prev.get("started")]
        except Exception:
            pass

    def dump():
        tmp = f"{OUT}/out.json.tmp"
        with open(tmp, "w") as fh:
            json.dump(res, fh, indent=1)
        os.replace(tmp, f"{OUT}/out.json")

    dump()
    generate(league, res)
    res["generation_seconds_this_start"] = round(time.time() - T0)
    dump()
    res["data_checks"] = data_checks()
    say("data checks done", json.dumps(res["data_checks"]["new_boards_also_in_val_or_test"]))
    dump()

    res["old_detectors"] = {}
    for k in (0, 1, 2, 3):
        m = load_det(f"{R}/round_{k}/detector.ckpt")
        pg, pp = score_all(lambda p, m=m: logits(m, p), TESTS)
        res["old_detectors"][f"D{k}"] = {"per_game": pg, "per_player": pp}
    dump()
    say("old detectors scored")

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cs = configs()
    cs.sort(key=lambda c: -c["epochs"] * (sum((n or 10_000) for _, n in c["honest"] + c["cheat"])))
    res["retrain"] = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("FIX_WORKERS", "8")),
                             mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(fit, c): c["name"] for c in cs}
        for fu in as_completed(futs):
            name = futs[fu]
            try:
                r = fu.result()
                res["retrain"][name] = r
                say(name, "best pass", r["best_epoch"], "of", r["epochs"], "val", r["best_val_loss"],
                    "AP per game", {c: v["ap"] for c, v in r["per_game"].items()}, f"{r['seconds']}s")
            except Exception as e:
                res["retrain"][name] = {"error": repr(e)}
                say(name, "FAILED", repr(e))
            dump()
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["seconds_this_start"] = round(time.time() - T0)
    dump()
    say("FIX TEST DONE")


if __name__ == "__main__":
    main()
