"""Read-only look at why the Part B detector barely improves.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Reads the saved games and detectors of a finished run (default /vol/runs/pilot_s0) and
writes only to /vol/diag: checks of the data files, how far simple features separate the
classes, how the saved detectors score on train, val and test, and short retraining runs
on the saved games at different data sizes and settings.
"""
import glob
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
from esp_simulator.models.item_farm import ItemFarmAntiCheater  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve  # noqa: E402

R = os.environ.get("DIAG_RUN", "/vol/runs/pilot_s0")
OUT = os.environ.get("DIAG_OUT", "/vol/diag")
QUICK = os.environ.get("DIAG_QUICK") == "1"
T0 = time.time()


def P(name, split):
    if name == "matched":
        return f"{R}/baselines/matched/pure_train.npy"
    if name in ("honest", "pure", "C0"):
        return f"{R}/round_0/data/{name}_{split}.npy"
    return f"{R}/round_{name[1:]}/data/{name}_{split}.npy"


def side(path, what):
    return np.load(path.replace(".npy", f"_{what}.npy")).astype(np.float32).reshape(-1)


def metrics(s_c, s_h):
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


def say(*a):
    print(f"[diag {time.time() - T0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ 1. data sanity
def sanity():
    out = {}
    files = [("honest", s) for s in ("train", "val", "test")] + [("pure", s) for s in ("train", "val", "test")]
    files += [("C0", "test")] + [(f"C{k}", s) for k in (1, 2, 3) for s in ("train", "val", "test")]
    files += [("matched", "train")]
    for name, split in files:
        p = P(name, split)
        if not os.path.exists(p):
            out[f"{name}_{split}"] = "missing"
            continue
        d = np.load(p)
        ln, rw = side(p, "traj_len"), side(p, "total_rew")
        visited = (d[:, 0] > 0).reshape(len(d), -1).sum(1)
        out[f"{name}_{split}"] = {
            "shape": list(d.shape), "dtype": str(d.dtype),
            "min": float(d.min()), "max": float(d.max()), "nan": int(np.isnan(d).sum()),
            "rows_len_rew": [int(len(d)), int(len(ln)), int(len(rw))],
            "len_mean": round(float(ln.mean()), 2), "len_std": round(float(ln.std()), 2),
            "rew_mean": round(float(rw.mean()), 4), "rew_std": round(float(rw.std()), 4),
            "visited_mean": round(float(visited.mean()), 2),
            "ch1_values": [round(float(v), 3) for v in np.unique(d[:200, 1])][:12],
        }

    def same_maps(a, b):
        x, y = np.load(a)[:, 1], np.load(b)[:, 1]
        n = min(len(x), len(y))
        return round(float((x[:n].reshape(n, -1) == y[:n].reshape(n, -1)).all(1).mean()), 4)

    def dup_rows(a, b):
        x, y = np.load(a), np.load(b)
        hx = {r.tobytes() for r in x.reshape(len(x), -1)}
        return int(sum(r.tobytes() in hx for r in y.reshape(len(y), -1)))

    def dup_maps(a, b):
        x, y = np.load(a)[:, 1], np.load(b)[:, 1]
        hx = {r.tobytes() for r in x.reshape(len(x), -1)}
        return int(sum(r.tobytes() in hx for r in y.reshape(len(y), -1)))

    out["same_board_row_by_row"] = {
        "honest_test_vs_pure_test": same_maps(P("honest", "test"), P("pure", "test")),
        "honest_test_vs_C3_test": same_maps(P("honest", "test"), P("C3", "test")),
        "honest_train_vs_pure_train": same_maps(P("honest", "train"), P("pure", "train")),
        "honest_train_vs_C3_train": same_maps(P("honest", "train"), P("C3", "train")),
    }
    out["boards_shared_between_sets"] = {
        "honest_train_in_honest_val": dup_maps(P("honest", "train"), P("honest", "val")),
        "honest_train_in_honest_test": dup_maps(P("honest", "train"), P("honest", "test")),
        "honest_train_in_C3_train": dup_maps(P("honest", "train"), P("C3", "train")),
        "C3_train_in_C3_test": dup_maps(P("C3", "train"), P("C3", "test")),
    }
    out["identical_games"] = {
        "honest_train_vs_C3_train": dup_rows(P("honest", "train"), P("C3", "train")),
        "honest_test_vs_C3_test": dup_rows(P("honest", "test"), P("C3", "test")),
        "honest_test_vs_pure_test": dup_rows(P("honest", "test"), P("pure", "test")),
        "honest_train_vs_honest_val": dup_rows(P("honest", "train"), P("honest", "val")),
    }
    return out


# ------------------------------------------------------------------ 2. simple features
def feats(path):
    d = np.load(path)
    ln, rw = side(path, "traj_len"), side(path, "total_rew")
    visited = (d[:, 0] > 0).reshape(len(d), -1).sum(1).astype(np.float32)
    return np.stack([ln, rw, visited, ln / np.maximum(visited, 1)], 1)


def simple():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = {}
    fh_tr, fh_te = feats(P("honest", "train")), feats(P("honest", "test"))
    for c in ("pure", "C0", "C1", "C2", "C3"):
        fc_te = feats(P(c, "test"))
        row = {
            "length_only": metrics(-fc_te[:, 0], -fh_te[:, 0]),
            "reward_only": metrics(fc_te[:, 1], fh_te[:, 1]),
            "cells_visited_only": metrics(-fc_te[:, 2], -fh_te[:, 2]),
        }
        if c != "C0":
            fc_tr = feats(P(c, "train"))
            X = np.concatenate([fh_tr, fc_tr])
            y = np.concatenate([np.zeros(len(fh_tr)), np.ones(len(fc_tr))])
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
            row["logreg_len_rew_cells"] = metrics(lr.decision_function(fc_te), lr.decision_function(fh_te))
            gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05).fit(X, y)
            row["boosted_trees_len_rew_cells"] = metrics(gb.decision_function(fc_te), gb.decision_function(fh_te))
            if c in ("pure", "C3") and not QUICK:
                mh, mc = np.load(P("honest", "train")), np.load(P(c, "train"))
                Xm = np.concatenate([mh, mc]).reshape(len(mh) + len(mc), -1)
                gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(Xm, y)
                th = np.load(P("honest", "test")).reshape(-1, Xm.shape[1])
                tc = np.load(P(c, "test")).reshape(-1, Xm.shape[1])
                row["boosted_trees_on_flat_map"] = metrics(gbm.decision_function(tc), gbm.decision_function(th))
        out[c] = row
    return out


# ------------------------------------------------------------------ 3. saved detectors
def load_det(path):
    m = ItemFarmAntiCheater(grid_size=11, features_dim=64)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck:
        ck = ck["state_dict"]
    m.load_state_dict(ck)
    return m.eval()


def logits(m, path):
    x = torch.from_numpy(np.load(path).astype(np.float32))
    with torch.no_grad():
        return torch.cat([m(x[i:i + 1024]).reshape(-1) for i in range(0, len(x), 1024)]).numpy()


def bce(s, label):
    s = torch.from_numpy(np.asarray(s, dtype=np.float32))
    return float(nn.functional.binary_cross_entropy_with_logits(s, torch.full_like(s, float(label))))


def saved():
    out = {}
    for k in (0, 1, 2, 3):
        m = load_det(f"{R}/round_{k}/detector.ckpt")
        ch = "pure" if k == 0 else f"C{k}"
        row = {}
        for split in ("train", "val", "test"):
            sh, sc = logits(m, P("honest", split)), logits(m, P(ch, split))
            row[split] = {
                **metrics(sc, sh),
                "loss": round((bce(sh, 0) + bce(sc, 1)) / 2, 4),
                "p_cheat_on_honest": round(float((1 / (1 + np.exp(-sh))).mean()), 4),
                "p_cheat_on_cheater": round(float((1 / (1 + np.exp(-sc))).mean()), 4),
            }
        out[f"D{k}_vs_{ch}"] = row
    # every saved epoch of round 3's detector: memorising shows as train going up, test not
    per_epoch = {}
    cks = sorted(glob.glob(f"{R}/round_3/detector_train/**/*.ckpt", recursive=True))
    for ckp in cks:
        base = os.path.basename(ckp)
        try:
            ep = int(base.split("epoch=")[1].split("-")[0])
        except Exception:
            continue
        if ep not in (0, 1, 2, 4, 7, 10, 14):
            continue
        m = load_det(ckp)
        row = {}
        for split in ("train", "val", "test"):
            sh, sc = logits(m, P("honest", split)), logits(m, P("C3", split))
            row[split] = {"ap": metrics(sc, sh)["ap"], "loss": round((bce(sh, 0) + bce(sc, 1)) / 2, 4)}
        per_epoch[ep] = row
    out["D3_training_by_epoch_vs_C3"] = per_epoch
    out["D3_ckpt_files_found"] = len(cks)
    return out


# ------------------------------------------------------------------ 4. retraining on saved games
class Net(nn.Module):
    def __init__(self, extra=0):
        super().__init__()
        base = ItemFarmAntiCheater(grid_size=11, features_dim=64)
        self.cnn = base.cnn
        self.extra = extra
        if extra:
            n_flat = base.mlp[0].in_features
            self.mlp = nn.Sequential(
                nn.Linear(n_flat + extra, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
            )
        else:
            self.mlp = base.mlp

    def forward(self, x, f=None):
        h = self.cnn(x)
        if self.extra:
            h = torch.cat([h, f], 1)
        return self.mlp(h).squeeze(1)


def d4(x):
    """All 8 turns and flips of a batch of maps: (8, N, 2, 11, 11)."""
    outs = []
    for k in range(4):
        r = torch.rot90(x, k, (2, 3))
        outs += [r, torch.flip(r, (3,))]
    return torch.stack(outs)


def scalar_feats(path, n=None):
    ln, rw = side(path, "traj_len"), side(path, "total_rew")
    f = np.stack([ln / 100.0, rw / 5.0], 1).astype(np.float32)
    return torch.from_numpy(f[:n] if n else f)


def load_x(path, n=None):
    d = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.asarray(d[:n] if n else d).astype(np.float32))


def fit(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg.get("seed", 0))
    rng = np.random.default_rng(cfg.get("seed", 0))
    t0 = time.time()
    nh = cfg["n_honest"]
    xs, fs, ys = [load_x(P("honest", "train"), nh)], [scalar_feats(P("honest", "train"), nh)], [torch.zeros(nh)]
    for name, n in cfg["cheat"]:
        p = P(name, "train")
        full = np.load(p, mmap_mode="r")
        if cfg.get("subsample") and n < len(full):
            idx = np.sort(rng.choice(len(full), n, replace=False))
            xs.append(torch.from_numpy(np.asarray(full[idx]).astype(np.float32)))
            fs.append(scalar_feats(p)[idx])
        else:
            xs.append(load_x(p, n))
            fs.append(scalar_feats(p, n))
        ys.append(torch.ones(len(xs[-1])))
    x, f, y = torch.cat(xs), torch.cat(fs), torch.cat(ys)
    n_pos, n_neg = float(y.sum()), float(len(y) - y.sum())
    w = torch.where(y > 0, torch.tensor(n_neg / n_pos), torch.tensor(1.0)) if cfg.get("balance") else torch.ones(len(y))
    vc = cfg["val"]
    xv = torch.cat([load_x(P("honest", "val")), load_x(P(vc, "val"))])
    fv = torch.cat([scalar_feats(P("honest", "val")), scalar_feats(P(vc, "val"))])
    yv = torch.cat([torch.zeros(len(xv) - len(load_x(P(vc, "val")))), torch.ones(len(load_x(P(vc, "val"))))])
    extra = 2 if cfg.get("feats") else 0
    net = Net(extra)
    if cfg.get("init"):
        ck = torch.load(cfg["init"], map_location="cpu", weights_only=False)["state_dict"]
        net.load_state_dict(ck, strict=False)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    xa = d4(x) if cfg.get("aug") else None
    bs, N = cfg["batch"], len(x)
    best = (1e9, -1, None)
    tr_curve, va_curve = [], []
    for ep in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(N)
        tot, cnt = 0.0, 0
        for i in range(0, N - bs + 1, bs):
            b = perm[i:i + bs]
            xb = xa[torch.randint(0, 8, (len(b),)), b] if xa is not None else x[b]
            out = net(xb, f[b] if extra else None)
            loss = (nn.functional.binary_cross_entropy_with_logits(out, y[b], reduction="none") * w[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            cnt += len(b)
        net.eval()
        with torch.no_grad():
            vl = float(nn.functional.binary_cross_entropy_with_logits(net(xv, fv if extra else None), yv))
        tr_curve.append(round(tot / cnt, 4))
        va_curve.append(round(vl, 4))
        if vl < best[0]:
            best = (vl, ep, {k: v.clone() for k, v in net.state_dict().items()})
    last_state = {k: v.clone() for k, v in net.state_dict().items()}

    def test(state, keep=False):
        net.load_state_dict(state)
        net.eval()
        res, kept = {}, None
        with torch.no_grad():
            sh = net(load_x(P("honest", "test")), scalar_feats(P("honest", "test")) if extra else None).numpy()
            for c in cfg["test"]:
                sc = net(load_x(P(c, "test")), scalar_feats(P(c, "test")) if extra else None).numpy()
                res[c] = metrics(sc, sh)
                if keep and c == cfg["val"]:
                    kept = {"honest": sh.tolist(), "cheater": sc.tolist()}
        return res, kept

    res_best, kept = test(best[2], keep=cfg.get("keep_logits", False))
    res_last, _ = test(last_state)
    return {
        "name": cfg["name"], "games_honest": nh, "games_cheater": int(n_pos), "batch": bs, "lr": cfg["lr"],
        "epochs": cfg["epochs"], "best_epoch": best[1], "best_val_loss": round(best[0], 4),
        "train_loss": tr_curve, "val_loss": va_curve,
        "test_at_best_epoch": res_best, "test_at_last_epoch": res_last,
        "seconds": round(time.time() - t0), "logits": kept,
    }


def configs():
    tests = ["C3", "C2", "C1", "C0", "pure"]
    cs = []
    sizes = [1250, 2500, 5000, 10000]
    for n in sizes:
        cs.append(dict(name=f"C3_paper_settings_N{n}", n_honest=n, cheat=[("C3", n)], val="C3", test=tests,
                       batch=8, lr=3e-4, epochs=15))
        for seed in (0, 1):
            cs.append(dict(name=f"C3_big_batch_N{n}_s{seed}", n_honest=n, cheat=[("C3", n)], val="C3", test=tests,
                           batch=128, lr=1e-3, wd=1e-4, epochs=40, seed=seed))
        cs.append(dict(name=f"pure_big_batch_N{n}", n_honest=n, cheat=[("pure", n)], val="pure", test=["pure", "C3"],
                       batch=128, lr=1e-3, wd=1e-4, epochs=40))
    cs.append(dict(name="C3_turns_and_flips", n_honest=10000, cheat=[("C3", 10000)], val="C3", test=tests,
                   batch=128, lr=1e-3, wd=1e-4, epochs=80, aug=True, keep_logits=True))
    cs.append(dict(name="C3_plus_length_and_reward", n_honest=10000, cheat=[("C3", 10000)], val="C3", test=tests,
                   batch=128, lr=1e-3, wd=1e-4, epochs=40, feats=True))
    cs.append(dict(name="C3_turns_flips_plus_length_reward", n_honest=10000, cheat=[("C3", 10000)], val="C3",
                   test=tests, batch=128, lr=1e-3, wd=1e-4, epochs=80, aug=True, feats=True, keep_logits=True))
    cs.append(dict(name="round3_as_the_loop_did_it", n_honest=10000,
                   cheat=[("C3", 5000), ("pure", 1667), ("C1", 1667), ("C2", 1666)], subsample=True, val="C3",
                   test=tests, batch=8, lr=3e-4, epochs=15, init=f"{R}/round_2/detector.ckpt"))
    cs.append(dict(name="round3_mix_from_scratch", n_honest=10000,
                   cheat=[("C3", 5000), ("pure", 1667), ("C1", 1667), ("C2", 1666)], subsample=True, val="C3",
                   test=tests, batch=8, lr=3e-4, epochs=15))
    cs.append(dict(name="all_mixed_cheaters_30k_turns_flips", n_honest=10000,
                   cheat=[("C1", 10000), ("C2", 10000), ("C3", 10000)], val="C3", test=tests,
                   batch=128, lr=1e-3, wd=1e-4, epochs=60, aug=True, balance=True))
    cs.append(dict(name="pure_turns_and_flips", n_honest=10000, cheat=[("pure", 10000)], val="pure",
                   test=["pure", "C3"], batch=128, lr=1e-3, wd=1e-4, epochs=80, aug=True))
    cs.append(dict(name="pure_40k_turns_flips", n_honest=10000, cheat=[("pure", 10000), ("matched", 30000)],
                   val="pure", test=["pure", "C3"], batch=128, lr=1e-3, wd=1e-4, epochs=60, aug=True, balance=True))
    if QUICK:
        cs = cs[:2]
        for c in cs:
            c["epochs"] = 2
    return cs


def many_games(lg, seed=0):
    """Score a player on the mean over n of their games instead of one game."""
    rng = np.random.default_rng(seed)
    h, c = np.asarray(lg["honest"]), np.asarray(lg["cheater"])
    out = {}
    for n in (1, 3, 5, 10, 20, 50):
        sh = h[rng.integers(0, len(h), (4000, n))].mean(1)
        sc = c[rng.integers(0, len(c), (4000, n))].mean(1)
        out[n] = metrics(sc, sh)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"run": R, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def dump():
        with open(os.path.join(OUT, "out.json"), "w") as fh:
            json.dump(res, fh, indent=1)

    for key, fn in (("sanity", sanity), ("simple_features", simple), ("saved_detectors", saved)):
        try:
            res[key] = fn()
        except Exception as e:  # keep going, a failed part is reported as such
            res[key] = {"error": repr(e)}
        say(key, "done")
        dump()
    m3 = load_det(f"{R}/round_3/detector.ckpt")
    res["many_games_per_player"] = {
        "D3_as_trained": many_games({"honest": logits(m3, P("honest", "test")), "cheater": logits(m3, P("C3", "test"))})
    }
    dump()

    from concurrent.futures import ProcessPoolExecutor, as_completed
    cs = configs()
    cs.sort(key=lambda c: -(c["epochs"] * (c["n_honest"] + sum(n for _, n in c["cheat"])) / c["batch"]))
    res["retrain"] = {}
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=int(os.environ.get("DIAG_WORKERS", "8")), mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(fit, c): c["name"] for c in cs}
        for fu in as_completed(futs):
            name = futs[fu]
            try:
                r = fu.result()
                lg = r.pop("logits")
                if lg:
                    res["many_games_per_player"][name] = many_games(lg)
                res["retrain"][name] = r
                first = next(iter(r["test_at_best_epoch"].items()))
                say(name, "best epoch", r["best_epoch"], "of", r["epochs"], "val", r["best_val_loss"],
                    "test", first[0], first[1]["ap"], "last-epoch", r["test_at_last_epoch"][first[0]]["ap"],
                    f"{r['seconds']}s")
            except Exception as e:
                res["retrain"][name] = {"error": repr(e)}
                say(name, "FAILED", repr(e))
            dump()
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["seconds"] = round(time.time() - T0)
    dump()
    say("all done")


if __name__ == "__main__":
    main()
