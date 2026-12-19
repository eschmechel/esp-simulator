"""Cheap tests of four ways to stop the self-play detector narrowing.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

The rerun's last detector (D3) scored below its D0 on every unseen cheat type. D0 saw 40,000
plain-cheater games; D3 saw 20,000 games of the round 3 cheater and 6,666 each of the plain
cheater and the round 1 and 2 cheaters. Each test here makes new detectors from saved games
(plus, for `varied`, new games from untrained cheat variants) and scores them on the same
test games as unseen_test.py. No cheater is trained and no self-play round is run.

  ensemble  D0 and D3 scored together, no training: the higher of the two probabilities,
            their mean, and "flag if either flags" with each detector's score first turned
            into its false-flag rate on the honest validation games
  replay    D3 again from a fresh start on other mixes of the saved games: even shares of
            the plain cheater and the three round cheaters, and every saved game
  anchor    D3's own games, but training starts from D0's weights and is pulled back toward
            them with a penalty of lam * |w - w_D0|^2, at three strengths
  varied    new games from untrained variants (the honest agent with a 3x3 or 9x9 see-through
            window, and the toggle cheater at 75%), added to D3's games, and added to the
            plain cheater's games with no self-play cheaters. The tested types (5x5, 7x7,
            toggle 25% and 50%) stay out of training

Writes `<out_dir>/<part>.json` and the new detectors. Reads the run and the unseen test's
folder, writes only under `--out_dir`.

    python narrow_test.py --part replay --run_dir /vol/runs/final_fix_s0 \
        --unseen /vol/unseen/final_fix_s0 --out_dir /vol/narrow/final_fix_s0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, os.environ.get("NARROW_LIB", HERE), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import fix_detector as fd  # noqa: E402

VARIED = [  # name, player settings, first train seed, first val seed
    ("partial3_untrained", {"kind": "partial", "radius": 1}, 7_000_000, 7_100_000),
    ("partial9_untrained", {"kind": "partial", "radius": 4}, 7_010_000, 7_101_000),
    ("toggle75", {"kind": "toggle", "share": 0.75}, 7_020_000, 7_102_000),
]


def say(text: str) -> None:
    print(f"[narrow] {time.strftime('%H:%M:%S')} {text}", flush=True)


from partb_stats import average_precision as fast_ap  # noqa: E402 - tie-safe AP (Dec 18 audit)


def concat_val(paths: list[str], out: str) -> str:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, np.concatenate([np.load(p) for p in paths]))
    return out


def fit_anchor(honest, cheat, val_honest, val_cheat, out_path, grid, epochs, seed, threads, label, init_path, lam):
    """fix_detector.fit, but from the weights in `init_path` with a pull back toward them."""
    from esp_simulator.models.item_farm import ItemFarmAntiCheater

    torch.set_num_threads(max(1, threads))
    torch.manual_seed(seed)
    t0 = time.time()
    xh, xc = fd.take(honest), fd.take(cheat)
    x = torch.cat([xh, xc])
    y = torch.cat([torch.zeros(len(xh)), torch.ones(len(xc))])
    w = torch.where(y > 0, torch.tensor(len(xh) / len(xc)), torch.tensor(1.0))
    xvh, xvc = fd.take([(val_honest, None)]), fd.take([(val_cheat, None)])
    xv, yv = torch.cat([xvh, xvc]), torch.cat([torch.zeros(len(xvh)), torch.ones(len(xvc))])
    net = ItemFarmAntiCheater(grid_size=grid, features_dim=64)
    ck = torch.load(init_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
    ref = [p.detach().clone() for p in net.parameters()]
    ref_norm = float(torch.sqrt(sum((r ** 2).sum() for r in ref)))
    opt = torch.optim.Adam(net.parameters(), lr=fd.RECIPE["lr"], weight_decay=0.0)
    bs, n = min(fd.RECIPE["batch"], len(x)), len(x)
    best = (1e9, -1, None, 0.0)
    va_curve, drift_curve = [], []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            bce = (nn.functional.binary_cross_entropy_with_logits(net(fd.turn_flip(x[b])), y[b], reduction="none") * w[b]).mean()
            pull = sum(((p - r) ** 2).sum() for p, r in zip(net.parameters(), ref))
            opt.zero_grad()
            (bce + lam * pull).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(nn.functional.binary_cross_entropy_with_logits(
                torch.cat([net(xv[i:i + 2048]) for i in range(0, len(xv), 2048)]), yv))
            drift = float(torch.sqrt(sum(((p - r) ** 2).sum() for p, r in zip(net.parameters(), ref)))) / ref_norm
        va_curve.append(round(vl, 4))
        drift_curve.append(round(drift, 4))
        if vl < best[0]:
            best = (vl, ep, {k: v.clone() for k, v in net.state_dict().items()}, drift)
        print(f"[fixdet] {label}: pass {ep + 1} of {epochs}, val loss {va_curve[-1]}, drift from D0 {drift:.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"state_dict": best[2]}, out_path + ".tmp")
    os.replace(out_path + ".tmp", out_path)
    return {"best_epoch": best[1], "best_val_loss": float(best[0]), "val_loss_by_epoch": va_curve,
            "drift_by_epoch": drift_curve, "drift_at_best": round(best[3], 4), "lam": lam, "init": init_path,
            "epochs_run": epochs, "seconds": round(time.time() - t0, 1), "games_honest": len(xh), "games_cheater": len(xc),
            "honest_files": [[p, k] for p, k in honest], "cheater_files": [[p, k] for p, k in cheat]}


def main() -> None:
    ap = argparse.ArgumentParser("Cheap tests of four ways to stop the detector narrowing")
    ap.add_argument("--part", choices=["replay", "anchor", "varied"], required=True,
                    help="replay also holds the ensemble, which needs no training")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--unseen", required=True, help="folder of unseen_test.py for this run")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--varied_games", type=int, default=10000)
    ap.add_argument("--varied_val", type=int, default=1000)
    ap.add_argument("--lams", default="0.001,0.01,0.1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cut", type=int, default=0, help="trial runs: use at most this many games per file")
    a = ap.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)
    t0 = time.time()
    threads = int(os.environ.get("FIX_DET_THREADS", "8"))

    lp, mp_ = os.path.join(a.run_dir, "league.json"), os.path.join(a.unseen, "unseen_metrics.json")
    if not (os.path.exists(lp) and os.path.exists(mp_)):
        say("the run or its unseen test is not in this machine's view of storage")
        sys.exit(75)
    with open(lp) as f:
        lg = json.load(f)
    with open(mp_) as f:
        um = json.load(f)
    grid = lg["env"]["grid_size"]
    ch = {c["name"]: c for c in lg["cheaters"]}
    det = {d["name"]: d for d in lg["detectors"]}
    hon = lg["honest"]
    sets = {n: v["test"] for n, v in um["cheaters"].items()}
    groups = {n: v["group"] for n, v in um["cheaters"].items()}
    new_sets = [n for n in sets if groups[n] == "new"]
    os.makedirs(a.out_dir, exist_ok=True)

    def cut(files: list) -> list:
        return [(p, min(k, a.cut) if a.cut else k) for p, k in files]

    def tr(name: str, n: int) -> list:
        return cut(fd.spread(fd.train_files(ch[name]), n))

    def honest_side(n: int) -> list:
        return cut(fd.spread(fd.train_files(hon), n))

    def logits(path: str) -> dict:
        out = {"honest": fd.scores(path, hon["data"]["test"], grid), "honest_val": fd.scores(path, hon["data"]["val"], grid)}
        for n, p in sets.items():
            out[n] = fd.scores(path, p, grid)
        return out

    refs = {"D0": logits(det["D0"]["path"]), "D3": logits(det["D3"]["path"])}
    y_cache: dict = {}

    def labels(nc: int, nh: int) -> np.ndarray:
        if (nc, nh) not in y_cache:
            y_cache[(nc, nh)] = np.concatenate([np.ones(nc), np.zeros(nh)])
        return y_cache[(nc, nh)]

    def evaluate(cand: dict) -> dict:
        """Per test set: AP, share caught over 20 games at 1% false flags, AP minus D0 and minus D3."""
        rng = np.random.default_rng(0)
        nh = len(cand["honest"])
        d = {r: {n: np.empty(a.reps) for n in sets} for r in refs}
        for i in range(a.reps):
            ih = rng.integers(0, nh, nh)
            for n in sets:
                nc = len(cand[n])
                ic = rng.integers(0, nc, nc)
                yy = labels(nc, nh)
                mine = fast_ap(yy, np.concatenate([cand[n][ic], cand["honest"][ih]]))
                for r in refs:
                    d[r][n][i] = mine - fast_ap(yy, np.concatenate([refs[r][n][ic], refs[r]["honest"][ih]]))
        out = {"sets": {}}
        for n in sets:
            yy = labels(len(cand[n]), nh)
            mine = fast_ap(yy, np.concatenate([cand[n], cand["honest"]]))
            row = {"ap": round(mine, 4),
                   "caught20": fd.many_games(cand["honest"], cand[n])["20"]["tpr_at_fpr01"]}
            for r in refs:
                full = mine - fast_ap(yy, np.concatenate([refs[r][n], refs[r]["honest"]]))
                lo, hi = np.percentile(d[r][n], [2.5, 97.5])
                row[f"minus_{r}"] = {"diff": round(full, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
            out["sets"][n] = row
        for r in refs:
            m = np.mean([d[r][n] for n in new_sets], axis=0)
            lo, hi = np.percentile(m, [2.5, 97.5])
            out[f"new_types_mean_minus_{r}"] = {
                "diff": round(float(np.mean([out["sets"][n][f"minus_{r}"]["diff"] for n in new_sets])), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)]}
        out["new_types_mean_ap"] = round(float(np.mean([out["sets"][n]["ap"] for n in new_sets])), 4)
        return out

    results = {"refs": {r: evaluate(refs[r]) for r in refs}, "candidates": {}, "training": {}}

    def add(name: str, cand: dict, train: dict | None = None) -> None:
        results["candidates"][name] = evaluate(cand)
        if train is not None:
            results["training"][name] = train
        e = results["candidates"][name]
        say(f"scored {name}: new types mean AP {e['new_types_mean_ap']}, minus D0 {e['new_types_mean_minus_D0']}, "
            f"minus D3 {e['new_types_mean_minus_D3']}")

    def train_and_add(name: str, cheat: list, val_paths: list[str], seed: int = 3) -> None:
        n_c = sum(k for _, k in cheat)
        honest = honest_side(min(n_c, 40000))
        val = concat_val(val_paths, os.path.join(a.out_dir, "val", f"{name}_val.npy")) if len(val_paths) > 1 else val_paths[0]
        path = os.path.join(a.out_dir, f"{name}.ckpt")
        say(f"training {name}: {sum(k for _, k in honest)} honest vs {n_c} cheater-side games")
        info = fd.fit(honest, cheat, hon["data"]["val"], val, path, grid, a.epochs, seed, threads, name)
        add(name, logits(path), {k: v for k, v in info.items() if k != "train_loss_by_epoch"})

    d3_cheat = cut([(p, k) for p, k in det["D3"]["train"]["cheater_files"]])
    round_vals = [ch[c]["data"]["val"] for c in ("C1", "C2", "C3")]

    if a.part == "replay":
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))  # noqa: E731
        p0 = {k: sig(v) for k, v in refs["D0"].items()}
        p3 = {k: sig(v) for k, v in refs["D3"].items()}
        add("ens_max_prob", {k: np.maximum(p0[k], p3[k]) for k in p0})
        add("ens_mean_prob", {k: (p0[k] + p3[k]) / 2 for k in p0})
        # "Flag if either flags": a game's score is how rare it is among honest validation games,
        # by the detector that finds it rarer.
        h0, h3 = np.sort(refs["D0"]["honest_val"]), np.sort(refs["D3"]["honest_val"])
        rare = lambda s, h: np.searchsorted(h, s, side="left") / len(h) + 1e-6 * sig(s)  # noqa: E731
        add("ens_either_flags", {k: np.maximum(rare(refs["D0"][k], h0), rare(refs["D3"][k], h3)) for k in p0})
        vals = [ch["pure"]["data"]["val"]] + round_vals
        train_and_add("replay_even", tr("pure", 10000) + tr("C1", 10000) + tr("C2", 10000) + tr("C3", 10000), vals)
        train_and_add("replay_all", tr("pure", 40000) + tr("C1", 20000) + tr("C2", 20000) + tr("C3", 20000), vals)

    if a.part == "anchor":
        honest = honest_side(sum(k for _, k in d3_cheat))
        for lam in [float(v) for v in a.lams.split(",")]:
            name = f"anchor_{lam:g}"
            path = os.path.join(a.out_dir, f"{name}.ckpt")
            say(f"training {name}: D3's games, from D0's weights, pull {lam:g}")
            info = fit_anchor(honest, d3_cheat, hon["data"]["val"], ch["C3"]["data"]["val"], path, grid, a.epochs, 3,
                              threads, name, det["D0"]["path"], lam)
            add(name, logits(path), info)

    if a.part == "varied":
        import unseen_gen

        init = ch["pure"]["path"]
        tj = os.path.join(a.unseen, "partial5", "train.json")
        if os.path.exists(tj):
            with open(tj) as f:
                init = json.load(f)["init"]
        base = {"env": lg["env"], "radius": 2, "share": 0.25, "block": 10, "plain_kind": "cheater", "cheater": ""}
        n_tr = min(a.varied_games, a.cut) if a.cut else a.varied_games
        n_va = min(a.varied_val, a.cut) if a.cut else a.varied_val
        var_train, var_val, metas = [], [], {}
        for name, job, s_tr, s_va in VARIED:
            job = dict(base, **job)
            if job["kind"] == "toggle":
                job.update(policy=hon["path"], cheater=ch["pure"]["path"])
            else:
                job.update(policy=init)
            for split, s0, n, keep in (("train", s_tr, n_tr, var_train), ("val", s_va, n_va, var_val)):
                out = os.path.join(a.out_dir, "data", f"{name}_{split}.npy")
                if not (os.path.exists(out) and fd.rows(out) == n):
                    metas[f"{name}_{split}"] = unseen_gen.generate(job, list(range(s0, s0 + n)), out, a.workers)
                keep.append(out)
        results["varied_games"] = metas
        say(f"finished: games ({time.time() - t0:.0f}s)")
        extra = [(p, n_tr) for p in var_train]
        train_and_add("varied_with_selfplay", d3_cheat + extra, [ch["C3"]["data"]["val"]] + var_val)
        train_and_add("varied_no_selfplay", tr("pure", 40000) + extra, [ch["pure"]["data"]["val"]] + var_val)

    results.update(part=a.part, run=a.run_dir, seconds=round(time.time() - t0, 1), new_types=new_sets,
                   what="AP per game on the unseen test's sets. minus_D0 and minus_D3 are AP differences with a "
                        "bootstrap interval over games. caught20 is the share of cheaters caught at 1% false "
                        "flags when a player is judged on 20 games.")
    path = os.path.join(a.out_dir, f"{a.part}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(results, f, indent=1)
    os.replace(path + ".tmp", path)

    cols = new_sets + [n for n in ("own_pure", "own_C3") if n in sets]
    print(f"\n[narrow] AP per game. {'detector':<22}" + "".join(f"{c[:11]:>12}" for c in cols) + f"{'new mean':>10}{'vs D0':>8}{'vs D3':>8}")
    rows = [(r, results["refs"][r]) for r in refs] + list(results["candidates"].items())
    for name, e in rows:
        print(f"[narrow]              {name:<22}" + "".join(f"{e['sets'][c]['ap']:>12.3f}" for c in cols)
              + f"{e['new_types_mean_ap']:>10.3f}{e['new_types_mean_minus_D0']['diff']:>+8.3f}{e['new_types_mean_minus_D3']['diff']:>+8.3f}")
    print(f"[narrow] wrote {path}")
    print("[narrow] all steps finished", flush=True)


if __name__ == "__main__":
    main()
