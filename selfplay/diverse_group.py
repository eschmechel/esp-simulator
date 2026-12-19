"""A group of cheaters rewarded to play differently from each other, and a detector trained on the group.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Self-play trains one cheater after another, each to look honest to the newest detector. This
script asks a different question: what if the cheaters are only pushed apart from each other,
with no detector in the loop, and one detector is trained on the whole group afterwards? The
budget matches the self-play run: members x phases x steps = 3 x 2 x 1,000,000 cheater steps
against 3 rounds x 2,000,000.

Every member starts from the league's C0 (the paper's mixed agent: a new gate over the frozen
cheater and honest policies, starting near one third cheater, so not the plain cheater) and trains with the same script and
the same penalty form as a self-play cheater (train_adversarial_agent.py --mixed, reward minus
adv_coef x softplus(logit) at the end of a game). Only the frozen network behind the logit differs:

  phase 1   A network with random weights, a different one per member, rescaled so that the plain
            cheater's games score mean 2, spread 2. Three identical copies cannot be told apart, so
            a classifier has nothing to learn yet. A random direction per member breaks the tie.
  phase 2+  A classifier fitted on fresh games: this member's own games against the games of
            the other members and of the plain cheater. The logit says "looks like one of the
            others", so the member is paid for games that only it would play.

Then the group detector: the fixed recipe (fix_detector.fit), honest games against equal
shares of the plain cheater and each member, as many games as the self-play run's last detector
saw. It is scored next to the run's own detectors on test games of every cheater it can find:
the self-play cheaters (unseen for the group detector), the members (unseen for the self-play
detectors) and the unseen sets of the other tests.

    python diverse_group.py --run_dir /vol/runs/final_fix_s0 --out_dir /vol/diverse/final_fix_s0 \
        --unseen /vol/unseen/final_fix_s0 /vol/sweep/final_fix_s0/data

Every finished part is kept and reused when the job runs again. Last line: "[diverse] all steps finished".
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import threading
import time
import zipfile

sys.path.insert(0, os.environ.get("SELFPLAY_REPO", "/app"))
sys.path.insert(0, os.environ.get("DIVERSE_LIB", os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from esp_simulator.models.item_farm import ItemFarmAntiCheater  # noqa: E402
from selfplay import common as C  # noqa: E402

import fix_detector as F  # noqa: E402
import train_resume as T  # noqa: E402

SEED_BASE = 20_000_000
BLOCK = 100_000
SIDES = ["", "_traj_len", "_total_rew"]


def say(text: str) -> None:
    print(f"[diverse] {text}", flush=True)


def zip_ok(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def data_ok(path: str, games: int) -> bool:
    try:
        return all(len(np.load(path.replace(".npy", f"{s}.npy"), mmap_mode="r")) == games for s in SIDES)
    except Exception:
        return False


def save_json(path: str, obj) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def concat(files: list[tuple[str, int]], out: str) -> str:
    """The first n games of each file in one file, for a validation set with several sources."""
    for s in SIDES:
        np.save(out.replace(".npy", f"{s}.npy") + ".tmp.npy",
                np.concatenate([np.load(p.replace(".npy", f"{s}.npy"), mmap_mode="r")[:n] for p, n in files]))
        os.replace(out.replace(".npy", f"{s}.npy") + ".tmp.npy", out.replace(".npy", f"{s}.npy"))
    return out


def random_direction(path: str, grid: int, seed: int, ref_games: str, mean: float, std: float) -> dict:
    """A network with random weights, rescaled on the plain cheater's games."""
    torch.manual_seed(seed)
    net = ItemFarmAntiCheater(grid_size=grid, features_dim=64)
    net.eval()
    x = F.take([(ref_games, 2000)])
    with torch.no_grad():
        z = net(x)
        m, s = float(z.mean()), float(z.std())
        scale = std / max(s, 1e-6)
        last = net.mlp[-1]
        last.weight.mul_(scale)
        last.bias.copy_((last.bias - m) * scale + mean)
        z2 = net(x)
    torch.save({"state_dict": net.state_dict()}, path + ".tmp")
    os.replace(path + ".tmp", path)
    return {"raw_mean": m, "raw_std": s, "mean": float(z2.mean()), "std": float(z2.std())}


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]), np.concatenate([pos, neg])))


def main() -> None:
    p = argparse.ArgumentParser("group of cheaters rewarded to differ")
    p.add_argument("--run_dir", required=True, help="self-play run: league, honest agent, C0, detectors, test games")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--unseen", nargs="*", default=[], help="folders with <name>_test.npy games of other cheaters")
    p.add_argument("--also", nargs="*", default=[], help="more detectors to score, as name=path")
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--phases", type=int, default=2)
    p.add_argument("--steps", type=int, default=1_000_000, help="cheater steps per member per phase")
    p.add_argument("--adv_coef", type=float, default=0.3)
    p.add_argument("--num_processes", type=int, default=4)
    p.add_argument("--n_steps", type=int, default=2048)
    p.add_argument("--games_fit", type=int, default=4000, help="fresh games per member for a phase's classifiers")
    p.add_argument("--games_fit_val", type=int, default=1000)
    p.add_argument("--games_train", type=int, default=10000, help="games per group cheater for the group detector")
    p.add_argument("--games_val", type=int, default=2000)
    p.add_argument("--cls_epochs", type=int, default=15)
    p.add_argument("--det_epochs", type=int, default=40)
    p.add_argument("--fits", type=int, default=3, help="group detectors fitted, each from another start")
    p.add_argument("--rand_mean", type=float, default=2.0)
    p.add_argument("--rand_std", type=float, default=2.0)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test_cut", type=int, default=0, help="score only the first n test games (trials)")
    a = p.parse_args()
    try:  # what ran, with which settings, on what (Dec 18 audit)
        if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        import partb_stats as _PS
        _PS.write_run_config(a.out_dir, __file__, vars(a))
    except Exception as _e:  # noqa: BLE001 - the run goes on, but say so loudly
        print(f"[run_config] NOT WRITTEN: {_e!r}", flush=True)

    run_dir, out = os.path.abspath(a.run_dir), os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    league = C.load_league(run_dir)
    env, grid = league["env"], league["env"]["grid_size"]
    threads = int(os.environ.get("FIX_DET_THREADS", "8"))
    # C0 is the mixed agent the trainer starts from (a gate over cheater and honest, about one third
    # cheater at the start). The plain cheater's own training games are filed under "pure".
    c0 = next(c for c in league["cheaters"] if c["name"] == "C0")
    pure = next(c for c in league["cheaters"] if c["name"] == "pure")
    honest = league["honest"]
    te = tuple(league["seed_ranges"]["test"])
    names = [f"G{k}" for k in range(1, a.members + 1)]
    settings = {k: getattr(a, k) for k in ("members", "phases", "steps", "adv_coef", "num_processes", "n_steps",
                                             "games_fit", "games_fit_val", "games_train", "games_val", "seed")}
    sp = os.path.join(out, "settings.json")
    if os.path.exists(sp):
        if json.load(open(sp)) != settings:
            raise SystemExit(f"{out} was started with other settings; use another --out_dir")
    else:
        save_json(sp, settings)
    info = {"settings": settings, "phases": []}
    ip = os.path.join(out, "progress.json")
    if os.path.exists(ip):
        info = json.load(open(ip))

    def games(path: str, policy: str, lo: int, n: int) -> str:
        if not data_ok(path, n):
            C.gen_data("mixed", policy, (lo, lo + n - 1), path, env, os.path.join(out, "logs", "gendata.log"), a.parallel)
            if not data_ok(path, n):
                raise RuntimeError(f"{path} does not hold {n} games")
            say(f"finished: {os.path.relpath(path, out)}, {n} games")
        return path

    per_iter = a.n_steps * a.num_processes
    iters = max(1, -(-a.steps // per_iter))
    base_cmd = [
        C.python(), C.script("train_adversarial_agent.py"), "--mixed", "--cls_type", league["cls_type"],
        "--accelerator", "cpu", "--num_processes", str(a.num_processes), "--n_steps", str(a.n_steps),
        "--adv_coef", str(a.adv_coef), "--checkpoint_normal", honest["path"],
    ] + C.env_flags(env)

    policy = {n: c0["path"] for n in names}
    for ph in range(1, a.phases + 1):
        pdir = os.path.join(out, f"phase_{ph}")
        os.makedirs(os.path.join(pdir, "logs"), exist_ok=True)
        rec = next((r for r in info["phases"] if r["phase"] == ph), None)
        if rec is None:
            rec = {"phase": ph, "members": {}}
            info["phases"].append(rec)
        # 1. The frozen network each member is pushed away from.
        cls = {}
        if ph == 1:
            for k, n in enumerate(names, 1):
                cls[n] = os.path.join(pdir, f"{n}_direction.ckpt")
                if not os.path.exists(cls[n]):
                    rec["members"].setdefault(n, {})["direction"] = random_direction(
                        cls[n], grid, a.seed * 1000 + 100 + k, pure["data"]["train"], a.rand_mean, a.rand_std)
            say("finished: phase 1 random directions")
        else:
            fit, val = {}, {}
            for k, n in enumerate(names, 1):
                lo = SEED_BASE + (ph * 10 + k) * BLOCK
                fit[n] = games(os.path.join(pdir, "data", f"{n}_fit.npy"), policy[n], lo, a.games_fit)
                val[n] = games(os.path.join(pdir, "data", f"{n}_val.npy"), policy[n], lo + a.games_fit, a.games_fit_val)
            for k, n in enumerate(names, 1):
                cls[n] = os.path.join(pdir, f"{n}_others.ckpt")
                if os.path.exists(cls[n]):
                    continue
                others = [m for m in names if m != n]
                share = a.games_fit // len(others)
                cheat = [(fit[m], share) for m in others] + [(pure["data"]["train"], share)]
                vfile = concat([(val[m], a.games_fit_val // len(others)) for m in others]
                               + [(pure["data"]["val"], a.games_fit_val // len(others))],
                               os.path.join(pdir, "data", f"{n}_others_val.npy"))
                r = F.fit([(fit[n], a.games_fit)], cheat, val[n], vfile, cls[n], grid, a.cls_epochs,
                          a.seed * 1000 + ph * 10 + k, threads, f"phase {ph} {n} against the others")
                own, oth = F.scores(cls[n], val[n], grid), F.scores(cls[n], vfile, grid)
                rec["members"].setdefault(n, {})["others_classifier"] = {
                    "best_val_loss": r["best_val_loss"], "best_epoch": r["best_epoch"],
                    "auroc_others_vs_own": round(auroc(oth, own), 4), "own_logit_mean": round(float(own.mean()), 3)}
                say(f"phase {ph}: {n} told from the others with AUROC {auroc(oth, own):.3f} before training")
                save_json(ip, info)
            say(f"finished: phase {ph} classifiers")
        save_json(ip, info)

        # 2. Train the members side by side.
        errors, results = [], {}

        def work(k: int, n: str) -> None:
            try:
                dst = os.path.join(pdir, f"{n}.zip")
                if zip_ok(dst):
                    results[n] = None
                    return
                tdir = os.path.join(pdir, f"{n}_train")
                ts = T.train(base_cmd, tdir, "cheater", iters, a.n_steps, a.num_processes,
                             a.seed * 1000 + ph * 10 + k, policy[n], cls[n], False,
                             os.path.join(pdir, "logs", f"{n}.log"), f"phase {ph} {n} training")
                shutil.copy(ts["c"], dst + ".tmp")
                os.replace(dst + ".tmp", dst)
                T.clean(ts, tdir)
                tr = {"steps": iters * per_iter, "seconds": ts["seconds"]}
                for tag, key in [("adversary/pred_cheater_mean", "pred"), ("rollout/ep_rew_mean", "train_reward"),
                                 ("rollout/ep_len_mean", "train_length")]:
                    tr[f"{key}_start"], tr[f"{key}_end"] = T.first_last(ts, tag)
                results[n] = tr
            except BaseException as e:  # noqa: BLE001
                errors.append(f"{n}: {type(e).__name__}: {e}")

        ths = [threading.Thread(target=work, args=(k, n)) for k, n in enumerate(names, 1)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        if errors:
            raise RuntimeError("; ".join(errors))
        for n in names:
            if results.get(n):
                rec["members"].setdefault(n, {})["train"] = results[n]
                r = results[n]
                say(f"phase {ph} {n}: P(penalised) {r['pred_start']} -> {r['pred_end']}, reward {r['train_reward_start']} -> {r['train_reward_end']}")
            policy[n] = os.path.join(pdir, f"{n}.zip")
        save_json(ip, info)
        say(f"finished: phase {ph} training")

    # 3. Games of the final members.
    fdir = os.path.join(out, "final")
    data = {}
    for k, n in enumerate(names, 1):
        lo = SEED_BASE + ((a.phases + 1) * 10 + k) * BLOCK
        dst = os.path.join(fdir, f"{n}.zip")
        if not zip_ok(dst):
            os.makedirs(fdir, exist_ok=True)
            shutil.copy(policy[n], dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        data[n] = {
            "train": games(os.path.join(fdir, "data", f"{n}_train.npy"), dst, lo, a.games_train),
            "val": games(os.path.join(fdir, "data", f"{n}_val.npy"), dst, lo + a.games_train, a.games_val),
            "test": games(os.path.join(fdir, "data", f"{n}_test.npy"), dst, te[0], te[1] - te[0] + 1),
        }

    # 4. The group detector: honest games against equal shares of the plain cheater and every member.
    cheat = F.spread(F.train_files(pure), a.games_train)
    for n in names:
        cheat.append((data[n]["train"], a.games_train))
    n_cheat = sum(k for _, k in cheat)
    hon = F.spread(F.train_files(honest), n_cheat)
    share = a.games_val // (a.members + 1)
    vfile = concat([(pure["data"]["val"], share)] + [(data[n]["val"], share) for n in names],
                   os.path.join(fdir, "data", "group_val.npy"))
    group = []
    fits = info.setdefault("group_fits", {})
    for i in range(a.fits):
        path = os.path.join(fdir, f"group_fit{i}.ckpt")
        if not os.path.exists(path) or str(i) not in fits:
            r = F.fit(hon, cheat, honest["data"]["val"], vfile, path, grid, a.det_epochs, a.seed * 1000 + 900 + i,
                      threads, f"group detector fit {i}")
            fits[str(i)] = {k: r[k] for k in ("best_epoch", "best_val_loss", "games_honest", "games_cheater", "seconds")}
            save_json(ip, info)
            say(f"finished: group detector fit {i}, {r['games_honest']} honest vs {r['games_cheater']} cheater games")
        group.append((f"group_fit{i}", path))

    # 5. Scores.
    detectors = [(d["name"], d["path"]) for d in league["detectors"]] + group
    for item in a.also:
        name, _, path = item.partition("=")
        for q in sorted(glob.glob(path)):
            detectors.append((name if q == path else f"{name}:{os.path.basename(q)}", q))
    sets = {"selfplay": [], "group": [], "unseen": []}
    for c in league["cheaters"]:
        if "test" in c.get("data", {}) and c["name"] != "pure":
            sets["selfplay"].append((c["name"], c["data"]["test"]))
    for n in names:
        sets["group"].append((n, data[n]["test"]))
    seen = set()
    for i, d in enumerate(a.unseen):
        # The first folder is the set "unseen". Each later folder is a set of its own, with names not seen before.
        kind = "unseen" if i == 0 else f"unseen_{i + 1}"
        sets.setdefault(kind, [])
        for q in sorted(glob.glob(os.path.join(d, "*_test.npy"))):
            name = os.path.basename(q)[: -len("_test.npy")]
            if name.startswith(("honest", "check")) or name in seen or not os.path.exists(q.replace(".npy", "_traj_len.npy")):
                continue
            seen.add(name)
            sets[kind].append((name, q))
    honest_test = honest["data"]["test"]
    cutn = a.test_cut or None
    sh_cache = {}

    def sc(dpath: str, f: str) -> np.ndarray:
        return F.scores(dpath, f, grid)[:cutn]

    table = {}
    for d_name, d_path in detectors:
        sh_cache[d_name] = sc(d_path, honest_test)
        table[d_name] = {}
        for kind, items in sets.items():
            for c_name, c_file in items:
                table[d_name][c_name] = F.metrics(sc(d_path, c_file), sh_cache[d_name])

    def mean_ap(d_name: str, items: list) -> float | None:
        vals = [table[d_name][c]["ap"] for c, _ in items if not (c == "C0")]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {d: {kind: mean_ap(d, items) for kind, items in sets.items()} for d, _ in detectors}
    gnames = [d for d, _ in group]
    summary["group_mean"] = {kind: round(float(np.mean([summary[d][kind] for d in gnames])), 4)
                             if all(summary[d][kind] is not None for d in gnames) else None for kind in sets}
    summary["group_spread"] = {kind: round(float(np.std([summary[d][kind] for d in gnames])), 4)
                               if all(summary[d][kind] is not None for d in gnames) else None for kind in sets}

    # How the members play, and how far apart they ended up.
    hs = C.game_stats(honest_test)
    play = {"honest": hs, "C0": C.game_stats(c0["data"]["test"])}
    for n in names:
        play[n] = C.game_stats(data[n]["test"])
    apart = {}
    last = os.path.join(out, f"phase_{a.phases}")
    for n in names:
        ck = os.path.join(last, f"{n}_others.ckpt")
        if os.path.exists(ck):
            # The last phase's classifier on the final games: own games against the other members' games.
            own = sc(ck, data[n]["test"])
            oth = np.concatenate([sc(ck, data[m]["test"]) for m in names if m != n])
            apart[n] = round(auroc(oth, own), 4)

    res = {"settings": settings, "detectors": [d for d, _ in detectors], "sets": {k: [c for c, _ in v] for k, v in sets.items()},
           "table": table, "summary": summary, "play": play, "told_apart_auroc": apart, "phases": info["phases"],
           "group_fits": info.get("group_fits", {}), "test_cut": a.test_cut}
    save_json(os.path.join(out, "diverse.json"), res)

    say("how they play (test games): " + ", ".join(
        f"{n} reward {v['reward_mean']:.3f} steps {v['length_mean']:.1f}" for n, v in play.items()))
    if apart:
        say("told apart from the other members (AUROC, 0.5 = same play): " + ", ".join(f"{n} {v:.3f}" for n, v in apart.items()))
    say("mean AP per detector: " + " | ".join(
        f"{d}: " + ", ".join(f"{k} {v}" for k, v in s.items()) for d, s in summary.items()))
    for kind, items in sets.items():
        for c_name, _ in items:
            say(f"  {kind} {c_name}: " + ", ".join(f"{d} {table[d][c_name]['ap']:.3f}" for d, _ in detectors))
    say("all steps finished")


if __name__ == "__main__":
    main()
