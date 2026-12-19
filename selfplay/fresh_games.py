"""Fresh games on seeds nothing has used, scored by every detector, for the evasion-cost tables.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Why (Dec 18 audit): every number so far came from the same 2,000 test games (seeds 12000-13999),
which were also looked at while choosing between designs, and the "caught at 1% false flags"
cutoffs were set on the same honest games that measured the false flags. This script plays new
games for every player on a seed range no script has touched, keeps honest calibration games
apart from honest test games, and hands per-game scores to evasion_report.py.

Players
  honest_cal    the league's honest agent on its own seed block: sets every cutoff
  honest_test   the same agent on the test block: measures false flags
  full_esp      the league's pure cheater, on the first games of the test block
  the ESP variants of sweep_test.py (partial sight, toggling), self-play cheaters C1..Ck
  --extra       name=policy.zip:radius  (0 = full sight, N = partial sight, mixed = self-play form)
  --honest_pop  name=policy.zip[:eps]   other honest agents (other seeds, earlier checkpoints),
                optionally taking a random action with probability eps. Reported like cheaters:
                their "caught" rate is the false-flag rate an honest player of another kind gets.

Seeds: --seed_lo L (default 30,000,000). Calibration games use L .. L + cal - 1, the test block
starts at L + 10,000,000. Nothing else in selfplay/ uses 30,000,000 to 49,999,999.

Games are saved in chunks so a stopped run picks up; a chunk is reused only if its recorded
player and seeds match exactly.

    python selfplay/fresh_games.py --run_dir /data/modal-partb/runs/final_fix_s0 \
        --vol_root /data/modal-partb --out_dir /data/fresh/final_fix_s0 --games 20000 --honest_cal 200000 --honest_test 100000 \
        --extra evade_c03=/data/modal-partb/evade/final_fix_s0/coef0p3/final.zip:0 \
                both_c02=/data/modal-partb/both/final_fix_s0/coef0p2/final.zip:mixed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", os.path.dirname(HERE))
for p in (REPO, os.path.join(REPO, "scripts", "grid_world"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

CHUNK = 10000


def say(text: str) -> None:
    print(f"[fresh] {time.strftime('%H:%M:%S')} {text}", flush=True)


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


STAT = ("z0", "z1", "z2", "num0", "num1", "num2")  # the hidden-information measures leak_test.play writes
SIGHT_KEYS = ("z0", "z1", "z2", "num0", "num1", "num2")  # the same, per noisy_sight model, as sight_<model>_<key>


def main() -> None:
    ap = argparse.ArgumentParser("Fresh games on unused seeds, scored by every detector")
    ap.add_argument("--run_dir", required=True, help="self-play run: league.json with the agents and detectors")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--games", type=int, default=20000, help="games per cheater")
    ap.add_argument("--honest_cal", type=int, default=200000, help="honest games that set the cutoffs")
    ap.add_argument("--honest_test", type=int, default=100000, help="honest games that measure false flags")
    ap.add_argument("--seed_lo", type=int, default=30_000_000)
    ap.add_argument("--extra", nargs="*", default=[], help="more cheaters: name=policy.zip:radius|mixed")
    ap.add_argument("--honest_pop", nargs="*", default=[], help="more honest players: name=policy.zip[:eps]")
    ap.add_argument("--cnn", nargs="*", default=[], help="more CNN detectors: name=detector.ckpt")
    ap.add_argument("--no_variants", action="store_true", help="leave out the partial-sight and toggling cheaters")
    ap.add_argument("--trained_against", nargs="*", default=[], help="passed to evasion_report.py")
    ap.add_argument("--vol_root", default="", help="where Modal's /vol lives on this machine: league paths that start "
                                                   "with /vol/ are read from here instead")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cut", type=int, default=0, help="trial runs: at most this many games per player")
    ap.add_argument("--sight", nargs="*", default=[], help="noisy_sight models: also score the hidden-information "
                                                            "measure with the server's view under each (Dec 19)")
    ap.add_argument("--check_steps", default="", help="a scores.npz from an earlier run on the same seeds: every "
                                                       "player's game lengths must match it game for game")
    a = ap.parse_args()
    if a.sight:
        import noisy_sight

        bad = [m for m in a.sight if m not in noisy_sight.MODELS]
        if bad or len(set(a.sight)) != len(a.sight):
            raise SystemExit(f"--sight takes distinct models from {noisy_sight.MODELS}, got {a.sight}")
    import partb_stats as PS

    PS.write_run_config(a.out_dir, __file__, vars(a))
    t0 = time.time()

    import fix_detector as fd
    import leak_test as LT
    from sweep_test import VARIANTS

    with open(os.path.join(a.run_dir, "league.json")) as f:
        lg = PS.remap_league(json.load(f), a.vol_root)
    grid = lg["env"]["grid_size"]
    ch = {c["name"]: c for c in lg["cheaters"]}
    hon = lg["honest"]

    # No overlap with any seed range the league has recorded.
    cal_lo, test_lo = a.seed_lo, a.seed_lo + 10_000_000
    mine = [(cal_lo, cal_lo + a.honest_cal - 1), (test_lo, test_lo + max(a.honest_test, a.games) - 1)]
    for name, (lo, hi) in lg.get("seed_ranges", {}).items():
        for m in mine:
            if not (hi < m[0] or m[1] < lo):
                raise SystemExit(f"seed block {m} overlaps the league's {name} {lo}-{hi}; pick another --seed_lo")
    if mine[0][1] >= mine[1][0]:
        raise SystemExit("--honest_cal is larger than 10,000,000 games; the blocks would overlap")

    base = {"env": lg["env"], "radius": 2, "share": 0.25, "block": 10, "plain_kind": "cheater", "cheater": ""}
    if a.sight:
        base["sight"] = list(a.sight)
    j_hon = dict(base, kind="plain", plain_kind="honest", policy=hon["path"])
    players: dict[str, tuple[dict, int, int]] = {  # name -> (job, first seed, games)
        "honest_cal": (j_hon, cal_lo, a.honest_cal),
        "honest_test": (j_hon, test_lo, a.honest_test),
        "full_esp": (dict(base, kind="plain", plain_kind="cheater", policy=ch["pure"]["path"]), test_lo, a.games),
    }
    if not a.no_variants:
        for name, job, _, _ in VARIANTS:
            players[name] = (dict(base, **job, policy=hon["path"], cheater=ch["pure"]["path"] if job["kind"] == "toggle" else ""),
                             test_lo, a.games)
    for c in sorted(ch):
        if c == "C0" or (c.startswith("C") and c[1:].isdigit()):
            kind = "mixed" if (ch[c].get("kind") == "mixed" or c == "C0") else "cheater"
            players[f"selfplay_{c}"] = (dict(base, kind="plain", policy=ch[c]["path"], plain_kind=kind), test_lo, a.games)
    for item in a.extra:
        name, rest = item.split("=", 1)
        policy, radius = rest.rsplit(":", 1)
        if radius == "mixed":
            job = dict(base, kind="plain", plain_kind="mixed", policy=policy)
        elif int(radius) > 0:
            job = dict(base, kind="partial", radius=int(radius), policy=policy)
        else:
            job = dict(base, kind="plain", plain_kind="cheater", policy=policy)
        players[name] = (job, test_lo, a.games)
    honest_like = ["honest_cal", "honest_test"]
    for item in a.honest_pop:
        name, rest = item.split("=", 1)
        policy, _, eps = rest.partition(":")
        players[name] = (dict(j_hon, policy=policy, eps=float(eps or 0)), test_lo, a.games)
        honest_like.append(name)
    missing = [(n, j["policy"]) for n, (j, _, _) in players.items() if not os.path.exists(j["policy"])]
    missing += [(n, j["cheater"]) for n, (j, _, _) in players.items() if j.get("cheater") and not os.path.exists(j["cheater"])]
    if missing:
        raise SystemExit(f"policy files not found: {missing}")  # never drop a player quietly

    # Everything that can be wrong with the scoring side is checked here, before hours of games.
    cnn = {f"cnn_{d['name']}": d["path"] for d in lg["detectors"]}
    for item in a.cnn:
        if "=" not in item:
            raise SystemExit(f"--cnn wants name=detector.ckpt, got {item!r}")
        name, path = item.split("=", 1)
        if f"cnn_{name}" in cnn:
            raise SystemExit(f"--cnn name {name!r} is already one of the run's detectors; pick another name")
        cnn[f"cnn_{name}"] = path
    gone = [p for p in cnn.values() if not os.path.exists(p)]
    if gone:
        raise SystemExit(f"detector files not found: {gone}")
    det_names = set(cnn) | {f"stat_{k}" for k in STAT} | {"perf_steps", "perf_reward"}
    det_names |= {f"sight_{m}_{k}" for m in a.sight for k in SIGHT_KEYS}
    for item in a.trained_against:
        if "=" not in item:
            raise SystemExit(f"--trained_against wants player=detector[,detector], got {item!r}")
        who, dets = item.split("=", 1)
        if who not in players or who in ("honest_cal", "honest_test"):
            raise SystemExit(f"--trained_against names player {who!r}; cheaters are {sorted(set(players) - {'honest_cal', 'honest_test'})}")
        bad = [d for d in dets.split(",") if d not in det_names]
        if bad:
            raise SystemExit(f"--trained_against names detector(s) {bad}; detectors are {sorted(det_names)}")
    shas = {}

    def sha_of(path: str) -> str:
        if path not in shas:
            shas[path] = file_sha(path)
        return shas[path]

    old_steps = np.load(a.check_steps) if a.check_steps else None

    def check_one(name: str) -> None:
        """Same seeds as the earlier run must give the same games: compare every game's length."""
        key = f"steps|{name}"
        if key not in old_steps.files:
            say(f"check_steps {name}: not in {a.check_steps}, nothing to compare")
            return
        mine = np.concatenate([np.load(p.replace(".npy", "_traj_len.npy")) for p in chunks[name]])
        k = min(len(old_steps[key]), len(mine))
        diff = int((np.asarray(old_steps[key][:k]) != mine[:k]).sum())
        say(f"check_steps {name}: {k} games compared, {diff} differ")
        if diff:
            raise SystemExit(f"{name}: game lengths differ from {a.check_steps}: the replays are not the same games")

    data = os.path.join(a.out_dir, "data")
    os.makedirs(data, exist_ok=True)
    chunks: dict[str, list[str]] = {}
    if a.cut:
        players = {name: (job, lo, min(n, a.cut)) for name, (job, lo, n) in players.items()}
    for name, (job, lo, n) in players.items():
        ident = {"player": {k: v for k, v in job.items() if k != "env"}, "policy_sha256": sha_of(job["policy"]),
                 "cheater_sha256": sha_of(job["cheater"]) if job.get("cheater") else None, "env": lg["env"]}
        chunks[name] = []
        for i, start in enumerate(range(0, n, CHUNK)):
            seeds = list(range(lo + start, lo + min(start + CHUNK, n)))
            path = os.path.join(data, f"{name}_{i:03d}.npy")
            ip = path.replace(".npy", ".ident.json")
            want = dict(ident, seeds=[seeds[0], seeds[-1]], games=len(seeds))
            if os.path.exists(path) and os.path.exists(ip):
                with open(ip) as f:
                    have = json.load(f)
                if have != want:
                    raise SystemExit(f"{path} was made by another player or other seeds; use a new --out_dir")
            else:
                LT.play(job, seeds, path, a.workers)
                with open(ip + ".tmp", "w") as f:
                    json.dump(want, f, indent=1)
                os.replace(ip + ".tmp", ip)
            chunks[name].append(path)
        say(f"{name}: {n} games ready ({time.time() - t0:.0f}s)")
        if a.check_steps:  # as soon as a player is played, not hours later
            check_one(name)

    def cat(name: str, suffix: str) -> np.ndarray:
        return np.concatenate([np.load(p.replace(".npy", suffix)) for p in chunks[name]])

    col = {k: i for i, k in enumerate(LT.FEATS)}
    out: dict[str, np.ndarray] = {}
    for name in players:
        feats = cat(name, "_feat.npy")
        out[f"steps|{name}"] = cat(name, "_traj_len.npy").astype(np.float32)
        out[f"reward|{name}"] = cat(name, "_total_rew.npy").astype(np.float32)
        for k in STAT:
            out[f"stat_{k}|{name}"] = feats[:, col[k]].astype(np.float32)
        if a.sight:
            sg = cat(name, "_sight.npy")  # games, models, (num0, var0, num1, var1, num2, var2)
            for i, m in enumerate(a.sight):
                for w in range(3):
                    num, var = sg[:, i, 2 * w], sg[:, i, 2 * w + 1]
                    out[f"sight_{m}_z{w}|{name}"] = np.where(var > 0, num / np.sqrt(np.maximum(var, 1e-12)), 0.0).astype(np.float32)
                    out[f"sight_{m}_num{w}|{name}"] = num.astype(np.float32)
            # with the exact model the measure must equal the one leak_test has always written
            if "exact" in a.sight:
                gap = float(np.abs(out[f"sight_exact_num1|{name}"] - out[f"stat_num1|{name}"]).max())
                if gap > 1e-3:
                    raise SystemExit(f"{name}: the exact sight model differs from the measure by {gap}")

    for k, path in cnn.items():
        for name in players:
            out[f"{k}|{name}"] = np.concatenate([fd.scores(path, p, grid) for p in chunks[name]]).astype(np.float32)
        say(f"{k} scored ({time.time() - t0:.0f}s)")
    sp = os.path.join(a.out_dir, "scores.npz")
    np.savez_compressed(sp + ".tmp.npz", **out)
    os.replace(sp + ".tmp.npz", sp)
    pj = os.path.join(a.out_dir, "players.json")
    with open(pj + ".tmp", "w") as f:
        json.dump({"players": {n: {"job": {k: v for k, v in j.items() if k != "env"}, "first_seed": lo, "games": g,
                                    "policy_sha256": sha_of(j["policy"])} for n, (j, lo, g) in players.items()},
                   "honest_like": honest_like, "detectors": {k: {"path": p, "sha256": file_sha(p)} for k, p in cnn.items()},
                   "seed_blocks": {"calibration": mine[0], "test": mine[1]}, "trial_cut": a.cut}, f, indent=1)
    os.replace(pj + ".tmp", pj)
    say(f"scores saved: {sp}")

    cmd = [sys.executable, os.path.join(HERE, "evasion_report.py"), "--scores", sp, "--out", os.path.join(a.out_dir, "evasion.json")]
    if a.trained_against:
        cmd += ["--trained_against"] + a.trained_against
    if len(honest_like) > 2:
        cmd += ["--honest_like"] + honest_like[2:]
    subprocess.run(cmd, check=True)
    say("all steps finished")


if __name__ == "__main__":
    main()
