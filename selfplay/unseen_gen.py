"""Play test games for the unseen-cheat test and save them in the detector's format.

Part of the Part B self-play code. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
Apache License 2.0.

Three kinds of player:

  partial  one policy in the partial ESP environment (unseen_env.PartialEspEnv)
  toggle   the honest policy, switched to the ESP cheater for some blocks of steps. Each
           block of `--block` steps is cheating with probability `--share`
  plain    one policy in the repo's own honest or cheater environment. Used to check that
           this file plays the same games as scripts/grid_world/gendata_classifier.py

A game is set up as gendata_classifier.py does it: the policy's random seed is set to 0, the
board comes from the environment seed, actions are sampled. The output is the same three
files: `<out>.npy` (N, 2, grid, grid), `<out>_traj_len.npy`, `<out>_total_rew.npy`, plus
`<out>.meta.json` with averages.

    python unseen_gen.py --kind partial --radius 2 --policy cheater.zip --league league.json \
        --seeds 12000-13999 --out /vol/unseen/x/partial5_test.npy
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SELFPLAY_REPO", "/app")
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def _worker(job: dict) -> dict:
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

    maps, lens, rews, on_share = [], [], [], []
    for seed in job["seeds"]:
        main.set_random_seed(0)
        if cheat is not None:
            cheat.set_random_seed(0)
            sched = np.random.default_rng([int(seed), 7]).random(512) < job["share"]
        obs, _ = env.reset(seed=int(seed))
        step, on = 0, 0
        while True:
            if cheat is not None and sched[(step // job["block"]) % len(sched)]:
                o = {k: obs[k] for k in unseen_env.KEYS}
                o["image"] = obs["image_cheater"]
                action, _ = cheat.predict(o)
                on += 1
            else:
                action, _ = main.predict({k: obs[k] for k in unseen_env.KEYS})
            obs, _, term, trunc, info = env.step(int(action))
            step += 1
            if term or trunc:
                maps.append(info["visual_status"])
                lens.append(info["total_step"])
                rews.append(info["total_reward"])
                on_share.append(on / step)
                break
    return {"maps": np.stack(maps), "lens": np.array(lens), "rews": np.array(rews), "on": np.array(on_share)}


def parse_seeds(text: str) -> list[int]:
    a, b = text.split("-")
    return list(range(int(a), int(b) + 1))


def generate(job: dict, seeds: list[int], out: str, workers: int) -> dict:
    """Play `seeds` with the player in `job`, save the files, return the averages."""
    t0 = time.time()
    parts = [seeds[i::workers] for i in range(workers)]
    jobs = [dict(job, seeds=p) for p in parts if p]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(_worker, jobs)
    order = np.argsort(np.concatenate([np.array(j["seeds"]) for j in jobs]), kind="stable")
    cat = {k: np.concatenate([r[k] for r in res])[order] for k in ("maps", "lens", "rews", "on")}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out.replace(".npy", "_traj_len.npy"), cat["lens"])
    np.save(out.replace(".npy", "_total_rew.npy"), cat["rews"])
    meta = {
        "player": {k: v for k, v in job.items() if k != "env"},
        "seeds": [seeds[0], seeds[-1]],
        "games": len(seeds),
        "mean_reward": round(float(cat["rews"].mean()), 4),
        "mean_steps": round(float(cat["lens"].mean()), 2),
        "mean_share_of_steps_cheating": round(float(cat["on"].mean()), 4) if job["kind"] == "toggle" else None,
        "games_with_no_cheating_step": int((cat["on"] == 0).sum()) if job["kind"] == "toggle" else None,
        "seconds": round(time.time() - t0, 1),
    }
    with open(out.replace(".npy", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    # The maps file goes last: its presence marks the set as complete.
    tmp = out + ".tmp.npy"
    np.save(tmp, cat["maps"])
    os.replace(tmp, out)
    print(f"[unseen] {os.path.basename(out)}: {meta['games']} games, reward {meta['mean_reward']}, "
          f"steps {meta['mean_steps']}, cheating share {meta['mean_share_of_steps_cheating']}, {meta['seconds']}s", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser("Play test games for the unseen-cheat test")
    ap.add_argument("--kind", choices=["partial", "toggle", "plain"], required=True)
    ap.add_argument("--league", required=True, help="a league.json, read for the environment settings")
    ap.add_argument("--policy", required=True, help="the policy that plays (the honest one for toggle)")
    ap.add_argument("--cheater", default="", help="toggle: the ESP cheater policy")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--plain_kind", choices=["honest", "cheater"], default="cheater")
    ap.add_argument("--seeds", default="12000-13999")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with open(a.league) as f:
        env = json.load(f)["env"]
    job = {"env": env, "kind": a.kind, "policy": a.policy, "cheater": a.cheater, "radius": a.radius,
           "share": a.share, "block": a.block, "plain_kind": a.plain_kind}
    generate(job, parse_seeds(a.seeds), a.out, a.workers)


if __name__ == "__main__":
    main()
