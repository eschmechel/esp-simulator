# Part B: cheater vs detector self-play

Code in `selfplay/`. Builds on ESP-Simulator by Inkyu Park et al. (Krafton),
<https://github.com/yunik1004/esp-simulator>, used with the author's permission under the Apache License 2.0. No upstream
file is modified: every step calls the existing scripts in `scripts/grid_world/` as subprocesses. See `LICENSE` and
`NOTICE` in the repository root.

## What it does

Round 0 (`selfplay.bootstrap`) sets up the league: honest agent, pure cheater, mixed cheater C0 and detector D0. It can
reuse Part A checkpoints and data or build them.

Each round k (`selfplay.round`):

1. **Cheater step.** C(k-1) trains against a frozen D(k-1) for `--cheater_steps` (`train_adversarial_agent.py --mixed`
   without `--train_classifier`). Only the ω head trains, as in the paper.
2. **Data step.** C(k) plays fresh env seeds no earlier step used, plus the fixed test seeds.
3. **Detector step.** D(k) warm-starts from D(k-1). Cheater side of its training set is `1 - pool_frac` C(k) games and
   `pool_frac` games split evenly over the pool (pure cheater plus every earlier C). Honest side stays the round 0
   set. Lowest val loss epoch is kept.
4. **Snapshot.** C(k) and D(k) go into `league.json`, one row goes into `rounds.csv`.

After the last round `crossplay_ap.csv` holds AP for every detector against every cheater on test seeds.

Seed ranges are claimed in `league.json` and checked for overlap, so no env seed is reused across train, val, test or
rounds.

## Baselines and held-out test

- `selfplay.baseline --matched`: D0 fine-tuned on pure cheater games only, with the same total games and epochs as
  all rounds together. Answers "is self-play better than just more data".
- `selfplay.baseline --joint`: the paper's Joint method from C0/D0 for the same total cheater steps. Its detector is a
  baseline, its cheater becomes a held-out cheater.
- `selfplay.eval --add_heldout NAME KIND CKPT`: register a cheater the loop never trained against (kinds: `pure`,
  `mixed`, `optimal`). Test games only, never added to the pool.
- `selfplay.eval --heldout`: scores every detector (D0..Dk and baselines) against every held-out cheater into
  `heldout.csv`.

## rounds.csv columns

- `ap_vs_new`: D(k) on C(k) test games. `ap_prev_vs_new`: D(k-1) on C(k). If the cheater learned, `ap_prev_vs_new`
  drops below the last round's number. If the detector learned, `ap_vs_new` climbs back above `ap_prev_vs_new`.
- `train_pred_start` / `train_pred_end`: mean P(cheat) the frozen D(k-1) gave the cheater at the start and end of the
  cheater step. Falling means the cheater found a way past it.
- `rel_reward`: (C(k) reward minus honest) over (pure cheater minus honest). Share of the cheating advantage C(k)
  kept: 1 is full cheat, 0 is no better than honest.
- `omega_mean`: mean ω over 100 test games.
- `ap_vs_pure`: catches forgetting of the plain cheater.

## Running it on the homelab

Part A seed 0 files from NOTES.md. Paths below assume the default `output/` layout, adjust to what's on disk.

```
python -m selfplay.bootstrap --run_dir output/partb/s0 \
  --honest output/honest_s0_1/rl_model_32800000_steps.zip \
  --pure <pure cheater checkpoint> \
  --mixed output/mixed_s0_1/rl_model_mixed.zip \
  --detector <cls_s0 epoch=7 ckpt> \
  --data_dir <data_s0 dir with {train,val,test}_{noncheater,cheater}.npy> \
  --det_accelerator gpu --parallel 8

python -m selfplay.round --run_dir output/partb/s0 --rounds 5 --adv_coef 0.3 \
  --cheater_steps 2000000 --num_processes 8 --det_accelerator gpu --parallel 8

python -m selfplay.baseline --run_dir output/partb/s0 --matched --joint
python -m selfplay.eval --run_dir output/partb/s0 --add_heldout optimal optimal <optimal checkpoint>
python -m selfplay.eval --run_dir output/partb/s0 --heldout
```

`round.py` always starts after the last finished round in `league.json`, so `--rounds 2` on a run with 5 rounds adds
rounds 6 and 7. A round killed halfway leaves its `round_k` folder behind: move it aside before rerunning.

## Running it on Modal (CPU)

`modal/Dockerfile` is the image recipe (CPU torch 2.6.0, versions from `uv.lock`, repo at `/app`). `selfplay/modal_app.py`
deploys two job functions that run a bash script from `/app` and log to the `partb` Volume under `/vol/logs`.

Measured Dec 17 on Modal at the real 11×11 env, 8 physical cores, 4 torch threads:

| What | Speed |
| --- | --- |
| PPO base training, 4 envs | 1,220 steps/s alone, about 860 each for two runs in one container |
| PPO base training, 8 / 16 envs | 2,020 / 2,580 steps/s |
| PPO base training, 4 envs on 4 cores | 777 steps/s |
| Cheater step vs frozen detector, 4 envs | about 350 steps/s |

A full small pass (300k-step base agents, 1000/200/200 games, 2 detector epochs, one round of 100k cheater steps) ran end
to end in 41 minutes. Its numbers mean nothing as science: the base agents had barely started learning (reward about 1.9
for both). It shows the pipeline runs unchanged at 11×11 on Modal.

Cost lesson: a Modal container can burst past its CPU request and is billed for what it uses. Set a limit
(`cpu=(8.0, 8.0)`) and keep thread counts at or under the core count.

## Toy test run (cloud box, CPU only)

4 CPUs, no GPU, so the full 11×11 env was out of reach (782 env steps/s, pretraining alone would take days). The test
used a 7×7 env: `--grid_size 7 --num_items 3 --num_walls 3 --num_lavas 3`. Honest and pure cheater trained 1.2M steps
each. Results are in `selfplay/toy_results/` (only round 1 finished). Treat them as a plumbing check, nothing more.

## Known gaps

- Software here: torch 2.6.0, SB3 2.5.0, Lightning 2.6.6 (Part A used 2.5.0.post0). Upstream loaders worked unchanged.
- Honest data is fixed at round 0. Fine for the gridworld, would need a refresh if the honest agent changed.
