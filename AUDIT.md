# Part B pipeline audit, Dec 18 2026

Asked for by Elliott: get the training pipeline, data and training code right before any more
runs. This file lists what was checked, what was wrong, what was changed on this branch
(`part-b-audit`), what each change does to results already reported, and what is still open.

Scope: everything under `selfplay/` and `modal/`. The paper's code (Park et al., arXiv
2509.24274) lives in `esp_simulator/` and `scripts/` and was only read.

How it was checked: a diff against the last upstream commit, three independent read-throughs
of `selfplay/` (data and detectors, hider training, base-agent training), and a re-read of the
lines behind each finding marked "confirmed". The audit machine had numpy but no torch, so
nothing here was run through the training stack. What that leaves untested is listed at the end.

## Matches the paper

- `git diff 68f1ca4 HEAD -- esp_simulator scripts` is empty. 68f1ca4 is the last commit by the
  paper's author, so the game, the reward, the models and the paper's scripts are unchanged.
- Base agents call the paper's own constructors with the paper's defaults: 64 envs, n_steps
  2048, batch 1024, 4 epochs, lr 3e-4 constant, entropy 0.01, gamma 1.0, 11x11 grid, view 3,
  5 items, 10 walls, 10 lavas, 484 steps at most. Library versions in `uv.lock` equal upstream
  (stable-baselines3 2.5.0, torch 2.6.0, gymnasium 0.29.1, minigrid 3.0.0).
- The cheater sees the whole board and the honest agent the masked one.
- Training, validation and test games sit on disjoint seeds (0-9999, 10000-11999,
  12000-13999, and far-off blocks for everything else). Honest games never sit in both a
  training and an evaluation set.
- The detector's flips and turns are true symmetries of the map and are used in training only.
- No model or training pass is ever chosen on test games.
- The hidden-information charge used in hider training equals the scored measure (largest
  difference 1e-7 over 120 games), lands on the right step with the right sign, and enters the
  returns. The learning rate is constant, so a resumed run has no stale schedule.

## Bugs

| # | What | Where | Effect on reported numbers | Fixed here |
|---|------|-------|----------------------------|------------|
| B1 | AP counted a block of tied scores as "cheaters first" (confirmed) | `fast_ap` in sweep_test, narrow_test, leak_test | Too high for scores with ties: the tree and plain-statistic rows of the hidden-information tables. Not the CNN rows, not any sum that includes CNN logits (the 0.72 vs 0.70 headline), not the "caught over 20 games" numbers, which used scikit-learn | `partb_stats.average_precision`, used by all three |
| B2 | A resume of base-agent training dropped about 27,000 counted steps, reused some env seeds between nearby resumes and reseeded torch with the same seed | `train_base.py` | Under 0.1% of a 100M run. No visible effect | Checkpoints land one step past a rollout, new env and torch seeds per resume |
| B3 | Saved files were reused after checking only their length; a hider run could be picked up with other settings | sweep_test, unseen_test, narrow_test, leak_test, fix_test, seed_prep, evade_train | None found. Needs the log check below to rule out | evade_train and train_base refuse; fresh_games and refit_detectors compare a full record. The older scoring scripts still check length only |

## Weaker method than it should be

| # | What | Effect | Fix |
|---|------|--------|-----|
| M1 | "Caught at 1% false flags": the cutoff was the 99th percentile of the same honest test groups that define the false-flag rate, and groups were drawn with repeats from 2,000 games of one honest agent, with no interval (confirmed) | Every catch rate so far is provisional. Sampling alone moves mid-range values by about 0.04 to 0.07 | `partb_stats.catch_at_fpr`: cutoff from separate honest games, groups without repeats, interval. Needs fresh games (run 2) |
| M2 | Test seeds 12000-13999 were looked at while choosing between designs (the detector recipe, the narrowing candidates, how scores are combined) | Optimistic lean on the fix-loop APs and on the +0.02 hidden-information gain | `fresh_games.py` plays every player on seeds 30,000,000 and up, which nothing has used |
| M3 | Round detectors D1..D3 picked their best pass on their own cheater's validation games only, though they train on the pool too (confirmed) | Leans D3 toward its own cheater: the same direction as the "narrowing" result | `fix_detector.py` now validates on the training mix (`--val_select own` keeps the old rule). `refit_detectors.py` redoes the comparison from saved games |
| M4 | One fit per detector. The 0.02 to 0.07 AP gap between D3 and D0 was never compared with the spread between two fits of the same detector | The narrowing result may be inside fit-to-fit noise | `refit_detectors.py`: 3 fits each |
| M5 | Detector recipe differs from the paper's (ours: 40k games per class, batch 128, lr 1e-3, weight decay, flips, 40 passes; paper: 10k, batch 8, lr 3e-4, 100 epochs) | A stated deviation, not a fault. A paper-recipe D0 belongs in the table as a reference | Not done |
| M6 | Two comparisons were not like for like: `matched_pure` (30k cheater vs 10k honest games) and the "spread" detectors (2 to 3 times the cheater games of "pure") | Old-loop held-out table; the "training on a spread" row of the sweep | Not done |
| M7 | One honest agent stands in for all honest players | False-flag rates say nothing about honest players of another kind | `fresh_games.py --honest_pop` scores other honest agents and noisy ones |

## Data not as strong as the paper's

- Base agents: 100M steps against the paper's 1e9, last checkpoint against the paper's
  best-reward one. On test seeds 12000-13999 ours score 4.617 reward in 70.9 steps (honest)
  and 4.724 in 50.6 steps (cheater). The paper reports 4.68 and 4.76, and 62.1 +/- 1.8 and
  45.7 +/- 2.5 steps. Closing this is training time, not code: ten times the steps.
- Hiders: one PPO fine-tune each of about 2M steps on 4 to 8 envs, about 0.5% of the samples
  the paper gives an adversarial cheater. The two-detector hider and the varied group use the
  paper's mixed policy, which can only blend the frozen cheater and the frozen honest agent,
  and start from C0, a new gate at about one third cheater (59.8 steps on test games), not from
  the plain cheater. The measure-only hider cannot see the "already seen" mask it is charged
  on. In the two-detector runs the CNN term dominates, so 0.2 and 0.3 are not an ordered pair.
  No bug was found behind the three odd results (a hider slower than honest play, more edge
  kept at the higher charge, look-alike group members). They follow from the above.
- Inherited from the paper's code: seed s uses env seeds s .. s+63, so seeds 0, 1 and 2 share
  most board streams, and the honest agent and the cheater share an init seed.

## Records

- The Modal launch settings were built in the session and saved only on the volume
  (`/watch_pipe/more_stages.json`, sha256 6a02b884..., `cfg.json` 2524b23d..., `RESUME.txt`
  c62be6a4... on Dec 18). They belong in this repo under `modal/pipeline/`; copy them from the
  volume backup. The T4 image was built outside `modal/Dockerfile`.
- Outputs carried no code version. Every training and scoring script now appends to
  `run_config.json` in its output folder: arguments, git sha, a hash of every Part B file,
  library versions, CPU, GPU.
- To confirm from logs (not done, needs the volume): each seed's base runs show
  `[train_base] fresh run, env seed N` with the right N and `--cheater` where it should be; no
  seed was restarted after a collapse stop (exit 98); the `train_more` paths in each
  league.json point inside that seed's own folder.

## What changed on this branch

1. `selfplay/partb_stats.py` (new): tie-safe AP and AUROC, groups of n games without repeats,
   catch rate at a false-flag rate with calibration apart from test and an interval, league
   path remapping for a copy of the volume, `run_config.json`.
2. `selfplay/evasion_report.py` (new, numpy only): per player, steps, reward and edge kept
   with intervals; per detector, catch rate at n = 5 to 400 games and 1%, 0.1%, 0.01% false
   flags; a speed-threshold and a reward-threshold detector; the mixing-cheater line.
3. `selfplay/fresh_games.py` (new): fresh games on unused seeds for every player, scored by
   every detector, then the report.
4. `selfplay/refit_detectors.py` (new): 3 fits of every detector under both validation rules,
   scored on own and unseen cheaters, with the D3 - D0 gap against fit-to-fit spread.
5. `fix_detector.py`, `fix_loop.py`: validation on the training mix.
6. `train_base.py`, `evade_train.py`, `both_train.py`: seeds, records, refusals as listed.
7. `leak_test.py`: optional random actions for the honest population (off by default, so
   existing calls play the same games as before).
8. `selfplay/tests/`: checks for 1 and 2. `python selfplay/tests/test_partb_stats.py`.

The Modal runs for seeds 1 and 2 use pinned copies of the older files and are not affected.
Their detectors were picked under the old rule (M3); `refit_detectors.py` on their saved games
gives the corrected comparison without retraining any cheater.

## Not tested here

Changes 3 to 7 compile but have not run with torch. First run each with a small `--cut`:

    VOL=/path/to/copy/of/modal/volume
    python selfplay/tests/test_partb_stats.py && python selfplay/tests/test_evasion_report.py
    python selfplay/refit_detectors.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --unseen_dir $VOL/unseen/final_fix_s0 --out_dir /tmp/refit_trial --fits 2 --cut 500
    python selfplay/fresh_games.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --out_dir /tmp/fresh_trial --cut 200 --workers 4

## Runs 1 and 2 on the homelab

Run 1, saved games only (minutes, then hours for the refits):

    python selfplay/evasion_report.py --from_leak $VOL/leak/final_fix_s0 \
        --out $OUT/run1/evasion_saved_games.json
    python selfplay/refit_detectors.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --unseen_dir $VOL/unseen/final_fix_s0 --out_dir $OUT/run1/refit_s0 --fits 3

Run 2, fresh games (a few hours on 8 cores; `--extra` lists the hiders):

    python selfplay/fresh_games.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --out_dir $OUT/run2/fresh_s0 --games 20000 --honest_cal 200000 --honest_test 100000 \
        --cnn D3_mix=$OUT/run1/refit_s0/fits/D3_mix_fit0.ckpt \
        --extra evade_c03=$VOL/evade/final_fix_s0/<folder>/final.zip:0 \
                both_c02=$VOL/both/final_fix_s0/coef0p2/final.zip:mixed \
                both_c03=$VOL/both/final_fix_s0/coef0p3/final.zip:mixed \
        --trained_against evade_c03=stat_num1 both_c02=cnn_D0,stat_num1 both_c03=cnn_D0,stat_num1

0.01% false flags over 20 games needs about 2 million honest calibration games
(`--honest_cal 2000000`, about 14 hours on 8 cores at the speed measured on Modal). With
200,000 the 1% and 0.1% columns are resolved and the 0.01% column is marked unresolved.

Not covered by runs 1 and 2: Park et al.'s lambda sweep next to our CNN curve needs cheaters
trained at several `adv_coef`, which is training (run 3). The second ESP channel: the env pays
a penalty for stepping into lava (`reward_lava`), and full sight shows lava and walls before
the honest view does, so there is a way for ESP to pay that the measure (movement toward
unseen items) does not score. Its size has not been measured.
