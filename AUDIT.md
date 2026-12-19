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
| B2 | A resume of base-agent training dropped about 27,000 counted steps, reused some env seeds between nearby resumes and reseeded torch with the same seed | `train_base.py` | Under 0.1% of a 100M run. No visible effect | New env and torch seeds per resume. Checkpoints one step past a rollout only with `--align_checkpoints`, since the shift changes checkpoint names |
| B3 | Saved files were reused after checking only their length; a hider run could be picked up with other settings | sweep_test, unseen_test, narrow_test, leak_test, fix_test, seed_prep, evade_train | None found. Needs the log check below to rule out | evade_train and train_base refuse; fresh_games and refit_detectors compare a full record. The older scoring scripts still check length only |

## Weaker method than it should be

| # | What | Effect | Fix |
|---|------|--------|-----|
| M1 | "Caught at 1% false flags": the cutoff was the 99th percentile of the same honest test groups that define the false-flag rate, and groups were drawn with repeats from 2,000 games of one honest agent, with no interval (confirmed) | Every catch rate so far is provisional. Sampling alone moves mid-range values by about 0.04 to 0.07 | `partb_stats.catch_at_fpr`: cutoff from separate honest games, groups without repeats, interval, and a mark on every cell the games cannot resolve. Needs fresh games (run 2) |
| M2 | Test seeds 12000-13999 were looked at while choosing between designs (the detector recipe, the narrowing candidates, how scores are combined) | Optimistic lean on the fix-loop APs and on the +0.02 hidden-information gain | `fresh_games.py` plays every player on seeds 30,000,000 and up, which nothing has used |
| M3 | Round detectors D1..D3 picked their best pass on their own cheater's validation games only, though they train on the pool too (confirmed) | Leans D3 toward its own cheater: the same direction as the "narrowing" result | `fix_detector.py` now validates the round detectors on the training mix (`--val_select own` is the old rule, unchanged). `refit_detectors.py` redoes the comparison from saved games |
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
- Outputs carried no code version. Every training and scoring script now writes one file per
  start into `run_config/` in its output folder: arguments, git sha, a hash of every Part B
  file, library versions, CPU, torch build.
- To confirm from logs (not done, needs the volume): each seed's base runs show
  `[train_base] fresh run, env seed N` with the right N and `--cheater` where it should be; no
  seed was restarted after a collapse stop (exit 98); the `train_more` paths in each
  league.json point inside that seed's own folder.

## What changed on this branch

1. `selfplay/partb_stats.py` (new): tie-safe AP and AUROC, groups of n games without repeats,
   catch rate at a false-flag rate with calibration apart from test and an interval, league
   path remapping for a copy of the volume, the `run_config/` records.
2. `selfplay/evasion_report.py` (new, numpy only): per player, steps, reward and edge kept
   with intervals; per detector, catch rate at n = 5 to 400 games and 1%, 0.1%, 0.01% false
   flags; a speed-threshold and a reward-threshold detector; the mixing-cheater line.
3. `selfplay/fresh_games.py` (new): fresh games on unused seeds for every player, scored by
   every detector, then the report.
4. `selfplay/refit_detectors.py` (new): 3 fits of every detector under both validation rules,
   scored on own and unseen cheaters, with the D3 - D0 gap against fit-to-fit spread.
5. `fix_detector.py`, `fix_loop.py`: validation on the training mix for the round detectors
   (`--val_select mix`, the default for new runs; `own` is the old rule, bit for bit). Every
   other caller of `fit` picks its best pass exactly as before.
6. `train_base.py`, `evade_train.py`, `both_train.py`: seeds, records, refusals as listed.
7. `leak_test.py`: optional random actions for the honest population (off by default, so
   existing calls play the same games as before).
8. `selfplay/tests/`: checks for 1 and 2. `python selfplay/tests/test_partb_stats.py`.

The Modal runs for seeds 1 and 2 use pinned copies of the older files and are not affected.
Their detectors were picked under the old rule (M3); `refit_detectors.py` on their saved games
gives the corrected comparison without retraining any cheater.

## Second audit (Dec 18, 5 PM, before runs 1 and 2)

Elliott asked for one more audit of this branch before the runs. Two fresh reviewers read
every changed line and ran the four new scripts end to end on stand-in libraries (no torch on
that machine) with the real game. No crash. What they found, all fixed in the commit that adds
this section:

New scripts
- `refit_detectors.py` counted `check_pure` as an unseen cheat. It is 200 games of the plain
  cheater every detector trained on. It also missed the other runs' cheaters. Unseen sets now
  come from `unseen_metrics.json` (groups `new` and `other_run`), are checked before any
  fitting, and a file that is one of the run's own test sets is refused.
- Catch rates from groups drawn with repeats were marked resolved and given an interval. On
  simulated scores such an interval covered the truth 41% of the time. Now: never resolved, no
  interval, and the report prints `?` beside them.
- The mixing-cheater line regrouped the calibration games for every cell, so it used a
  different cutoff than the player tables. One calibration grouping per (detector, n) now
  serves both.
- A cap of 20,000 calibration groups dropped half the calibration games at n = 5, and my notes
  claimed 0.01% would be resolved, which is wrong at any planned size. The cap is gone for
  calibration. What 200,000 honest games resolve: 1% up to n = 200, 0.1% up to n = 20, 0.01%
  never.
- AP in the report used 20,000 cheater against 100,000 honest games, which is not comparable
  with every earlier 2,000 against 2,000 number. It now uses equal numbers on the same boards.
- `fresh_games.py` checked detector files and `--trained_against` names only after all games
  were played. Both are checked first.
- `refit_detectors.py` rebuilt each detector's training plan from defaults. It now reads the
  passes and pool share from the run's own record, compares its plan file by file with what
  the run recorded, and stops on a difference.

Training side
- `evade_train.py`: the new save frequency became 1 (a checkpoint every step) for small
  `--save_every`. Fixed.
- `fix_detector.fit`: my class-weighted validation loss applied to every caller, which changed
  how `sweep_test`, `narrow_test` and `diverse_group` pick their best pass, and made
  `--val_select own` differ from the old rule at unequal counts. It is now an option
  (`balance_val`), on only for the round detectors' mixed validation.
- `fix_loop.py`: a run begun under one validation rule could be continued under the other
  without notice. It now refuses.
- `train_base.py`: the `--num_processes` check could never fire (the load overwrites the saved
  value), so it now reads the checkpoint file. `--seed` and `--cheater` are compared with the
  folder's record. Finished saves are noted in `progress.json`, so "nothing was ever saved"
  and "the saved files are not in view" can be told apart. `--allow_fresh` resets the record.
  The shifted checkpoint steps are opt-in (`--align_checkpoints`), because the Modal watcher
  reads checkpoint names as exact multiples of 1.6M.
- `evade_train.py` refused a pick-up when `--init` was spelled differently or `--steps` was
  raised. It now compares only coef, power, num_envs and seed.
- Run records: one file per start, `sys.path.append` (the snippet no longer jumps ahead of the
  `*_LIB` folders), no CUDA call.

Checked again after the fixes: both numpy test files pass; the two run scripts pass an
end-to-end trial on the reviewers' stand-in volume; `train_base.py` passes six start, kill,
resume and refuse cases on a stand-in of SB3's loop. A third reviewer then read the fix commit
and ran it on the stand-ins: five more small holes (an old-format folder with several broken
checkpoints could start over, `--allow_fresh` left old checkpoints that a later start could
resume, a catch cell with too few cheater games could be marked resolved, a hider name check
that let `honest_test` through, two run records in one second sharing a file). All fixed in the
next commit.

If any of these files is used from loose copies on Modal again, `partb_stats.py` must be copied
beside them: `leak_test`, `sweep_test`, `narrow_test` and the evade env workers import it.

Known and left: seed blocks in `evade_train.py` overlap past 9M steps (no run is that long).
AP does not merge ties among infinite scores (no detector here gives any).

## Not tested with torch

The new scripts and the detector changes have run on stand-in libraries only. Their first run
with real torch and Stable-Baselines3 is the short trial in `HOMELAB_RUNS.md`, step 3. Still
unverified until then: SB3's real load, callback and seeding paths, `fit` and `detector_step`
on real tensors, CNN scoring, the mixed policies' observation keys, the real league.json
paths, and run times.

## Runs 1 and 2 on the homelab

The exact commands, with the real folder names, are in `HOMELAB_RUNS.md`.

Not covered by runs 1 and 2: Park et al.'s lambda sweep next to our CNN curve needs cheaters
trained at several `adv_coef`, which is training (run 3). The second ESP channel: the env pays
a penalty for stepping into lava (`reward_lava`), and full sight shows lava and walls before
the honest view does, so there is a way for ESP to pay that the measure (movement toward
unseen items) does not score. Its size has not been measured.
