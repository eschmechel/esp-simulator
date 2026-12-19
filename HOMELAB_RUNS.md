# Runs 1 and 2 on the homelab

For whoever runs these on Elliott's homelab. Everything here is CPU work: no GPU, no Modal
compute, nothing sent anywhere. The only outside read is the copy of the Modal volume in step 1.

Branch: `part-b-audit` of `eschmechel/esp-simulator`. Never push to or open anything against
the upstream repository. Background, the list of fixes and both audits: `AUDIT.md`.

Three folders are used below. Set them once:

    REPO=<a clone of eschmechel/esp-simulator on the homelab>
    VOL=<a current copy of the Modal volume "partb">   # on pve1 the sync writes tank/research/modal-partb
    OUT=<a new folder for results, on storage that is backed up>   # e.g. beside the copy, research/partb-runs

## 1. Copy the Modal files (read-only)

Runs 1 and 2 read seed 0's finished run. Elliott's go-ahead on Dec 18 (5:02 PM his time) covers
one copy now; the full backup after the last Modal job still happens as planned. On pve1 the
copy is the existing `modal-partb-sync.service`, which uses its own read-only Modal key. Start
that service once. Do not re-enable its timer. Seeds 1 and 2 are still running on Modal, so
their folders will be incomplete in this copy. Do not use them yet.

Check after the copy. Every line must list its files:

    ls $VOL/runs/final_fix_s0/league.json $VOL/runs/final_s0/league.json
    ls $VOL/leak/final_fix_s0/scores_fit0.npz $VOL/unseen/final_fix_s0/unseen_metrics.json
    ls $VOL/base64_snap/honest_s0_final.zip $VOL/base64_snap/cheater_s0_final.zip
    ls $VOL/evade/final_fix_s0/coef0p03/final.zip $VOL/evade/final_fix_s0/coef0p1/final.zip \
       $VOL/evade/final_fix_s0/coef0p15/final.zip $VOL/evade/final_fix_s0/coef0p2/final.zip \
       $VOL/evade/final_fix_s0/coef0p3/final.zip
    ls $VOL/both/final_fix_s0/coef0p2/final.zip $VOL/both/final_fix_s0/coef0p3/final.zip

Also copy `$VOL/watch_pipe/more_stages.json`, `cfg.json` and `RESUME.txt` into the repo under
`modal/pipeline/` and commit them on this branch. They are the launch settings of every Modal
run, and AUDIT.md lists their sha256.

## 2. Code and environment

    cd $REPO && git fetch origin && git checkout part-b-audit && git pull --ff-only
    git log --oneline -1           # note the sha, it goes in the report

Use the project's own environment, as NOTES.md says for this machine: `.venv/bin/python`
directly (not `uv run`), with the package installed by `uv pip install -e .`. If the
environment is missing or a library is not there, stop and ask Elliott before installing
anything. Then:

    export SELFPLAY_REPO=$REPO OMP_NUM_THREADS=1
    unset SWEEP_LIB NARROW_LIB BOTH_LIB FIX_VAL_SELECT
    PY=$REPO/.venv/bin/python
    cd $REPO

`SELFPLAY_REPO` matters: several files look in `/app` first (the Modal image) and fall back to
it. The three `*_LIB` variables point at loose copies on Modal and must not be set here.

## 3. Checks before any real run (minutes)

    $PY selfplay/tests/test_partb_stats.py          # ends with "all ok"
    $PY selfplay/tests/test_evasion_report.py       # ends with "ok"

    # trial of the detector refits: 2 fits, 500 games per file, 2 passes
    $PY selfplay/refit_detectors.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --unseen_dir $VOL/unseen/final_fix_s0 --out_dir /tmp/refit_trial --fits 2 --cut 500

    # trial of the fresh games: 200 games per player
    $PY selfplay/fresh_games.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --out_dir /tmp/fresh_trial --cut 200 --workers 4

Each must end with "all steps finished". What to look at:

- Refit trial, first lines. `plan check: the rebuilt training files equal the run's own record
  for every detector` is the good outcome. A line with `differs` stops the script: send the
  lines back, do not pass `--allow_plan_diff` on your own. The line `unseen cheats from
  unseen_metrics.json: ...` counts only new cheats and other runs' cheats. In the final table
  no unseen set may be called `check_pure` or start with `own_`.
- Fresh trial, the table at the end. Steps per game should be near what the run recorded:
  honest about 71, full_esp about 51, selfplay_C0 about 60. A player far from these means a
  wrong policy file or a wrong observation kind: stop and report.
- These two scripts and the detector code have only run on stand-in libraries so far (no torch
  on the machine they were written on). If a trial fails with a Python error, send the
  traceback back before changing code. A fix belongs on this branch with a commit that says
  what broke.

## 4. Run 1: saved games only

    mkdir -p $OUT/run1
    # tables from the scores already saved (seconds)
    $PY selfplay/evasion_report.py --from_leak $VOL/leak/final_fix_s0 \
        --out $OUT/run1/evasion_saved_games.json \
        --trained_against evade_coef0p03=stat_z1 evade_coef0p1=stat_z1 evade_coef0p15=stat_z1 \
                          evade_coef0p2=stat_z1 evade_coef0p3=stat_z1 \
                          both_coef0p2=cnn_D0,stat_z1 both_coef0p3=cnn_D0,stat_z1 \
        2>&1 | tee $OUT/run1/evasion_saved_games.log

    # every detector refitted 3 times under both validation rules (several hours of CPU)
    FIX_DET_THREADS=8 $PY selfplay/refit_detectors.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --unseen_dir $VOL/unseen/final_fix_s0 --out_dir $OUT/run1/refit_s0 --fits 3 \
        2>&1 | tee $OUT/run1/refit_s0.log

The hiders were charged on the hidden-information measure at power 1. The saved scores hold
its per-game normalised form, `stat_z1`. Fresh games (run 2) also hold the raw sum the charge
used, `stat_num1`. If `--trained_against` is refused, the message lists the names that exist:
fix the name, do not drop the option.

About the first table: the saved games hold 2,000 honest games, split 1,000 to set cutoffs and
1,000 to test them. That supports independent groups only at 5 games per player. Every other
cell is drawn with repeats, is marked `groups_drawn_with_repeats`, has no interval and prints
with a `?`. Read those as rough. Run 2 is what replaces them.

What to send back from run 1: the last 40 lines of each log and the two json files
(`evasion_saved_games.json`, `refit_s0/refit.json`). The line that decides the "narrowing"
result is `D3_mix_minus_D0_on_unseen` against `D0_fit_to_fit_on_unseen` in refit.json.

## 5. Run 2: fresh games

Seed 0's hiders, by the folder names on the volume. Hiders trained by `evade_train.py` are
plain full-sight policies (kind `0`). Hiders from `both_train.py` are mixed policies (kind
`mixed`). The league's own cheaters (pure, C0 to C3) and the partial-sight and toggling
variants are added by the script itself.

    mkdir -p $OUT/run2
    EV=$VOL/evade/final_fix_s0; BO=$VOL/both/final_fix_s0; FITS=$OUT/run1/refit_s0/fits
    $PY selfplay/fresh_games.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL \
        --out_dir $OUT/run2/fresh_s0 --games 20000 --honest_cal 200000 --honest_test 100000 --workers 8 \
        --cnn D0_fit0=$FITS/D0_fit0.ckpt D0_fit1=$FITS/D0_fit1.ckpt \
              D3_mix_fit0=$FITS/D3_mix_fit0.ckpt D3_own_fit0=$FITS/D3_own_fit0.ckpt \
        --extra evade_c003=$EV/coef0p03/final.zip:0 evade_c01=$EV/coef0p1/final.zip:0 \
                evade_c015=$EV/coef0p15/final.zip:0 evade_c02=$EV/coef0p2/final.zip:0 \
                evade_c03=$EV/coef0p3/final.zip:0 \
                both_c02=$BO/coef0p2/final.zip:mixed both_c03=$BO/coef0p3/final.zip:mixed \
        --trained_against evade_c003=stat_num1,stat_z1 evade_c01=stat_num1,stat_z1 evade_c015=stat_num1,stat_z1 \
                          evade_c02=stat_num1,stat_z1 evade_c03=stat_num1,stat_z1 \
                          both_c02=cnn_D0,stat_num1,stat_z1 both_c03=cnn_D0,stat_num1,stat_z1 \
        2>&1 | tee $OUT/run2/fresh_s0.log

Set `--workers` to the cores you can spare. Run 2 can start before run 1's refits finish if
the `--cnn` line is left out. The same command with `--cnn` added later scores the new
detectors on the games already played. Detector files and names are checked before any game is
played, so a typo stops it in the first seconds.

Size: 300,000 honest games and 20,000 for each of about 20 cheaters, near 700,000 games. At the
speed measured on Modal (about 40 games a second on 8 cores) that is about 5 hours. The run can
be stopped and started again with the same command: finished chunks are kept and checked
against their record.

What the sizes resolve. A cutoff counts as resolved when the calibration groups are
independent and at least 10 of them lie above it. With 200,000 calibration games: 1% is
resolved up to 200 games per player, 0.1% up to 20 games per player, and 0.01% is never
resolved (it would take about 2 million honest games at 20 per player, near 14 hours). The
0.01% column is still printed, marked unresolved.

Mixed honest population, once seeds 1 and 2 have finished on Modal and a new copy exists: add

        --honest_pop honest_s1=$VOL/base64_snap/honest_s1_final.zip honest_s2=$VOL/base64_snap/honest_s2_final.zip \
                     honest_noisy5=$VOL/base64_snap/honest_s0_final.zip:0.05

to the same command (same `--out_dir`, only the new players are played). `honest_s1_final.zip`
is on the volume now. Check `honest_s2_final.zip` with `ls $VOL/base64_snap/` first.

What to send back from run 2: the last 60 lines of the log (the table of steps, edge kept and
catch rates) and `evasion.json`, `players.json` and the `run_config/` folder from
`$OUT/run2/fresh_s0`.

## 6. What not to do

- Nothing on Modal: no jobs, no volume writes. The spending ceiling there is used up by seeds 1 and 2.
- No pushes to any repository but `eschmechel/esp-simulator`, no pull requests unless Elliott asks.
- Do not delete or overwrite anything under `$VOL`. Results go under `$OUT` only.
- If something on the machine is missing or would need installing, stop and ask Elliott.
