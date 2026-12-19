# Noisy-sight test (Dec 19)

Elliott asked for this before seeds 1 and 2 finish. It runs on seed 0, on the homelab, CPU
only. Nothing runs on Modal. Branch: `part-b-audit` of `eschmechel/esp-simulator`.

## The question

Runs 1 and 2 found that cheaters trained to hide from the hidden-information measure (and from
the plain detector) are flagged like honest players but keep only 2% to 17% of the cheat's
edge. The worry: the measure is built on the exact honest view, which scores exactly what ESP
gives, so "hiding costs the edge" might be true by construction. A real server never knows the
exact view. It estimates sight lines, usually generously, sometimes with random misses or late.

So: when the measure, and the hider's training charge, use the server's estimate of the view
instead of the exact one, does hiding still cost the edge?

## The error models (`selfplay/noisy_sight.py`)

| Model | What the server marks as seen on a step | Can a cheat exploit it? |
|---|---|---|
| `exact` | the true view: the measure as in runs 1 and 2 | (reference) |
| `nowalls` | the true 3x3 window ahead, ignoring walls | a little: items behind walls |
| `wide5` | a 5x5 window ahead, ignoring walls (a generous estimate, like a PVS) | yes: items the server wrongly thinks were seen go unscored |
| `flip10`, `flip30` | 10% / 30% of the board's cells misjudged, drawn once per game: half are never counted seen, half are counted seen as soon as they enter the 5x5 window ahead | no: random and unknown to the player, only blurs |
| `lag3` | the true view of 3 steps earlier | no: it makes honest play look worse, which shows as lost power |

`nowalls` and `wide5` always contain the true view. Cutoffs always come from honest games scored
the same way, so a model that shifts honest scores costs power, not false flags. On scripted play
in the test, `nowalls` scores almost like `exact` (few items hide behind walls on this map),
`wide5` keeps about a third of the gap between a crude cheater and random play, and the flip
models raise honest scores (missed cells make honest steps toward them count) but keep the gap.

## Three parts

**Part A, scoring only (no training).** Fresh games on the same seeds as run 2 (so the games
are the same, checked with `--check_steps`), 50,000 honest calibration and 50,000 honest test
games, 10,000 per cheater, scored by the measure under all six models and by the run's CNN
detectors. Players: the full cheater, the self-play cheaters C0 to C3, the five measure-only
hiders and the two hide-from-both hiders, all trained against the exact measure. Shows how much
catching power each error model costs, and whether hiders trained on the exact measure stay
hidden from a noisy one.

**Part B, training.** Nine new measure-only hiders, all with the current code, 3M steps,
8 envs, seed 0, from the same full-sight cheater: `wide5`, `flip30` and `exact` (`evade_train.py
--sight`), each at coef 0.1, 0.2 and 0.3. The three `exact` ones are the controls. The hiders
from Dec 18 were trained by the code before the audit, with no torch seed, so they are not a
fair pair for the new ones. Within the nine, a noisy and an exact hider at the same coef share
everything but the view the charge used. The same coef is not the same pressure (a weaker
measure charges less), so the comparison is along the curve of edge kept against share caught,
not coef against coef.

**Part C, scoring the new hiders.** Part A's command again, same output folder, with the nine
new hiders added. Only the new players are played. Every earlier game is reused after its
record is checked.

## What decides it (written before any run)

For each hider: edge kept (steps saved against the full cheater) and the share caught over 20
games at 1% false flags, by the measure it was charged on, by the exact measure and by the
plain CNN detector (D0). For each of `exact`, `wide5` and `flip30` the three hiders give a curve
of edge kept against share caught by their own measure. Read the edge kept where that curve
crosses 5% caught (straight-line interpolation between neighbouring hiders; if no hider of a
model gets under 5%, the model gives no answer).

- **The worry is answered** if the `wide5` and `flip30` curves keep no more than about 10 points
  more edge than the `exact` curve at 5% caught. Then hiding costs the edge whatever the
  precision of the sight lines.
- **The result depends on precise sight lines** if the `wide5` curve keeps 30% of the edge or
  more at 5% caught, and those hiders beat the baselines below. That would be a finding in
  itself: the measure is only as strong as the server's visibility estimate, and cheats move
  into the gap.
- **Baselines from Part A**, so a weaker measure is not mistaken for a smarter hider: the full
  cheater and the Dec 18 hiders, scored by `sight_wide5_num1` and `sight_flip30_num1`. A noisy
  hider only counts as exploiting the gap if it is caught by its own measure clearly less than
  these at the same edge, and the exact measure still catches it.
- Between those two outcomes, report the gap as it is, with the caveat below.

One seed per setting, short fine-tunes (3M steps), one toy game. A gap of a few points cannot be
told apart from run-to-run spread. A clear answer here is a reason to repeat it on seeds 1 and
2, not a paper claim by itself.

## Commands

Set up as for runs 1 and 2 (`HOMELAB_RUNS.md` steps 1 and 2): `REPO`, `VOL` (the read-only copy
of the Modal volume), `OUT` (a new folder on backed-up storage), `PY`, `SELFPLAY_REPO=$REPO`,
`*_LIB` and `FIX_VAL_SELECT` unset. On p201 the environment from Dec 18 is backed up on pve1
under `tank/research/partb-runs/p201-20261218/`; restoring it to `/srv/partb` with `rsync -aH`
brings the `.venv` back as it was (its Python points at `/srv/partb/tools`).
`git pull --ff-only` in the clone after restoring.

Checks (minutes):

    $PY selfplay/tests/test_partb_stats.py       # all ok
    $PY selfplay/tests/test_evasion_report.py    # ok
    $PY selfplay/tests/test_noisy_sight.py       # all ok (real game, random and scripted play)

    # trial: 100 games per player, all models
    $PY selfplay/fresh_games.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL --out_dir /tmp/noisy_trial \
        --cut 100 --workers 4 --no_variants --sight exact nowalls wide5 flip10 flip30 lag3
    # trial: 20,000 steps of one hider, then picked up again to 40,000
    $PY selfplay/evade_train.py --init $VOL/base64_snap/cheater_s0_final.zip --league $VOL/runs/final_fix_s0/league.json \
        --coef 0.2 --sight wide5 --steps 20000 --save_every 8192 --out_dir /tmp/noisy_evade_trial
    rm /tmp/noisy_evade_trial/final.zip      # otherwise the second start sees a finished run and does nothing
    $PY selfplay/evade_train.py --init $VOL/base64_snap/cheater_s0_final.zip --league $VOL/runs/final_fix_s0/league.json \
        --coef 0.2 --sight wide5 --steps 40000 --save_every 8192 --out_dir /tmp/noisy_evade_trial

The fresh-games trial must end with "all steps finished" (it stops by itself if the exact model
ever differs from the measure leak_test writes). Its steps per game should sit near run 2's
(honest about 70, full_esp about 51). The second hider command must say it picks up from a
checkpoint and end with `final.zip` written.

Part A (about half an hour on p201 with 14 workers, a guess):

    RUN2=/path/to/run2/fresh_s0        # run 2's output folder from Dec 18, holding its scores.npz
    EV=$VOL/evade/final_fix_s0; BO=$VOL/both/final_fix_s0; R2=$RUN2/scores.npz
    MODELS="exact nowalls wide5 flip10 flip30 lag3"
    mkdir -p $OUT/noisy/evade
    $PY selfplay/fresh_games.py --run_dir $VOL/runs/final_fix_s0 --vol_root $VOL --out_dir $OUT/noisy/fresh_s0 \
        --games 10000 --honest_cal 50000 --honest_test 50000 --workers 14 --no_variants --sight $MODELS \
        --check_steps $R2 \
        --extra evade_c003=$EV/coef0p03/final.zip:0 evade_c01=$EV/coef0p1/final.zip:0 \
                evade_c015=$EV/coef0p15/final.zip:0 evade_c02=$EV/coef0p2/final.zip:0 \
                evade_c03=$EV/coef0p3/final.zip:0 \
                both_c02=$BO/coef0p2/final.zip:mixed both_c03=$BO/coef0p3/final.zip:mixed \
        --trained_against evade_c003=sight_exact_num1 evade_c01=sight_exact_num1 evade_c015=sight_exact_num1 \
                          evade_c02=sight_exact_num1 evade_c03=sight_exact_num1 \
                          both_c02=cnn_D0,sight_exact_num1 both_c03=cnn_D0,sight_exact_num1 \
        2>&1 | tee $OUT/noisy/fresh_s0_a.log

`RUN2` is run 2's output folder from Dec 18 (in the pve1 backup under `p201-20261218/`). Each
player's game lengths are compared with run 2's as soon as that player is played, and the run
stops at the first difference: the replays would not be the same games, and that must be looked
at before going on. The `sight_*` columns are not in the printed summary; they are in
`evasion.json`.

Part B (nine runs, two at a time on 16 threads, roughly 3 to 5 hours, a guess):

    for S in wide5 flip30 exact; do for C in 0.1 0.2 0.3; do
      D=$OUT/noisy/evade/${S}_coef$(echo $C | tr . p)
      $PY selfplay/evade_train.py --init $VOL/base64_snap/cheater_s0_final.zip \
          --league $VOL/runs/final_fix_s0/league.json --coef $C --sight $S --steps 3000000 \
          --num_envs 8 --seed 0 --out_dir $D > $D.log 2>&1 &
      [ $(jobs -r | wc -l) -ge 2 ] && wait -n
    done; done; wait

Part C: the Part A command again, same `--out_dir`, with these added to `--extra` and
`--trained_against`:

        nw5_c01=$OUT/noisy/evade/wide5_coef0p1/final.zip:0 ... nf30_c03=$OUT/noisy/evade/flip30_coef0p3/final.zip:0 \
        nex_c01=$OUT/noisy/evade/exact_coef0p1/final.zip:0 ... nex_c03=$OUT/noisy/evade/exact_coef0p3/final.zip:0
        nw5_c01=sight_wide5_num1 ... nf30_c03=sight_flip30_num1 ... nex_c03=sight_exact_num1

(one entry each for coef 0.1, 0.2 and 0.3 of every model, nine in all, written out in full).

What to send back: the last 60 lines of each log, `evasion.json` and `players.json` from
`$OUT/noisy/fresh_s0`, and each new hider's `train.json` and `train_log.json`.

Not to do: anything on Modal; deleting or overwriting under `$VOL`; pushes anywhere but
`eschmechel/esp-simulator`; installing anything new. If something is missing, stop and ask.
