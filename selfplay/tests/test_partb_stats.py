"""Checks for partb_stats.py and evasion_report.py. numpy only: python selfplay/tests/<file>.py"""
import sys, numpy as np, time, tempfile, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import partb_stats as S

def old_fast_ap(y, s):
    yy = y[np.argsort(-s, kind="stable")]
    hits = np.flatnonzero(yy == 1)
    return float(((np.arange(len(hits)) + 1) / (hits + 1)).mean())

def brute_ap(y, s):
    # sklearn definition by thresholds
    th = np.unique(s)[::-1]
    P = y.sum(); prev_r = 0; ap = 0
    for t in th:
        pred = s >= t
        tp = (pred & (y == 1)).sum(); r = tp / P; p = tp / pred.sum()
        ap += (r - prev_r) * p; prev_r = r
    return ap

rng = np.random.default_rng(0)
# no ties: new == old == brute
for _ in range(20):
    c = rng.normal(0.5, 1, 300); h = rng.normal(0, 1, 500)
    y = np.r_[np.ones(300), np.zeros(500)]; s = np.r_[c, h]
    a, b, d = S.average_precision(y, s), old_fast_ap(y, s), brute_ap(y, s)
    assert abs(a - b) < 1e-12 and abs(a - d) < 1e-12, (a, b, d)
# ties: new == brute, old inflated
for levels in (1, 2, 5, 20):
    c = rng.integers(0, levels, 300) + (rng.random(300) < 0.3); h = rng.integers(0, levels, 500)
    y = np.r_[np.ones(300), np.zeros(500)]; s = np.r_[c, h].astype(float)
    a, b, d = S.average_precision(y, s), old_fast_ap(y, s), brute_ap(y, s)
    assert abs(a - d) < 1e-12, (a, d)
    print(f"levels {levels}: tie-safe {a:.4f}  old {b:.4f}")
# auroc vs brute
c = rng.integers(0, 5, 200).astype(float); h = rng.integers(0, 4, 300).astype(float)
br = ((c[:, None] > h[None]).sum() + 0.5 * (c[:, None] == h[None]).sum()) / (200 * 300)
assert abs(S.auroc(c, h) - br) < 1e-12
# catch rate: target fpr is met on separate honest games
t = time.time(); fps = []; tps = []
for sd in range(30):
    r = np.random.default_rng(sd)
    out = S.catch_at_fpr(r.normal(0, 1, 40000), r.normal(0, 1, 40000), r.normal(0.5, 1, 20000), 20, 0.01, seed=sd, reps=20)
    fps.append(out["false_flags_on_test"]); tps.append(out["caught"])
print("mean false flags on test", np.mean(fps), "target 0.01; caught", np.mean(tps), "theory", end=" ")
from math import erf, sqrt
z = 2.326 - 0.5 * sqrt(20); print(0.5 * (1 - erf(z / sqrt(2))))
out = S.catch_at_fpr(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000), rng.normal(0.5, 1, 2000), 20, 0.001, reps=50)
print(json.dumps(out)); assert out["groups_drawn_with_repeats"] and not out["cutoff_resolved"]
out = S.catch_at_fpr(rng.normal(0, 1, 40000), rng.normal(0, 1, 40000), rng.normal(0.5, 1, 20000), 20, 0.01, reps=50)
print(json.dumps(out)); assert not out["groups_drawn_with_repeats"] and out["cutoff_resolved"]
d = tempfile.mkdtemp()
p = S.write_run_config(d, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "partb_stats.py"), {"seed": 1}); S.write_run_config(d, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "partb_stats.py"), {"seed": 1})
recs = [json.load(open(os.path.join(d, "run_config", f))) for f in sorted(os.listdir(os.path.join(d, "run_config")))]
assert os.path.dirname(p) == os.path.join(d, "run_config") and len(recs) >= 1 and recs[0]["git_sha"] and recs[0]["versions"]["numpy"]
print("run_config ok", recs[0]["git_sha"][:8], recs[0]["versions"])
# groups drawn with repeats: never resolved, never an interval
out = S.catch_at_fpr(rng.normal(0, 1, 1000), rng.normal(0, 1, 1000), rng.normal(0.5, 1, 2000), 400, 0.01, reps=20)
assert out["groups_drawn_with_repeats"] and not out["cutoff_resolved"] and out["caught_interval"] is None
# the calibration grouping is one fixed grouping per (games, n, seed), and uses every game
x = rng.normal(0, 1, 200000)
g1, r1 = S.calibration_groups(x, 5, 0); g2, _ = S.calibration_groups(x, 5, 0)
assert not r1 and g1.size == 40000 and np.array_equal(g1, g2)
out = S.catch_at_fpr(x, rng.normal(0, 1, 100000), rng.normal(0.5, 1, 20000), 20, 0.001, reps=20)
assert out["cutoff_resolved"] and out["calibration_groups"] == 10000, out
out = S.catch_at_fpr(x, rng.normal(0, 1, 100000), rng.normal(0.5, 1, 20000), 50, 0.001, reps=20)
assert not out["cutoff_resolved"] and not out["groups_drawn_with_repeats"], out
out = S.catch_at_fpr(x, rng.normal(0, 1, 100000), rng.normal(0.5, 1, 20000), 400, 0.01, reps=20)
assert not out["cutoff_resolved"] and out["cheater_groups"] == 50 and out["caught_interval"] is not None, out
print("resolution rules ok")
print("all ok", round(time.time() - t, 1), "s")
