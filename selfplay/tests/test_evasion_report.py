"""Checks for partb_stats.py and evasion_report.py. numpy only: python selfplay/tests/<file>.py"""
import sys, numpy as np, json, os, subprocess, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import partb_stats as S
rng = np.random.default_rng(1)
# catch_at_fpr sanity after the rewrite
fps=[];tps=[]
for sd in range(40):
    r=np.random.default_rng(sd)
    o=S.catch_at_fpr(r.normal(0,1,200000), r.normal(0,1,100000), r.normal(0.5,1,20000), 20, 0.01, seed=sd, reps=50)
    fps.append(o["false_flags_on_test"]); tps.append(o["caught"])
print("fresh layout sizes: false flags", round(np.mean(fps),4), "caught", round(np.mean(tps),3), "(theory 0.464)", o["calibration_groups"], o["test_groups"], o["cheater_groups"], o["cutoff_resolved"])
o=S.catch_at_fpr(rng.normal(0,1,200000), rng.normal(0,1,100000), rng.normal(0.5,1,20000), 20, 0.0001, reps=50); print("0.01%:", o["cutoff_resolved"], o["false_flags_on_test"], o["caught"], o["caught_interval"])
d = tempfile.mkdtemp()
# fresh layout: detector A sees speed (cheater mean shift), measure B sees leak
def mk(n, steps, leak): 
    st = rng.normal(steps, 15, n); return st, 5 - st/484*0.9 + rng.normal(0, .05, n), rng.normal(leak, 1.0, n), -(st-70)/15 + rng.normal(0, 1, n)
P = {"honest_cal": mk(200000, 71, 0), "honest_test": mk(100000, 71, 0), "full_esp": mk(20000, 51, 1.4), "hider": mk(20000, 68, 0.1), "c1": mk(20000, 65, 0.4)}
z = {}
for p,(st,rw,leak,cnn) in P.items():
    z[f"steps|{p}"]=st; z[f"reward|{p}"]=rw; z[f"stat_num1|{p}"]=leak; z[f"cnn_D0|{p}"]=cnn
np.savez_compressed(d+"/scores.npz", **z)
t=time.time()
r=subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evasion_report.py"), "--scores", d+"/scores.npz", "--out", d+"/ev.json", "--trained_against", "hider=stat_num1,cnn_D0", "--reps", "100"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-800:]); print("seconds", round(time.time()-t,1))
j=json.load(open(d+"/ev.json")); h=j["players"]["hider"]
assert abs(h["edge_kept_steps"]["value"]-0.15)<0.03, h["edge_kept_steps"]
assert j["players"]["full_esp"]["detectors"]["stat_num1"]["n20_fpr0.01"]["caught"]>0.99
m=j["mixing"]["stat_num1"]; print("mixing stat_num1 n20 1%:", {k:v["n20_fpr0.01"]["caught"] for k,v in m.items()})
assert m["1"]["n20_fpr0.01"]["caught"]>0.99 and m["0.02"]["n20_fpr0.01"]["caught"]<0.1
# old layout
os.makedirs(d+"/leak/data"); z2={}
for p in ("honest","full_esp","selfplay_C1"):
    st,rw,leak,cnn = mk(2000, {"honest":71,"full_esp":51,"selfplay_C1":65}[p], {"honest":0,"full_esp":1.4,"selfplay_C1":.4}[p])
    z2[f"cnn_D0|{p}"]=cnn.astype(np.float32); z2[f"stat_z1|{p}"]=leak.astype(np.float32)
    np.save(d+f"/leak/data/{p}_test_traj_len.npy", st.astype(int)); np.save(d+f"/leak/data/{p}_test_total_rew.npy", rw)
np.savez_compressed(d+"/leak/scores_fit0.npz", **z2)
r=subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evasion_report.py"), "--from_leak", d+"/leak", "--out", d+"/leak/ev.json", "--reps", "50"], capture_output=True, text=True)
print(r.stdout[-900:], r.stderr[-800:])
assert r.returncode==0
print("ok")
