"""Test 2: leave one US region out (4 runs per model). usage: python run_test2.py MODEL FEATURESET"""
import os, sys, time; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np
from experiments import load_dev, split_proper_cal, run_one
from preprocessing import feature_columns
name, fs = sys.argv[1], sys.argv[2]
df, dev, le = load_dev(fs); y = le.transform(dev["DIAG_GROUP"]); names = list(le.classes_); X = dev[feature_columns(fs)]
for region in ["Northeast", "Midwest", "South", "West"]:
    out = f"outputs/stage3/test2/{fs}/{name}/{region}"
    if os.path.exists(f"{out}/metrics.json"): print("skip", out); continue
    te = np.where(dev.REGION == region)[0]; tr = np.where(dev.REGION != region)[0]
    assert not set(tr) & set(te)
    p, c = split_proper_cal(tr, y); t0 = time.time()
    m = run_one(name, fs, X, y, p, c, {"main": (X.iloc[te], y[te])}, names, out, f"hold_{region}", boot=True)
    print(f"{name} FS-{fs} Test2 {region}: acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f} auc={m['auc_ovr_macro']:.4f} hp={m['hyperparameters']} {time.time()-t0:.0f}s", flush=True)
