"""Test 1: stratified 5-fold CV repeated twice (seeds 11, 22) = 10 runs per model. Resumable: skips finished runs.
usage: python run_test1.py MODEL FEATURESET RUN_START RUN_END"""
import os, sys, os, time; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from experiments import *
from preprocessing import feature_columns

name, fs, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
df, dev, le = load_dev(fs)
y = le.transform(dev["DIAG_GROUP"]); names = list(le.classes_)
X = dev[feature_columns(fs)]
splits = []
for seed in (11, 22):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        splits.append((seed, tr, te))
for r in range(a, b + 1):
    seed, tr, te = splits[r]
    out = f"outputs/stage2/test1/{fs}/{name}/run{r:02d}"
    if os.path.exists(f"{out}/metrics.json"):
        print("skip", out); continue
    p, c = split_proper_cal(tr, y)
    t0 = time.time()
    m = run_one(name, fs, X, y, p, c, {"main": (X.iloc[te], y[te])}, names, out, f"cv_seed{seed}")
    print(f"{name} FS-{fs} run{r:02d} seed{seed}: acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f} auc={m['auc_ovr_macro']:.4f} "
          f"hp={m['hyperparameters']} total={time.time()-t0:.0f}s conv_warn={m['convergence_warnings']}", flush=True)
