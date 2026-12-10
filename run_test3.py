"""Test 3: train on 2016-2019, test on 2021-2022 (main) and 2020 (supplementary). usage: python run_test3.py MODEL FEATURESET"""
import os, sys, time; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np
from experiments import load_dev, split_proper_cal, run_one
from preprocessing import feature_columns
name, fs = sys.argv[1], sys.argv[2]
out = f"outputs/stage3/test3/{fs}/{name}"
if os.path.exists(f"{out}/metrics.json"): print("skip", out); sys.exit()
df, dev, le = load_dev(fs); y = le.transform(dev["DIAG_GROUP"]); names = list(le.classes_); X = dev[feature_columns(fs)]
t21 = df[df.PERIOD == "Temporal test"]; s20 = df[df.PERIOD == "Supplementary 2020"]
assert set(t21.YEAR) == {2021, 2022} and set(s20.YEAR) == {2020} and not (set(dev.YEAR) & {2020, 2021, 2022})
tests = {"main": (t21[feature_columns(fs)], le.transform(t21["DIAG_GROUP"])),
         "supp2020": (s20[feature_columns(fs)], le.transform(s20["DIAG_GROUP"]))}
p, c = split_proper_cal(np.arange(len(dev)), y); t0 = time.time()
m = run_one(name, fs, X, y, p, c, tests, names, out, "temporal", boot=True)
print(f"{name} FS-{fs} Test3: acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f} auc={m['auc_ovr_macro']:.4f} hp={m['hyperparameters']} {time.time()-t0:.0f}s", flush=True)
