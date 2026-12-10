"""Stage 3 summaries: Test 1/2/3 comparison of all models, feature-set comparison, conformal results, figures."""
import os, sys, glob, json; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from experiments import load_dev
from evaluation import reliability_bins
OUT = "outputs/stage3/summary"; os.makedirs(OUT, exist_ok=True)
_, dev, le = load_dev("B"); names = list(le.classes_)
M6 = ["SVM", "MLP", "RF", "XGB", "LGBM", "STACK"]
MET = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "auc_ovr_macro", "top3_accuracy", "brier", "ece"]
import subprocess
_r = subprocess.run([sys.executable, "best_model.py"], capture_output=True, text=True)
BEST = _r.stdout.strip().splitlines()[-1] if _r.stdout.strip() else "STACK"   # fallback only if Test 1 is not finished
rd = lambda p: json.load(open(p))
# ---------- Test 1 ----------
t1 = []
for fs in "AB":
    for m in M6:
        for p in sorted(glob.glob(f"outputs/stage2/test1/{fs}/{m}/run*/metrics.json")):
            j = rd(p); j["run"] = int(p.split("run")[-1][:2]); t1.append(j)
T1 = pd.DataFrame(t1); T1.to_csv(f"{OUT}/test1_all_runs.csv", index=False)
g = T1.groupby(["feature_set", "model"])[MET].agg(["mean", "std"]); g.columns = [f"{a}_{b}" for a, b in g.columns]
g["n_runs"] = T1.groupby(["feature_set", "model"]).size(); g.round(4).to_csv(f"{OUT}/test1_summary_mean_sd.csv")
cf = []
for fs in "AB":
    for m in M6:
        for p in glob.glob(f"outputs/stage2/test1/{fs}/{m}/run*/conformal.csv"):
            c = pd.read_csv(p); c["model"] = m; c["feature_set"] = fs; cf.append(c)
if cf:
    C = pd.concat(cf).groupby(["feature_set", "model", "alpha"])[["coverage", "avg_set_size", "referral_rate", "selective_accuracy"]].agg(["mean", "std"])
    C.columns = [f"{a}_{b}" for a, b in C.columns]; C.round(4).to_csv(f"{OUT}/test1_conformal_summary.csv")
# ---------- Test 2 ----------
rows, reps = [], {}
for fs in "AB":
    for m in M6:
        for reg in ["Northeast", "Midwest", "South", "West"]:
            d = f"outputs/stage3/test2/{fs}/{m}/{reg}"
            if not os.path.exists(f"{d}/metrics.json"): continue
            j = rd(f"{d}/metrics.json"); ci = pd.read_csv(f"{d}/bootstrap_ci.csv").set_index("metric")
            for k in ("accuracy", "f1_macro", "auc_ovr_macro"):
                j[f"{k}_lo"], j[f"{k}_hi"] = ci.loc[k, "ci_lo"], ci.loc[k, "ci_hi"]
            j["region"] = reg; rows.append(j); reps[(fs, m, reg)] = np.load(f"{d}/bootstrap_reps.npy")
T2 = pd.DataFrame(rows)
if len(T2):
    cols = ["feature_set", "model", "region"] + MET + [f"{k}_{s}" for k in ("accuracy", "f1_macro", "auc_ovr_macro") for s in ("lo", "hi")] + ["n_test"]
    T2[cols].round(4).to_csv(f"{OUT}/test2_by_region.csv", index=False)
    mean_rows = []
    for (fs, m), grp in T2.groupby(["feature_set", "model"]):
        if len(grp) < 4: continue
        r = dict(feature_set=fs, model=m, **{k: grp[k].mean() for k in MET})
        arr = np.mean([reps[(fs, m, reg)] for reg in grp.region], axis=0)          # mean over the 4 regions, per bootstrap replicate
        for j, k in enumerate(("accuracy", "f1_macro", "auc_ovr_macro")):
            r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(arr[:, j], 2.5), np.nanpercentile(arr[:, j], 97.5)
        mean_rows.append(r)
    pd.DataFrame(mean_rows).round(4).to_csv(f"{OUT}/test2_mean_over_regions.csv", index=False)
    cfr = []
    for fs in "AB":
        for m in M6:
            for reg in ["Northeast", "Midwest", "South", "West"]:
                p = f"outputs/stage3/test2/{fs}/{m}/{reg}/conformal.csv"
                if os.path.exists(p): c = pd.read_csv(p); c["feature_set"], c["model"], c["region"] = fs, m, reg; cfr.append(c)
    pd.concat(cfr).round(4).to_csv(f"{OUT}/test2_conformal.csv", index=False)
# ---------- Test 3 (main 2021-2022 and supplementary 2020) ----------
for key, label in (("main", "test3"), ("supp2020", "supp2020")):
    rows, cfr, pcr = [], [], []
    for fs in "AB":
        for m in M6:
            d = f"outputs/stage3/test3/{fs}/{m}" + ("" if key == "main" else "/supp2020")
            if not os.path.exists(f"{d}/metrics.json"): continue
            j = rd(f"{d}/metrics.json"); ci = pd.read_csv(f"{d}/bootstrap_ci.csv").set_index("metric") if os.path.exists(f"{d}/bootstrap_ci.csv") else None
            if ci is not None:
                for k in ("accuracy", "f1_macro", "auc_ovr_macro"): j[f"{k}_lo"], j[f"{k}_hi"] = ci.loc[k, "ci_lo"], ci.loc[k, "ci_hi"]
            rows.append(j)
            c = pd.read_csv(f"{d}/conformal.csv"); c["feature_set"], c["model"] = fs, m; cfr.append(c)
            pc = pd.read_csv(f"{d}/conformal_per_class.csv"); pc["feature_set"], pc["model"] = fs, m; pcr.append(pc)
    if rows:
        T3 = pd.DataFrame(rows); keep = [c for c in ["feature_set", "model"] + MET + [c for c in T3.columns if c.endswith(("_lo", "_hi"))] + ["time_tune_s", "time_fit_s", "time_predict_s", "n_test", "hyperparameters"] if c in T3.columns]
        T3[keep].round(4).to_csv(f"{OUT}/{label}_metrics_ci.csv", index=False)
        pd.concat(cfr).round(4).to_csv(f"{OUT}/{label}_conformal.csv", index=False); pd.concat(pcr).round(4).to_csv(f"{OUT}/{label}_conformal_per_class.csv", index=False)
        T3[T3.feature_set == "B"][["model", "hyperparameters"]].to_csv(f"{OUT}/final_hyperparameters_{label}.csv", index=False)
# ---------- ranking and feature-set comparison ----------
lines = []
sel = lambda df, fs: df[df.feature_set == fs].set_index("model")
for label, path in (("Test 1", f"{OUT}/test1_summary_mean_sd.csv"), ("Test 3", f"{OUT}/test3_metrics_ci.csv")):
    if not os.path.exists(path): continue
    d = pd.read_csv(path); b = d[d.feature_set == "B"].set_index("model"); col = "f1_macro_mean" if label == "Test 1" else "f1_macro"
    lines.append(f"{label} ranking by macro F1 (Feature Set B):\n" + b[col].sort_values(ascending=False).round(4).to_string())
    fsr = []
    for m in ["SVM", "MLP", BEST]:
        if m in set(d[d.feature_set == "A"].model) and m in b.index:
            a = d[d.feature_set == "A"].set_index("model")
            for k in ("f1_macro", "auc_ovr_macro", "accuracy"):
                kk = f"{k}_mean" if label == "Test 1" else k
                fsr.append(dict(test=label, model=m, metric=k, feature_set_A=a.loc[m, kk], feature_set_B=b.loc[m, kk], gain=b.loc[m, kk] - a.loc[m, kk]))
    pd.DataFrame(fsr).round(4).to_csv(f"{OUT}/feature_set_comparison_{label.replace(' ', '').lower()}.csv", index=False)
open(f"{OUT}/ranking.txt", "w").write(f"Best ensemble (Test 1 macro F1, Feature Set B): {BEST}\n\n" + "\n\n".join(lines))
# ---------- figures ----------
fig, ax = plt.subplots(figsize=(9, 4.5)); w = 0.27; x = np.arange(len(M6))
for i, (lab, path, col) in enumerate((("Test 1", f"{OUT}/test1_summary_mean_sd.csv", "f1_macro_mean"), ("Test 2", f"{OUT}/test2_mean_over_regions.csv", "f1_macro"), ("Test 3", f"{OUT}/test3_metrics_ci.csv", "f1_macro"))):
    if os.path.exists(path):
        d = pd.read_csv(path); d = d[d.feature_set == "B"].set_index("model"); ax.bar(x + (i - 1) * w, [d[col].get(m, np.nan) for m in M6], w, label=lab)
ax.set_xticks(x); ax.set_xticklabels(M6); ax.set_ylabel("Macro F1 (Feature Set B)"); ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/macro_f1_by_test.png", dpi=150); plt.close(fig)
ms = [m for m in M6 if os.path.exists(f"outputs/stage3/test3/B/{m}/predictions.npz")]
if ms:
    fig, axs = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.8), squeeze=False)
    for ax, m in zip(axs[0], ms):
        z = np.load(f"outputs/stage3/test3/B/{m}/predictions.npz"); b = reliability_bins(z["y"], z["proba"].astype(float))
        ax.plot([0, 1], [0, 1], "k--"); ax.plot(b.mean_conf, b.accuracy, "o-"); ax.set_title(f"{m} (Test 3)"); ax.set_xlabel("Confidence")
    axs[0, 0].set_ylabel("Accuracy"); fig.tight_layout(); fig.savefig(f"{OUT}/test3_reliability.png", dpi=150); plt.close(fig)
    for m in ms:
        cm = np.load(f"outputs/stage3/test3/B/{m}/confusion_matrix.npy"); pd.DataFrame(cm, index=names, columns=names).to_csv(f"{OUT}/test3_B_{m}_confusion_counts.csv")
        f2, a2 = plt.subplots(figsize=(9, 7.5)); r = 100 * cm / cm.sum(1, keepdims=True); im = a2.imshow(r, cmap="Blues", vmin=0, vmax=100)
        a2.set_xticks(range(len(names))); a2.set_yticks(range(len(names))); a2.set_xticklabels([n[:18] for n in names], rotation=90, fontsize=7); a2.set_yticklabels([n[:18] for n in names], fontsize=7)
        a2.set_title(f"{m} Test 3 confusion matrix (row %)"); f2.colorbar(im); f2.tight_layout(); f2.savefig(f"{OUT}/test3_B_{m}_confusion.png", dpi=150); plt.close(f2)
print(open(f"{OUT}/ranking.txt").read()); print("\nFiles in", OUT)
