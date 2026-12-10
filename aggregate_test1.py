import os, sys, glob, json, os; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from experiments import load_dev
from evaluation import reliability_bins
FS = sys.argv[1] if len(sys.argv) > 1 else "B"
OUT = "outputs/stage2"; os.makedirs(OUT, exist_ok=True)
_, dev, le = load_dev(FS); names = list(le.classes_)
models = sorted(os.listdir(f"{OUT}/test1/{FS}"))
METRICS = ["accuracy","precision_macro","precision_weighted","recall_macro","recall_weighted","f1_macro","f1_weighted",
           "auc_ovr_macro","top3_accuracy","brier","ece"]
runs, cfs, hps = [], [], []
cmsum, pcs = {}, {}
fig, axs = plt.subplots(1, len(models), figsize=(5*len(models), 4.5), squeeze=False)
for mi, m in enumerate(models):
    dirs = sorted(glob.glob(f"{OUT}/test1/{FS}/{m}/run*")); assert len(dirs) == 10, (m, len(dirs))
    cm = 0; bins = []; pcl = []
    for i, d in enumerate(dirs):
        j = json.load(open(f"{d}/metrics.json")); j["run"] = i; runs.append(j)
        hps.append(dict(model=m, run=i, tag=j["tag"], hyperparameters=j["hyperparameters"]))
        c = pd.read_csv(f"{d}/conformal.csv"); c["model"] = m; c["run"] = i; cfs.append(c)
        cm = cm + np.load(f"{d}/confusion_matrix.npy"); pcl.append(pd.read_csv(f"{d}/per_class.csv"))
        z = np.load(f"{d}/predictions.npz"); bins.append(reliability_bins(z["y"], z["proba"]))
    cmsum[m] = cm
    pd.DataFrame(cm, index=names, columns=names).to_csv(f"{OUT}/test1_{FS}_{m}_confusion_counts.csv")
    pd.DataFrame(100*cm/cm.sum(1, keepdims=True), index=names, columns=names).round(1).to_csv(f"{OUT}/test1_{FS}_{m}_confusion_rowpct.csv")
    pc = pd.concat(pcl).groupby("group")[["precision","recall","f1"]].agg(["mean","std"]); pc.columns = ["_".join(c) for c in pc.columns]
    pc["support_total"] = pd.concat(pcl).groupby("group")["support"].sum(); pc.to_csv(f"{OUT}/test1_{FS}_{m}_per_class.csv")
    b = pd.concat(bins).groupby("bin").agg(n=("n","sum"), conf=("mean_conf","mean"), acc=("accuracy","mean")); ax = axs[0, mi]
    ax.plot([0,1],[0,1],"k--"); ax.plot(b.conf, b.acc, "o-"); ax.set_title(f"{m} (Feature Set {FS}, Test 1 pooled)"); ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Observed accuracy")
    # confusion heatmap
    f2, a2 = plt.subplots(figsize=(9, 7.5)); r = 100*cm/cm.sum(1, keepdims=True)
    im = a2.imshow(r, cmap="Blues", vmin=0, vmax=100); a2.set_xticks(range(len(names))); a2.set_yticks(range(len(names)))
    a2.set_xticklabels([n[:18] for n in names], rotation=90, fontsize=7); a2.set_yticklabels([n[:18] for n in names], fontsize=7)
    a2.set_xlabel("Predicted"); a2.set_ylabel("True"); a2.set_title(f"{m} Test 1 confusion matrix, row-normalised %, summed over 10 runs"); f2.colorbar(im); f2.tight_layout()
    f2.savefig(f"{OUT}/test1_{FS}_{m}_confusion.png", dpi=150); plt.close(f2)
fig.tight_layout(); fig.savefig(f"{OUT}/test1_{FS}_reliability.png", dpi=150)
R = pd.DataFrame(runs); R.to_csv(f"{OUT}/test1_{FS}_all_runs.csv", index=False)
S = R.groupby("model")[METRICS].agg(["mean","std"]); S.columns = [f"{a}_{b}" for a, b in S.columns]; S.round(4).to_csv(f"{OUT}/test1_{FS}_summary_mean_sd.csv")
T = R.groupby("model")[["time_tune_s","time_fit_s","time_predict_s","n_features","convergence_warnings"]].agg(["mean","std"]); T.columns = ["_".join(c) for c in T.columns]; T.round(3).to_csv(f"{OUT}/test1_{FS}_timing.csv")
C = pd.concat(cfs); CS = C.groupby(["model","alpha"])[["coverage","avg_set_size","referral_rate","selective_accuracy","empty_set_rate"]].agg(["mean","std"]); CS.columns = ["_".join(c) for c in CS.columns]; CS.round(4).to_csv(f"{OUT}/test1_{FS}_conformal_summary.csv")
pd.DataFrame(hps).to_csv(f"{OUT}/test1_{FS}_hyperparameters_all_runs.csv", index=False)
pd.set_option("display.width", 250)
print(S.round(4).T.to_string()); print(); print(CS.round(3).to_string()); print(); print(T.round(1).to_string())
print(pd.DataFrame(hps).groupby(["model","hyperparameters"]).size())
