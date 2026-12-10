"""Stage 4 (heavy): retrain LGBM (Test 3 setup, Feature Set B), SHAP TreeExplainer on 2,000 test records (seed 42)."""
import os, sys, json, time
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from experiments import load_dev, split_proper_cal
from preprocessing import feature_columns, build_preprocessor
from models import make_pipeline

OUT = Path("outputs/stage4"); OUT.mkdir(parents=True, exist_ok=True)
fs = "B"
hp = json.loads(pd.read_csv("outputs/stage3/summary/final_hyperparameters_test3.csv").set_index("model").loc["LGBM", "hyperparameters"])
print("LGBM hyperparameters:", hp)
df, dev, le = load_dev(fs); y = le.transform(dev["DIAG_GROUP"]); names = list(le.classes_); X = dev[feature_columns(fs)]
t21 = df[df.PERIOD == "Temporal test"].reset_index(drop=True)
Xt, yt = t21[feature_columns(fs)], le.transform(t21["DIAG_GROUP"])
p, c = split_proper_cal(np.arange(len(dev)), y)

pipe = make_pipeline("LGBM", build_preprocessor(fs))
print("Pipeline steps:", [s[0] for s in pipe.steps])
pipe.steps[-1][1].set_params(**hp)
t0 = time.time(); pipe.fit(X.iloc[p], y[p]); print(f"fitted in {time.time()-t0:.0f}s")
proba = pipe.predict_proba(Xt); print(f"refit Test 3: accuracy={np.mean(proba.argmax(1)==yt):.4f} (saved run reported 0.5448)")

# conformal (alpha=0.10) from the refit model's calibration scores
cp = pipe.predict_proba(X.iloc[c]); cy = y[c]
s = np.sort(1 - cp[np.arange(len(cy)), cy]); n = len(s)
q = np.quantile(s, min(np.ceil((n + 1) * 0.9) / n, 1.0), method="higher")
S = (1 - proba) <= q; ref = S.sum(1) != 1; pred = proba.argmax(1)

# sample of 2,000 test records (seed 42)
idx = np.random.RandomState(42).choice(len(Xt), 2000, replace=False)
Xs = pipe[:-1].transform(Xt.iloc[idx]); Xs = Xs.toarray() if hasattr(Xs, "toarray") else np.asarray(Xs)
try: fn = list(pipe[:-1].get_feature_names_out())
except Exception: fn = [f"f{i}" for i in range(Xs.shape[1])]
fn = [str(f).split("__", 1)[-1] for f in fn]
clf = pipe.steps[-1][1]
t0 = time.time(); sv = shap.TreeExplainer(clf).shap_values(Xs); print(f"SHAP done in {time.time()-t0:.0f}s")
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)   # (n, features, classes)
assert sv.shape[1] == len(fn), (sv.shape, len(fn))

# (a) global importance: mean |SHAP| per feature, summed over the 16 classes
imp = np.abs(sv).mean(0).sum(1)
gi = pd.DataFrame({"feature": fn, "mean_abs_shap": imp}).sort_values("mean_abs_shap", ascending=False)
gi.to_csv(OUT / "shap_global_importance_all.csv", index=False); top = gi.head(20)
print("\nTOP 20 FEATURES\n", top.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(top.feature[::-1], top.mean_abs_shap[::-1])
ax.set_xlabel("Mean |SHAP value| (summed over diagnosis groups)"); ax.set_title("LGBM, Test 3: top 20 features"); fig.tight_layout(); fig.savefig(OUT / "shap_global_top20.png", dpi=200)

# (b) three local cases from the sample
ys, ps, rs = yt[idx], pred[idx], ref[idx]
cands = {"Correct suggestion": np.where(~rs & (ps == ys))[0], "Incorrect suggestion": np.where(~rs & (ps != ys))[0], "Referred": np.where(rs)[0]}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5)); rows = []
for ax, (lab, ii) in zip(axes, cands.items()):
    if len(ii) == 0: ax.set_title(f"{lab}: none in sample"); continue
    j = ii[0]; k = ps[j]; v = sv[j, :, k]; o = np.argsort(-np.abs(v))[:10]
    ax.barh([fn[i] for i in o][::-1], v[o][::-1], color=["tab:red" if x > 0 else "tab:blue" for x in v[o][::-1]])
    inset = [names[m] for m in np.where(S[idx[j]])[0]]
    ax.set_title(f"{lab}\ntrue: {names[ys[j]]} | predicted: {names[k]}\nset: {', '.join(inset) or '(empty)'}", fontsize=8)
    ax.set_xlabel(f"SHAP value for '{names[k]}'")
    for i in o: rows.append(dict(case=lab, test_row=int(idx[j]), true=names[ys[j]], predicted=names[k], feature=fn[i], shap=v[i]))
fig.tight_layout(); fig.savefig(OUT / "shap_local_cases.png", dpi=200)
pd.DataFrame(rows).to_csv(OUT / "shap_local_cases.csv", index=False)
print("\nSaved to", OUT.resolve())
