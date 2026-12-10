"""Stage 4 (light): subgroup check, coverage under shift, referral vs selective accuracy. LGBM, Feature Set B, Test 3."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

OUT = Path("outputs/stage4"); OUT.mkdir(parents=True, exist_ok=True)
z = np.load("outputs/stage3/test3/B/LGBM/predictions.npz")
y, P, cy, cP = z["y"], z["proba"], z["cal_y"], z["cal_proba"]
K = P.shape[1]

def qhat(alpha):
    s = np.sort(1 - cP[np.arange(len(cy)), cy]); n = len(s)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(s, level, method="higher")

def sets_for(alpha):
    S = (1 - P) <= qhat(alpha)
    return S, S.sum(1) != 1  # referred if set size is 0 or >=2

pred = P.argmax(1)
print(f"Test 3 LGBM: n={len(y)}, accuracy={np.mean(pred == y):.4f}, macro F1={f1_score(y, pred, average='macro'):.4f}")

# class names + test metadata (same row order as run_test3)
df = pd.read_csv("data/processed/nhamcs_ed_processed.csv.gz")
t = df[df.PERIOD == "Temporal test"].reset_index(drop=True)
assert len(t) == len(y), f"row mismatch {len(t)} vs {len(y)}"
names = sorted(df[df.PERIOD == "Development"].DIAG_GROUP.unique()) if (df.PERIOD == "Development").any() else None
if names is None or len(names) != K:
    names = sorted(df.DIAG_GROUP.dropna().unique())
if len(names) != K:
    names = [f"class{i}" for i in range(K)]  # fallback; LabelEncoder sorts alphabetically

# ---- (f) subgroup check ----
print("\nSEX values:", t.SEX.value_counts(dropna=False).to_dict(), "| AGE range:", t.AGE.min(), "-", t.AGE.max())
age = pd.to_numeric(t.AGE, errors="coerce")
groups = {"Female": t.SEX.astype(str).isin(["1", "1.0", "Female"]), "Male": t.SEX.astype(str).isin(["2", "2.0", "Male"]),
          "Age 0-17": age.between(0, 17), "Age 18-64": age.between(18, 64), "Age 65+": age >= 65, "All": pd.Series(True, index=t.index)}
rows = []
for alpha in (0.05, 0.10, 0.20):
    S, ref = sets_for(alpha); cov = S[np.arange(len(y)), y]
    for g, m in groups.items():
        m = m.values
        if m.sum() == 0: continue
        rows.append(dict(alpha=alpha, subgroup=g, n=int(m.sum()), macro_f1=f1_score(y[m], pred[m], average="macro"),
                         accuracy=np.mean(pred[m] == y[m]), coverage=cov[m].mean(), referral_rate=ref[m].mean(),
                         selective_acc=np.mean(pred[m][~ref[m]] == y[m][~ref[m]]) if (~ref[m]).any() else np.nan))
sub = pd.DataFrame(rows); sub.to_csv(OUT / "subgroup_test3.csv", index=False)
print("\nSUBGROUPS (alpha=0.10)\n", sub[sub.alpha == 0.10].drop(columns="alpha").round(4).to_string(index=False))

# ---- (g) coverage under shift + referral vs selective accuracy ----
rows = []
for alpha in (0.05, 0.10, 0.20):
    S, ref = sets_for(alpha)
    rows.append(dict(alpha=alpha, target=1 - alpha, coverage=S[np.arange(len(y)), y].mean(), avg_set_size=S.sum(1).mean(),
                     referral_rate=ref.mean(), selective_acc=np.mean(pred[~ref] == y[~ref])))
cs = pd.DataFrame(rows); cs.to_csv(OUT / "coverage_under_shift_test3.csv", index=False)
print("\nCOVERAGE UNDER SHIFT (Test 3)\n", cs.round(4).to_string(index=False))

S, ref = sets_for(0.10); cov = S[np.arange(len(y)), y]
pc = pd.DataFrame({"group": [names[k] for k in range(K)], "n": np.bincount(y, minlength=K),
                   "coverage": [cov[y == k].mean() if (y == k).any() else np.nan for k in range(K)]})
pc.to_csv(OUT / "coverage_per_group_test3_alpha010.csv", index=False)
print("\nCOVERAGE PER DIAGNOSIS GROUP (alpha=0.10)\n", pc.round(4).to_string(index=False))

grid = np.round(np.arange(0.04, 0.31, 0.01), 2); rr, sa = [], []
for a in grid:
    _, r = sets_for(a); rr.append(r.mean()); sa.append(np.mean(pred[~r] == y[~r]) if (~r).sum() > 0 else np.nan)
pd.DataFrame(dict(alpha=grid, referral_rate=rr, selective_acc=sa)).to_csv(OUT / "referral_vs_selective_acc_test3.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(np.array(rr) * 100, np.array(sa) * 100, lw=2)
for a in (0.05, 0.10, 0.20):
    i = list(grid).index(a); ax.scatter(rr[i] * 100, sa[i] * 100, zorder=3); ax.annotate(f"α={a}", (rr[i] * 100, sa[i] * 100), textcoords="offset points", xytext=(6, -10))
ax.set_xlabel("Referral rate (%)"); ax.set_ylabel("Selective accuracy (%)"); ax.set_title("LGBM, Test 3: referral rate vs selective accuracy"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "referral_vs_selective_acc_test3.png", dpi=200)
print("\nSaved to", OUT.resolve())
