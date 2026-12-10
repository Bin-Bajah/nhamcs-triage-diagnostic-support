"""Stage 4 (light): Nadeau-Bengio t-test (Test 1), McNemar (Test 3), Holm. Best = LGBM."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "stage4"; OUT.mkdir(parents=True, exist_ok=True)
SUM = ROOT / "outputs" / "stage3" / "summary"
BEST = "LGBM"; MODELS = ["RF", "XGB", "LGBM", "STACK", "SVM", "MLP"]
N_DEV = 74595; N_TEST = N_DEV // 5; N_TRAIN = N_DEV - N_TEST  # 5-fold CV

def find(cols, *keys):
    for c in cols:
        if all(k in c.lower() for k in keys):
            return c
    return None

def ttest(a, b, n_train, n_test):
    d = np.asarray(a) - np.asarray(b); J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("nan"), float("nan")
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), df=J - 1)

def holm(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    rej, adj, _, _ = multipletests(p, alpha=0.05, method="holm")
    return adj, rej

# ---------- Test 1 ----------
df = pd.read_csv(SUM / "test1_all_runs.csv")
mc, fc = find(df.columns, "model"), find(df.columns, "feature") or find(df.columns, "fs") or find(df.columns, "set")
f1c = find(df.columns, "macro", "f1")
rc = find(df.columns, "run") or find(df.columns, "seed")
if not (mc and f1c):
    sys.exit(f"Cannot find model/macro-F1 columns. Columns are: {list(df.columns)}")
df[mc] = df[mc].astype(str).str.upper()
if fc:
    df = df[df[fc].astype(str).str.upper().str.contains("B")]
if rc:
    df = df.sort_values([mc, rc])
df["_k"] = df.groupby(mc).cumcount()
piv = df.pivot(index="_k", columns=mc, values=f1c)
print("Test 1 runs per model:", piv.notna().sum().to_dict())
rows = []
for m in MODELS:
    if m == BEST or m not in piv: continue
    t, p = ttest(piv[BEST], piv[m], N_TRAIN, N_TEST)
    rows.append(dict(comparison=f"{BEST} vs {m}", mean_diff=(piv[BEST] - piv[m]).mean(), t=t, p_raw=p))
r1 = pd.DataFrame(rows); r1["p_holm"], r1["significant_0.05"] = holm(r1.p_raw)
r1.to_csv(OUT / "test1_ttest_holm.csv", index=False)
print("\nTEST 1 corrected resampled t-test (macro F1, 10 runs)\n", r1.round(4).to_string(index=False))

# ---------- Test 3 ----------
def load(m):
    f = ROOT / "outputs" / "stage3" / "test3" / "B" / m / "predictions.npz"
    z = np.load(f, allow_pickle=True)
    yt = next((z[k] for k in ("y_true", "y_test", "y", "true") if k in z), None)
    yp = next((z[k] for k in ("y_pred", "pred", "preds", "predictions") if k in z), None)
    if yp is None:
        pk = next((k for k in ("proba", "y_proba", "probs") if k in z), None)
        if pk: yp = z[pk].argmax(1)
    if yt is None or yp is None:
        sys.exit(f"{f}: cannot find y_true/y_pred. Keys: {list(z.keys())}")
    return np.asarray(yt), np.asarray(yp)

yt0, yb = load(BEST); okb = yb == yt0
rows = []
for m in MODELS:
    if m == BEST: continue
    yt, ym = load(m)
    if len(yt) != len(yt0) or not np.array_equal(yt, yt0):
        sys.exit(f"{m}: test records differ from {BEST}")
    okm = ym == yt0
    tab = [[(okb & okm).sum(), (okb & ~okm).sum()], [(~okb & okm).sum(), (~okb & ~okm).sum()]]
    b, c = tab[0][1], tab[1][0]
    res = mcnemar(tab, exact=False, correction=True)
    rows.append(dict(comparison=f"{BEST} vs {m}", acc_best=okb.mean(), acc_other=okm.mean(),
                     best_only_right=b, other_only_right=c, chi2=res.statistic, p_raw=res.pvalue))
r3 = pd.DataFrame(rows); r3["p_holm"], r3["significant_0.05"] = holm(r3.p_raw)
r3.to_csv(OUT / "test3_mcnemar_holm.csv", index=False)
print("\nTEST 3 McNemar (exact=False, correction=True)\n", r3.round(4).to_string(index=False))
print("\nSaved to", OUT)
