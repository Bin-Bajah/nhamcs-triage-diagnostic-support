"""95% bootstrap CIs (1,000 resamples of the test records, seed 2026) for accuracy, macro F1 and macro AUC (OvR)."""
import numpy as np, pandas as pd
from scipy.stats import rankdata

def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.mean(np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)))

def macro_auc_ovr(y, proba):
    n, K = proba.shape
    onehot = np.eye(K, dtype=bool)[y]
    npos = onehot.sum(0).astype(float); nneg = n - npos
    ok = (npos > 0) & (nneg > 0)
    ranks = rankdata(proba, axis=0, method="average")
    auc = ((ranks * onehot).sum(0) - npos * (npos + 1) / 2) / np.where(ok, npos * nneg, 1)
    return float(auc[ok].mean())

def bootstrap(y, proba, n_boot=1000, seed=2026):
    """Returns (summary DataFrame, replicates array [n_boot x 3] = accuracy, f1_macro, auc)."""
    rng = np.random.default_rng(seed); n, K = proba.shape; pred = proba.argmax(1); reps = np.empty((n_boot, 3))
    for b in range(n_boot):
        i = rng.integers(0, n, n); yi, pi = y[i], pred[i]
        cm = np.bincount(yi * K + pi, minlength=K * K).reshape(K, K)
        reps[b] = ((yi == pi).mean(), macro_f1_from_cm(cm), macro_auc_ovr(yi, proba[i]))
    est = (float((y == pred).mean()), macro_f1_from_cm(np.bincount(y * K + pred, minlength=K * K).reshape(K, K)), macro_auc_ovr(y, proba))
    rows = [dict(metric=m, estimate=e, ci_lo=float(np.nanpercentile(reps[:, j], 2.5)), ci_hi=float(np.nanpercentile(reps[:, j], 97.5)))
            for j, (m, e) in enumerate(zip(["accuracy", "f1_macro", "auc_ovr_macro"], est))]
    return pd.DataFrame(rows), reps
