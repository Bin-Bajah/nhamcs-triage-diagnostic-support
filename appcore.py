"""Helper functions for the Streamlit app (no streamlit import, so they can be tested alone)."""
import io, glob, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

ROOT = Path(__file__).resolve().parent
S1, S2, S3, S4 = (ROOT / "outputs" / f for f in ("stage1", "stage2/test1", "stage3", "stage4"))
SUM = S3 / "summary"
MODELS = ["RF", "XGB", "LGBM", "STACK", "SVM", "MLP"]
CHRONIC = ["ASTHMA", "COPD", "CHF", "CAD", "HTN", "DIABTYP1", "DIABTYP2", "CKD", "CANCER", "DEPRN", "OBESITY"]
VITALS = ["TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT"]
IMMEDR_LABELS = {"1": "1 - Immediate", "2": "2 - Emergent", "3": "3 - Urgent", "4": "4 - Semi-urgent", "5": "5 - Non-urgent", "missing": "Unknown"}

def read_csv(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() else None

def filter_df(df, fs=None, models=None):
    if df is None: return None
    df = df.copy()
    c = next((c for c in df.columns if c.lower() in ("feature_set", "fs")), None)
    if fs and c: df = df[df[c].astype(str).str.upper() == fs]
    c = next((c for c in df.columns if c.lower() == "model"), None)
    if models and c: df = df[df[c].astype(str).str.upper().isin([m.upper() for m in models])]
    return df

def filter_alpha(df, alpha):
    if df is None or "alpha" not in df.columns: return df
    return df[np.isclose(df["alpha"].astype(float), alpha)]

def class_names(processed):
    return sorted(processed["DIAG_GROUP"].dropna().unique())

def result_dirs(test, fs, model):
    """Folders holding one run each: Test 1 = 10 CV runs, Test 2 = 4 regions, Test 3 = 1 folder."""
    if test == 1: base, pat = S2 / fs / model, "run*"
    elif test == 2: base, pat = S3 / "test2" / fs / model, "*"
    else: return [S3 / "test3" / fs / model]
    return sorted(p for p in base.glob(pat) if p.is_dir())

def confusion_sum(test, fs, model):
    tot = None
    for d in result_dirs(test, fs, model):
        f = d / "confusion_matrix.npy"
        if f.exists():
            m = np.load(f); tot = m if tot is None else tot + m
    return tot

def load_preds(test, fs, model, i=0):
    ds = [d for d in result_dirs(test, fs, model) if (d / "predictions.npz").exists()]
    if not ds: return None
    z = np.load(ds[min(i, len(ds) - 1)] / "predictions.npz")
    return {k: z[k] for k in z.keys()}

def fig_png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=200, bbox_inches="tight"); return b.getvalue()

def cm_fig(cm, names, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7.5)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels([n[:22] for n in names], rotation=90, fontsize=7); ax.set_yticklabels([n[:22] for n in names], fontsize=7)
    ax.set_xlabel("Predicted group"); ax.set_ylabel("True group"); ax.set_title(title + " (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout(); return fig

def roc_fig(y, proba, names, title):
    fig, ax = plt.subplots(figsize=(7, 5.5)); aucs = []
    for k in range(proba.shape[1]):
        yk = (y == k).astype(int)
        if yk.sum() == 0 or yk.sum() == len(yk): continue
        f, t, _ = roc_curve(yk, proba[:, k]); a = auc(f, t); aucs.append(a)
        ax.plot(f, t, lw=1, label=f"{names[k][:24]} ({a:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"{title}\none-vs-rest ROC, macro AUC = {np.mean(aucs):.3f}"); ax.legend(fontsize=5.5, loc="lower right"); fig.tight_layout(); return fig

def reliability_fig(y, proba, title, bins=15):
    conf = proba.max(1); ok = (proba.argmax(1) == y); e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(conf, e) - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        m = idx == b
        if m.sum() > 0: xs.append(conf[m].mean()); ys.append(ok[m].mean())
    fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.plot(xs, ys, "o-")
    ax.set_xlabel("Mean predicted confidence (top class)"); ax.set_ylabel("Observed accuracy"); ax.set_title(title); ax.grid(alpha=.3); fig.tight_layout(); return fig

def q_from_scores(scores, alpha):
    s = np.sort(np.asarray(scores)); n = len(s)
    return float(np.quantile(s, min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0), method="higher"))

def cal_scores(cal_y, cal_proba):
    return 1 - cal_proba[np.arange(len(cal_y)), cal_y]

def pred_sets(proba, q):
    return (1 - proba) <= q

def referral_curve(y, proba, cal_y, cal_proba, alphas):
    sc = cal_scores(cal_y, cal_proba); pred = proba.argmax(1); rows = []
    for a in alphas:
        S = pred_sets(proba, q_from_scores(sc, a)); ref = S.sum(1) != 1
        rows.append(dict(alpha=float(a), referral_rate=ref.mean(), selective_acc=np.mean(pred[~ref] == y[~ref]) if (~ref).any() else np.nan))
    return pd.DataFrame(rows)

def referral_fig(curve, marks, title):
    fig, ax = plt.subplots(figsize=(6, 4.2)); ax.plot(curve.referral_rate * 100, curve.selective_acc * 100, lw=2)
    for a in marks:
        r = curve.iloc[(curve.alpha - a).abs().argmin()]; ax.scatter(r.referral_rate * 100, r.selective_acc * 100, zorder=3); ax.annotate(f"α={a}", (r.referral_rate * 100, r.selective_acc * 100), textcoords="offset points", xytext=(6, -10))
    ax.set_xlabel("Referral rate (%)"); ax.set_ylabel("Selective accuracy (%)"); ax.set_title(title); ax.grid(alpha=.3); fig.tight_layout(); return fig

def load_rfv_lookup():
    d = read_csv(ROOT / "data" / "rfv_lookup.csv")
    return d

def rfv_options(lookup):
    if lookup is None: return {}
    return {f"{r.rfv} - {r.description}": int(r.code) for r in lookup.itertuples()}

def build_rows(records, feature_columns):
    """records: list of dicts (raw inputs) -> DataFrame in the model's column order and types."""
    df = pd.DataFrame(records)
    for c in feature_columns:
        if c not in df.columns: df[c] = np.nan
    flags = [c for c in CHRONIC if c in df.columns]
    n = df[flags].fillna(0).astype(float).sum(1) if flags else 0
    if df["TOTCHRON"].isna().all(): df["TOTCHRON"] = n
    if df["NOCHRON"].isna().all(): df["NOCHRON"] = (n == 0).astype(int)
    for c in ["RFV1", "RFV2", "RFV3", "RFV4", "RFV5", "AGE", "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "PAINSCALE", "TOTCHRON"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in ["IMMEDR", "ARREMS"]:
        df[c] = df[c].apply(lambda v: "missing" if pd.isna(v) or str(v).strip() in ("", "nan", "missing") else str(int(float(v))))
    df["SEX"] = df["SEX"].astype(str).str.strip().str.capitalize()
    for c in flags + ["NOCHRON"]: df[c] = df[c].fillna(0).astype(int)
    return df[feature_columns]

def decide(proba_row, class_names_, q):
    S = np.where((1 - proba_row) <= q)[0]; S = S[np.argsort(-proba_row[S])]
    return S, (len(S) == 1)

def shap_array(sv):
    return np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)

def shap_local_fig(vals, names, title, k=10):
    o = np.argsort(-np.abs(vals))[:k]; fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh([names[i] for i in o][::-1], vals[o][::-1], color=["tab:red" if v > 0 else "tab:blue" for v in vals[o][::-1]])
    ax.set_xlabel("SHAP value (red = pushes towards this group)"); ax.set_title(title, fontsize=9); fig.tight_layout(); return fig
