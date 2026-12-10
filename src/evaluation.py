"""Objective 3 metrics: classification, calibration, conformal/referral."""
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix)
from conformal import conformal_threshold, prediction_sets, referral_decision

ALPHAS = (0.05, 0.10, 0.20)

def brier_multiclass(y, proba, K):
    onehot = np.eye(K)[y]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))

def ece_top(y, proba, n_bins=15):
    conf = proba.max(axis=1); pred = proba.argmax(axis=1); correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)

def reliability_bins(y, proba, n_bins=15):
    conf = proba.max(axis=1); correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = [dict(bin=b, lo=edges[b], hi=edges[b+1], n=int((idx == b).sum()),
                 mean_conf=float(conf[idx == b].mean()) if (idx == b).any() else np.nan,
                 accuracy=float(correct[idx == b].mean()) if (idx == b).any() else np.nan) for b in range(n_bins)]
    return pd.DataFrame(rows)

def classification_metrics(y, proba, K):
    pred = proba.argmax(axis=1); labels = np.arange(K)
    pm, rm, fm, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, labels=labels, average="weighted", zero_division=0)
    top3 = np.argsort(-proba, axis=1)[:, :3]
    return dict(accuracy=accuracy_score(y, pred), precision_macro=pm, precision_weighted=pw,
                recall_macro=rm, recall_weighted=rw, f1_macro=fm, f1_weighted=fw,
                auc_ovr_macro=roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=labels),
                top3_accuracy=float(np.mean((top3 == y[:, None]).any(axis=1))),
                brier=brier_multiclass(y, proba, K), ece=ece_top(y, proba))

def per_class_table(y, proba, K, names):
    pred = proba.argmax(axis=1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=np.arange(K), zero_division=0)
    return pd.DataFrame(dict(group=names, precision=p, recall=r, f1=f, support=s))

def conformal_metrics(cal_proba, cal_y, test_proba, test_y, K, names, alphas=ALPHAS):
    rows, per_cls = [], []
    pred = test_proba.argmax(axis=1)
    for a in alphas:
        q = conformal_threshold(cal_proba, cal_y, alpha=a)
        sets = prediction_sets(test_proba, q)
        covered = sets[np.arange(len(test_y)), test_y]
        sugg = referral_decision(sets) == "Suggest"
        rows.append(dict(alpha=a, q_hat=float(q), coverage=float(covered.mean()), avg_set_size=float(sets.sum(1).mean()),
                         referral_rate=float(1 - sugg.mean()),
                         selective_accuracy=float((pred[sugg] == test_y[sugg]).mean()) if sugg.any() else np.nan,
                         empty_set_rate=float((sets.sum(1) == 0).mean())))
        for k in range(K):
            m = test_y == k
            per_cls.append(dict(alpha=a, group=names[k], n=int(m.sum()), coverage=float(covered[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(per_cls)

def full_evaluation(test_y, test_proba, cal_y, cal_proba, names):
    K = len(names)
    m = classification_metrics(test_y, test_proba, K)
    cm = confusion_matrix(test_y, test_proba.argmax(axis=1), labels=np.arange(K))
    pc = per_class_table(test_y, test_proba, K, names)
    cf, cfpc = conformal_metrics(cal_proba, cal_y, test_proba, test_y, K, names)
    return m, cm, pc, cf, cfpc
