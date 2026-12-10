"""Training / tuning / evaluation of one (model, split) as specified in Sections 3 and 4."""
import os, json, time, itertools, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from preprocessing import build_preprocessor, feature_columns
from models import make_pipeline, make_clf, GRIDS
from evaluation import full_evaluation
from bootstrap import bootstrap
from config import PROC_FILE as PROC

SEED = 42
N_BOOT = int(os.environ.get("NHAMCS_NBOOT", 1000))

def load_dev(feature_set="B"):
    df = pd.read_csv(PROC, dtype={f"RFV{i}": str for i in range(1, 6)}, low_memory=False)
    dev = df[df.PERIOD == "Development"].reset_index(drop=True)
    le = LabelEncoder().fit(dev["DIAG_GROUP"])          # classes learned on development years only
    return df, dev, le

def split_proper_cal(idx, y):
    """Stratified 80:20 proper-training / calibration split (seed 42)."""
    p, c = train_test_split(idx, test_size=0.20, stratify=y[idx], random_state=SEED)
    return np.sort(p), np.sort(c)

def tune(name, fs, X, y, proper_idx):
    """Grid search on a stratified 20% subsample of the proper training set (3-fold CV, macro F1)."""
    sub, _ = train_test_split(proper_idx, train_size=0.20, stratify=y[proper_idx], random_state=SEED)
    keys = list(GRIDS[name]); combos = [dict(zip(keys, v)) for v in itertools.product(*GRIDS[name].values())]
    assert len(combos) <= 8
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED); rows = []
    Xs, ys = X.iloc[sub], y[sub]
    for params in combos:
        scores = []
        for tr, va in cv.split(Xs, ys):
            pipe = make_pipeline(name, build_preprocessor(fs), **params).fit(Xs.iloc[tr], ys[tr])
            scores.append(f1_score(ys[va], pipe.predict(Xs.iloc[va]), average="macro"))
        rows.append(dict(params=json.dumps(params), mean_f1_macro=float(np.mean(scores))))
    res = pd.DataFrame(rows)
    return json.loads(res.loc[res.mean_f1_macro.idxmax(), "params"]), res

def make_stack_pipeline(fs, params):
    """Stacked ensemble: tuned RF, XGBoost, LightGBM -> LogisticRegression; preprocessing comes before the stack."""
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression
    est = [(b.lower(), make_clf(b, **params[b])) for b in ("RF", "XGB", "LGBM")]
    stack = StackingClassifier(estimators=est, final_estimator=LogisticRegression(max_iter=1000),
                               stack_method="predict_proba", cv=5, n_jobs=1)
    return Pipeline([("prep", build_preprocessor(fs)), ("clf", stack)])

def _evaluate(pipe, cal_y, cal_proba, Xte, yte, names, d, boot):
    os.makedirs(d, exist_ok=True)
    t0 = time.time(); proba = pipe.predict_proba(Xte); t_pred = time.time() - t0
    m, cm, pc, cf, cfpc = full_evaluation(yte, proba, cal_y, cal_proba, names)
    m["time_predict_s"] = t_pred; m["n_test"] = len(yte)
    np.save(f"{d}/confusion_matrix.npy", cm); pc.to_csv(f"{d}/per_class.csv", index=False)
    cf.to_csv(f"{d}/conformal.csv", index=False); cfpc.to_csv(f"{d}/conformal_per_class.csv", index=False)
    np.savez_compressed(f"{d}/predictions.npz", y=yte, proba=proba.astype(np.float32), cal_y=cal_y, cal_proba=cal_proba.astype(np.float32))
    if boot:
        ci, reps = bootstrap(yte, proba, n_boot=N_BOOT, seed=2026)
        ci.to_csv(f"{d}/bootstrap_ci.csv", index=False); np.save(f"{d}/bootstrap_reps.npy", reps)
    return m

def run_one(name, fs, X, y, proper_idx, cal_idx, tests, names, outdir, tag, boot=False):
    """tests: dict key -> (X_test, y_test). Key 'main' is saved in outdir, others in outdir/<key>."""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    if name == "STACK":
        best = {b: tune(b, fs, X, y, proper_idx)[0] for b in ("RF", "XGB", "LGBM")}
        grid = pd.DataFrame([dict(base=b, params=json.dumps(p)) for b, p in best.items()])
    else:
        best, grid = tune(name, fs, X, y, proper_idx)
    t_tune = time.time() - t0
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pipe = (make_stack_pipeline(fs, best) if name == "STACK" else make_pipeline(name, build_preprocessor(fs), **best)).fit(X.iloc[proper_idx], y[proper_idx])
    t_fit = time.time() - t0
    assert list(pipe.classes_) == list(range(len(names))), "a class is missing from the training data"
    cal_y = y[cal_idx]; cal_proba = pipe.predict_proba(X.iloc[cal_idx])
    for key, (Xte, yte) in tests.items():
        d = outdir if key == "main" else f"{outdir}/{key}"
        m = _evaluate(pipe, cal_y, cal_proba, Xte, yte, names, d, boot)
        m.update(dict(model=name, feature_set=fs, tag=tag, test=key, n_train=len(proper_idx), n_cal=len(cal_idx),
                      hyperparameters=json.dumps(best), time_tune_s=t_tune, time_fit_s=t_fit,
                      convergence_warnings=sum("onverge" in str(x.message) for x in w),
                      n_features=int(pipe.named_steps["prep"].transform(X.iloc[proper_idx[:5]]).shape[1])))
        json.dump(m, open(f"{d}/metrics.json", "w"), indent=1, default=float)
        if key == "main": main_m = m
    pd.DataFrame(grid).to_csv(f"{outdir}/tuning_grid.csv", index=False)
    return main_m
