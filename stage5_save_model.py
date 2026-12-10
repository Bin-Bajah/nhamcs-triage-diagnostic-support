"""Stage 5: retrain LGBM (Feature Set B) on ALL development data (2016-2019), 80:20 proper/calibration split,
and save with joblib. For the app's prediction module ONLY - never used to report performance."""
import os, sys, json, time
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd, joblib
from experiments import load_dev, split_proper_cal
from preprocessing import feature_columns, build_preprocessor
from models import make_pipeline

fs = "B"; ALPHAS = (0.05, 0.10, 0.20)
hp = json.loads(pd.read_csv("outputs/stage3/summary/final_hyperparameters_test3.csv").set_index("model").loc["LGBM", "hyperparameters"])
df, dev, le = load_dev(fs)
assert set(dev.YEAR) <= {2016, 2017, 2018, 2019}, "development data must be 2016-2019 only"
y = le.transform(dev["DIAG_GROUP"]); cols = feature_columns(fs); X = dev[cols]
p, c = split_proper_cal(np.arange(len(dev)), y)
print(f"development n={len(dev)}, proper={len(p)}, calibration={len(c)}, hyperparameters={hp}")

pipe = make_pipeline("LGBM", build_preprocessor(fs)); pipe.steps[-1][1].set_params(**hp)
t0 = time.time(); pipe.fit(X.iloc[p], y[p]); print(f"fitted in {time.time()-t0:.0f}s")

cp = pipe.predict_proba(X.iloc[c]); scores = np.sort(1 - cp[np.arange(len(c)), y[c]]); n = len(scores)
q = {a: float(np.quantile(scores, min(np.ceil((n + 1) * (1 - a)) / n, 1.0), method="higher")) for a in ALPHAS}
print("conformal thresholds:", {a: round(v, 4) for a, v in q.items()})

bundle = dict(pipeline=pipe, label_encoder=le, class_names=list(le.classes_), feature_columns=cols, feature_set=fs,
              hyperparameters=hp, q_hat=q, cal_scores=scores, n_development=len(dev), n_proper=len(p), n_calibration=n,
              note="Final model for the application only; performance is reported from Tests 1-3.")
os.makedirs("models", exist_ok=True); path = "models/final_lgbm_B.joblib"
joblib.dump(bundle, path, compress=3)

# reload check
b = joblib.load(path); a1 = b["pipeline"].predict_proba(X.iloc[:5]); a0 = pipe.predict_proba(X.iloc[:5])
assert np.allclose(a0, a1), "reloaded model differs"
S = (1 - a1) <= b["q_hat"][0.10]
print("reload OK | file size:", round(os.path.getsize(path) / 1e6, 1), "MB")
print("sample: predicted =", [b["class_names"][k] for k in a1.argmax(1)], "| set sizes @0.10 =", S.sum(1).tolist())
