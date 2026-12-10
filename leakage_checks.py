"""Stage 2 leakage-check evidence: each check prints PASS/FAIL with the numbers behind it."""
import os, sys, re; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from experiments import load_dev, split_proper_cal
from preprocessing import build_preprocessor, feature_columns, FEATURE_SETS
from models import make_pipeline
res = []
def chk(name, ok, detail): res.append((name, ok, detail)); print(("PASS" if ok else "FAIL"), "-", name, "|", detail)
df, dev, le = load_dev("B"); y = le.transform(dev.DIAG_GROUP); X = dev[feature_columns("B")]
vu = pd.read_csv("outputs/stage1/variable_use_table.csv")
# 1 inputs vs variable-use table and forbidden patterns
allowed = set(vu[vu.use == "Input"].variable); cols = set(feature_columns("B"))
chk("Model columns are all flagged 'Input' in the variable-use table", cols <= allowed, f"{len(cols)} columns used, all in the {len(allowed)} allowed inputs")
forb = re.compile(r"^(DIAG[2-5]|PRDIAG|HDDIAG|TOTDIAG|INJ|CAUSE|INTENT|PATWT|EDWT|CPSUM|CSTRATM|HOSPCODE|WAITTIME|LOV|LOS|ADMIT|MED|RX|.*D$)")
bad = [c for c in cols if forb.match(c) and c not in ("BPSYS","BPDIAS","COPD","CHF","CAD","CKD","CANCER","DEPRN","OBESITY","HTN","ASTHMA","TOTCHRON","NOCHRON","DIABTYP1","DIABTYP2")]
chk("No forbidden-pattern variable names among inputs", len(bad) == 0, f"flagged: {bad}")
chk("DIAG1 and splitting variables are not inputs", not ({"DIAG1","DIAG_GROUP","YEAR","REGION"} & cols), "DIAG1, DIAG_GROUP, YEAR, REGION absent from X")
# 2 periods
chk("Development data contain only 2016-2019", set(dev.YEAR) == {2016, 2017, 2018, 2019}, f"years: {sorted(set(dev.YEAR))}")
test_years = set(df[df.PERIOD == "Temporal test"].YEAR)
chk("Temporal test years (2021-2022) are not in development data", not (test_years & set(dev.YEAR)), f"test years {sorted(test_years)}")
chk("Class list learned on development years only", set(df[df.PERIOD=='Temporal test'].DIAG_GROUP) <= set(le.classes_), f"{len(le.classes_)} classes")
# 3 index disjointness across all 10 runs
ok = True; n_checked = 0
for seed in (11, 22):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p, c = split_proper_cal(tr, y)
        ok &= (len(set(p) & set(c)) == 0 and len(set(p) & set(te)) == 0 and len(set(c) & set(te)) == 0 and len(set(p) | set(c)) == len(tr)); n_checked += 1
chk("Proper-training, calibration and test indices are disjoint in all 10 runs", ok, f"{n_checked} runs checked")
# 4 preprocessing learned on training data only
tr, te = next(StratifiedKFold(5, shuffle=True, random_state=11).split(X, y)); p, c = split_proper_cal(tr, y)
prep = build_preprocessor("B").fit(X.iloc[p], y[p])
med_fit = prep.named_transformers_["num"].named_steps["imp"].statistics_[:len(FEATURE_SETS["B"]["numeric"])]
med_tr = X.iloc[p][FEATURE_SETS["B"]["numeric"]].median().values; med_all = X[FEATURE_SETS["B"]["numeric"]].median().values
chk("Imputer medians equal the TRAINING medians", np.allclose(med_fit, med_tr, equal_nan=True), f"max|fit-train|={np.nanmax(np.abs(med_fit-med_tr)):.2e}")
sc = prep.named_transformers_["num"].named_steps["sc"]
imp_train = X.iloc[p][FEATURE_SETS["B"]["numeric"]].fillna(pd.Series(med_tr, index=FEATURE_SETS["B"]["numeric"]))
chk("Scaler mean equals the TRAINING mean after imputation", np.allclose(sc.mean_[:len(med_tr)], imp_train.mean().values), "means match")
rfv_enc = prep.named_transformers_["rfv"]
from collections import Counter
cnt = Counter(X.iloc[p][["RFV1","RFV2","RFV3","RFV4","RFV5"]].stack().dropna().astype(str))
chk("RFV vocabulary = codes seen >=30 times in TRAINING data only", set(rfv_enc.vocab_) == {k for k, v in cnt.items() if v >= 30}, f"vocab size {len(rfv_enc.vocab_)} (+ 'other')")
allcnt = Counter(X[["RFV1","RFV2","RFV3","RFV4","RFV5"]].stack().dropna().astype(str))
only_outside = [k for k in allcnt if k not in cnt]
chk("Codes that occur only outside the training part are absent from the vocabulary", not (set(only_outside) & set(rfv_enc.vocab_)), f"{len(only_outside)} codes never seen in training")
# 5 permuted-label sanity
rng = np.random.default_rng(0); yp = y.copy(); yp[p] = rng.permutation(y[p])
pipe = make_pipeline("SVM", build_preprocessor("B"), C=0.1).fit(X.iloc[p], yp[p]); pr = pipe.predict(X.iloc[te])
maj = np.bincount(y[te]).max() / len(te)
chk("Permuted-label control gives near-chance macro F1 (no hidden answer in inputs)", f1_score(y[te], pr, average="macro") < 0.10,
    f"macro F1={f1_score(y[te], pr, average='macro'):.3f}, accuracy={accuracy_score(y[te], pr):.3f} (majority-class share {maj:.3f}; chance macro F1 ~{1/len(le.classes_):.3f})")
open("outputs/stage2/leakage_checks.txt", "w").write("\n".join(f"{'PASS' if o else 'FAIL'} - {n} | {d}" for n, o, d in res))
print("ALL PASS" if all(o for _, o, _ in res) else "SOME FAILED")
