"""Objective 2 model specifications (fixed settings + small grids). Heavy libraries are imported lazily."""
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier

SEED = 42

def make_clf(name, **kw):
    if name == "SVM":
        return CalibratedClassifierCV(LinearSVC(C=kw.get("C", 1.0), max_iter=5000, random_state=SEED), method="sigmoid", cv=3)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam", alpha=kw.get("alpha", 1e-4),
                             early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_iter=200, random_state=SEED)
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **kw)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", tree_method="hist", n_estimators=400, subsample=0.8,
                             colsample_bytree=0.8, random_state=SEED, n_jobs=-1, **kw)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="multiclass", n_estimators=400, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1, **kw)
    raise ValueError(name)

# grid keys are the clf's own parameter names; the pipeline step is called "clf"
GRIDS = {
    "SVM": {"C": [0.01, 0.1, 1]},
    "MLP": {"alpha": [0.0001, 0.001]},
    "RF": {"max_depth": [None, 20], "min_samples_leaf": [1, 5]},
    "XGB": {"learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
    "LGBM": {"learning_rate": [0.05, 0.1], "num_leaves": [31, 63]},
}

def make_pipeline(name, preprocessor, **params):
    return Pipeline([("prep", preprocessor), ("clf", make_clf(name, **params))])
