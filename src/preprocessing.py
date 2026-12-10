"""Section 3 / Objective 1: single sklearn Pipeline with ColumnTransformer; everything fitted on training data only."""
import numpy as np, pandas as pd
from collections import Counter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

RFV = ["RFV1", "RFV2", "RFV3", "RFV4", "RFV5"]
VITALS = ["TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT"]
CHRONIC = ["ASTHMA", "COPD", "CHF", "CAD", "HTN", "DIABTYP1", "DIABTYP2", "CKD", "CANCER", "DEPRN", "OBESITY", "NOCHRON"]

FEATURE_SETS = {
    "A": dict(numeric=["AGE"], categorical=["SEX"], chronic=[], rfv=RFV),
    "B": dict(numeric=["AGE"] + VITALS + ["PAINSCALE", "TOTCHRON"], categorical=["SEX", "IMMEDR", "ARREMS"],
              chronic=CHRONIC, rfv=RFV),
}

class RFVEncoder(BaseEstimator, TransformerMixin):
    """Multi-hot encoding of reason-for-visit codes; vocabulary learned from training data only."""
    def __init__(self, min_count=30):
        self.min_count = min_count
    def fit(self, X, y=None):
        codes = pd.DataFrame(X).stack().dropna().astype(str)
        counts = Counter(codes)
        self.vocab_ = sorted(c for c, n in counts.items() if n >= self.min_count)
        self.index_ = {c: i for i, c in enumerate(self.vocab_)}
        return self
    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros((len(X), len(self.vocab_) + 1), dtype=np.float32)   # last column = other code
        for r, row in enumerate(X.itertuples(index=False)):
            for code in row:
                if pd.isna(code):
                    continue
                out[r, self.index_.get(str(code), len(self.vocab_))] = 1.0
        return out
    def get_feature_names_out(self, input_features=None):
        return np.array([f"RFV_{c}" for c in self.vocab_] + ["RFV_other"])

def build_preprocessor(feature_set="B"):
    fs = FEATURE_SETS[feature_set]
    tr = []
    tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                ("sc", StandardScaler())]), fs["numeric"]))
    tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fs["categorical"]))
    if fs["chronic"]:
        tr.append(("chr", SimpleImputer(strategy="most_frequent"), fs["chronic"]))
    tr.append(("rfv", RFVEncoder(min_count=30), fs["rfv"]))
    return ColumnTransformer(tr, remainder="drop", sparse_threshold=0.0)

def feature_columns(feature_set="B"):
    fs = FEATURE_SETS[feature_set]
    return fs["numeric"] + fs["categorical"] + fs["chronic"] + fs["rfv"]
