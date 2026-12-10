"""Stage 1: cohort selection, target mapping, missing-value handling (Sections 2.2-2.5)."""
import re
import numpy as np, pandas as pd

RFV = ["RFV1", "RFV2", "RFV3", "RFV4", "RFV5"]
VITALS = ["TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT"]
CHRONIC = ["ASTHMA", "COPD", "CHF", "CAD", "HTN", "DIABTYP1", "DIABTYP2", "CKD", "CANCER", "DEPRN", "OBESITY"]
NUMERIC_IN = ["AGE"] + VITALS + ["PAINSCALE", "TOTCHRON"]
CATEG_IN = ["SEX", "IMMEDR", "ARREMS"]
SPLIT_VARS = ["YEAR", "REGION"]
TARGET = "DIAG1"
INPUT_VARS = ["AGE", "SEX"] + RFV + VITALS + ["PAINSCALE", "IMMEDR", "ARREMS"] + CHRONIC + ["TOTCHRON", "NOCHRON"]
LOAD_VARS = INPUT_VARS + SPLIT_VARS + [TARGET]

PLAUSIBLE = {"TEMPF": (90, 110), "PULSE": (20, 250), "RESPR": (4, 80), "BPSYS": (50, 300),
             "BPDIAS": (20, 200), "POPCT": (50, 100), "PAINSCALE": (0, 10)}
SPECIAL_998 = ["PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT"]   # 998 = Doppler/palpated text code (documentation)
REGION_NAMES = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
SEX_NAMES = {1: "Female", 2: "Male"}

# ---- target mapping (Section 2.4) -----------------------------------------------------------
def icd_group(code: str) -> str:
    """Map a DIAG1 code (letter + 2 digits + optional 4th char) to its ICD-10-CM chapter group."""
    c = code.strip().upper()
    L = c[0]
    d = int(c[1:3]) if c[1:3].isdigit() else 0      # only D and H need the number; O9A, Z3A, M1A are valid codes
    if L in "AB": return "Infectious and parasitic diseases"
    if L == "C": return "Neoplasms"
    if L == "D": return "Neoplasms" if d <= 49 else "Blood and immune disorders"
    if L == "E": return "Endocrine, nutritional and metabolic"
    if L == "F": return "Mental and behavioural disorders"
    if L == "G": return "Nervous system"
    if L == "H": return "Eye" if d <= 59 else "Ear"
    if L == "I": return "Circulatory system"
    if L == "J": return "Respiratory system"
    if L == "K": return "Digestive system"
    if L == "L": return "Skin and subcutaneous tissue"
    if L == "M": return "Musculoskeletal system"
    if L == "N": return "Genitourinary system"
    if L == "O": return "Pregnancy and childbirth"
    if L == "R": return "Symptoms and signs not elsewhere classified"
    if L in "ST": return "Injury and poisoning"
    if L == "Z": return "Factors influencing health status"
    return "Other"          # P, Q, U, V, W, X, Y: no listed group; treated as 'Other'

DIAG_RE = re.compile(r"^[A-Z][0-9][0-9A-Z][0-9A-Z\-]?$")
ZZZ_REASON = {"ZZZ0": "ZZZ0 noncodable / insufficient information / illegible",
              "ZZZ1": "ZZZ1 left before being seen (2016-2018 only)",
              "ZZZ2": "ZZZ2 transferred / sent to specialist (not a diagnosis)",
              "ZZZ3": "ZZZ3 insurance will not authorize treatment",
              "ZZZ4": "ZZZ4 entry of 'none' / 'no diagnosis' / 'healthy'",
              "ZZZ5": "ZZZ5 'not applicable' / 'not available' / 'blank'"}

def classify_diag(raw: pd.Series) -> pd.Series:
    """Return exclusion reason ('' = keep)."""
    s = raw.fillna("").str.strip().str.upper()
    reason = pd.Series("", index=s.index)
    reason[(s == "") | (s == "-9")] = "DIAG1 missing / blank (-9)"
    for k, v in ZZZ_REASON.items():
        reason[s == k] = v
    bad = (reason == "") & ~s.str.match(DIAG_RE)
    reason[bad] = "DIAG1 not a valid ICD-10-CM pattern"
    return reason

# ---- missing values and implausible values (Section 2.5) ------------------------------------
def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.strip().replace("", np.nan), errors="coerce")

def clean_inputs(raw: pd.DataFrame):
    """Returns (cleaned_df, miss_before, miss_after). 'before' = share missing after converting NHAMCS
    missing/special codes (negative codes, 998 text codes); 'after' = also after plausible-range rule."""
    df = pd.DataFrame(index=raw.index)
    mb, ma = {}, {}
    # numeric
    for v in NUMERIC_IN:
        x = to_num(raw[v])
        x = x.mask(x < 0)                       # -9 blank, -8 unknown, -7 n/a
        if v in SPECIAL_998: x = x.mask(x == 998)
        if v == "TEMPF": x = x / 10.0           # implied decimal between 3rd and 4th digit
        mb[v] = x.isna().mean()
        if v in PLAUSIBLE:
            lo, hi = PLAUSIBLE[v]; x = x.mask((x < lo) | (x > hi))
        ma[v] = x.isna().mean(); df[v] = x
    # chronic indicators (binary) - kept numeric with NaN so the pipeline can impute
    for v in CHRONIC + ["NOCHRON"]:
        x = to_num(raw[v]); x = x.mask(x < 0)
        mb[v] = ma[v] = x.isna().mean(); df[v] = x
    # categorical -> text with "missing"
    for v in CATEG_IN:
        x = to_num(raw[v]); miss = x.isna() | (x < 0)
        mb[v] = ma[v] = miss.mean()
        df[v] = x.astype("Int64").astype(str).mask(miss, "missing")
    df["SEX"] = df["SEX"].map({"1": "Female", "2": "Male"}).fillna("missing")
    # reason for visit codes (strings; negatives = missing)
    for v in RFV:
        x = raw[v].str.strip()
        miss = (x == "") | x.str.startswith("-")
        mb[v] = ma[v] = miss.mean(); df[v] = x.mask(miss, np.nan)
    return df, pd.Series(mb), pd.Series(ma)
