import os, sys, os, json, re, datetime
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_loading import *
from cohort import *

OUT = "outputs/stage1"; PROC = "data/processed"
os.makedirs(OUT, exist_ok=True); os.makedirs(PROC, exist_ok=True)
DEV, TEST, SUPP = [2016, 2017, 2018, 2019], [2021, 2022], [2020]

# ---- 1. load + download log ------------------------------------------------------------------
frames, log = [], []
for y in YEARS:
    d = read_year(y, LOAD_VARS)
    assert (d["YEAR"].astype(int) == y).all(), y
    frames.append(d)
    log.append(dict(file=os.path.basename(raw_path(y)), zip=f"ED{y}.zip", survey_year=y, records=len(d),
                    doc=f"doc{str(y)[2:]} documentation PDF", logged_on=str(datetime.date.today())))
raw = pd.concat(frames, ignore_index=True)
pd.DataFrame(log).to_csv(f"{OUT}/download_log.csv", index=False)

# ---- 2. cohort selection ------------------------------------------------------------------------
raw["diag_reason"] = classify_diag(raw["DIAG1"])
excl = (raw[raw.diag_reason != ""].groupby(["FILE_YEAR", "diag_reason"]).size().unstack(0).fillna(0).astype(int))
excl.to_csv(f"{OUT}/exclusions_by_reason_year.csv")
keep = raw[raw.diag_reason == ""].copy()
flow = pd.DataFrame({"downloaded": raw.groupby("FILE_YEAR").size(),
                     "excluded": raw[raw.diag_reason != ""].groupby("FILE_YEAR").size(),
                     "final": keep.groupby("FILE_YEAR").size()}).fillna(0).astype(int)
flow.loc["Total"] = flow.sum()
flow.to_csv(f"{OUT}/cohort_flow_by_year.csv")

# ---- 3. cleaning (on kept records) -----------------------------------------------------------
clean, mb, ma = clean_inputs(keep)
clean["YEAR"] = keep["FILE_YEAR"].values
clean["REGION"] = to_num(keep["REGION"]).astype(int).map(REGION_NAMES).values
clean["DIAG1"] = keep["DIAG1"].str.upper().values
clean["GROUP_RAW"] = clean["DIAG1"].map(icd_group)
def period(y): return "Development" if y in DEV else ("Temporal test" if y in TEST else "Supplementary 2020")
clean["PERIOD"] = clean["YEAR"].map(period)

# ---- 4. rare-group merge decided on DEVELOPMENT years only -------------------------------------
dev = clean[clean.PERIOD == "Development"]
share = dev["GROUP_RAW"].value_counts(normalize=True)
merged = sorted(share[share < 0.01].index.tolist())
rare = set(merged) | {"Other"}
clean["DIAG_GROUP"] = clean["GROUP_RAW"].where(~clean["GROUP_RAW"].isin(rare), "Other")
json.dump({"merged_into_other": merged, "rule": "<1% of development records (2016-2019)"},
          open(f"{OUT}/rare_group_merge.json", "w"), indent=2)

# ---- 5. class distribution -------------------------------------------------------------------
def dist(d):
    c = d["DIAG_GROUP"].value_counts(); return pd.DataFrame({"n": c, "pct": (100*c/c.sum()).round(2)})
cd = dist(clean[clean.PERIOD == "Development"]).join(dist(clean[clean.PERIOD == "Temporal test"]),
        how="outer", lsuffix="_dev", rsuffix="_test").join(dist(clean[clean.PERIOD == "Supplementary 2020"]).add_suffix("_2020"), how="outer")
cd = cd.sort_values("n_dev", ascending=False); cd.to_csv(f"{OUT}/class_distribution.csv")
rawcd = dev["GROUP_RAW"].value_counts().rename("n_dev").to_frame(); rawcd["pct_dev"] = (100*rawcd.n_dev/rawcd.n_dev.sum()).round(3)
rawcd.to_csv(f"{OUT}/class_distribution_before_merge_dev.csv")
# year x region
pd.crosstab(clean.YEAR, clean.REGION, margins=True).to_csv(f"{OUT}/records_by_year_region.csv")

# ---- 6. missingness tables -------------------------------------------------------------------
def miss_tab(d, label):
    _, b, a = clean_inputs(keep.loc[d.index]); return pd.DataFrame({f"before_{label}": (100*b).round(2), f"after_{label}": (100*a).round(2)})
mt = pd.concat([miss_tab(clean[clean.PERIOD == p], l) for p, l in
                [("Development", "dev"), ("Temporal test", "test"), ("Supplementary 2020", "2020")]], axis=1)
mt.to_csv(f"{OUT}/missing_values_before_after.csv")

# ---- 7. save processed dataset -------------------------------------------------------------
cols = ["YEAR", "REGION", "PERIOD"] + INPUT_VARS + ["DIAG1", "DIAG_GROUP"]
clean[cols].to_csv(f"{PROC}/nhamcs_ed_processed.csv.gz", index=False, compression="gzip")

# ---- 8. variable-use table (every raw variable in the files) ---------------------------------
lay = {}
for y in YEARS:
    for r in LAYOUT[str(y)]:
        lay.setdefault(r["name"], {"years": [], "desc": r["desc"]})["years"].append(y)
INPUT_SET = set(INPUT_VARS)
def classify(v):
    if v in INPUT_SET:
        grp = ("Demographics" if v in ("AGE","SEX") else "Reason for visit" if v.startswith("RFV") else "Triage vital sign" if v in VITALS
               else "Triage assessment" if v in ("PAINSCALE","IMMEDR") else "Arrival" if v=="ARREMS" else "Chronic condition")
        return "Input", f"Allowed triage-time input ({grp}); Section 2.2"
    if v in ("YEAR","REGION"): return "Splitting only", "Used only to define temporal and geographic splits"
    if v == "DIAG1": return "Target", "Primary diagnosis, mapped to ICD-10-CM chapter groups"
    R = lambda p: re.fullmatch(p, v) is not None
    if R(r"DIAG[2-5]|PRDIAG\d|DIAGSCRN|TOTDIAG|HDDIAG\d"): return "Excluded", "Other/derived diagnosis field (leakage)"
    if R(r"INJURY|INJPOISAD|INJURY_ENC|INJURY\d|INTENT\d|CAUSE\d"): return "Excluded", "Injury/poisoning variable derived from diagnosis (S/T) and cause codes (leakage; verified in documentation)"
    if R(r"TEMPDF|PULSED|RESPRD|BPSYSD|BPDIASD|VITALSD"): return "Excluded", "Vital signs taken AFTER triage (not available at triage)"
    if R(r"PATWT|EDWT|CPSUM|CSTRATM|HOSPCODE|PATCODE|EXPSPACE|SETTYPE|MSA|REGDIV|EPISODE|COVID_VALIDATION|BLANK\d"): return "Excluded", "Sampling weight, design variable, identifier or placeholder"
    if R(r"WAITTIME|LOV|LOS|BOARDED|BOARD|BOARDHOS|STAY\d*|OBSSTAY|OBS.*|ADMIT|ADMITHOS|ADMTPHYS|ADMDIV|ADISP|NODISP|DIEDED|DOA|TRAN.*|OTHDISP|NOFU|RETREFFU|RETRNED|LEFTAMA|LWBS|SURGDAY|RETURN.*|NUMDIS|HDSTAT|AMBDIV"): return "Excluded", "Disposition, length-of-visit, waiting-time, boarding or outcome variable (post-triage)"
    if R(r"MED|MED\d+|GPMED\d+|NUMMED|NUMGIV|DRUGID\d+|RX\d+CAT\d+|RX\d+V\d+C\d+|PRESCR\d+|CONTSUB\d+|COMSTAT\d+|ANYMED|NEBUTHER|IVFLUIDS"): return "Excluded", "Medication variable (post-assessment)"
    if R(r"ABG|BAC|BLOODCX|BMP|BNP|CBC|CMP|CARDENZ|DDIMER|ELECTROL|ETOHAB|FLUTEST|GLUCOSE|HIVTEST|LACTATE|LFT|OTHERBLD|OTHCX|PREGTEST|PTTINR|TOXSCREN|TRTCX|URINE|URINECX|WOUNDCX|COVIDTEST|COVIDANTIBODY|BUNCREAT"): return "Excluded", "Laboratory / diagnostic test ordered (post-assessment)"
    if R(r"ANYIMAGE|CATSCAN|CT.*|MRI.*|ULTRASND|XRAY|OTHIMAGE|EKG|OTHRTEST|CARDMON"): return "Excluded", "Imaging / diagnostic test (post-assessment)"
    if R(r"PROC|TOTPROC|BLADCATH|BPAP|CASTSPLINT|CENTLINE|CPR|ENDOINT|INCDRAIN|LUMBAR|PELVIC|SKINADH|SUTURE|OTHPROC|CONSULT|HPE"): return "Excluded", "Procedure or consultation (post-assessment)"
    if R(r"ATTPHYS|CONSULT|INCPHYS|INCSHX|MHPROV|NOPROVID|NURSEPR|OTHPROV|PHYSASST|PHYSPRACTRIA|RNLPN|EMT|RESINT|TOTHRDIVR|NOPAY|PAY.*|PAYTYPER"): return "Excluded", "Provider seen or payment item (not triage information / not in approved list)"
    return "Excluded", "Not in approved triage input list (Section 2.2); visit-level administrative, patient characteristic or hospital-survey item"
rows = []
for v, info in lay.items():
    use, why = classify(v)
    rows.append(dict(variable=v, years_present=",".join(str(y) for y in sorted(info["years"])), n_years=len(info["years"]),
                     use=use, reason=why, description=info["desc"][:120]))
vu = pd.DataFrame(rows).sort_values(["use", "variable"]); vu.to_csv(f"{OUT}/variable_use_table.csv", index=False)

# ---- 9. flowchart ----------------------------------------------------------------------------
def total(ys, col): return int(flow.loc[ys, col].sum())
exc_tot = excl.sum(axis=1).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(12, 9)); ax.axis("off")
def box(x, y, w, h, txt, fc="#eaf2fb"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#1f3b5c", lw=1.4)); ax.text(x+w/2, y+h/2, txt, ha="center", va="center", fontsize=9)
def arrow(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1f3b5c"))
ax.set_xlim(0, 12); ax.set_ylim(0, 9)
box(3.5, 8.0, 5, 0.8, f"NHAMCS-ED public use files 2016-2022 downloaded\n{int(flow.loc['Total','downloaded']):,} records (7 files)")
arrow(6, 8.0, 6, 7.4)
ex = "\n".join(f"{k.split(' ')[0] if k.startswith('ZZZ') else k[:46]}: {v:,}" for k, v in exc_tot.items())
box(3.5, 6.4, 5, 1.0, f"Exclusions (DIAG1 not a usable diagnosis): {int(flow.loc['Total','excluded']):,}")
ax.text(9.0, 6.9, ex, fontsize=7.5, va="center")
arrow(6, 6.4, 6, 5.8)
box(3.5, 4.9, 5, 0.9, f"Final cohort: {int(flow.loc['Total','final']):,} records\n(diagnosis groups after <1% merge: {clean.DIAG_GROUP.nunique()})")
arrow(4.5, 4.9, 2.2, 4.2); arrow(6, 4.9, 6, 4.2); arrow(7.5, 4.9, 9.8, 4.2)
dv = ", ".join(f"{y}: {int(flow.loc[y,'final']):,}" for y in DEV)
box(0.2, 2.9, 4.2, 1.3, f"DEVELOPMENT (2016-2019)\n{total(DEV,'final'):,} records\n{dv}", "#e6f4ea")
box(4.0, 2.9, 4.0, 1.3, f"SUPPLEMENTARY (2020)\n{total(SUPP,'final'):,} records\nnot used in main experiments", "#fff4d6")
tv = ", ".join(f"{y}: {int(flow.loc[y,'final']):,}" for y in TEST)
box(7.8, 2.9, 4.0, 1.3, f"TEMPORAL TEST (2021-2022)\n{total(TEST,'final'):,} records\n{tv}\nTest 3 only; never sampled", "#fde8e8")
arrow(2.2, 2.9, 2.2, 2.2); box(0.2, 1.2, 4.2, 1.0, "Test 1 (CV) and Test 2 (leave-one-region-out)\nTraining / calibration inside each run", "#e6f4ea")
ax.text(6, 0.4, "Source: actual counts produced by run_stage1.py", ha="center", fontsize=8, style="italic")
plt.tight_layout(); plt.savefig(f"{OUT}/cohort_flowchart.png", dpi=200); plt.close()

# ---- 10. console summary ---------------------------------------------------------------------
pd.set_option("display.width", 250, "display.max_rows", 200)
print("DOWNLOAD LOG\n", pd.DataFrame(log)[["file","survey_year","records"]].to_string(index=False))
print("\nFLOW\n", flow); print("\nEXCLUSIONS\n", excl)
print("\nMERGED INTO OTHER (dev <1%):", merged)
print("\nCLASS DIST\n", cd); print("\nRAW GROUP DIST (dev)\n", rawcd)
print("\nMISSING\n", mt)
print("\nVARIABLE USE counts\n", vu.use.value_counts()); print("n classes:", clean.DIAG_GROUP.nunique())
print("\nYEAR x REGION\n", pd.crosstab(clean.YEAR, clean.REGION, margins=True))
