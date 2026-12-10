"""RESEARCH PROTOTYPE - Explainable, uncertainty-aware diagnostic decision support from triage data (NHAMCS-ED).
Run:  streamlit run app.py"""
import os, sys, io, zipfile
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "src")
import numpy as np, pandas as pd, streamlit as st
import appcore as ac

st.set_page_config(page_title="Triage diagnostic decision support (research prototype)", layout="wide")
WARN = ("RESEARCH PROTOTYPE - NOT FOR CLINICAL USE. Trained on US emergency department survey data (NHAMCS 2016-2019) "
        "with triage-only inputs. It does not diagnose, has not been validated in Nigerian or other primary-care settings, "
        "and every suggestion must be reviewed by a qualified clinician.")
WARN = "Research prototype - not for clinical use. Suggestions must be reviewed by a clinician."
MODULES = ["1. Dataset Exploration", "2. Experimental Configuration", "3. Model Evaluation", "4. Validation and Calibration",
           "5. Uncertainty and Referral", "6. Explainability", "7. Statistical Analysis", "8. Literature Comparison",
           "9. New Patient Prediction", "10. Export Results"]
page = st.sidebar.radio("Module", MODULES)

def cfg():
    s = st.session_state
    return dict(test=s.get("cfg_test", 3), fs=s.get("cfg_fs", "B"), models=s.get("cfg_models", ac.MODELS), alpha=s.get("cfg_alpha", 0.10), seed=s.get("cfg_seed", 42))

def show(df, name=None):
    if df is None: st.info(f"Not found: {name or 'table'} - run the earlier stage first."); return
    st.dataframe(df)
    st.download_button("Download CSV", df.to_csv(index=False).encode(), file_name=(name or "table") + ".csv", mime="text/csv", key=f"dl_{name}_{id(df)}")

def num_cols(df): return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ("alpha", "n_test", "n_train", "n_cal", "n_features", "run")]

@st.cache_data
def load_processed(): return pd.read_csv("data/processed/nhamcs_ed_processed.csv.gz")

@st.cache_resource
def load_bundle():
    import joblib; return joblib.load("models/final_lgbm_B.joblib")

@st.cache_resource
def get_explainer():
    import shap; return shap.TreeExplainer(load_bundle()["pipeline"].steps[-1][1])

def explain(X):
    b = load_bundle(); pipe = b["pipeline"]; Xt = pipe[:-1].transform(X); Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    try: names = [str(n).split("__", 1)[-1] for n in pipe[:-1].get_feature_names_out()]
    except Exception: names = [f"f{i}" for i in range(Xt.shape[1])]
    return ac.shap_array(get_explainer().shap_values(Xt)), names

st.title("Explainable, Uncertainty-Aware Diagnostic Decision Support from Triage Data")
st.caption("Research prototype - NHAMCS-ED 2016-2022")
c = cfg(); T = c["test"]; FS = c["fs"]; MS = c["models"] or ac.MODELS

# ---------------------------------------------------------------- 1
if page == MODULES[0]:
    st.header("Dataset exploration")
    try:
        d = load_processed(); st.write(f"Processed dataset: **{len(d):,} records**, {d.shape[1]} columns")
        a, b = st.columns(2)
        with a: st.subheader("Records per year"); st.bar_chart(d.YEAR.value_counts().sort_index())
        with b: st.subheader("Records per region"); st.bar_chart(d.REGION.value_counts())
        st.subheader("Records per year and region"); st.dataframe(pd.crosstab(d.YEAR.astype(str), d.REGION, margins=True))
        st.subheader("Diagnosis groups"); st.bar_chart(d.DIAG_GROUP.value_counts()); show(ac.read_csv(ac.S1 / "class_distribution.csv"), "class_distribution")
        st.subheader("Missing values (%) per input")
        inputs = [x for x in d.columns if x not in ("YEAR", "REGION", "PERIOD", "DIAG1", "DIAG_GROUP")]
        miss = pd.DataFrame({"input": inputs, "missing_%": [round(100 * (d[x].isna() | (d[x].astype(str) == "missing")).mean(), 2) for x in inputs]})
        st.dataframe(miss); show(ac.read_csv(ac.S1 / "missing_values_before_after.csv"), "missing_values_before_after")
        st.subheader("Cohort flowchart")
        if (ac.S1 / "cohort_flowchart.png").exists(): st.image(str(ac.S1 / "cohort_flowchart.png"))
        show(ac.read_csv(ac.S1 / "cohort_flow_by_year.csv"), "cohort_flow_by_year")
    except Exception as e: st.error(f"Could not load the dataset: {e}")

# ---------------------------------------------------------------- 2
elif page == MODULES[1]:
    st.header("Experimental configuration")
    st.write("These choices drive Modules 3-6. Results are loaded from the saved experiment runs (fixed seeds), so nothing is re-trained here.")
    st.session_state["cfg_test"] = st.selectbox("Validation test", [1, 2, 3], index=[1, 2, 3].index(T), format_func=lambda t: {1: "Test 1 - internal (10 CV runs)", 2: "Test 2 - geographic (leave-one-region-out)", 3: "Test 3 - temporal (2021-2022)"}[t])
    st.session_state["cfg_fs"] = st.selectbox("Feature set", ["A", "B"], index=["A", "B"].index(FS), format_func=lambda f: "A - age, sex, reasons for visit" if f == "A" else "B - enriched (vitals, triage level, chronic conditions)")
    all6 = st.checkbox("All six models", value=(set(MS) == set(ac.MODELS)))
    st.session_state["cfg_models"] = ac.MODELS if all6 else (st.multiselect("Models", ac.MODELS, default=[m for m in MS if m in ac.MODELS][:1] or ["LGBM"]) or ["LGBM"])
    st.session_state["cfg_alpha"] = st.select_slider("Significance level alpha (conformal)", [0.05, 0.10, 0.20], value=c["alpha"])
    st.session_state["cfg_seed"] = st.number_input("Random seed (display only; saved runs used fixed seeds 11, 22, 42, 2026)", value=int(c["seed"]), step=1)
    st.success(f"Current: Test {st.session_state['cfg_test']} | Feature Set {st.session_state['cfg_fs']} | {', '.join(st.session_state['cfg_models'])} | alpha {st.session_state['cfg_alpha']}")
    st.info("Feature Set A was run for SVM, MLP and XGB (Tests 1 and 3) only; other combinations will show as not found.")

# ---------------------------------------------------------------- 3
elif page == MODULES[2]:
    st.header(f"Model evaluation - Test {T}, Feature Set {FS}")
    try:
        d = load_processed(); names = ac.class_names(d)
    except Exception: names = None
    src = {1: ("test1_summary_mean_sd.csv", "Mean and SD over 10 runs"), 2: ("test2_mean_over_regions.csv", "Mean over 4 regions"), 3: ("test3_metrics_ci.csv", "Main temporal test with 95% bootstrap CIs")}[T]
    df = ac.filter_df(ac.read_csv(ac.SUM / src[0]), FS, MS); st.subheader(src[1]); show(df, src[0].replace(".csv", ""))
    if df is not None and len(df):
        cols = num_cols(df); pick = st.selectbox("Chart metric", cols, index=next((i for i, x in enumerate(cols) if "f1_macro" in x), 0))
        mc = next((x for x in df.columns if x.lower() == "model"), None)
        if mc: st.bar_chart(df.set_index(mc)[pick])
    st.subheader("Training and prediction times")
    tt = ac.filter_df(ac.read_csv(ac.SUM / "test1_all_runs.csv"), FS, MS) if T == 1 else df
    if tt is not None:
        tc = [x for x in tt.columns if x.startswith("time_") and not x.endswith(("_sd", "_lo", "_hi"))]
        if tc and "model" in tt.columns: st.dataframe(tt.groupby("model")[tc].mean().round(2))
    m = st.selectbox("Model for matrices and ROC", MS)
    cm = ac.confusion_sum(T, FS, m)
    if cm is not None and names and len(names) == cm.shape[0]:
        fig = ac.cm_fig(cm, names, f"{m}, Feature Set {FS}, Test {T}"); st.pyplot(fig); st.session_state["last_cm_png"] = (f"confusion_{m}_{FS}_test{T}.png", ac.fig_png(fig))
    else: st.info("Confusion matrix not found for this selection.")
    p = ac.load_preds(T, FS, m)
    if p is not None and "y" in p and "proba" in p and names:
        st.caption("ROC curves use the first run (Test 1), first region (Test 2) or the full test set (Test 3).")
        st.pyplot(ac.roc_fig(p["y"], p["proba"], names, f"{m}, Feature Set {FS}, Test {T}"))
    else: st.info("Predictions not found for this selection, so no ROC curves.")

# ---------------------------------------------------------------- 4
elif page == MODULES[3]:
    st.header("Validation and calibration")
    st.subheader("Geographic validation (Test 2) - per region"); r2 = ac.filter_df(ac.read_csv(ac.SUM / "test2_by_region.csv"), FS, MS); show(r2, "test2_by_region")
    st.subheader("Temporal validation (Test 3) - with 95% confidence intervals"); r3 = ac.filter_df(ac.read_csv(ac.SUM / "test3_metrics_ci.csv"), FS, MS); show(r3, "test3_metrics_ci")
    if r3 is not None and len(r3) and {"f1_macro_lo", "f1_macro_hi"} <= set(r3.columns):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5)); y = np.arange(len(r3)); ax.errorbar(r3.f1_macro, y, xerr=[r3.f1_macro - r3.f1_macro_lo, r3.f1_macro_hi - r3.f1_macro], fmt="o", capsize=3)
        ax.set_yticks(y); ax.set_yticklabels(r3.model); ax.set_xlabel("Macro F1 (95% CI)"); ax.grid(alpha=.3); fig.tight_layout(); st.pyplot(fig)
    st.subheader("Brier score and ECE (Test 3)")
    if r3 is not None and {"brier", "ece"} <= set(r3.columns): st.dataframe(r3[["model", "feature_set", "brier", "ece"]] if "feature_set" in r3.columns else r3[["model", "brier", "ece"]])
    st.subheader("Reliability diagram (Test 3)")
    if (ac.SUM / "test3_reliability.png").exists(): st.image(str(ac.SUM / "test3_reliability.png"))
    m = st.selectbox("Model", MS, key="rel_m"); p = ac.load_preds(3, FS, m)
    if p is not None and "y" in p: st.pyplot(ac.reliability_fig(p["y"], p["proba"], f"{m}, Feature Set {FS}, Test 3"))

# ---------------------------------------------------------------- 5
elif page == MODULES[4]:
    a = c["alpha"]; st.header(f"Uncertainty and referral - alpha = {a}")
    f = {1: "test1_conformal_summary.csv", 2: "test2_conformal.csv", 3: "test3_conformal.csv"}[T]
    st.subheader(f"Test {T}: coverage, set size, referral rate, selective accuracy")
    cf = ac.filter_alpha(ac.filter_df(ac.read_csv(ac.SUM / f), FS, MS), a); show(cf, f.replace(".csv", ""))
    st.subheader("All alpha levels"); show(ac.filter_df(ac.read_csv(ac.SUM / f), FS, MS), f.replace(".csv", "") + "_all_alpha")
    st.subheader("Referral rate against selective accuracy (Test 3)")
    m = st.selectbox("Model", MS, key="ref_m"); p = ac.load_preds(3, FS, m)
    if p is not None and "cal_proba" in p:
        curve = ac.referral_curve(p["y"], p["proba"], p["cal_y"], p["cal_proba"], np.round(np.arange(0.04, 0.31, 0.01), 2))
        fig = ac.referral_fig(curve, (0.05, 0.10, 0.20), f"{m}, Test 3: referral rate vs selective accuracy"); st.pyplot(fig); st.session_state["last_ref_png"] = (f"referral_vs_selective_{m}.png", ac.fig_png(fig))
    else: st.info("Test 3 predictions not found for this model.")
    st.subheader("Coverage per diagnosis group (Test 3)")
    pc = ac.filter_alpha(ac.filter_df(ac.read_csv(ac.SUM / "test3_conformal_per_class.csv"), FS, [m]), a)
    if pc is not None and len(pc) and "group" in pc.columns: st.bar_chart(pc.set_index("group")["coverage"]); st.dataframe(pc)
    else: st.info("Per-group coverage not found for this selection.")

# ---------------------------------------------------------------- 6
elif page == MODULES[5]:
    st.header("Explainability (SHAP) - LGBM, Feature Set B, Test 3")
    st.write("SHAP TreeExplainer on 2,000 random test records (seed 42). Top 20 features by mean absolute SHAP value, summed over the diagnosis groups.")
    for f, cap in (("shap_global_top20.png", "Global importance"), ("shap_local_cases.png", "Local explanations: correct, incorrect and referred patients")):
        if (ac.S4 / f).exists(): st.subheader(cap); st.image(str(ac.S4 / f))
        else: st.info(f"{f} not found - run stage4_shap.py")
    g = ac.read_csv(ac.S4 / "shap_global_importance_all.csv"); show(g.head(20) if g is not None else None, "shap_global_top20")
    show(ac.read_csv(ac.S4 / "shap_local_cases.csv"), "shap_local_cases")

# ---------------------------------------------------------------- 7
elif page == MODULES[6]:
    st.header("Statistical analysis - best model: LGBM")
    st.subheader("Test 1: corrected resampled t-test (Nadeau and Bengio, 2003) on macro F1 of 10 runs, Holm-adjusted"); show(ac.read_csv(ac.S4 / "test1_ttest_holm.csv"), "test1_ttest_holm")
    st.subheader("Test 3: McNemar test (exact=False, correction=True), Holm-adjusted"); show(ac.read_csv(ac.S4 / "test3_mcnemar_holm.csv"), "test3_mcnemar_holm")
    st.caption("Significance decisions are at the 0.05 level on the Holm-adjusted p-values. A non-significant result means the difference could not be distinguished from chance, not that the models are equal.")

# ---------------------------------------------------------------- 8
elif page == MODULES[7]:
    st.header("Comparison with Ilham and Yudha (2025)")
    st.table(pd.DataFrame({"Item": ["Data", "Classes", "Inputs", "Validation", "MLP accuracy", "SVM accuracy"],
        "Ilham and Yudha (2025)": ["About 600 records from one public health centre (the paper also reports 600 training and 120 test records, which is inconsistent)", "3 diagnosis classes", "Age, gender, main complaint", "Single 80:20 split", "100% (precision, recall and F1-score 1.00)", "100% (stated in the abstract; detailed metrics not reported)"],
        "This study": ["120,878 US emergency department records, 2016-2022, multi-centre", "16 diagnosis groups", "29 inputs (Feature Set B)", "10-run cross-validation, leave-one-region-out and temporal test", "See table below", "See table below"]}))
    st.warning("The two studies differ in data, number of classes and validation method, so the results are not directly comparable. A 100% accuracy on about 600 records with 3 classes and one random split says little about performance on new patients, years or regions.")
    st.subheader("Our results (Test 3, temporal)"); r = ac.read_csv(ac.SUM / "test3_metrics_ci.csv")
    if r is not None: show(r[r["feature_set"].astype(str) == "B"] if "feature_set" in r.columns else r, "ours_test3_featureset_B")
    st.subheader("Feature Set A (reference-study type of inputs) against Feature Set B")
    for t in (1, 3): show(ac.read_csv(ac.SUM / f"feature_set_comparison_test{t}.csv"), f"feature_set_comparison_test{t}")

# ---------------------------------------------------------------- 9
elif page == MODULES[8]:
    st.header("New patient prediction"); st.error(WARN)
    try: b = load_bundle()
    except Exception as e: st.error(f"Final model not found ({e}). Run stage5_save_model.py first."); st.stop()
    fc, names, a = b["feature_columns"], b["class_names"], c["alpha"]; q = ac.q_from_scores(b["cal_scores"], a)
    st.caption(f"Final LGBM model, Feature Set B, trained on all 2016-2019 data. Conformal alpha = {a} (change it in Module 2).")

    def results(df, label):
        proba = b["pipeline"].predict_proba(df); rows = []
        for i in range(len(df)):
            S, single = ac.decide(proba[i], names, q); top = np.argsort(-proba[i])[:3]
            rows.append({"patient": i + 1, "decision": "Suggested diagnosis group" if single else "Refer to clinician",
                         "top1": f"{names[top[0]]} ({proba[i, top[0]]:.2f})", "top2": f"{names[top[1]]} ({proba[i, top[1]]:.2f})", "top3": f"{names[top[2]]} ({proba[i, top[2]]:.2f})",
                         "prediction_set": "; ".join(names[k] for k in S) or "(empty)", "set_size": len(S)})
        return proba, pd.DataFrame(rows)

    def explain_one(df, proba, i):
        k = int(proba[i].argmax()); sv, fn = explain(df.iloc[[i]]); st.pyplot(ac.shap_local_fig(sv[0, :, k], fn, f"Why '{names[k]}' is the most probable group"))

    tab1, tab2 = st.tabs(["Single patient", "Upload CSV"])
    with tab1:
        lk = ac.load_rfv_lookup(); opts = ac.rfv_options(lk)
        if not opts: st.warning("Reason-for-visit descriptions not found (data\\rfv_lookup.csv). Run extract_rfv.py. Enter codes below instead.")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", 0, 94, 40); sex = st.selectbox("Sex", ["Female", "Male"])
            imm = st.selectbox("Triage level", list(ac.IMMEDR_LABELS), format_func=ac.IMMEDR_LABELS.get, index=2); amb = st.selectbox("Arrival by ambulance", ["2", "1", "missing"], format_func={"1": "Yes", "2": "No", "missing": "Unknown"}.get)
            pain = st.slider("Pain score (0-10)", 0, 10, 0)
        with c2:
            vals = dict(TEMPF=st.number_input("Temperature (F)", 90.0, 109.9, 98.6), PULSE=st.number_input("Pulse (beats/min)", 20, 240, 80), RESPR=st.number_input("Respiratory rate (/min)", 4, 80, 16),
                        BPSYS=st.number_input("Systolic BP (mmHg)", 50, 289, 120), BPDIAS=st.number_input("Diastolic BP (mmHg)", 21, 190, 80), POPCT=st.number_input("Oxygen saturation (%)", 50, 100, 98))
            nm = st.multiselect("Not measured", list(vals))
        with c3:
            st.write("Chronic conditions"); ch = {k: int(st.checkbox(k.title() if len(k) > 5 else k, key=f"ch_{k}")) for k in ac.CHRONIC}
        st.write("Reasons for visit (up to three)"); rv = []
        for i in range(3):
            if opts: s = st.selectbox(f"Reason {i + 1}", ["(none)"] + list(opts), key=f"rv{i}", index=0); rv.append(opts[s] if s != "(none)" else np.nan)
            else: v = st.number_input(f"Reason {i + 1} code (e.g. 10050 for 1005.0; 0 = none)", 0, 99999, 0, key=f"rv{i}"); rv.append(v if v else np.nan)
        if st.button("Predict"):
            if np.isnan(rv[0]): st.warning("Select at least the first reason for visit.")
            else:
                rec = dict(AGE=age, SEX=sex, RFV1=rv[0], RFV2=rv[1], RFV3=rv[2], PAINSCALE=pain, IMMEDR=imm, ARREMS=amb, **{k: (np.nan if k in nm else v) for k, v in vals.items()}, **ch)
                df = ac.build_rows([rec], fc); proba, res = results(df, "single"); r = res.iloc[0]
                (st.success if r.decision.startswith("Suggested") else st.warning)(f"**{r.decision}**" + (f": {names[proba[0].argmax()]}" if r.decision.startswith("Suggested") else " - the model is not confident enough for a single suggestion."))
                st.write("Three most probable diagnosis groups"); st.table(pd.DataFrame({"Diagnosis group": [names[k] for k in np.argsort(-proba[0])[:3]], "Probability": [round(float(proba[0][k]), 3) for k in np.argsort(-proba[0])[:3]]}))
                st.write(f"Prediction set (alpha = {a}): **{r.prediction_set}**"); explain_one(df, proba, 0)
    with tab2:
        st.write("Required columns: " + ", ".join(["AGE", "SEX", "RFV1", "RFV2", "RFV3", "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "PAINSCALE", "IMMEDR", "ARREMS"] + ac.CHRONIC) + ". RFV values are codes without the decimal point (1005.0 -> 10050); SEX = Female/Male; IMMEDR 1-5 or missing; ARREMS 1 = yes, 2 = no, or missing; chronic flags 0/1. Leave a vital sign blank if not measured.")
        tmpl = pd.DataFrame([dict(AGE=40, SEX="Female", RFV1=10050, RFV2="", RFV3="", TEMPF=98.6, PULSE=80, RESPR=16, BPSYS=120, BPDIAS=80, POPCT=98, PAINSCALE=0, IMMEDR=3, ARREMS=2, **{k: 0 for k in ac.CHRONIC})])
        st.download_button("Download CSV template", tmpl.to_csv(index=False).encode(), file_name="patient_template.csv", mime="text/csv")
        up = st.file_uploader("Upload patient CSV", type="csv")
        if up is not None:
            raw = pd.read_csv(up); need = ["AGE", "SEX", "RFV1"]
            if any(x not in raw.columns for x in need): st.error(f"Missing required columns: {[x for x in need if x not in raw.columns]}")
            else:
                df = ac.build_rows(raw.to_dict("records"), fc); proba, res = results(df, "csv"); st.dataframe(res)
                st.download_button("Download predictions CSV", res.to_csv(index=False).encode(), file_name="predictions.csv", mime="text/csv")
                i = st.number_input("Explain patient number", 1, len(df), 1) - 1; explain_one(df, proba, int(i))

# ---------------------------------------------------------------- 10
else:
    st.header("Export results")
    csvs = sorted(list(ac.SUM.glob("*.csv")) + list(ac.S4.glob("*.csv")) + list(ac.S1.glob("*.csv"))); pngs = sorted(list(ac.SUM.glob("*.png")) + list(ac.S4.glob("*.png")) + list(ac.S1.glob("*.png")))
    st.subheader("Results tables and statistical test results (CSV)")
    if csvs:
        f = st.selectbox("Table", csvs, format_func=lambda p: f"{p.parent.name}/{p.name}"); st.dataframe(pd.read_csv(f).head(30)); st.download_button("Download this CSV", f.read_bytes(), file_name=f.name, mime="text/csv")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in csvs: z.write(p, f"{p.parent.name}/{p.name}")
        st.download_button("Download ALL tables (ZIP)", buf.getvalue(), file_name="all_results_tables.zip", mime="application/zip")
    st.subheader("Confusion matrices and charts (PNG)")
    if pngs:
        g = st.selectbox("Chart", pngs, format_func=lambda p: f"{p.parent.name}/{p.name}"); st.image(str(g)); st.download_button("Download this PNG", g.read_bytes(), file_name=g.name, mime="image/png")
    for k in ("last_cm_png", "last_ref_png"):
        if k in st.session_state: n, bts = st.session_state[k]; st.download_button(f"Download {n}", bts, file_name=n, mime="image/png", key=k)
    st.caption("Tip: open Module 3 or 5 first to generate a confusion matrix or referral chart for the current selection, then download it here.")
