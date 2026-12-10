# Explainable, Uncertainty-Aware Ensemble Framework for Diagnostic Decision Support from Triage Data

Development and temporal-geographic validation on the National Hospital Ambulatory Medical Care Survey, Emergency Department file (NHAMCS-ED, 2016-2022).

**Research prototype - not for clinical use.** Suggestions must be reviewed by a clinician. The models use triage-only information from US emergency departments and have not been validated in Nigerian or other primary-care settings.

## What this project does
- Predicts one of 16 diagnosis groups (from the first-listed diagnosis) using 29 triage-time inputs.
- Compares six models (Random Forest, XGBoost, LightGBM, stacked ensemble, SVM, MLP) with two feature sets (A: age, sex, reasons for visit; B: enriched with vitals, triage level and chronic conditions).
- Validates three ways: Test 1 internal (10 runs), Test 2 leave-one-region-out, Test 3 temporal (train 2016-2019, test 2021-2022; 2020 reported separately).
- Adds split conformal prediction (prediction sets, referral to a clinician), SHAP explanations, Holm-corrected statistical tests, and a Streamlit application.

## Repository layout
| Path | Content |
|---|---|
| `src/` | Library code: cohort, preprocessing, models, conformal, evaluation, bootstrap, experiments |
| `run_stage*.py/.ps1`, `run_test*.py`, `aggregate_*.py`, `leakage_checks.py`, `best_model.py` | Stages 1-3: cohort, leakage checks, Tests 1-3 |
| `stage4_stats.py`, `stage4_analysis.py`, `stage4_shap.py` | Stage 4: statistical tests, subgroups and coverage, SHAP |
| `stage5_save_model.py`, `extract_rfv.py` | Stage 5: final model, reason-for-visit descriptions |
| `app.py`, `appcore.py` | Streamlit application (10 modules) |
| `models/final_lgbm_B.joblib` | Final LightGBM pipeline, class names and conformal calibration scores |
| `outputs/` | Result tables and figures (large per-run files are not included) |
| `requirements.txt` | Exact library versions |

## Installation
Python 3.15 was used. In PowerShell, from the project folder:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data download (not included)
The raw NHAMCS files are public but are not stored in this repository.
1. Open the NCHS NHAMCS page (search "NHAMCS public use data files" on cdc.gov/nchs) and download the **Emergency Department** public-use data files for 2016-2022 (`ED2016` ... `ED2022`, fixed-width ASCII, zipped) and the matching documentation PDFs (`doc16` ... `doc22`).
2. Put the zip files in `data\raw\`. Put the documentation PDFs in your `Downloads` folder (used only by `extract_rfv.py`).
3. `outputs/stage1/download_log.csv` lists the exact files used in this study.

## Running the pipeline
Run from the project folder with the environment active. Every script skips finished work and can be re-run.
```powershell
python run_stage1.py                    # cohort, exclusions, processed dataset
.\run_stage2.ps1; python aggregate_test1.py       # leakage checks and Test 1
.\run_stage3.ps1; python aggregate_stage3.py      # Tests 2 and 3, bootstrap CIs
python stage4_stats.py                  # t-test, McNemar, Holm
python stage4_analysis.py               # subgroups, coverage under shift, referral curve
python stage4_shap.py                   # SHAP (retrains the Test 3 LightGBM)
python stage5_save_model.py             # final model for the app
python extract_rfv.py                   # reason-for-visit descriptions
streamlit run app.py                    # application
```
Random seeds are fixed: the proper/calibration split uses seed 42 and the bootstrap uses seed 2026. The seeds of the Test 1 runs are recorded in `outputs/stage3/summary/test1_all_runs.csv` (column `tag`).

## Method notes
- Preprocessing and models are fitted on training data only inside scikit-learn pipelines; test data are never used for preprocessing, tuning or calibration.
- Hyperparameters were tuned on a 20% subsample of development data with 3-fold cross-validation (macro F1).
- Conformal calibration uses a held-out 20% of the development data.
- Statistical tests: corrected resampled t-test (Test 1), McNemar with continuity correction (Test 3), Holm adjustment per family.

## Limitations
- No survey weights were used (unweighted training); results describe the sample, not national estimates.
- Triage-only inputs cap accuracy (about 0.51-0.55 on the temporal test), so many patients are referred at conservative conformal settings.
- Coverage falls below the nominal level under temporal shift (2021-2022).
- `TOTCHRON` in the app counts only the 11 ticked chronic conditions.
- US emergency department data; no validation in Nigerian or primary-care settings.

## Author
[Add name, institution and year]

## Data and licence
NHAMCS data are produced by the US National Center for Health Statistics. [Add your chosen licence for the code.]
