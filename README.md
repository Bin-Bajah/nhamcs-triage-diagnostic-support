# Explainable, Uncertainty-Aware Ensemble Framework for Diagnostic Decision Support from Triage Data

### Development and Temporal-Geographic Validation on a National Multi-Centre Dataset

## Project Overview

This project develops an explainable and uncertainty-aware machine learning framework for diagnostic decision support using emergency department triage data from the National Hospital Ambulatory Medical Care Survey (NHAMCS-ED), covering the period 2016–2022.

The framework investigates how routinely collected patient information at the point of triage can be used to predict diagnostic groups and provide preliminary diagnostic decision support.

Unlike conventional machine learning approaches that return a single prediction without communicating uncertainty, this study incorporates ensemble learning, model explainability, probability calibration, and conformal prediction to provide more informative and cautious diagnostic suggestions.

The study evaluates six machine learning approaches, including Support Vector Machine (SVM), Multi-Layer Perceptron (MLP), Random Forest (RF), XGBoost, LightGBM, and Stacking.

Model performance is examined through internal cross-validation, geographic validation, and temporal validation. SHAP (SHapley Additive exPlanations) is used to interpret model predictions, while conformal prediction provides prediction sets and referral decisions when the model cannot make a sufficiently reliable single-class prediction.

A Streamlit-based interactive application is included to explore the dataset, examine experimental results, evaluate model performance, inspect explanations, and generate predictions for new patient records.

## Research Objectives

The primary objectives of this project are to:

- Develop an ensemble machine learning framework for diagnostic decision support using emergency department triage information.
- Investigate the predictive contribution of demographic characteristics, reasons for visit, vital signs, triage levels, and chronic health conditions.
- Compare the performance of six machine learning models across different experimental settings.
- Evaluate model generalisation using internal, geographic, and temporal validation.
- Incorporate probability calibration to improve the reliability of predicted probabilities.
- Apply conformal prediction to quantify uncertainty and identify cases requiring clinical referral.
- Use SHAP to explain global feature importance and individual patient predictions.
- Conduct statistical comparisons to assess differences in model performance.
- Develop an interactive application for model evaluation and diagnostic decision support.

## Dataset Description

### National Hospital Ambulatory Medical Care Survey (NHAMCS-ED)

The study uses the National Hospital Ambulatory Medical Care Survey Emergency Department dataset, a nationally representative survey of emergency department visits in the United States.

**Dataset characteristics:**

| Attribute | Description |
|---|---|
| Dataset | NHAMCS-ED |
| Study period | 2016–2022 |
| Healthcare setting | Emergency departments |
| Geographic coverage | United States |
| Original sample used | 120,878 records |
| Diagnostic target | Diagnosis groups derived from DIAG1 |
| Number of diagnostic groups | 16 |
| Input data | Demographic and triage information |

The dataset provides information about patient demographics, reasons for visits, triage characteristics, vital signs, and recorded diagnoses.

The primary diagnostic target is derived from the first-listed diagnosis variable (DIAG1), which is grouped into 16 diagnostic categories for multiclass classification.

Dataset source:

https://www.cdc.gov/nchs/ahcd/nhamcs.htm

## Feature Engineering

Two feature configurations are investigated.

### Feature Set A: Basic Triage Information

Feature Set A uses:

- Patient age.
- Patient sex.
- Reasons for visit.

This configuration provides a baseline using information available early in the patient encounter.

### Feature Set B: Enriched Triage Information

Feature Set B extends the basic inputs with additional clinical and triage information, including:

- Temperature.
- Pulse rate.
- Respiratory rate.
- Systolic blood pressure.
- Diastolic blood pressure.
- Oxygen saturation.
- Pain score.
- Triage level.
- Ambulance arrival.
- Recorded chronic health conditions.

Feature Set B contains 29 input features and is used to investigate whether additional triage information improves diagnostic classification.

The diagnostic outcome is excluded from the model input features to prevent target leakage.

## Proposed Methodology

The research follows a structured machine learning workflow.

### 1. Data Preparation

- Load and inspect the NHAMCS-ED data.
- Apply eligibility and cohort selection criteria.
- Examine missing values and data distributions.
- Process demographic, clinical, and triage variables.
- Construct diagnostic groups from DIAG1.
- Generate the final processed dataset.

### 2. Feature Configuration

Two feature configurations are prepared:

- Feature Set A: Basic demographic and reason-for-visit information.
- Feature Set B: Enriched triage information.

### 3. Model Development

Six machine learning approaches are evaluated:

| Model | Description |
|---|---|
| SVM | Support Vector Machine |
| MLP | Multi-Layer Perceptron |
| RF | Random Forest |
| XGBoost | Extreme Gradient Boosting |
| LightGBM | Light Gradient Boosting Machine |
| Stacking | Stacked ensemble learning |

The models are evaluated using consistent experimental configurations and saved experiment outputs.

### 4. Validation Strategy

Three validation experiments are implemented.

**Test 1: Internal Validation**

- Ten cross-validation runs.
- Performance reported using mean and standard deviation.
- Corrected resampled statistical testing.

**Test 2: Geographic Validation**

- Leave-one-region-out validation.
- Four US geographic regions: Northeast, Midwest, South, and West.
- Evaluation of model generalisation across geographic regions.

**Test 3: Temporal Validation**

- Training period: 2016–2019.
- Testing period: 2021–2022.
- Evaluation of performance on later observations.
- 95% bootstrap confidence intervals for performance estimates.

### 5. Model Evaluation

Model performance is assessed using classification and probabilistic evaluation measures, including:

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Confusion matrices.
- ROC curves.
- Brier score.
- Expected Calibration Error (ECE).
- Training and prediction time.

### 6. Uncertainty Quantification

Conformal prediction is incorporated to estimate uncertainty in diagnostic predictions.

The framework examines:

- Prediction set coverage.
- Prediction set size.
- Referral rate.
- Selective accuracy.
- Coverage across diagnostic groups.

Different significance levels (alpha) can be selected to examine how prediction uncertainty affects referral decisions.

When the prediction set does not support a sufficiently confident single diagnosis group, the system recommends referral for clinician review.

### 7. Model Explainability

SHAP is used to interpret the final LightGBM model trained with Feature Set B.

The explainability analysis includes:

- Global feature importance.
- Mean absolute SHAP values.
- Individual patient explanations.
- Examination of correctly classified, incorrectly classified, and referred cases.

This helps identify which patient characteristics contribute to the model's diagnostic predictions.

### 8. Statistical Analysis

Statistical comparisons are performed to assess whether observed differences between models are statistically distinguishable.

The implemented analyses include:

- Corrected resampled t-test following Nadeau and Bengio (2003).
- McNemar's test.
- Holm adjustment for multiple comparisons.
- Statistical significance assessment at the 0.05 level.

## System Features

The project includes an interactive Streamlit application with ten functional modules.

| Module | Functionality |
|---|---|
| 1. Dataset Exploration | Examine records, diagnostic groups, missing values, and cohort distributions. |
| 2. Experimental Configuration | Select validation tests, feature sets, models, alpha levels, and experiment settings. |
| 3. Model Evaluation | Examine classification metrics, confusion matrices, ROC curves, and execution times. |
| 4. Validation and Calibration | Inspect geographic and temporal validation, confidence intervals, and calibration results. |
| 5. Uncertainty and Referral | Examine conformal coverage, prediction set size, and referral behaviour. |
| 6. Explainability | Explore global and individual SHAP explanations. |
| 7. Statistical Analysis | Review statistical comparisons and adjusted p-values. |
| 8. Literature Comparison | Compare the study with an existing diagnostic classification study. |
| 9. New Patient Prediction | Generate diagnostic suggestions using individual patient inputs or CSV uploads. |
| 10. Export Results | Download experimental tables, statistical results, and visualisations. |

## New Patient Prediction

The application includes a prediction interface based on the saved final LightGBM model.

The prediction interface supports:

- Manual entry of patient information.
- CSV upload for multiple patient records.
- Generation of diagnostic probability estimates.
- Display of the three most probable diagnostic groups.
- Conformal prediction sets.
- Referral recommendations when uncertainty is too high.
- SHAP-based explanations for individual predictions.
- Downloadable prediction results.

The final prediction model uses Feature Set B and is trained on the 2016–2019 training data.

**Important:** Predictions are intended for research evaluation and must not be interpreted as confirmed medical diagnoses.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive application |
| Pandas | Data manipulation and processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and model evaluation |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| SHAP | Model explainability |
| Matplotlib | Data visualisation |
| Joblib | Model persistence and loading |

## Repository Structure

```text
nhamcs-triage-diagnostic-support/
│
├── data/
│   └── Dataset and preprocessing resources
│
├── models/
│   └── Saved machine learning models
│
├── outputs/
│   └── Experimental outputs
│
├── reference_results/
│   └── Reference experimental results
│
├── src/
│   └── Core implementation modules
│
├── app.py
├── appcore.py
├── best_model.py
├── extract_rfv.py
├── inspect_inputs.py
├── leakage_checks.py
│
├── run_stage1.py
├── run_stage2.ps1
├── run_stage3.ps1
├── run_test1.py
├── run_test2.py
├── run_test3.py
│
├── aggregate_stage3.py
├── aggregate_test1.py
│
├── stage4_analysis.py
├── stage4_shap.py
├── stage4_stats.py
├── stage5_save_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- pip.
- Windows, Linux, or macOS.

### 1. Clone the Repository

```bash
git clone https://github.com/Bin-Bajah/nhamcs-triage-diagnostic-support.git
```

### 2. Navigate to the Project Directory

```bash
cd nhamcs-triage-diagnostic-support
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available in your browser at:

```text
http://localhost:8501
```

## Experimental Reproducibility

The experimental workflow uses fixed random seeds:

- 11
- 22
- 42
- 2026

The application loads previously generated experimental results rather than retraining all models whenever it is opened.

This allows users to inspect saved model evaluations, validation results, statistical analyses, and explainability outputs without repeating the complete experimental workflow.

## Research Contributions

The study contributes an experimental framework for diagnostic decision support using routinely collected emergency department triage information.

Its main contributions include:

1. Comparative evaluation of six machine learning approaches for multiclass diagnostic classification.
2. Investigation of basic and enriched triage feature configurations.
3. Internal, geographic, and temporal model validation.
4. Integration of probability calibration and conformal uncertainty estimation.
5. SHAP-based global and patient-level model explanations.
6. Statistical comparison of model performance.
7. An interactive application for examining results and generating research predictions.

## Limitations and Ethical Considerations

- The NHAMCS-ED dataset represents emergency department visits in the United States.
- The framework has not been validated for Nigerian healthcare facilities or other primary-care settings.
- Survey-based retrospective data may not represent all clinical environments.
- Diagnostic predictions are subject to uncertainty and potential dataset bias.
- Model explanations do not establish clinical causation.
- The system is a research prototype and has not undergone clinical certification or prospective clinical validation.

**This application is NOT intended for clinical diagnosis, treatment decisions, or replacement of qualified healthcare professionals. All suggestions require independent review by a qualified clinician.**

## Author

**Mustapha Hassan Alibaba**

GitHub: https://github.com/Bin-Bajah

## Repository

https://github.com/Bin-Bajah/nhamcs-triage-diagnostic-support

## Acknowledgement

The project uses data from the National Hospital Ambulatory Medical Care Survey (NHAMCS), conducted by the National Center for Health Statistics (NCHS), Centers for Disease Control and Prevention (CDC).

The author acknowledges the researchers and institutions responsible for making the underlying survey data available for research.

---

*Developed for academic research in machine learning, healthcare analytics, explainable artificial intelligence, and diagnostic decision support.*
