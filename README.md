<p align="center">
  <img src="images/ola_driver.png" alt="Ola Logo" height="250">
</p>

<h1 align="center">Ola Drivers Churn Analysis</h1>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/pandas-3.x-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas 3">
  <img src="https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn 1.10">
  <img src="https://img.shields.io/badge/XGBoost-3.x-189FDD?style=for-the-badge" alt="XGBoost 3">
  <img src="https://img.shields.io/badge/SHAP-explainability-FF0D57?style=for-the-badge" alt="SHAP">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?style=for-the-badge" alt="uv">
</p>

---

## 📚 Table of Contents
- [Project Overview](#-project-overview)
- [Quick Start](#-quick-start)
- [What's New in v2](#-whats-new-in-v2)
- [Dataset Overview](#-dataset-overview)
- [Methodology](#-methodology)
- [Results](#-results)
- [Explainability](#-explainability)
- [Insights and Recommendations](#-insights-and-recommendations)
- [Caveats](#-caveats)

---

## 🚀 Project Overview

This project studies driver retention on Ola, one of India's largest ride-hailing platforms. When drivers churn,
service becomes less consistent and Ola spends more on recruiting, background checks, training and onboarding.

**Objectives**
1. **Predict** which drivers are at risk of leaving.
2. **Profile** the demographic, tenure and performance patterns linked to churn.
3. **Prioritise** active drivers for retention programmes with a ranked risk watchlist.

Every number and chart in this README comes from running the notebook end-to-end on the real dataset in `data/`.

---

## ⚡ Quick Start

```bash
# requires uv (https://docs.astral.sh/uv/)
uv sync                                   # Python 3.12+, pandas 3, scikit-learn 1.10, XGBoost 3, SHAP
uv run jupyter lab OLA_Drivers_Churn_Analysis.ipynb

# or re-execute the whole notebook headlessly (about 45 s on a laptop)
uv run jupyter nbconvert --to notebook --execute --inplace OLA_Drivers_Churn_Analysis.ipynb
```

The notebook reads `data/ola_driver_scaler.csv` with a relative path. You don't need Google Colab or a Drive mount.

---

## ✨ What's New in v2

| Area | v1 | v2 |
|---|---|---|
| Environment | Google Colab plus Drive mount | `pyproject.toml` with **uv**, runs locally on the repo's data |
| Libraries | Unpinned | **pandas 3** (Copy-on-Write, Arrow strings), **scikit-learn 1.10**, **XGBoost 3.4**, **SHAP 0.54** |
| Date parsing | Formats inferred, which **swapped day and month** on many rows | Explicit `%m/%d/%y` and `%d/%m/%y` formats |
| Imputation | KNN on `age` across all drivers | Forward/back-fill **within each driver** (age and gender are per-driver attributes) |
| Feature engineering | 2 flags (rating up, income up) | Trajectory features: rating change and mean, income change %, promotion, business value per month, share of zero or negative business months, tenure at window start |
| Leakage | Outlier clipping and encoding fitted **before** the train/test split | Every transform lives inside a `Pipeline`/`ColumnTransformer` and is fitted on training folds only |
| Preprocessing | `LabelEncoder` and `MinMaxScaler` on everything | `set_config(transform_output="pandas")`, `OneHotEncoder(min_frequency=…, handle_unknown="infrequent_if_exist")`, Yeo-Johnson `PowerTransformer` for the linear model |
| Models | LR, RF, XGBoost | LR (new `alpha` API), RF, **HistGradientBoosting** (`categorical_features="from_dtype"`), **XGBoost** (`enable_categorical=True`) |
| Class imbalance in XGBoost | `cale_pos_weight` typo, so the weight was never applied | `scale_pos_weight` set correctly |
| Tuning | Exhaustive `GridSearchCV` (2,187 fits per fold) | `RandomizedSearchCV` (60 candidates) plus **`TunedThresholdClassifierCV`** for the decision threshold |
| Validation | Single split | Stratified 5-fold CV (`RocCurveDisplay.from_cv_results`) plus a hold-out test set |
| Explainability | Impurity importance | **Permutation importance** on the test set plus **SHAP** beeswarm |
| Output | None | **Risk watchlist** of currently active drivers, with Low/Medium/High bands |

---

## 📊 Dataset Overview

`data/ola_driver_scaler.csv` has **19,104 monthly records** for **2,381 drivers**, from January 2019 to
December 2020.

| Column | Description |
|---|---|
| `MMM-YY` | Reporting month |
| `Driver_ID` | Unique driver id |
| `Age`, `Gender`, `City`, `Education_Level` | Demographics |
| `Income` | Average monthly income |
| `Dateofjoining`, `LastWorkingDate` | Joining date and last working date (null means the driver is still active) |
| `Joining Designation`, `Grade` | Designation at joining and current grade |
| `Total Business Value` | Monthly business acquired (negative values reflect cancellations or refunds) |
| `Quarterly Rating` | Rating from 1 to 5 |

**Target:** `churned = 1` if the driver has a `LastWorkingDate`. **67.9%** of drivers churned (1,616 of 2,381).

---

## 🧠 Methodology

1. **Clean.** Normalise column names, parse dates with explicit formats, and fill `age`/`gender` within each driver.
2. **Consolidate.** Collapse monthly rows into one row per driver with `groupby().agg()` named aggregations, and engineer trajectory features.
3. **Explore.** Plot churn rate by categorical feature, by city and by joining cohort, compare income and business value, and compute a Spearman correlation matrix.
4. **Model.** Use a stratified 80/20 split, then compare four class-weighted models with 5-fold CV.
5. **Tune.** Run a randomised hyper-parameter search for XGBoost, then pick the decision threshold with `TunedThresholdClassifierCV` (optimising F1).
6. **Evaluate.** Score every model once on the untouched test set.
7. **Explain.** Compute permutation importance and SHAP values.
8. **Act.** Score active drivers to build a retention watchlist.

### EDA highlights

| | |
|---|---|
| ![Quarterly rating](images/quarterly_rating_dist.png) | ![City churn](images/city_churn_dist.png) |
| ![Income vs churn](images/income_vs_churn.png) | ![Correlation](images/correlation_map.png) |

- Drivers whose **latest quarterly rating is 1** dominate the churned group. Rating has the strongest correlation with churn (Spearman ρ = −0.52).
- Median income is **₹51.6k for churned** vs **₹64.2k for retained** drivers. Median monthly business value is **₹1.0 lakh** vs **₹3.7 lakh**.
- Churned drivers had **zero business in 60%** of their months, against 33% for retained drivers.
- The cities with the most churn are **C13 (82%)**, **C17 (78%)**, **C23 (77%)** and **C2 (76%)**.
- By cohort, churn is lowest for 2014 joiners (28%) and peaks for **2018 (88%)** and **2019 (83%)** joiners.

---

## ⚙️ Results

**5-fold cross-validation (training set)**

| Model | CV ROC-AUC | CV PR-AUC | CV F1 |
|---|---|---|---|
| Random Forest | 0.919 | 0.958 | 0.863 |
| HistGradientBoosting | 0.919 | 0.960 | 0.877 |
| XGBoost (default) | 0.907 | 0.954 | 0.870 |
| Logistic Regression | 0.896 | 0.947 | 0.850 |

After the randomised search, the tuned XGBoost reaches **0.918 CV ROC-AUC**.

**Hold-out test set (477 drivers, positive class = churned)**

| Model | Precision | Recall | F1 | PR-AUC | Train ROC-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 91.32% | 81.17% | 85.95% | 94.98% | 91.26% | 91.91% |
| Random Forest | 92.15% | 83.33% | 87.52% | 96.22% | 98.30% | 92.92% |
| HistGradientBoosting | 91.06% | 84.88% | 87.86% | **96.51%** | 98.50% | **93.20%** |
| XGBoost (tuned, threshold 0.5) | **93.88%** | 80.56% | 86.71% | 96.44% | 95.44% | 93.13% |
| **XGBoost (tuned + threshold 0.33)** | 87.21% | **92.59%** | **89.82%** | 96.44% | 95.44% | 93.13% |

All four models rank drivers about equally well (test ROC-AUC 0.92–0.93). **Tuning the decision threshold matters
most:** lowering it from 0.5 to 0.33 raises recall from 80.6% to **92.6%** and F1 to **89.8%**. The model then
finds 300 of the 324 churners in the test set and wrongly flags 44 of 153 retained drivers. The tuned XGBoost also
overfits less than RF or HGB (train/test ROC-AUC gap of 0.02 vs 0.05).

| v1 (old README) | v2 |
|---|---|
| Test ROC-AUC 0.894, F1 0.863, Recall 0.887 | Test ROC-AUC **0.931**, F1 **0.898**, Recall **0.926** |

![Evaluation](images/xgboost_evaluation.png)

---

## 🔬 Explainability

| Permutation importance (test ROC-AUC drop) | SHAP summary |
|---|---|
| ![Permutation importance](images/feature_importance_xgboost.png) | ![SHAP](images/shap_summary.png) |

The model relies on four signals: **joining year**, **total business value**, **latest quarterly rating**, and the
**share of zero-business months**.

---

## 🔍 Insights and Recommendations

**Key drivers of churn**
1. **Low or falling ratings.** A latest rating of 1, or a rating that dropped during the window, is the strongest behavioural signal.
2. **No progression.** Only 43 drivers (about 2%) got an income raise or a promotion, and just 7% of them churned, against 68% overall.
3. **Disengagement.** Months with zero business, and low business value per month, come before an exit.
4. **Cohort.** Joiners from 2018–2019 churn at 83–88%. The 2020 cohort looks safer mainly because of right-censoring: those drivers have had less time to leave.
5. **City.** Churn ranges widely between cities, so local market conditions matter.

**Recommendations for Ola**
- **Rating-recovery programme:** coaching and support for drivers whose rating falls to 1–2.
- **Transparent progression:** earnable income increments and grade promotions within the first 12 months.
- **Early-warning trigger:** contact drivers after one or two zero-business months.
- **City-specific incentives** in C13, C17, C23 and C2.
- **Risk watchlist:** the notebook scores all 765 active drivers (34 High, 197 Medium, 534 Low risk). Focus retention spend on the High band.

---

## ⚠️ Caveats

- This is a **profiling** model built on aggregates over the whole window, such as the latest rating and the share of zero-business months. For true forward prediction, build the features on a rolling basis: features up to month *t* predict churn in months *t+1* to *t+3*.
- Watchlist scores for active drivers are in-sample. Use them to rank drivers, not as calibrated probabilities.
- The dataset is the public Ola case-study extract. Results describe that sample only.
