# Probability of Default (PD) Analysis – Credit Risk Modelling

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green)
![Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626)

An end-to-end credit risk project that builds and compares **Logistic Regression** and **Gradient Boosted Trees (XGBoost)** to estimate the **Probability of Default (PD)** of loan applicants. It covers data exploration, cleaning, modelling, evaluation, threshold selection, expected-loss estimation, cross-validation, and handling class imbalance.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Workflow](#workflow)
- [Key Results](#key-results)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key Learnings](#key-learnings)
- [Limitations & Next Steps](#limitations--next-steps)

---

## Project Overview

Probability of Default is one of the core metrics banks use to assess credit risk and decide whether to accept new clients. This project demonstrates:

- How PD models are built with logistic regression and gradient boosted trees
- How to evaluate them (accuracy, precision/recall, ROC-AUC, confusion matrices)
- How to choose a decision threshold based on business cost
- How to translate PD predictions into **Expected Loss** (`EL = PD × LGD × EAD`)
- How to improve performance with hyperparameter tuning, cross-validation and undersampling

## Dataset

A fictional credit dataset of **32,581 loans** (source: DataCamp), with ~22% of loans in default.

| Column | Type | Description |
|---|---|---|
| `person_age` | int | Age of the borrower |
| `person_income` | int | Total yearly income |
| `person_home_ownership` | category | RENT, OWN, MORTGAGE, OTHER |
| `person_emp_length` | float | Years of employment |
| `loan_intent` | category | Purpose of the loan (education, medical, debt consolidation, ...) |
| `loan_grade` | category | Loan grade (A, B, C, ...) |
| `loan_amnt` | int | Loan amount |
| `loan_int_rate` | float | Yearly interest rate |
| `loan_status` | binary | **Target**: 0 = non-default, 1 = default |
| `loan_percent_income` | float | Share of income used to service the debt |
| `cb_person_default_on_file` | binary | Previously defaulted (Y/N) |
| `cb_person_cred_hist_length` | int | Years of credit history |

> The dataset is not included in this repository. Place the CSV in the project folder (see [Getting Started](#getting-started)).

## Workflow

1. **Data exploration** – summary statistics, missing values, duplicates (137 duplicated rows), distributions, scatter plots and cross-tabs by loan intent, home ownership and grade.
2. **Data cleaning**
   - Removed outliers: employment length > 60 years and age > 100
   - Imputed missing employment length with the **median**
   - Dropped rows with missing interest rate
3. **Feature preparation** – one-hot encoding of categorical variables (`pd.get_dummies`).
4. **Logistic regression** – 60/40 train/test split, baseline on 3 features, then the full feature set.
5. **Model evaluation** – classification report, confusion matrices, ROC curve and AUC, and a threshold sweep (default recall vs. non-default recall vs. accuracy).
6. **XGBoost** – trained on the same data, compared to logistic regression; feature importance by weight.
7. **Expected loss** – computed per loan with a fixed LGD of 20%.
8. **Cross-validation** – `xgb.cv` (5- and 10-fold) and `cross_val_score` with tuned `learning_rate` and `max_depth`.
9. **Class imbalance** – random undersampling of the majority (non-default) class.
10. **Final comparison** – ROC chart and metrics for both models at a 40% PD threshold.

## Key Results

Test set: 11,784 loans (40% hold-out, `random_state=123`).

| Model | Accuracy | Default Recall | Default Precision | AUC |
|---|---|---|---|---|
| Logistic Regression (threshold 0.5) | 0.82 | 0.38 | 0.66 | 0.81 |
| Logistic Regression (threshold 0.4) | 0.81 | 0.52 | 0.57 | 0.81 |
| XGBoost (threshold 0.4, tuned) | 0.93 | 0.73 | 0.94 | **0.94** |

Other highlights:

- **Expected loss** on the test portfolio (LGD = 20%): Logistic Regression ≈ **$5.87M** vs. XGBoost ≈ **$5.40M**.
- **Cross-validation** of XGBoost (4-fold) gives ~**0.93 accuracy**; the 10-fold CV mean test AUC is **0.94**.
- **Undersampling** the non-default class raised default recall from **0.73 to 0.82** (and AUC from 0.861 to 0.866 on hard predictions) at the cost of more false positives, which is a worthwhile trade-off when missing a default is the more expensive error.
- **Lowering the PD threshold** (0.5 → 0.4) for logistic regression increases default recall, reducing unexpected loss from missed defaults.

**Takeaway:** XGBoost clearly outperforms logistic regression on every metric that matters for credit risk, especially default recall and AUC.

## Getting Started

### Prerequisites

```
python >= 3.9
numpy
pandas
matplotlib
scikit-learn
xgboost
jupyter
```

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas matplotlib scikit-learn xgboost jupyter
```

### Running the notebook

```bash
jupyter notebook PD_Analysis_Credit_Risk.ipynb
```

The notebook was written in **Google Colab** and loads data via `google.colab.files.upload()`. To run it locally, replace that cell with:

```python
raw_data = pd.read_csv("credit_risk_dataset.csv")
```

## Repository Structure

```
.
├── PD_Analysis_Credit_Risk.ipynb   # Main analysis notebook
├── credit_risk_dataset.csv         # Dataset (add locally)
└── README.md
```

## Key Learnings

- Data quality checks (outliers, missing values, duplicates) have a direct impact on model quality.
- Accuracy alone is misleading with imbalanced data; **default recall** and **expected loss** better reflect business risk.
- The probability threshold is a business decision, not just a modelling one.
- Gradient boosted trees capture non-linear relationships that logistic regression misses.
- Cross-validation and undersampling make results more robust and improve default detection.

## Limitations & Next Steps

- LGD is fixed at 20%; in practice, LGD and EAD should be modelled too.
- Features in the final model include `loan_grade` and `loan_int_rate`, which may already encode a prior risk assessment (potential leakage in a real setting).
- Add systematic hyperparameter tuning (grid/random/Bayesian search) and try SMOTE or class weights as alternatives to undersampling.
- Add probability calibration (`calibration_curve`) and model explainability (SHAP).
- Package the pipeline into reusable scripts and add unit tests.

## License

This project is released under the MIT License. Feel free to use and adapt it.

## Author

**Your Name** – [GitHub](https://github.com/<your-username>) · [LinkedIn](https://www.linkedin.com/in/<your-profile>)
