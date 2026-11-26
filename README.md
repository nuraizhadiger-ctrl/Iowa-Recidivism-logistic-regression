# Predicting Recidivism After Release from Iowa Correctional Supervision

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-logistic%20regression-orange)
![pandas](https://img.shields.io/badge/pandas-data%20cleaning-150458)

A binary classification project that predicts whether a person released from Iowa correctional supervision returns to the correctional system. It uses regularized logistic regression on 31,700 public release records and covers data cleaning, leakage-aware feature selection, scaling, odds-ratio interpretation, and a comparison of regularization strengths.

> The code was exported from a [Google Colab notebook](https://colab.research.google.com/drive/1gFbOyGnAm59id6cRkipb-FSIgvUfWfhr).

## Table of Contents

- [Project Overview](#project-overview)
- [Key Results at a Glance](#key-results-at-a-glance)
- [Technologies Used](#technologies-used)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [Key Takeaways](#key-takeaways)
- [Future Improvements](#future-improvements)
- [References](#references)

## Project Overview

Recidivism, the return of a person to the correctional system after release, is a central outcome in criminal justice. This project models that outcome (`is_recid`) from supervision-history variables such as age, months supervised, ranking number, and the type and reason of exit from supervision.

Logistic regression was chosen because the outcome is binary, predicted probabilities stay within [0, 1], and the coefficients convert directly into odds ratios.

**Objectives**

- Clean and prepare a real-world administrative dataset.
- Exclude variables that are only known after release (data leakage) and protected attributes (race, sex).
- Fit a simple two-feature model and interpret it through odds ratios.
- Evaluate a full model with a confusion matrix, accuracy, ROC-AUC, precision, and recall.
- Compare L2 regularization strengths (`C = 0.01, 1, 100`) and choose one.

## Key Results at a Glance

| Metric (full model, test set, threshold 0.5) | Value |
|---|---|
| Accuracy | 0.6055 |
| ROC-AUC | 0.6591 |
| Recall (recidivists) | 0.649 |
| Precision (recidivists) | 0.475 |
| Specificity | 0.580 |

The model shows a modest but real signal. Release on parole and younger age are associated with higher odds of recidivism. Regularization in the tested range changes performance very little, and `C = 1` was chosen.

## Technologies Used

| Area | Tools |
|---|---|
| Language | Python 3 |
| Data handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Statistics | `statsmodels` (variance inflation factor) |
| Modeling | `scikit-learn` (`LogisticRegression`, `SimpleImputer`, `StandardScaler`, `train_test_split`, metrics) |
| Environment | Google Colab (original notebook) |

## Dataset

- **Source:** [Iowa Prison Recidivism Status](https://catalog.data.gov/dataset/iowa-prison-recidivism-status) on Data.gov (State of Iowa; dataset last updated 22 January 2026)
- **Download date:** 18 November 2026
- **Unit of observation:** one person's release record from correctional supervision
- **Raw size:** 31,703 rows and 37 columns. Three rows with a missing `sex` value were removed, leaving **n = 31,700**.
- **Target:** `is_recid`, a column already present in the data (1 = returned to the correctional system, 0 = did not)

| Class | Count | Share |
|---|---|---|
| 0, did not return | 20,001 | 63.1% |
| 1, returned | 11,699 | 36.9% |

The classes are moderately imbalanced, so the models use `class_weight='balanced'` and the split is stratified.

**Predictors:** 36 columns (3 numeric: `age`, `months_supervised`, `ranking_number`; 33 dummy variables from `exit_type`, `exit_class`, `exit_subtype`, `exit_sup`, `exit_sup_reason`). A missing-value indicator for `ranking_number` brings the model to 37 inputs.

**Columns not used as predictors**

| Reason | Columns |
|---|---|
| Empty or identifier columns, dropped | `total_violence_score`, `violence_risk`, `total_victimization_score`, `victimization_risk` (entirely empty); `record_id`, `offender_cd`, `charge_id`; `birth_date` |
| Known only after release (leakage) | `days_to_recid`, `survival_time_months`, `new_tech`, `recid_convicting_crime_*` |
| Protected attributes | `race`, `sex` |
| Redundant | `report_fiscal_year` (strongly correlated with `cohort_fiscal_year`); `cohort_fiscal_year` is also left out of the predictors |
| Not used | Date, region, and work-unit columns, and `risk_ranking` (the code excludes it; the report does not discuss it) |

## Project Structure

```
.
├── HW2_Zhadiger_Nuray.py                        # Full pipeline (exported from Colab)
├── iowa_prison_recidivism_status_984_rows.csv   # Input data (download separately; see Dataset)
└── README.md
```

## Methodology

1. **Inspect.** Check missing values with `isna().sum()`. No duplicate rows were found.
2. **Clean.** Drop the columns listed above, remove the 3 rows with missing `sex`, and parse the date columns with `pd.to_datetime`.
3. **Group rare categories.** `exit_class` categories with fewer than 500 records become `Other_Rare`; `exit_subtype` categories with fewer than 300 records become `Other_Subtype`.
4. **Encode.** `pd.get_dummies(..., drop_first=True)` on the five categorical variables.
5. **Check multicollinearity.** The correlation heatmap led to dropping `report_fiscal_year`. VIFs for the numeric predictors were close to 1 (`age` 1.058, `months_supervised` 1.006, `ranking_number` 1.059), so none were removed.
6. **Split.** 70/30 stratified split, `random_state=42`: 22,190 training and 9,510 test rows (test set: 6,000 class 0 and 3,510 class 1).
7. **Impute and scale.** Median imputation with a missing indicator (only `ranking_number` had missing values: 1,109 in the training set), then `StandardScaler`. Both are fit on the training data only to avoid leakage.
8. **Model.**
   - *Simple model:* the two features most correlated with the target (`exit_sup_reason_Parole Granted`, |r| = 0.143, and `age`, |r| = 0.090), reported as odds ratios.
   - *Full model:* all 37 inputs, `class_weight='balanced'`, `max_iter=1000`, decision threshold 0.5.
   - *Regularization:* the full model refit with `C` in `{0.01, 1, 100}`. The penalty is scikit-learn's default L2.

ROC-AUC is treated as the primary metric and recall for class 1 as the operational metric, since accuracy is misleading on imbalanced data.

## Results

### Simple logistic regression (standardized features)

| Feature | Beta (per 1 SD) | Odds ratio | Interpretation |
|---|---|---|---|
| `exit_sup_reason_Parole Granted` | 0.3258 | 1.385 | Odds are 38.5% higher per 1 SD (SD = 0.477); about 1.98 for the 0 to 1 contrast |
| `age` | -0.2204 | 0.802 | Odds are 19.8% lower per 10.4 years (1 SD); about 0.979 per year |

These are associations, not causal effects. The report suggests the parole effect likely reflects who is selected for parole and supervision.

### Full model confusion matrix (test set, n = 9,510)

| | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 3,479 (TN) | 2,521 (FP) |
| **Actual 1** | 1,231 (FN) | 2,279 (TP) |

The model finds about 65% of true recidivists (2,279 of 3,510), but only 47.5% of the people it flags actually return. Its accuracy (0.6055) is below that of always predicting "no return" (6,000 / 9,510 = 0.631), so balanced weights deliberately trade accuracy for detecting recidivists.

### Regularization comparison (test set)

| C | Penalty | Accuracy | ROC-AUC | Mean abs beta | Max abs beta | L2 norm |
|---|---|---|---|---|---|---|
| 0.01 | Strong | 0.6049 | 0.6587 | 0.0939 | 0.2992 | 0.7741 |
| 1 | Default | 0.6055 | 0.6591 | 0.1059 | 0.3174 | 0.8435 |
| 100 | Weak | 0.6054 | 0.6591 | 0.1061 | 0.3176 | 0.8446 |

Strong regularization shrinks the coefficient vector by about 8%, but test performance barely changes. This is expected with n much larger than the number of inputs (22,190 rows, 37 inputs). **`C = 1` was chosen:** it ties for the best accuracy and ROC-AUC while keeping a real penalty.

The largest coefficients at `C = 1` are `exit_sup_reason_Released to Special Sentence` (0.3174), `exit_sup_reason_Parole Granted` (0.3072), and `ranking_number` (-0.2979).

<!-- Optional: add the correlation heatmap, e.g. ![Correlation heatmap](assets/correlation_heatmap.png) -->

## How to Run

**Requirements:** Python 3 and the packages below. No `requirements.txt` is provided; the list comes from the imports in the script. `scikit-learn` 1.2 or newer is needed because the code uses `set_output(transform="pandas")`.

```bash
pip install pandas numpy seaborn matplotlib statsmodels scikit-learn
```

**Steps**

1. Download the dataset from the Data.gov link above.
2. Place the CSV next to the script and make sure its name matches the one in the code (`iowa_prison_recidivism_status_984_rows.csv`), or edit the `pd.read_csv(...)` line.
3. Run the script:

   ```bash
   python HW2_Zhadiger_Nuray.py
   ```

   The correlation heatmap opens in a plotting window. Statements such as `df.head()` and `df.info()` only display output in a notebook; for the step-by-step view, use the [Colab notebook](https://colab.research.google.com/drive/1gFbOyGnAm59id6cRkipb-FSIgvUfWfhr).

## Limitations

- Predictive power is limited (ROC-AUC 0.66), so the model is not accurate enough for individual decisions on its own.
- Results come from a single split (`random_state=42`); no cross-validation, probability calibration, or other models were tried.
- `C` was compared and chosen using test-set metrics, with no separate validation set.
- The two simple-model features were chosen by marginal correlation, and one is a dummy variable whose per-SD odds ratio is less intuitive than the 0/1 contrast.
- Excluding race and sex does not remove all bias, since remaining variables may be correlated with them.
- The 0.5 threshold was not tuned to the relative costs of false positives and false negatives.
- All findings are associations, not causal effects.

## Key Takeaways

- Administrative data needs careful cleaning: empty columns, rare categories, and variables recorded after the outcome.
- Fitting imputers and scalers on the training set only keeps test information out of training.
- Standardized coefficients can be read as odds ratios per 1 SD, but odds ratios describe odds, not probabilities.
- On an imbalanced target, ROC-AUC, recall, and precision give a fuller picture than accuracy.
- L2 regularization shrinks coefficients, but with many more rows than features it has little effect on test performance.

## Future Improvements

These are suggestions and are not implemented in the current work.

- Select `C` and the decision threshold with cross-validation and a validation set.
- Calibrate predicted probabilities.
- Compare with L1 regularization or tree-based models.
- Add a fairness analysis across demographic groups.
- Add a `requirements.txt` with pinned versions and a license file.

## References

1. State of Iowa (Research). *Iowa Prison Recidivism Status* [dataset]. Data.gov. https://catalog.data.gov/dataset/iowa-prison-recidivism-status
2. James, G., Witten, D., Hastie, T., Tibshirani, R., and Taylor, J. (2023). *An Introduction to Statistical Learning with Applications in Python*. Springer.
3. McKinney, W. (2022). *Python for Data Analysis*, 3rd ed. O'Reilly Media.
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
5. scikit-learn developers. [LogisticRegression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
