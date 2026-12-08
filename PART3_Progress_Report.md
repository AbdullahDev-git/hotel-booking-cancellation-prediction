# Part 3 Progress Report / Mid-Semester Progress Report (Week 11)

**Project:** Predicting Hotel Booking Cancellations  
**Course:** CS-13410 Introduction to Machine Learning — Semester Project  
**Part:** 3 — Ensembles & Hyperparameter Optimisation  
**Week:** 11 (mid-semester progress report)

---

## 1. Work Completed So Far

### Part 1 and Part 2 — Status: COMPLETE

- **Part 1** delivered the leakage-free preprocessing pipeline (cleaning, outlier handling, feature engineering, `Pipeline` + `ColumnTransformer`, `SelectKBest`, class imbalance via `class_weight="balanced"`). Final Logistic Regression test performance: **F1 ≈ 0.66, ROC-AUC ≈ 0.864**.
- **Part 2** delivered the baseline comparison (Naive Bayes vs Decision Tree). Decision Tree with `max_depth = 12` won: test **F1 ≈ 0.67, ROC-AUC ≈ 0.875**.

### Part 3 — Status: EXECUTED, RESULTS COLLECTED

- **Random Forest** — added & executed:
  - Baseline (`n_estimators=100`): 5-fold CV **F1 = 0.680**, ROC-AUC = 0.882.
  - Tuning via **`RandomizedSearchCV`** (`n_estimators ∈ {100,200,400}`, `max_depth ∈ {None,8,16,32}`, `min_samples_leaf ∈ {1,2,4}`, `n_iter=12`, `scoring="f1"`, 5-fold CV on train set).
  - **Best hyperparameters:** `n_estimators=200, max_depth=32, min_samples_leaf=2` → CV **F1 = 0.698**, ROC-AUC = 0.896.
  - **Held-out test set:** **F1 = 0.704, Recall = 0.814, Precision = 0.620, ROC-AUC = 0.901**.

- **Regularized linear baselines** — Ridge (L2), Lasso (L1), Elastic Net (via `LogisticRegression` penalties, `class_weight="balanced"`): held-out test **F1 ≈ 0.659, ROC-AUC ≈ 0.864** (CV F1 ≈ 0.658 for all three; regularisation differences negligible).

- **AdaBoost, XGBoost, LightGBM** — 5-fold CV on training set + single held-out test evaluation:
  - **AdaBoost** (tuned `n_estimators=200`, `learning_rate=1.0`): CV F1 = 0.569 → test F1 = 0.599, **Recall = 0.515**. Performed worse than simpler baselines.
  - **XGBoost** (`n_estimators=100, max_depth=3, learning_rate=0.1, scale_pos_weight=balanced`): CV F1 = 0.671, ROC-AUC = 0.883; **test F1 = 0.678, Recall = 0.870, Precision = 0.555, ROC-AUC = 0.888**.
  - **LightGBM** (same config): CV F1 = 0.673, ROC-AUC = 0.883; **test F1 = 0.682, Recall = 0.870, Precision = 0.560, ROC-AUC = 0.888**.

### Final Part 3 Comparison — Held-out Test Set (evaluated once)

| Model | CV F1 | Test F1 | Test Recall | Test Precision | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Ridge (L2) | 0.658 | 0.659 | 0.827 | 0.547 | 0.864 |
| Lasso (L1) | 0.658 | 0.659 | 0.828 | 0.547 | 0.864 |
| Elastic Net | 0.658 | 0.659 | 0.828 | 0.547 | 0.864 |
| **Random Forest (tuned)** | **0.698** | **0.704** | **0.814** | **0.620** | **0.901** |
| AdaBoost (tuned) | 0.569 | 0.599 | 0.515 | 0.715 | 0.862 |
| XGBoost | 0.671 | 0.678 | 0.870 | 0.555 | 0.888 |
| LightGBM | 0.673 | 0.682 | 0.870 | 0.560 | 0.888 |

**Winner of Part 3: Random Forest (tuned)** — best held-out F1 (**0.704**) and ROC-AUC (**0.901**).

---

## 2. Key Findings

1. **Tuned Random Forest beats the Decision Tree baseline** (test F1 0.666 → **0.704**, ROC-AUC 0.869 → **0.901**): variance reduction via bagging + tuning worked as expected.
2. **Gradient boosting (XGBoost/LightGBM)** is also strong: test F1 ≈ **0.68**, Recall ≈ **0.87** — better recall than the tuned RF, slightly lower F1.
3. **AdaBoost underperformed** (test Recall collapsed to 0.515) — weak base estimator for this problem; not selected.
4. **Regularized linear models plateau** at F1 ≈ 0.66 — adding ensembles gave a clear lift (+0.045 F1 over logistic regression).

---

## 3. Remaining Plan / Next Steps

1. **Final model decision** for Part 3 write-up — currently leading: tuned Random Forest (or XGBoost/LightGBM). Consider simple ensembling (e.g., RF + XGB/LGBM average) or decision-threshold tuning for F1 optimisation.
2. **Target check:** Part 3 target was *Test F1 > 0.72 and ROC-AUC > 0.90*. Tuned RF: F1 = 0.704 (just short), ROC-AUC = 0.901 (just crossed). Final claim to be supported with more tuning/experiments.
3. Update this progress report with final numbers and **submit** (Week 11 progress report).
4. Proceed to **Part 4**: neural network, clustering, fairness (`country_PRT` concern).
5. **Part 5:** final report & viva.

---

## 4. Risks / Notes

- Held-out test set was evaluated **once** (no reuse) — single-split variance is high; re-run with multiple seeds before final submission.
- Class imbalance handled via `class_weight="balanced"` across all models.
- `country_PRT` (Portuguese guests) remains a top feature → revisit in Part 4 (fairness/discrimination).

---

*Report status: Part 3 experiments executed and results collected; final submission pending.*
