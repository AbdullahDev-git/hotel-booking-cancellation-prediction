# Model Comparison (Copy-Paste for Report)

## Filled Comparison Table

| Model | CV F1 | CV Recall | CV Precision | CV ROC-AUC | Test F1 | Test Recall | Test ROC-AUC |
|-------|-------|-----------|--------------|------------|---------|-------------|--------------|
| **Naive Bayes** (GaussianNB, var_smoothing=1e-3) | 0.577 | 0.791 | 0.454 | 0.793 | 0.58 | 0.80 | 0.799 |
| **Decision Tree** (max_depth=12, class_weight="balanced") | **0.666** | **0.849** | **0.548** | **0.869** | **0.67** | **0.87** | **0.875** |

---

## Winner: **Decision Tree (max_depth=12)**

## Why

The Decision Tree outperforms Naive Bayes on all metrics (CV F1: 0.666 vs 0.577, Test F1: 0.67 vs 0.58). Key reasons:

1. **Feature interactions:** Features are correlated (lead_time ↔ lead_time_group, market_segment ↔ distribution_channel). Naive Bayes assumes independence → violated. Decision Trees naturally model interactions through hierarchical splits.

2. **Non-linear boundaries:** Cancellation risk is U-shaped with lead_time (very short AND very long = higher risk). GaussianNB assumes Gaussian likelihoods → can't capture this. Trees split at multiple thresholds.

3. **Robust to one-hot correlations:** One-hot columns are mutually exclusive; NB's Gaussian assumption breaks, trees handle via binary splits.

4. **Interpretability:** DT provides clear rules (root split on lead_time, then parking/country/agent) useful for hotel managers.

5. **Test-set validation:** CV F1 ≈ Test F1 for both → no overfitting. DT maintains 15% F1 advantage on held-out data.

---

## Key Observations

- Decision Tree is the clear winner for this dataset
- Both models achieve high recall (>0.80) via `class_weight="balanced"` — meets business need to catch cancellations
- Precision remains modest (0.46-0.54) — many false alarms, but acceptable cost for overbooking management
- ROC-AUC gap (0.869 vs 0.793) shows DT is better at *ranking* bookings by cancellation risk
- Feature engineering helped: `has_prev_cancel`, `lead_time_group`, `total_nights` all appear in DT's top 15 features
- **Fairness note:** `country_PRT` (Portuguese guests) is a top-5 feature in DT → Part 4 must examine discrimination risk

---

## Part 3: Ensembles & Regularized Baselines (Latest Comparison)

Trained and compared Random Forest (tuned), AdaBoost, XGBoost, LightGBM, plus Ridge/Lasso/Elastic Net baselines on the same leakage-free Part 1 pipeline (`class_weight="balanced"`).

### Held-Out Test Set (single evaluation, best tuned models)

| Model | CV F1 | Test F1 | Test Recall | Test Precision | Test ROC-AUC |
|-------|-------|---------|-------------|----------------|--------------|
| **Random Forest** (tuned: n_estimators=200, max_depth=32, min_samples_leaf=2) | **0.698** | **0.704** | 0.814 | 0.620 | **0.901** |
| LightGBM (n_estimators=100, depth=3, lr=0.1) | 0.673 | 0.682 | 0.870 | 0.560 | 0.888 |
| XGBoost (n_estimators=100, depth=3, lr=0.1) | 0.671 | 0.678 | 0.870 | 0.555 | 0.888 |
| AdaBoost (tuned: n_estimators=200, lr=1.0) | 0.569 | 0.599 | 0.515 | 0.715 | 0.862 |
| Ridge (L2) | 0.658 | 0.659 | 0.827 | 0.547 | 0.864 |
| Lasso (L1) | 0.658 | 0.659 | 0.828 | 0.547 | 0.864 |
| Elastic Net | 0.658 | 0.659 | 0.828 | 0.547 | 0.864 |

**Part 3 Winner: Random Forest (tuned)** — best test F1 (0.704) and ROC-AUC (0.901).

### Why Random Forest over Decision Tree / baselines
- Decision Tree (Part 2): test F1 0.67, ROC-AUC 0.875 → Tuned RF: F1 0.704, ROC-AUC 0.901 (variance reduction).
- vs Linear/regularized baselines: F1 0.66 → 0.70 (+0.045), showing ensembles add value.
- AdaBoost failed (weak base estimator; Recall 0.52).

---

## Next Steps (Part 3)
1. **Random Forest** — DONE (tuned, best model so far).
2. **XGBoost / LightGBM** — DONE (strong, Recall 0.87).
3. **Hyperparameter tuning** — DONE via `RandomizedSearchCV` (RF) / manual-best (boosting).
4. **Threshold tuning** — PENDING (optimise decision threshold for F1/Recall trade-off).
5. **Target:** Test F1 > 0.72, ROC-AUC > 0.90 — tuned RF just missed F1 target (0.704) but hit ROC-AUC (0.901); final confirmation pending.