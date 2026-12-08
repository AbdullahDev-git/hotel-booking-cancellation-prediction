# Part 4 — Neural Network vs the Best Part 3 Model, Interpretability & Fairness

**Project:** Predicting Hotel Booking Cancellations (CS-13410, Semester Project)
**Notebook:** `Notebook.ipynb` — the single, consolidated notebook (all numbers below come from its executed output, Part 4 section)
**Covers:** Part 4 neural network + comparison + interpretability/fairness, and Part 4 PCA + k-means / hierarchical clustering (last section of the same notebook)

---

## 1. Experimental protocol (why the comparison is fair)

| Item | Value |
|---|---|
| Dataset | `hotel_bookings.csv`, cleaned exactly as in Part 1 (duplicates, zero-guest rows, leakage columns removed) |
| Split | the same stratified **80/20** split used by Parts 1–3 → 69,784 train / 17,446 test |
| Test set | **evaluated once**, at the end, by every model |
| MLP input | Part 1 leakage-free pipeline: capping/log/scaling + one-hot + `SelectKBest(30)`, fit on training data only |
| Random Forest input | Part 3's own preprocessor (impute + one-hot, no scaling), fit on training data only |
| Class imbalance | `class_weight="balanced"` (RF, DT) / `pos_weight = N_neg/N_pos = 2.633` (MLP) — same idea |
| Randomness | `random_state = 42` everywhere (numpy, torch, sklearn) → results are reproducible |

The Random Forest was re-trained **with the exact hyper-parameters that Part 3's `RandomizedSearchCV`
selected** (`n_estimators=100, max_depth=30, min_samples_split=5, min_samples_leaf=1,
max_features="sqrt"`) and reproduced Part 3's reported numbers **to the fourth decimal**
(0.8058 / 0.6032 / 0.8605 / 0.7092 / 0.9037). That confirms both parts ran the same experiment.

---

## 2. The neural network

PyTorch MLP (TensorFlow could not be used on this machine — Windows Application Control blocks the
TensorFlow DLL — and the task allows Keras *or* PyTorch):

```
Linear(30 → 64) → ReLU → Dropout(0.3) → Linear(64 → 32) → ReLU → Dropout(0.2) → Linear(32 → 1)
```

| Regularisation | Setting | Evidence |
|---|---|---|
| **Dropout** | 0.3 / 0.2 after each hidden layer | in the architecture above |
| **Weight decay** | AdamW, `weight_decay = 1e-4` (+ L2 1e-4 on the kernels) | in the optimiser |
| **Early stopping** | monitor `val_loss`, `patience = 8`, `restore_best_weights` | stopped at **epoch 50**, best epoch **42**, `val_loss = 0.5846`, `val_auc = 0.8914` |

A stratified 15% slice of the training set was used as the validation set; the preprocessing was fit
on the remaining 85% only, so neither the scaler nor the feature selector ever saw the test set.

---

## 3. Comparison against the best model from Part 3

**Held-out test set (17,446 bookings), one shot:**

| Model | Accuracy | Precision | Recall | **F1** | **ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| Decision Tree (Part 2 best, `max_depth=12`) | 0.7628 | 0.5432 | 0.8684 | 0.6683 | 0.8752 |
| **Tuned Random Forest (Part 3 best)** | **0.8058** | **0.6032** | 0.8605 | **0.7092** | **0.9037** |
| **MLP (Part 4)** | 0.7785 | 0.5626 | **0.8778** | 0.6857 | 0.8982 |

**MLP minus the Part 3 winner:**

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Δ (MLP − RF) | −0.0273 | −0.0406 | **+0.0173** | −0.0235 | −0.0055 |

**Confusion matrices** (TN / FP / FN / TP):

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Tuned Random Forest | 9,926 | 2,718 | 670 | 4,132 |
| MLP | 9,367 | 3,277 | 587 | 4,215 |

### Interpretation

1. **The tuned Random Forest from Part 3 remains the best model** (F1 0.7092 vs 0.6857,
   ROC-AUC 0.9037 vs 0.8982). The neural network does **not** beat it.
2. **The gap is small and one-sided.** The MLP is only **0.0055 behind on ROC-AUC** — i.e. its
   *ranking* of bookings by cancellation risk is almost as good as the forest's. Almost the whole F1
   gap comes from the fixed 0.5 decision threshold: the MLP is more willing to say "will cancel",
   which buys it the **best recall of the three models (0.8778)** at the cost of precision
   (0.5626 vs 0.6032). It catches 83 more real cancellations than the RF, but raises 559 more false
   alarms.
3. **Both beat the Part 2 decision tree** (F1 0.6683), so the Part 4 model is a real improvement over
   Part 2, just not over Part 3's ensemble.
4. **Threshold tuning was deliberately not attempted.** Since the MLP's ROC curve is nearly
   equivalent to the RF's, choosing the threshold that maximises F1 would very likely close most of
   the 0.0235 gap — but that would give the MLP an extra tuning step the other models did not get,
   so the one-shot protocol was kept. This is the natural next experiment.
5. **Cost/complexity:** the forest is both more accurate *and* far cheaper to train than the network
   (which needed 50 epochs for a smaller feature set). For this tabular dataset that is the classic
   result: gradient-boosted/tree ensembles stay hard to beat on medium-size, mixed-type tabular data.

---

## 4. Interpretability discussion

Two model-agnostic explanations were computed **on the test set**, then compared with the Random
Forest's built-in impurity importance (both aggregated to the raw source column, so the rankings are
comparable).

**Permutation importance of the MLP** (mean drop in test F1 when the column is shuffled, 10 repeats):

| Rank | Feature | F1 drop |
|---:|---|---:|
| 1 | `agent_agent_9` (one specific travel agent) | 0.1327 |
| 2 | `country_PRT` (Portuguese guests) | 0.0977 |
| 3 | `required_car_parking_spaces` | 0.0461 |
| 4 | `agent_agent_240` | 0.0389 |
| 5 | `total_of_special_requests` | 0.0299 |
| 6 | `customer_type_Transient` | 0.0275 |
| 7 | `lead_time` | 0.0244 |
| 8 | `lead_time_group_0-7` (lead time ≤ 7 days) | 0.0216 |

**SHAP (KernelExplainer, 100 background rows × 200 test rows), mean |SHAP| vs Random Forest
importance:**

| Raw column | MLP mean \|SHAP\| | MLP rank | RF importance | RF rank |
|---|---:|---:|---:|---:|
| `agent` | 0.1551 | 1 | 0.1045 | 3 |
| `country` | 0.1118 | 2 | 0.1600 | 1 |
| `required_car_parking_spaces` | 0.0521 | 3 | 0.0653 | 6 |
| `total_of_special_requests` | 0.0521 | 4 | 0.0565 | 7 |
| `customer_type` | 0.0327 | 5 | 0.0432 | 9 |
| `lead_time` | 0.0316 | 6 | 0.1218 | 2 |
| `lead_time_group_0-7` | 0.0286 | 7 | – (Part 3 does not build it) | – |
| `market_segment` | 0.0211 | 8 | 0.0778 | 4 |
| `distribution_channel` | 0.0170 | 9 | 0.0308 | 11 |
| `adr` | 0.0061 | 12 | 0.0662 | 5 |

**Spearman rank correlation between the two explanations: 0.753.**

### What we learn

- **The two models agree, and the two tools agree.** Permutation importance and SHAP give the same
  ordering, and the MLP's ordering matches the forest's (ρ = 0.753). The neural network has **not**
  discovered a different mechanism — it learned the same one the trees found.
- **The top two signals are identity-like, not behavioural:** a *nationality* (`country`) and *one
  specific travel-agent ID* (`agent`). Nothing about the stay itself — only who the guest is and
  where the booking came from. This is the empirical basis for the fairness concerns in §5.
- **`lead_time` is the strongest behavioural driver** (RF #2, and for the MLP `lead_time` +
  `lead_time_group_0-7` together ≈ 0.060 of mean |SHAP|). Long-lead bookings cancel more, which
  matches the EDA in Part 1.
- **`required_car_parking_spaces` ranks #3 (MLP) / #6 (RF)** — but the PCA/clustering section below (§7.4)
  showed this column is almost certainly **target leakage**: in training, *all 5,865 bookings that
  require a parking space are non-cancellations* (0.0%), versus 30.0% for every other booking, because
  a parking space is only ever recorded for a stay that actually happens. **Both models are partly
  leaning on a leaked field**; Parts 2–4 should be re-run without it before the final report.
- **Where they differ:** the forest spreads importance over `adr`, `arrival_date_month` and
  `stays_in_week_nights`, which the MLP's `SelectKBest(30)` dropped; the MLP uses the engineered
  `total_nights` / `lead_time_group_*`, which Part 3's preprocessor never builds. The differences are
  therefore mostly *pipeline* differences, not model differences.

---

## 5. Fairness and bias-risk discussion

The score is used to decide who is asked for a deposit or overbooked — a decision about people. The
tables below show how the **MLP** behaves per group (threshold 0.5).

### 5.1 Nationality (`country == PRT` vs everyone else)

| Group | n | Base cancel rate | Recall | Precision | FPR | Predicted positive |
|---|---:|---:|---:|---:|---:|---:|
| PRT (Portuguese) | 5,532 | 35.8% | 0.8696 | 0.6374 | 0.2755 | **48.8%** |
| non-PRT | 11,914 | 23.7% | 0.8835 | 0.5205 | 0.2528 | **40.2%** |
| **gap (max−min)** | | 12.1 pts | 0.0139 | **0.1169** | 0.0227 | 0.0859 |

- **Detection is essentially equal** (recall gap 1.4 pts, FPR gap 2.3 pts) — the model is not
  systematically *missing* cancellations from either group.
- **Precision differs by 11.7 points** and the model flags **48.8% of Portuguese bookings vs 40.2%
  of others** as "will cancel".
- **Most of that gap is explained by the base rates, not by the model:** Portuguese bookings really
  do cancel more often in this dataset (35.8% vs 23.7%). A model that is equally good at both groups
  will still be "wrong" more often where the base rate is higher. The residual risk is that
  `country_PRT` is the **#2 SHAP feature**, so nationality is being used *directly*, not only through
  correlated behaviour — and nationality is a protected characteristic in most anti-discrimination
  frameworks.

### 5.2 Customer type and market segment

| Customer type | n | Base rate | Recall | FPR | Predicted positive |
|---|---:|---:|---:|---:|---:|
| Contract | 636 | 15.1% | 0.9479 | 0.0889 | 21.9% |
| Group | 92 | 13.0% | 0.6667 | 0.0250 | 10.9% |
| Transient | 14,392 | 30.3% | 0.8872 | 0.2993 | 47.8% |
| Transient-Party | 2,326 | 14.3% | 0.7410 | 0.1128 | 20.3% |
| **gap** | | | **0.2812** | **0.2743** | 0.3688 |

| Market segment | n | Base rate | Recall | Predicted positive |
|---|---:|---:|---:|---:|
| Online TA | 10,301 | 35.6% | 0.9189 | 58.5% |
| Offline TA/TO | 2,781 | 15.1% | 0.9165 | 23.4% |
| Groups | 992 | 27.4% | 0.9081 | 33.3% |
| Direct | 2,338 | 14.1% | **0.5061** | 16.3% |
| Corporate | 850 | 10.6% | 0.5222 | 11.1% |
| Complementary | 145 | 14.5% | **0.0952** | 3.5% |
| Aviation | 38 | 18.4% | 0.4286 | 13.2% |
| Undefined | 1 | 100% | 0.0000 | 0.0% |
| **gap** | | | **0.9189** | 0.5850 |

**Read with care.** The huge segment gaps are mostly a *sample-size* story: `Aviation` (n = 38),
`Complementary` (n = 145) and `Undefined` (n = 1) are far too small for a stable estimate — a single
mis-classified booking moves their recall by 10+ points. The meaningful signal is the contrast
between the **large** segments: `Direct` and `Corporate` bookings (large n, low base rate) are
detected only ~50% of the time, while `Online TA` (large n, high base rate) is detected ~92% of the
time. That is mostly the base rate again — but it means **a small corporate booking is far less
likely to be flagged as a cancellation risk than an Online-TA booking of the same shape.**

### 5.3 Does removing the nationality signal help? (experiment)

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| MLP (all 30 features) | 0.7785 | 0.5626 | 0.8778 | **0.6857** | **0.8982** |
| MLP (`country_PRT` removed) | 0.7677 | 0.5577 | 0.7539 | 0.6411 | 0.8464 |

| PRT gap | with `country` | without `country` |
|---|---:|---:|
| recall | **0.0139** | 0.3076 |
| precision | **0.1169** | 0.2513 |
| FPR | **0.0227** | 0.1682 |
| predicted-positive | **0.0859** | 0.1449 |

**The obvious mitigation backfires.** Deleting `country` costs **0.045 F1 and 0.052 ROC-AUC**, and
it *widens* every nationality gap (recall gap 0.014 → 0.308). Why: `country_PRT` is one of the few
features that identifies Portuguese bookings correctly, so without it the model has to guess — and
guesses worse for exactly that group. This is a good illustration that **removing a sensitive
feature is not automatically fairer**; it can remove the model's ability to be accurate *for* the
group it was meant to protect.

### 5.4 Risks, and what we recommend

1. **Direct use of a protected attribute.** `country` is a top-2 feature for both models. Any
   deposit/overbooking policy driven by these scores would treat nationalities differently, even
   though the *detection* gap is currently small.
2. **Leakage-driven decisions.** `required_car_parking_spaces` (top-3 for the MLP) is post-outcome
   information. A policy built on it would be confidently wrong in production, and it also inflates
   every score in this report.
3. **Small-group instability.** `Group` (n=92), `Aviation` (n=38), `Complementary` (n=145) and
   `Undefined` (n=1) produce gap numbers that should never be published or acted on.
4. **Base-rate ≠ unfairness, but it needs disclosure.** Different groups cancel at different rates;
   a calibrated model will flag them at different rates. The right response is to *report* per-group
   precision/recall/FPR next to the overall score — not to pretend the groups are identical.
5. **Recommended before deployment:** (a) drop `required_car_parking_spaces` and re-run Parts 2–4;
   (b) report per-group metrics in the final report (the tables above); (c) consider a
   threshold-per-group or cost-sensitive policy rather than a single global 0.5 threshold; (d) keep
   `country` out of any *deployed* model and quantify the accuracy cost (we measured it: −0.045 F1)
   so the trade-off is explicit rather than hidden; (e) never automate deposit/overbooking decisions
   from this score alone — it is a course-project model trained on 2015–2017 European hotel data.

---

## 6. How to reproduce

```bash
pip install -r requirements.txt      # includes torch (CPU wheel) and shap
```
Then run **Run All** from the top of `Notebook.ipynb` (keeps `hotel_bookings.csv` in
the same folder) — every part of the project runs in order in that one notebook. The Part 4 section
saves the trained network to `mlp_cancellation_model.pt`.
`mlp_cancellation_model.keras` is the earlier Keras artifact committed by the team; TensorFlow's DLL
cannot be loaded on this machine (Windows Application Control), so the PyTorch section is the
reproducible path for Part 4.

**Report status:** Part 4 neural network, clustering/PCA, model comparison and the
interpretability/fairness discussion are complete; Part 5 (final report & viva) remains.
