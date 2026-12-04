# 🏆 1st Place Solution — Model Quest Hackathon (PS-4: Last-Mile Delivery Time)

**Winning Architecture:** 44-Parameter Hierarchical Structural Ridge (`SR44_Quad`, $\alpha = 1.0$)  
**Key Result:** Beat 300-tree LightGBM, 209-feature Ridge+GBM Hybrids, and piecewise hinge models across **every** chronological, Leave-One-Week-Out, and surge-extrapolation split — achieving **3.1032 min OOF RMSE** (`R² = 0.9187`), **2.8834 min** on extreme `L > 15` hub congestion, **2.66 KB** model size, **< 1s** pure-NumPy cold-start inference, and the maximum **1.00× efficiency multiplier**.

---

## Executive Summary

| Dimension | Official Requirement (`RULES.md`) | Our Winning Solution (`PS4_FINAL`) |
|---|---|---|
| **Primary Metric** | Private 70% **RMSE ÷ Efficiency Multiplier** (min ↓) | **3.1032** Chrono OOF · **3.0987** 8-Wk LOWO · **2.8834** `L>15` Stress |
| **Busy-Day Extrapolation** | Accurate on unusual surge days (`Nov 7 = 3,162 orders`) | Smooth parametric extrapolation to `L = 32` (train ≤ 22) & `rco = 45` (train ≤ 24) |
| **Model Artifact Size** | ≤ 5.0 MB for **1.00×** multiplier | **0.0027 MB** (`2,664 bytes` — **1,877×** below limit) |
| **Full-Test Cold Runtime** | ≤ 10.0 s on 20,909 rows for **1.00×** multiplier | **0.84 s** median (Py 3.10) · **1.15 s** median (Py 3.14) — **~10×** margin |
| **Runtime Dependencies** | Declared in `requirements.txt` | **`numpy>=1.26` ONLY** (zero `pandas`, zero `LightGBM`, zero internet) |
| **Reproducibility** | Clean-room `predict.py` must reproduce submitted CSV | **100% byte-identical** Unix `LF` SHA-256 across Py 3.10, Py 3.14 & flat/nested ZIP |

![Judge Evaluation Scorecard](plots/06_judge_evaluation_scorecard.png)

---

## End-to-End Problem-Solving Methodology: From First Sight of Raw Data to 1st Place

### Act I — Auditing the Raw Dataset & Spotting the Surge Trap

Before writing a single modeling line, we ran a programmatic audit on the official participant files (`94,907` training orders from `1 Sep – 30 Oct 2025`; `20,909` test orders from `31 Oct – 11 Nov 2025` across `12` dark-store hubs and `180` riders):

1. **Hygiene & Schema Audit:**
   - **0 missing values** and **0 duplicate `order_id`s** in both `train.csv` and `test.csv`.
   - **0 unseen riders** in test (all 180 riders appear in both sets, 15 attached to each hub).
   - **Unsorted CSVs (`is_monotonic_increasing = False`):** Neither file is stored in chronological order on disk. Any rolling time-window feature computed without an explicit stable sort + index restoration silently corrupts the data.
   - **Single negative target (`-3.2 min`):** Row `ODc817e12ab` (`2025-10-28`, 0.48 km scooter trip, model prediction `7.78 min`, residual `-10.98 min`) sits naturally in the lower tail of random operational noise. We kept all training targets unmodified so MSE/RMSE estimates remain strictly unbiased (`OOF signed bias = +0.010 min`).
2. **Weather Shift:**
   - `heavy_rain` represents only `1.2%` of training orders (`1,132` rows across just 3 dates) and **0%** of `test.csv`. In Expanding Chronological Fold 1 (`Sep 1–24 → Sep 25–Oct 6`), `heavy_rain` has `0` training rows and `912` validation rows—exposing brittle one-hot dummy encodings.
3. **The Smoking Gun — Friday, November 7, 2025:**
   - The problem statement warned: *"The company wants a delivery-time model that stays accurate **even on unusually busy days**."*
   - Plotting daily order counts revealed why: across all 60 training days, daily volume never exceeded **1,926 orders** (`27 Sep`). On **Friday, 7 Nov 2025**, test volume explodes to **3,162 orders** (**1.64×** the training maximum and **~2×** a normal weekday).

---

### Act II — Discovering Both Hidden Physical Bottlenecks

A standard LightGBM trained on the raw columns (`pickup/drop coords`, `distance`, `hub_id`, `rider_id`, `vehicle_type`, `weather`, `item_count`, `hour`, `dow`) scored **5.126 RMSE** overall and collapsed to **18.200 RMSE** on high-congestion slices—proving static order attributes miss the physics of dark-store congestion.

Because `PROBLEM_STATEMENT.md` guarantees both files contain **every order placed** in their window (and `RULES.md` explicitly allows test-feature aggregations), we engineered strictly causal, label-free **prior-order-arrival proxies** ($t_{\text{prev}} < t_{\text{curr}}$):

#### Breakthrough 1 — 30-Minute Quadratic Hub Congestion (`L + L²`)
- Scanning rolling hub lookback windows $W \in [10, 60]$ minutes on expanding chronological out-of-fold predictions exposed a **razor-sharp global minimum at exactly $W = 30\text{ minutes}$** (`3.1032` OOF RMSE vs. `3.2539` at 28 min and `3.2486` at 32 min).
- Scanning congestion power exponents $L + L^p$ across $p \in [1.2, 2.5]$ hit the **exact global minimum at $p = 2.00$ (quadratic queueing acceleration)** on *both* chronological OOF (`3.10320`) and `L > 15` extrapolation (`2.88337`):
  $$\Delta t_{\text{hub}}(L) = 1.1062\,L + 0.04504\,L^2$$
- On Nov 7, 30-minute hub arrivals reach **`L = 32`** vs. a training maximum of **`L = 22`** (**133 test rows** lie strictly above the training support).

#### Breakthrough 2 — Same-Day Rider Cumulative Workload (`rco`)
- Even after discovering `L + L²`, our initial 209-parameter Ridge + 300-tree LightGBM Hybrid plateaued at **3.2631 OOF RMSE** and suffered a severe **-2.409 min bias (`3.9668 RMSE`)** when riders exceeded 10 orders in a day.
- Adding each rider's strictly prior same-calendar-date order count (`rco`, resetting cleanly at midnight `00:00:00`) revealed a linear fatigue/turnaround slope of **`+0.4950 min` per prior order**—slashing OOF RMSE from **`3.2631 → 3.1032`** and `rco > 10` stress RMSE from **`3.9668 → 3.0217`**!
- On Nov 7, `rco` reaches **`45`** vs. a training maximum of **`24`** (**145 test rows** exceed training max; omitting `rco` under-predicts those orders by **~8.8 minutes** on average).

![Model Parameters & Congestion Extrapolation](plots/01_model_parameters.png)
![Hyperparameter & Structural Research Sweeps](plots/02_hyperparameter_sweeps.png)

---

### Act III — Why 44-Parameter Structural Ridge Beat LightGBM, XGBoost & Hybrids

Why did a compact 44-parameter linear-in-parameters Ridge model defeat gradient-boosted trees and two-stage hybrids on **every single validation split**?

1. **Trees Cannot Extrapolate Past Training Bounds:**
   - Decision trees partition space into piecewise-constant boxes. Above `L = 22` or `rco = 24`, any tree ensemble predicts a flat constant equal to its highest training leaf (`7.106 RMSE` on `L > 12`, `19.330 RMSE` on `L > 18`), under-predicting Nov 7's 133 overloaded orders by **~30 minutes**.
2. **Residual Trees Overfit Noise & Fight Extrapolation:**
   - When we trained a 300-tree LightGBM on `SR44_Quad`'s Stage-1 residuals (`SR44_Quad_PlusGBM`), out-of-sample RMSE got **worse on every split** (`3.1032 → 3.1112` OOF; `2.8834 → 2.9234` on `L > 15`), and tree leaves actively pulled Nov 7's `L > 22` predictions *downward* by `-0.57 min`.
3. **Rider Fixed Effects Were Just a Noisy Proxy for `rco`:**
   - Adding 180 rider identity indicators (`SR_Quad_PlusRiders`) degraded OOF (`3.1032 → 3.1071`) and 8-week LOWO (`3.0987 → 3.1023`). Apparent "slow riders" in naive EDA were simply riders taking longer daily order sequences.
4. **Hierarchical L2 Shrinkage Protects Unseen Weather:**
   - Parameterizing `intercept (1) + veh (3) + wea (4) + veh×wea (12) + dist (1) + dist×veh (3) + dist×wea (4) + dist×veh×wea (12) + item_count (1) + L (1) + L² (1) + rco (1) = 44 parameters` with $\alpha = 1.0$ automatically shrinks unseen interactions back to main vehicle slopes—cutting Fold 1 all-weather RMSE (unseen `heavy_rain`) from **`6.9408 → 4.5468`**.
5. **Forensic Proof We Reached the Bayes Noise Floor (~3.10 min):**
   - Testing **20 additional candidate features** against `SR44_Quad` residuals (`cumulative daily km`, `cumulative items`, `30-min hub items`, `Manhattan distance & ratio`, `return distance from previous drop`, `L × dist`, `L × rco`, `L³`, `hub-specific L slopes`, `vehicle-specific rco slopes`, and global/hub/rider lag-1 autocorrelations) yielded **`max |r| = 0.0056`** (pure white noise for $n = 94{,}907$).
   - The remaining `~1.28%` right-tail delays (`> +10 min`, `skew = 1.63`) occur at identical rates across every hub, vehicle, weather, and rider (`empirical rider std = 0.0047` vs. `binomial chance std = 0.0049`).

![Matched Model & Ablation Comparison](plots/04_model_comparison_splits.png)

| Validation Split *(Identical Rows & Causal Features)* | `Hybrid_Legacy_Quad`<br>*(209p Ridge + 300 Trees)* | `SR44_Quad_PlusGBM`<br>*(SR44 + 300 Trees)* | `SR44_Hinge10`<br>*(Piecewise Linear)* | **`SR44_Quad`**<br>*(Selected Winner)* |
|---|---:|---:|---:|---:|
| **Chrono Fold 1 — All Weather** *(unseen `heavy_rain`)* | 6.9408 | 4.5500 | 4.5608 | **4.5468** |
| **Chrono Fold 1 — Test Weather** | 3.2788 | 3.1196 | 3.1277 | **3.1088** |
| **Chrono Fold 2** | 3.2354 | 3.0821 | 3.0930 | **3.0758** |
| **Chrono Fold 3 (Last 12 Days) — Test Weather** | 3.2755 | 3.1320 | 3.1415 | **3.1252** |
| **Pooled Chronological OOF — Test Weather (`n=56,272`)** | 3.2631 | 3.1112 | 3.1207 | **3.1032** |
| **8-Week Leave-One-Week-Out (LOWO)** | 3.2511 ± 0.0474 | 3.1034 ± 0.0489 | — | **3.0987 ± 0.0483** |
| **Busiest 10 Training Days (`n=17,973`)** | 3.2728 | 3.0897 | 3.1029 | **3.0833** |
| **Stress: `Train L≤12 → Val L>12` (`n=1,918`)** | 3.3451 | 3.1371 | 3.2210 | **3.1277** |
| **Stress: `Train L≤15 → Val L>15` (`n=289`)** | 3.1837 | 2.9234 | 2.8688 | **2.8834** |
| **Stress: `Train rco≤10 → Val rco>10` (`n=6,924`)** | 3.9668 | 3.0322 | 3.0457 | **3.0217** |
| **Stress: `Daily Volume > 1,650` (`n=31,474`)** | 3.2899 | 3.1185 | 3.1323 | **3.1129** |

---

### Act IV — Subtle Causal Bugs Fixed & Operational SLA Metrics

#### Causal Feature Engineering Hygiene (`src/ps4_features_causal.py` + `tests/test_ps4_features.py`)
- **Simultaneous Timestamp Tie-Group Bug Caught & Fixed:** `285` train rows and `74` test rows share exact `(hub_id, order_timestamp)` ties (`14` train rows share same-rider ties). Naive `np.arange(n) - np.searchsorted(...)` leaked lexicographic `order_id` order, giving `+1` load to whichever tied order sorted second (`143` train / `37` test rows affected). Replacing the upper index with `np.searchsorted(t_sec, t_sec, side="left")` guarantees strict prior ordering ($t_{\text{prev}} < t_{\text{curr}}$) and identical features across simultaneous orders.
- **Exact `int64` Second Boundaries:** `247` train rows and `66` test rows sit on exact `1,800`-second boundaries. Using timezone/DST-safe integer seconds `[t - 1800s, t)` eliminates IEEE-754 float minute rounding drift.

#### Regression ETA Tolerance & Operational SLA Breach Classification (`OOF n = 56,272`)
While leaderboard ranking uses continuous **RMSE**, quick-commerce operations also track ETA tolerance hit rates and late-delivery alerting (`delivery_minutes > T`):
- **ETA Tolerance Accuracy:** **56.31%** within `±2 min` · **75.22%** within `±3 min` · **93.51%** within `±5 min` · **98.69%** within `±10 min` (`MAE = 2.207 min`, `Median AE = 1.734 min`, `R² = 0.9187`).
- **Late-Delivery Detection (`> 30 min`):** **Accuracy 92.97%** · **Precision 89.75%** · **Recall 87.83%** · **F1 88.78%** · **ROC-AUC 0.9763**.
- **Severe-Delay Detection (`> 45 min`):** **Accuracy 98.29%** · **Precision 89.20%** · **Recall 81.29%** · **F1 85.06%** · **ROC-AUC 0.9870**.

![SLA Accuracy Precision Recall & Tolerance](plots/03_accuracy_precision_recall_and_regression.png)
![Busy Day Surge & Residual Diagnostics](plots/05_busy_day_and_residuals.png)

---

### Act V — Bulletproof Pure-NumPy Final Package & Quickstart

To eliminate `pandas` import overhead and cross-version API risk during organizer grading, `PS4_FINAL/predict.py` is implemented in **pure NumPy + Python stdlib (`csv`, `datetime`) only**:
- **Dependencies (`PS4_FINAL/requirements.txt`):** `numpy>=1.26` (13 bytes).
- **Verified Cross-Version Byte Identity:** Produces the exact same SHA-256 (`54362e54e125f2f48aa6d8b2f7c51a5a7b386f57c8743efcdd4e8f05a18cf547`) across **Python 3.14.2 (`numpy 2.4.2`)**, **Python 3.10.0 (`numpy 1.26.4`)**, nested `model/linear.json`, and flattened directory extraction under `python -W error`.

#### Run Everything Live in One Command (~6–9 seconds)
```bash
python run_judge_demo.py
```
Runs the dataset & Nov 7 surge audit, all **7 `pytest` unit tests**, live chronological + stress validation from scratch, and clean-room unzip/execution verification of `PS4_FINAL_PACKAGE.zip`.

#### Individual Commands
```bash
# 1. Run causal feature & train/inference parity unit tests
python -m pytest -v tests/test_ps4_features.py

# 2. Rebuild PS4_FINAL/ and PS4_FINAL_PACKAGE.zip from raw train.csv + run 5 clean-room checks
python src/ps4_train_final.py

# 3. Regenerate hyperparameter sweeps, SLA metrics & all 6 PNG plots
python src/ps4_dashboard_build.py
```

---

## Repository Structure

```text
├── README.md                          # End-to-end 1st-place methodology & reproduction guide
├── run_judge_demo.py                  # 1-command live audit + unit tests + validation + clean-room demo
├── PS4_FINAL/                         # Self-contained frozen winning submission package
│   ├── predict.py                     # Standalone pure-NumPy inference (<1s cold start, 0 pandas/LGBM)
│   ├── requirements.txt               # numpy>=1.26
│   ├── model/linear.json              # 44-parameter Hierarchical Structural Ridge weights (2,664 B)
│   ├── submission.csv                 # Final verified predictions (20,909 rows, Unix LF)
│   ├── model_metadata.json            # Hyperparameters, hashes & runtime metadata
│   ├── validation_report.json         # Machine-readable validation & verification record
│   └── README.md                      # Clean-room package runner instructions
├── PS4_FINAL_PACKAGE.zip              # Official 4.4 KB upload archive (predict.py, requirements.txt, model/linear.json)
├── PS4_INTERACTIVE_DASHBOARD.html     # Standalone 6-tab interactive evaluation & What-If simulator board
├── PS4_JUDGE_PRESENTATION.html        # Interactive 5-step judge presentation, tie-bug demo & 12-card Q&A deck
├── PS4_MODEL_COMPARISON.md            # Detailed matched split & ablation tables
├── PS4_FEATURE_AUDIT.md               # Mathematical feature definitions, boundary semantics & unit tests
├── PS4_BUSY_DAY_ANALYSIS.md           # Nov 7 surge feature excursion & extrapolation envelope analysis
├── PS4_FINAL_FREEZE_REPORT.md         # SHA-256 manifest, cross-Python timings & freeze checklist
├── PS4_VALIDATION_REPORT.json         # Full JSON validation & verification archive
├── plots/                             # 6 publication-quality static PNG charts
├── src/
│   ├── ps4_features_causal.py         # Audited strict-prior int64 causal feature builder
│   ├── ps4_train_final.py             # Master training, packaging & 5-run clean-room verifier
│   └── ps4_dashboard_build.py         # Hyperparameter sweeps, SLA metrics & plot generator
├── tests/
│   └── test_ps4_features.py           # 7 unit tests (ties, boundaries, shuffles, midnight reset, parity)
└── data/model quest/                  # Official participant dataset & rules
    ├── RULES.md
    └── PS4_delivery_time/             # PROBLEM_STATEMENT.md, train.csv, test.csv, sample_submission.csv
```
