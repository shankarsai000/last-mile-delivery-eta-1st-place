# PS-4 Workload Feature Audit & Unit Test Report

**Shared causal module:** `src/ps4_features_causal.py`  
**Standalone inference implementation:** `PS4_FINAL/predict.py`  
**Automated test suite:** `tests/test_ps4_features.py` (7/7 passing)

---

## 1. Precise Operational Terminology

Both primary operational features are **label-free prior-order-arrival proxies**, computed strictly from the order arrival timestamps (`order_timestamp`) within each complete dataset (`train.csv` or `test.csv`). They do **not** observe live kitchen queue sizes, rider dispatch states, or completed delivery timestamps, and no target column (`delivery_minutes`) ever enters feature construction.

| Feature | Exact Mathematical Definition | Reset / Grouping | Notes |
|---|---|---|---|
| `hub_load_30m` (`L`) | $\left|\{j : \text{hub}_j = \text{hub}_i \land t_i - 1800\text{s} \le t_j < t_i\}\right|$ | Per `hub_id` | Strict-prior, closed-left `[t - 1800s, t)` |
| `rider_cum_orders` (`rco`) | $\left|\{j : \text{rider}_j = \text{rider}_i \land \text{date}_j = \text{date}_i \land t_j < t_i\}\right|$ | Per `(rider_id, cal_date)` | Strict-prior; resets at calendar midnight `00:00:00` |
| `dist_haversine` | Great-circle Haversine distance (`R = 6371.0 km`) | Row-level | Parameter-free; agrees within `<0.02 km` with lat-14.45° equirectangular |

---

## 2. Causal & Boundary Audit Findings

### 2.1 Unsorted CSV Order
- Both `train.csv` (`train_presorted_ts = False`) and `test.csv` (`test_presorted_ts = False`) are **not** chronologically sorted on disk.
- `build_causal_features()` / `PS4_FINAL/predict.py::build_features()` records original positions in `orig = np.arange(len(df))`, sorts stably by `["order_timestamp", "order_id"]` using `kind="mergesort"`, computes causal counts, and restores exact original row order via `sort_values("orig", kind="mergesort")` before writing `submission.csv`.

### 2.2 Timestamp Tie-Group Bug Found in Legacy Hybrid (`src/ps4_features.py`)
- The legacy helper `_count_prev(t, w)` used `np.arange(len(t)) - np.searchsorted(t, t - w, "left")`.
- When two orders shared the **exact same timestamp** ($t_k = t_{k+1}$), the second row arbitrarily counted the first row purely due to lexicographic `order_id` sorting.
- **Official data impact:**
  - `train.csv`: **285 rows** participate in exact same-hub timestamp ties (**143 rows** received an arbitrary +1 count under legacy logic); **14 rows** participate in exact same-rider timestamp ties (**7 rows** affected for `rco`).
  - `test.csv`: **74 rows** participate in exact same-hub timestamp ties (**37 rows** received an arbitrary +1 count under legacy logic); **0 rows** have same-rider timestamp ties.
- **Fix applied:** Replaced `np.arange(len(t))` with `np.searchsorted(t_sec, t_sec, side="left")`, enforcing strict prior inequality $t_{\text{prev}} < t_{\text{curr}}$. Every order in a simultaneous timestamp tie group now receives identical `hub_load_30m` and `rider_cum_orders` values independent of `order_id`.

### 2.3 Exact Integer-Second Arithmetic & Interval Boundary Sensitivity
- Legacy code converted timestamps to floating-point minutes (`/ 60.0`), risking IEEE-754 rounding drift at exact 30.0-minute boundaries.
- The audited implementation converts timestamps to exact `int64` seconds since `2025-09-01 00:00:00` (`window_sec = 1800`).
- **Exact 1800-second boundary occurrences:** **247 rows** in `train.csv` and **66 rows** in `test.csv` have a prior same-hub order at exactly $\Delta t = 1800\text{s}$.
- **Matched validation sensitivity (`SR44_Quad`):**
  - Closed-left `[t - 1800s, t)` (selected): Pooled OOF (test weather) = **3.10320**, `L>12` = **3.1277**, `L>15` = **2.8834**.
  - Open-left `(t - 1800s, t)`: Pooled OOF (test weather) = **3.10445** (+0.00125 worse), `L>12` = **3.1438** (+0.0161 worse), `L>15` = **2.8806**.
  - Legacy tie-dependent `L`: Pooled OOF (test weather) = **3.10310**, `L>12` = **3.1259**, `L>15` = **2.8835** (negligible difference, but fails tie-group invariance).
- Closed-left strict-prior `[t - 1800s, t)` is cleanly validated and used identically across training, validation, and inference.

### 2.4 Calendar-Date Reset for `rider_cum_orders`
- `cal_date = order_timestamp.dt.strftime("%Y-%m-%d")` groups rider counts strictly per calendar day.
- Official train and test order hours span `06:00` through `23:59` (zero overnight 00:00–05:59 orders), and unit tests verify midnight rollover (`23:55` → `00:05`) resets `rco` to `0` while `hub_load_30m` continues across midnight when within 1800 s.

---

## 3. Automated Unit Test Verification (`tests/test_ps4_features.py`)

Command executed: `python -m pytest -v "D:\Model quest\Model quest\tests\test_ps4_features.py"` — **7 passed in 3.60 s**:

| Test Case | Property Verified | Status |
|---|---|---|
| `test_unsorted_permutation_invariance` | Shuffled row input produces identical feature vectors by `order_id` and restores exact original row order via `orig` | **PASS** |
| `test_simultaneous_timestamp_tie_group_hub_and_rider` | Equal timestamps at same hub/rider receive identical `hub_load_30m`, `rider_cum_orders`, and `rider_gap` regardless of `order_id` | **PASS** |
| `test_exact_30_minute_window_boundary` | Exact $\Delta t \in \{1799\text{s}, 1800\text{s}, 1801\text{s}\}$ matches `[t - 1800s, t)` and `(t - 1800s, t)` definitions | **PASS** |
| `test_rider_daily_count_resets_at_midnight` | `rider_cum_orders` resets to `0` at calendar date rollover while `hub_load_30m` respects rolling 1800 s window | **PASS** |
| `test_hub_isolation_and_causality` | Different hubs never cross-contaminate `hub_load_30m`; appending future orders changes zero past features | **PASS** |
| `test_distance_metrics_agreement` | Haversine and lat-14.45° equirectangular agree within `<0.02 km`; zero distance for identical points | **PASS** |
| `test_training_inference_feature_parity` | `PS4_FINAL/predict.py::build_features` matches `src/ps4_features_causal.py::build_causal_features` to `atol=0.0, rtol=0.0` | **PASS** |
