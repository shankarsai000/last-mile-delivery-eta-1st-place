# PS-4 Final Freeze & Verification Report

## Final Status: **FROZEN — READY FOR SUBMISSION**

All phases (A–I) are complete: the baseline Hybrid workspace was preserved with SHA-256 verification, the official participant PS-4 data contract was re-verified, workload feature boundary/tie-group semantics were audited and unit-tested, a matched same-split comparison selected the **44-parameter Hierarchical Structural Ridge (`SR44_Quad`)**, and the clean-room final package passed every size, cold-start runtime, schema, and deterministic reproducibility check.

---

## 1. Selected Submission Artifacts

| Deliverable | Path | Size | SHA-256 |
|---|---|---:|---|
| **Final upload ZIP** | `PS4_FINAL_PACKAGE.zip` | 4,461 bytes (0.0045 MB) | `420ceab845cd591f0edcc6ea628a1f39e3f59c91132bc63e71f15371fe41e25e` |
| **Final submission CSV** | `PS4_FINAL/submission.csv` | 415,640 bytes (20,909 rows, Unix LF) | `54362e54e125f2f48aa6d8b2f7c51a5a7b386f57c8743efcdd4e8f05a18cf547` |
| **Inference script** | `PS4_FINAL/predict.py` | 10,335 bytes (Pure-NumPy, zero pandas) | `f8010bf12d104bb5cdeb45db0c88b2c7055ba6d14100dede0ed7ecf22da227dd` |
| **Model artifact** | `PS4_FINAL/model/linear.json` | 2,664 bytes (0.0027 MB) | `bf546286d9d9ed38e8df716aa52399e52b069c2b6319f8b035c91186283f2f37` |
| **Dependencies** | `PS4_FINAL/requirements.txt` | 13 bytes (`numpy>=1.26` only) | `0cdc049bf10490d41474deb07267eedac793b4bf560f26ca35d3495171412eef` |

**ZIP contents (`PS4_FINAL_PACKAGE.zip`):** Contains strictly the 3 runtime files required by `RULES.md`:
- `predict.py`
- `requirements.txt`
- `model/linear.json`

No training data, no unused candidate models, **no `pandas` or `LightGBM` dependency** (`numpy` + Python stdlib only), and no internet access required.

---

## 2. Clean-Room Verification Results

Tested by extracting `PS4_FINAL_PACKAGE.zip` into an empty directory (`work/clean_final_verify/`), copying only `test.csv`, and executing `python -W error predict.py` five consecutive times:

| Verification Check | Requirement | Measured Result | Status |
|---|---|---|---|
| **Model size** | ≤ 5.0 MB (1.00× multiplier) | **0.0027 MB** (2,664 bytes) | **PASS** |
| **Cold-start runtime (Python 3.14 / np 2.4.2 ONLY)** | ≤ 10.0 s (1.00× multiplier) | `1.16s, 1.13s, 1.05s, 1.16s, 1.15s` (median **1.15s**, max **1.16s**) | **PASS** |
| **Cold-start runtime (Python 3.10 / np 1.26.4 ONLY)** | ≤ 10.0 s (1.00× multiplier) | `1.39s, 1.13s, 0.84s, 0.80s, 0.49s` (median **0.84s**, max **1.39s**) | **PASS** |
| **Cross-OS / Cross-version byte identity** | Identical bytes (Unix LF `\n`, 0 CRLF) | Py 3.14 == Py 3.10 == Previous Pandas == Flat extraction (`SHA-256: 54362e54...18cf547`) | **PASS** |
| **Expected efficiency multiplier** | 1.00 | **1.00** | **PASS** |
| **Row count & schema** | 20,909 rows, `order_id,delivery_minutes` | 20,909 rows, exact columns | **PASS** |
| **ID order alignment** | Exact match to `test.csv` & `sample_submission.csv` | Exact match | **PASS** |
| **NaN / Inf check** | 0 NaN, 0 Inf | 0 NaN, 0 Inf (range `4.9329`–`129.7163`, mean `28.7532`) | **PASS** |
| **Deterministic reproduction** | Byte-identical across runs | 5/5 runs identical (`LF SHA-256: 54362e54...18cf547`) | **PASS** |
| **Train/inference parity** | `max_abs_diff == 0.0` | **0.0** (+ 7/7 pytest unit tests passing) | **PASS** |
| **Warnings as errors (`-W error`)** | 0 warnings | 0 warnings (Python 3.14.2 + NumPy 2.4.2 & Python 3.10.0 + NumPy 1.26.4) | **PASS** |

---

## 3. Baseline Preservation & Workspace Governance

- **Immutable baseline snapshot:** `snapshots/baseline_hybrid_snapshot/` with `SHA256_MANIFEST.json` covering all 26 original workspace files before any edit.
- **Preserved Hybrid candidate verified untouched:** `src/ps4_features.py`, `src/ps4_train.py`, `results/ps4_results.json`, `submission/PS4_delivery_time/*`, `submission/PS4_delivery_time_final_package.zip`, and `submission/PS4_delivery_time_submission.csv` all match their pre-edit SHA-256 hashes identically.
- **Shared helper scripts updated safely (Phase A.6):** PS-1/PS-2/PS-3 references were disabled in `src/build_packages.py`, `src/verify_local.py`, and `src/eda.py` so they work in the PS-4-only workspace (originals preserved in snapshot).
- **Organizer boundary compliance:** Zero organizer-only files exist in the workspace and none were accessed, read, or used.

---

## 4. Remaining Risks & Submission Guidance

1. **Out-of-support extrapolation on Nov 7 (`L = 22 → 32`, `rco = 24 → 45`):** Validation covers `L <= 22` and `rco <= 24`. Across the 226 test rows exceeding at least one training maximum (1.08% of test), quadratic `L²` and linear `rco` extrapolation is well-supported by every in-range stress split (`L>12`: 3.128, `L>15`: 2.883, `rco>10`: 3.022), but hidden true behavior beyond `L = 22` or `rco = 24` cannot be observed without test labels.
2. **Irreducible noise floor (~3.10 min):** Residual analysis confirms ~1.28% random positive-tail incidents (`+15 min` mean) uncorrelated with all observed features, setting a practical RMSE floor near ~3.10 min on normal periods.
3. **Leaderboard discipline:** Do not assume the hidden private leaderboard score is guaranteed. You have at most **5 submissions** and the last submission counts by default—submit `PS4_FINAL/submission.csv` with `PS4_FINAL_PACKAGE.zip` once, and avoid chasing the 30% public leaderboard sample.

---

## 5. Complete Phase I Deliverables Index

1. `PS4_MODEL_COMPARISON.md` — Matched Hybrid vs. Structural Ridge + ablations
2. `PS4_VALIDATION_REPORT.json` — Machine-readable fold, LOWO, stress, and verification metrics
3. `PS4_FEATURE_AUDIT.md` — Causal feature definitions, tie-group/boundary audit, and unit tests
4. `PS4_BUSY_DAY_ANALYSIS.md` — November 7 surge feature-range and prediction diagnostics
5. `PS4_FINAL/` — Complete self-contained inference package + verified `submission.csv`
6. `PS4_FINAL_PACKAGE.zip` — Clean upload ZIP (`predict.py`, `requirements.txt`, `model/linear.json`)
7. `PS4_FINAL_FREEZE_REPORT.md` — This freeze & verification report
