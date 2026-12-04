# PS-4 Busy-Day Analysis: November 7, 2025 Surge Diagnostics

> [!IMPORTANT]
> **Predictions-only diagnostic disclaimer:** No test labels exist in this workspace, and no organizer-only files were inspected or used. Every test-set delivery time reported below is a **model prediction diagnostic**, not an observed error or ground-truth measurement.

---

## 1. Feature-Range Excursion: Train vs. Test (November 7 Surge)

The official PS-4 problem statement specifically highlights accuracy **on unusually busy days**. In `test.csv`, **Friday, 7 Nov 2025** experiences a city-wide demand surge reaching **3,162 orders**—**1.64×** the busiest training day (**1,926 orders** on 27 Sep 2025) and **~2×** a typical weekday (~1,500 orders).

| Operational Metric | Train Max (60 days) | Test Max (12 days) | Out-of-Support Test Rows | Share on Nov 7 |
|---|---:|---:|---:|---:|
| Daily city orders | 1,926 (`2025-09-27`) | **3,162** (`2025-11-07`) | 1 day (3,162 rows) | 100% |
| Hub 30-min prior arrivals (`L`) | 22 | **32** | **133 rows** (`L > 22`, 0.64% of test) | **133 / 133 (100%)** |
| Rider same-day prior orders (`rco`) | 24 | **45** | **145 rows** (`rco > 24`, 0.69% of test) | **145 / 145 (100%)** |
| Hub-hour orders | 30 | **56** | — | Peak on Nov 7 |
| **Both `L > 22` AND `rco > 24`** | 0 | — | **52 rows** | **52 / 52 (100%)** |
| **Either `L > 22` OR `rco > 24`** | 0 | — | **226 rows** (1.08% of test) | **226 / 226 (100%)** |

**November 7 operational profile:**
- **Weather:** 2,358 `cloudy` + 804 `rain` (0 `clear`, 0 `heavy_rain`).
- **Hub distribution:** Broadly city-wide surge across all 12 hubs (`H07`/`H12`: 156 orders up to `H09`: 483, `H11`: 354, `H02`: 332).
- **Peak hours:** Lunch (`12:00–13:59`: 595 orders) and dinner (`19:00–20:59`: 662 orders).
- **Nov 7 `L` quantiles:** p50 = 9, p75 = 14, p90 = 18, p95 = 21.95, p99 = 28, max = **32**.
- **Nov 7 `rco` quantiles:** p50 = 8, p75 = 14, p90 = 20, p95 = 24, p99 = 34, max = **45**.

---

## 2. Day-by-Day Test Predictions (Selected `SR44_Quad` vs. Preserved `Hybrid_Legacy_Quad`)

| Date | Orders | Mean `L` | Max `L` | Mean `rco` | Max `rco` | `SR44_Quad` Mean / p95 / Max (min) | `Hybrid_Legacy` Mean / Max (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2025-10-31 | 1,536 | 4.63 | 15 | 4.52 | 18 | 25.76 / 44.71 / 77.03 | 25.73 / 76.96 |
| 2025-11-01 | 1,965 | 6.04 | 21 | 5.60 | 21 | 29.02 / 49.99 / 90.09 | 28.83 / 90.78 |
| 2025-11-02 | 1,895 | 5.85 | 17 | 5.46 | 22 | 29.31 / 48.13 / 88.86 | 29.25 / 89.24 |
| 2025-11-03 | 1,453 | 4.38 | 14 | 4.11 | 16 | 24.58 / 41.95 / 73.55 | 24.65 / 72.44 |
| 2025-11-04 | 1,517 | 4.44 | 17 | 4.40 | 19 | 24.95 / 42.74 / 77.52 | 24.83 / 76.99 |
| 2025-11-05 | 1,457 | 4.63 | 16 | 4.33 | 18 | 25.82 / 44.64 / 79.64 | 25.92 / 80.38 |
| 2025-11-06 | 1,443 | 4.64 | 17 | 4.21 | 19 | 25.61 / 44.89 / 68.58 | 25.71 / 69.20 |
| **2025-11-07** | **3,162** | **10.24** | **32** | **9.79** | **45** | **40.56 / 77.33 / 129.72** | **38.52 / 118.33** |
| 2025-11-08 | 1,737 | 5.56 | 19 | 5.04 | 20 | 27.20 / 46.58 / 87.11 | 27.07 / 86.42 |
| 2025-11-09 | 1,720 | 5.47 | 22 | 5.10 | 20 | 27.52 / 49.42 / 94.16 | 27.70 / 92.86 |
| 2025-11-10 | 1,509 | 4.65 | 16 | 4.36 | 19 | 25.62 / 44.28 / 78.53 | 25.66 / 78.73 |
| 2025-11-11 | 1,515 | 4.75 | 16 | 4.45 | 19 | 26.03 / 45.31 / 70.86 | 26.08 / 70.20 |

On the 11 normal days (`n = 17,747`), `SR44_Quad` and `Hybrid_Legacy_Quad` agree closely in aggregate (`mean 26.649` vs. `26.644 min`), while `SR44_Quad` delivers ~0.16 min lower RMSE on matched chronological folds.

---

## 3. Out-of-Support Extrapolation Diagnostics Across Candidate Models (Predictions Only)

| Test Slice (`n`) | `SR44_Quad`<br>*(Selected)* | `SR44_QuadC1Cap18`<br>*(Linear tangent >18)* | `SR44_Hinge10`<br>*(Piecewise linear)* | `SR44_Linear`<br>*(Linear `L`)* | `Hybrid_Legacy_Quad`<br>*(No `rco` + GBM)* |
|---|---:|---:|---:|---:|---:|
| **All test (`20,909`)** — mean / max | 28.75 / 129.72 | 28.73 / 125.24 | 28.71 / 122.66 | 28.44 / 108.41 | 28.44 / 118.33 |
| **Nov 7 all (`3,162`)** — mean / p95 / max | 40.56 / 77.33 / 129.72 | 40.43 / 76.25 / 125.24 | 40.29 / 75.29 / 122.66 | 38.66 / 67.16 / 108.41 | 38.52 / 72.78 / 118.33 |
| **`L > 22` (`133`)** — mean / p95 / max | **87.18** / 107.15 / 129.72 | 84.14 / 102.54 / 125.24 | 82.13 / 100.17 / 122.66 | 69.69 / 85.33 / 108.41 | 82.55 / 101.91 / 118.33 |
| **`rco > 24` (`145`)** — mean / p95 / max | **69.89** / 106.12 / 129.72 | 68.77 / 101.79 / 125.24 | 67.85 / 99.55 / 122.66 | 61.15 / 85.02 / 108.41 | **61.10** / 98.61 / 118.33 |
| **Both `L > 22` & `rco > 24` (`52`)** — mean / max | **92.29** / 129.72 | 89.33 / 125.24 | 87.33 / 122.66 | 74.93 / 108.41 | 84.27 / 118.33 |

### Behavioral Interpretation (Why Models Diverge on Nov 7)
1. **The `rco` gap (+8.8 min on `rco > 24`):** Because `Hybrid_Legacy_Quad` omits `rco`, its predictions on high-sequence riders (`rco` reaching 45) lag `SR44_Quad` by **8.79 min** on average (`61.10` vs. `69.89`). On the matched training stress test (`rco <= 10 → rco > 10`), omitting `rco` produced `-2.41 min` bias and `3.967` RMSE vs. `SR44_Quad`'s `+0.09 min` bias and `3.022` RMSE.
2. **The `L > 22` quadratic vs. piecewise-linear envelope (~3.0–5.0 min on 133 rows):** Between `SR44_Quad` (`87.18` mean) and `SR44_QuadC1Cap18` (`84.14`) / `SR44_Hinge10` (`82.13`), the difference is **3.0–5.0 min** on 0.64% of test rows. Because validation across `L = 0..22` (including `L <= 12 → L > 12`) confirms convex quadratic growth with no saturation (`+0.21 min` mean residual on `L = 13..18` when trained on `L <= 12`), pure quadratic `SR44_Quad` is the most evidence-backed extrapolation, with residual uncertainty transparently bounded by the `Quad`–`QuadC1Cap18` spread above `L = 22`.
3. **Residual GBM interference:** When a residual LightGBM was added on top of `SR_Quad_PlusRiders`, its out-of-support tree leaves pulled predictions down by `-0.57 min` mean (up to `-1.47 min`) on `L > 22` and `-0.42 min` on `rco > 24`, while hurting every validation split. Eliminating LightGBM removes this extrapolation interference completely.
