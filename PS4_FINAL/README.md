# PS-4 Final Submission Package (`PS4_FINAL`)

## Selected Model
**44-parameter Hierarchical Structural Ridge** (`alpha = 1.0`, unpenalized intercept), selected after matched same-split comparison against the preserved two-stage Hybrid (Ridge + LightGBM) and ablations.

### Features (Label-Free, Strictly Causal, Tie-Safe)
- Great-circle Haversine distance (`dist_haversine`, km) with full `vehicle × weather` hierarchical main effects and interactions
- `item_count`
- `hub_load_30m` (`L`, `L²`): count of strictly prior orders at the same hub in `[t - 1800s, t)` (prior-order-arrival proxy)
- `rider_cum_orders` (`rco`): count of strictly prior orders for the same rider on the same calendar date (prior-order-arrival proxy)

## How to Run (Clean-Room Interface)
Place `test.csv` in the same folder as `predict.py` (alongside `model/linear.json`) and run:
```bash
pip install -r requirements.txt
python predict.py
```
This writes `submission.csv` with exact columns `order_id,delivery_minutes` in the exact input row order.

## Verification Snapshot
- **Model size:** 2,664 bytes (0.0027 MB <= 5 MB limit)
- **Package ZIP size:** 4,461 bytes (0.0045 MB)
- **Cold-start runtime (5 runs, `-W error`):** [1.1617, 1.1277, 1.0525, 1.1636, 1.1485] s (max 1.164 s <= 10 s limit)
- **Expected efficiency multiplier:** 1.00
- **Determinism & parity:** 5/5 runs identical (`max_abs_diff = 0.0`), `submission.csv` LF SHA-256 `54362e54e125f2f48aa6d8b2f7c51a5a7b386f57c8743efcdd4e8f05a18cf547`
