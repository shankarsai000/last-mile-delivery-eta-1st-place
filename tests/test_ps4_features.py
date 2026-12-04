"""Unit tests for PS-4 causal workload features (Phase E audit)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ps4_features_causal import build_causal_features, equirectangular_km, haversine_km


def _make_df(rows):
    base = {
        "hub_id": "H01",
        "pickup_lat": 14.45,
        "pickup_lon": 78.82,
        "drop_lat": 14.47,
        "drop_lon": 78.84,
        "rider_id": "R001",
        "vehicle_type": "scooter",
        "weather": "clear",
        "item_count": 3,
    }
    full = []
    for r in rows:
        item = dict(base)
        item.update(r)
        full.append(item)
    return pd.DataFrame(full)


def test_unsorted_permutation_invariance():
    df = _make_df([
        {"order_id": "O1", "order_timestamp": "2025-09-01 10:00:00", "rider_id": "R001"},
        {"order_id": "O2", "order_timestamp": "2025-09-01 10:10:00", "rider_id": "R001"},
        {"order_id": "O3", "order_timestamp": "2025-09-01 10:25:00", "rider_id": "R002"},
        {"order_id": "O4", "order_timestamp": "2025-09-01 10:40:00", "rider_id": "R001"},
    ])
    df_shuf = df.iloc[[3, 1, 0, 2]].reset_index(drop=True)

    f1 = build_causal_features(df).set_index("order_id")
    f2 = build_causal_features(df_shuf).set_index("order_id").loc[f1.index]

    for col in ["hub_load_30m", "hub_load_60m", "city_load_30m", "rider_load_60m", "rider_gap", "rider_cum_orders"]:
        np.testing.assert_allclose(f1[col].to_numpy(), f2[col].to_numpy())

    # Verify orig accurately maps back to shuffled input order
    restored = build_causal_features(df_shuf).sort_values("orig").reset_index(drop=True)
    assert list(restored["order_id"]) == list(df_shuf["order_id"])


def test_simultaneous_timestamp_tie_group_hub_and_rider():
    # Three orders at the exact same timestamp at H01, two with same rider R001
    df = _make_df([
        {"order_id": "O0", "order_timestamp": "2025-09-01 10:00:00", "rider_id": "R001"},
        {"order_id": "O_Z", "order_timestamp": "2025-09-01 10:15:00", "rider_id": "R001"},
        {"order_id": "O_A", "order_timestamp": "2025-09-01 10:15:00", "rider_id": "R001"},
        {"order_id": "O_M", "order_timestamp": "2025-09-01 10:15:00", "rider_id": "R002"},
        {"order_id": "O_AFTER", "order_timestamp": "2025-09-01 10:20:00", "rider_id": "R001"},
    ])
    f = build_causal_features(df).set_index("order_id")

    # All three simultaneous 10:15 orders must see hub_load_30m == 1 (only O0 is strictly prior)
    assert f.loc["O_A", "hub_load_30m"] == 1
    assert f.loc["O_M", "hub_load_30m"] == 1
    assert f.loc["O_Z", "hub_load_30m"] == 1

    # Simultaneous same-rider orders must get equal rco == 1 and equal rider_gap == 15.0 min
    assert f.loc["O_A", "rider_cum_orders"] == 1
    assert f.loc["O_Z", "rider_cum_orders"] == 1
    assert f.loc["O_A", "rider_gap"] == 15.0
    assert f.loc["O_Z", "rider_gap"] == 15.0

    # Subsequent order at 10:20 sees all 4 strictly prior hub orders and all 3 prior R001 orders
    assert f.loc["O_AFTER", "hub_load_30m"] == 4
    assert f.loc["O_AFTER", "rider_cum_orders"] == 3
    assert f.loc["O_AFTER", "rider_gap"] == 5.0


def test_exact_30_minute_window_boundary():
    df = _make_df([
        {"order_id": "O0", "order_timestamp": "2025-09-01 10:00:00"},
        {"order_id": "O_IN", "order_timestamp": "2025-09-01 10:29:59"},
        {"order_id": "O_EXACT", "order_timestamp": "2025-09-01 10:30:00"},
        {"order_id": "O_OUT", "order_timestamp": "2025-09-01 10:30:01"},
    ])
    f_closed = build_causal_features(df, left_closed=True).set_index("order_id")
    # [t - 1800, t): O0 included at 10:29:59 and 10:30:00, excluded at 10:30:01
    assert f_closed.loc["O0", "hub_load_30m"] == 0
    assert f_closed.loc["O_IN", "hub_load_30m"] == 1
    assert f_closed.loc["O_EXACT", "hub_load_30m"] == 2  # O0 and O_IN
    assert f_closed.loc["O_OUT", "hub_load_30m"] == 2    # O_IN and O_EXACT (O0 dropped)

    f_open = build_causal_features(df, left_closed=False).set_index("order_id")
    # (t - 1800, t): O0 excluded at exact 10:30:00
    assert f_open.loc["O_EXACT", "hub_load_30m"] == 1    # only O_IN


def test_rider_daily_count_resets_at_midnight():
    df = _make_df([
        {"order_id": "D1_1", "order_timestamp": "2025-09-01 23:40:00", "rider_id": "R001"},
        {"order_id": "D1_2", "order_timestamp": "2025-09-01 23:55:00", "rider_id": "R001"},
        {"order_id": "D2_1", "order_timestamp": "2025-09-02 00:05:00", "rider_id": "R001"},
        {"order_id": "D2_2", "order_timestamp": "2025-09-02 00:20:00", "rider_id": "R001"},
    ])
    f = build_causal_features(df).set_index("order_id")
    assert f.loc["D1_1", "rider_cum_orders"] == 0
    assert f.loc["D1_2", "rider_cum_orders"] == 1
    assert f.loc["D2_1", "rider_cum_orders"] == 0  # reset on new calendar date
    assert f.loc["D2_2", "rider_cum_orders"] == 1
    # Hub 30-min load still tracks across midnight (both D1_1 and D1_2 are within 30 min of 00:05)
    assert f.loc["D2_1", "hub_load_30m"] == 2


def test_hub_isolation_and_causality():
    df_past = _make_df([
        {"order_id": "A1", "hub_id": "H01", "order_timestamp": "2025-09-01 12:00:00", "rider_id": "R001"},
        {"order_id": "B1", "hub_id": "H02", "order_timestamp": "2025-09-01 12:05:00", "rider_id": "R002"},
        {"order_id": "A2", "hub_id": "H01", "order_timestamp": "2025-09-01 12:10:00", "rider_id": "R001"},
    ])
    df_with_future = pd.concat([
        df_past,
        _make_df([
            {"order_id": "A3", "hub_id": "H01", "order_timestamp": "2025-09-01 12:15:00", "rider_id": "R001"},
            {"order_id": "A4", "hub_id": "H01", "order_timestamp": "2025-09-01 12:20:00", "rider_id": "R001"},
        ]),
    ], ignore_index=True)

    fp = build_causal_features(df_past).set_index("order_id")
    ff = build_causal_features(df_with_future).set_index("order_id").loc[fp.index]

    # Hub isolation: A2 only sees A1 at H01, not B1 at H02; city_load_30m sees both
    assert fp.loc["A2", "hub_load_30m"] == 1
    assert fp.loc["A2", "city_load_30m"] == 2

    # Strict causality: adding future orders changes zero past features
    for col in ["hub_load_30m", "hub_load_60m", "city_load_30m", "rider_load_60m", "rider_gap", "rider_cum_orders"]:
        np.testing.assert_allclose(fp[col].to_numpy(), ff[col].to_numpy())


def test_distance_metrics_agreement():
    d_eq = equirectangular_km(14.45, 78.82, 14.48, 78.85)
    d_hv = haversine_km(14.45, 78.82, 14.48, 78.85)
    assert abs(d_eq - d_hv) < 0.02
    assert haversine_km(14.45, 78.82, 14.45, 78.82) == 0.0


def test_training_inference_feature_parity():
    import importlib.util

    pred_path = ROOT / "PS4_FINAL" / "predict.py"
    if not pred_path.exists():
        return
    spec = importlib.util.spec_from_file_location("ps4_final_predict", pred_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Sample synthetic data with ties, unsorted timestamps, multiple hubs & riders, date rollover
    df = _make_df([
        {"order_id": "O4", "hub_id": "H02", "order_timestamp": "2025-11-07 23:55:00", "rider_id": "R002", "drop_lat": 14.49},
        {"order_id": "O1", "hub_id": "H01", "order_timestamp": "2025-11-07 18:00:00", "rider_id": "R001", "drop_lat": 14.46},
        {"order_id": "O2b", "hub_id": "H01", "order_timestamp": "2025-11-07 18:10:00", "rider_id": "R001", "drop_lat": 14.47},
        {"order_id": "O2a", "hub_id": "H01", "order_timestamp": "2025-11-07 18:10:00", "rider_id": "R001", "drop_lat": 14.48},
        {"order_id": "O3", "hub_id": "H01", "order_timestamp": "2025-11-07 18:40:00", "rider_id": "R001", "drop_lat": 14.50},
        {"order_id": "O5", "hub_id": "H02", "order_timestamp": "2025-11-08 00:05:00", "rider_id": "R002", "drop_lat": 14.46},
    ])
    f_train = build_causal_features(df, left_closed=True)
    f_infer = mod.build_features(df)

    assert list(f_train["order_id"]) == list(f_infer["order_id"])
    for col in ["orig", "dist_haversine", "hub_load_30m", "rider_cum_orders"]:
        np.testing.assert_allclose(f_train[col].to_numpy(), f_infer[col].to_numpy(), rtol=0.0, atol=0.0)

