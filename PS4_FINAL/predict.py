"""ModelQuest PS-4 (Last-Mile Delivery Time) — Standalone Pure-NumPy Inference.

Reads test.csv from the same directory, loads model/linear.json (or linear.json fallback),
and writes submission.csv with exact columns (order_id, delivery_minutes) in the exact
input row order using Unix LF line endings.

Dependencies: numpy only (zero pandas / LightGBM overhead for sub-second cold start).
Model: 44-parameter Hierarchical Structural Ridge (alpha = 1.0)
Features: Haversine distance with vehicle x weather hierarchy, item_count,
          strict-prior [t - 1800s, t) hub arrival count (L, L^2), and
          strict-prior same-calendar-date rider cumulative arrival count (rco).

Run: python predict.py
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
import os

import numpy as np

VEH = ["motorbike", "scooter", "bicycle"]
WEA = ["clear", "cloudy", "rain", "heavy_rain"]
T0 = datetime(2025, 9, 1, 0, 0, 0)
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Great-circle Haversine distance in kilometers."""
    lat1_r = np.radians(lat1)
    lat2_r = np.radians(lat2)
    dlat = lat2_r - lat1_r
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def count_strict_prior_window(t_sec: np.ndarray, window_sec: int) -> np.ndarray:
    """Count strictly prior events in [t - window_sec, t); tie groups receive identical counts."""
    upper = np.searchsorted(t_sec, t_sec, side="left")
    lower = np.searchsorted(t_sec, t_sec - window_sec, side="left")
    return (upper - lower).astype(np.int64)


def build_features_from_columns(
    order_ids: list[str],
    timestamps: list[str],
    hub_ids: list[str],
    pickup_lat: np.ndarray,
    pickup_lon: np.ndarray,
    drop_lat: np.ndarray,
    drop_lon: np.ndarray,
    rider_ids: list[str],
    vehicle_types: list[str],
    weathers: list[str],
    item_counts: np.ndarray,
) -> dict[str, np.ndarray | list[str]]:
    """Build strictly causal, deterministic prior-arrival features while preserving input order in `orig`."""
    n = len(order_ids)
    t_raw = [0] * n
    dates_raw = [""] * n
    for i, ts_str in enumerate(timestamps):
        dt = datetime.fromisoformat(str(ts_str))
        t_raw[i] = int(round((dt - T0).total_seconds()))
        dates_raw[i] = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"

    # Stable deterministic sort by (timestamp_sec, order_id)
    order = sorted(range(n), key=lambda i: (t_raw[i], order_ids[i]))
    orig = np.asarray(order, dtype=np.int64)

    t_sec = np.asarray([t_raw[i] for i in order], dtype=np.int64)
    s_order_ids = [order_ids[i] for i in order]
    s_hubs = [hub_ids[i] for i in order]
    s_riders = [rider_ids[i] for i in order]
    s_dates = [dates_raw[i] for i in order]
    s_veh = np.asarray([vehicle_types[i] for i in order], dtype=object)
    s_wea = np.asarray([weathers[i] for i in order], dtype=object)
    s_items = item_counts[orig].astype(np.float64)

    dist_hv = haversine_km(
        pickup_lat[orig].astype(np.float64),
        pickup_lon[orig].astype(np.float64),
        drop_lat[orig].astype(np.float64),
        drop_lon[orig].astype(np.float64),
    )

    # Strict-prior [t - 1800s, t) hub order-arrival proxy (equal across exact timestamp ties)
    hub_groups: dict[str, list[int]] = {}
    for pos, h in enumerate(s_hubs):
        hub_groups.setdefault(h, []).append(pos)
    hub_load_30m = np.zeros(n, dtype=np.int64)
    for idxs in hub_groups.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        hub_load_30m[idx_arr] = count_strict_prior_window(t_sec[idx_arr], 1800)

    # Strict-prior same-calendar-date rider order-arrival proxy (resets daily, tie-safe)
    rider_day_groups: dict[tuple[str, str], list[int]] = {}
    for pos in range(n):
        key = (s_riders[pos], s_dates[pos])
        rider_day_groups.setdefault(key, []).append(pos)
    rider_cum_orders = np.zeros(n, dtype=np.int64)
    for idxs in rider_day_groups.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        tt = t_sec[idx_arr]
        rider_cum_orders[idx_arr] = np.searchsorted(tt, tt, side="left")

    return {
        "orig": orig,
        "order_id": s_order_ids,
        "vehicle_type": s_veh,
        "weather": s_wea,
        "item_count": s_items,
        "dist_haversine": dist_hv,
        "hub_load_30m": hub_load_30m,
        "rider_cum_orders": rider_cum_orders,
    }


def build_features(df):
    """DataFrame-compatible wrapper used by automated parity tests (zero pandas import in module)."""
    res = build_features_from_columns(
        order_ids=df["order_id"].astype(str).tolist(),
        timestamps=df["order_timestamp"].astype(str).tolist(),
        hub_ids=df["hub_id"].astype(str).tolist(),
        pickup_lat=df["pickup_lat"].to_numpy(dtype=np.float64),
        pickup_lon=df["pickup_lon"].to_numpy(dtype=np.float64),
        drop_lat=df["drop_lat"].to_numpy(dtype=np.float64),
        drop_lon=df["drop_lon"].to_numpy(dtype=np.float64),
        rider_ids=df["rider_id"].astype(str).tolist(),
        vehicle_types=df["vehicle_type"].astype(str).tolist(),
        weathers=df["weather"].astype(str).tolist(),
        item_counts=df["item_count"].to_numpy(dtype=np.float64),
    )
    return type(df)(res)


def build_design_matrix(d: dict[str, np.ndarray | list[str]]) -> tuple[np.ndarray, list[str]]:
    """Construct the 44-parameter Hierarchical Structural Ridge design matrix."""
    dist = d["dist_haversine"]
    n = len(dist)
    veh = d["vehicle_type"]
    wea = d["weather"]

    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    names: list[str] = ["intercept"]

    v_masks = {v: (veh == v).astype(np.float64) for v in VEH}
    for v in VEH:
        cols.append(v_masks[v])
        names.append(f"veh|{v}")

    w_masks = {w: (wea == w).astype(np.float64) for w in WEA}
    for w in WEA:
        cols.append(w_masks[w])
        names.append(f"wea|{w}")

    vw_masks = {}
    for v in VEH:
        for w in WEA:
            m = v_masks[v] * w_masks[w]
            vw_masks[(v, w)] = m
            cols.append(m)
            names.append(f"vw|{v}|{w}")

    cols.append(dist)
    names.append("dist")

    for v in VEH:
        cols.append(dist * v_masks[v])
        names.append(f"dist_veh|{v}")

    for w in WEA:
        cols.append(dist * w_masks[w])
        names.append(f"dist_wea|{w}")

    for v in VEH:
        for w in WEA:
            cols.append(dist * vw_masks[(v, w)])
            names.append(f"dist_vw|{v}|{w}")

    cols.append(d["item_count"])
    names.append("item_count")

    L = d["hub_load_30m"].astype(np.float64)
    cols.append(L)
    names.append("L")
    cols.append(L ** 2)
    names.append("L2")

    cols.append(d["rider_cum_orders"].astype(np.float64))
    names.append("rco")

    return np.column_stack(cols), names


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    test_path = os.path.join(here, "test.csv")
    model_path = os.path.join(here, "model", "linear.json")
    if not os.path.exists(model_path):
        model_path = os.path.join(here, "linear.json")

    with open(model_path, "r", encoding="utf-8") as f:
        artifact = json.load(f)

    order_ids: list[str] = []
    timestamps: list[str] = []
    hub_ids: list[str] = []
    plat: list[float] = []
    plon: list[float] = []
    dlat: list[float] = []
    dlon: list[float] = []
    rider_ids: list[str] = []
    vehicles: list[str] = []
    weathers: list[str] = []
    items: list[float] = []

    with open(test_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = {name: i for i, name in enumerate(header)}
        i_oid = col["order_id"]
        i_ts = col["order_timestamp"]
        i_hub = col["hub_id"]
        i_plat = col["pickup_lat"]
        i_plon = col["pickup_lon"]
        i_dlat = col["drop_lat"]
        i_dlon = col["drop_lon"]
        i_rid = col["rider_id"]
        i_veh = col["vehicle_type"]
        i_wea = col["weather"]
        i_itm = col["item_count"]

        for row in reader:
            order_ids.append(row[i_oid])
            timestamps.append(row[i_ts])
            hub_ids.append(row[i_hub])
            plat.append(float(row[i_plat]))
            plon.append(float(row[i_plon]))
            dlat.append(float(row[i_dlat]))
            dlon.append(float(row[i_dlon]))
            rider_ids.append(row[i_rid])
            vehicles.append(row[i_veh])
            weathers.append(row[i_wea])
            items.append(float(row[i_itm]))

    d = build_features_from_columns(
        order_ids=order_ids,
        timestamps=timestamps,
        hub_ids=hub_ids,
        pickup_lat=np.asarray(plat, dtype=np.float64),
        pickup_lon=np.asarray(plon, dtype=np.float64),
        drop_lat=np.asarray(dlat, dtype=np.float64),
        drop_lon=np.asarray(dlon, dtype=np.float64),
        rider_ids=rider_ids,
        vehicle_types=vehicles,
        weathers=weathers,
        item_counts=np.asarray(items, dtype=np.float64),
    )

    X, names = build_design_matrix(d)
    if names != artifact["names"]:
        raise ValueError("Design matrix columns do not match saved model artifact.")

    beta = np.asarray(artifact["beta"], dtype=np.float64)
    preds = X @ beta

    if not np.all(np.isfinite(preds)):
        raise ValueError("Non-finite predictions encountered.")

    n = len(order_ids)
    preds_orig = np.empty(n, dtype=np.float64)
    preds_orig[d["orig"]] = np.round(preds, 4)

    out_path = os.path.join(here, "submission.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        f.write("order_id,delivery_minutes\n")
        for i in range(n):
            f.write(f"{order_ids[i]},{float(preds_orig[i])!r}\n")

    print(f"wrote submission.csv: {n} rows")


if __name__ == "__main__":
    main()
