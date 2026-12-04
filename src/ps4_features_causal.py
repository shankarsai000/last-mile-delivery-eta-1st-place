"""PS-4 audited causal workload & spatial feature module.

Design principles (Phase E audit):
1. Deterministic sort by (order_timestamp, order_id) using mergesort, preserving original row index.
2. Exact integer-second timestamp arithmetic to avoid float rounding jitter at window boundaries.
3. Strict prior-arrival semantics: t_prev < t_curr (side='left' on current timestamp), so simultaneous
   orders sharing an exact timestamp receive identical prior-count features regardless of order_id.
4. Explicit interval semantics: default closed-left / open-right [t - W, t), i.e.,
   t - W <= t_prev < t (configurable to open-left (t - W, t) for sensitivity audits).
5. Rider cumulative daily prior-order count (rider_cum_orders / rco) resets at calendar date boundary
   and uses strict prior timestamp ordering within (rider_id, calendar_date).
6. Strictly label-free and causal: no target column and no future timestamps enter any feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VEH = ["motorbike", "scooter", "bicycle"]
WEA = ["clear", "cloudy", "rain", "heavy_rain"]
HUBS = [f"H{i:02d}" for i in range(1, 13)]
T0 = pd.Timestamp("2025-09-01")
EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle Haversine distance in kilometers."""
    lat1_r = np.radians(lat1)
    lat2_r = np.radians(lat2)
    dlat = lat2_r - lat1_r
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def equirectangular_km(lat1, lon1, lat2, lon2, ref_lat_deg: float = 14.45) -> np.ndarray:
    """Local equirectangular/Euclidean distance in kilometers at reference latitude."""
    dy = (lat2 - lat1) * 110.57
    dx = (lon2 - lon1) * 111.32 * np.cos(np.radians(ref_lat_deg))
    return np.hypot(dy, dx)


def count_strict_prior_window(t_sec: np.ndarray, window_sec: int, left_closed: bool = True) -> np.ndarray:
    """Count prior events in [t - window_sec, t) (if left_closed) or (t - window_sec, t).

    Assumes t_sec is non-decreasing int64 seconds.
    All rows sharing the exact same timestamp receive identical counts.
    """
    upper = np.searchsorted(t_sec, t_sec, side="left")
    side = "left" if left_closed else "right"
    lower = np.searchsorted(t_sec, t_sec - window_sec, side=side)
    return (upper - lower).astype(np.int64)


def _group_prior_window(d: pd.DataFrame, key: str, t_sec: np.ndarray, window_sec: int, left_closed: bool = True) -> np.ndarray:
    out = np.zeros(len(d), dtype=np.int64)
    for _, idx in d.groupby(key, sort=False).indices.items():
        out[idx] = count_strict_prior_window(t_sec[idx], window_sec, left_closed=left_closed)
    return out


def _rider_strict_prior_gap_min(d: pd.DataFrame, t_sec: np.ndarray, fill_min: float = 600.0) -> np.ndarray:
    """Minutes since the same rider's strictly prior order timestamp (t_prev < t_curr)."""
    out = np.full(len(d), fill_min, dtype=np.float64)
    for _, idx in d.groupby("rider_id", sort=False).indices.items():
        tt = t_sec[idx]
        prior_pos = np.searchsorted(tt, tt, side="left") - 1
        has_prior = prior_pos >= 0
        if np.any(has_prior):
            gaps = (tt[has_prior] - tt[prior_pos[has_prior]]) / 60.0
            out[idx[has_prior]] = np.minimum(gaps, fill_min)
    return out


def _rider_daily_cum_prior(d: pd.DataFrame, t_sec: np.ndarray) -> np.ndarray:
    """Count strictly prior orders for the same rider on the same calendar date."""
    out = np.zeros(len(d), dtype=np.int64)
    for _, idx in d.groupby(["rider_id", "cal_date"], sort=False).indices.items():
        tt = t_sec[idx]
        out[idx] = np.searchsorted(tt, tt, side="left")
    return out


def build_causal_features(df: pd.DataFrame, left_closed: bool = True) -> pd.DataFrame:
    """Build audited, strictly causal prior-arrival features sorted by (order_timestamp, order_id).

    Preserves caller's original row positions in `orig`.
    Note: All load/sequence features are prior-order-arrival proxies, not direct queue-length observations.
    """
    d = df.copy()
    d["orig"] = np.arange(len(d), dtype=np.int64)
    d["order_timestamp"] = pd.to_datetime(d["order_timestamp"])
    d = d.sort_values(["order_timestamp", "order_id"], kind="mergesort").reset_index(drop=True)

    # Exact integer seconds since T0 (timestamps have 1-second resolution)
    t_sec = np.rint((d["order_timestamp"] - T0).dt.total_seconds().to_numpy()).astype(np.int64)
    d["t_sec"] = t_sec
    d["cal_date"] = d["order_timestamp"].dt.strftime("%Y-%m-%d")

    lat1 = d["pickup_lat"].to_numpy(dtype=np.float64)
    lon1 = d["pickup_lon"].to_numpy(dtype=np.float64)
    lat2 = d["drop_lat"].to_numpy(dtype=np.float64)
    lon2 = d["drop_lon"].to_numpy(dtype=np.float64)

    d["dist_equirect"] = equirectangular_km(lat1, lon1, lat2, lon2)
    d["dist_haversine"] = haversine_km(lat1, lon1, lat2, lon2)

    d["hub_load_30m"] = _group_prior_window(d, "hub_id", t_sec, 1800, left_closed=left_closed)
    d["hub_load_60m"] = _group_prior_window(d, "hub_id", t_sec, 3600, left_closed=left_closed)
    d["hub_load_90m"] = _group_prior_window(d, "hub_id", t_sec, 5400, left_closed=left_closed)
    d["city_load_30m"] = count_strict_prior_window(t_sec, 1800, left_closed=left_closed)
    d["rider_load_60m"] = _group_prior_window(d, "rider_id", t_sec, 3600, left_closed=left_closed)
    d["rider_gap"] = _rider_strict_prior_gap_min(d, t_sec, fill_min=600.0)
    d["rider_cum_orders"] = _rider_daily_cum_prior(d, t_sec)

    d["hour"] = d["order_timestamp"].dt.hour + d["order_timestamp"].dt.minute / 60.0
    d["dow"] = d["order_timestamp"].dt.day_of_week.astype(np.float64)

    # Convenience aliases matching prior notebooks/scripts
    d["L"] = d["hub_load_30m"].astype(np.float64)
    d["L60"] = d["hub_load_60m"].astype(np.float64)
    d["L90"] = d["hub_load_90m"].astype(np.float64)
    d["city30"] = d["city_load_30m"].astype(np.float64)
    d["rider60"] = d["rider_load_60m"].astype(np.float64)
    d["rco"] = d["rider_cum_orders"].astype(np.float64)
    return d
