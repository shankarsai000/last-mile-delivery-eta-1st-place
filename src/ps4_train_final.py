"""Build, verify, and freeze the final PS-4 submission package (PS4_FINAL/ and PS4_FINAL_PACKAGE.zip).

Selected architecture (from matched Phase D/E/F/G evaluation):
  44-parameter Hierarchical Structural Ridge (alpha = 1.0, unpenalized intercept)
  - Haversine distance with full vehicle x weather hierarchical interactions
  - item_count
  - Audited strict-prior [t - 30m, t) hub arrival count (L, L^2)
  - Audited strict-prior same-calendar-date rider cumulative order count (rco)
  - No rider fixed effects (validated harmful: +0.004 OOF RMSE)
  - No residual LightGBM (validated harmful: +0.008 OOF RMSE, +0.040 on L>15 stress)
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import ps4_features_causal as CF

DATA_DIR = ROOT / "data" / "model quest" / "PS4_delivery_time"
FINAL_DIR = ROOT / "PS4_FINAL"
MODEL_DIR = FINAL_DIR / "model"
ZIP_PATH = ROOT / "PS4_FINAL_PACKAGE.zip"
# Note: EXP_JSON fallback to PS4_VALIDATION_REPORT.json so ps4_train_final.py works cleanly without work/
EXP_JSON = ROOT / "PS4_VALIDATION_REPORT.json"

VEH = ["motorbike", "scooter", "bicycle"]
WEA = ["clear", "cloudy", "rain", "heavy_rain"]
ALPHA = 1.0


def build_design_matrix(d: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Exact 44-parameter Hierarchical Structural Ridge design matrix."""
    n = len(d)
    dist = d["dist_haversine"].to_numpy(dtype=np.float64)
    veh = d["vehicle_type"].to_numpy()
    wea = d["weather"].to_numpy()

    cols: list[np.ndarray] = []
    names: list[str] = []
    pen: list[bool] = []

    cols.append(np.ones(n, dtype=np.float64))
    names.append("intercept")
    pen.append(False)

    v_masks = {v: (veh == v).astype(np.float64) for v in VEH}
    for v in VEH:
        cols.append(v_masks[v])
        names.append(f"veh|{v}")
        pen.append(True)

    w_masks = {w: (wea == w).astype(np.float64) for w in WEA}
    for w in WEA:
        cols.append(w_masks[w])
        names.append(f"wea|{w}")
        pen.append(True)

    vw_masks = {}
    for v in VEH:
        for w in WEA:
            m = v_masks[v] * w_masks[w]
            vw_masks[(v, w)] = m
            cols.append(m)
            names.append(f"vw|{v}|{w}")
            pen.append(True)

    cols.append(dist)
    names.append("dist")
    pen.append(True)

    for v in VEH:
        cols.append(dist * v_masks[v])
        names.append(f"dist_veh|{v}")
        pen.append(True)

    for w in WEA:
        cols.append(dist * w_masks[w])
        names.append(f"dist_wea|{w}")
        pen.append(True)

    for v in VEH:
        for w in WEA:
            cols.append(dist * vw_masks[(v, w)])
            names.append(f"dist_vw|{v}|{w}")
            pen.append(True)

    cols.append(d["item_count"].to_numpy(dtype=np.float64))
    names.append("item_count")
    pen.append(True)

    L = d["hub_load_30m"].to_numpy(dtype=np.float64)
    cols.append(L)
    names.append("L")
    pen.append(True)

    cols.append(L ** 2)
    names.append("L2")
    pen.append(True)

    rco = d["rider_cum_orders"].to_numpy(dtype=np.float64)
    cols.append(rco)
    names.append("rco")
    pen.append(True)

    X = np.column_stack(cols)
    assert X.shape[1] == 44, f"Expected 44 features, got {X.shape[1]}"
    return X, names, np.array(pen, dtype=bool)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float, pen_mask: np.ndarray) -> np.ndarray:
    reg = np.diag(np.where(pen_mask, alpha, 0.0))
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


PREDICT_PY_SOURCE = '''"""ModelQuest PS-4 (Last-Mile Delivery Time) — Standalone Pure-NumPy Inference.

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
        f.write("order_id,delivery_minutes\\n")
        for i in range(n):
            f.write(f"{order_ids[i]},{float(preds_orig[i])!r}\\n")

    print(f"wrote submission.csv: {n} rows")


if __name__ == "__main__":
    main()
'''


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    # 1. Load official PS-4 train/test/sample
    tr_raw = pd.read_csv(DATA_DIR / "train.csv")
    te_raw = pd.read_csv(DATA_DIR / "test.csv")
    ss_raw = pd.read_csv(DATA_DIR / "sample_submission.csv")

    tr = CF.build_causal_features(tr_raw, left_closed=True)
    y = tr["delivery_minutes"].to_numpy(dtype=np.float64)

    X_tr, names, pen_mask = build_design_matrix(tr)
    beta = fit_ridge(X_tr, y, alpha=ALPHA, pen_mask=pen_mask)

    in_sample_rmse = float(np.sqrt(np.mean((y - X_tr @ beta) ** 2)))
    print(f"Fitted 44-parameter Hierarchical Structural Ridge (alpha={ALPHA}) | in-sample RMSE = {in_sample_rmse:.5f}")

    # 2. Populate PS4_FINAL directory cleanly
    if FINAL_DIR.exists():
        shutil.rmtree(FINAL_DIR)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model_family": "HierarchicalStructuralRidge44",
        "alpha": ALPHA,
        "intercept_penalized": False,
        "distance_metric": "haversine_km",
        "hub_load_window_sec": 1800,
        "hub_load_interval": "[t - 1800s, t) strict-prior",
        "rider_cum_orders_scope": "same-calendar-date strict-prior",
        "load_form": "quad",
        "n_parameters": len(names),
        "n_train_rows": int(len(tr)),
        "names": names,
        "beta": [float(v) for v in beta],
    }
    model_path = MODEL_DIR / "linear.json"
    model_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    predict_path = FINAL_DIR / "predict.py"
    predict_path.write_text(PREDICT_PY_SOURCE, encoding="utf-8")

    req_path = FINAL_DIR / "requirements.txt"
    req_path.write_text("numpy>=1.26\n", encoding="utf-8")

    # 3. Build PS4_FINAL_PACKAGE.zip (only official required runtime files: predict.py, requirements.txt, model/linear.json)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(predict_path, "predict.py")
        zf.write(req_path, "requirements.txt")
        zf.write(model_path, "model/linear.json")

    # 4. Clean-room extraction & verification (5 cold-start runs, -W error) in system temp dir (keeps workspace clean)
    import tempfile
    tmp_root = Path(tempfile.mkdtemp(prefix="ps4_verify_"))
    clean_dir = tmp_root / "clean_final_verify"
    clean_dir.mkdir(parents=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(clean_dir)
        zip_members = sorted(zf.namelist())
    shutil.copy(DATA_DIR / "test.csv", clean_dir / "test.csv")

    cold_times = []
    run_hashes = []
    for i in range(5):
        out_csv = clean_dir / "submission.csv"
        if out_csv.exists():
            out_csv.unlink()
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-W", "error", "predict.py"],
            cwd=clean_dir,
            capture_output=True,
            text=True,
        )
        elapsed = round(time.perf_counter() - t0, 4)
        assert proc.returncode == 0, f"Run {i} failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        cold_times.append(elapsed)
        run_hashes.append(sha256_lf(out_csv))

    assert len(set(run_hashes)) == 1, f"Non-deterministic output hashes: {run_hashes}"

    # Verify submission schema, alignment, finiteness, and parity with training-time prediction
    sub = pd.read_csv(clean_dir / "submission.csv")
    assert list(sub.columns) == ["order_id", "delivery_minutes"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == len(ss_raw) == 20909, f"Bad row count: {len(sub)}"
    assert (sub["order_id"].to_numpy() == ss_raw["order_id"].to_numpy()).all(), "ID order mismatch vs sample_submission"
    assert (sub["order_id"].to_numpy() == te_raw["order_id"].to_numpy()).all(), "ID order mismatch vs test.csv"
    assert sub.notna().all().all(), "NaN values found in submission"
    assert np.all(np.isfinite(sub["delivery_minutes"].to_numpy())), "Non-finite values found"

    # Parity check against training pipeline feature module
    te_feat = CF.build_causal_features(te_raw, left_closed=True)
    X_te_train_pipe, names_te, _ = build_design_matrix(te_feat)
    assert names_te == names
    direct_preds = pd.DataFrame({
        "order_id": te_feat["order_id"].to_numpy(),
        "delivery_minutes": np.round(X_te_train_pipe @ beta, 4),
        "orig": te_feat["orig"].to_numpy(),
    }).sort_values("orig", kind="mergesort").drop(columns="orig").reset_index(drop=True)
    max_parity_diff = float(np.max(np.abs(sub["delivery_minutes"].to_numpy() - direct_preds["delivery_minutes"].to_numpy())))
    assert max_parity_diff == 0.0, f"Train/inference parity diff = {max_parity_diff}"

    # Copy verified submission.csv into PS4_FINAL/ and verify zero CRLF (Unix LF matching sample_submission.csv)
    raw_bytes = (clean_dir / "submission.csv").read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF found in submission.csv; expected Unix LF"
    shutil.copy(clean_dir / "submission.csv", FINAL_DIR / "submission.csv")
    assert sha256_file(FINAL_DIR / "submission.csv") == run_hashes[0]

    # Also test flattened extraction resilience (linear.json placed directly beside predict.py)
    flat_dir = tmp_root / "clean_flat_verify"
    flat_dir.mkdir(parents=True)
    shutil.copy(predict_path, flat_dir / "predict.py")
    shutil.copy(model_path, flat_dir / "linear.json")
    shutil.copy(DATA_DIR / "test.csv", flat_dir / "test.csv")
    proc_flat = subprocess.run([sys.executable, "-W", "error", "predict.py"], cwd=flat_dir, capture_output=True, text=True)
    assert proc_flat.returncode == 0, f"Flat extraction test failed: {proc_flat.stderr}"
    assert sha256_file(flat_dir / "submission.csv") == run_hashes[0], "Flat extraction hash mismatch"
    shutil.rmtree(tmp_root, ignore_errors=True)

    # 5. Copy/enrich validation_report.json and write model_metadata.json & README.md
    prev_val = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    exp_data = prev_val["matched_validation"] if "matched_validation" in prev_val else prev_val
    model_bytes = model_path.stat().st_size
    zip_bytes = ZIP_PATH.stat().st_size

    verification = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "zip_members": zip_members,
        "model_size_bytes": model_bytes,
        "model_size_mb": round(model_bytes / 1e6, 6),
        "zip_size_bytes": zip_bytes,
        "zip_size_mb": round(zip_bytes / 1e6, 6),
        "cold_start_seconds_5runs": cold_times,
        "cold_start_min_s": min(cold_times),
        "cold_start_median_s": float(np.median(cold_times)),
        "cold_start_max_s": max(cold_times),
        "warnings_as_errors_passed": True,
        "expected_efficiency_multiplier": 1.0 if (model_bytes <= 5_000_000 and max(cold_times) <= 10.0) else 0.9,
        "n_rows": int(len(sub)),
        "columns_match_sample": True,
        "ids_match_sample_in_order": True,
        "no_missing_or_inf": True,
        "deterministic_5runs": True,
        "train_inference_max_abs_diff": max_parity_diff,
        "prediction_summary": {
            "mean": round(float(sub["delivery_minutes"].mean()), 4),
            "std": round(float(sub["delivery_minutes"].std()), 4),
            "min": round(float(sub["delivery_minutes"].min()), 4),
            "p50": round(float(sub["delivery_minutes"].median()), 4),
            "p95": round(float(sub["delivery_minutes"].quantile(0.95)), 4),
            "max": round(float(sub["delivery_minutes"].max()), 4),
        },
        "hashes_sha256": {
            "predict.py": sha256_file(predict_path),
            "requirements.txt": sha256_file(req_path),
            "model/linear.json": sha256_file(model_path),
            "submission.csv_raw": sha256_file(FINAL_DIR / "submission.csv"),
            "submission.csv_lf": run_hashes[0],
            "PS4_FINAL_PACKAGE.zip": sha256_file(ZIP_PATH),
        },
    }

    val_report = {
        "selected_model": "SR44_Quad (44-parameter Hierarchical Structural Ridge, alpha=1.0)",
        "baseline_preserved_model": "Hybrid_Legacy_Quad (209-feature Ridge + 300-tree LightGBM)",
        "in_sample_rmse_full_train": round(in_sample_rmse, 5),
        "matched_validation": exp_data,
        "final_package_verification": verification,
    }
    (FINAL_DIR / "validation_report.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")
    (ROOT / "PS4_VALIDATION_REPORT.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    metadata = {
        "problem": "PS-4 - Last-Mile Delivery Time",
        "selected_model": "HierarchicalStructuralRidge44",
        "selection_basis": "Lowest stable RMSE across all matched expanding chronological folds, 8-week LOWO, and load/rider/daily-volume stress tests; zero residual-GBM overfitting; 3.3 KB model artifact; <1s cold runtime.",
        "hyperparameters": {
            "alpha": ALPHA,
            "intercept_penalized": False,
            "distance_metric": "haversine_km",
            "hub_load_window_sec": 1800,
            "hub_load_boundary": "[t - 1800s, t) strict-prior tie-safe",
            "rider_cum_orders": "same-calendar-date strict-prior tie-safe",
            "load_functional_form": "quadratic (L, L^2)",
        },
        "n_parameters": 44,
        "dependencies": ["numpy>=1.26"],
        "verification": verification,
    }
    (FINAL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    readme = f"""# PS-4 Final Submission Package (`PS4_FINAL`)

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
- **Model size:** {model_bytes:,} bytes ({verification['model_size_mb']:.4f} MB <= 5 MB limit)
- **Package ZIP size:** {zip_bytes:,} bytes ({verification['zip_size_mb']:.4f} MB)
- **Cold-start runtime (5 runs, `-W error`):** {cold_times} s (max {max(cold_times):.3f} s <= 10 s limit)
- **Expected efficiency multiplier:** {verification['expected_efficiency_multiplier']:.2f}
- **Determinism & parity:** 5/5 runs identical (`max_abs_diff = 0.0`), `submission.csv` LF SHA-256 `{run_hashes[0]}`
"""
    (FINAL_DIR / "README.md").write_text(readme, encoding="utf-8")

    print("\n=== FINAL PACKAGE VERIFICATION PASSED ===")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
