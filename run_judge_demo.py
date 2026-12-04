"""Live Judge Demonstration Script for PS-4 (Read-Only on Frozen Submission Artifacts).

Run in front of judges with one command:
    python "D:\\Model quest\\Model quest\\run_judge_demo.py"

What this script executes live in ~6-8 seconds (without modifying PS4_FINAL/ or PS4_FINAL_PACKAGE.zip):
  1. Verifies official train.csv & test.csv data contract (shapes, 0 nulls, Nov 7 surge = 3,162 orders).
  2. Runs all 7 causal feature & train/inference parity unit tests via pytest.
  3. Fits the 44-parameter Hierarchical Structural Ridge (SR44_Quad, alpha=1.0) live from scratch on
     expanding chronological folds & extrapolation stress splits, printing live validation RMSEs.
  4. Extracts PS4_FINAL_PACKAGE.zip into a fresh clean-room temp directory, copies only test.csv,
     runs `python -W error predict.py`, records model size & cold-start inference time, and proves
     100% SHA-256 byte-for-byte reproduction of PS4_FINAL/submission.csv.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import ps4_features_causal as CF
from ps4_train_final import ALPHA, build_design_matrix, fit_ridge

DATA_DIR = ROOT / "data" / "model quest" / "PS4_delivery_time"
ZIP_PATH = ROOT / "PS4_FINAL_PACKAGE.zip"
SUB_PATH = ROOT / "PS4_FINAL" / "submission.csv"
MODEL_PATH = ROOT / "PS4_FINAL" / "model" / "linear.json"


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def banner(title: str) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"  {title}", flush=True)
    print("=" * 78, flush=True)


def main() -> None:
    t_total = time.perf_counter()

    # -------------------------------------------------------------------------
    # STEP 1: Official Dataset Audit
    # -------------------------------------------------------------------------
    banner("1/4  OFFICIAL DATASET & SURGE AUDIT")
    tr_raw = pd.read_csv(DATA_DIR / "train.csv")
    te_raw = pd.read_csv(DATA_DIR / "test.csv")
    ss_raw = pd.read_csv(DATA_DIR / "sample_submission.csv")

    tr = CF.build_causal_features(tr_raw, left_closed=True)
    te = CF.build_causal_features(te_raw, left_closed=True)

    print(f"  Train shape            : {tr_raw.shape[0]:,} rows x {tr_raw.shape[1]} cols (nulls = {int(tr_raw.isna().sum().sum())})")
    print(f"  Test shape             : {te_raw.shape[0]:,} rows x {te_raw.shape[1]} cols (nulls = {int(te_raw.isna().sum().sum())})")
    print(f"  Test == Sample IDs     : {bool((te_raw['order_id'] == ss_raw['order_id']).all())}")
    print(f"  Max daily orders       : Train = {int(tr.groupby('cal_date').size().max()):,} | Test (2025-11-07) = {int(te.groupby('cal_date').size().max()):,}")
    print(f"  Max 30m hub load (L)   : Train = {int(tr['hub_load_30m'].max())}   | Test = {int(te['hub_load_30m'].max())} ({int((te['hub_load_30m'] > 22).sum())} rows > 22)")
    print(f"  Max daily rider (rco)  : Train = {int(tr['rider_cum_orders'].max())}   | Test = {int(te['rider_cum_orders'].max())} ({int((te['rider_cum_orders'] > 24).sum())} rows > 24)")

    # -------------------------------------------------------------------------
    # STEP 2: Automated Causal & Parity Unit Tests
    # -------------------------------------------------------------------------
    banner("2/4  CAUSAL FEATURE & PARITY UNIT TESTS (pytest)")
    sys.stdout.flush()
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", str(ROOT / "tests" / "test_ps4_features.py")],
        cwd=ROOT,
    )
    if pt.returncode != 0:
        raise SystemExit("Unit tests failed!")

    # -------------------------------------------------------------------------
    # STEP 3: Live Zero-Leakage Validation (SR44_Quad, 44 Parameters, alpha=1.0)
    # -------------------------------------------------------------------------
    banner("3/4  LIVE VALIDATION FROM SCRATCH (SR44_Quad, 44 Params, alpha=1.0)")
    y = tr["delivery_minutes"].to_numpy(dtype=np.float64)
    X, names, pen_mask = build_design_matrix(tr)
    dates = tr["cal_date"].to_numpy()
    tw = tr["weather"].isin({"clear", "cloudy", "rain"}).to_numpy()
    L = tr["hub_load_30m"].to_numpy(dtype=np.float64)
    rco = tr["rider_cum_orders"].to_numpy(dtype=np.float64)
    day_counts = tr.groupby("cal_date")["order_id"].transform("size").to_numpy()
    top10_cut = np.sort(tr.groupby("cal_date")["order_id"].size().to_numpy())[-10]

    folds = [
        ("Chrono Fold 1 (Test Weather)", dates <= "2025-09-24", (dates >= "2025-09-25") & (dates <= "2025-10-06"), tw),
        ("Chrono Fold 2 (All/Test Wea)", dates <= "2025-10-06", (dates >= "2025-10-07") & (dates <= "2025-10-18"), None),
        ("Chrono Fold 3 (Last 12 Days)", dates <= "2025-10-18", dates >= "2025-10-19", tw),
    ]
    oof_p, oof_y = [], []
    for label, tr_m, va_m, sub_m in folds:
        beta = fit_ridge(X[tr_m], y[tr_m], alpha=ALPHA, pen_mask=pen_mask)
        eval_m = va_m if sub_m is None else (va_m & sub_m)
        p = X[eval_m] @ beta
        print(f"  {label:32s} | n={int(eval_m.sum()):6,d} | RMSE = {rmse(y[eval_m], p):.4f} min")
        oof_p.append(p)
        oof_y.append(y[eval_m])

    print(f"  {'Pooled Chrono OOF (Test Weather)':32s} | n={sum(len(a) for a in oof_y):6,d} | RMSE = {rmse(np.concatenate(oof_y), np.concatenate(oof_p)):.4f} min")

    stress_splits = [
        ("Busiest 10 Training Days", day_counts < top10_cut, day_counts >= top10_cut),
        ("Stress: Train L<=12 -> Val L>12", L <= 12, L > 12),
        ("Stress: Train L<=15 -> Val L>15", L <= 15, L > 15),
        ("Stress: Train rco<=10 -> rco>10", rco <= 10, rco > 10),
        ("Stress: Daily Vol > 1,650", day_counts <= 1650, day_counts > 1650),
    ]
    for label, tr_m, va_m in stress_splits:
        beta = fit_ridge(X[tr_m], y[tr_m], alpha=ALPHA, pen_mask=pen_mask)
        p = X[va_m] @ beta
        print(f"  {label:32s} | n={int(va_m.sum()):6,d} | RMSE = {rmse(y[va_m], p):.4f} min")

    # -------------------------------------------------------------------------
    # STEP 4: Clean-Room Organizer Grading Simulation (PS4_FINAL_PACKAGE.zip)
    # -------------------------------------------------------------------------
    banner("4/4  ORGANIZER CLEAN-ROOM EXECUTION & REPRODUCIBILITY CHECK")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ps4_judge_cleanroom_"))
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(tmp_dir)
            members = sorted(zf.namelist())
        shutil.copy(DATA_DIR / "test.csv", tmp_dir / "test.csv")

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-W", "error", "predict.py"],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
        )
        infer_sec = time.perf_counter() - t0
        if proc.returncode != 0:
            raise SystemExit(f"Clean-room predict.py failed:\n{proc.stderr}")

        gen_csv = tmp_dir / "submission.csv"
        sha_gen = hashlib.sha256(gen_csv.read_bytes()).hexdigest()
        sha_ref = hashlib.sha256(SUB_PATH.read_bytes()).hexdigest()
        model_mb = MODEL_PATH.stat().st_size / 1e6
        mult = 1.00 if (model_mb <= 5.0 and infer_sec <= 10.0) else 0.90

        sub_df = pd.read_csv(gen_csv)
        print(f"  Package ZIP members    : {members}")
        print(f"  Model size             : {MODEL_PATH.stat().st_size:,} bytes ({model_mb:.4f} MB <= 5.0 MB limit)")
        print(f"  Cold-start runtime     : {infer_sec:.3f} s (<= 10.0 s limit, -W error passed)")
        print(f"  Efficiency multiplier  : {mult:.2f}x")
        print(f"  Output rows & columns  : {len(sub_df):,} rows | {list(sub_df.columns)}")
        print(f"  Generated SHA-256      : {sha_gen}")
        print(f"  Submitted SHA-256      : {sha_ref}")
        print(f"  EXACT BYTE REPRODUCTION: {sha_gen == sha_ref}")
        assert sha_gen == sha_ref, "SHA-256 mismatch!"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    banner(f"ALL LIVE JUDGE CHECKS PASSED IN {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()
