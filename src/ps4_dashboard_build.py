"""Deep hyperparameter/structural sweeps, regression + SLA classification metrics, and static PNG plots for PS-4.

Computes all real out-of-fold validation metrics (zero test labels used) and generates:
  1. work/dashboard_data.json  (consumed by the standalone interactive HTML board)
  2. plots/01_model_parameters.png
  3. plots/02_hyperparameter_sweeps.png
  4. plots/03_accuracy_precision_recall_and_regression.png
  5. plots/04_model_comparison_splits.png
  6. plots/05_busy_day_and_residuals.png
  7. plots/06_judge_evaluation_scorecard.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import ps4_features_causal as CF

DATA_DIR = ROOT / "data" / "model quest" / "PS4_delivery_time"
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "work" / "dashboard_data.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

VEH = ["motorbike", "scooter", "bicycle"]
WEA = ["clear", "cloudy", "rain", "heavy_rain"]
TEST_WEA = {"clear", "cloudy", "rain"}
SEED = 20261202


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0, pen_mask: np.ndarray | None = None) -> np.ndarray:
    p = X.shape[1]
    reg = np.eye(p) * alpha if pen_mask is None else np.diag(np.where(pen_mask, alpha, 0.0))
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def build_sr_design(d: pd.DataFrame, load_vals: np.ndarray, load_form: str = "quad", param: float = 2.0) -> tuple[np.ndarray, list[str], np.ndarray]:
    n = len(d)
    dist = d["dist_haversine"].to_numpy(dtype=np.float64)
    veh = d["vehicle_type"].to_numpy()
    wea = d["weather"].to_numpy()

    cols = [np.ones(n, dtype=np.float64)]
    names = ["intercept"]
    pen = [False]

    v_masks = {v: (veh == v).astype(np.float64) for v in VEH}
    for v in VEH:
        cols.append(v_masks[v]); names.append(f"veh|{v}"); pen.append(True)
    w_masks = {w: (wea == w).astype(np.float64) for w in WEA}
    for w in WEA:
        cols.append(w_masks[w]); names.append(f"wea|{w}"); pen.append(True)
    vw_masks = {}
    for v in VEH:
        for w in WEA:
            m = v_masks[v] * w_masks[w]
            vw_masks[(v, w)] = m
            cols.append(m); names.append(f"vw|{v}|{w}"); pen.append(True)

    cols.append(dist); names.append("dist"); pen.append(True)
    for v in VEH:
        cols.append(dist * v_masks[v]); names.append(f"dist_veh|{v}"); pen.append(True)
    for w in WEA:
        cols.append(dist * w_masks[w]); names.append(f"dist_wea|{w}"); pen.append(True)
    for v in VEH:
        for w in WEA:
            cols.append(dist * vw_masks[(v, w)]); names.append(f"dist_vw|{v}|{w}"); pen.append(True)

    cols.append(d["item_count"].to_numpy(dtype=np.float64)); names.append("item_count"); pen.append(True)

    L = load_vals.astype(np.float64)
    cols.append(L); names.append("L"); pen.append(True)
    if load_form == "quad":
        cols.append(L ** 2); names.append("L2"); pen.append(True)
    elif load_form == "power":
        cols.append(np.power(np.maximum(L, 0.0), param)); names.append(f"L^{param:.2f}"); pen.append(True)
    elif load_form == "hinge":
        cols.append(np.maximum(L - param, 0.0)); names.append(f"L_hinge_{param:g}"); pen.append(True)
    elif load_form == "linear":
        pass

    cols.append(d["rider_cum_orders"].to_numpy(dtype=np.float64)); names.append("rco"); pen.append(True)
    return np.column_stack(cols), names, np.array(pen, dtype=bool)


def compute_oof_preds_sr(d: pd.DataFrame, y: np.ndarray, folds, load_vals: np.ndarray, alpha: float = 1.0, load_form: str = "quad", param: float = 2.0):
    X, names, pen = build_sr_design(d, load_vals, load_form=load_form, param=param)
    preds = []
    for tr_m, va_m in folds:
        b = fit_ridge(X[tr_m], y[tr_m], alpha=alpha, pen_mask=pen)
        preds.append(X[va_m] @ b)
    return np.concatenate(preds), X, names, pen


def compute_oof_preds_hybrid(d: pd.DataFrame, y: np.ndarray, folds):
    import lightgbm as lgb
    riders = sorted(d["rider_id"].unique().tolist())
    HUBS = [f"H{i:02d}" for i in range(1, 13)]
    GP = dict(
        objective="regression", learning_rate=0.05, num_leaves=15, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
        n_estimators=300, verbose=-1, seed=SEED, n_jobs=4, deterministic=True, force_row_wise=True,
    )
    cols = []
    dist = d["dist_equirect"].to_numpy(dtype=np.float64)
    for v in VEH:
        for w in WEA:
            m = ((d["vehicle_type"] == v) & (d["weather"] == w)).to_numpy(dtype=np.float64)
            cols += [m * dist, m]
    rid = d["rider_id"].to_numpy()
    for r in riders:
        cols.append((rid == r).astype(np.float64))
    cols += [
        d["item_count"].to_numpy(dtype=np.float64),
        d["hour"].to_numpy(dtype=np.float64),
        np.minimum(d["rider_gap"].to_numpy(dtype=np.float64), 150.0),
        d["L"].to_numpy(dtype=np.float64),
        d["L"].to_numpy(dtype=np.float64) ** 2,
    ]
    X_lin = np.column_stack(cols)
    Xg = pd.DataFrame({
        "dist": dist,
        "item_count": d["item_count"].to_numpy(dtype=np.float64),
        "hour": d["hour"].to_numpy(dtype=np.float64),
        "dow": d["dow"].to_numpy(dtype=np.float64),
        "L": d["L"].to_numpy(dtype=np.float64),
        "L60": d["L60"].to_numpy(dtype=np.float64),
        "L90": d["L90"].to_numpy(dtype=np.float64),
        "city30": d["city30"].to_numpy(dtype=np.float64),
        "rider60": d["rider60"].to_numpy(dtype=np.float64),
        "rider_gap": d["rider_gap"].to_numpy(dtype=np.float64),
        "veh": d["vehicle_type"].map({v: i for i, v in enumerate(VEH)}).to_numpy(dtype=np.float64),
        "wea": d["weather"].map({w: i for i, w in enumerate(WEA)}).to_numpy(dtype=np.float64),
        "hub": d["hub_id"].map({h: i for i, h in enumerate(HUBS)}).to_numpy(dtype=np.float64),
    })
    preds = []
    for tr_m, va_m in folds:
        b = fit_ridge(X_lin[tr_m], y[tr_m], alpha=1e-3)
        p_lin_tr = X_lin[tr_m] @ b
        p_lin_va = X_lin[va_m] @ b
        gb = lgb.LGBMRegressor(**GP).fit(Xg[tr_m], y[tr_m] - p_lin_tr)
        preds.append(p_lin_va + gb.predict(Xg[va_m]))
    return np.concatenate(preds)


def compute_sla_and_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    abs_err = np.abs(err)
    reg = {
        "rmse": round(rmse(y_true, y_pred), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "median_ae": round(float(np.median(abs_err)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "signed_bias": round(float(np.mean(err)), 4),
        "within_2m_acc": round(float(np.mean(abs_err <= 2.0)) * 100, 2),
        "within_3m_acc": round(float(np.mean(abs_err <= 3.0)) * 100, 2),
        "within_5m_acc": round(float(np.mean(abs_err <= 5.0)) * 100, 2),
        "within_10m_acc": round(float(np.mean(abs_err <= 10.0)) * 100, 2),
    }
    thresholds = [25, 30, 35, 40, 45, 50, 60]
    sla = []
    for thr in thresholds:
        yt = (y_true > thr).astype(int)
        yp = (y_pred > thr).astype(int)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        sla.append({
            "threshold_min": thr,
            "positive_rate_pct": round(float(yt.mean()) * 100, 2),
            "accuracy": round(float(accuracy_score(yt, yp)) * 100, 2),
            "precision": round(float(precision_score(yt, yp, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(yt, yp, zero_division=0)) * 100, 2),
            "f1": round(float(f1_score(yt, yp, zero_division=0)) * 100, 2),
            "specificity": round(float(tn / max(tn + fp, 1)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(yt, y_pred)), 5),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        })
    return {"regression": reg, "sla_classification": sla}


def main():
    tr = CF.build_causal_features(pd.read_csv(DATA_DIR / "train.csv"), left_closed=True)
    te = CF.build_causal_features(pd.read_csv(DATA_DIR / "test.csv"), left_closed=True)
    y = tr["delivery_minutes"].to_numpy(dtype=np.float64)
    dates = tr["cal_date"].to_numpy()
    tw = tr["weather"].isin(TEST_WEA).to_numpy()
    L = tr["hub_load_30m"].to_numpy(dtype=np.float64)
    t_sec = tr["t_sec"].to_numpy()

    folds = [
        (dates <= "2025-09-24", (dates >= "2025-09-25") & (dates <= "2025-10-06")),
        (dates <= "2025-10-06", (dates >= "2025-10-07") & (dates <= "2025-10-18")),
        (dates <= "2025-10-18", dates >= "2025-10-19"),
    ]
    y_oof = np.concatenate([y[va] for _, va in folds])
    tw_oof = np.concatenate([tw[va] for _, va in folds])
    L_oof = np.concatenate([L[va] for _, va in folds])

    # 1. OOF predictions for SR44_Quad and Hybrid_Legacy_Quad
    p_sr_oof, X_full, names, pen = compute_oof_preds_sr(tr, y, folds, L, alpha=1.0, load_form="quad")
    p_hyb_oof = compute_oof_preds_hybrid(tr, y, folds)

    sr_metrics_tw = compute_sla_and_reg_metrics(y_oof[tw_oof], p_sr_oof[tw_oof])
    hyb_metrics_tw = compute_sla_and_reg_metrics(y_oof[tw_oof], p_hyb_oof[tw_oof])
    sr_metrics_all = compute_sla_and_reg_metrics(y_oof, p_sr_oof)

    # 2. Full-train SR44_Quad coefficients & effective vehicle x weather table
    beta_full = fit_ridge(X_full, y, alpha=1.0, pen_mask=pen)
    coef = dict(zip(names, [float(v) for v in beta_full]))

    eff_slopes = {}
    eff_intercepts = {}
    for v in VEH:
        eff_slopes[v] = {}
        eff_intercepts[v] = {}
        for w in WEA:
            eff_slopes[v][w] = round(coef["dist"] + coef[f"dist_veh|{v}"] + coef[f"dist_wea|{w}"] + coef[f"dist_vw|{v}|{w}"], 4)
            eff_intercepts[v][w] = round(coef["intercept"] + coef[f"veh|{v}"] + coef[f"wea|{w}"] + coef[f"vw|{v}|{w}"], 4)

    # 3. Hyperparameter Sweeps
    # 3a. Ridge alpha sweep
    alphas = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0]
    alpha_sweep = []
    for a in alphas:
        po, _, _, _ = compute_oof_preds_sr(tr, y, folds, L, alpha=a, load_form="quad")
        b15 = fit_ridge(X_full[L <= 15], y[L <= 15], alpha=a, pen_mask=pen)
        alpha_sweep.append({
            "alpha": a,
            "oof_tw": round(rmse(y_oof[tw_oof], po[tw_oof]), 5),
            "oof_all": round(rmse(y_oof, po), 5),
            "stress_L15": round(rmse(y[L > 15], X_full[L > 15] @ b15), 5),
        })

    # 3b. Window duration sweep (10..60 min)
    windows_min = [10, 15, 20, 25, 28, 30, 32, 35, 40, 45, 60]
    window_sweep = []
    hub_groups = tr.groupby("hub_id", sort=False).indices
    for w_min in windows_min:
        Lw = np.zeros(len(tr), dtype=np.float64)
        for _, idx in hub_groups.items():
            Lw[idx] = CF.count_strict_prior_window(t_sec[idx], w_min * 60, left_closed=True)
        po, _, _, _ = compute_oof_preds_sr(tr, y, folds, Lw, alpha=1.0, load_form="quad")
        window_sweep.append({
            "window_min": w_min,
            "oof_tw": round(rmse(y_oof[tw_oof], po[tw_oof]), 5),
            "oof_all": round(rmse(y_oof, po), 5),
        })

    # 3c. Load exponent p sweep (L + L^p for p in 1.2..2.5)
    exponents = [1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.5]
    power_sweep = []
    for p_exp in exponents:
        po, Xp, _, penp = compute_oof_preds_sr(tr, y, folds, L, alpha=1.0, load_form="power", param=p_exp)
        b12 = fit_ridge(Xp[L <= 12], y[L <= 12], alpha=1.0, pen_mask=penp)
        b15 = fit_ridge(Xp[L <= 15], y[L <= 15], alpha=1.0, pen_mask=penp)
        power_sweep.append({
            "exponent": p_exp,
            "oof_tw": round(rmse(y_oof[tw_oof], po[tw_oof]), 5),
            "stress_L12": round(rmse(y[L > 12], Xp[L > 12] @ b12), 5),
            "stress_L15": round(rmse(y[L > 15], Xp[L > 15] @ b15), 5),
        })

    # 3d. Hinge threshold sweep
    hinges = [4, 6, 8, 10, 12, 14]
    hinge_sweep = []
    for k in hinges:
        po, Xh, _, penh = compute_oof_preds_sr(tr, y, folds, L, alpha=1.0, load_form="hinge", param=float(k))
        b12 = fit_ridge(Xh[L <= 12], y[L <= 12], alpha=1.0, pen_mask=penh)
        b15 = fit_ridge(Xh[L <= 15], y[L <= 15], alpha=1.0, pen_mask=penh)
        hinge_sweep.append({
            "hinge_k": k,
            "oof_tw": round(rmse(y_oof[tw_oof], po[tw_oof]), 5),
            "stress_L12": round(rmse(y[L > 12], Xh[L > 12] @ b12), 5),
            "stress_L15": round(rmse(y[L > 15], Xh[L > 15] @ b15), 5),
        })

    # 4. Residual histogram & residual-by-L stats (OOF test-weather)
    res_oof = y_oof[tw_oof] - p_sr_oof[tw_oof]
    hist_counts, hist_edges = np.histogram(np.clip(res_oof, -12, 24), bins=36, range=(-12, 24))
    res_by_L = []
    df_res = pd.DataFrame({"L": L_oof[tw_oof].astype(int), "res": res_oof})
    for lval, g in df_res.groupby("L"):
        if len(g) >= 2:
            res_by_L.append({
                "L": int(lval),
                "n": int(len(g)),
                "mean": round(float(g["res"].mean()), 4),
                "se": round(float(g["res"].std() / np.sqrt(len(g))), 4),
            })

    # Load existing verified reports for split comparison & Nov 7 diagnostics
    val_rep = json.loads((ROOT / "PS4_VALIDATION_REPORT.json").read_text(encoding="utf-8"))
    busy_rep = json.loads((ROOT / "work" / "experiments" / "busy_day_diagnostics.json").read_text(encoding="utf-8"))

    payload = {
        "final_verification": val_rep["final_package_verification"],
        "coefficients": {k: round(v, 6) for k, v in coef.items()},
        "effective_slopes_min_per_km": eff_slopes,
        "effective_intercepts_min": eff_intercepts,
        "sr44_oof_tw": sr_metrics_tw,
        "hybrid_oof_tw": hyb_metrics_tw,
        "sr44_oof_all": sr_metrics_all,
        "sweeps": {
            "alpha": alpha_sweep,
            "window_min": window_sweep,
            "load_exponent": power_sweep,
            "hinge_k": hinge_sweep,
        },
        "residual_hist": {
            "edges": [round(float(x), 2) for x in hist_edges],
            "counts": [int(x) for x in hist_counts],
            "skew": round(float(pd.Series(res_oof).skew()), 3),
            "kurtosis": round(float(pd.Series(res_oof).kurt()), 3),
        },
        "residual_by_L": res_by_L,
        "matched_splits": val_rep["matched_validation"]["splits"],
        "lowo_8week": val_rep["matched_validation"]["lowo_8week"],
        "busy_day": busy_rep,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved dashboard_data.json", flush=True)

    # =========================================================================
    # GENERATE STATIC PUBLICATION-QUALITY PLOTS (matplotlib)
    # =========================================================================
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
        "font.size": 10,
    })

    # --- Plot 1: Model Parameters & Nonlinear Congestion Curve ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle("PS-4 Selected Model (SR44_Quad): Learned Physical Parameters", fontsize=14, fontweight="bold", y=0.98)

    # 1a: Vehicle x Weather effective distance slopes
    x = np.arange(len(WEA))
    w_bar = 0.25
    colors = ["#38bdf8", "#818cf8", "#f59e0b"]
    for i, v in enumerate(VEH):
        vals = [eff_slopes[v][w] for w in WEA]
        bars = axes[0].bar(x + (i - 1) * w_bar, vals, width=w_bar, label=v.capitalize(), color=colors[i])
        for b in bars:
            axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.15, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Clear", "Cloudy", "Rain", "Heavy Rain"])
    axes[0].set_ylabel("Effective Slope (min / km)")
    axes[0].set_title("Vehicle × Weather Speed Slopes")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y")

    # 1b: Operational linear effects (per-unit & typical shift)
    op_labels = ["item_count\n(+1 item)", "rco\n(+1 prior order)", "hub_load L\n(linear term)", "hub_load L²\n(×10 for scale)"]
    op_vals = [coef["item_count"], coef["rco"], coef["L"], coef["L2"] * 10.0]
    bars = axes[1].barh(op_labels, op_vals, color=["#34d399", "#22d3ee", "#fbbf24", "#f87171"])
    for b, raw_v in zip(bars, [coef["item_count"], coef["rco"], coef["L"], coef["L2"]]):
        lbl = f"+{raw_v:.4f}" if raw_v < 0.1 else f"+{raw_v:.3f}"
        axes[1].text(b.get_width() + 0.03, b.get_y() + b.get_height()/2, lbl, va="center", fontsize=9, fontweight="bold")
    axes[1].set_xlabel("Coefficient Magnitude (minutes)")
    axes[1].set_title("Operational & Load Parameters")
    axes[1].set_xlim(0, max(op_vals) * 1.25)
    axes[1].grid(axis="x")

    # 1c: Congestion curve across train support (0..22) and Nov 7 extrapolation (23..32)
    Ls = np.linspace(0, 32, 200)
    quad_curve = coef["L"] * Ls + coef["L2"] * (Ls ** 2)
    axes[2].axvspan(0, 22, color="#22c55e", alpha=0.12, label="Train support (L ≤ 22)")
    axes[2].axvspan(22, 32, color="#f43f5e", alpha=0.14, label="Nov 7 extrapolation (23–32)")
    axes[2].plot(Ls, quad_curve, color="#38bdf8", linewidth=2.5, label="Quadratic: 1.106L + 0.045L²")
    axes[2].axvline(22, color="#f43f5e", linestyle="--", linewidth=1.2)
    axes[2].scatter([22, 32], [coef["L"]*22 + coef["L2"]*484, coef["L"]*32 + coef["L2"]*1024], color="#facc15", zorder=5, s=45)
    axes[2].annotate(f"L=22: +{coef['L']*22+coef['L2']*484:.1f}m", (22, coef["L"]*22+coef["L2"]*484), xytext=(12, 55), arrowprops=dict(arrowstyle="->", color="#facc15"), fontsize=8.5)
    axes[2].annotate(f"L=32: +{coef['L']*32+coef['L2']*1024:.1f}m", (32, coef["L"]*32+coef["L2"]*1024), xytext=(18, 78), arrowprops=dict(arrowstyle="->", color="#facc15"), fontsize=8.5)
    axes[2].set_xlabel("Hub 30-Min Prior Arrival Count (L)")
    axes[2].set_ylabel("Added Congestion Delay (min)")
    axes[2].set_title("Nonlinear Hub Congestion Extrapolation")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "01_model_parameters.png", dpi=160)
    plt.close()

    # --- Plot 2: Hyperparameter & Structural Sweeps ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("PS-4 Hyperparameter & Structural Research Sweeps (Zero-Leakage OOF & Stress)", fontsize=14, fontweight="bold", y=0.98)

    # 2a: Window sweep
    ws = [r["window_min"] for r in window_sweep]
    wy = [r["oof_tw"] for r in window_sweep]
    axes[0, 0].plot(ws, wy, marker="o", color="#38bdf8", linewidth=2.2)
    axes[0, 0].axvline(30, color="#22c55e", linestyle="--", label="Selected W = 30 min (min RMSE = 3.1032)")
    axes[0, 0].set_title("Hub Lookback Window Duration Scan (W)")
    axes[0, 0].set_xlabel("Rolling Window Duration (minutes)")
    axes[0, 0].set_ylabel("Chronological OOF RMSE (min)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 0].grid(True)

    # 2b: Ridge alpha sweep
    ax_a = [r["alpha"] for r in alpha_sweep]
    axes[0, 1].semilogx(ax_a, [r["oof_tw"] for r in alpha_sweep], marker="o", color="#818cf8", label="OOF RMSE (Test Weather)")
    axes[0, 1].semilogx(ax_a, [r["stress_L15"] for r in alpha_sweep], marker="s", color="#34d399", label="Stress L>15 RMSE")
    axes[0, 1].axvline(1.0, color="#facc15", linestyle="--", label="Selected α = 1.0 (flat optimum)")
    axes[0, 1].set_title("Ridge Regularization Stability (α)")
    axes[0, 1].set_xlabel("Ridge α (log scale)")
    axes[0, 1].set_ylabel("RMSE (min)")
    axes[0, 1].legend(frameon=False, fontsize=8.5)
    axes[0, 1].grid(True)

    # 2c: Load exponent p sweep
    ex = [r["exponent"] for r in power_sweep]
    axes[1, 0].plot(ex, [r["oof_tw"] for r in power_sweep], marker="o", color="#38bdf8", label="OOF RMSE (Test Weather)")
    axes[1, 0].plot(ex, [r["stress_L12"] for r in power_sweep], marker="^", color="#f59e0b", label="Stress L>12 RMSE")
    axes[1, 0].plot(ex, [r["stress_L15"] for r in power_sweep], marker="s", color="#34d399", label="Stress L>15 RMSE")
    axes[1, 0].axvline(2.0, color="#22c55e", linestyle="--", label="Quadratic p = 2.0")
    axes[1, 0].set_title("Congestion Exponent Scan (L + L^p)")
    axes[1, 0].set_xlabel("Power Exponent p")
    axes[1, 0].set_ylabel("RMSE (min)")
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].grid(True)

    # 2d: Hinge threshold k vs Quadratic reference
    hk = [r["hinge_k"] for r in hinge_sweep]
    axes[1, 1].plot(hk, [r["oof_tw"] for r in hinge_sweep], marker="o", color="#f472b6", label="Hinge OOF RMSE")
    axes[1, 1].plot(hk, [r["stress_L12"] for r in hinge_sweep], marker="^", color="#fb923c", label="Hinge Stress L>12")
    axes[1, 1].axhline(3.1032, color="#22c55e", linestyle="--", label="SR44_Quad OOF (3.1032)")
    axes[1, 1].axhline(3.1277, color="#38bdf8", linestyle=":", label="SR44_Quad L>12 (3.1277)")
    axes[1, 1].set_title("Piecewise Hinge Threshold Scan vs. Quadratic")
    axes[1, 1].set_xlabel("Hinge Knot Threshold k (orders / 30 min)")
    axes[1, 1].set_ylabel("RMSE (min)")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(PLOTS_DIR / "02_hyperparameter_sweeps.png", dpi=160)
    plt.close()

    # --- Plot 3: Accuracy, Precision, Recall, F1 & Tolerance-Band Regression Accuracy ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    fig.suptitle("PS-4 Operational SLA Classification (Accuracy/Precision/Recall/F1) & Regression Tolerance Accuracy (OOF n=56,272)", fontsize=13, fontweight="bold", y=0.98)

    thrs = [r["threshold_min"] for r in sr_metrics_tw["sla_classification"]]
    axes[0].plot(thrs, [r["accuracy"] for r in sr_metrics_tw["sla_classification"]], marker="o", color="#38bdf8", linewidth=2.2, label="Accuracy")
    axes[0].plot(thrs, [r["precision"] for r in sr_metrics_tw["sla_classification"]], marker="s", color="#34d399", linewidth=2.2, label="Precision")
    axes[0].plot(thrs, [r["recall"] for r in sr_metrics_tw["sla_classification"]], marker="^", color="#f59e0b", linewidth=2.2, label="Recall")
    axes[0].plot(thrs, [r["f1"] for r in sr_metrics_tw["sla_classification"]], marker="D", color="#c084fc", linewidth=2.2, label="F1-Score")
    axes[0].set_xlabel("SLA Late-Delivery Threshold (delivery_minutes > T)")
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("SR44_Quad SLA Breach Metrics by Threshold")
    axes[0].set_ylim(75, 100)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(True)

    # 3b: F1 comparison SR44_Quad vs Hybrid_Legacy across thresholds
    x_t = np.arange(len(thrs))
    axes[1].bar(x_t - 0.18, [r["f1"] for r in hyb_metrics_tw["sla_classification"]], width=0.36, color="#64748b", label="Hybrid_Legacy_Quad")
    axes[1].bar(x_t + 0.18, [r["f1"] for r in sr_metrics_tw["sla_classification"]], width=0.36, color="#22d3ee", label="SR44_Quad (Selected)")
    axes[1].set_xticks(x_t)
    axes[1].set_xticklabels([f">{t}m" for t in thrs])
    axes[1].set_ylim(75, 98)
    axes[1].set_ylabel("SLA Breach F1-Score (%)")
    axes[1].set_title("Late-Delivery Detection F1: SR44 vs. Hybrid")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y")

    # 3c: Regression Tolerance-Band Accuracy (±2, ±3, ±5, ±10 min)
    bands = ["±2 min", "±3 min", "±5 min", "±10 min"]
    sr_b = [sr_metrics_tw["regression"]["within_2m_acc"], sr_metrics_tw["regression"]["within_3m_acc"], sr_metrics_tw["regression"]["within_5m_acc"], sr_metrics_tw["regression"]["within_10m_acc"]]
    hyb_b = [hyb_metrics_tw["regression"]["within_2m_acc"], hyb_metrics_tw["regression"]["within_3m_acc"], hyb_metrics_tw["regression"]["within_5m_acc"], hyb_metrics_tw["regression"]["within_10m_acc"]]
    xb = np.arange(len(bands))
    b1 = axes[2].bar(xb - 0.18, hyb_b, width=0.36, color="#64748b", label="Hybrid_Legacy_Quad")
    b2 = axes[2].bar(xb + 0.18, sr_b, width=0.36, color="#34d399", label="SR44_Quad (Selected)")
    for b in b2:
        axes[2].text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(bands)
    axes[2].set_ylim(45, 105)
    axes[2].set_ylabel("Orders Predicted Within Tolerance (%)")
    axes[2].set_title("Regression ETA Tolerance Accuracy")
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].grid(axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "03_accuracy_precision_recall_and_regression.png", dpi=160)
    plt.close()

    # --- Plot 4: Matched Model Comparison Across All Splits ---
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    split_keys = [
        ("chrono_fold1", "test_weather", "Fold 1\n(Test Wea)"),
        ("chrono_fold2", "all", "Fold 2"),
        ("chrono_fold3_last12d", "test_weather", "Fold 3\n(Last 12d)"),
        ("busiest_10_days", "all", "Busiest\n10 Days"),
        ("stress_L_gt_12", "all", "Stress\nL > 12"),
        ("stress_L_gt_15", "all", "Stress\nL > 15"),
        ("stress_rco_gt_10", "all", "Stress\nrco > 10"),
        ("stress_day_vol_gt_1650", "all", "Stress\nVol>1650"),
    ]
    comp_models = [
        ("SR44_Quad", "SR44_Quad (Selected, 44p)", "#22c55e"),
        ("SR44_Quad_PlusGBM", "SR44 + Residual GBM", "#38bdf8"),
        ("SR44_Hinge10", "SR44 Hinge(10)", "#a78bfa"),
        ("Hybrid_Legacy_Quad", "Preserved Hybrid (209p+GBM)", "#f59e0b"),
        ("SR44_Quad_NoRCO", "SR44 without rco (Ablation)", "#f43f5e"),
    ]
    xs = np.arange(len(split_keys))
    bw = 0.16
    for i, (mkey, mlabel, mcol) in enumerate(comp_models):
        vals = [val_rep["matched_validation"]["splits"][sk]["models"][mkey][subk]["rmse"] for sk, subk, _ in split_keys]
        ax.bar(xs + (i - 2) * bw, vals, width=bw, label=mlabel, color=mcol)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, _, lbl in split_keys])
    ax.set_ylabel("Validation RMSE (minutes — lower is better)")
    ax.set_ylim(2.5, 5.4)
    ax.set_title("Matched Same-Split Model & Ablation Comparison (Zero Leakage)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_model_comparison_splits.png", dpi=160)
    plt.close()

    # --- Plot 5: Nov 7 Busy-Day Diagnostics & Residual Checks ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9))
    fig.suptitle("PS-4 Busy-Day Surge Diagnostics (Nov 7 Predictions Only) & OOF Residual Audits", fontsize=13.5, fontweight="bold", y=0.98)

    # 5a: Test daily volume & mean prediction
    days = [r["date"][5:] for r in busy_rep["by_day_summary"]]
    ords = [r["orders"] for r in busy_rep["by_day_summary"]]
    sr_m = [r["sr44_quad_mean"] for r in busy_rep["by_day_summary"]]
    hy_m = [r["hybrid_legacy_mean"] for r in busy_rep["by_day_summary"]]
    xd = np.arange(len(days))
    bar_cols = ["#f43f5e" if d == "11-07" else "#334155" for d in days]
    axes[0, 0].bar(xd, ords, color=bar_cols, alpha=0.85, label="Daily Orders")
    axes[0, 0].axhline(1926, color="#facc15", linestyle="--", linewidth=1.2, label="Train Max Day (1,926)")
    ax2 = axes[0, 0].twinx()
    ax2.plot(xd, sr_m, marker="o", color="#22d3ee", linewidth=2.2, label="SR44_Quad Mean Pred")
    ax2.plot(xd, hy_m, marker="s", color="#fb923c", linewidth=1.8, linestyle="--", label="Hybrid_Legacy Mean Pred")
    axes[0, 0].set_xticks(xd); axes[0, 0].set_xticklabels(days, rotation=40, ha="right")
    axes[0, 0].set_ylabel("Daily Orders"); ax2.set_ylabel("Mean Predicted Delivery (min)", color="#22d3ee")
    axes[0, 0].set_title("Test Period Daily Orders vs. Mean Predictions")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8)
    ax2.legend(loc="upper right", frameon=False, fontsize=8)

    # 5b: Out-of-support slice predictions
    slices = [("Nov 7 All\n(n=3,162)", "nov7_all"), ("L > 22\n(n=133)", "L_gt_22"), ("rco > 24\n(n=145)", "rco_gt_24"), ("Both >Max\n(n=52)", "both_L22_rco24")]
    smodels = [("p_sr44_quad", "SR44_Quad", "#22c55e"), ("p_sr44_c18", "QuadC1Cap18", "#38bdf8"), ("p_sr44_hinge10", "Hinge10", "#a78bfa"), ("p_hybrid_legacy", "Hybrid_Legacy", "#f59e0b"), ("p_sr44_linear", "Linear L", "#f43f5e")]
    xsp = np.arange(len(slices))
    for i, (mk, ml, mc) in enumerate(smodels):
        vals = [busy_rep["slice_predictions"][sk][mk]["mean"] for _, sk in slices]
        axes[0, 1].bar(xsp + (i - 2) * 0.16, vals, width=0.16, label=ml, color=mc)
    axes[0, 1].set_xticks(xsp); axes[0, 1].set_xticklabels([lbl for lbl, _ in slices])
    axes[0, 1].set_ylabel("Mean Predicted Minutes (Diagnostic Only)")
    axes[0, 1].set_title("Out-of-Support Extrapolation Envelope on Nov 7")
    axes[0, 1].legend(frameon=False, fontsize=8, ncol=2)
    axes[0, 1].grid(axis="y")

    # 5c: OOF Residual histogram
    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    axes[1, 0].bar(centers, hist_counts, width=0.9, color="#38bdf8", alpha=0.85)
    axes[1, 0].axvline(0, color="#22c55e", linestyle="--", linewidth=1.3)
    axes[1, 0].set_title(f"SR44_Quad OOF Residual Distribution (skew={payload['residual_hist']['skew']}, kurt={payload['residual_hist']['kurtosis']})")
    axes[1, 0].set_xlabel("Residual: y_true - y_pred (minutes)")
    axes[1, 0].set_ylabel("Order Count")
    axes[1, 0].grid(axis="y")

    # 5d: Mean OOF residual ± 1.96 SE by exact L
    l_x = [r["L"] for r in res_by_L]
    l_m = [r["mean"] for r in res_by_L]
    l_e = [1.96 * r["se"] for r in res_by_L]
    axes[1, 1].errorbar(l_x, l_m, yerr=l_e, fmt="o-", color="#34d399", ecolor="#94a3b8", capsize=3)
    axes[1, 1].axhline(0, color="#f43f5e", linestyle="--", linewidth=1.2)
    axes[1, 1].set_title("OOF Residual Bias ± 95% CI Across Hub Load (L = 0..22)")
    axes[1, 1].set_xlabel("Hub 30-Min Prior Arrival Count (L)")
    axes[1, 1].set_ylabel("Mean Residual y - pred (min)")
    axes[1, 1].set_ylim(-3.5, 3.5)
    axes[1, 1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(PLOTS_DIR / "05_busy_day_and_residuals.png", dpi=160)
    plt.close()

    # --- Plot 6: Judge Evaluation Scorecard (Official Rules & Efficiency Headroom) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    fig.suptitle("Hackathon Judge Evaluation Criteria & Efficiency Headroom (RULES.md)", fontsize=13.5, fontweight="bold", y=0.98)

    # 6a: Model size vs limit (log scale)
    size_names = ["SR44_Quad\n(Selected)", "Hybrid_Legacy\n(Old)", "1.00× Limit\n(5 MB)", "0.90× Limit\n(50 MB)"]
    size_mb = [val_rep["final_package_verification"]["model_size_mb"], 0.464, 5.0, 50.0]
    bars = axes[0].bar(size_names, size_mb, color=["#22c55e", "#f59e0b", "#38bdf8", "#64748b"])
    axes[0].set_yscale("log")
    for b, v in zip(bars, size_mb):
        axes[0].text(b.get_x() + b.get_width()/2, v * 1.25, f"{v:.4f} MB" if v < 0.01 else f"{v:.2f} MB", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_ylabel("Model Artifact Size (MB, log scale)")
    axes[0].set_title("Model Size vs. Efficiency Multiplier Limits")
    axes[0].set_ylim(0.001, 200)
    axes[0].grid(axis="y")

    # 6b: Cold-start inference time vs limit
    t_med = val_rep["final_package_verification"]["cold_start_median_s"]
    t_max = val_rep["final_package_verification"]["cold_start_max_s"]
    t_names = ["SR44 Median\n(Py 3.14)", "SR44 Max\n(Py 3.14)", "1.00× Limit\n(10 s)", "0.90× Limit\n(60 s)"]
    t_vals = [t_med, t_max, 10.0, 60.0]
    bars = axes[1].bar(t_names, t_vals, color=["#22c55e", "#34d399", "#38bdf8", "#64748b"])
    for b, v in zip(bars, t_vals):
        axes[1].text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.2f} s", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_ylabel("Full-Test Inference Runtime (seconds)")
    axes[1].set_title("Cold-Start Runtime vs. 1.00× Multiplier Limit")
    axes[1].set_ylim(0, 70)
    axes[1].grid(axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(PLOTS_DIR / "06_judge_evaluation_scorecard.png", dpi=160)
    plt.close()

    print("All 6 static plots written to", PLOTS_DIR)


if __name__ == "__main__":
    main()
