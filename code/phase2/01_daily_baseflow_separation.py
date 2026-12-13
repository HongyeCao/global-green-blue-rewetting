#!/usr/bin/env python3
"""
Phase 2 — Module 1: Daily Baseflow / Quickflow Separation & Physical Re-Verification of H1–H3
(`src/phase2/01_daily_baseflow_separation.py`)

Strict Data Isolation:
  - Streams Caravan v1.5 daily NetCDF timeseries directly from Zenodo (`Caravan-nc.tar.xz`)
    in memory for the 4,638 panel gauges (matching `src/ingest/03_fetch_caravan_streamflow.py`),
    caching the resulting monthly baseflow panel at:
      `data/processed/caravan_monthly_baseflow_panel.parquet`

Methodological Protocol:
  1. Daily Gap & Boundary Handling:
     - Daily streamflow `Q_daily (mm/d)` placed on a contiguous calendar-day grid (1978-01-01..2024-12-31);
       negative values `< 0` set to `NaN`.
     - Internal short gaps `<= 3` days linearly interpolated prior to digital filtering, then original `NaN`
       mask strictly restored after filtering.
     - Gaps `> 3` days split the record into independent contiguous blocks; blocks `< 60` days are set to `NaN`,
       and blocks `>= 60` days receive 30-day mirror reflection padding at both ends to prevent filter warm-up drift.
  2. Dual Orthogonal Digital Filters (strictly enforcing `0 <= Q_base[t] <= Q_daily[t]`):
     - (a) Eckhardt two-parameter recursive digital filter:
           `Q_b[t] = ((1 - BFI_max) * a * Q_b[t-1] + (1 - a) * BFI_max * Q[t]) / (1 - a * BFI_max)`
           Primary: `a = 0.98, BFI_max = 0.80`; Sensitivity: `a = 0.98, BFI_max = 0.50`.
     - (b) Lyne–Hollick one-parameter three-pass (Forward–Backward–Forward, zero phase shift) filter:
           `alpha = 0.925`.
  3. Monthly Aggregation (`valid_days >= 25` strictly required):
     - `Q_base_mm`, `Q_quick_mm = Q_obs_mm - Q_base_mm`, `BFI_mo = Q_base_mm / Q_obs_mm` (`NaN` if `Q_obs_mm <= 0.1 mm`).
  4. Physical Re-Verification Tests (5x5 deg cluster-robust SE_cl5, df = G - 1, two-sided p_cl5):
     - Test 1A: H1 storm-pulse sawtooth origin & subsurface reservoir lag hierarchy (`T_green -> T_Qquick -> T_Qtotal -> T_Qbase`).
     - Test 1B: H2 selective baseflow starvation under nonlinear rainfall purge (`ns(P, 4 df) + 1/P + Basin FE + InitCtrl`).
     - Test 1C: H3a 40-year (1985–2004 vs. 2005–2024) exact additive runoff-ratio erosion (`Delta(Q_total/P) = Delta(Q_base/P) + Delta(Q_quick/P)`).
"""

from __future__ import annotations

import concurrent.futures
import io
import logging
import sys
import tarfile
import threading
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
import requests
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE2 = PROJECT_ROOT / "outputs" / "phase2"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase2_01_daily_baseflow_separation.log"

PARQUET_OUT = PROC_DIR / "caravan_monthly_baseflow_panel.parquet"
EVENTS_BF_OUT = PROC_DIR / "events_panel_a_caravan_baseflow.csv"

# Contiguous daily calendar grid (1978-01-01 .. 2024-12-31; 1978-1979 provides pre-1980 spin-up)
DAY_ORIGIN = pd.Timestamp("1978-01-01")
DAY_END = pd.Timestamp("2024-12-31")
DAILY_INDEX = pd.date_range(DAY_ORIGIN, DAY_END, freq="D")
N_DAYS_GRID = len(DAILY_INDEX)

TARGET_START = pd.Timestamp("1980-01-01")
TARGET_END = pd.Timestamp("2024-12-01")
MONTHLY_INDEX = pd.date_range(TARGET_START, TARGET_END, freq="MS")  # 540 months
N_MONTHS = len(MONTHLY_INDEX)
DAYS_IN_MONTH_ARR = MONTHLY_INDEX.days_in_month.to_numpy(dtype=np.float64)

IDX_1980_DAY = int((TARGET_START - DAY_ORIGIN).days)
DAILY_1980_2024 = DAILY_INDEX[IDX_1980_DAY:]
YM_OF_DAY_1980 = (
    (DAILY_1980_2024.year.to_numpy(dtype=np.int64) - 1980) * 12
    + (DAILY_1980_2024.month.to_numpy(dtype=np.int64) - 1)
)

MAX_REC_MONTHS = 24


# ===========================================================================
# Logging & Statistical Primitives (Exact Match to Phase 1 Production)
# ===========================================================================
def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_bf")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def winsorize_1_99(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    fin = vals[np.isfinite(vals)]
    if len(fin) < 20:
        return vals
    lo, hi = np.percentile(fin, [1.0, 99.0])
    return vals.clip(lower=float(lo), upper=float(hi))


def fe_ols_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "cluster_5deg",
    fe_col: Optional[str] = None,
    min_obs: int = 20,
    min_clusters: int = 5,
) -> Optional[Dict[str, object]]:
    """
    Exact Frisch-Waugh-Lovell fixed-effects OLS with Liang-Zeger 5x5 deg spatial
    cluster-robust variance estimator and finite-cluster small-sample correction (df = G - 1).
    """
    req = [y_col, cluster_col] + list(x_cols) + ([fe_col] if fe_col else [])
    req_unique = list(dict.fromkeys(req))
    for c in req_unique:
        if c not in df.columns:
            return None

    sub = df[req_unique].copy()
    for c in [y_col] + list(x_cols):
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub = sub[np.isfinite(sub[c])]
    sub = sub.dropna(subset=req_unique)
    if len(sub) < min_obs:
        return None

    if fe_col is not None:
        fe_counts = sub.groupby(fe_col)[y_col].transform("count")
        sub = sub[fe_counts >= 2].copy()
        if len(sub) < min_obs:
            return None
        n_fe = int(sub[fe_col].nunique())
        y_raw = sub[y_col].to_numpy(dtype=np.float64)
        y_tilde = y_raw - sub.groupby(fe_col)[y_col].transform("mean").to_numpy(dtype=np.float64)
        if len(x_cols) == 0:
            return None
        X_raw = sub[x_cols].to_numpy(dtype=np.float64)
        X_means = sub.groupby(fe_col)[x_cols].transform("mean").to_numpy(dtype=np.float64)
        X_tilde = X_raw - X_means
        param_names = list(x_cols)
    else:
        n_fe = 0
        y_raw = sub[y_col].to_numpy(dtype=np.float64)
        y_tilde = y_raw.copy()
        if len(x_cols) > 0:
            X_raw = sub[x_cols].to_numpy(dtype=np.float64)
            X_tilde = np.column_stack([np.ones(len(sub), dtype=np.float64), X_raw])
            param_names = ["const"] + list(x_cols)
        else:
            X_raw = np.empty((len(sub), 0), dtype=np.float64)
            X_tilde = np.ones((len(sub), 1), dtype=np.float64)
            param_names = ["const"]

    col_norms = np.linalg.norm(X_tilde, axis=0)
    focal_name = x_cols[0] if len(x_cols) > 0 else "const"
    focal_idx_init = param_names.index(focal_name)
    if col_norms[focal_idx_init] < 1e-10:
        return None

    keep_mask = col_norms >= 1e-10
    if not np.all(keep_mask):
        X_tilde = X_tilde[:, keep_mask]
        param_names = [p for p, km in zip(param_names, keep_mask) if km]

    n_obs, k_params = X_tilde.shape
    clusters = sub[cluster_col].to_numpy()
    uniq_cl, cl_inv = np.unique(clusters, return_inverse=True)
    n_cl = len(uniq_cl)
    df_resid = n_obs - k_params - n_fe
    if n_cl < min_clusters or df_resid <= 2:
        return None

    scales = np.linalg.norm(X_tilde, axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    X_sc = X_tilde / scales[None, :]

    beta_sc, _, rank_x, _ = np.linalg.lstsq(X_sc, y_tilde, rcond=1e-10)
    beta = beta_sc / scales
    resid = y_tilde - X_tilde @ beta

    xe = X_tilde * resid[:, None]
    S = np.zeros((n_cl, k_params), dtype=np.float64)
    np.add.at(S, cl_inv, xe)
    meat_sc = (S / scales[None, :]).T @ (S / scales[None, :])
    xtx_inv_sc = np.linalg.pinv(X_sc.T @ X_sc, rcond=1e-10)

    df_eff = max(n_obs - int(rank_x) - n_fe, 1)
    adj = (n_cl / float(n_cl - 1)) * ((n_obs - 1) / float(df_eff))
    vcov_sc = adj * (xtx_inv_sc @ meat_sc @ xtx_inv_sc)
    vcov = vcov_sc / np.outer(scales, scales)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    with np.errstate(invalid="ignore", divide="ignore"):
        t_stats = np.where(se > 1e-14, beta / se, np.nan)
        p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df=n_cl - 1)

    ss_res = float(np.dot(resid, resid))
    yc = y_tilde - np.mean(y_tilde)
    ss_tot = float(np.dot(yc, yc))
    r2_within = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan

    y_sd = float(np.std(y_raw, ddof=1)) if len(y_raw) > 1 else np.nan
    coefs = {}
    for idx, pname in enumerate(param_names):
        if pname == "const":
            b_std = np.nan
            se_std = np.nan
        else:
            x_idx = x_cols.index(pname)
            x_sd = float(np.std(X_raw[:, x_idx], ddof=1))
            ratio_sd = (x_sd / y_sd) if (np.isfinite(y_sd) and y_sd > 1e-12) else np.nan
            b_std = float(beta[idx] * ratio_sd) if np.isfinite(ratio_sd) else np.nan
            se_std = float(se[idx] * ratio_sd) if np.isfinite(ratio_sd) else np.nan
        coefs[pname] = {
            "beta": float(beta[idx]),
            "se_cl5": float(se[idx]),
            "beta_std": b_std,
            "se_std_cl5": se_std,
            "t_cl5": float(t_stats[idx]),
            "p_cl5": float(p_vals[idx]),
        }

    return {
        "n_obs": n_obs,
        "n_fe": n_fe,
        "n_clusters_5deg": n_cl,
        "df_resid": df_eff,
        "r2_within": r2_within,
        "y_mean": float(np.mean(y_raw)),
        "y_sd": y_sd,
        "coefs": coefs,
    }


def cluster_mean_stats(
    df: pd.DataFrame,
    col: str,
    equal_cluster5deg: bool = False,
) -> Optional[Dict[str, float]]:
    d = df[["basin_id", "cluster_5deg", col]].copy()
    d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna()
    if len(d) < 15:
        return None
    n_ev = len(d)
    n_bas = int(d["basin_id"].nunique())

    if not equal_cluster5deg:
        res = fe_ols_cluster(d, col, [], cluster_col="cluster_5deg", fe_col=None, min_obs=15)
        if res is None:
            return None
        c0 = res["coefs"]["const"]
        vals = d[col].to_numpy(dtype=np.float64)
        n_cl = int(res["n_clusters_5deg"])
    else:
        b_df = d.groupby(["cluster_5deg", "basin_id"], as_index=False)[col].mean()
        c_df = b_df.groupby("cluster_5deg", as_index=False)[col].mean()
        if len(c_df) < 5:
            return None
        res = fe_ols_cluster(c_df, col, [], cluster_col="cluster_5deg", fe_col=None, min_obs=5)
        if res is None:
            return None
        c0 = res["coefs"]["const"]
        vals = c_df[col].to_numpy(dtype=np.float64)
        n_cl = int(res["n_clusters_5deg"])

    nz = vals[vals != 0.0]
    p_wilc = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else np.nan
    return {
        "n_events": n_ev,
        "n_basins": n_bas,
        "n_clusters_5deg": n_cl,
        "mean": float(c0["beta"]),
        "se_cl5": float(c0["se_cl5"]),
        "t_cl5": float(c0["t_cl5"]),
        "p_cl5": float(c0["p_cl5"]),
        "median": float(np.median(vals)),
        "p25": float(np.percentile(vals, 25)),
        "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)),
        "pct_pos": float(np.mean(vals > 0.0) * 100.0),
        "pct_zero": float(np.mean(vals == 0.0) * 100.0),
        "pct_neg": float(np.mean(vals < 0.0) * 100.0),
        "p_wilcoxon": p_wilc,
    }


# ===========================================================================
# Daily Digital Baseflow Filters (Eckhardt 2-Param & Lyne-Hollick 3-Pass)
# ===========================================================================
def eckhardt_filter_1d(q_arr: np.ndarray, a: float = 0.98, bfi_max: float = 0.80) -> np.ndarray:
    """
    Eckhardt (2005) two-parameter recursive digital filter on a gap-free >=60-day
    (mirror-padded) non-negative daily streamflow vector, strictly clamped to [0, Q[t]].
    """
    denom = 1.0 - a * bfi_max
    c1 = ((1.0 - bfi_max) * a) / denom
    c2 = ((1.0 - a) * bfi_max) / denom

    ql = q_arr.tolist()
    n = len(ql)
    qb = [0.0] * n
    init_v = float(np.percentile(q_arr[:30], 25))
    prev = init_v if init_v < ql[0] else ql[0]
    if prev < 0.0:
        prev = 0.0
    qb[0] = prev

    for t in range(1, n):
        qt = ql[t]
        val = c1 * prev + c2 * qt
        if val > qt:
            val = qt
        elif val < 0.0:
            val = 0.0
        qb[t] = val
        prev = val
    return np.asarray(qb, dtype=np.float64)


def _lyne_hollick_single_pass_list(yl: List[float], alpha: float = 0.925) -> List[float]:
    """
    Single pass of the Lyne & Hollick (1979) / Nathan & McMahon (1990) / Ladson et al. (2013)
    quickflow filter returning baseflow `qb[t] = y[t] - qf[t]` strictly clamped to `[0, y[t]]`.
    """
    n = len(yl)
    c_diff = 0.5 * (1.0 + alpha)
    qb = [0.0] * n
    qf_prev = 0.0
    y_prev = yl[0]
    qb[0] = y_prev

    for t in range(1, n):
        yt = yl[t]
        qf = alpha * qf_prev + c_diff * (yt - y_prev)
        if qf <= 0.0:
            qf = 0.0
            qb[t] = yt
        elif qf >= yt:
            qf = yt
            qb[t] = 0.0
        else:
            qb[t] = yt - qf
        qf_prev = qf
        y_prev = yt
    return qb


def lyne_hollick_3pass_1d(q_arr: np.ndarray, alpha: float = 0.925) -> np.ndarray:
    """
    Three-pass (Forward -> Backward -> Forward) Lyne-Hollick digital filter eliminating phase shift.
    By induction across passes: 0 <= qb_pass3[t] <= qb_pass2[t] <= qb_pass1[t] <= Q[t].
    """
    ql = q_arr.tolist()
    pass1 = _lyne_hollick_single_pass_list(ql, alpha=alpha)
    pass1_rev = pass1[::-1]
    pass2_rev = _lyne_hollick_single_pass_list(pass1_rev, alpha=alpha)
    pass2 = pass2_rev[::-1]
    pass3 = _lyne_hollick_single_pass_list(pass2, alpha=alpha)
    return np.asarray(pass3, dtype=np.float64)


def process_gauge_daily_nc_worker(args: Tuple[str, bytes]) -> Optional[Tuple[str, Dict[str, np.ndarray], Dict[str, int]]]:
    """
    Worker function executed in ProcessPoolExecutor:
      1. Places daily streamflow (mm/d) on contiguous calendar grid 1978-01-01..2024-12-31 (`<0 -> NaN`).
      2. Linearly interpolates internal short gaps `<= 3` days; splits on `> 3` day gaps.
      3. Drops blocks `< 60` days (`-> NaN`); pads blocks `>= 60` days with 30-day mirror reflection at both ends.
      4. Runs Eckhardt (0.98, 0.80), Eckhardt (0.98, 0.50), and Lyne-Hollick 3-pass (0.925).
      5. Restores original `NaN` mask and aggregates to 1980-01..2024-12 monthly panel (`valid_days >= 25`).
    """
    gid, raw_bytes = args
    with nc4.Dataset("inmem.nc", mode="r", memory=raw_bytes) as ds:
        if "streamflow" not in ds.variables or "date" not in ds.variables:
            return None
        d_var = ds.variables["date"]
        d_raw = np.asarray(d_var[:], dtype=np.int64)
        d_units = getattr(d_var, "units", "days since 1950-01-01 00:00:00")
        q_var = ds.variables["streamflow"]
        q_raw = q_var[:]
        q_arr = np.ma.filled(q_raw, np.nan).astype(np.float64) if np.ma.isMaskedArray(q_raw) else np.asarray(q_raw, dtype=np.float64)

    q_arr = np.where(np.isfinite(q_arr) & (q_arr >= 0.0), q_arr, np.nan)
    base_str = d_units.lower().split("since", 1)[1].strip() if "since" in d_units.lower() else "1950-01-01"
    base_ts = pd.Timestamp(base_str).tz_localize(None)
    day_offset = int((base_ts - DAY_ORIGIN).days)
    grid_idx = d_raw + day_offset

    in_grid = (grid_idx >= 0) & (grid_idx < N_DAYS_GRID)
    if not np.any(in_grid):
        return None

    q_grid = np.full(N_DAYS_GRID, np.nan, dtype=np.float64)
    q_grid[grid_idx[in_grid]] = q_arr[in_grid]
    orig_valid = np.isfinite(q_grid)

    v_idx = np.flatnonzero(orig_valid)
    q_work = q_grid.copy()
    n_short_interp_days = 0
    if len(v_idx) >= 2:
        gaps = np.diff(v_idx) - 1
        short_k = np.flatnonzero((gaps >= 1) & (gaps <= 3))
        for k in short_k:
            i0 = int(v_idx[k])
            i1 = int(v_idx[k + 1])
            span = i1 - i0
            q0 = q_work[i0]
            dq = q_work[i1] - q0
            for step in range(1, span):
                q_work[i0 + step] = q0 + (step / float(span)) * dq
            n_short_interp_days += (span - 1)

    is_fin = np.isfinite(q_work)
    padded_bool = np.concatenate(([False], is_fin, [False]))
    starts = np.flatnonzero(padded_bool[1:] & ~padded_bool[:-1])
    ends = np.flatnonzero(~padded_bool[1:] & padded_bool[:-1])

    qb_eck80 = np.full(N_DAYS_GRID, np.nan, dtype=np.float64)
    qb_eck50 = np.full(N_DAYS_GRID, np.nan, dtype=np.float64)
    qb_lh925 = np.full(N_DAYS_GRID, np.nan, dtype=np.float64)

    n_blocks_kept = 0
    n_blocks_dropped_short = 0
    for s, e in zip(starts, ends):
        L_blk = int(e - s)
        if L_blk < 60:
            n_blocks_dropped_short += 1
            continue
        n_blocks_kept += 1
        blk = q_work[s:e]
        blk_pad = np.pad(blk, (30, 30), mode="reflect")
        qb_eck80[s:e] = eckhardt_filter_1d(blk_pad, a=0.98, bfi_max=0.80)[30:-30]
        qb_eck50[s:e] = eckhardt_filter_1d(blk_pad, a=0.98, bfi_max=0.50)[30:-30]
        qb_lh925[s:e] = lyne_hollick_3pass_1d(blk_pad, alpha=0.925)[30:-30]

    # Strictly restore original NaN mask and verify zero physical bound violations
    qb_eck80[~orig_valid] = np.nan
    qb_eck50[~orig_valid] = np.nan
    qb_lh925[~orig_valid] = np.nan

    fin_bf = np.isfinite(qb_eck80) & orig_valid
    n_viol_above = int(
        np.sum(qb_eck80[fin_bf] > q_grid[fin_bf] + 1e-11)
        + np.sum(qb_eck50[fin_bf] > q_grid[fin_bf] + 1e-11)
        + np.sum(qb_lh925[fin_bf] > q_grid[fin_bf] + 1e-11)
    )
    n_viol_neg = int(
        np.sum(qb_eck80[fin_bf] < -1e-11)
        + np.sum(qb_eck50[fin_bf] < -1e-11)
        + np.sum(qb_lh925[fin_bf] < -1e-11)
    )
    qb_eck80[fin_bf] = np.clip(qb_eck80[fin_bf], 0.0, q_grid[fin_bf])
    qb_eck50[fin_bf] = np.clip(qb_eck50[fin_bf], 0.0, q_grid[fin_bf])
    qb_lh925[fin_bf] = np.clip(qb_lh925[fin_bf], 0.0, q_grid[fin_bf])

    # Slice 1980-01-01 .. 2024-12-31 and aggregate to 540 monthly totals (valid_days >= 25)
    q_s = q_grid[IDX_1980_DAY:]
    b80_s = qb_eck80[IDX_1980_DAY:]
    b50_s = qb_eck50[IDX_1980_DAY:]
    blh_s = qb_lh925[IDX_1980_DAY:]

    v_mask = np.isfinite(q_s) & np.isfinite(b80_s)
    v_days = np.bincount(YM_OF_DAY_1980[v_mask], minlength=N_MONTHS).astype(np.uint8)
    keep = v_days >= 25

    out_arrs: Dict[str, np.ndarray] = {}
    for k_name in [
        "Q_obs_mm",
        "Q_base_mm",
        "Q_quick_mm",
        "BFI_mo",
        "Q_base_eck05_mm",
        "Q_quick_eck05_mm",
        "BFI_eck05_mo",
        "Q_base_lh_mm",
        "Q_quick_lh_mm",
        "BFI_lh_mo",
    ]:
        out_arrs[k_name] = np.full(N_MONTHS, np.nan, dtype=np.float32)
    out_arrs["valid_days"] = v_days

    if np.any(keep):
        ym_v = YM_OF_DAY_1980[v_mask]
        scale = DAYS_IN_MONTH_ARR[keep] / v_days[keep].astype(np.float64)

        q_sum = np.bincount(ym_v, weights=q_s[v_mask], minlength=N_MONTHS)[keep] * scale
        b80_sum = np.bincount(ym_v, weights=b80_s[v_mask], minlength=N_MONTHS)[keep] * scale
        b50_sum = np.bincount(ym_v, weights=b50_s[v_mask], minlength=N_MONTHS)[keep] * scale
        blh_sum = np.bincount(ym_v, weights=blh_s[v_mask], minlength=N_MONTHS)[keep] * scale

        b80_sum = np.clip(b80_sum, 0.0, q_sum)
        b50_sum = np.clip(b50_sum, 0.0, q_sum)
        blh_sum = np.clip(blh_sum, 0.0, q_sum)

        q80_quick = np.maximum(0.0, q_sum - b80_sum)
        q50_quick = np.maximum(0.0, q_sum - b50_sum)
        qlh_quick = np.maximum(0.0, q_sum - blh_sum)

        out_arrs["Q_obs_mm"][keep] = q_sum.astype(np.float32)
        out_arrs["Q_base_mm"][keep] = b80_sum.astype(np.float32)
        out_arrs["Q_quick_mm"][keep] = q80_quick.astype(np.float32)
        out_arrs["BFI_mo"][keep] = np.where(q_sum > 0.1, b80_sum / q_sum, np.nan).astype(np.float32)

        out_arrs["Q_base_eck05_mm"][keep] = b50_sum.astype(np.float32)
        out_arrs["Q_quick_eck05_mm"][keep] = q50_quick.astype(np.float32)
        out_arrs["BFI_eck05_mo"][keep] = np.where(q_sum > 0.1, b50_sum / q_sum, np.nan).astype(np.float32)

        out_arrs["Q_base_lh_mm"][keep] = blh_sum.astype(np.float32)
        out_arrs["Q_quick_lh_mm"][keep] = qlh_quick.astype(np.float32)
        out_arrs["BFI_lh_mo"][keep] = np.where(q_sum > 0.1, blh_sum / q_sum, np.nan).astype(np.float32)

    qc_info = {
        "short_interp_days": n_short_interp_days,
        "blocks_kept_ge60d": n_blocks_kept,
        "blocks_dropped_lt60d": n_blocks_dropped_short,
        "viol_above": n_viol_above,
        "viol_neg": n_viol_neg,
    }
    return gid, out_arrs, qc_info


# ===========================================================================
# Zenodo Caravan v1.5 Parallel HTTP Range Streamer (Reused from Step 03)
# ===========================================================================
def resolve_caravan_v15_zenodo(logger: logging.Logger) -> Tuple[str, int, str]:
    candidates: List[Tuple[float, str, int, str, str]] = []
    for u in ["https://zenodo.org/api/records/14673536", "https://zenodo.org/api/records/10968468"]:
        try:
            rec = requests.get(u, timeout=25).json()
            rec_id = str(rec.get("id"))
            ver = str(rec.get("metadata", {}).get("version", "0.0"))
            for f in rec.get("files", []):
                key = f.get("key", "")
                sz = int(f.get("size", 0))
                dl_url = f.get("links", {}).get("self", f"https://zenodo.org/api/records/{rec_id}/files/{key}/content")
                if "nc.tar" in key.lower():
                    try:
                        ver_num = float(".".join(ver.split(".")[:2]))
                    except ValueError:
                        ver_num = 1.0
                    score = (sz / 1e9) - (0.5 if ver_num >= 1.5 else 0.0)
                    candidates.append((score, dl_url, sz, rec_id, f"{key} (v{ver})"))
        except Exception as exc:
            logger.warning("Zenodo query warning for %s: %s", u, exc)

    if not candidates:
        fallback_url = "https://zenodo.org/api/records/14673536/files/Caravan-nc.tar.xz/content"
        rh = requests.get(fallback_url, headers={"Range": "bytes=0-0"}, timeout=30)
        rh.raise_for_status()
        sz = int(rh.headers["Content-Range"].split("/")[1])
        return fallback_url, sz, "14673536/Caravan-nc.tar.xz (v1.5)"

    candidates.sort(key=lambda x: x[0])
    _, best_url, best_sz, best_rec, best_label = candidates[0]
    logger.info("Resolved Caravan daily NetCDF archive: record=%s | %s | %.2f GB", best_rec, best_label, best_sz / 1e9)
    return best_url, best_sz, f"{best_rec}/{best_label}"


class ParallelRangeStream(io.RawIOBase):
    def __init__(
        self,
        url: str,
        total_size: int,
        logger: logging.Logger,
        chunk_size: int = 16 * 1024 * 1024,
        num_workers: int = 24,
        max_inflight: int = 32,
    ) -> None:
        super().__init__()
        self.url = url
        self.total_size = total_size
        self.logger = logger
        self.chunk_size = chunk_size
        self.num_chunks = (total_size + chunk_size - 1) // chunk_size
        self.max_inflight = max_inflight
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=num_workers)
        self._futures: Dict[int, concurrent.futures.Future] = {}
        self._next_submit = 0
        self._next_consume = 0
        self._cur_buf = b""
        self._cur_off = 0
        self._t0 = time.time()
        self._last_log_t = self._t0
        self._closed = False
        self._local = threading.local()
        self._fill_pipeline()

    def _get_session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._local.session = sess
        return sess

    def _fetch_chunk(self, idx: int) -> bytes:
        start = idx * self.chunk_size
        end = min(self.total_size - 1, start + self.chunk_size - 1)
        expected = end - start + 1
        for attempt in range(1, 8):
            try:
                r = self._get_session().get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(20, 120),
                )
                if r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code}")
                data = r.content
                if len(data) != expected:
                    raise IOError(f"Chunk {idx} truncated: {len(data)} != {expected}")
                return data
            except Exception as exc:
                wait_s = min(30, 2 * attempt)
                if attempt >= 3:
                    self.logger.warning("Chunk %d/%d retry %d (%s), sleeping %ds", idx, self.num_chunks, attempt, exc, wait_s)
                time.sleep(wait_s)
        raise RuntimeError(f"Chunk {idx} failed permanently")

    def _fill_pipeline(self) -> None:
        while self._next_submit < self.num_chunks and len(self._futures) < self.max_inflight:
            idx = self._next_submit
            self._futures[idx] = self._executor.submit(self._fetch_chunk, idx)
            self._next_submit += 1

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray) -> int:
        if self._closed:
            return 0
        while self._cur_off >= len(self._cur_buf):
            if self._next_consume >= self.num_chunks:
                return 0
            fut = self._futures.pop(self._next_consume)
            self._cur_buf = fut.result()
            self._cur_off = 0
            self._next_consume += 1
            self._fill_pipeline()

            now = time.time()
            if now - self._last_log_t >= 25.0:
                dl_gb = min(self.total_size, self._next_consume * self.chunk_size) / 1e9
                tot_gb = self.total_size / 1e9
                mb_s = (dl_gb * 1e3) / max(now - self._t0, 1e-3)
                self.logger.info("[Stream] %.2f / %.2f GB (%.1f%%) | %.2f MB/s", dl_gb, tot_gb, 100.0 * dl_gb / tot_gb, mb_s)
                self._last_log_t = now

        avail = len(self._cur_buf) - self._cur_off
        take = min(len(b), avail)
        b[:take] = self._cur_buf[self._cur_off : self._cur_off + take]
        self._cur_off += take
        return take

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for fut in self._futures.values():
                fut.cancel()
            self._futures.clear()
            self._executor.shutdown(wait=False)
        super().close()


def build_or_load_baseflow_parquet(target_ids: List[str], logger: logging.Logger) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """
    Build `data/processed/caravan_monthly_baseflow_panel.parquet` (4,638 gauges x 540 months,
    1980-01..2024-12) via streaming daily baseflow separation, or load from disk if already built.
    Returns `mats` dict mapping each variable to `(N_gauges, 540)` float32 array in exact `target_ids` order.
    """
    var_names = [
        "Q_obs_mm",
        "Q_base_mm",
        "Q_quick_mm",
        "BFI_mo",
        "Q_base_eck05_mm",
        "Q_quick_eck05_mm",
        "BFI_eck05_mo",
        "Q_base_lh_mm",
        "Q_quick_lh_mm",
        "BFI_lh_mo",
    ]
    n_g = len(target_ids)
    expected_rows = n_g * N_MONTHS

    if PARQUET_OUT.exists():
        logger.info("Found existing %s (%.2f MB); validating schema & row count...", PARQUET_OUT.name, PARQUET_OUT.stat().st_size / 1e6)
        df_pq = pd.read_parquet(PARQUET_OUT)
        if len(df_pq) == expected_rows and all(c in df_pq.columns for c in ["basin_id", "date", "valid_days"] + var_names):
            # Verify ordering matches target_ids x MONTHLY_INDEX
            id_map = {bid: i for i, bid in enumerate(target_ids)}
            df_pq["_gidx"] = df_pq["basin_id"].map(id_map)
            df_pq["_tidx"] = (pd.to_datetime(df_pq["date"]).dt.year - 1980) * 12 + (pd.to_datetime(df_pq["date"]).dt.month - 1)
            df_pq = df_pq.sort_values(["_gidx", "_tidx"]).reset_index(drop=True)
            mats = {vn: df_pq[vn].to_numpy(dtype=np.float32).reshape(n_g, N_MONTHS) for vn in var_names}
            mats["valid_days"] = df_pq["valid_days"].to_numpy(dtype=np.uint8).reshape(n_g, N_MONTHS)
            qc_totals = {
                "short_interp_days": -1,
                "blocks_kept_ge60d": -1,
                "blocks_dropped_lt60d": -1,
                "viol_above": int(np.nansum(mats["Q_base_mm"] > mats["Q_obs_mm"] + 1e-4)),
                "viol_neg": int(np.nansum(mats["Q_base_mm"] < -1e-4)),
            }
            logger.info("Loaded validated baseflow monthly panel from cache (%d gauges x %d months).", n_g, N_MONTHS)
            return mats, qc_totals

    target_set = set(target_ids)
    id_to_pos = {bid: i for i, bid in enumerate(target_ids)}
    mats = {vn: np.full((n_g, N_MONTHS), np.nan, dtype=np.float32) for vn in var_names}
    mats["valid_days"] = np.zeros((n_g, N_MONTHS), dtype=np.uint8)

    qc_totals = {
        "short_interp_days": 0,
        "blocks_kept_ge60d": 0,
        "blocks_dropped_lt60d": 0,
        "viol_above": 0,
        "viol_neg": 0,
    }

    url, total_sz, label = resolve_caravan_v15_zenodo(logger)
    mode = "r|xz" if ".xz" in url.lower() or ".xz" in label.lower() else "r|gz"

    raw_stream = ParallelRangeStream(url, total_sz, logger, chunk_size=16 * 1024 * 1024, num_workers=24, max_inflight=32)
    buf_stream = io.BufferedReader(raw_stream, buffer_size=4 * 1024 * 1024)

    n_matched = 0
    pending_futs: List[concurrent.futures.Future] = []

    def _drain_completed(force_all: bool = False) -> None:
        nonlocal n_matched, pending_futs
        still_running = []
        for fut in pending_futs:
            if force_all or fut.done():
                res = fut.result()
                if res is not None:
                    gid_r, arr_dict, qc_d = res
                    pos = id_to_pos[gid_r]
                    for vn in var_names:
                        mats[vn][pos] = arr_dict[vn]
                    mats["valid_days"][pos] = arr_dict["valid_days"]
                    for kq, vq in qc_d.items():
                        qc_totals[kq] += int(vq)
                    n_matched += 1
                    if n_matched % 500 == 0:
                        logger.info("Filtered & aggregated %d / %d panel gauges...", n_matched, n_g)
            else:
                still_running.append(fut)
        pending_futs = still_running

    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            with tarfile.open(fileobj=buf_stream, mode=mode) as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    mname = member.name.replace("\\", "/")
                    if "/timeseries/netcdf/" not in mname and not mname.startswith("timeseries/netcdf/"):
                        continue
                    if not mname.endswith(".nc"):
                        continue
                    gid = Path(mname).stem
                    if gid not in target_set:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    nc_bytes = fobj.read()
                    pending_futs.append(pool.submit(process_gauge_daily_nc_worker, (gid, nc_bytes)))
                    if len(pending_futs) >= 64:
                        _drain_completed(force_all=False)
                    if n_matched + len(pending_futs) >= n_g:
                        # Check if all target gauges have been submitted
                        pass
            _drain_completed(force_all=True)
    finally:
        buf_stream.close()
        raw_stream.close()

    logger.info(
        "Completed daily baseflow separation for %d / %d gauges | QC: short_interp_days=%d, blocks_ge60d=%d, blocks_lt60d_dropped=%d, viol_above=%d, viol_neg=%d",
        n_matched,
        n_g,
        qc_totals["short_interp_days"],
        qc_totals["blocks_kept_ge60d"],
        qc_totals["blocks_dropped_lt60d"],
        qc_totals["viol_above"],
        qc_totals["viol_neg"],
    )
    if n_matched < n_g:
        raise RuntimeError(f"Matched only {n_matched} / {n_g} target Caravan gauges from daily archive!")

    # Assemble tidy Parquet table (4,638 x 540 = 2,504,520 rows)
    date_strs = MONTHLY_INDEX.strftime("%Y-%m-%d").to_numpy()
    df_out = pd.DataFrame(
        {
            "basin_id": np.repeat(np.asarray(target_ids, dtype=object), N_MONTHS),
            "date": np.tile(date_strs, n_g),
            "valid_days": mats["valid_days"].ravel(),
        }
    )
    for vn in var_names:
        df_out[vn] = mats[vn].ravel()

    df_out.to_parquet(PARQUET_OUT, index=False, compression="snappy")
    logger.info("Saved monthly baseflow panel -> %s (%.2f MB, %d rows)", PARQUET_OUT.name, PARQUET_OUT.stat().st_size / 1e6, len(df_out))
    return mats, qc_totals


# ===========================================================================
# Anomaly, Recovery Lag & Deficit Helpers (Exact Phase 1 Parity)
# ===========================================================================
def compute_anomalies_dual(
    mat_bt: np.ndarray,
    times: pd.DatetimeIndex,
    base_start_yr: int = 2001,
    base_end_yr: int = 2010,
    min_valid_mo: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_det = np.full((n_b, n_t), np.nan, dtype=np.float32)
    z_not = np.full((n_b, n_t), np.nan, dtype=np.float32)

    x_all = np.arange(n_t, dtype=np.float64)
    months = times.month.to_numpy(dtype=np.int32)
    years = times.year.to_numpy(dtype=np.int32)
    in_base = (years >= base_start_yr) & (years <= base_end_yr)

    detrended = np.full((n_b, n_t), np.nan, dtype=np.float64)
    for b in range(n_b):
        yb = y[b]
        fin = np.isfinite(yb)
        if int(fin.sum()) < min_valid_mo:
            continue
        xm = x_all[fin]
        ym = yb[fin]
        xm_c = xm - xm.mean()
        ym_c = ym - ym.mean()
        sxx = float(np.dot(xm_c, xm_c))
        if sxx > 1e-12:
            slope = float(np.dot(xm_c, ym_c) / sxx)
            detrended[b, fin] = ym - slope * xm_c

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_idx = np.where(months == mo)[0]
            b_idx = np.where((months == mo) & in_base)[0]
            if m_idx.size < 3:
                continue

            sub_d = detrended[:, m_idx]
            cnt_d = np.isfinite(sub_d).sum(axis=1)
            mu_d = np.nanmean(sub_d, axis=1)
            sd_d = np.nanstd(sub_d, axis=1, ddof=1)
            ok_d = (cnt_d >= 4) & np.isfinite(sd_d) & (sd_d > 1e-6)
            z_det[:, m_idx] = np.where(ok_d[:, None], (sub_d - mu_d[:, None]) / sd_d[:, None], np.nan).astype(np.float32)

            sub_raw_all = y[:, m_idx]
            sub_raw_base = y[:, b_idx] if b_idx.size >= 3 else sub_raw_all
            cnt_b = np.isfinite(sub_raw_base).sum(axis=1)
            mu_b = np.nanmean(sub_raw_base, axis=1)
            sd_b = np.nanstd(sub_raw_base, axis=1, ddof=1)

            cnt_full = np.isfinite(sub_raw_all).sum(axis=1)
            mu_full = np.nanmean(sub_raw_all, axis=1)
            sd_full = np.nanstd(sub_raw_all, axis=1, ddof=1)

            use_base = (cnt_b >= 4) & np.isfinite(sd_b) & (sd_b > 1e-6)
            use_full = (~use_base) & (cnt_full >= 5) & np.isfinite(sd_full) & (sd_full > 1e-6)
            mu_use = np.where(use_base, mu_b, np.where(use_full, mu_full, np.nan))
            sd_use = np.where(use_base, sd_b, np.where(use_full, sd_full, np.nan))
            ok_n = np.isfinite(mu_use) & np.isfinite(sd_use) & (sd_use > 1e-6)
            z_not[:, m_idx] = np.where(ok_n[:, None], (sub_raw_all - mu_use[:, None]) / sd_use[:, None], np.nan).astype(np.float32)

    return z_det, z_not


def compute_epoch_local_z(
    mat_bt: np.ndarray,
    times: pd.DatetimeIndex,
    ep_start_yr: int,
    ep_end_yr: int,
    min_yr_per_mo: int = 4,
) -> np.ndarray:
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_loc = np.full((n_b, n_t), np.nan, dtype=np.float32)
    months = times.month.to_numpy(dtype=np.int32)
    years = times.year.to_numpy(dtype=np.int32)
    in_ep = (years >= ep_start_yr) & (years <= ep_end_yr)

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_all = np.where(months == mo)[0]
            m_ep = np.where((months == mo) & in_ep)[0]
            if m_ep.size < min_yr_per_mo:
                continue
            sub_ep = y[:, m_ep]
            cnt = np.isfinite(sub_ep).sum(axis=1)
            mu = np.nanmean(sub_ep, axis=1)
            sd = np.nanstd(sub_ep, axis=1, ddof=1)
            ok = (cnt >= min_yr_per_mo) & np.isfinite(sd) & (sd > 1e-6)
            sub_all = y[:, m_all]
            z_loc[:, m_all] = np.where(ok[:, None], (sub_all - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
    return z_loc


def get_active_gs_mask_12(gpp_1d: np.ndarray, months: np.ndarray) -> np.ndarray:
    clim = np.full(12, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for mo in range(1, 13):
            vals = gpp_1d[months == mo]
            if np.isfinite(vals).any():
                clim[mo - 1] = float(np.nanmean(vals))
    if not np.isfinite(clim).any():
        return np.ones(12, dtype=bool)
    peak = float(np.nanmax(clim))
    if peak <= 0.0:
        return np.ones(12, dtype=bool)
    gs = np.isfinite(clim) & (clim >= 0.20 * peak) & (clim >= 10.0)
    if int(gs.sum()) < 3:
        gs = np.isfinite(clim) & (clim >= 0.20 * peak)
    if int(gs.sum()) == 0:
        gs = np.ones(12, dtype=bool)
    return gs


def calendar_clim_12(arr_1d: np.ndarray, months_1d: np.ndarray) -> np.ndarray:
    c = np.full(12, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for mo in range(1, 13):
            v = arr_1d[months_1d == mo]
            if np.isfinite(v).any():
                c[mo - 1] = float(np.nanmean(v))
    return c


def lag_discrete_all00(z_1d: np.ndarray, t_end: int, k_avail: int, max_cap: int = MAX_REC_MONTHS) -> float:
    if k_avail < 0:
        return np.nan
    n_valid = 0
    for k in range(0, min(k_avail, max_cap) + 1):
        val = z_1d[t_end + k]
        if np.isfinite(val):
            n_valid += 1
            if val >= 0.0:
                return float(k)
    if n_valid < 3:
        return np.nan
    if k_avail >= max_cap:
        return float(max_cap)
    return np.nan


def lag_submonthly_interp(z_1d: np.ndarray, t_end: int, k_avail: int, max_cap: int = MAX_REC_MONTHS) -> float:
    if k_avail < 0:
        return np.nan
    n_valid = 0
    for k in range(0, min(k_avail, max_cap) + 1):
        zk = float(z_1d[t_end + k])
        if np.isfinite(zk):
            n_valid += 1
            if zk >= 0.0:
                if k == 0:
                    if t_end >= 1:
                        zm1 = float(z_1d[t_end - 1])
                        if np.isfinite(zm1) and zm1 < 0.0:
                            denom = zk - zm1
                            return float(-1.0 + (-zm1) / denom) if denom > 1e-12 else 0.0
                    return 0.0
                for kp in range(k - 1, -1, -1):
                    zkp = float(z_1d[t_end + kp])
                    if np.isfinite(zkp) and zkp < 0.0:
                        denom = zk - zkp
                        frac = (-zkp) / denom if denom > 1e-12 else 1.0
                        return float(kp + (k - kp) * frac)
                return float(k)
    if n_valid < 3:
        return np.nan
    if k_avail >= max_cap:
        return float(max_cap)
    return np.nan


def lag_sustained_2m(z_1d: np.ndarray, t_end: int, k_avail: int, n_t: int, max_cap: int = MAX_REC_MONTHS) -> float:
    if k_avail < 2:
        return np.nan
    k_max_start = min(k_avail, max_cap)
    n_pairs_checked = 0
    for k in range(1, k_max_start + 1):
        i0 = t_end + k
        i1 = t_end + k + 1
        if i1 >= n_t or k + 1 > k_avail + (1 if k_avail >= max_cap and i1 < n_t else 0):
            if k + 1 > k_avail:
                break
        z0 = float(z_1d[i0])
        z1 = float(z_1d[i1])
        if np.isfinite(z0) and np.isfinite(z1):
            n_pairs_checked += 1
            if z0 >= 0.0 and z1 >= 0.0:
                return float(k)
    if n_pairs_checked < 2:
        return np.nan
    if k_avail >= max_cap:
        return float(max_cap)
    return np.nan


def deficit_6m(z_1d: np.ndarray, t_end: int, k_avail: int) -> float:
    if k_avail < 6:
        return np.nan
    seg = z_1d[t_end + 1 : t_end + 7]
    fin = seg[np.isfinite(seg)]
    if fin.size < 4:
        return np.nan
    return float(np.mean(np.maximum(0.0, -fin)) * 6.0)


# ===========================================================================
# Event Augmentation & Physical Verification Suite (Tests 1A, 1B, 1C)
# ===========================================================================
def run_module1_analyses(
    target_ids: List[str],
    bf_mats_540: Dict[str, np.ndarray],
    qc_totals: Dict[str, int],
    logger: logging.Logger,
) -> None:
    meta = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    meta["basin_id"] = meta["basin_id"].astype(str)

    # Load 2000-03..2024-12 panel (300 months)
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as ds:
        t_var = ds.variables["time"]
        base_str = t_var.units.split("since", 1)[1].strip()
        times_300 = pd.DatetimeIndex(
            pd.Timestamp(base_str) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D")
        )
        n_t300 = len(times_300)
        months_300 = times_300.month.to_numpy(dtype=np.int32)
        nc_ids = [str(x) for x in ds.variables["basin_id"][:]]
        assert nc_ids == target_ids, "Basin ID alignment mismatch!"
        raw_300 = {
            vn: np.ma.filled(ds.variables[vn][:], np.nan).astype(np.float32)
            for vn in ["Q_obs_mm", "tp_mm", "t2m_c", "vpd_kpa", "gpp", "nirv", "gleam_et_mm"]
        }

    # Slice baseflow 540-month matrices (1980-01..2024-12) onto 2000-03..2024-12 (indices 242..541 -> 242..539)
    idx_start_300 = int((times_300[0].year - 1980) * 12 + (times_300[0].month - 1))
    idx_end_300 = idx_start_300 + n_t300
    bf_300 = {k: v[:, idx_start_300:idx_end_300] for k, v in bf_mats_540.items()}

    # ------------------------------------------------------------------
    # Table 0: Filter Physical & Hydrological QC Summary
    # ------------------------------------------------------------------
    both_q = np.isfinite(raw_300["Q_obs_mm"]) & np.isfinite(bf_300["Q_obs_mm"])
    max_q_diff = float(np.max(np.abs(raw_300["Q_obs_mm"][both_q] - bf_300["Q_obs_mm"][both_q]))) if np.any(both_q) else np.nan
    corr_q_p1 = float(np.corrcoef(raw_300["Q_obs_mm"][both_q], bf_300["Q_obs_mm"][both_q])[0, 1])

    both_bf = np.isfinite(bf_300["Q_base_mm"]) & np.isfinite(bf_300["Q_base_lh_mm"])
    corr_eck_lh = float(np.corrcoef(bf_300["Q_base_mm"][both_bf], bf_300["Q_base_lh_mm"][both_bf])[0, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        gauge_bfi_eck80 = np.nanmean(bf_300["BFI_mo"], axis=1)
        gauge_bfi_eck50 = np.nanmean(bf_300["BFI_eck05_mo"], axis=1)
        gauge_bfi_lh = np.nanmean(bf_300["BFI_lh_mo"], axis=1)

    meta["mean_BFI_eck80"] = gauge_bfi_eck80
    meta["mean_BFI_eck50"] = gauge_bfi_eck50
    meta["mean_BFI_lh925"] = gauge_bfi_lh

    qc_rows = []
    for s_tag, m_sub in [
        ("All_Panel_Gauges", meta),
        ("RefNat_All_AI_ge_0.2", meta[(meta["basin_class"] == "Reference_Natural") & (meta["ai_oudin"] >= 0.20)]),
        ("RefNat_Arid_Semiarid_0.2_0.65", meta[(meta["basin_class"] == "Reference_Natural") & (meta["ai_oudin"] >= 0.20) & (meta["ai_oudin"] < 0.65)]),
        ("RefNat_Subhumid_0.65_1.0", meta[(meta["basin_class"] == "Reference_Natural") & (meta["ai_oudin"] >= 0.65) & (meta["ai_oudin"] < 1.00)]),
        ("RefNat_Humid_ge_1.0", meta[(meta["basin_class"] == "Reference_Natural") & (meta["ai_oudin"] >= 1.00)]),
        ("Regulated_All_AI_ge_0.2", meta[(meta["basin_class"] == "Regulated") & (meta["ai_oudin"] >= 0.20)]),
    ]:
        qc_rows.append(
            {
                "stratum": s_tag,
                "n_gauges": len(m_sub),
                "BFI_eck80_mean": float(m_sub["mean_BFI_eck80"].mean()),
                "BFI_eck80_median": float(m_sub["mean_BFI_eck80"].median()),
                "BFI_eck50_mean": float(m_sub["mean_BFI_eck50"].mean()),
                "BFI_eck50_median": float(m_sub["mean_BFI_eck50"].median()),
                "BFI_lh925_mean": float(m_sub["mean_BFI_lh925"].mean()),
                "BFI_lh925_median": float(m_sub["mean_BFI_lh925"].median()),
                "corr_Qobs_vs_Phase1": corr_q_p1,
                "max_abs_Qobs_diff_mm": max_q_diff,
                "corr_Qbase_Eck80_vs_LH925": corr_eck_lh,
                "daily_viol_Qbase_gt_Qdaily": qc_totals["viol_above"],
                "daily_viol_Qbase_lt_0": qc_totals["viol_neg"],
            }
        )
    df_qc = pd.DataFrame(qc_rows)
    df_qc.to_csv(OUT_PHASE2 / "test1_filter_qc_summary.csv", index=False)
    logger.info("Saved filter QC summary -> test1_filter_qc_summary.csv (corr Eck80 vs LH925 = %.4f)", corr_eck_lh)

    # ------------------------------------------------------------------
    # Standardize all green & blue flow components over 2000-03..2024-12
    # ------------------------------------------------------------------
    flow_series_300 = {
        "gpp": raw_300["gpp"],
        "nirv": raw_300["nirv"],
        "gleam_et_mm": raw_300["gleam_et_mm"],
        "Q_total": bf_300["Q_obs_mm"],
        "Q_base_eck80": bf_300["Q_base_mm"],
        "Q_quick_eck80": bf_300["Q_quick_mm"],
        "Q_base_eck50": bf_300["Q_base_eck05_mm"],
        "Q_quick_eck50": bf_300["Q_quick_eck05_mm"],
        "Q_base_lh925": bf_300["Q_base_lh_mm"],
        "Q_quick_lh925": bf_300["Q_quick_lh_mm"],
    }
    z_det_300: Dict[str, np.ndarray] = {}
    for vn, arr in flow_series_300.items():
        zd, _ = compute_anomalies_dual(arr, times_300, base_start_yr=2001, base_end_yr=2010)
        z_det_300[vn] = zd

    # Augment drought event table (`events_panel_a_caravan.csv`)
    ev = pd.read_csv(PROC_DIR / "events_panel_a_caravan.csv")
    ev["basin_id"] = ev["basin_id"].astype(str)
    id_to_idx = {bid: i for i, bid in enumerate(target_ids)}
    date_to_idx = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(times_300)}

    n_ev = len(ev)
    b_indices = np.array([id_to_idx.get(bid, -1) for bid in ev["basin_id"]], dtype=np.int32)
    te_indices = np.array([date_to_idx.get(str(d), -1) for d in ev["t_end_date"]], dtype=np.int32)
    k_avails = ev["avail_post_mo"].to_numpy(dtype=np.int32)

    n_b = len(target_ids)
    gs_masks = np.ones((n_b, 12), dtype=bool)
    tp_clim_all = np.full((n_b, 12), np.nan, dtype=np.float64)
    et_clim_all = np.full((n_b, 12), np.nan, dtype=np.float64)
    gpp_clim_all = np.full((n_b, 12), np.nan, dtype=np.float64)
    bfi_clim_map: Dict[str, np.ndarray] = {}
    for fk, bfi_key in [("eck80", "BFI_mo"), ("eck50", "BFI_eck05_mo"), ("lh925", "BFI_lh_mo")]:
        cmat = np.full((n_b, 12), np.nan, dtype=np.float64)
        for b in range(n_b):
            cmat[b] = calendar_clim_12(bf_300[bfi_key][b], months_300)
        bfi_clim_map[fk] = cmat

    for b in range(n_b):
        gs_masks[b] = get_active_gs_mask_12(raw_300["gpp"][b], months_300)
        tp_clim_all[b] = calendar_clim_12(raw_300["tp_mm"][b], months_300)
        et_clim_all[b] = calendar_clim_12(raw_300["gleam_et_mm"][b], months_300)
        gpp_clim_all[b] = calendar_clim_12(raw_300["gpp"][b], months_300)

    new_cols: Dict[str, np.ndarray] = {}
    in_gs_tend = np.zeros(n_ev, dtype=bool)
    t2m_tend = np.full(n_ev, np.nan, dtype=np.float64)
    et_clim_13 = np.full(n_ev, np.nan, dtype=np.float64)
    delta_gpp_p_13 = np.full(n_ev, np.nan, dtype=np.float64)
    p_13_arr = pd.to_numeric(ev["P_post_1_3m"], errors="coerce").to_numpy(dtype=np.float64)

    for i in range(n_ev):
        b = int(b_indices[i])
        te = int(te_indices[i])
        kav = int(k_avails[i])
        if b < 0 or te < 0:
            continue
        mo_0 = int(months_300[te]) - 1
        in_gs_tend[i] = bool(gs_masks[b, mo_0])
        t2m_tend[i] = float(raw_300["t2m_c"][b, te])
        if kav >= 3:
            s13 = slice(te + 1, te + 4)
            mo_13 = months_300[s13] - 1
            pc = float(np.sum(tp_clim_all[b, mo_13]))
            et_clim_13[i] = float(np.sum(et_clim_all[b, mo_13]))
            g_seg = raw_300["gpp"][b, s13]
            if np.isfinite(g_seg).all() and np.isfinite(p_13_arr[i]) and p_13_arr[i] >= 15.0 and np.isfinite(pc) and pc >= 15.0:
                delta_gpp_p_13[i] = (float(np.sum(g_seg)) / p_13_arr[i]) - (float(np.sum(gpp_clim_all[b, mo_13])) / pc)

    new_cols["is_gs_terminated"] = (in_gs_tend & np.isfinite(t2m_tend) & (t2m_tend > 0.0)).astype(np.int32)
    new_cols["Delta_Et_mm_1_3m"] = pd.to_numeric(ev["Et_post_1_3m"], errors="coerce").to_numpy(dtype=np.float64) - et_clim_13
    new_cols["Delta_GPP_P_1_3m"] = delta_gpp_p_13

    # Extract T (all_00, interp, sust2m), 6-mo Deficit, and pre-termination initial state z[t_end - 1]
    all_vars_extract = [
        "gpp",
        "nirv",
        "Q_total",
        "Q_base_eck80",
        "Q_quick_eck80",
        "Q_base_eck50",
        "Q_quick_eck50",
        "Q_base_lh925",
        "Q_quick_lh925",
    ]
    for vn in all_vars_extract:
        zmat = z_det_300[vn]
        t_a0 = np.full(n_ev, np.nan, dtype=np.float64)
        t_in = np.full(n_ev, np.nan, dtype=np.float64)
        t_s2 = np.full(n_ev, np.nan, dtype=np.float64)
        d6 = np.full(n_ev, np.nan, dtype=np.float64)
        z_pre = np.full(n_ev, np.nan, dtype=np.float64)
        z_t0 = np.full(n_ev, np.nan, dtype=np.float64)
        z_t1 = np.full(n_ev, np.nan, dtype=np.float64)
        for i in range(n_ev):
            b = int(b_indices[i])
            te = int(te_indices[i])
            kav = int(k_avails[i])
            if b < 0 or te < 0:
                continue
            z1 = zmat[b]
            t_a0[i] = lag_discrete_all00(z1, te, kav)
            t_in[i] = lag_submonthly_interp(z1, te, kav)
            t_s2[i] = lag_sustained_2m(z1, te, kav, n_t300)
            d6[i] = deficit_6m(z1, te, kav)
            if te >= 1:
                z_pre[i] = float(z1[te - 1])
            z_t0[i] = float(z1[te])
            if kav >= 1 and te + 1 < n_t300:
                z_t1[i] = float(z1[te + 1])

        new_cols[f"T_{vn}_all_00"] = t_a0
        new_cols[f"T_{vn}_interp"] = t_in
        new_cols[f"T_{vn}_sust2m"] = t_s2
        new_cols[f"Def6_{vn}"] = d6
        new_cols[f"zpre_{vn}"] = z_pre
        new_cols[f"zt0_{vn}"] = z_t0
        new_cols[f"zt1_{vn}"] = z_t1

    # Also compute post-drought 1-6m BFI anomaly (`Delta_BFI_vol_1_6m` & `Delta_BFI_mo_1_6m`) and pre-termination BFI
    for fk, qb_key, bfi_key in [
        ("eck80", "Q_base_mm", "BFI_mo"),
        ("eck50", "Q_base_eck05_mm", "BFI_eck05_mo"),
        ("lh925", "Q_base_lh_mm", "BFI_lh_mo"),
    ]:
        dbfi_vol = np.full(n_ev, np.nan, dtype=np.float64)
        dbfi_mo = np.full(n_ev, np.nan, dtype=np.float64)
        bfi_pre = np.full(n_ev, np.nan, dtype=np.float64)
        cmat = bfi_clim_map[fk]
        qb_mat = bf_300[qb_key]
        qt_mat = bf_300["Q_obs_mm"]
        bfi_mat = bf_300[bfi_key]
        for i in range(n_ev):
            b = int(b_indices[i])
            te = int(te_indices[i])
            kav = int(k_avails[i])
            if b < 0 or te < 0:
                continue
            if te >= 1:
                mo_pre = int(months_300[te - 1]) - 1
                bfi_pre[i] = float(bfi_mat[b, te - 1] - cmat[b, mo_pre])
            if kav >= 6:
                s16 = slice(te + 1, te + 7)
                mo_16 = months_300[s16] - 1
                qb_seg = qb_mat[b, s16]
                qt_seg = qt_mat[b, s16]
                bfi_seg = bfi_mat[b, s16]
                clim_seg = cmat[b, mo_16]
                fin_q = np.isfinite(qb_seg) & np.isfinite(qt_seg)
                if int(fin_q.sum()) >= 4 and float(np.sum(qt_seg[fin_q])) > 1.0 and np.isfinite(clim_seg[fin_q]).all():
                    dbfi_vol[i] = float(np.sum(qb_seg[fin_q]) / np.sum(qt_seg[fin_q])) - float(np.mean(clim_seg[fin_q]))
                fin_b = np.isfinite(bfi_seg) & np.isfinite(clim_seg)
                if int(fin_b.sum()) >= 4:
                    dbfi_mo[i] = float(np.mean(bfi_seg[fin_b] - clim_seg[fin_b]))
        new_cols[f"Delta_BFI_vol_1_6m_{fk}"] = dbfi_vol
        new_cols[f"Delta_BFI_mo_1_6m_{fk}"] = dbfi_mo
        new_cols[f"BFI_pre_anom_{fk}"] = bfi_pre
        new_cols[f"Diff_Def6_Base_minus_Quick_{fk}"] = new_cols[f"Def6_Q_base_{fk}"] - new_cols[f"Def6_Q_quick_{fk}"]
        for gv in ["gpp", "nirv"]:
            new_cols[f"Delta_T_BG_Q_base_{fk}_{gv}_all_00"] = new_cols[f"T_Q_base_{fk}_all_00"] - new_cols[f"T_{gv}_all_00"]
            new_cols[f"Delta_T_BG_Q_quick_{fk}_{gv}_all_00"] = new_cols[f"T_Q_quick_{fk}_all_00"] - new_cols[f"T_{gv}_all_00"]
            new_cols[f"Delta_T_BG_Q_total_{gv}_all_00"] = new_cols["T_Q_total_all_00"] - new_cols[f"T_{gv}_all_00"]

    ev = pd.concat([ev, pd.DataFrame(new_cols, index=ev.index)], axis=1)
    ev.to_csv(EVENTS_BF_OUT, index=False)
    logger.info("Saved augmented baseflow event table -> %s (%d events)", EVENTS_BF_OUT.name, len(ev))

    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
        ("Regulated_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
    ]

    # ==================================================================
    # TEST 1A: H1 Sawtooth Origin & Subsurface Baseflow Lag Hierarchy
    # ==================================================================
    clock_specs = [
        ("all_00_EventPooled", "all_00", False, False),
        ("all_00_Cluster5deg_EqWt", "all_00", False, True),
        ("GS_terminated_EventPooled", "all_00", True, False),
        ("sustained_2m_EventPooled", "sust2m", False, False),
        ("submonthly_Tstar_EventPooled", "interp", False, False),
    ]
    rows_1a: List[Dict[str, object]] = []
    for fk in ["eck80", "eck50", "lh925"]:
        for gv in ["gpp", "nirv"]:
            for sp_tag, suf, gs_only, eq_cl5 in clock_specs:
                cg = f"T_{gv}_{suf}"
                c_qk = f"T_Q_quick_{fk}_{suf}"
                c_qt = f"T_Q_total_{suf}"
                c_qb = f"T_Q_base_{fk}_{suf}"
                for s_name, s_fn in strata_defs:
                    m = s_fn(ev)
                    if gs_only:
                        m = m & (ev["is_gs_terminated"] == 1)
                    sub = ev[m].dropna(subset=[cg, c_qk, c_qt, c_qb]).copy()
                    if len(sub) < 25:
                        continue
                    sub["_d_base_quick"] = sub[c_qb] - sub[c_qk]
                    sub["_d_base_total"] = sub[c_qb] - sub[c_qt]
                    sub["_d_base_green"] = sub[c_qb] - sub[cg]
                    sub["_d_quick_green"] = sub[c_qk] - sub[cg]
                    sub["_d_total_green"] = sub[c_qt] - sub[cg]

                    sg = cluster_mean_stats(sub, cg, equal_cluster5deg=eq_cl5)
                    sqk = cluster_mean_stats(sub, c_qk, equal_cluster5deg=eq_cl5)
                    sqt = cluster_mean_stats(sub, c_qt, equal_cluster5deg=eq_cl5)
                    sqb = cluster_mean_stats(sub, c_qb, equal_cluster5deg=eq_cl5)
                    dbq = cluster_mean_stats(sub, "_d_base_quick", equal_cluster5deg=eq_cl5)
                    dbt = cluster_mean_stats(sub, "_d_base_total", equal_cluster5deg=eq_cl5)
                    dbg = cluster_mean_stats(sub, "_d_base_green", equal_cluster5deg=eq_cl5)
                    dqg = cluster_mean_stats(sub, "_d_quick_green", equal_cluster5deg=eq_cl5)
                    dtg = cluster_mean_stats(sub, "_d_total_green", equal_cluster5deg=eq_cl5)
                    if any(x is None for x in [sg, sqk, sqt, sqb, dbq, dbt, dbg, dqg, dtg]):
                        continue

                    rows_1a.append(
                        {
                            "filter": fk,
                            "green_var": gv,
                            "spec": sp_tag,
                            "stratum": s_name,
                            "n_paired_events": dbg["n_events"],
                            "n_basins": dbg["n_basins"],
                            "n_clusters_5deg": dbg["n_clusters_5deg"],
                            "T_green_mean": sg["mean"],
                            "T_green_se_cl5": sg["se_cl5"],
                            "T_Qquick_mean": sqk["mean"],
                            "T_Qquick_se_cl5": sqk["se_cl5"],
                            "T_Qtotal_mean": sqt["mean"],
                            "T_Qtotal_se_cl5": sqt["se_cl5"],
                            "T_Qbase_mean": sqb["mean"],
                            "T_Qbase_se_cl5": sqb["se_cl5"],
                            "diff_Base_minus_Quick_mo": dbq["mean"],
                            "diff_Base_minus_Quick_se_cl5": dbq["se_cl5"],
                            "diff_Base_minus_Quick_p_cl5": dbq["p_cl5"],
                            "diff_Base_minus_Quick_median": dbq["median"],
                            "diff_Base_minus_Quick_pct_pos": dbq["pct_pos"],
                            "diff_Base_minus_Total_mo": dbt["mean"],
                            "diff_Base_minus_Total_se_cl5": dbt["se_cl5"],
                            "diff_Base_minus_Total_p_cl5": dbt["p_cl5"],
                            "diff_Base_minus_Green_mo": dbg["mean"],
                            "diff_Base_minus_Green_se_cl5": dbg["se_cl5"],
                            "diff_Base_minus_Green_p_cl5": dbg["p_cl5"],
                            "diff_Base_minus_Green_pct_pos": dbg["pct_pos"],
                            "diff_Quick_minus_Green_mo": dqg["mean"],
                            "diff_Quick_minus_Green_se_cl5": dqg["se_cl5"],
                            "diff_Quick_minus_Green_p_cl5": dqg["p_cl5"],
                            "diff_Total_minus_Green_mo": dtg["mean"],
                            "diff_Total_minus_Green_se_cl5": dtg["se_cl5"],
                            "diff_Total_minus_Green_p_cl5": dtg["p_cl5"],
                        }
                    )

    df_1a = pd.DataFrame(rows_1a)
    df_1a.to_csv(OUT_PHASE2 / "test1a_h1_baseflow_quickflow_lags.csv", index=False)
    logger.info("Saved Test 1A lag hierarchy -> test1a_h1_baseflow_quickflow_lags.csv (%d rows)", len(df_1a))

    # Extract -6..+18 month synchronized composite trajectories & storm-pulse rebound diagnostics
    tau_vec = np.arange(-6, 19, dtype=np.int32)
    ev_ref = ev[(ev["basin_class"] == "Reference_Natural") & (ev["ai_oudin"] >= 0.20)].copy()
    traj_vars = ["gpp", "nirv", "Q_quick_eck80", "Q_total", "Q_base_eck80", "Q_quick_lh925", "Q_base_lh925"]
    traj_rows: List[Dict[str, object]] = []
    npz_payload: Dict[str, np.ndarray] = {"tau": tau_vec}

    b_ref = ev_ref["basin_id"].map(id_to_idx).to_numpy(dtype=np.int32)
    te_ref = ev_ref["t_end_date"].astype(str).map(date_to_idx).to_numpy(dtype=np.int32)
    kav_ref = ev_ref["avail_post_mo"].to_numpy(dtype=np.int32)
    cl_ref = ev_ref["cluster_5deg"].to_numpy()

    for tv in traj_vars:
        zmat = z_det_300[tv]
        mat_ev = np.full((len(ev_ref), len(tau_vec)), np.nan, dtype=np.float64)
        for i in range(len(ev_ref)):
            bi, tei, kavi = int(b_ref[i]), int(te_ref[i]), int(kav_ref[i])
            if bi < 0 or tei < 0:
                continue
            for k_i, tau_v in enumerate(tau_vec):
                if tau_v > kavi:
                    continue
                ti = tei + int(tau_v)
                if 0 <= ti < n_t300:
                    mat_ev[i, k_i] = float(zmat[bi, ti])

        means_t, ses_t, p_lt0_t, p_lt05_t = [], [], [], []
        for k_i, tau_v in enumerate(tau_vec):
            col_v = mat_ev[:, k_i]
            fin = np.isfinite(col_v)
            tmp_df = pd.DataFrame({"y": col_v[fin], "cluster_5deg": cl_ref[fin]})
            res_t = fe_ols_cluster(tmp_df, "y", [], cluster_col="cluster_5deg", fe_col=None, min_obs=20)
            mu_v = float(res_t["coefs"]["const"]["beta"]) if res_t else np.nan
            se_v = float(res_t["coefs"]["const"]["se_cl5"]) if res_t else np.nan
            lt0 = float(np.mean(col_v[fin] < 0.0) * 100.0) if np.any(fin) else np.nan
            lt05 = float(np.mean(col_v[fin] < -0.5) * 100.0) if np.any(fin) else np.nan
            means_t.append(mu_v)
            ses_t.append(se_v)
            p_lt0_t.append(lt0)
            p_lt05_t.append(lt05)
            traj_rows.append(
                {
                    "variable": tv,
                    "tau_mo": int(tau_v),
                    "n_valid_events": int(fin.sum()),
                    "mean_z_SD": mu_v,
                    "se_cl5_SD": se_v,
                    "pct_below_0SD": lt0,
                    "pct_below_minus05SD": lt05,
                }
            )
        npz_payload[f"{tv}_mean"] = np.asarray(means_t, dtype=np.float64)
        npz_payload[f"{tv}_se_cl5"] = np.asarray(ses_t, dtype=np.float64)

    pd.DataFrame(traj_rows).to_csv(OUT_PHASE2 / "test1a_storm_pulse_trajectories.csv", index=False)
    np.savez_compressed(OUT_PHASE2 / "test1a_trajectories.npz", **npz_payload)

    # ==================================================================
    # TEST 1B: H2 Selective Baseflow Starvation under Nonlinear P Purge
    # ==================================================================
    rows_1b: List[Dict[str, object]] = []
    for s_name, s_fn in strata_defs:
        d_sub = ev[s_fn(ev) & (pd.to_numeric(ev["P_post_1_3m"], errors="coerce") >= 30.0)].copy()
        if len(d_sub) < 40:
            continue

        p_arr = d_sub["P_post_1_3m"].to_numpy(dtype=np.float64)
        sp_mat = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p_arr}))[:, 1:]
        sp_cols = []
        for j in range(sp_mat.shape[1]):
            cn = f"ns_P13_{j+1}"
            cv = sp_mat[:, j]
            sdv = float(np.std(cv, ddof=1))
            d_sub[cn] = (cv - float(np.mean(cv))) / (sdv if sdv > 1e-12 else 1.0)
            sp_cols.append(cn)

        inv_p = 1.0 / p_arr
        inv_sd = float(np.std(inv_p, ddof=1))
        d_sub["inv_P_post_1_3m"] = (inv_p - float(np.mean(inv_p))) / (inv_sd if inv_sd > 1e-12 else 1.0)

        for rc, wc in [
            ("gpp_rewet_1_3m_det", "gpp_rewet_1_3m_det_w199"),
            ("Delta_Et_P_1_3m", "Delta_Et_P_1_3m_w199"),
            ("Delta_GPP_P_1_3m", "Delta_GPP_P_1_3m_w199"),
        ]:
            d_sub[wc] = winsorize_1_99(d_sub[rc])

        # Build ratio-free deseasonalized excess transpiration residual orthogonalized against total, base, or quick init
        for init_tag, init_c in [
            ("total", "zpre_Q_total"),
            ("base_eck80", "zpre_Q_base_eck80"),
            ("quick_eck80", "zpre_Q_quick_eck80"),
            ("base_eck50", "zpre_Q_base_eck50"),
            ("quick_eck50", "zpre_Q_quick_eck50"),
            ("base_lh925", "zpre_Q_base_lh925"),
            ("quick_lh925", "zpre_Q_quick_lh925"),
        ]:
            out_ec = f"Et_anom_excess_{init_tag}"
            d_sub[out_ec] = np.nan
            s1_c = sp_cols + ["VPD_post_1_3m", init_c]
            sub1 = d_sub[["Delta_Et_mm_1_3m", "basin_id"] + s1_c].dropna().copy()
            cnt1 = sub1.groupby("basin_id")["Delta_Et_mm_1_3m"].transform("count")
            sub1 = sub1[cnt1 >= 2].copy()
            if len(sub1) >= 35:
                y1_dm = (sub1["Delta_Et_mm_1_3m"] - sub1.groupby("basin_id")["Delta_Et_mm_1_3m"].transform("mean")).to_numpy(dtype=np.float64)
                X1_dm = (sub1[s1_c] - sub1.groupby("basin_id")[s1_c].transform("mean")).to_numpy(dtype=np.float64)
                b1, _, _, _ = np.linalg.lstsq(X1_dm, y1_dm, rcond=1e-10)
                res1 = y1_dm - X1_dm @ b1
                d_sub.loc[sub1.index, out_ec] = winsorize_1_99(pd.Series(res1, index=sub1.index))

        met_ctrls = sp_cols + ["inv_P_post_1_3m", "P_post_1_6m", "spei_min", "drought_duration_mo", "VPD_post_1_3m"]

        for fk in ["eck80", "eck50", "lh925"]:
            # Spec 1: Component-specific initial-state control (primary requirement)
            # Spec 2: Common total-streamflow initial-state control (exact additive consistency check)
            dep_configs = [
                ("Component_InitCtrl", f"Def6_Q_base_{fk}", "Deficit_Qbase_6m", [f"zpre_Q_base_{fk}"], f"base_{fk}"),
                ("Component_InitCtrl", f"Def6_Q_quick_{fk}", "Deficit_Qquick_6m", [f"zpre_Q_quick_{fk}"], f"quick_{fk}"),
                ("Component_InitCtrl", f"Diff_Def6_Base_minus_Quick_{fk}", "Diff_Deficit_Base_minus_Quick_6m", [f"zpre_Q_base_{fk}", f"zpre_Q_quick_{fk}"], "total"),
                ("Component_InitCtrl", f"Delta_BFI_vol_1_6m_{fk}", "Delta_BFI_vol_1_6m", [f"zpre_Q_base_{fk}", f"zpre_Q_quick_{fk}"], "total"),
                ("Component_InitCtrl", f"Delta_BFI_mo_1_6m_{fk}", "Delta_BFI_mo_1_6m", [f"BFI_pre_anom_{fk}"], "total"),
                ("Component_InitCtrl", f"T_Q_base_{fk}_sust2m", "T_Qbase_sust2m", [f"zpre_Q_base_{fk}"], f"base_{fk}"),
                ("Component_InitCtrl", f"T_Q_quick_{fk}_sust2m", "T_Qquick_sust2m", [f"zpre_Q_quick_{fk}"], f"quick_{fk}"),
                ("Common_Qtotal_InitCtrl", f"Def6_Q_base_{fk}", "Deficit_Qbase_6m", ["zpre_Q_total"], "total"),
                ("Common_Qtotal_InitCtrl", f"Def6_Q_quick_{fk}", "Deficit_Qquick_6m", ["zpre_Q_total"], "total"),
                ("Common_Qtotal_InitCtrl", f"Diff_Def6_Base_minus_Quick_{fk}", "Diff_Deficit_Base_minus_Quick_6m", ["zpre_Q_total"], "total"),
                ("Common_Qtotal_InitCtrl", f"Delta_BFI_vol_1_6m_{fk}", "Delta_BFI_vol_1_6m", ["zpre_Q_total"], "total"),
            ]
            for init_spec, y_col, y_short, init_list, et_tag in dep_configs:
                focals = [
                    ("Delta_Et_P_1_3m_w199", "Transpiration_Partition_Delta_Et_P"),
                    ("Delta_GPP_P_1_3m_w199", "PureRS_SIF_Partition_Delta_GPP_P"),
                    (f"Et_anom_excess_{et_tag}", "NoDenom_Deseas_Et_anom_excess_mm"),
                    ("gpp_rewet_1_3m_det_w199", "Confounded_Raw_GPP_1_3m_det"),
                ]
                for x_col, x_lbl in focals:
                    res = fe_ols_cluster(
                        d_sub,
                        y_col=y_col,
                        x_cols=[x_col] + met_ctrls + init_list,
                        cluster_col="cluster_5deg",
                        fe_col="basin_id",
                        min_obs=35,
                    )
                    if res is None or x_col not in res["coefs"]:
                        continue
                    cf = res["coefs"][x_col]
                    rows_1b.append(
                        {
                            "filter": fk,
                            "stratum": s_name,
                            "init_ctrl_spec": init_spec,
                            "dep_var": y_short,
                            "focal_predictor": x_lbl,
                            "n_events": res["n_obs"],
                            "n_basins": res["n_fe"],
                            "n_clusters_5deg": res["n_clusters_5deg"],
                            "beta": cf["beta"],
                            "se_cl5": cf["se_cl5"],
                            "beta_std": cf["beta_std"],
                            "se_std_cl5": cf["se_std_cl5"],
                            "t_cl5": cf["t_cl5"],
                            "p_cl5": cf["p_cl5"],
                            "r2_within": res["r2_within"],
                        }
                    )

    df_1b = pd.DataFrame(rows_1b)
    df_1b.to_csv(OUT_PHASE2 / "test1b_h2_selective_baseflow_starvation.csv", index=False)
    logger.info("Saved Test 1B selective baseflow starvation -> test1b_h2_selective_baseflow_starvation.csv (%d rows)", len(df_1b))

    # ==================================================================
    # TEST 1C: H3a 40-Year (1985–2004 vs. 2005–2024) Exact Additive Baseflow Erosion
    # ==================================================================
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as ds_l:
        t_var_l = ds_l.variables["time"]
        base_str_l = t_var_l.units.split("since", 1)[1].strip()
        times_480 = pd.DatetimeIndex(
            pd.Timestamp(base_str_l) + pd.to_timedelta(np.asarray(t_var_l[:], dtype=np.int64), unit="D")
        )
        yrs_480 = times_480.year.to_numpy(dtype=np.int32)
        nc_ids_l = [str(x) for x in ds_l.variables["basin_id"][:]]
        assert nc_ids_l == target_ids, "40-yr long panel basin ID mismatch!"
        tp_480 = np.ma.filled(ds_l.variables["tp_mm"][:], np.nan).astype(np.float64)
        vpd_480 = np.ma.filled(ds_l.variables["vpd_kpa"][:], np.nan).astype(np.float64)
        et_480 = np.ma.filled(ds_l.variables["gleam_et_mm"][:], np.nan).astype(np.float64)

    idx_start_480 = int((times_480[0].year - 1980) * 12 + (times_480[0].month - 1))
    idx_end_480 = idx_start_480 + len(times_480)
    bf_480 = {k: v[:, idx_start_480:idx_end_480].astype(np.float64) for k, v in bf_mats_540.items()}

    m_ep1 = (yrs_480 >= 1985) & (yrs_480 <= 2004)
    m_ep2 = (yrs_480 >= 2005) & (yrs_480 <= 2024)

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p1_all = np.nanmean(tp_480[:, m_ep1], axis=1)
        p2_all = np.nanmean(tp_480[:, m_ep2], axis=1)
        dp_40 = p2_all - p1_all
        dv_40 = np.nanmean(vpd_480[:, m_ep2], axis=1) - np.nanmean(vpd_480[:, m_ep1], axis=1)

        et1 = np.nanmean(et_480[:, m_ep1], axis=1)
        et2 = np.nanmean(et_480[:, m_ep2], axis=1)
        et_sd1 = np.nanstd(et_480[:, m_ep1], axis=1, ddof=1)
        det_z_40 = np.where((et_sd1 > 1e-6) & np.isfinite(et_sd1), (et2 - et1) / et_sd1, np.nan)

    rows_1c: List[Dict[str, object]] = []
    for fk, qb_k, qq_k in [
        ("eck80", "Q_base_mm", "Q_quick_mm"),
        ("eck50", "Q_base_eck05_mm", "Q_quick_eck05_mm"),
        ("lh925", "Q_base_lh_mm", "Q_quick_lh_mm"),
    ]:
        qt_m = bf_480["Q_obs_mm"]
        qb_m = bf_480[qb_k]
        qq_m = bf_480[qq_k]

        # Enforce common valid-month mask per basin & epoch so Q_total == Q_base + Q_quick holds to machine precision
        n_g = len(target_ids)
        rr_tot_1, rr_tot_2 = np.full(n_g, np.nan), np.full(n_g, np.nan)
        rr_bas_1, rr_bas_2 = np.full(n_g, np.nan), np.full(n_g, np.nan)
        rr_qck_1, rr_qck_2 = np.full(n_g, np.nan), np.full(n_g, np.nan)
        bfi_ep_1, bfi_ep_2 = np.full(n_g, np.nan), np.full(n_g, np.nan)

        for b in range(n_g):
            for ep_mask, out_t, out_b, out_q, out_bfi in [
                (m_ep1, rr_tot_1, rr_bas_1, rr_qck_1, bfi_ep_1),
                (m_ep2, rr_tot_2, rr_bas_2, rr_qck_2, bfi_ep_2),
            ]:
                fin = np.isfinite(qt_m[b, ep_mask]) & np.isfinite(qb_m[b, ep_mask]) & np.isfinite(qq_m[b, ep_mask]) & np.isfinite(tp_480[b, ep_mask])
                if int(fin.sum()) < 36:
                    continue
                p_bar = float(np.mean(tp_480[b, ep_mask][fin]))
                qt_bar = float(np.mean(qt_m[b, ep_mask][fin]))
                qb_bar = float(np.mean(qb_m[b, ep_mask][fin]))
                qq_bar = float(np.mean(qq_m[b, ep_mask][fin]))
                if p_bar >= 10.0 and 0.0 <= (qt_bar / p_bar) <= 2.0:
                    out_t[b] = qt_bar / p_bar
                    out_b[b] = qb_bar / p_bar
                    out_q[b] = qq_bar / p_bar
                if qt_bar > 0.5:
                    out_bfi[b] = qb_bar / qt_bar

        d_40 = meta[["basin_id", "basin_class", "ai_oudin", "cluster_5deg"]].copy()
        d_40["Delta_Et_z"] = det_z_40
        d_40["Greening_gt0"] = np.where(np.isfinite(det_z_40), (det_z_40 > 0.0).astype(np.float64), np.nan)
        d_40["Delta_P"] = dp_40
        d_40["Delta_VPD"] = dv_40
        d_40["Delta_Qtotal_P"] = rr_tot_2 - rr_tot_1
        d_40["Delta_Qbase_P"] = rr_bas_2 - rr_bas_1
        d_40["Delta_Qquick_P"] = rr_qck_2 - rr_qck_1
        d_40["Delta_BFI_vol"] = bfi_ep_2 - bfi_ep_1

        # Verify exact additive identity max|Delta_Qtotal_P - (Delta_Qbase_P + Delta_Qquick_P)| < 1e-12
        fin_add = np.isfinite(d_40["Delta_Qtotal_P"])
        max_add_err = float(np.max(np.abs(d_40.loc[fin_add, "Delta_Qtotal_P"] - (d_40.loc[fin_add, "Delta_Qbase_P"] + d_40.loc[fin_add, "Delta_Qquick_P"]))))

        for s_name, s_fn in strata_defs:
            sub40 = d_40[s_fn(d_40)].dropna(subset=["Delta_Qtotal_P", "Delta_Qbase_P", "Delta_Qquick_P", "Delta_Et_z", "Delta_P", "Delta_VPD"]).copy()
            if len(sub40) < 30:
                continue
            for pred_col, pred_lbl in [("Delta_Et_z", "Continuous_GLEAM_Et_Delta_z"), ("Greening_gt0", "Binary_Greening_Et_gt0")]:
                res_tot = fe_ols_cluster(sub40, "Delta_Qtotal_P", [pred_col, "Delta_P", "Delta_VPD"], cluster_col="cluster_5deg", fe_col=None)
                res_bas = fe_ols_cluster(sub40, "Delta_Qbase_P", [pred_col, "Delta_P", "Delta_VPD"], cluster_col="cluster_5deg", fe_col=None)
                res_qck = fe_ols_cluster(sub40, "Delta_Qquick_P", [pred_col, "Delta_P", "Delta_VPD"], cluster_col="cluster_5deg", fe_col=None)
                res_bfi = fe_ols_cluster(sub40, "Delta_BFI_vol", [pred_col, "Delta_P", "Delta_VPD"], cluster_col="cluster_5deg", fe_col=None)
                if any(r is None for r in [res_tot, res_bas, res_qck]):
                    continue

                bt = res_tot["coefs"][pred_col]["beta"]
                bb = res_bas["coefs"][pred_col]["beta"]
                bq = res_qck["coefs"][pred_col]["beta"]
                share_base_pct = (100.0 * bb / bt) if abs(bt) > 1e-9 else np.nan

                for dep_lbl, r_obj in [
                    ("Delta_Qtotal_over_P", res_tot),
                    ("Delta_Qbase_over_P", res_bas),
                    ("Delta_Qquick_over_P", res_qck),
                    ("Delta_BFI_epoch", res_bfi),
                ]:
                    if r_obj is None:
                        continue
                    cf = r_obj["coefs"][pred_col]
                    rows_1c.append(
                        {
                            "filter": fk,
                            "stratum": s_name,
                            "predictor": pred_lbl,
                            "dep_var": dep_lbl,
                            "n_basins": r_obj["n_obs"],
                            "n_clusters_5deg": r_obj["n_clusters_5deg"],
                            "beta": cf["beta"],
                            "se_cl5": cf["se_cl5"],
                            "beta_std": cf["beta_std"],
                            "se_std_cl5": cf["se_std_cl5"],
                            "t_cl5": cf["t_cl5"],
                            "p_cl5": cf["p_cl5"],
                            "baseflow_share_of_total_erosion_pct": share_base_pct if dep_lbl != "Delta_BFI_epoch" else np.nan,
                            "identity_max_abs_err": max_add_err,
                        }
                    )

    df_1c = pd.DataFrame(rows_1c)
    df_1c.to_csv(OUT_PHASE2 / "test1c_h3a_40yr_baseflow_erosion.csv", index=False)
    logger.info("Saved Test 1C 40-yr baseflow erosion -> test1c_h3a_40yr_baseflow_erosion.csv (%d rows)", len(df_1c))


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Phase 2 Module 1: Daily Baseflow Separation & H1–H3 Physical Re-Verification ===")

    meta = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    target_ids = meta["basin_id"].astype(str).tolist()
    logger.info("Target Caravan panel gauges: %d", len(target_ids))

    bf_mats_540, qc_totals = build_or_load_baseflow_parquet(target_ids, logger)
    run_module1_analyses(target_ids, bf_mats_540, qc_totals, logger)

    logger.info("=== Completed Phase 2 Module 1 in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
