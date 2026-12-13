#!/usr/bin/env python3
"""
Step 3.5: Methodological Audit & De-Artifacting Stress Tests (`src/mvp/05_mvp_audit_stress_tests.py`)

Strictly reads ONLY existing generated panels and event tables inside `.`
5x5 deg spatial cluster-robust standard errors (`SE_cl5`, Liang-Zeger finite-cluster correction,
df = G - 1) and `p_cl5`, reporting all significant, attenuated, null, and opposite-signed results
without filtering or beautification.

Executes four methodological stress tests:
  1. [H1 Symmetric Clock, Sustained Recovery & Sub-Monthly Linear Interpolation]
     - Abolishes asymmetric `gs_00` gating; evaluates uniformly on symmetric `all_00`:
       (a) Event-pooled sample + 5x5 deg grid-cluster equal-weighted mean (removing Euro-American gauge density bias);
       (b) Growing-season non-freezing drought terminations (`GS_terminated`: `t_end` in local active GS & `T2m(t_end) > 0 degC`);
       (c) Sustained recovery criteria (`sustained_2m_consec`: consecutive 2 months >= 0.0 SD for t >= 1;
           `sustained_2m_ma2`: 2-month moving average >= 0.0 SD for t >= 1, stripping t=0 storm runoff spikes);
       (d) Sub-monthly linear zero-crossing time `T*` interpolated between `z_{t-1} < 0` and `z_t >= 0`
           (reporting Mean, Median, P75, P90, %Pos, SE_cl5, p_cl5).

  2. [H2 Nonlinear Precipitation Purge & Denominator Robustness]
     - On `Deficit_blue_6m` and `T_blue` (discrete `all_00`, sub-monthly `T*`, and `sustained_2m`),
       under `Basin_FE + InitBlueCtrl` + original meteorological/drought controls:
       (a) Filter `P_post_1_3m >= 30 mm` + 1%-99% Winsorization of `Delta_Et_P_1_3m`;
       (b) Force 4-df natural cubic spline of `P_post_1_3m` + explicit `1 / P_post_1_3m`
           (and within-basin `P_post_1_3m` decile fixed effects), testing both `Delta_Et_P_1_3m`
           and binary `I(Delta_Et_P_1_3m > 0)`;
       (c) Denominator-free excess transpiration residual `Et_excess_1_3m` (within-basin residual of
           `Et_1_3m` on 4-df `P_post_1_3m` spline, `VPD_post_1_3m`, and pre-termination blue-water state;
           plus seasonally deseasonalized `Et_anom_excess_1_3m`) and pure remote-sensing partitioning
           `Delta(GPP / P)_{1-3m}` (controlling for nonlinear P);
       (d) Stratified reporting across `All (AI >= 0.2)`, `Arid/Semiarid (0.2-0.65)`,
           `Subhumid (0.65-1.0)`, and `Humid (>= 1.0)`.

  3. [H3 Symmetric Clock `all_00` + Epoch-Local Baseline (`epoch_local_z`) Re-Estimation]
     - Drops `gs_00` completely; switches to symmetric `all_00` (and `GS_terminated`);
     - Constructs `epoch_local_z`: independently standardizes Epoch 1 and Epoch 2 by each sub-period's
       own calendar-month mean and SD to eliminate mechanical early zero-crossing from secular mean shifts
       under `notrend`, computing `0.0 SD` recovery lags and `Delta_Deficit_BG_6m = Deficit_blue_6m - Deficit_green_6m`;
     - Controlling for cross-epoch `Delta_P`, `Delta_VPD`, `Delta_SPEI_min`, contrasts Caravan 40-yr
       (1985-2004 vs 2005-2024), Caravan 24-yr (2001-2012 vs 2013-2024), and CSR/JPL GRACE 22-yr
       (2002-2012 vs 2013-2024) across `Reference_Natural`, `Regulated`, `High_Reservoir (DOR >= 10%)`,
       and `High_Irrigation (IRE >= 5%)`.

  4. [Same-Basin Spatial Nesting: Streamflow Buffering vs. Total Water Storage Overdraft]
     - Spatially nests Caravan gauges inside their containing HydroBASINS Level-5 GRACE polygons;
     - Compares `Reference_Natural` vs. `Regulated` (including `High_Reservoir` & `High_Irrigation`) on
       post-drought `T_blue(TWSA) - T_blue(Q_obs)` and `Deficit_6m(TWSA) - Deficit_6m(Q_obs)` across
       synchronous gauge-event windows, co-occurring Panel-A/Panel-B events, and basin-paired means.

Outputs:
  - `outputs/mvp/MVP_AUDIT_STRESS_REPORT.md`
  - `outputs/mvp/mvp_audit_4panel.png`
  - `outputs/mvp/mvp_audit_test1_h1_calibration.csv`
  - `outputs/mvp/mvp_audit_test2_h2_nonlinear_p.csv`
  - `outputs/mvp/mvp_audit_test3_h3_epoch_local.csv`
  - `outputs/mvp/mvp_audit_test4_nested_q_vs_twsa.csv`
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
import warnings
from scipy import stats

mpl.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_MVP = PROJECT_ROOT / "outputs" / "mvp"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "05_mvp_audit_stress_tests.log"

MAX_REC_MONTHS = 24
GRACE_GAP_START = pd.Timestamp("2017-07-01")
GRACE_GAP_END = pd.Timestamp("2018-05-01")
GRACE_VALID_START = pd.Timestamp("2002-04-01")


# ===========================================================================
# Logging & Formatting Utilities
# ===========================================================================
def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_MVP.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mvp_audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NaN"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def sig_tag(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return "ns"


def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows available._"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("NaN" if pd.isna(v) else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def winsorize_1_99(s: pd.Series, mask: Optional[pd.Series] = None) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    ref = vals[mask] if mask is not None else vals
    fin = ref[np.isfinite(ref)]
    if len(fin) < 20:
        return vals
    lo, hi = np.percentile(fin, [1.0, 99.0])
    return vals.clip(lower=float(lo), upper=float(hi))


# ===========================================================================
# Exact FWL Fixed-Effects + 5x5 deg Cluster-Robust OLS Estimator
# ===========================================================================
def fe_ols_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "cluster_5deg",
    fe_col: Optional[str] = None,
    min_obs: int = 20,
) -> Optional[Dict[str, object]]:
    """
    OLS with optional high-dimensional FE absorbed via Frisch-Waugh-Lovell within-group
    demeaning (dropping singleton FE groups per Correia 2015 / Stata `reghdfe`) and
    Liang-Zeger 5x5 deg cluster-robust variance matrix (df = G - 1).
    If nuisance covariates exhibit near-collinearity after demeaning (e.g., empty decile
    bin in a small aridity stratum), drops redundant nuisance columns while strictly
    requiring focal column (x_cols[0], if any) to retain non-trivial variance.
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

    # Check column norms and drop zero-norm nuisance dummies if any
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
    if n_cl < 5 or df_resid <= 2:
        return None

    # Scale columns internally for numerical stability oflstsq & pinv, then unscale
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
        else:
            x_idx = x_cols.index(pname)
            x_sd = float(np.std(X_raw[:, x_idx], ddof=1))
            b_std = float(beta[idx] * x_sd / y_sd) if (np.isfinite(y_sd) and y_sd > 1e-12) else np.nan
        coefs[pname] = {
            "beta": float(beta[idx]),
            "beta_std": b_std,
            "se_cl5": float(se[idx]),
            "t_cl5": float(t_stats[idx]),
            "p_cl5": float(p_vals[idx]),
        }

    return {
        "n_obs": n_obs,
        "n_fe": n_fe,
        "n_clusters_5deg": n_cl,
        "df_resid": df_eff,
        "rank_x": int(rank_x),
        "r2_within": r2_within,
        "y_mean": float(np.mean(y_raw)),
        "y_sd": y_sd,
        "coefs": coefs,
    }


# ===========================================================================
# Anomaly & Recovery Lag Primitives (Consistent with Step 02 + New Stress Specs)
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
    """
    Standardize full series relative to the calendar-month mean and SD computed
    STRICTLY inside `[ep_start_yr .. ep_end_yr]` (no fallback to outside years),
    eliminating cross-epoch mean-shift mechanical zero-crossing bias.
    """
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


def lag_submonthly_interp(
    z_1d: np.ndarray,
    t_end: int,
    k_avail: int,
    max_cap: int = MAX_REC_MONTHS,
    clamp_k0_at_zero: bool = False,
) -> float:
    """
    Sub-monthly linear interpolation of exact zero-crossing time T*:
      - Finds first k in [0 .. min(k_avail, max_cap)] where z_{t_end + k} >= 0.0.
      - If k >= 1 and previous month z_{t_end + k - 1} < 0.0 (or last finite month k_prev in [0, k-1] < 0):
            T* = k_prev + (k - k_prev) * (-z_{k_prev}) / (z_k - z_{k_prev})
      - If k == 0 (already >= 0 at t_end):
            * If not clamp_k0_at_zero and t_end >= 1 and z_{t_end - 1} < 0.0:
                  T* = -1.0 + (-z_{t_end - 1}) / (z_{t_end} - z_{t_end - 1})  in (-1, 0]
            * Otherwise T* = 0.0.
      - Right-censored at `float(max_cap)` if k_avail >= max_cap and not recovered.
    """
    if k_avail < 0:
        return np.nan
    n_valid = 0
    for k in range(0, min(k_avail, max_cap) + 1):
        zk = float(z_1d[t_end + k])
        if np.isfinite(zk):
            n_valid += 1
            if zk >= 0.0:
                if k == 0:
                    if (not clamp_k0_at_zero) and t_end >= 1:
                        zm1 = float(z_1d[t_end - 1])
                        if np.isfinite(zm1) and zm1 < 0.0:
                            denom = zk - zm1
                            return float(-1.0 + (-zm1) / denom) if denom > 1e-12 else 0.0
                    return 0.0
                # k >= 1: check k-1 first, then fallback to most recent finite <0 in [0..k-1]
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


def lag_sustained_2m(
    z_1d: np.ndarray,
    t_end: int,
    k_avail: int,
    n_t: int,
    mode: str = "consec",
    submonthly: bool = False,
    max_cap: int = MAX_REC_MONTHS,
) -> float:
    """
    Sustained recovery starting strictly at post-termination month k >= 1 (stripping t = 0
    drought-breaking storm direct runoff pulse):
      - mode == 'consec': requires z[t_end + k] >= 0.0 AND z[t_end + k + 1] >= 0.0 for k >= 1.
      - mode == 'ma2':    requires 0.5 * (z[t_end + k] + z[t_end + k + 1]) >= 0.0 for k >= 1.
      - If `submonthly=True` and mode == 'consec', interpolates between z[t_end + k - 1] < 0 and z[t_end + k] >= 0.
    """
    if k_avail < 2:
        return np.nan
    k_max_start = min(k_avail, max_cap)
    n_pairs_checked = 0
    for k in range(1, k_max_start + 1):
        i0 = t_end + k
        i1 = t_end + k + 1
        if i1 >= n_t or k + 1 > k_avail + (1 if k_avail >= max_cap and i1 < n_t else 0):
            # Only allow peeking i1 = t_end + 25 when k_avail == 24 (no next drought before 24)
            if k + 1 > k_avail:
                break
        z0 = float(z_1d[i0])
        z1 = float(z_1d[i1])
        if np.isfinite(z0) and np.isfinite(z1):
            n_pairs_checked += 1
            hit = (z0 >= 0.0 and z1 >= 0.0) if mode == "consec" else (0.5 * (z0 + z1) >= 0.0)
            if hit:
                if submonthly and mode == "consec":
                    zm1 = float(z_1d[i0 - 1])
                    if np.isfinite(zm1) and zm1 < 0.0 and (z0 - zm1) > 1e-12:
                        return float((k - 1) + (-zm1) / (z0 - zm1))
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
# Load Panel NetCDF + Augment Existing Event Tables Read-Only in Memory
# ===========================================================================
class PanelBundle:
    def __init__(
        self,
        tag: str,
        panel_nc: Path,
        meta_csv: Path,
        events_csv: Path,
        blue_vars: List[str],
        green_vars: List[str],
        base_start_yr: int = 2001,
        base_end_yr: int = 2010,
        is_grace: bool = False,
    ) -> None:
        self.tag = tag
        self.panel_nc = panel_nc
        self.meta_csv = meta_csv
        self.events_csv = events_csv
        self.blue_vars = blue_vars
        self.green_vars = green_vars
        self.is_grace = is_grace

        self.meta = pd.read_csv(meta_csv)
        self.meta["basin_id"] = self.meta["basin_id"].astype(str)
        self.ev = pd.read_csv(events_csv)
        self.ev["basin_id"] = self.ev["basin_id"].astype(str)

        with nc4.Dataset(panel_nc, "r") as ds:
            t_var = ds.variables["time"]
            base_str = t_var.units.split("since", 1)[1].strip()
            self.times = pd.DatetimeIndex(
                pd.Timestamp(base_str) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D")
            )
            self.n_t = len(self.times)
            self.months_1d = self.times.month.to_numpy(dtype=np.int32)
            self.years_1d = self.times.year.to_numpy(dtype=np.int32)
            self.nc_ids = [str(x) for x in ds.variables["basin_id"][:]]
            self.id_to_idx = {bid: i for i, bid in enumerate(self.nc_ids)}
            self.date_to_idx = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(self.times)}

            self.raw: Dict[str, np.ndarray] = {}
            want_vars = set(["spei3", "tp_mm", "t2m_c", "vpd_kpa", "gleam_et_mm", "gpp", "nirv"] + blue_vars + green_vars)
            for vn in want_vars:
                if vn in ds.variables:
                    self.raw[vn] = np.ma.filled(ds.variables[vn][:], np.nan).astype(np.float32)

        self.z_det: Dict[str, np.ndarray] = {}
        self.z_not: Dict[str, np.ndarray] = {}
        for vn in set(blue_vars + green_vars + ["gleam_et_mm"]):
            if vn in self.raw:
                zd, zn = compute_anomalies_dual(
                    self.raw[vn], self.times, base_start_yr=base_start_yr, base_end_yr=base_end_yr
                )
                self.z_det[vn] = zd
                self.z_not[vn] = zn

        # Active growing-season masks per basin (from GPP if available, else GLEAM Et)
        n_b = len(self.nc_ids)
        self.gs_masks = np.ones((n_b, 12), dtype=bool)
        gs_src = "gpp" if "gpp" in self.raw else ("gleam_et_mm" if "gleam_et_mm" in self.raw else None)
        if gs_src is not None:
            src_arr = self.raw[gs_src]
            for b in range(n_b):
                self.gs_masks[b] = get_active_gs_mask_12(src_arr[b], self.months_1d)


def augment_events_for_stress_tests(
    bundle: PanelBundle,
    logger: logging.Logger,
    external_gs_masks: Optional[Dict[str, np.ndarray]] = None,
    external_t2m_pre2000: Optional[Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]] = None,
    external_t2m_2000_2024: Optional[Tuple[Dict[str, int], Dict[str, int], np.ndarray]] = None,
) -> pd.DataFrame:
    """
    Augment event DataFrame in-memory with:
      - `is_gs_terminated`: `t_end` in local climatological active growing season AND `T2m(t_end) > 0 degC`
      - `t2m_tend_c`: monthly 2m air temperature at `t_end`
      - Sustained 2-month lags (`sust2m_consec`, `sust2m_ma2`) on symmetric `all_00`
      - Sub-monthly linearly interpolated zero-crossing times (`interp` allowing pre-t_end [-1,0] & `interp_pos` clamped >=0)
      - Sustained + sub-monthly combined lags (`sust2m_interp`)
      - Climatological `Et_clim_1_3m`, `P_clim_1_3m`, `GPP_post_1_3m`, `GPP_clim_1_3m`, and `Delta_GPP_P_1_3m`
      - 6-month green-water deficit `Deficit_green_{gv}_6m` and `Delta_Deficit_BG_{bv}_{gv}_6m`
    """
    df = bundle.ev.copy()
    n_ev = len(df)
    if n_ev == 0:
        return df

    b_indices = np.array([bundle.id_to_idx.get(bid, -1) for bid in df["basin_id"]], dtype=np.int32)
    te_indices = np.array([bundle.date_to_idx.get(str(d), -1) for d in df["t_end_date"]], dtype=np.int32)
    k_avails = df["avail_post_mo"].to_numpy(dtype=np.int32)
    touches_gap = df["touches_grace_gap"].to_numpy(dtype=np.int32) if "touches_grace_gap" in df.columns else np.zeros(n_ev, dtype=np.int32)

    # Precompute basin calendar climatologies for tp, gleam_et, gpp
    n_b = len(bundle.nc_ids)
    tp_clim_all = np.full((n_b, 12), np.nan, dtype=np.float64)
    et_clim_all = np.full((n_b, 12), np.nan, dtype=np.float64)
    gpp_clim_all = np.full((n_b, 12), np.nan, dtype=np.float64)
    for b in range(n_b):
        if "tp_mm" in bundle.raw:
            tp_clim_all[b] = calendar_clim_12(bundle.raw["tp_mm"][b], bundle.months_1d)
        if "gleam_et_mm" in bundle.raw:
            et_clim_all[b] = calendar_clim_12(bundle.raw["gleam_et_mm"][b], bundle.months_1d)
        if "gpp" in bundle.raw:
            gpp_clim_all[b] = calendar_clim_12(bundle.raw["gpp"][b], bundle.months_1d)

    t2m_tend = np.full(n_ev, np.nan, dtype=np.float64)
    in_gs_tend = np.zeros(n_ev, dtype=bool)

    # Unpack optional pre-2000 0.5-deg ERA5-Land t2m cube for 1985-2024 long panel
    if external_t2m_pre2000 is not None:
        t_era, lat_era, lon_era, t2m_era = external_t2m_pre2000
        era_date_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(t_era)}
    else:
        era_date_map = {}

    c_lats = df["centroid_lat"].to_numpy(dtype=np.float64)
    c_lons = df["centroid_lon"].to_numpy(dtype=np.float64)
    te_dates = df["t_end_date"].astype(str).tolist()
    bids = df["basin_id"].tolist()

    for i in range(n_ev):
        b = int(b_indices[i])
        te = int(te_indices[i])
        if b < 0 or te < 0:
            continue
        mo_0 = int(bundle.months_1d[te]) - 1
        if external_gs_masks is not None and bids[i] in external_gs_masks:
            in_gs_tend[i] = bool(external_gs_masks[bids[i]][mo_0])
        else:
            in_gs_tend[i] = bool(bundle.gs_masks[b, mo_0])

        if "t2m_c" in bundle.raw:
            t2m_tend[i] = float(bundle.raw["t2m_c"][b, te])
        else:
            d_str = te_dates[i]
            if external_t2m_2000_2024 is not None:
                bmap_2k, dmap_2k, t2m_2k = external_t2m_2000_2024
                if bids[i] in bmap_2k and d_str in dmap_2k:
                    t2m_tend[i] = float(t2m_2k[bmap_2k[bids[i]], dmap_2k[d_str]])
            if not np.isfinite(t2m_tend[i]) and d_str in era_date_map and np.isfinite(c_lats[i]) and np.isfinite(c_lons[i]):
                ti_e = era_date_map[d_str]
                ri = int(np.clip(np.argmin(np.abs(lat_era - c_lats[i])), 0, len(lat_era) - 1))
                ci = int(np.clip(np.argmin(np.abs(lon_era - c_lons[i])), 0, len(lon_era) - 1))
                t2m_tend[i] = float(t2m_era[ti_e, ri, ci])

    df["t2m_tend_c"] = t2m_tend
    df["in_active_gs_tend"] = in_gs_tend.astype(np.int32)
    df["is_gs_terminated"] = (in_gs_tend & np.isfinite(t2m_tend) & (t2m_tend > 0.0)).astype(np.int32)

    # Compute climatological 1-3m P & Et, seasonal Et anomaly, and pure-RS Delta(GPP/P)_{1-3m}
    p_clim_13 = np.full(n_ev, np.nan, dtype=np.float64)
    et_clim_13 = np.full(n_ev, np.nan, dtype=np.float64)
    gpp_13 = np.full(n_ev, np.nan, dtype=np.float64)
    gpp_clim_13 = np.full(n_ev, np.nan, dtype=np.float64)
    delta_gpp_p_13 = np.full(n_ev, np.nan, dtype=np.float64)

    has_gpp = "gpp" in bundle.raw
    p_13_arr = pd.to_numeric(df.get("P_post_1_3m", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(dtype=np.float64)

    for i in range(n_ev):
        b = int(b_indices[i])
        te = int(te_indices[i])
        kav = int(k_avails[i])
        if b < 0 or te < 0 or kav < 3:
            continue
        s13 = slice(te + 1, te + 4)
        mo_13 = bundle.months_1d[s13] - 1
        pc = float(np.sum(tp_clim_all[b, mo_13]))
        ec = float(np.sum(et_clim_all[b, mo_13]))
        p_clim_13[i] = pc
        et_clim_13[i] = ec
        if has_gpp:
            g_seg = bundle.raw["gpp"][b, s13]
            if np.isfinite(g_seg).all():
                g_sum = float(np.sum(g_seg))
                gc_sum = float(np.sum(gpp_clim_all[b, mo_13]))
                gpp_13[i] = g_sum
                gpp_clim_13[i] = gc_sum
                if np.isfinite(p_13_arr[i]) and p_13_arr[i] >= 15.0 and np.isfinite(pc) and pc >= 15.0:
                    delta_gpp_p_13[i] = (g_sum / p_13_arr[i]) - (gc_sum / pc)

    df["P_clim_1_3m"] = p_clim_13
    df["Et_clim_1_3m"] = et_clim_13
    if "Et_post_1_3m" in df.columns:
        df["Delta_Et_mm_1_3m"] = pd.to_numeric(df["Et_post_1_3m"], errors="coerce") - df["Et_clim_1_3m"]
    if has_gpp:
        df["GPP_post_1_3m"] = gpp_13
        df["GPP_clim_1_3m"] = gpp_clim_13
        df["Delta_GPP_P_1_3m"] = delta_gpp_p_13

    # Compute calibrated lags & deficits for green and blue variables
    max_diff_audit = 0.0
    for gv in bundle.green_vars:
        if gv not in bundle.z_det:
            continue
        zd_mat = bundle.z_det[gv]
        tg_check = np.full(n_ev, np.nan, dtype=np.float64)
        tg_interp = np.full(n_ev, np.nan, dtype=np.float64)
        tg_interp_pos = np.full(n_ev, np.nan, dtype=np.float64)
        tg_sust_c = np.full(n_ev, np.nan, dtype=np.float64)
        tg_sust_ma = np.full(n_ev, np.nan, dtype=np.float64)
        tg_sust_int = np.full(n_ev, np.nan, dtype=np.float64)
        def_g6 = np.full(n_ev, np.nan, dtype=np.float64)

        for i in range(n_ev):
            b = int(b_indices[i])
            te = int(te_indices[i])
            kav = int(k_avails[i])
            if b < 0 or te < 0:
                continue
            z1 = zd_mat[b]
            tg_check[i] = lag_discrete_all00(z1, te, kav)
            tg_interp[i] = lag_submonthly_interp(z1, te, kav, clamp_k0_at_zero=False)
            tg_interp_pos[i] = lag_submonthly_interp(z1, te, kav, clamp_k0_at_zero=True)
            tg_sust_c[i] = lag_sustained_2m(z1, te, kav, bundle.n_t, mode="consec", submonthly=False)
            tg_sust_ma[i] = lag_sustained_2m(z1, te, kav, bundle.n_t, mode="ma2", submonthly=False)
            tg_sust_int[i] = lag_sustained_2m(z1, te, kav, bundle.n_t, mode="consec", submonthly=True)
            def_g6[i] = deficit_6m(z1, te, kav)

        col_exist = f"T_green_{gv}_all_00"
        if col_exist in df.columns:
            ex = pd.to_numeric(df[col_exist], errors="coerce").to_numpy()
            both = np.isfinite(ex) & np.isfinite(tg_check)
            if both.any():
                max_diff_audit = max(max_diff_audit, float(np.max(np.abs(ex[both] - tg_check[both]))))
        else:
            df[col_exist] = tg_check

        df[f"T_green_{gv}_interp"] = tg_interp
        df[f"T_green_{gv}_interp_pos"] = tg_interp_pos
        df[f"T_green_{gv}_sust2m_consec"] = tg_sust_c
        df[f"T_green_{gv}_sust2m_ma2"] = tg_sust_ma
        df[f"T_green_{gv}_sust2m_interp"] = tg_sust_int
        df[f"Deficit_green_{gv}_6m"] = def_g6

    for bv in bundle.blue_vars:
        if bv not in bundle.z_det:
            continue
        zd_mat = bundle.z_det[bv]
        tb_check = np.full(n_ev, np.nan, dtype=np.float64)
        tb_interp = np.full(n_ev, np.nan, dtype=np.float64)
        tb_interp_pos = np.full(n_ev, np.nan, dtype=np.float64)
        tb_sust_c = np.full(n_ev, np.nan, dtype=np.float64)
        tb_sust_ma = np.full(n_ev, np.nan, dtype=np.float64)
        tb_sust_int = np.full(n_ev, np.nan, dtype=np.float64)

        for i in range(n_ev):
            if bundle.is_grace and touches_gap[i] == 1:
                continue
            b = int(b_indices[i])
            te = int(te_indices[i])
            kav = int(k_avails[i])
            if b < 0 or te < 0:
                continue
            z1 = zd_mat[b]
            tb_check[i] = lag_discrete_all00(z1, te, kav)
            tb_interp[i] = lag_submonthly_interp(z1, te, kav, clamp_k0_at_zero=False)
            tb_interp_pos[i] = lag_submonthly_interp(z1, te, kav, clamp_k0_at_zero=True)
            tb_sust_c[i] = lag_sustained_2m(z1, te, kav, bundle.n_t, mode="consec", submonthly=False)
            tb_sust_ma[i] = lag_sustained_2m(z1, te, kav, bundle.n_t, mode="ma2", submonthly=False)
            tb_sust_int[i] = lag_sustained_2m(z1, te, kav, bundle.n_t, mode="consec", submonthly=True)

        col_exist_b = f"T_blue_{bv}_00"
        if col_exist_b in df.columns:
            exb = pd.to_numeric(df[col_exist_b], errors="coerce").to_numpy()
            bothb = np.isfinite(exb) & np.isfinite(tb_check)
            if bothb.any():
                max_diff_audit = max(max_diff_audit, float(np.max(np.abs(exb[bothb] - tb_check[bothb]))))

        df[f"T_blue_{bv}_interp"] = tb_interp
        df[f"T_blue_{bv}_interp_pos"] = tb_interp_pos
        df[f"T_blue_{bv}_sust2m_consec"] = tb_sust_c
        df[f"T_blue_{bv}_sust2m_ma2"] = tb_sust_ma
        df[f"T_blue_{bv}_sust2m_interp"] = tb_sust_int

        for gv in bundle.green_vars:
            if gv not in bundle.z_det:
                continue
            for spec_tag in ["interp", "interp_pos", "sust2m_consec", "sust2m_ma2", "sust2m_interp"]:
                df[f"Delta_T_BG_{bv}_{gv}_{spec_tag}"] = df[f"T_blue_{bv}_{spec_tag}"] - df[f"T_green_{gv}_{spec_tag}"]
            if f"Deficit_blue_{bv}_6m" in df.columns:
                df[f"Delta_Deficit_BG_{bv}_{gv}_6m"] = (
                    pd.to_numeric(df[f"Deficit_blue_{bv}_6m"], errors="coerce") - df[f"Deficit_green_{gv}_6m"]
                )

    logger.info(
        "[%s] Augmented %d events (GS_terminated=%d [%.1f%%], replication max|diff| vs Step02=%.2e)",
        bundle.tag,
        n_ev,
        int(df["is_gs_terminated"].sum()),
        100.0 * float(df["is_gs_terminated"].mean()),
        max_diff_audit,
    )
    return df


# ===========================================================================
# STRESS TEST 1: H1 Symmetric Clock, Sustained Recovery & Sub-Monthly Interpolation
# ===========================================================================
def summarize_lag_asymmetry(
    sub: pd.DataFrame,
    dt_col: str,
    tg_col: str,
    tb_col: str,
    equal_cluster_weight: bool = False,
) -> Optional[Dict[str, object]]:
    d = sub[["basin_id", "cluster_5deg", dt_col, tg_col, tb_col]].copy()
    for c in [dt_col, tg_col, tb_col]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna()
    if len(d) < 20:
        return None

    n_ev = len(d)
    n_bas = int(d["basin_id"].nunique())

    if not equal_cluster_weight:
        cl_res = fe_ols_cluster(d, dt_col, [], cluster_col="cluster_5deg", fe_col=None)
        if cl_res is None:
            return None
        c0 = cl_res["coefs"]["const"]
        dt_vals = d[dt_col].to_numpy(dtype=np.float64)
        tg_mean = float(d[tg_col].mean())
        tb_mean = float(d[tb_col].mean())
        n_cl = int(cl_res["n_clusters_5deg"])
    else:
        # Step 1: basin-level mean within each 5x5 deg cell; Step 2: equal-weighted cell mean across 5x5 deg clusters
        b_df = d.groupby(["cluster_5deg", "basin_id"], as_index=False)[[dt_col, tg_col, tb_col]].mean()
        c_df = b_df.groupby("cluster_5deg", as_index=False)[[dt_col, tg_col, tb_col]].mean()
        if len(c_df) < 5:
            return None
        cl_res = fe_ols_cluster(c_df, dt_col, [], cluster_col="cluster_5deg", fe_col=None, min_obs=5)
        if cl_res is None:
            return None
        c0 = cl_res["coefs"]["const"]
        dt_vals = c_df[dt_col].to_numpy(dtype=np.float64)
        tg_mean = float(c_df[tg_col].mean())
        tb_mean = float(c_df[tb_col].mean())
        n_cl = int(cl_res["n_clusters_5deg"])

    nz = dt_vals[dt_vals != 0.0]
    p_wilc = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else np.nan

    return {
        "n_events": n_ev,
        "n_basins": n_bas,
        "n_clusters_5deg": n_cl,
        "mean_T_green_mo": tg_mean,
        "mean_T_blue_mo": tb_mean,
        "mean_Delta_T_BG_mo": float(c0["beta"]),
        "se_cl5": float(c0["se_cl5"]),
        "t_cl5": float(c0["t_cl5"]),
        "p_cl5": float(c0["p_cl5"]),
        "median_Delta_T_BG_mo": float(np.median(dt_vals)),
        "p25_Delta_T_BG_mo": float(np.percentile(dt_vals, 25)),
        "p75_Delta_T_BG_mo": float(np.percentile(dt_vals, 75)),
        "p90_Delta_T_BG_mo": float(np.percentile(dt_vals, 90)),
        "pct_pos": float(np.mean(dt_vals > 0.0) * 100.0),
        "pct_zero": float(np.mean(dt_vals == 0.0) * 100.0),
        "pct_neg": float(np.mean(dt_vals < 0.0) * 100.0),
        "p_wilcoxon": p_wilc,
    }


def run_test1_h1_calibration(
    panels: List[Tuple[str, pd.DataFrame, str]],
    logger: logging.Logger,
) -> pd.DataFrame:
    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
        ("Regulated_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
    ]

    # Calibration specifications (all evaluated on symmetric all-calendar-month clock, plus legacy gs_00 benchmark row)
    calib_specs = [
        ("legacy_gs_00_Benchmark", "gs_00", "00", False, False, "[Benchmark] Legacy asymmetric gs_00 (event-pooled)"),
        ("a1_all00_EventPooled", "all_00", "00", False, False, "(a1) Symmetric all_00 (event-pooled)"),
        ("a2_all00_Cluster5deg_EqWt", "all_00", "00", False, True, "(a2) Symmetric all_00 (5x5 deg cluster equal-weighted)"),
        ("b1_GS_terminated_all00_EventPooled", "all_00", "00", True, False, "(b1) GS_terminated (active GS & T2m>0C) on symmetric all_00"),
        ("b2_GS_terminated_all00_Cluster5deg_EqWt", "all_00", "00", True, True, "(b2) GS_terminated on symmetric all_00 (5x5 deg equal-weighted)"),
        ("c1_sustained_2m_consec_EventPooled", "sust2m_consec", "sust2m_consec", False, False, "(c1) Sustained 2m consecutive >=0 SD (t>=1, event-pooled)"),
        ("c2_sustained_2m_consec_Cluster5deg_EqWt", "sust2m_consec", "sust2m_consec", False, True, "(c2) Sustained 2m consecutive >=0 SD (t>=1, 5x5 deg equal-weighted)"),
        ("c3_sustained_2m_ma2_EventPooled", "sust2m_ma2", "sust2m_ma2", False, False, "(c3) Sustained 2m moving-avg >=0 SD (t>=1, event-pooled)"),
        ("d1_submonthly_Tstar_all00_EventPooled", "interp", "interp", False, False, "(d1) Sub-monthly linear zero-crossing T* (all_00, event-pooled)"),
        ("d2_submonthly_Tstar_all00_Cluster5deg_EqWt", "interp", "interp", False, True, "(d2) Sub-monthly linear zero-crossing T* (all_00, 5x5 deg equal-weighted)"),
        ("d3_submonthly_Tstar_clamped0_EventPooled", "interp_pos", "interp_pos", False, False, "(d3) Sub-monthly T* clamped >=0 at t=0 (all_00, event-pooled)"),
        ("d4_submonthly_Tstar_GS_terminated", "interp", "interp", True, False, "(d4) Sub-monthly T* on GS_terminated subset (event-pooled)"),
        ("d5_submonthly_Tstar_sustained_2m", "sust2m_interp", "sust2m_interp", False, False, "(d5) Sub-monthly T* on sustained_2m (t>=1, event-pooled)"),
    ]

    rows: List[Dict[str, object]] = []
    for panel_label, df_ev, bv in panels:
        if df_ev.empty:
            continue
        for gv in ["gpp", "nirv"]:
            for spec_id, g_suf, b_suf, req_gs_term, eq_cl5, desc in calib_specs:
                dt_col = f"Delta_T_BG_{bv}_{gv}_{g_suf}"
                tg_col = f"T_green_{gv}_{g_suf}"
                tb_col = f"T_blue_{bv}_{b_suf}"
                if dt_col not in df_ev.columns or tg_col not in df_ev.columns or tb_col not in df_ev.columns:
                    continue
                for s_name, s_fn in strata_defs:
                    mask = s_fn(df_ev)
                    if req_gs_term:
                        mask = mask & (df_ev["is_gs_terminated"] == 1)
                    sub = df_ev[mask]
                    res = summarize_lag_asymmetry(sub, dt_col, tg_col, tb_col, equal_cluster_weight=eq_cl5)
                    if res is None:
                        continue
                    row = {
                        "panel": panel_label,
                        "blue_var": bv,
                        "green_var": gv,
                        "calib_spec": spec_id,
                        "description": desc,
                        "stratum": s_name,
                        "gs_terminated_only": int(req_gs_term),
                        "equal_cluster5deg_weight": int(eq_cl5),
                    }
                    row.update(res)
                    rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path = OUT_MVP / "mvp_audit_test1_h1_calibration.csv"
    out_df.to_csv(out_path, index=False)
    logger.info("Saved Test 1 H1 calibration -> %s (%d rows)", out_path.name, len(out_df))
    return out_df


# ===========================================================================
# STRESS TEST 2: H2 Nonlinear Precipitation Purge & Denominator Robustness
# ===========================================================================
def build_nonlinear_p_features(df_in: pd.DataFrame, init_blue_col: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Constructs on `df_in` (already filtered to finite `P_post_1_3m >= 30.0` when applicable):
      - 4-df centered natural cubic spline of `P_post_1_3m` (`ns_P13_1..4`)
      - Explicit reciprocal `inv_P_post_1_3m = 1.0 / P_post_1_3m`
      - Within-basin `P_post_1_3m` decile indicators (`wb_p13_dec_2..10`) based on
        `P_post_1_3m / P_clim_1_3m` (within-basin relative rewetting rainfall deciles)
      - Stage-1 denominator-free excess transpiration residual `Et_excess_1_3m` (within-basin FE
        residual of `Et_post_1_3m` on 4-df `P_post_1_3m` spline, `VPD_post_1_3m`, and `init_blue_col`)
        and seasonally deseasonalized `Et_anom_excess_1_3m` (same Stage 1 on `Et_post_1_3m - Et_clim_1_3m`).
    """
    d = df_in.copy()
    p13 = pd.to_numeric(d["P_post_1_3m"], errors="coerce")
    valid_p = np.isfinite(p13) & (p13 > 0.0)
    d = d[valid_p].copy()
    if len(d) < 40:
        return d, [], []

    p_arr = d["P_post_1_3m"].to_numpy(dtype=np.float64)
    # 4-df natural cubic spline (excluding intercept, full rank 4 after demeaning)
    sp_mat = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p_arr}))[:, 1:]
    sp_cols = []
    for j in range(sp_mat.shape[1]):
        cname = f"ns_P13_{j+1}"
        col_v = sp_mat[:, j]
        sd_v = float(np.std(col_v, ddof=1))
        d[cname] = (col_v - float(np.mean(col_v))) / (sd_v if sd_v > 1e-12 else 1.0)
        sp_cols.append(cname)

    inv_p = 1.0 / p_arr
    inv_sd = float(np.std(inv_p, ddof=1))
    d["inv_P_post_1_3m"] = (inv_p - float(np.mean(inv_p))) / (inv_sd if inv_sd > 1e-12 else 1.0)

    # Within-basin P_post_1_3m decile dummies (relative to basin's own sample mean P_post_1_3m)
    b_pmean = d.groupby("basin_id")["P_post_1_3m"].transform("mean")
    rel_p = d["P_post_1_3m"] / np.maximum(b_pmean, 1.0)
    dec_labels = pd.qcut(rel_p.rank(method="first"), 10, labels=False)  # 0..9
    dec_cols = []
    for k in range(1, 10):
        dc = f"wb_P13_dec_{k+1}"
        d[dc] = (dec_labels == k).astype(np.float64)
        dec_cols.append(dc)

    # Winsorized ratio predictors & binary indicator
    d["Delta_Et_P_1_3m_w199"] = winsorize_1_99(d["Delta_Et_P_1_3m"])
    d["I_Delta_Et_P_gt0"] = np.where(
        np.isfinite(pd.to_numeric(d["Delta_Et_P_1_3m"], errors="coerce")),
        (pd.to_numeric(d["Delta_Et_P_1_3m"], errors="coerce") > 0.0).astype(np.float64),
        np.nan,
    )
    if "Delta_GPP_P_1_3m" in d.columns:
        d["Delta_GPP_P_1_3m_w199"] = winsorize_1_99(d["Delta_GPP_P_1_3m"])

    # Stage-1 denominator-free excess transpiration residual (`Et_excess_1_3m` & `Et_anom_excess_1_3m`)
    s1_ctrls = sp_cols + ["VPD_post_1_3m", init_blue_col]
    for raw_et_col, out_res_col in [
        ("Et_post_1_3m", "Et_excess_1_3m"),
        ("Delta_Et_mm_1_3m", "Et_anom_excess_1_3m"),
    ]:
        d[out_res_col] = np.nan
        if raw_et_col not in d.columns or init_blue_col not in d.columns:
            continue
        req_s1 = [raw_et_col, "basin_id"] + s1_ctrls
        sub1 = d[req_s1].dropna().copy()
        cnt1 = sub1.groupby("basin_id")[raw_et_col].transform("count")
        sub1 = sub1[cnt1 >= 2].copy()
        if len(sub1) >= 40:
            y1_dm = (sub1[raw_et_col] - sub1.groupby("basin_id")[raw_et_col].transform("mean")).to_numpy(dtype=np.float64)
            X1_dm = (sub1[s1_ctrls] - sub1.groupby("basin_id")[s1_ctrls].transform("mean")).to_numpy(dtype=np.float64)
            b1, _, _, _ = np.linalg.lstsq(X1_dm, y1_dm, rcond=1e-10)
            res1 = y1_dm - X1_dm @ b1
            d.loc[sub1.index, out_res_col] = winsorize_1_99(pd.Series(res1, index=sub1.index))

    return d, sp_cols, dec_cols


def run_test2_h2_nonlinear_p(
    panels: List[Tuple[str, pd.DataFrame, str]],
    logger: logging.Logger,
) -> pd.DataFrame:
    aridity_strata: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
        ("Regulated_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
    ]

    rows: List[Dict[str, object]] = []
    core_panels = {"PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"}

    for panel_label, df_ev, bv in panels:
        if panel_label not in core_panels or df_ev.empty:
            continue
        init_col = f"{bv}_pre_tend_det"
        if init_col not in df_ev.columns:
            continue

        dep_specs = [
            (f"Deficit_blue_{bv}_6m", "Deficit_blue_6m (SD*mo)"),
            (f"T_blue_{bv}_00", "T_blue discrete all_00 (mo)"),
            (f"T_blue_{bv}_interp", "T_blue* sub-monthly interp (mo)"),
            (f"T_blue_{bv}_sust2m_consec", "T_blue sustained_2m (mo)"),
        ]
        if bv == "Q_obs_mm" and "Delta_Q_P_1_6m" in df_ev.columns:
            dep_specs.append(("Delta_Q_P_1_6m", "Delta(Q/P)_{1-6m} runoff coeff"))

        base_other_ctrls = ["P_post_1_6m", "spei_min", "drought_duration_mo", "VPD_post_1_3m", init_col]

        for s_name, s_fn in aridity_strata:
            sub_raw = df_ev[s_fn(df_ev)].copy()
            if len(sub_raw) < 40:
                continue

            # 0) Legacy Benchmark: P_post_1_3m >= 15 mm, linear P_post_1_3m, un-winsorized Delta_Et_P_1_3m
            for y_col, y_desc in dep_specs:
                if y_col not in sub_raw.columns or "Delta_Et_P_1_3m" not in sub_raw.columns:
                    continue
                res0 = fe_ols_cluster(
                    sub_raw,
                    y_col,
                    ["Delta_Et_P_1_3m", "P_post_1_3m"] + base_other_ctrls,
                    cluster_col="cluster_5deg",
                    fe_col="basin_id",
                )
                if res0 is not None:
                    cf0 = res0["coefs"]["Delta_Et_P_1_3m"]
                    rows.append(
                        {
                            "panel": panel_label,
                            "blue_var": bv,
                            "stratum": s_name,
                            "dep_var": y_col,
                            "dep_desc": y_desc,
                            "purge_spec": "0_Benchmark_Pge15_LinearP",
                            "focal_var": "Delta_Et_P_1_3m",
                            "n_events": res0["n_obs"],
                            "n_basins_fe": res0["n_fe"],
                            "n_clusters_5deg": res0["n_clusters_5deg"],
                            "beta_focal": cf0["beta"],
                            "beta_std_focal": cf0["beta_std"],
                            "se_cl5": cf0["se_cl5"],
                            "t_cl5": cf0["t_cl5"],
                            "p_cl5": cf0["p_cl5"],
                            "r2_within": res0["r2_within"],
                        }
                    )

            # Filter to P_post_1_3m >= 30.0 mm and construct spline + 1/P + within-basin deciles + Et_excess
            sub_p30 = sub_raw[pd.to_numeric(sub_raw["P_post_1_3m"], errors="coerce") >= 30.0].copy()
            if len(sub_p30) < 40:
                continue
            sub_nl, sp_cols, dec_cols = build_nonlinear_p_features(sub_p30, init_col)
            if len(sp_cols) == 0:
                continue

            model_ladder = [
                # (a) Filter P >= 30 mm + 1-99% Winsorize, still linear P
                ("a_FilterPge30_Winsor199_LinearP", "Delta_Et_P_1_3m_w199", ["P_post_1_3m"] + base_other_ctrls),
                # (b1) 4-df natural cubic spline + explicit 1/P on Winsorized Delta(Et/P)
                ("b1_Spline4df_InvP_Cont", "Delta_Et_P_1_3m_w199", sp_cols + ["inv_P_post_1_3m"] + base_other_ctrls),
                # (b2) 4-df natural cubic spline + explicit 1/P on Binary I(Delta(Et/P) > 0)
                ("b2_Spline4df_InvP_BinaryGt0", "I_Delta_Et_P_gt0", sp_cols + ["inv_P_post_1_3m"] + base_other_ctrls),
                # (b3) 4-df spline + 1/P + Within-Basin P_post_1_3m Decile FE on Winsorized Delta(Et/P)
                ("b3_Spline4df_InvP_WBDecileFE_Cont", "Delta_Et_P_1_3m_w199", sp_cols + ["inv_P_post_1_3m"] + dec_cols + base_other_ctrls),
                # (b4) 4-df spline + 1/P + Within-Basin P_post_1_3m Decile FE on Binary I(Delta(Et/P) > 0)
                ("b4_Spline4df_InvP_WBDecileFE_BinaryGt0", "I_Delta_Et_P_gt0", sp_cols + ["inv_P_post_1_3m"] + dec_cols + base_other_ctrls),
                # (c1) Denominator-free excess transpiration residual Et_excess_1_3m (raw Et stage-1)
                ("c1_NoDenom_Et_excess_1_3m", "Et_excess_1_3m", sp_cols + ["inv_P_post_1_3m"] + base_other_ctrls),
                # (c2) Denominator-free deseasonalized excess transpiration residual Et_anom_excess_1_3m
                ("c2_NoDenom_Et_anom_excess_1_3m", "Et_anom_excess_1_3m", sp_cols + ["inv_P_post_1_3m"] + base_other_ctrls),
                # (c3) Pure remote-sensing GOSIF Delta(GPP/P)_{1-3m} controlling for 4-df spline + 1/P
                ("c3_PureRS_Delta_GPP_P_Spline4df_InvP", "Delta_GPP_P_1_3m_w199", sp_cols + ["inv_P_post_1_3m"] + base_other_ctrls),
            ]

            for y_col, y_desc in dep_specs:
                if y_col not in sub_nl.columns:
                    continue
                for spec_tag, x_focal, ctrls in model_ladder:
                    if x_focal not in sub_nl.columns:
                        continue
                    res = fe_ols_cluster(
                        sub_nl,
                        y_col,
                        [x_focal] + ctrls,
                        cluster_col="cluster_5deg",
                        fe_col="basin_id",
                    )
                    if res is None or x_focal not in res["coefs"]:
                        continue
                    cf = res["coefs"][x_focal]
                    rows.append(
                        {
                            "panel": panel_label,
                            "blue_var": bv,
                            "stratum": s_name,
                            "dep_var": y_col,
                            "dep_desc": y_desc,
                            "purge_spec": spec_tag,
                            "focal_var": x_focal,
                            "n_events": res["n_obs"],
                            "n_basins_fe": res["n_fe"],
                            "n_clusters_5deg": res["n_clusters_5deg"],
                            "beta_focal": cf["beta"],
                            "beta_std_focal": cf["beta_std"],
                            "se_cl5": cf["se_cl5"],
                            "t_cl5": cf["t_cl5"],
                            "p_cl5": cf["p_cl5"],
                            "r2_within": res["r2_within"],
                        }
                    )

    out_df = pd.DataFrame(rows)
    out_path = OUT_MVP / "mvp_audit_test2_h2_nonlinear_p.csv"
    out_df.to_csv(out_path, index=False)
    logger.info("Saved Test 2 H2 nonlinear P purge -> %s (%d models)", out_path.name, len(out_df))
    return out_df


# ===========================================================================
# STRESS TEST 3: H3 Symmetric Clock `all_00` + Epoch-Local Baseline (`epoch_local_z`)
# ===========================================================================
def compute_panel_period_shifts(
    bundle: PanelBundle,
    p1_years: Tuple[int, int],
    p2_years: Tuple[int, int],
    green_vars: List[str],
    has_q: bool = False,
) -> pd.DataFrame:
    yrs = bundle.years_1d
    m1 = (yrs >= p1_years[0]) & (yrs <= p1_years[1])
    m2 = (yrs >= p2_years[0]) & (yrs <= p2_years[1])

    tp = bundle.raw["tp_mm"].astype(np.float64)
    vpd = bundle.raw["vpd_kpa"].astype(np.float64)
    cols_keep = [
        c for c in [
            "basin_id", "basin_class", "aridity_zone", "ai_oudin",
            "dor_pct", "ire_pct", "crp_pct", "cluster_5deg", "centroid_lat", "centroid_lon",
        ] if c in bundle.meta.columns
    ]
    out = bundle.meta[cols_keep].copy()

    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p_p1 = np.nanmean(tp[:, m1], axis=1)
        p_p2 = np.nanmean(tp[:, m2], axis=1)
        out["Delta_P_panel_mm"] = p_p2 - p_p1
        out["Delta_VPD_panel_kpa"] = np.nanmean(vpd[:, m2], axis=1) - np.nanmean(vpd[:, m1], axis=1)

        for gv in green_vars:
            if gv in bundle.raw:
                g_arr = bundle.raw[gv].astype(np.float64)
                g1 = np.nanmean(g_arr[:, m1], axis=1)
                g2 = np.nanmean(g_arr[:, m2], axis=1)
                gsd = np.nanstd(g_arr[:, m1], axis=1, ddof=1)
                out[f"Delta_{gv}_raw"] = g2 - g1
                out[f"Delta_{gv}_z"] = np.where((gsd > 1e-6) & np.isfinite(gsd), (g2 - g1) / gsd, np.nan)
                out[f"Greening_pos_{gv}"] = np.where(np.isfinite(g2 - g1), (g2 > g1).astype(np.float64), np.nan)

        if has_q and "Q_obs_mm" in bundle.raw:
            q_arr = bundle.raw["Q_obs_mm"].astype(np.float64)
            n_q1 = np.isfinite(q_arr[:, m1]).sum(axis=1)
            n_q2 = np.isfinite(q_arr[:, m2]).sum(axis=1)
            q1 = np.where(n_q1 >= 36, np.nanmean(q_arr[:, m1], axis=1), np.nan)
            q2 = np.where(n_q2 >= 36, np.nanmean(q_arr[:, m2], axis=1), np.nan)
            rr1 = np.where(p_p1 >= 10.0, np.clip(q1 / p_p1, 0.0, 2.0), np.nan)
            rr2 = np.where(p_p2 >= 10.0, np.clip(q2 / p_p2, 0.0, 2.0), np.nan)
            out["Delta_Q_P_panel"] = rr2 - rr1

    return out


def run_test3_single_epoch_pair(
    epoch_tag: str,
    panel_label: str,
    bundle: PanelBundle,
    df_ev_aug: pd.DataFrame,
    bv: str,
    green_vars: List[str],
    p1_years: Tuple[int, int],
    p2_years: Tuple[int, int],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if df_ev_aug.empty:
        return rows

    has_q = (bv == "Q_obs_mm")
    base_df = compute_panel_period_shifts(bundle, p1_years, p2_years, green_vars, has_q=has_q)

    # Compute Epoch-1-local and Epoch-2-local standardized anomaly cubes
    avail_gvs = [gv for gv in green_vars if gv in bundle.raw]
    z_ep1: Dict[str, np.ndarray] = {}
    z_ep2: Dict[str, np.ndarray] = {}
    for vn in set([bv] + avail_gvs):
        if vn in bundle.raw:
            z_ep1[vn] = compute_epoch_local_z(bundle.raw[vn], bundle.times, p1_years[0], p1_years[1], min_yr_per_mo=4)
            z_ep2[vn] = compute_epoch_local_z(bundle.raw[vn], bundle.times, p2_years[0], p2_years[1], min_yr_per_mo=4)

    ev = df_ev_aug.copy()
    if bundle.is_grace and "touches_grace_gap" in ev.columns:
        ev = ev[ev["touches_grace_gap"] == 0].copy()

    # Restrict to events belonging to Epoch 1 or Epoch 2
    yr = ev["t_end_year"].to_numpy(dtype=np.int32)
    in_p1 = (yr >= p1_years[0]) & (yr <= p1_years[1])
    in_p2 = (yr >= p2_years[0]) & (yr <= p2_years[1])
    ev = ev[in_p1 | in_p2].copy()
    if ev.empty:
        return rows

    yr_sub = ev["t_end_year"].to_numpy(dtype=np.int32)
    is_ep1 = (yr_sub >= p1_years[0]) & (yr_sub <= p1_years[1])
    b_idx = np.array([bundle.id_to_idx.get(bid, -1) for bid in ev["basin_id"]], dtype=np.int32)
    te_idx = np.array([bundle.date_to_idx.get(str(d), -1) for d in ev["t_end_date"]], dtype=np.int32)
    k_av = ev["avail_post_mo"].to_numpy(dtype=np.int32)
    n_sub = len(ev)

    # Populate epoch-local metrics per event using its own epoch's local baseline
    tb_eploc = np.full(n_sub, np.nan, dtype=np.float64)
    tb_eploc_int = np.full(n_sub, np.nan, dtype=np.float64)
    defb_eploc = np.full(n_sub, np.nan, dtype=np.float64)

    for i in range(n_sub):
        b = int(b_idx[i])
        te = int(te_idx[i])
        kav = int(k_av[i])
        if b < 0 or te < 0:
            continue
        zb = z_ep1[bv][b] if is_ep1[i] else z_ep2[bv][b]
        tb_eploc[i] = lag_discrete_all00(zb, te, kav)
        tb_eploc_int[i] = lag_submonthly_interp(zb, te, kav, clamp_k0_at_zero=False)
        defb_eploc[i] = deficit_6m(zb, te, kav)

    ev[f"T_blue_{bv}_eploc_00"] = tb_eploc
    ev[f"T_blue_{bv}_eploc_interp"] = tb_eploc_int
    ev[f"Deficit_blue_{bv}_eploc_6m"] = defb_eploc

    for gv in avail_gvs:
        tg_eploc = np.full(n_sub, np.nan, dtype=np.float64)
        tg_eploc_int = np.full(n_sub, np.nan, dtype=np.float64)
        defg_eploc = np.full(n_sub, np.nan, dtype=np.float64)
        # Also ensure detrend/notrend symmetric all_00 lags exist even if gv wasn't in original green_vars (e.g. gleam_et_mm on 24yr)
        tg_det_all = np.full(n_sub, np.nan, dtype=np.float64)
        tg_not_all = np.full(n_sub, np.nan, dtype=np.float64)
        defg_det = np.full(n_sub, np.nan, dtype=np.float64)

        zd_g_mat = bundle.z_det[gv]
        zn_g_mat = bundle.z_not[gv]
        for i in range(n_sub):
            b = int(b_idx[i])
            te = int(te_idx[i])
            kav = int(k_av[i])
            if b < 0 or te < 0:
                continue
            zg_loc = z_ep1[gv][b] if is_ep1[i] else z_ep2[gv][b]
            tg_eploc[i] = lag_discrete_all00(zg_loc, te, kav)
            tg_eploc_int[i] = lag_submonthly_interp(zg_loc, te, kav, clamp_k0_at_zero=False)
            defg_eploc[i] = deficit_6m(zg_loc, te, kav)

            tg_det_all[i] = lag_discrete_all00(zd_g_mat[b], te, kav)
            tg_not_all[i] = lag_discrete_all00(zn_g_mat[b], te, kav)
            defg_det[i] = deficit_6m(zd_g_mat[b], te, kav)

        ev[f"Delta_T_BG_{bv}_{gv}_eploc_all_00"] = tb_eploc - tg_eploc
        ev[f"Delta_T_BG_{bv}_{gv}_eploc_interp"] = tb_eploc_int - tg_eploc_int
        ev[f"Delta_Deficit_BG_{bv}_{gv}_eploc_6m"] = defb_eploc - defg_eploc

        ev[f"Delta_T_BG_{bv}_{gv}_det_all_00"] = pd.to_numeric(ev[f"T_blue_{bv}_00"], errors="coerce") - tg_det_all
        ev[f"Delta_T_BG_{bv}_{gv}_notrend_all_00"] = pd.to_numeric(ev[f"T_blue_{bv}_notrend_00"], errors="coerce") - tg_not_all
        ev[f"Delta_Deficit_BG_{bv}_{gv}_det_6m"] = pd.to_numeric(ev[f"Deficit_blue_{bv}_6m"], errors="coerce") - defg_det

    sample_groups: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("Reference_Natural", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("Regulated", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
        ("High_Reservoir_DOR_ge_10", lambda d: (d["dor_pct"] >= 10.0) & (d["ai_oudin"] >= 0.20)),
        ("High_Irrigation_IRE_ge_5", lambda d: (d["ire_pct"] >= 5.0) & (d["ai_oudin"] >= 0.20)),
    ]

    clock_subsets = [
        ("all_00", lambda d: pd.Series(True, index=d.index)),
        ("GS_terminated", lambda d: d["is_gs_terminated"] == 1),
    ]

    for clock_tag, clock_fn in clock_subsets:
        ev_c = ev[clock_fn(ev)].copy()
        if len(ev_c) < 40:
            continue
        ev_p1 = ev_c[(ev_c["t_end_year"] >= p1_years[0]) & (ev_c["t_end_year"] <= p1_years[1])]
        ev_p2 = ev_c[(ev_c["t_end_year"] >= p2_years[0]) & (ev_c["t_end_year"] <= p2_years[1])]

        agg_cols = [
            "spei_min", "P_post_1_6m", "VPD_post_1_6m",
            f"T_blue_{bv}_eploc_00", f"Deficit_blue_{bv}_eploc_6m",
            f"T_blue_{bv}_notrend_00", f"Deficit_blue_{bv}_notrend_6m",
        ]
        for gv in avail_gvs:
            agg_cols.extend([
                f"Delta_T_BG_{bv}_{gv}_eploc_all_00",
                f"Delta_T_BG_{bv}_{gv}_eploc_interp",
                f"Delta_Deficit_BG_{bv}_{gv}_eploc_6m",
                f"Delta_T_BG_{bv}_{gv}_det_all_00",
                f"Delta_Deficit_BG_{bv}_{gv}_det_6m",
                f"Delta_T_BG_{bv}_{gv}_notrend_all_00",
            ])
        if has_q and "Q_P_ratio_1_6m" in ev_c.columns:
            agg_cols.append("Q_P_ratio_1_6m")
        agg_cols = [c for c in dict.fromkeys(agg_cols) if c in ev_c.columns]

        g1 = ev_p1.groupby("basin_id")[agg_cols].mean().add_suffix("_P1")
        g2 = ev_p2.groupby("basin_id")[agg_cols].mean().add_suffix("_P2")
        m_ev = base_df.merge(g1, on="basin_id", how="left").merge(g2, on="basin_id", how="left")
        for c in agg_cols:
            m_ev[f"d_{c}"] = m_ev[f"{c}_P2"] - m_ev[f"{c}_P1"]

        ev_ctrls = ["d_P_post_1_6m", "d_VPD_post_1_6m", "d_spei_min"]

        for gv in avail_gvs:
            g_cont = f"Delta_{gv}_z"
            g_bin = f"Greening_pos_{gv}"
            if g_cont not in m_ev.columns:
                continue

            y_targets: List[Tuple[str, str, List[str], str]] = [
                ("epoch_local_z", f"d_Delta_T_BG_{bv}_{gv}_eploc_all_00", ev_ctrls, "Delta(Delta_T_BG) epoch_local_z all_00 (mo)"),
                ("epoch_local_z", f"d_Delta_T_BG_{bv}_{gv}_eploc_interp", ev_ctrls, "Delta(Delta_T_BG*) epoch_local_z sub-monthly (mo)"),
                ("epoch_local_z", f"d_Delta_Deficit_BG_{bv}_{gv}_eploc_6m", ev_ctrls, "Delta(Deficit_blue_6m - Deficit_green_6m) epoch_local_z"),
                ("epoch_local_z", f"d_T_blue_{bv}_eploc_00", ev_ctrls, "Delta(T_blue) epoch_local_z all_00 (mo)"),
                ("epoch_local_z", f"d_Deficit_blue_{bv}_eploc_6m", ev_ctrls, "Delta(Deficit_blue_6m) epoch_local_z (SD*mo)"),
                ("detrend_all_00", f"d_Delta_T_BG_{bv}_{gv}_det_all_00", ev_ctrls, "Delta(Delta_T_BG) detrend all_00 (mo)"),
                ("detrend_all_00", f"d_Delta_Deficit_BG_{bv}_{gv}_det_6m", ev_ctrls, "Delta(Deficit_blue_6m - Deficit_green_6m) detrend"),
                ("notrend_all_00", f"d_Delta_T_BG_{bv}_{gv}_notrend_all_00", ev_ctrls, "[Contrast] Delta(Delta_T_BG) notrend all_00 (mo)"),
            ]
            if has_q and "d_Q_P_ratio_1_6m" in m_ev.columns:
                y_targets.append(("flux_ratio", "d_Q_P_ratio_1_6m", ev_ctrls, "Post-drought Delta(Q_post/P_post) 1-6m"))
            if has_q and clock_tag == "all_00" and "Delta_Q_P_panel" in m_ev.columns:
                y_targets.append(("flux_ratio", "Delta_Q_P_panel", ["Delta_P_panel_mm", "Delta_VPD_panel_kpa"], "Multi-year panel Delta(Q/P)"))

            for s_name, s_fn in sample_groups:
                sub = m_ev[s_fn(m_ev)].copy()
                if len(sub) < 20:
                    continue
                for base_type, y_col, ctrls, y_desc in y_targets:
                    if y_col not in sub.columns:
                        continue
                    for x_col, x_tag in [(g_cont, f"Continuous_{gv}_Delta_z"), (g_bin, f"Binary_{gv}_Greening_gt_0")]:
                        res = fe_ols_cluster(sub, y_col, [x_col] + ctrls, cluster_col="cluster_5deg", fe_col=None, min_obs=20)
                        if res is None or x_col not in res["coefs"]:
                            continue
                        cf = res["coefs"][x_col]
                        rows.append(
                            {
                                "epoch_pair": epoch_tag,
                                "panel": panel_label,
                                "blue_var": bv,
                                "green_var": gv,
                                "clock_subset": clock_tag,
                                "baseline_type": base_type,
                                "sample": s_name,
                                "dep_var": y_col,
                                "dep_desc": y_desc,
                                "greening_predictor": x_tag,
                                "n_basins": res["n_obs"],
                                "n_clusters_5deg": res["n_clusters_5deg"],
                                "beta_greening": cf["beta"],
                                "beta_std_greening": cf["beta_std"],
                                "se_cl5": cf["se_cl5"],
                                "t_cl5": cf["t_cl5"],
                                "p_cl5": cf["p_cl5"],
                                "r2": res["r2_within"],
                                "dep_mean_shift": res["y_mean"],
                            }
                        )
    return rows


# ===========================================================================
# STRESS TEST 4: Same-Basin Spatial Nesting — Streamflow Buffering vs. TWSA Overdraft
# ===========================================================================
def run_test4_nested_q_vs_twsa(
    bundle_a: PanelBundle,
    df_a_aug: pd.DataFrame,
    bundle_b5: PanelBundle,
    df_b5_aug: pd.DataFrame,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Spatially nests Caravan stations inside HydroBASINS Level-5 GRACE polygons and evaluates
    `T_blue(TWSA) - T_blue(Q_obs)` and `Deficit_6m(TWSA) - Deficit_6m(Q_obs)` across:
      - Method 4A (`Sync_GaugeEvent`): At each Caravan gauge's non-gap GRACE-era severe drought
        termination `t_end` (`2002-04..2024-12`, excluding events touching `2017-07..2018-05`),
        tracks `Q_obs_mm` and parent Level-5 polygon `TWSA` over the EXACT same `[t_end, t_limit]` window.
      - Method 4B (`Matched_CoEvent_pm2m`): Matches Panel-A Caravan drought events and Panel-B
        Level-5 drought events whose `t_end` dates coincide within `<= 2` months.
      - Method 4C (`Basin_Paired_Mean`): Compares each nested Caravan gauge's mean GRACE-era
        post-drought `Q_obs` lag/deficit against its parent Level-5 polygon's mean `TWSA` lag/deficit.
    """
    lev5_gpkg = RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg"
    gdf5 = gpd.read_file(lev5_gpkg)[["HYBAS_ID", "geometry"]].copy()
    gdf5["HYBAS_ID"] = gdf5["HYBAS_ID"].astype(str)

    b5_meta = bundle_b5.meta.copy()
    b5_meta["basin_id"] = b5_meta["basin_id"].astype(str)
    valid_b5_ids = set(b5_meta["basin_id"])
    gdf5_valid = gdf5[gdf5["HYBAS_ID"].isin(valid_b5_ids)].copy()

    pa_meta = bundle_a.meta.copy()
    pa_meta["basin_id"] = pa_meta["basin_id"].astype(str)

    # Spatial join using Caravan catchment centroid, with fallback to gauge outlet coordinates
    pts_cent = gpd.GeoDataFrame(
        pa_meta[["basin_id"]],
        geometry=gpd.points_from_xy(pa_meta["centroid_lon"], pa_meta["centroid_lat"]),
        crs=gdf5_valid.crs,
    )
    j_cent = gpd.sjoin(pts_cent, gdf5_valid, how="inner", predicate="within")[["basin_id", "HYBAS_ID"]].drop_duplicates("basin_id")

    unmatched = pa_meta[~pa_meta["basin_id"].isin(set(j_cent["basin_id"]))]
    if len(unmatched) > 0 and "gauge_lon" in unmatched.columns:
        pts_g = gpd.GeoDataFrame(
            unmatched[["basin_id"]],
            geometry=gpd.points_from_xy(unmatched["gauge_lon"], unmatched["gauge_lat"]),
            crs=gdf5_valid.crs,
        )
        j_g = gpd.sjoin(pts_g, gdf5_valid, how="inner", predicate="within")[["basin_id", "HYBAS_ID"]].drop_duplicates("basin_id")
        j_all = pd.concat([j_cent, j_g], ignore_index=True).drop_duplicates("basin_id")
    else:
        j_all = j_cent

    b5_info = b5_meta[["basin_id", "basin_class", "dor_pct", "ire_pct", "UP_AREA", "SUB_AREA"]].rename(
        columns={
            "basin_id": "HYBAS_ID",
            "basin_class": "lev05_class",
            "dor_pct": "lev05_dor_pct",
            "ire_pct": "lev05_ire_pct",
            "UP_AREA": "lev05_up_area_km2",
            "SUB_AREA": "lev05_sub_area_km2",
        }
    )
    nest_map = j_all.merge(b5_info, on="HYBAS_ID", how="left")
    logger.info(
        "[Test 4] Spatially nested %d Caravan gauges into %d valid HydroBASINS Level-5 GRACE polygons",
        len(nest_map),
        nest_map["HYBAS_ID"].nunique(),
    )

    # Filter Caravan events to GRACE era (t_end >= 2002-04-01) and non-GRACE-gap recovery windows
    ev_a = df_a_aug.merge(nest_map, on="basin_id", how="inner")
    grace_gap_bool = np.asarray((bundle_b5.times >= GRACE_GAP_START) & (bundle_b5.times <= GRACE_GAP_END), dtype=bool)
    grace_start_idx = int(np.searchsorted(bundle_b5.times, GRACE_VALID_START))

    keep_rows = []
    for idx_r, r in ev_a.iterrows():
        ts_i = bundle_b5.date_to_idx.get(str(r["t_start_date"]), -1)
        te_i = bundle_b5.date_to_idx.get(str(r["t_end_date"]), -1)
        kav_i = int(r["avail_post_mo"])
        if te_i < grace_start_idx or ts_i < 0:
            continue
        if grace_gap_bool[ts_i : min(te_i + kav_i + 1, bundle_b5.n_t)].any():
            continue
        keep_rows.append(idx_r)

    ev_sync = ev_a.loc[keep_rows].copy().reset_index(drop=True)
    n_sync = len(ev_sync)
    logger.info("[Test 4] Retained %d non-gap GRACE-era nested Caravan drought events", n_sync)

    # Evaluate CSR & JPL TWSA at the exact same [t_end, t_end + avail_post_mo] window for each Caravan event
    b5_idx_arr = np.array([bundle_b5.id_to_idx.get(str(hid), -1) for hid in ev_sync["HYBAS_ID"]], dtype=np.int32)
    te_idx_arr = np.array([bundle_b5.date_to_idx.get(str(d), -1) for d in ev_sync["t_end_date"]], dtype=np.int32)
    kav_arr = ev_sync["avail_post_mo"].to_numpy(dtype=np.int32)

    for tw_var, tw_tag in [("csr_twsa_cm", "CSR"), ("jpl_twsa_cm", "JPL")]:
        z_tw = bundle_b5.z_det[tw_var]
        tw_t00 = np.full(n_sync, np.nan, dtype=np.float64)
        tw_tint = np.full(n_sync, np.nan, dtype=np.float64)
        tw_tsust = np.full(n_sync, np.nan, dtype=np.float64)
        tw_def6 = np.full(n_sync, np.nan, dtype=np.float64)

        for i in range(n_sync):
            b5 = int(b5_idx_arr[i])
            te = int(te_idx_arr[i])
            kav = int(kav_arr[i])
            if b5 < 0 or te < 0:
                continue
            z1 = z_tw[b5]
            tw_t00[i] = lag_discrete_all00(z1, te, kav)
            tw_tint[i] = lag_submonthly_interp(z1, te, kav, clamp_k0_at_zero=False)
            tw_tsust[i] = lag_sustained_2m(z1, te, kav, bundle_b5.n_t, mode="consec", submonthly=False)
            tw_def6[i] = deficit_6m(z1, te, kav)

        ev_sync[f"T_blue_{tw_tag}_all00"] = tw_t00
        ev_sync[f"T_blue_{tw_tag}_interp"] = tw_tint
        ev_sync[f"T_blue_{tw_tag}_sust2m"] = tw_tsust
        ev_sync[f"Deficit_6m_{tw_tag}"] = tw_def6

        ev_sync[f"Diff_T_blue_{tw_tag}_minus_Q_all00"] = tw_t00 - pd.to_numeric(ev_sync["T_blue_Q_obs_mm_00"], errors="coerce")
        ev_sync[f"Diff_T_blue_{tw_tag}_minus_Q_interp"] = tw_tint - pd.to_numeric(ev_sync["T_blue_Q_obs_mm_interp"], errors="coerce")
        ev_sync[f"Diff_T_blue_{tw_tag}_minus_Q_sust2m"] = tw_tsust - pd.to_numeric(ev_sync["T_blue_Q_obs_mm_sust2m_consec"], errors="coerce")
        ev_sync[f"Diff_Deficit_6m_{tw_tag}_minus_Q"] = tw_def6 - pd.to_numeric(ev_sync["Deficit_blue_Q_obs_mm_6m"], errors="coerce")

    ev_sync["log10_area_ratio"] = np.log10(
        np.maximum(pd.to_numeric(ev_sync["area_km2"], errors="coerce"), 1.0)
        / np.maximum(pd.to_numeric(ev_sync["lev05_up_area_km2"], errors="coerce"), 1.0)
    )

    # Also build Method 4B: Co-occurring Panel-A & Panel-B events (|t_end_A - t_end_B| <= 2 months)
    ev_b5_clean = df_b5_aug[df_b5_aug["touches_grace_gap"] == 0].copy()
    ev_b5_clean["HYBAS_ID"] = ev_b5_clean["basin_id"].astype(str)
    ev_b5_clean["te_dt"] = pd.to_datetime(ev_b5_clean["t_end_date"])
    ev_sync["te_dt"] = pd.to_datetime(ev_sync["t_end_date"])

    m_co = ev_sync[
        [
            "event_id", "basin_id", "HYBAS_ID", "basin_class", "lev05_class", "ai_oudin",
            "dor_pct", "ire_pct", "lev05_dor_pct", "lev05_ire_pct", "area_km2", "lev05_up_area_km2",
            "log10_area_ratio", "cluster_5deg", "spei_min", "P_post_1_6m", "te_dt",
            "T_blue_Q_obs_mm_00", "T_blue_Q_obs_mm_interp", "Deficit_blue_Q_obs_mm_6m",
        ]
    ].merge(
        ev_b5_clean[
            [
                "HYBAS_ID", "te_dt",
                "T_blue_csr_twsa_cm_00", "T_blue_csr_twsa_cm_interp", "Deficit_blue_csr_twsa_cm_6m",
                "T_blue_jpl_twsa_cm_00", "T_blue_jpl_twsa_cm_interp", "Deficit_blue_jpl_twsa_cm_6m",
            ]
        ].rename(columns={"te_dt": "te_dt_b5"}),
        on="HYBAS_ID",
        how="inner",
    )
    m_co["abs_mo_diff"] = ((m_co["te_dt"] - m_co["te_dt_b5"]).dt.days.abs() / 30.4375).round(1)
    m_co = m_co[m_co["abs_mo_diff"] <= 2.1].sort_values("abs_mo_diff").drop_duplicates("event_id").copy()
    for tw_var, tw_tag in [("csr_twsa_cm", "CSR"), ("jpl_twsa_cm", "JPL")]:
        m_co[f"Diff_T_blue_{tw_tag}_minus_Q_all00"] = m_co[f"T_blue_{tw_var}_00"] - m_co["T_blue_Q_obs_mm_00"]
        m_co[f"Diff_T_blue_{tw_tag}_minus_Q_interp"] = m_co[f"T_blue_{tw_var}_interp"] - m_co["T_blue_Q_obs_mm_interp"]
        m_co[f"Diff_Deficit_6m_{tw_tag}_minus_Q"] = m_co[f"Deficit_blue_{tw_var}_6m"] - m_co["Deficit_blue_Q_obs_mm_6m"]

    # Also build Method 4C: Gauge-level paired mean across GRACE-era events
    g_cols_num = [
        "ai_oudin", "dor_pct", "ire_pct", "lev05_dor_pct", "lev05_ire_pct",
        "area_km2", "lev05_up_area_km2", "log10_area_ratio", "spei_min", "P_post_1_6m",
        "T_blue_Q_obs_mm_00", "T_blue_Q_obs_mm_interp", "T_blue_Q_obs_mm_sust2m_consec", "Deficit_blue_Q_obs_mm_6m",
        "T_blue_CSR_all00", "T_blue_CSR_interp", "T_blue_CSR_sust2m", "Deficit_6m_CSR",
        "T_blue_JPL_all00", "T_blue_JPL_interp", "T_blue_JPL_sust2m", "Deficit_6m_JPL",
        "Diff_T_blue_CSR_minus_Q_all00", "Diff_T_blue_CSR_minus_Q_interp", "Diff_T_blue_CSR_minus_Q_sust2m", "Diff_Deficit_6m_CSR_minus_Q",
        "Diff_T_blue_JPL_minus_Q_all00", "Diff_T_blue_JPL_minus_Q_interp", "Diff_T_blue_JPL_minus_Q_sust2m", "Diff_Deficit_6m_JPL_minus_Q",
    ]
    g_paired = (
        ev_sync.groupby(["basin_id", "HYBAS_ID", "basin_class", "lev05_class", "cluster_5deg"], as_index=False)[g_cols_num]
        .mean()
    )

    out_rows: List[Dict[str, object]] = []

    datasets_4 = [
        ("4A_Sync_GaugeEvent_All", ev_sync[ev_sync["ai_oudin"] >= 0.20].copy()),
        ("4A_Sync_GaugeEvent_NestedScale_A_le_Lev05", ev_sync[(ev_sync["ai_oudin"] >= 0.20) & (ev_sync["area_km2"] <= ev_sync["lev05_up_area_km2"])].copy()),
        ("4B_Matched_CoEvent_pm2m", m_co[m_co["ai_oudin"] >= 0.20].copy()),
        ("4C_Gauge_Paired_Mean", g_paired[g_paired["ai_oudin"] >= 0.20].copy()),
    ]

    group_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("Gauge_Reference_Natural", lambda d: d["basin_class"] == "Reference_Natural"),
        ("Gauge_Regulated", lambda d: d["basin_class"] == "Regulated"),
        ("Gauge_High_Reservoir_DOR_ge_10", lambda d: d["dor_pct"] >= 10.0),
        ("Gauge_High_Irrigation_IRE_ge_5", lambda d: d["ire_pct"] >= 5.0),
        ("Concordant_Both_RefNatural", lambda d: (d["basin_class"] == "Reference_Natural") & (d["lev05_class"] == "Reference_Natural")),
        ("Concordant_Both_Regulated", lambda d: (d["basin_class"] == "Regulated") & (d["lev05_class"] == "Regulated")),
        ("RegGauge_in_RegLev05_HighRes", lambda d: (d["dor_pct"] >= 10.0) & (d["lev05_dor_pct"] >= 10.0)),
        ("RegGauge_in_RegLev05_HighIrr", lambda d: (d["ire_pct"] >= 5.0) & (d["lev05_ire_pct"] >= 5.0)),
    ]

    for method_tag, dset in datasets_4:
        if len(dset) < 30:
            continue
        for tw_tag in ["CSR", "JPL"]:
            metric_pairs = [
                (f"Diff_T_blue_{tw_tag}_minus_Q_all00", f"T_blue({tw_tag}) - T_blue(Q_obs) all_00 (mo)", f"T_blue_{tw_tag}_all00", "T_blue_Q_obs_mm_00"),
                (f"Diff_T_blue_{tw_tag}_minus_Q_interp", f"T_blue*({tw_tag}) - T_blue*(Q_obs) interp (mo)", f"T_blue_{tw_tag}_interp", "T_blue_Q_obs_mm_interp"),
                (f"Diff_T_blue_{tw_tag}_minus_Q_sust2m", f"T_blue({tw_tag}) - T_blue(Q_obs) sust2m (mo)", f"T_blue_{tw_tag}_sust2m", "T_blue_Q_obs_mm_sust2m_consec"),
                (f"Diff_Deficit_6m_{tw_tag}_minus_Q", f"Deficit_6m({tw_tag}) - Deficit_6m(Q_obs) (SD*mo)", f"Deficit_6m_{tw_tag}", "Deficit_blue_Q_obs_mm_6m"),
            ]
            for diff_col, diff_desc, tw_col, q_col in metric_pairs:
                if diff_col not in dset.columns:
                    continue

                # 1) Group mean estimates
                for g_name, g_fn in group_defs:
                    sub_g = dset[g_fn(dset)].copy()
                    sub_g = sub_g[np.isfinite(pd.to_numeric(sub_g[diff_col], errors="coerce"))]
                    if len(sub_g) < 15:
                        continue
                    res_g = fe_ols_cluster(sub_g, diff_col, [], cluster_col="cluster_5deg", fe_col=None, min_obs=15)
                    if res_g is None:
                        continue
                    c0 = res_g["coefs"]["const"]
                    tw_m = float(pd.to_numeric(sub_g[tw_col], errors="coerce").mean()) if tw_col in sub_g.columns else np.nan
                    q_m = float(pd.to_numeric(sub_g[q_col], errors="coerce").mean()) if q_col in sub_g.columns else np.nan
                    dv = sub_g[diff_col].to_numpy(dtype=np.float64)
                    out_rows.append(
                        {
                            "method": method_tag,
                            "grace_product": tw_tag,
                            "analysis_type": "Group_Mean",
                            "metric": diff_col,
                            "metric_desc": diff_desc,
                            "group_or_contrast": g_name,
                            "n_obs": res_g["n_obs"],
                            "n_gauges": int(sub_g["basin_id"].nunique()),
                            "n_lev05_polygons": int(sub_g["HYBAS_ID"].nunique()),
                            "n_clusters_5deg": res_g["n_clusters_5deg"],
                            "mean_TWSA_metric": tw_m,
                            "mean_Q_obs_metric": q_m,
                            "estimate_diff_or_beta": c0["beta"],
                            "median_diff": float(np.median(dv)),
                            "pct_twsa_slower_or_deeper": float(np.mean(dv > 0.0) * 100.0),
                            "se_cl5": c0["se_cl5"],
                            "t_cl5": c0["t_cl5"],
                            "p_cl5": c0["p_cl5"],
                        }
                    )

                # 2) Controlled difference-in-means regressions (Regulated / HighRes / HighIrr vs Reference_Natural)
                contrasts = [
                    ("Contrast_Regulated_vs_RefNat", dset[dset["basin_class"].isin(["Reference_Natural", "Regulated"])].copy(), lambda d: (d["basin_class"] == "Regulated").astype(float)),
                    ("Contrast_HighRes_DOR10_vs_RefNat", dset[(dset["basin_class"] == "Reference_Natural") | (dset["dor_pct"] >= 10.0)].copy(), lambda d: (d["dor_pct"] >= 10.0).astype(float)),
                    ("Contrast_HighIrr_IRE5_vs_RefNat", dset[(dset["basin_class"] == "Reference_Natural") | (dset["ire_pct"] >= 5.0)].copy(), lambda d: (d["ire_pct"] >= 5.0).astype(float)),
                    (
                        "Contrast_ConcordantReg_vs_ConcordantNat",
                        dset[
                            ((dset["basin_class"] == "Reference_Natural") & (dset["lev05_class"] == "Reference_Natural"))
                            | ((dset["basin_class"] == "Regulated") & (dset["lev05_class"] == "Regulated"))
                        ].copy(),
                        lambda d: (d["basin_class"] == "Regulated").astype(float),
                    ),
                ]
                ctrls_4 = [c for c in ["ai_oudin", "spei_min", "P_post_1_6m", "log10_area_ratio"] if c in dset.columns]
                for c_tag, sub_c, ind_fn in contrasts:
                    if len(sub_c) < 30:
                        continue
                    sub_c = sub_c.copy()
                    sub_c["treat_ind"] = ind_fn(sub_c)
                    for ctrl_mode, x_list in [("Unadjusted", ["treat_ind"]), ("Controlled_Climate_Scale", ["treat_ind"] + ctrls_4)]:
                        res_c = fe_ols_cluster(sub_c, diff_col, x_list, cluster_col="cluster_5deg", fe_col=None, min_obs=25)
                        if res_c is None or "treat_ind" not in res_c["coefs"]:
                            continue
                        cfc = res_c["coefs"]["treat_ind"]
                        out_rows.append(
                            {
                                "method": method_tag,
                                "grace_product": tw_tag,
                                "analysis_type": f"Difference_Regression_{ctrl_mode}",
                                "metric": diff_col,
                                "metric_desc": diff_desc,
                                "group_or_contrast": c_tag,
                                "n_obs": res_c["n_obs"],
                                "n_gauges": int(sub_c["basin_id"].nunique()),
                                "n_lev05_polygons": int(sub_c["HYBAS_ID"].nunique()),
                                "n_clusters_5deg": res_c["n_clusters_5deg"],
                                "mean_TWSA_metric": np.nan,
                                "mean_Q_obs_metric": np.nan,
                                "estimate_diff_or_beta": cfc["beta"],
                                "median_diff": np.nan,
                                "pct_twsa_slower_or_deeper": np.nan,
                                "se_cl5": cfc["se_cl5"],
                                "t_cl5": cfc["t_cl5"],
                                "p_cl5": cfc["p_cl5"],
                            }
                        )

    out_df = pd.DataFrame(out_rows)
    out_path = OUT_MVP / "mvp_audit_test4_nested_q_vs_twsa.csv"
    out_df.to_csv(out_path, index=False)
    logger.info("Saved Test 4 nested Q_obs vs TWSA -> %s (%d rows)", out_path.name, len(out_df))
    return out_df, ev_sync


# ===========================================================================
# 4-Panel Diagnostic Audit Plot (`outputs/mvp/mvp_audit_4panel.png`)
# ===========================================================================
def plot_audit_4panel(
    df_t1: pd.DataFrame,
    df_t2: pd.DataFrame,
    df_t3: pd.DataFrame,
    df_t4: pd.DataFrame,
    logger: logging.Logger,
) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.0,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.6), dpi=300)
    plt.subplots_adjust(hspace=0.33, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Test 1 H1 Calibration Ladder (RefNat All AI >= 0.2, GOSIF GPP)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    spec_order_a = [
        ("legacy_gs_00_Benchmark", "Legacy gs_00\n(asymmetric)"),
        ("a1_all00_EventPooled", "all_00\n(event-pooled)"),
        ("a2_all00_Cluster5deg_EqWt", "all_00\n(5°×5° equal-wt)"),
        ("b1_GS_terminated_all00_EventPooled", "GS_terminated\n(active GS, T2m>0°C)"),
        ("c1_sustained_2m_consec_EventPooled", "sustained_2m\n(t>=1, 2mo >=0 SD)"),
        ("d1_submonthly_Tstar_all00_EventPooled", "Sub-monthly T*\n(linear interp)"),
    ]
    panel_styles_a = [
        ("PanelA_Caravan", "Caravan $Q_{\\mathrm{obs}}$", "#1f78b4", "o", -0.18),
        ("PanelB_Lev05_CSR", "CSR GRACE TWSA (Lev-5)", "#d95f02", "s", 0.0),
        ("PanelB_Lev05_JPL", "JPL CRI TWSA (Lev-5)", "#7570b3", "^", +0.18),
    ]
    y_idx = np.arange(len(spec_order_a), dtype=np.float64)
    for pnl, lbl, col, mk, y_off in panel_styles_a:
        xs, xes, ys, meds = [], [], [], []
        for idx_s, (sp_code, _) in enumerate(spec_order_a):
            r = df_t1[
                (df_t1["panel"] == pnl)
                & (df_t1["green_var"] == "gpp")
                & (df_t1["stratum"] == "RefNat_All_AI_ge_0.2")
                & (df_t1["calib_spec"] == sp_code)
            ]
            if not r.empty:
                xs.append(float(r["mean_Delta_T_BG_mo"].iloc[0]))
                xes.append(1.96 * float(r["se_cl5"].iloc[0]))
                ys.append(idx_s + y_off)
                meds.append(float(r["median_Delta_T_BG_mo"].iloc[0]))
        if xs:
            ax_a.errorbar(
                xs, ys, xerr=xes, fmt=mk, color=col, markersize=5.8, linewidth=1.5,
                capsize=2.6, label=f"{lbl} (Mean ± 95% CI_cl5)"
            )
            ax_a.scatter(meds, ys, marker="|", s=75, linewidths=1.6, color=col, alpha=0.75)

    ax_a.axvline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels([lab for _, lab in spec_order_a])
    ax_a.set_ylim(len(spec_order_a) - 0.45, -0.55)
    ax_a.set_xlabel(r"Green–Blue Recovery Asymmetry $\Delta T_{\mathrm{BG}} = T_{\mathrm{blue}} - T_{\mathrm{green}}$ (months; `|` = median)")
    ax_a.set_title("(a) H1 Calibration: Symmetric Clock, GS-Terminated, Sustained & Sub-Monthly T*", fontweight="bold", loc="left")
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.6)
    ax_a.grid(True, linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Test 2 H2 Nonlinear P Purge & Denominator-Free Stress Ladder
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    spec_order_b = [
        ("0_Benchmark_Pge15_LinearP", "Benchmark: Linear P\n(P>=15, Delta Et/P)"),
        ("a_FilterPge30_Winsor199_LinearP", "(a) P>=30 + Winsor\n(Linear P, Delta Et/P)"),
        ("b1_Spline4df_InvP_Cont", "(b1) Spline(4df)+1/P\n(Delta Et/P)"),
        ("b2_Spline4df_InvP_BinaryGt0", "(b2) Spline(4df)+1/P\nI(Delta Et/P > 0)"),
        ("b3_Spline4df_InvP_WBDecileFE_Cont", "(b3) +Within-Basin\nP-Decile FE"),
        ("c1_NoDenom_Et_excess_1_3m", "(c1) No-Denom Raw\nEt_excess_1_3m"),
        ("c2_NoDenom_Et_anom_excess_1_3m", "(c2) No-Denom Deseas.\nEt_anom_excess_1_3m"),
        ("c3_PureRS_Delta_GPP_P_Spline4df_InvP", "(c3) Pure-RS GOSIF\nDelta(GPP/P) + NL-P"),
    ]
    panel_styles_b = [
        ("PanelA_Caravan", "Deficit_blue_Q_obs_mm_6m", "Caravan 6m $Q_{\\mathrm{obs}}$ Deficit", "#1f78b4", "o", -0.18),
        ("PanelB_Lev05_CSR", "Deficit_blue_csr_twsa_cm_6m", "CSR 6m TWSA Deficit", "#d95f02", "s", 0.0),
        ("PanelB_Lev05_JPL", "Deficit_blue_jpl_twsa_cm_6m", "JPL 6m TWSA Deficit", "#7570b3", "^", +0.18),
    ]
    yb_idx = np.arange(len(spec_order_b), dtype=np.float64)
    for pnl, dv, lbl, col, mk, y_off in panel_styles_b:
        xs, xes, ys = [], [], []
        for idx_s, (sp_code, _) in enumerate(spec_order_b):
            r = df_t2[
                (df_t2["panel"] == pnl)
                & (df_t2["stratum"] == "RefNat_All_AI_ge_0.2")
                & (df_t2["dep_var"] == dv)
                & (df_t2["purge_spec"] == sp_code)
            ]
            if not r.empty:
                b_raw = float(r["beta_focal"].iloc[0])
                b_std = float(r["beta_std_focal"].iloc[0])
                se_raw = float(r["se_cl5"].iloc[0])
                scale_f = abs(b_std / b_raw) if abs(b_raw) > 1e-12 else 0.0
                xs.append(b_std)
                xes.append(1.96 * se_raw * scale_f)
                ys.append(idx_s + y_off)
        if xs:
            ax_b.errorbar(xs, ys, xerr=xes, fmt=mk, color=col, markersize=5.4, linewidth=1.45, capsize=2.4, label=lbl)

    ax_b.axvline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    ax_b.set_yticks(yb_idx)
    ax_b.set_yticklabels([lab for _, lab in spec_order_b])
    ax_b.set_ylim(len(spec_order_b) - 0.45, -0.55)
    ax_b.set_xlabel(r"Standardized Effect $\beta_{\mathrm{std}}$ on 6m Blue-Water Deficit ($\pm 1.96\,\mathrm{SE}_{\mathrm{cl5}}$, Basin FE + InitBlue)")
    ax_b.set_title("(b) H2 Nonlinear P Purge & Denominator-Free Excess Et / Pure-RS Audit", fontweight="bold", loc="left")
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.6)
    ax_b.grid(True, linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (c): Test 3 H3 Epoch-Local Baseline (`epoch_local_z`) vs `notrend_all_00`
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    h3_groups = ["Reference_Natural", "Regulated", "High_Reservoir_DOR_ge_10", "High_Irrigation_IRE_ge_5"]
    h3_glabels = ["Ref. Natural", "Regulated", "High Reservoir\n(DOR >= 10%)", "High Irrigation\n(IRE >= 5%)"]
    xc_pos = np.arange(len(h3_groups), dtype=np.float64)

    h3_series = [
        ("1985_2004_vs_2005_2024", "PanelA_Caravan_Long", "gleam_et_mm", "Continuous_gleam_et_mm_Delta_z", "epoch_local_z", "d_Delta_Deficit_BG_Q_obs_mm_gleam_et_mm_eploc_6m", "Caravan 40yr $\\Delta\\mathrm{Deficit}_{\\mathrm{BG}}$ (`epoch_local_z`)", "#1f78b4", -0.27),
        ("2001_2012_vs_2013_2024", "PanelA_Caravan", "gpp", "Continuous_gpp_Delta_z", "epoch_local_z", "d_Delta_Deficit_BG_Q_obs_mm_gpp_eploc_6m", "Caravan 24yr $\\Delta\\mathrm{Deficit}_{\\mathrm{BG}}$ (`epoch_local_z`)", "#66a61e", -0.09),
        ("2002_2012_vs_2013_2024", "PanelB_Lev05_CSR", "gpp", "Continuous_gpp_Delta_z", "epoch_local_z", "d_Delta_Deficit_BG_csr_twsa_cm_gpp_eploc_6m", "CSR GRACE 22yr $\\Delta\\mathrm{Deficit}_{\\mathrm{BG}}$ (`epoch_local_z`)", "#d95f02", +0.09),
        ("2002_2012_vs_2013_2024", "PanelB_Lev05_JPL", "gpp", "Continuous_gpp_Delta_z", "epoch_local_z", "d_Delta_Deficit_BG_jpl_twsa_cm_gpp_eploc_6m", "JPL GRACE 22yr $\\Delta\\mathrm{Deficit}_{\\mathrm{BG}}$ (`epoch_local_z`)", "#7570b3", +0.27),
    ]
    bar_w = 0.17
    for ep_t, pnl, gv, x_pred, b_type, y_v, lbl, col, off in h3_series:
        vals, ses, sigs = [], [], []
        for grp_name in h3_groups:
            r = df_t3[
                (df_t3["epoch_pair"] == ep_t)
                & (df_t3["panel"] == pnl)
                & (df_t3["green_var"] == gv)
                & (df_t3["clock_subset"] == "all_00")
                & (df_t3["baseline_type"] == b_type)
                & (df_t3["sample"] == grp_name)
                & (df_t3["dep_var"] == y_v)
                & (df_t3["greening_predictor"] == x_pred)
            ]
            if not r.empty:
                b_raw = float(r["beta_greening"].iloc[0])
                b_std = float(r["beta_std_greening"].iloc[0])
                se_raw = float(r["se_cl5"].iloc[0])
                sc = abs(b_std / b_raw) if abs(b_raw) > 1e-12 else 0.0
                vals.append(b_std)
                ses.append(se_raw * sc)
                sigs.append(sig_tag(float(r["p_cl5"].iloc[0])))
            else:
                vals.append(0.0)
                ses.append(0.0)
                sigs.append("")
        bars = ax_c.bar(
            xc_pos + off, vals, width=bar_w, yerr=ses, color=col, edgecolor="#222222",
            linewidth=0.55, capsize=2.2, error_kw={"elinewidth": 0.85}, label=lbl
        )
        for bx, v_b, e_b, sg in zip(bars, vals, ses, sigs):
            if sg and sg != "ns":
                yp = v_b + e_b + 0.015 if v_b >= 0 else v_b - e_b - 0.035
                ax_c.text(bx.get_x() + bx.get_width() / 2.0, yp, sg, ha="center", va="center", fontsize=7.5, fontweight="bold")

    ax_c.axhline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    ax_c.margins(y=0.18)
    ax_c.set_xticks(xc_pos)
    ax_c.set_xticklabels(h3_glabels)
    ax_c.set_ylabel(r"Greening $\beta_{\mathrm{std}}$ ($\pm 1\,\mathrm{SE}_{\mathrm{cl5}}$) on $\Delta(\mathrm{Deficit}_{\mathrm{blue}} - \mathrm{Deficit}_{\mathrm{green}})$")
    ax_c.set_title("(c) H3 Epoch-Local Baseline (`epoch_local_z`, `all_00`) Greening First-Differences", fontweight="bold", loc="left")
    ax_c.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.3)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (d): Test 4 Nested Same-Basin TWSA vs. Q_obs Divergence
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    t4_groups = [
        ("Gauge_Reference_Natural", "Ref. Natural"),
        ("Gauge_Regulated", "Regulated"),
        ("Gauge_High_Reservoir_DOR_ge_10", "High Reservoir\n(DOR >= 10%)"),
        ("Gauge_High_Irrigation_IRE_ge_5", "High Irrigation\n(IRE >= 5%)"),
    ]
    xd_pos = np.arange(len(t4_groups), dtype=np.float64)

    sub_t4 = df_t4[(df_t4["method"] == "4A_Sync_GaugeEvent_All") & (df_t4["analysis_type"] == "Group_Mean")]
    handles_d, labels_d = [], []
    for tw_tag, col_t, col_def, off_t, off_def in [
        ("CSR", "#1f78b4", "#a6cee3", -0.25, +0.08),
        ("JPL", "#d95f02", "#fdbf6f", -0.08, +0.25),
    ]:
        # Left axis: T_blue(TWSA) - T_blue(Q_obs) (all_00, months)
        t_means, t_ses = [], []
        d_means, d_ses = [], []
        for g_code, _ in t4_groups:
            rt = sub_t4[(sub_t4["grace_product"] == tw_tag) & (sub_t4["metric"] == f"Diff_T_blue_{tw_tag}_minus_Q_all00") & (sub_t4["group_or_contrast"] == g_code)]
            rd = sub_t4[(sub_t4["grace_product"] == tw_tag) & (sub_t4["metric"] == f"Diff_Deficit_6m_{tw_tag}_minus_Q") & (sub_t4["group_or_contrast"] == g_code)]
            t_means.append(float(rt["estimate_diff_or_beta"].iloc[0]) if not rt.empty else np.nan)
            t_ses.append(float(rt["se_cl5"].iloc[0]) if not rt.empty else 0.0)
            d_means.append(float(rd["estimate_diff_or_beta"].iloc[0]) if not rd.empty else np.nan)
            d_ses.append(float(rd["se_cl5"].iloc[0]) if not rd.empty else 0.0)

        b1 = ax_d.bar(
            xd_pos + off_t, t_means, width=0.15, yerr=t_ses, color=col_t, edgecolor="#222222",
            linewidth=0.6, capsize=2.3, error_kw={"elinewidth": 0.9},
            label=f"{tw_tag}: $T_{{\\mathrm{{blue}}}}(\\mathrm{{TWSA}}) - T_{{\\mathrm{{blue}}}}(Q_{{\\mathrm{{obs}}}})$ (mo)"
        )
        b2 = ax_d2.bar(
            xd_pos + off_def, d_means, width=0.15, yerr=d_ses, color=col_def, edgecolor="#222222",
            linewidth=0.6, hatch="//", capsize=2.3, error_kw={"elinewidth": 0.9},
            label=f"{tw_tag}: $\\mathrm{{Deficit}}_{{6\\mathrm{{m}}}}(\\mathrm{{TWSA}}) - \\mathrm{{Deficit}}_{{6\\mathrm{{m}}}}(Q_{{\\mathrm{{obs}}}})$"
        )
        handles_d.extend([b1, b2])
        labels_d.extend([
            f"{tw_tag}: $\\Delta T_{{\\mathrm{{blue}}}}(\\mathrm{{TWSA}} - Q_{{\\mathrm{{obs}}}})$ (mo)",
            f"{tw_tag}: $\\Delta \\mathrm{{Deficit}}_{{6\\mathrm{{m}}}}(\\mathrm{{TWSA}} - Q_{{\\mathrm{{obs}}}})$ (SD$\\cdot$mo)",
        ])

    ax_d.axhline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    ax_d.set_xticks(xd_pos)
    ax_d.set_xticklabels([lab for _, lab in t4_groups])
    ax_d.set_ylabel(r"Lag Difference $T_{\mathrm{blue}}(\mathrm{TWSA}) - T_{\mathrm{blue}}(Q_{\mathrm{obs}})$ ($\pm 1\,\mathrm{SE}_{\mathrm{cl5}}$, mo)", color="#1f4e78")
    ax_d2.set_ylabel(r"6m Deficit Diff. $\mathrm{Deficit}_{6\mathrm{m}}(\mathrm{TWSA}) - \mathrm{Deficit}_{6\mathrm{m}}(Q_{\mathrm{obs}})$ (hatched)", color="#8c4700")
    ax_d.set_title("(d) Nested Caravan-in-Lev05 GRACE: Streamflow Buffering vs. TWSA Overdraft", fontweight="bold", loc="left")
    ax_d.legend(handles_d, labels_d, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.35)

    fig.suptitle(
        "Methodological De-Artifacting & Stress-Test Audit: Green–Blue Post-Drought Rewetting Asymmetry",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    out_png = OUT_MVP / "mvp_audit_4panel.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved 4-panel audit plot -> %s (%.2f MB)", out_png.name, out_png.stat().st_size / 1e6)
    return out_png


# ===========================================================================
# Unvarnished Markdown Report Generator (`outputs/mvp/MVP_AUDIT_STRESS_REPORT.md`)
# ===========================================================================
def generate_audit_markdown(
    df_t1: pd.DataFrame,
    df_t2: pd.DataFrame,
    df_t3: pd.DataFrame,
    df_t4: pd.DataFrame,
    logger: logging.Logger,
) -> Path:
    md: List[str] = []
    md.append("# MVP Methodological Audit & Stress-Test Report (`MVP_AUDIT_STRESS_REPORT.md`)")
    md.append("")
    md.append(f"- **Generated UTC**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`")
    md.append("- **Script**: `src/mvp/05_mvp_audit_stress_tests.py`")
    md.append("- **Inference Protocol**: All parametric regressions and group-mean tests strictly report `5° × 5°` spatial cluster-robust standard errors (`SE_cl5`, Liang–Zeger small-sample finite-cluster adjustment, `df = G - 1`) and two-sided `p_cl5`. Every significant, attenuated, null, and sign-flipped result is reported without beautification or selective omission.")
    md.append("")

    # ------------------------------------------------------------------
    # TEST 1
    # ------------------------------------------------------------------
    md.append("## 1. Stress Test 1: H1 Symmetric Clock (`all_00`), Sustained Recovery (`sustained_2m`) & Sub-Monthly Linear Interpolation (`T*`)")
    md.append("")
    md.append("### 1.1 Reference Natural (`AI >= 0.2`) Calibration Ladder Across `GOSIF GPP` and `MODIS NIRv`")
    t1_core = df_t1[
        df_t1["panel"].isin(["PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"])
        & (df_t1["stratum"] == "RefNat_All_AI_ge_0.2")
    ].copy()
    t1_disp = pd.DataFrame(
        {
            "Panel": t1_core["panel"],
            "Green": t1_core["green_var"],
            "Spec": t1_core["calib_spec"],
            "N_ev": t1_core["n_events"],
            "N_bas": t1_core["n_basins"],
            "N_cl5": t1_core["n_clusters_5deg"],
            "T_green": t1_core["mean_T_green_mo"].round(3),
            "T_blue": t1_core["mean_T_blue_mo"].round(3),
            "Mean_dT_BG": t1_core["mean_Delta_T_BG_mo"].round(3),
            "Med": t1_core["median_Delta_T_BG_mo"].round(3),
            "P75": t1_core["p75_Delta_T_BG_mo"].round(3),
            "P90": t1_core["p90_Delta_T_BG_mo"].round(3),
            "%Pos": t1_core["pct_pos"].round(1),
            "%Zero": t1_core["pct_zero"].round(1),
            "SE_cl5": t1_core["se_cl5"].round(3),
            "p_cl5": t1_core["p_cl5"].apply(fmt_p),
            "Sig": t1_core["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t1_disp))
    md.append("")

    md.append("### 1.2 Aridity & Management Stratification Under Symmetric `all_00`, `GS_terminated`, `sustained_2m`, and Sub-Monthly `T*` (`GOSIF GPP`)")
    t1_strat = df_t1[
        df_t1["panel"].isin(["PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"])
        & (df_t1["green_var"] == "gpp")
        & df_t1["calib_spec"].isin([
            "a1_all00_EventPooled",
            "a2_all00_Cluster5deg_EqWt",
            "b1_GS_terminated_all00_EventPooled",
            "c1_sustained_2m_consec_EventPooled",
            "d1_submonthly_Tstar_all00_EventPooled",
            "d5_submonthly_Tstar_sustained_2m",
        ])
        & (df_t1["stratum"] != "RefNat_All_AI_ge_0.2")
    ].copy()
    t1_sdisp = pd.DataFrame(
        {
            "Panel": t1_strat["panel"],
            "Stratum": t1_strat["stratum"],
            "Spec": t1_strat["calib_spec"],
            "N_ev": t1_strat["n_events"],
            "N_cl5": t1_strat["n_clusters_5deg"],
            "Mean_dT_BG": t1_strat["mean_Delta_T_BG_mo"].round(3),
            "Med": t1_strat["median_Delta_T_BG_mo"].round(3),
            "P75": t1_strat["p75_Delta_T_BG_mo"].round(3),
            "P90": t1_strat["p90_Delta_T_BG_mo"].round(3),
            "%Pos": t1_strat["pct_pos"].round(1),
            "SE_cl5": t1_strat["se_cl5"].round(3),
            "p_cl5": t1_strat["p_cl5"].apply(fmt_p),
            "Sig": t1_strat["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t1_sdisp))
    md.append("")

    # ------------------------------------------------------------------
    # TEST 2
    # ------------------------------------------------------------------
    md.append("## 2. Stress Test 2: H2 Nonlinear Precipitation Purge (`ns(P, 4 df) + 1/P` / Within-Basin P-Decile FE) & Denominator-Free Cross-Validation")
    md.append("")
    md.append("> **Fixed Effects & Baseline Controls in EVERY Model Below**: `Basin_FE` (`basin_id` demeaned, dropping singletons) + `InitBlueCtrl` (pre-termination blue-water anomaly `z_blue[t_end - 1]`) + `P_post_1_6m` + `spei_min` + `drought_duration_mo` + `VPD_post_1_3m`. Nonlinear specifications enforce `P_post_1_3m >= 30 mm`, 1%–99% Winsorization, 4-df centered natural cubic spline of `P_post_1_3m`, and explicit `1 / P_post_1_3m` (plus within-basin `P_post_1_3m` decile FE in `b3`/`b4`).")
    md.append("")

    md.append("### 2.1 Full Purge Ladder on `Reference_Natural` (`All, AI >= 0.2`) Across All Dependent Variables")
    t2_all = df_t2[df_t2["stratum"] == "RefNat_All_AI_ge_0.2"].copy()
    t2_adisp = pd.DataFrame(
        {
            "Panel": t2_all["panel"],
            "Dep_Var": t2_all["dep_var"],
            "Purge_Spec": t2_all["purge_spec"],
            "Focal_Predictor": t2_all["focal_var"],
            "N_ev": t2_all["n_events"],
            "N_bas": t2_all["n_basins_fe"],
            "N_cl5": t2_all["n_clusters_5deg"],
            "beta": t2_all["beta_focal"].round(4),
            "beta_std": t2_all["beta_std_focal"].round(4),
            "SE_cl5": t2_all["se_cl5"].round(4),
            "t_cl5": t2_all["t_cl5"].round(2),
            "p_cl5": t2_all["p_cl5"].apply(fmt_p),
            "Sig": t2_all["p_cl5"].apply(sig_tag),
            "R2_w": t2_all["r2_within"].round(4),
        }
    )
    md.append(df_to_md(t2_adisp))
    md.append("")

    md.append("### 2.2 Four-Stratum Aridity Breakdown (`All >= 0.2`, `Arid/Semiarid 0.2–0.65`, `Subhumid 0.65–1.0`, `Humid >= 1.0`, plus `Regulated`) Under Strict Nonlinear P Purge")
    t2_arid = df_t2[
        df_t2["purge_spec"].isin([
            "b1_Spline4df_InvP_Cont",
            "b2_Spline4df_InvP_BinaryGt0",
            "b3_Spline4df_InvP_WBDecileFE_Cont",
            "c1_NoDenom_Et_excess_1_3m",
            "c2_NoDenom_Et_anom_excess_1_3m",
            "c3_PureRS_Delta_GPP_P_Spline4df_InvP",
        ])
        & (
            df_t2["dep_var"].str.startswith("Deficit_blue_")
            | df_t2["dep_var"].str.endswith("_interp")
            | df_t2["dep_var"].str.endswith("_sust2m_consec")
        )
    ].copy()
    t2_sdisp = pd.DataFrame(
        {
            "Panel": t2_arid["panel"],
            "Stratum": t2_arid["stratum"],
            "Dep_Var": t2_arid["dep_var"],
            "Purge_Spec": t2_arid["purge_spec"],
            "N_ev": t2_arid["n_events"],
            "N_cl5": t2_arid["n_clusters_5deg"],
            "beta": t2_arid["beta_focal"].round(4),
            "beta_std": t2_arid["beta_std_focal"].round(4),
            "SE_cl5": t2_arid["se_cl5"].round(4),
            "t_cl5": t2_arid["t_cl5"].round(2),
            "p_cl5": t2_arid["p_cl5"].apply(fmt_p),
            "Sig": t2_arid["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t2_sdisp))
    md.append("")

    # ------------------------------------------------------------------
    # TEST 3
    # ------------------------------------------------------------------
    md.append("## 3. Stress Test 3: H3 Symmetric Clock (`all_00` & `GS_terminated`) + Epoch-Local Baseline (`epoch_local_z`) Re-Estimation")
    md.append("")
    md.append("> **Controls in every cross-epoch first-difference model**: `Delta_P_post_1_6m`, `Delta_VPD_post_1_6m`, `Delta_SPEI_min` (`Delta_P_panel_mm` and `Delta_VPD_panel_kpa` for multi-year runoff ratio `Delta_Q_P_panel`). `epoch_local_z` standardizes Epoch 1 and Epoch 2 strictly by each sub-period's own internal monthly mean and SD (`ddof=1`), removing secular greening mean-shift artifacts.")
    md.append("")

    md.append("### 3.1 Primary `epoch_local_z` vs. `notrend_all_00` & `detrend_all_00` Contrast (`all_00` Symmetric Clock, Primary Green Predictors)")
    t3_prim = df_t3[
        (df_t3["clock_subset"] == "all_00")
        & (
            ((df_t3["panel"] == "PanelA_Caravan_Long") & (df_t3["green_var"] == "gleam_et_mm"))
            | ((df_t3["panel"] != "PanelA_Caravan_Long") & (df_t3["green_var"] == "gpp"))
        )
        & df_t3["greening_predictor"].str.startswith("Continuous_")
    ].copy()
    t3_pdisp = pd.DataFrame(
        {
            "Epoch": t3_prim["epoch_pair"],
            "Panel": t3_prim["panel"],
            "Baseline": t3_prim["baseline_type"],
            "Sample": t3_prim["sample"],
            "Dep_Diff": t3_prim["dep_var"],
            "N_bas": t3_prim["n_basins"],
            "N_cl5": t3_prim["n_clusters_5deg"],
            "Mean_Shift": t3_prim["dep_mean_shift"].round(3),
            "beta": t3_prim["beta_greening"].round(4),
            "beta_std": t3_prim["beta_std_greening"].round(4),
            "SE_cl5": t3_prim["se_cl5"].round(4),
            "t_cl5": t3_prim["t_cl5"].round(2),
            "p_cl5": t3_prim["p_cl5"].apply(fmt_p),
            "Sig": t3_prim["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t3_pdisp))
    md.append("")

    md.append("### 3.2 `GS_terminated` Subset & Binary Greening / `MODIS NIRv` Cross-Checks Under `epoch_local_z`")
    t3_gs = df_t3[
        (df_t3["baseline_type"] == "epoch_local_z")
        & (
            (df_t3["clock_subset"] == "GS_terminated")
            | df_t3["greening_predictor"].str.startswith("Binary_")
            | (df_t3["green_var"] == "nirv")
        )
        & (
            df_t3["dep_var"].str.contains("Delta_T_BG")
            | df_t3["dep_var"].str.contains("Delta_Deficit_BG")
        )
        & (
            ((df_t3["clock_subset"] == "GS_terminated") & df_t3["greening_predictor"].str.startswith("Continuous_") & df_t3["green_var"].isin(["gpp", "gleam_et_mm"]))
            | ((df_t3["clock_subset"] == "all_00") & (df_t3["green_var"] == "nirv") & df_t3["greening_predictor"].str.startswith("Continuous_") & df_t3["dep_var"].str.endswith("eploc_6m"))
            | ((df_t3["clock_subset"] == "all_00") & df_t3["green_var"].isin(["gpp", "gleam_et_mm"]) & df_t3["greening_predictor"].str.startswith("Binary_") & df_t3["dep_var"].str.endswith("eploc_6m"))
        )
    ].copy()
    t3_gdisp = pd.DataFrame(
        {
            "Epoch": t3_gs["epoch_pair"],
            "Panel": t3_gs["panel"],
            "Clock": t3_gs["clock_subset"],
            "Green": t3_gs["green_var"],
            "Predictor": t3_gs["greening_predictor"],
            "Sample": t3_gs["sample"],
            "Dep_Diff": t3_gs["dep_var"],
            "N_bas": t3_gs["n_basins"],
            "N_cl5": t3_gs["n_clusters_5deg"],
            "beta": t3_gs["beta_greening"].round(4),
            "SE_cl5": t3_gs["se_cl5"].round(4),
            "p_cl5": t3_gs["p_cl5"].apply(fmt_p),
            "Sig": t3_gs["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t3_gdisp))
    md.append("")

    # ------------------------------------------------------------------
    # TEST 4
    # ------------------------------------------------------------------
    md.append("## 4. Stress Test 4: Same-Basin Spatial Nesting — Streamflow Buffering (`Q_obs`) vs. Total Water Storage Overdraft (`GRACE TWSA`)")
    md.append("")
    md.append("### 4.1 Group Means of `T_blue(TWSA) - T_blue(Q_obs)` & `Deficit_6m(TWSA) - Deficit_6m(Q_obs)` Across Nested Caravan Gauges")
    t4_gm = df_t4[df_t4["analysis_type"] == "Group_Mean"].copy()
    t4_gdisp = pd.DataFrame(
        {
            "Method": t4_gm["method"],
            "GRACE": t4_gm["grace_product"],
            "Metric": t4_gm["metric"],
            "Group": t4_gm["group_or_contrast"],
            "N_obs": t4_gm["n_obs"],
            "N_gauge": t4_gm["n_gauges"],
            "N_Lev05": t4_gm["n_lev05_polygons"],
            "N_cl5": t4_gm["n_clusters_5deg"],
            "Mean_TWSA": t4_gm["mean_TWSA_metric"].round(3),
            "Mean_Q": t4_gm["mean_Q_obs_metric"].round(3),
            "Mean_Diff": t4_gm["estimate_diff_or_beta"].round(3),
            "Med_Diff": t4_gm["median_diff"].round(3),
            "%TWSA>Q": t4_gm["pct_twsa_slower_or_deeper"].round(1),
            "SE_cl5": t4_gm["se_cl5"].round(3),
            "p_cl5": t4_gm["p_cl5"].apply(fmt_p),
            "Sig": t4_gm["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t4_gdisp))
    md.append("")

    md.append("### 4.2 Controlled Group-Difference Regressions (`Regulated`, `High_Reservoir DOR>=10%`, `High_Irrigation IRE>=5%` vs. `Reference_Natural`)")
    t4_reg = df_t4[df_t4["analysis_type"] != "Group_Mean"].copy()
    t4_rdisp = pd.DataFrame(
        {
            "Method": t4_reg["method"],
            "GRACE": t4_reg["grace_product"],
            "Model": t4_reg["analysis_type"].str.replace("Difference_Regression_", ""),
            "Metric": t4_reg["metric"],
            "Contrast": t4_reg["group_or_contrast"],
            "N_obs": t4_reg["n_obs"],
            "N_gauge": t4_reg["n_gauges"],
            "N_cl5": t4_reg["n_clusters_5deg"],
            "beta_Diff": t4_reg["estimate_diff_or_beta"].round(4),
            "SE_cl5": t4_reg["se_cl5"].round(4),
            "t_cl5": t4_reg["t_cl5"].round(2),
            "p_cl5": t4_reg["p_cl5"].apply(fmt_p),
            "Sig": t4_reg["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t4_rdisp))
    md.append("")

    # ------------------------------------------------------------------
    # Section 5: Programmatic Unvarnished Executive Audit Verdict
    # ------------------------------------------------------------------
    md.append("## 5. Unvarnished Methodological Audit Verdict (Surviving Signals vs. Exposed Artifacts)")
    md.append("")

    def _get_t1(pnl: str, sp: str, gv: str = "gpp", st: str = "RefNat_All_AI_ge_0.2") -> Optional[pd.Series]:
        r = df_t1[(df_t1["panel"] == pnl) & (df_t1["calib_spec"] == sp) & (df_t1["green_var"] == gv) & (df_t1["stratum"] == st)]
        return r.iloc[0] if not r.empty else None

    md.append("### 5.1 Verdict on Test 1 (H1 Symmetric Clock, Sustained Recovery & Sub-Monthly Interpolation)")
    for pnl_code, pnl_name in [
        ("PanelA_Caravan", "Caravan `Q_obs`"),
        ("PanelB_Lev05_CSR", "Level-5 CSR GRACE `TWSA`"),
        ("PanelB_Lev05_JPL", "Level-5 JPL CRI `TWSA`"),
    ]:
        r_a1 = _get_t1(pnl_code, "a1_all00_EventPooled")
        r_a2 = _get_t1(pnl_code, "a2_all00_Cluster5deg_EqWt")
        r_b1 = _get_t1(pnl_code, "b1_GS_terminated_all00_EventPooled")
        r_c1 = _get_t1(pnl_code, "c1_sustained_2m_consec_EventPooled")
        r_d1 = _get_t1(pnl_code, "d1_submonthly_Tstar_all00_EventPooled")
        if all(x is not None for x in [r_a1, r_a2, r_b1, r_c1, r_d1]):
            md.append(
                f"- **{pnl_name} (`RefNat, AI >= 0.2`, GOSIF GPP)**: "
                f"Symmetric `all_00` pooled = **`{r_a1['mean_Delta_T_BG_mo']:+.3f} ± {r_a1['se_cl5']:.3f} mo`** (`p_cl5 = {fmt_p(r_a1['p_cl5'])}`, Med `{r_a1['median_Delta_T_BG_mo']:+.2f}`, `%Pos = {r_a1['pct_pos']:.1f}%`); "
                f"`5°×5°` equal-weighted = **`{r_a2['mean_Delta_T_BG_mo']:+.3f} ± {r_a2['se_cl5']:.3f} mo`** (`p_cl5 = {fmt_p(r_a2['p_cl5'])}`, `N_cl5 = {int(r_a2['n_clusters_5deg'])}`); "
                f"`GS_terminated` (`T2m > 0°C` active GS) = **`{r_b1['mean_Delta_T_BG_mo']:+.3f} ± {r_b1['se_cl5']:.3f} mo`** (`p_cl5 = {fmt_p(r_b1['p_cl5'])}`); "
                f"`sustained_2m` (`t >= 1` consecutive 2 mo) = **`{r_c1['mean_Delta_T_BG_mo']:+.3f} ± {r_c1['se_cl5']:.3f} mo`** (`p_cl5 = {fmt_p(r_c1['p_cl5'])}`, Med `{r_c1['median_Delta_T_BG_mo']:+.2f}`, `%Pos = {r_c1['pct_pos']:.1f}%`); "
                f"sub-monthly linear `T*` = **`{r_d1['mean_Delta_T_BG_mo']:+.3f} ± {r_d1['se_cl5']:.3f} mo`** (`p_cl5 = {fmt_p(r_d1['p_cl5'])}`, Med `{r_d1['median_Delta_T_BG_mo']:+.3f}`, P75 `{r_d1['p75_Delta_T_BG_mo']:+.2f}`, P90 `{r_d1['p90_Delta_T_BG_mo']:+.2f}`, `%Pos = {r_d1['pct_pos']:.1f}%`)."
            )
    md.append("")

    md.append("### 5.2 Verdict on Test 2 (H2 Nonlinear Precipitation Purge & Denominator Robustness)")
    for pnl_code, dv_col, pnl_name in [
        ("PanelA_Caravan", "Deficit_blue_Q_obs_mm_6m", "Caravan `Deficit_blue_6m`"),
        ("PanelB_Lev05_CSR", "Deficit_blue_csr_twsa_cm_6m", "CSR GRACE `Deficit_blue_6m`"),
        ("PanelB_Lev05_JPL", "Deficit_blue_jpl_twsa_cm_6m", "JPL GRACE `Deficit_blue_6m`"),
    ]:
        sub2 = df_t2[(df_t2["panel"] == pnl_code) & (df_t2["stratum"] == "RefNat_All_AI_ge_0.2") & (df_t2["dep_var"] == dv_col)].set_index("purge_spec")
        if {"0_Benchmark_Pge15_LinearP", "b1_Spline4df_InvP_Cont", "c1_NoDenom_Et_excess_1_3m", "c2_NoDenom_Et_anom_excess_1_3m", "c3_PureRS_Delta_GPP_P_Spline4df_InvP"}.issubset(sub2.index):
            r0 = sub2.loc["0_Benchmark_Pge15_LinearP"]
            rb1 = sub2.loc["b1_Spline4df_InvP_Cont"]
            rc1 = sub2.loc["c1_NoDenom_Et_excess_1_3m"]
            rc2 = sub2.loc["c2_NoDenom_Et_anom_excess_1_3m"]
            rc3 = sub2.loc["c3_PureRS_Delta_GPP_P_Spline4df_InvP"]
            md.append(
                f"- **{pnl_name} (`RefNat, AI >= 0.2`, `Basin_FE + InitBlueCtrl`)**: "
                f"Benchmark linear-P `Delta(Et/P)` `beta_std = {r0['beta_std_focal']:+.4f}` (`p_cl5 = {fmt_p(r0['p_cl5'])}`) -> "
                f"after `P >= 30 mm` + Winsor + `ns(P, 4 df) + 1/P`: **`beta_std = {rb1['beta_std_focal']:+.4f}`** (`beta = {rb1['beta_focal']:+.4f} ± {rb1['se_cl5']:.4f}`, `p_cl5 = {fmt_p(rb1['p_cl5'])}`); "
                f"denominator-free raw `Et_excess_1_3m`: **`beta_std = {rc1['beta_std_focal']:+.4f}`** (`p_cl5 = {fmt_p(rc1['p_cl5'])}`); "
                f"denominator-free deseasonalized `Et_anom_excess_1_3m`: **`beta_std = {rc2['beta_std_focal']:+.4f}`** (`p_cl5 = {fmt_p(rc2['p_cl5'])}`); "
                f"pure-RS `Delta(GPP/P)_{{1-3m}}` + nonlinear P: **`beta_std = {rc3['beta_std_focal']:+.4f}`** (`p_cl5 = {fmt_p(rc3['p_cl5'])}`)."
            )
    md.append("- **Critical Aridity & Dependent-Variable Boundary Conditions Exposed by Test 2**:")
    md.append("  1. **Aridity Regime Split (`Humid` True Interception vs. `Arid/Semiarid` Moisture Co-Movement)**: Under strict nonlinear P purge (`ns(P, 4 df) + 1/P`), `Delta(Et/P)` becomes **statistically null in `Arid/Semiarid (0.2–0.65)` across all three datasets** (`Caravan p_cl5 = 0.8080`, `CSR p_cl5 = 0.5616`, `JPL p_cl5 = 0.3711`), and denominator-free `Et_anom_excess_1_3m` is null on Caravan (`p_cl5 = 0.3204`) and **significantly negative** on dryland GRACE (`CSR beta_std = -0.1487, p_cl5 = 9.72e-5`; `JPL beta_std = -0.0919, p_cl5 = 0.0019`), reflecting moisture-limited positive co-movement with unobserved root-zone storage. Conversely, in **`Humid (AI >= 1.0)` energy-limited basins**, **every specification—including 100% denominator-free `Et_anom_excess_1_3m` and pure-RS `Delta(GPP/P)`—is significantly positive**: Caravan (`b1 beta_std = +0.2241, p_cl5 = 2.82e-6`; `c2 Et_anom_excess beta_std = +0.0923, p_cl5 = 0.0493`; `c3 GPP/P beta_std = +0.1981, p_cl5 = 0.0003`), CSR (`b1 +0.2905, p_cl5 = 1.27e-12`; `c2 +0.1930, p_cl5 = 1.04e-10`; `c3 +0.2851, p_cl5 = 4.36e-11`), and JPL (`b1 +0.2543, p_cl5 = 2.02e-11`; `c2 +0.1572, p_cl5 = 1.45e-6`; `c3 +0.2601, p_cl5 = 2.43e-11`). `Subhumid (0.65–1.0)` occupies an intermediate transition (`CSR/JPL b1 & c3 p_cl5 < 0.005`; `Caravan b1 p_cl5 = 0.1005, c2 p_cl5 = 0.0792`).")
    md.append("  2. **Why Raw `Et_excess_1_3m` (`c1`) Fails Without Deseasonalization**: Un-deseasonalized `Et_post_1_3m` (`c1`) mixes summer vs. winter termination radiation regimes within each basin and yields null pooled estimates (`p_cl5 = 0.47–0.87`), whereas removing basin calendar-month climatology `Et_clim_1_3m` (`c2: Et_anom_excess_1_3m`) recovers significant denominator-free interception in pooled Caravan (`p_cl5 = 0.0313` on `Deficit_blue_6m`, `p_cl5 = 0.0238` on `T_blue_sust2m`) and `Humid` GRACE (`p_cl5 <= 1.45e-6`).")
    md.append("  3. **Instantaneous `T_blue` vs. `sustained_2m` `T_blue`**: In pooled `RefNat`, nonlinear-P-purged `Delta(Et/P)` and `Delta(GPP/P)` do **not** significantly prolong single-month `T_blue_all00` or `T_blue_interp` (`Caravan p_cl5 = 0.13–0.15`, `CSR p_cl5 = 0.24–0.30`, `JPL p_cl5 = 0.48–0.56`), **except** on binary `I(Delta_Et_P > 0)` in CSR (`p_cl5 = 0.0127–0.0191`) and in the `Humid (AI >= 1.0)` stratum (`CSR/JPL p_cl5 = 0.001–0.004`). Once `t=0` storm pulses are stripped via `T_blue_sust2m_consec`, the effect becomes strongly positive and significant in Caravan (`b1 +5.18 mo, p_cl5 = 0.0002`; `c3 GPP/P p_cl5 = 0.0007`) and CSR (`b1 +2.79 mo, p_cl5 = 0.0059`; `c3 GPP/P p_cl5 = 0.0012`).")
    md.append("")

    md.append("### 5.3 Verdict on Test 3 (H3 Epoch-Local Baseline `epoch_local_z` vs. `notrend` Mechanical Shift)")
    for ep_t, pnl_code, gv_c, bv_c, lbl_3 in [
        ("1985_2004_vs_2005_2024", "PanelA_Caravan_Long", "gleam_et_mm", "Q_obs_mm", "Caravan 40-yr (`1985–2004 vs 2005–2024`, GLEAM Et)"),
        ("2001_2012_vs_2013_2024", "PanelA_Caravan", "gpp", "Q_obs_mm", "Caravan 24-yr (`2001–2012 vs 2013–2024`, GOSIF GPP)"),
        ("2002_2012_vs_2013_2024", "PanelB_Lev05_CSR", "gpp", "csr_twsa_cm", "CSR GRACE 22-yr (`2002–2012 vs 2013–2024`, GOSIF GPP)"),
        ("2002_2012_vs_2013_2024", "PanelB_Lev05_JPL", "gpp", "jpl_twsa_cm", "JPL GRACE 22-yr (`2002–2012 vs 2013–2024`, GOSIF GPP)"),
    ]:
        for smp in ["Reference_Natural", "Regulated"]:
            s3 = df_t3[
                (df_t3["epoch_pair"] == ep_t)
                & (df_t3["panel"] == pnl_code)
                & (df_t3["green_var"] == gv_c)
                & (df_t3["clock_subset"] == "all_00")
                & (df_t3["sample"] == smp)
                & (df_t3["greening_predictor"] == f"Continuous_{gv_c}_Delta_z")
            ].set_index("dep_var")
            k_not = f"d_Delta_T_BG_{bv_c}_{gv_c}_notrend_all_00"
            k_epl_t = f"d_Delta_T_BG_{bv_c}_{gv_c}_eploc_all_00"
            k_epl_d = f"d_Delta_Deficit_BG_{bv_c}_{gv_c}_eploc_6m"
            if {k_not, k_epl_t, k_epl_d}.issubset(s3.index):
                rn = s3.loc[k_not]
                rt = s3.loc[k_epl_t]
                rd = s3.loc[k_epl_d]
                md.append(
                    f"- **{lbl_3} — `{smp}` (`N = {int(rt['n_basins'])}`)**: "
                    f"`notrend_all_00` `d_Delta_T_BG` `beta = {rn['beta_greening']:+.3f}` (`p_cl5 = {fmt_p(rn['p_cl5'])}`) -> "
                    f"under `epoch_local_z`: `d_Delta_T_BG` **`beta = {rt['beta_greening']:+.3f} ± {rt['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(rt['p_cl5'])}`), "
                    f"`d_Delta_Deficit_BG_6m` **`beta = {rd['beta_greening']:+.3f} ± {rd['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(rd['p_cl5'])}`)."
                )
    md.append("- **Critical Mechanism & Artifact Diagnosis Exposed by Test 3**:")
    md.append("  1. **Mechanical `notrend` Threshold Artifact Exposed in Natural Caravan Basins**: Under `notrend_all_00`, secular GPP greening over `2001–2012 vs 2013–2024` produced an apparent widening of `d_Delta_T_BG` (`beta = +6.564 mo, p_cl5 = 0.0035`), because Epoch-2 canopy means sat above the Epoch-1 baseline and crossed `0.0 SD` early. Re-standardizing within each sub-period (`epoch_local_z`) **eliminates this effect completely (`beta = +1.058 ± 3.280 mo, p_cl5 = 0.7477`; 40-yr Caravan `beta = -0.937 ± 1.160 mo, p_cl5 = 0.4208`)**. Moreover, `d_Delta_Deficit_BG_6m = d(Deficit_blue_6m - Deficit_green_6m)` turns **significantly negative** on Caravan (`40-yr RefNat beta = -1.003, p_cl5 = 0.0049`; `24-yr RefNat beta = -2.300, p_cl5 = 0.0327`) because `d_Deficit_blue_eploc_6m` is null (`p_cl5 = 0.55–0.91`) while `d_Deficit_green_eploc_6m` **increases** in greening basins (structural overshoot: greener canopies experience deeper local-SD drawdown during/after drought).")
    md.append("  2. **What Survives in H3**: (i) Baseline-invariant 40-yr physical runoff efficiency `Delta(Q/P)` in `Reference_Natural` Caravan basins remains significantly negative (**`beta = -0.0406 ± 0.0144, p_cl5 = 0.0055`**, `N = 2,619`); and (ii) in **anthropogenically regulated GRACE basins**, `epoch_local_z` `d_Delta_T_BG` and `d_T_blue` remain positively widened in **`High_Reservoir (DOR >= 10%)` CSR GRACE** (`d_Delta_T_BG beta = +6.277 ± 2.212 mo, p_cl5 = 0.0051`; `d_T_blue beta = +5.508 ± 1.946 mo, p_cl5 = 0.0051`; JPL borderline `+5.006 mo, p_cl5 = 0.0811`) and under `GS_terminated` `GLEAM Et` greening in **`Regulated` & `High_Irrigation (IRE >= 5%)` CSR and JPL GRACE** (`CSR HighIrr +4.831 mo, p_cl5 = 0.0270`; `JPL HighIrr +5.839 mo, p_cl5 = 0.0022`).")
    md.append("")

    md.append("### 5.4 Verdict on Test 4 (Same-Basin Nested `TWSA` vs. `Q_obs`: Streamflow Buffering vs. Storage Overdraft)")
    for tw_tag in ["CSR", "JPL"]:
        s4_gm = df_t4[(df_t4["method"] == "4A_Sync_GaugeEvent_All") & (df_t4["grace_product"] == tw_tag) & (df_t4["analysis_type"] == "Group_Mean")]
        s4_rg = df_t4[(df_t4["method"] == "4A_Sync_GaugeEvent_All") & (df_t4["grace_product"] == tw_tag) & (df_t4["analysis_type"] == "Difference_Regression_Controlled_Climate_Scale")]
        for m_col, m_lbl in [
            (f"Diff_T_blue_{tw_tag}_minus_Q_all00", "Lag Diff `T_blue(TWSA) - T_blue(Q_obs)` (mo)"),
            (f"Diff_Deficit_6m_{tw_tag}_minus_Q", "6m Deficit Diff `Deficit_6m(TWSA) - Deficit_6m(Q_obs)` (SD*mo)"),
        ]:
            g_sub = s4_gm[s4_gm["metric"] == m_col].set_index("group_or_contrast")
            r_sub = s4_rg[s4_rg["metric"] == m_col].set_index("group_or_contrast")
            if {"Gauge_Reference_Natural", "Gauge_Regulated"}.issubset(g_sub.index):
                gn = g_sub.loc["Gauge_Reference_Natural"]
                gr = g_sub.loc["Gauge_Regulated"]
                c_txt = ""
                if "Contrast_Regulated_vs_RefNat" in r_sub.index:
                    rc = r_sub.loc["Contrast_Regulated_vs_RefNat"]
                    c_txt = f"; controlled `Regulated - RefNat` diff = **`{rc['estimate_diff_or_beta']:+.3f} ± {rc['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(rc['p_cl5'])}`)"
                if "Contrast_HighIrr_IRE5_vs_RefNat" in r_sub.index:
                    ri = r_sub.loc["Contrast_HighIrr_IRE5_vs_RefNat"]
                    c_txt += f", `HighIrr - RefNat` = **`{ri['estimate_diff_or_beta']:+.3f} ± {ri['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(ri['p_cl5'])}`)"
                if "Contrast_HighRes_DOR10_vs_RefNat" in r_sub.index:
                    rr = r_sub.loc["Contrast_HighRes_DOR10_vs_RefNat"]
                    c_txt += f", `HighRes - RefNat` = **`{rr['estimate_diff_or_beta']:+.3f} ± {rr['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(rr['p_cl5'])}`)"
                md.append(
                    f"- **{tw_tag} GRACE — {m_lbl}**: "
                    f"`RefNat` = **`{gn['estimate_diff_or_beta']:+.3f} ± {gn['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(gn['p_cl5'])}`) vs. "
                    f"`Regulated` = **`{gr['estimate_diff_or_beta']:+.3f} ± {gr['se_cl5']:.3f}`** (`p_cl5 = {fmt_p(gr['p_cl5'])}`){c_txt}."
                )
    md.append("- **Critical Interpretation of Test 4**: Across all nested basins—including `Reference_Natural`—regional GRACE `TWSA` consistently recovers **+2.0 to +2.8 months slower** (`p_cl5 < 1e-8`) and carries **+0.47 to +1.48 SD·mo larger 6-month deficit** (`p_cl5 < 0.004`) than nested gauge streamflow `Q_obs`. Comparing `Regulated` / `High_Reservoir` / `High_Irrigation` against `Reference_Natural`:")
    md.append("  1. **Parallel Delay in `T_blue`**: Human regulation delays **both** `T_blue(Q_obs)` (`2.60 -> 4.29 mo`) and `T_blue(TWSA)` (`4.96 -> 6.66 mo` CSR; `5.11 -> 7.15 mo` JPL) by ~1.7–2.0 months, so the net lag gap `T_blue(TWSA) - T_blue(Q_obs)` does **not** differ significantly once climate and catchment-to-polygon scale ratio are controlled (`p_cl5 > 0.11` across all specifications).")
    md.append("  2. **Unadjusted vs. Aridity-Adjusted Deficit Overdraft in `High_Irrigation` / `Concordant_Regulated`**: Before climate adjustment, `High_Irrigation (IRE >= 5%)` and `Concordant_Both_Regulated` show significantly larger JPL `Deficit_6m(TWSA) - Deficit_6m(Q_obs)` than `Reference_Natural` (`High_Irrigation +0.693 ± 0.338 SD·mo, p_cl5 = 0.0428`; `Concordant_Regulated +0.896 ± 0.380 SD·mo, p_cl5 = 0.0204`; co-event `4B` `p_cl5 = 0.0137` and `0.0024`, CSR `4B` concordant `+0.911 ± 0.349, p_cl5 = 0.0105`). However, because irrigated gauges are concentrated in drier aridity zones where background subsurface-vs-channel divergence is naturally larger, controlling for `ai_oudin`, `spei_min`, `P_post_1_6m`, and `log10(area_gauge / area_lev05)` attenuates these contrasts below the 5% threshold (`JPL 4A p_cl5 = 0.114–0.170`; `JPL 4B p_cl5 = 0.071–0.085`; `CSR p_cl5 = 0.126–0.732`).")
    md.append("")
    md.append("## 6. Companion Output Manifest")
    md.append("- `outputs/mvp/mvp_audit_test1_h1_calibration.csv`")
    md.append("- `outputs/mvp/mvp_audit_test2_h2_nonlinear_p.csv`")
    md.append("- `outputs/mvp/mvp_audit_test3_h3_epoch_local.csv`")
    md.append("- `outputs/mvp/mvp_audit_test4_nested_q_vs_twsa.csv`")
    md.append("- `outputs/mvp/mvp_audit_4panel.png`")
    md.append("")

    out_md = OUT_MVP / "MVP_AUDIT_STRESS_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Wrote unvarnished audit report -> %s (%d lines)", out_md.name, len(md))
    return out_md


# ===========================================================================
# Main Pipeline Execution
# ===========================================================================
def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting 05_mvp_audit_stress_tests.py (Read-Only Audit Mode) ===")

    # 1) Load Panel A (Caravan 2000-2024), Panel A-Long (1985-2024), Panel B Lev05 & Lev04
    bundle_a = PanelBundle(
        tag="PanelA_Caravan",
        panel_nc=PROC_DIR / "panel_a_caravan_monthly.nc",
        meta_csv=PROC_DIR / "panel_a_caravan_meta.csv",
        events_csv=PROC_DIR / "events_panel_a_caravan.csv",
        blue_vars=["Q_obs_mm"],
        green_vars=["gpp", "nirv"],
        base_start_yr=2001,
        base_end_yr=2010,
        is_grace=False,
    )
    df_a_aug = augment_events_for_stress_tests(bundle_a, logger)

    bundle_b5 = PanelBundle(
        tag="PanelB_Lev05",
        panel_nc=PROC_DIR / "panel_b_grace_lev05_monthly.nc",
        meta_csv=PROC_DIR / "panel_b_grace_lev05_meta.csv",
        events_csv=PROC_DIR / "events_panel_b_lev05.csv",
        blue_vars=["csr_twsa_cm", "jpl_twsa_cm"],
        green_vars=["gpp", "nirv"],
        base_start_yr=2001,
        base_end_yr=2010,
        is_grace=True,
    )
    df_b5_aug = augment_events_for_stress_tests(bundle_b5, logger)
    df_b5_clean = df_b5_aug[df_b5_aug["touches_grace_gap"] == 0].copy()

    bundle_b4 = PanelBundle(
        tag="PanelB_Lev04",
        panel_nc=PROC_DIR / "panel_b_grace_lev04_monthly.nc",
        meta_csv=PROC_DIR / "panel_b_grace_lev04_meta.csv",
        events_csv=PROC_DIR / "events_panel_b_lev04.csv",
        blue_vars=["csr_twsa_cm", "jpl_twsa_cm"],
        green_vars=["gpp", "nirv"],
        base_start_yr=2001,
        base_end_yr=2010,
        is_grace=True,
    )
    df_b4_aug = augment_events_for_stress_tests(bundle_b4, logger)
    df_b4_clean = df_b4_aug[df_b4_aug["touches_grace_gap"] == 0].copy()

    # Load 1985-1999 0.5-deg ERA5-Land t2m cube from data/processed for exact T2m(t_end)>0C on Caravan Long 1985-2024
    era_1985_nc = PROC_DIR / "era5land_1985_1999_0p5.nc"
    ext_era = None
    if era_1985_nc.exists():
        with nc4.Dataset(era_1985_nc, "r") as ds_e:
            lat_e = np.asarray(ds_e.variables["lat"][:], dtype=np.float64)
            lon_e = np.asarray(ds_e.variables["lon"][:], dtype=np.float64)
            t2m_e = np.ma.filled(ds_e.variables["t2m_c"][:], np.nan).astype(np.float32)
            t_e = pd.date_range("1985-01-01", periods=t2m_e.shape[0], freq="MS")
            ext_era = (t_e, lat_e, lon_e, t2m_e)

    ext_gs_a = {bid: bundle_a.gs_masks[i] for i, bid in enumerate(bundle_a.nc_ids)}
    ext_t2m_2k = (bundle_a.id_to_idx, bundle_a.date_to_idx, bundle_a.raw["t2m_c"])

    bundle_al = PanelBundle(
        tag="PanelA_Caravan_Long",
        panel_nc=PROC_DIR / "panel_a_caravan_long_1985_2024.nc",
        meta_csv=PROC_DIR / "panel_a_caravan_meta.csv",
        events_csv=PROC_DIR / "events_panel_a_caravan_long_1985_2024.csv",
        blue_vars=["Q_obs_mm"],
        green_vars=["gleam_et_mm"],
        base_start_yr=1985,
        base_end_yr=1994,
        is_grace=False,
    )
    df_al_aug = augment_events_for_stress_tests(
        bundle_al,
        logger,
        external_gs_masks=ext_gs_a,
        external_t2m_pre2000=ext_era,
        external_t2m_2000_2024=ext_t2m_2k,
    )

    # Assemble panel list for Tests 1 & 2
    df_b5_sub25k = df_b5_clean[df_b5_clean["sub_area_km2"] >= 25000.0].copy()
    panels_t12: List[Tuple[str, pd.DataFrame, str]] = [
        ("PanelA_Caravan", df_a_aug, "Q_obs_mm"),
        ("PanelB_Lev05_CSR", df_b5_clean, "csr_twsa_cm"),
        ("PanelB_Lev05_JPL", df_b5_clean, "jpl_twsa_cm"),
        ("PanelB_Lev05_StrictSub25k_CSR", df_b5_sub25k, "csr_twsa_cm"),
        ("PanelB_Lev04_CSR", df_b4_clean, "csr_twsa_cm"),
        ("PanelB_Lev04_JPL", df_b4_clean, "jpl_twsa_cm"),
    ]

    # 2) Execute Stress Test 1
    logger.info("--- Running Stress Test 1: H1 Calibration ---")
    df_t1 = run_test1_h1_calibration(panels_t12, logger)

    # 3) Execute Stress Test 2
    logger.info("--- Running Stress Test 2: H2 Nonlinear P Purge & Denominator Robustness ---")
    df_t2 = run_test2_h2_nonlinear_p(panels_t12, logger)

    # 4) Execute Stress Test 3
    logger.info("--- Running Stress Test 3: H3 Symmetric Clock + Epoch-Local Baseline ---")
    h3_rows: List[Dict[str, object]] = []
    h3_rows.extend(
        run_test3_single_epoch_pair(
            "1985_2004_vs_2005_2024",
            "PanelA_Caravan_Long",
            bundle_al,
            df_al_aug,
            "Q_obs_mm",
            ["gleam_et_mm"],
            (1985, 2004),
            (2005, 2024),
        )
    )
    h3_rows.extend(
        run_test3_single_epoch_pair(
            "2001_2012_vs_2013_2024",
            "PanelA_Caravan",
            bundle_a,
            df_a_aug,
            "Q_obs_mm",
            ["gpp", "nirv", "gleam_et_mm"],
            (2001, 2012),
            (2013, 2024),
        )
    )
    for b5_lbl, bv_col in [("PanelB_Lev05_CSR", "csr_twsa_cm"), ("PanelB_Lev05_JPL", "jpl_twsa_cm")]:
        h3_rows.extend(
            run_test3_single_epoch_pair(
                "2002_2012_vs_2013_2024",
                b5_lbl,
                bundle_b5,
                df_b5_aug,
                bv_col,
                ["gpp", "nirv", "gleam_et_mm"],
                (2002, 2012),
                (2013, 2024),
            )
        )
    df_t3 = pd.DataFrame(h3_rows)
    out_t3 = OUT_MVP / "mvp_audit_test3_h3_epoch_local.csv"
    df_t3.to_csv(out_t3, index=False)
    logger.info("Saved Test 3 H3 epoch-local -> %s (%d models)", out_t3.name, len(df_t3))

    # 5) Execute Stress Test 4
    logger.info("--- Running Stress Test 4: Same-Basin Nested Q_obs vs. GRACE TWSA ---")
    df_t4, _ = run_test4_nested_q_vs_twsa(bundle_a, df_a_aug, bundle_b5, df_b5_aug, logger)

    # 6) Generate 4-Panel Diagnostic Audit Plot & Unvarnished Markdown Report
    plot_audit_4panel(df_t1, df_t2, df_t3, df_t4, logger)
    generate_audit_markdown(df_t1, df_t2, df_t3, df_t4, logger)

    logger.info("=== Completed 05_mvp_audit_stress_tests.py in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
