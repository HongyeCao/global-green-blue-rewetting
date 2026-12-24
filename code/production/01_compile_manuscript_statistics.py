#!/usr/bin/env python3
"""
Production Step 01: Compile Final Manuscript & Extended Data Core Statistical Ledger
(`src/production/01_compile_manuscript_statistics.py`)

Strict Isolation Rule:
  Reads EXCLUSIVELY pre-generated basin panels, event tables, and BasinATLAS Level-5 polygons
  inside `data/{processed,raw/hydroatlas}` (ZERO reads or writes

Statistical Integrity Protocol:
  - All parametric group means, differences, and fixed-effects OLS estimates apply 5x5 deg spatial
    cluster-robust standard errors (`SE_cl5`, Liang-Zeger small-sample finite-cluster correction,
    df = G - 1) and two-sided `p_cl5`.
  - 100% unfiltered, un-beautified reporting of all positive, null, attenuated, and sign-flipped results.

Generates:
  - `outputs/tables/MANUSCRIPT_CORE_STATISTICS.md`
  - `outputs/tables/fig1a_symmetric_asymmetry_and_grbd.csv`
  - `outputs/tables/fig1b_conditional_false_relief_prob.csv`
  - `outputs/tables/fig1c_nested_three_tier_cascade.csv`
  - `outputs/tables/fig2a_h2_deconfounded_interception.csv`
  - `outputs/tables/fig2b_h2_aridity_phase_gradient.csv`
  - `outputs/tables/fig3_h3a_natural_greening_decomposition.csv`
  - `outputs/tables/fig4a_static_regulation_net_effect.csv`
  - `outputs/tables/fig4b_multidecadal_regulation_twsa_diff.csv`
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import geopandas as gpd
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_TABLES = PROJECT_ROOT / "outputs" / "tables"
OUT_FIGURES = PROJECT_ROOT / "outputs" / "figures"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "prod_01_compile_manuscript_statistics.log"

MAX_REC_MONTHS = 24
GRACE_GAP_START = pd.Timestamp("2017-07-01")
GRACE_GAP_END = pd.Timestamp("2018-05-01")
GRACE_VALID_START = pd.Timestamp("2002-04-01")


# ===========================================================================
# Logging & Markdown Formatting Helpers
# ===========================================================================
def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("prod_stats")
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


def winsorize_1_99(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    fin = vals[np.isfinite(vals)]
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
    min_clusters: int = 5,
) -> Optional[Dict[str, object]]:
    """
    OLS with optional high-dimensional FE absorbed via Frisch-Waugh-Lovell within-group
    demeaning (dropping singleton FE groups per Correia 2015 / Stata `reghdfe`) and
    Liang-Zeger 5x5 deg spatial cluster-robust variance matrix (df = G - 1).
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
    """
    Compute mean, SE_cl5, t_cl5, p_cl5, quantiles, and sign shares on `col`
    either event-pooled (clustered by `cluster_5deg`) or 5x5 deg equal-weighted
    (basin mean -> 5x5 deg cell mean across G cells).
    """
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
# Anomaly, Recovery Lag, Deficit & Symmetric GRBD Primitives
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


def lag_discrete_all00_with_cens(z_1d: np.ndarray, t_end: int, k_avail: int, max_cap: int = MAX_REC_MONTHS) -> Tuple[float, int]:
    if k_avail < 0:
        return np.nan, 1
    n_valid = 0
    for k in range(0, min(k_avail, max_cap) + 1):
        val = z_1d[t_end + k]
        if np.isfinite(val):
            n_valid += 1
            if val >= 0.0:
                return float(k), 0
    if n_valid < 3:
        return np.nan, 1
    if k_avail >= max_cap:
        return float(max_cap), 1
    return np.nan, 1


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


def lag_sustained_2m_with_cens(
    z_1d: np.ndarray,
    t_end: int,
    k_avail: int,
    n_t: int,
    max_cap: int = MAX_REC_MONTHS,
) -> Tuple[float, int]:
    if k_avail < 2:
        return np.nan, 1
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
                return float(k), 0
    if n_pairs_checked < 2:
        return np.nan, 1
    if k_avail >= max_cap:
        return float(max_cap), 1
    return np.nan, 1


def deficit_6m(z_1d: np.ndarray, t_end: int, k_avail: int) -> float:
    if k_avail < 6:
        return np.nan
    seg = z_1d[t_end + 1 : t_end + 7]
    fin = seg[np.isfinite(seg)]
    if fin.size < 4:
        return np.nan
    return float(np.mean(np.maximum(0.0, -fin)) * 6.0)


def grbd_12m_rate(z_green_1d: np.ndarray, z_blue_1d: np.ndarray, t_end: int, k_avail: int, blue_thresh: float = -0.5) -> float:
    """
    Symmetric all-calendar-month 12-month post-drought Green-Recovered / Blue-Deficit rate (months/yr):
    evaluates tau = +1 .. min(12, k_avail), requires >= 9 post-drought months before next drought/EOF
    and >= 6 paired finite observations, normalizing to 12-month annualized rate.
    """
    k12 = min(12, k_avail)
    if k12 < 9:
        return np.nan
    zg = z_green_1d[t_end + 1 : t_end + 1 + k12]
    zb = z_blue_1d[t_end + 1 : t_end + 1 + k12]
    both = np.isfinite(zg) & np.isfinite(zb)
    n_both = int(both.sum())
    if n_both < 6:
        return np.nan
    cnt = float(np.sum((zg[both] >= 0.0) & (zb[both] < blue_thresh)))
    return cnt * (12.0 / float(n_both))


# ===========================================================================
# Panel Bundle Loader & In-Memory Event Augmenter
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

        n_b = len(self.nc_ids)
        self.gs_masks = np.ones((n_b, 12), dtype=bool)
        gs_src = "gpp" if "gpp" in self.raw else ("gleam_et_mm" if "gleam_et_mm" in self.raw else None)
        if gs_src is not None:
            src_arr = self.raw[gs_src]
            for b in range(n_b):
                self.gs_masks[b] = get_active_gs_mask_12(src_arr[b], self.months_1d)


def augment_panel_events(
    bundle: PanelBundle,
    logger: logging.Logger,
    external_gs_masks: Optional[Dict[str, np.ndarray]] = None,
    external_t2m_pre2000: Optional[Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]] = None,
    external_t2m_2000_2024: Optional[Tuple[Dict[str, int], Dict[str, int], np.ndarray]] = None,
) -> pd.DataFrame:
    df = bundle.ev.copy()
    n_ev = len(df)
    if n_ev == 0:
        return df

    b_indices = np.array([bundle.id_to_idx.get(bid, -1) for bid in df["basin_id"]], dtype=np.int32)
    te_indices = np.array([bundle.date_to_idx.get(str(d), -1) for d in df["t_end_date"]], dtype=np.int32)
    k_avails = df["avail_post_mo"].to_numpy(dtype=np.int32)
    touches_gap = df["touches_grace_gap"].to_numpy(dtype=np.int32) if "touches_grace_gap" in df.columns else np.zeros(n_ev, dtype=np.int32)

    df["_b_idx"] = b_indices
    df["_te_idx"] = te_indices
    df["log10_area_km2"] = np.log10(np.maximum(pd.to_numeric(df["area_km2"], errors="coerce"), 1.0))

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

    if external_t2m_pre2000 is not None:
        t_era, lat_era, lon_era, t2m_era = external_t2m_pre2000
        era_date_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(t_era)}
    else:
        era_date_map = {}

    t2m_tend = np.full(n_ev, np.nan, dtype=np.float64)
    in_gs_tend = np.zeros(n_ev, dtype=bool)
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
    df["is_gs_terminated"] = (in_gs_tend & np.isfinite(t2m_tend) & (t2m_tend > 0.0)).astype(np.int32)

    # Climatological 1-3m P & Et, deseasonalized Et anomaly, and pure-RS Delta(GPP/P)_{1-3m}
    p_clim_13 = np.full(n_ev, np.nan, dtype=np.float64)
    et_clim_13 = np.full(n_ev, np.nan, dtype=np.float64)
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
            if np.isfinite(g_seg).all() and np.isfinite(p_13_arr[i]) and p_13_arr[i] >= 15.0 and np.isfinite(pc) and pc >= 15.0:
                delta_gpp_p_13[i] = (float(np.sum(g_seg)) / p_13_arr[i]) - (float(np.sum(gpp_clim_all[b, mo_13])) / pc)

    df["P_clim_1_3m"] = p_clim_13
    df["Et_clim_1_3m"] = et_clim_13
    if "Et_post_1_3m" in df.columns:
        df["Delta_Et_mm_1_3m"] = pd.to_numeric(df["Et_post_1_3m"], errors="coerce") - df["Et_clim_1_3m"]
    if has_gpp:
        df["Delta_GPP_P_1_3m"] = delta_gpp_p_13

    for gv in bundle.green_vars:
        if gv not in bundle.z_det:
            continue
        zd_mat = bundle.z_det[gv]
        zn_mat = bundle.z_not[gv]
        tg_all = np.full(n_ev, np.nan, dtype=np.float64)
        cg_all = np.ones(n_ev, dtype=np.int32)
        tg_int = np.full(n_ev, np.nan, dtype=np.float64)
        tg_sust = np.full(n_ev, np.nan, dtype=np.float64)
        cg_sust = np.ones(n_ev, dtype=np.int32)
        def_g6 = np.full(n_ev, np.nan, dtype=np.float64)
        def_g6_not = np.full(n_ev, np.nan, dtype=np.float64)

        for i in range(n_ev):
            b = int(b_indices[i])
            te = int(te_indices[i])
            kav = int(k_avails[i])
            if b < 0 or te < 0:
                continue
            z1 = zd_mat[b]
            tg_all[i], cg_all[i] = lag_discrete_all00_with_cens(z1, te, kav)
            tg_int[i] = lag_submonthly_interp(z1, te, kav)
            tg_sust[i], cg_sust[i] = lag_sustained_2m_with_cens(z1, te, kav, bundle.n_t)
            def_g6[i] = deficit_6m(z1, te, kav)
            def_g6_not[i] = deficit_6m(zn_mat[b], te, kav)

        df[f"T_green_{gv}_all_00"] = tg_all
        df[f"cens_green_{gv}_all_00"] = cg_all
        df[f"T_green_{gv}_interp"] = tg_int
        df[f"T_green_{gv}_sust2m"] = tg_sust
        df[f"cens_green_{gv}_sust2m"] = cg_sust
        df[f"Deficit_green_{gv}_6m"] = def_g6
        df[f"Deficit_green_{gv}_notrend_6m"] = def_g6_not

    for bv in bundle.blue_vars:
        if bv not in bundle.z_det:
            continue
        zd_mat = bundle.z_det[bv]
        tb_all = np.full(n_ev, np.nan, dtype=np.float64)
        tb_int = np.full(n_ev, np.nan, dtype=np.float64)
        tb_sust = np.full(n_ev, np.nan, dtype=np.float64)

        for i in range(n_ev):
            if bundle.is_grace and touches_gap[i] == 1:
                continue
            b = int(b_indices[i])
            te = int(te_indices[i])
            kav = int(k_avails[i])
            if b < 0 or te < 0:
                continue
            z1 = zd_mat[b]
            tb_all[i], _ = lag_discrete_all00_with_cens(z1, te, kav)
            tb_int[i] = lag_submonthly_interp(z1, te, kav)
            tb_sust[i], _ = lag_sustained_2m_with_cens(z1, te, kav, bundle.n_t)

        df[f"T_blue_{bv}_00"] = tb_all
        df[f"T_blue_{bv}_interp"] = tb_int
        df[f"T_blue_{bv}_sust2m"] = tb_sust

        for gv in bundle.green_vars:
            if gv not in bundle.z_det:
                continue
            df[f"Delta_T_BG_{bv}_{gv}_all_00"] = df[f"T_blue_{bv}_00"] - df[f"T_green_{gv}_all_00"]
            df[f"Delta_T_BG_{bv}_{gv}_interp"] = df[f"T_blue_{bv}_interp"] - df[f"T_green_{gv}_interp"]
            df[f"Delta_T_BG_{bv}_{gv}_sust2m"] = df[f"T_blue_{bv}_sust2m"] - df[f"T_green_{gv}_sust2m"]
            if f"Deficit_blue_{bv}_6m" in df.columns:
                df[f"Delta_Deficit_BG_{bv}_{gv}_6m"] = (
                    pd.to_numeric(df[f"Deficit_blue_{bv}_6m"], errors="coerce") - df[f"Deficit_green_{gv}_6m"]
                )
            if f"Deficit_blue_{bv}_notrend_6m" in df.columns:
                df[f"Delta_Deficit_BG_{bv}_{gv}_notrend_6m"] = (
                    pd.to_numeric(df[f"Deficit_blue_{bv}_notrend_6m"], errors="coerce") - df[f"Deficit_green_{gv}_notrend_6m"]
                )

            # Symmetric GRBD (<0 SD and <-0.5 SD) in months/yr over 12m post-termination
            grbd_0 = np.full(n_ev, np.nan, dtype=np.float64)
            grbd_m05 = np.full(n_ev, np.nan, dtype=np.float64)
            zg_mat = bundle.z_det[gv]
            for i in range(n_ev):
                if bundle.is_grace and touches_gap[i] == 1:
                    continue
                b = int(b_indices[i])
                te = int(te_indices[i])
                kav = int(k_avails[i])
                if b < 0 or te < 0:
                    continue
                grbd_0[i] = grbd_12m_rate(zg_mat[b], zd_mat[b], te, kav, blue_thresh=0.0)
                grbd_m05[i] = grbd_12m_rate(zg_mat[b], zd_mat[b], te, kav, blue_thresh=-0.5)
            df[f"GRBD_lt0_{bv}_{gv}_mo_yr"] = grbd_0
            df[f"GRBD_ltm05_{bv}_{gv}_mo_yr"] = grbd_m05

    logger.info("[%s] Augmented %d events (GS_terminated=%d [%.1f%%])", bundle.tag, n_ev, int(df["is_gs_terminated"].sum()), 100.0 * float(df["is_gs_terminated"].mean()))
    return df


# ===========================================================================
# SECTION 1: Abstract & Fig. 1 Core Numbers
#   (1a) Symmetric Asymmetry + GRBD
#   (1b) Conditional False-Relief Probability P(z_blue < 0 | z_green >= 0)
#   (1c) Nested Caravan-in-Lev05 Three-Tier Cascade: T_green -> T_blue(Q) -> T_blue(TWSA)
# ===========================================================================
def compile_section1a_asymmetry_and_grbd(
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

    clock_specs = [
        ("all_00_EventPooled", "all_00", "00", False, False),
        ("all_00_Cluster5deg_EqWt", "all_00", "00", False, True),
        ("GS_terminated_EventPooled", "all_00", "00", True, False),
        ("GS_terminated_Cluster5deg_EqWt", "all_00", "00", True, True),
        ("sustained_2m_EventPooled", "sust2m", "sust2m", False, False),
        ("sustained_2m_Cluster5deg_EqWt", "sust2m", "sust2m", False, True),
        ("submonthly_Tstar_EventPooled", "interp", "interp", False, False),
        ("submonthly_Tstar_Cluster5deg_EqWt", "interp", "interp", False, True),
        ("submonthly_Tstar_GS_terminated", "interp", "interp", True, False),
    ]

    rows: List[Dict[str, object]] = []
    for panel_label, df_ev, bv in panels:
        if df_ev.empty:
            continue
        for gv in ["gpp", "nirv"]:
            grbd0_col = f"GRBD_lt0_{bv}_{gv}_mo_yr"
            grbd05_col = f"GRBD_ltm05_{bv}_{gv}_mo_yr"
            for spec_tag, g_suf, b_suf, gs_only, eq_cl5 in clock_specs:
                dt_col = f"Delta_T_BG_{bv}_{gv}_{g_suf}"
                tg_col = f"T_green_{gv}_{g_suf}"
                tb_col = f"T_blue_{bv}_{b_suf}"
                if dt_col not in df_ev.columns:
                    continue
                for s_name, s_fn in strata_defs:
                    mask = s_fn(df_ev)
                    if gs_only:
                        mask = mask & (df_ev["is_gs_terminated"] == 1)
                    sub = df_ev[mask]
                    st_dt = cluster_mean_stats(sub, dt_col, equal_cluster5deg=eq_cl5)
                    if st_dt is None:
                        continue
                    st_tg = cluster_mean_stats(sub[sub[dt_col].notna()], tg_col, equal_cluster5deg=eq_cl5)
                    st_tb = cluster_mean_stats(sub[sub[dt_col].notna()], tb_col, equal_cluster5deg=eq_cl5)
                    st_g0 = cluster_mean_stats(sub, grbd0_col, equal_cluster5deg=eq_cl5) if grbd0_col in sub.columns else None
                    st_g05 = cluster_mean_stats(sub, grbd05_col, equal_cluster5deg=eq_cl5) if grbd05_col in sub.columns else None

                    g05_vals = pd.to_numeric(sub.get(grbd05_col, pd.Series(dtype=float)), errors="coerce").dropna().to_numpy()
                    pct_g05_ge2 = float(np.mean(g05_vals >= 2.0) * 100.0) if g05_vals.size > 0 else np.nan

                    rows.append(
                        {
                            "panel": panel_label,
                            "blue_var": bv,
                            "green_var": gv,
                            "spec": spec_tag,
                            "stratum": s_name,
                            "gs_terminated_only": int(gs_only),
                            "equal_cluster5deg_weight": int(eq_cl5),
                            "n_events": st_dt["n_events"],
                            "n_basins": st_dt["n_basins"],
                            "n_clusters_5deg": st_dt["n_clusters_5deg"],
                            "mean_T_green_mo": st_tg["mean"] if st_tg else np.nan,
                            "se_T_green_cl5": st_tg["se_cl5"] if st_tg else np.nan,
                            "mean_T_blue_mo": st_tb["mean"] if st_tb else np.nan,
                            "se_T_blue_cl5": st_tb["se_cl5"] if st_tb else np.nan,
                            "mean_Delta_T_BG_mo": st_dt["mean"],
                            "se_cl5": st_dt["se_cl5"],
                            "t_cl5": st_dt["t_cl5"],
                            "p_cl5": st_dt["p_cl5"],
                            "median_Delta_T_BG_mo": st_dt["median"],
                            "p25_Delta_T_BG_mo": st_dt["p25"],
                            "p75_Delta_T_BG_mo": st_dt["p75"],
                            "p90_Delta_T_BG_mo": st_dt["p90"],
                            "pct_pos": st_dt["pct_pos"],
                            "pct_zero": st_dt["pct_zero"],
                            "p_wilcoxon": st_dt["p_wilcoxon"],
                            "GRBD_lt0_mo_yr": st_g0["mean"] if st_g0 else np.nan,
                            "GRBD_lt0_se_cl5": st_g0["se_cl5"] if st_g0 else np.nan,
                            "GRBD_lt0_p_cl5": st_g0["p_cl5"] if st_g0 else np.nan,
                            "GRBD_ltm05_mo_yr": st_g05["mean"] if st_g05 else np.nan,
                            "GRBD_ltm05_se_cl5": st_g05["se_cl5"] if st_g05 else np.nan,
                            "GRBD_ltm05_p_cl5": st_g05["p_cl5"] if st_g05 else np.nan,
                            "pct_events_GRBD_ltm05_ge_2mo": pct_g05_ge2,
                        }
                    )

    out_df = pd.DataFrame(rows)
    out_p = OUT_TABLES / "fig1a_symmetric_asymmetry_and_grbd.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Section 1a -> %s (%d rows)", out_p.name, len(out_df))
    return out_df


def compile_section1b_false_relief_probs(
    bundle_list: List[Tuple[str, PanelBundle, pd.DataFrame, str]],
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Computes conditional false-relief probability:
      P(z_blue < 0.0 | z_green >= 0.0) and P(z_blue < -0.5 | z_green >= 0.0)
    at:
      - `t_at_T_green_all00`: initial discrete canopy recovery month `k = int(T_green_all_00)` (uncensored)
      - `t_at_T_green_sust2m`: initial sustained 2m canopy recovery month `k = int(T_green_sust2m)` (uncensored)
      - `t_plus_1m`, `t_plus_3m`, `t_plus_6m`, `t_plus_12m`: fixed post-drought horizons conditioned on `z_green[t_end + tau] >= 0.0`
    """
    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
        ("Regulated_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
    ]

    moments = [
        ("at_T_green_all00", -1),
        ("at_T_green_sust2m", -2),
        ("post_1m", 1),
        ("post_3m", 3),
        ("post_6m", 6),
        ("post_12m", 12),
    ]

    rows: List[Dict[str, object]] = []
    for panel_label, bundle, df_ev, bv in bundle_list:
        if df_ev.empty or bv not in bundle.z_det:
            continue
        zb_mat = bundle.z_det[bv]
        b_idx = df_ev["_b_idx"].to_numpy(dtype=np.int32)
        te_idx = df_ev["_te_idx"].to_numpy(dtype=np.int32)
        kav = df_ev["avail_post_mo"].to_numpy(dtype=np.int32)
        n_ev = len(df_ev)

        for gv in ["gpp", "nirv"]:
            if gv not in bundle.z_det:
                continue
            zg_mat = bundle.z_det[gv]
            tg_00 = pd.to_numeric(df_ev[f"T_green_{gv}_all_00"], errors="coerce").to_numpy(dtype=np.float64)
            cg_00 = df_ev[f"cens_green_{gv}_all_00"].to_numpy(dtype=np.int32)
            tg_s2 = pd.to_numeric(df_ev[f"T_green_{gv}_sust2m"], errors="coerce").to_numpy(dtype=np.float64)
            cg_s2 = df_ev[f"cens_green_{gv}_sust2m"].to_numpy(dtype=np.int32)

            for m_tag, tau_code in moments:
                ind_lt0 = np.full(n_ev, np.nan, dtype=np.float64)
                ind_ltm05 = np.full(n_ev, np.nan, dtype=np.float64)
                zb_at = np.full(n_ev, np.nan, dtype=np.float64)

                for i in range(n_ev):
                    b = int(b_idx[i])
                    te = int(te_idx[i])
                    ka = int(kav[i])
                    if b < 0 or te < 0:
                        continue
                    if tau_code == -1:
                        if cg_00[i] != 0 or not np.isfinite(tg_00[i]):
                            continue
                        k = int(round(tg_00[i]))
                    elif tau_code == -2:
                        if cg_s2[i] != 0 or not np.isfinite(tg_s2[i]):
                            continue
                        k = int(round(tg_s2[i]))
                    else:
                        k = tau_code
                        if k > ka:
                            continue
                    t_eval = te + k
                    if t_eval >= bundle.n_t:
                        continue
                    zg_v = float(zg_mat[b, t_eval])
                    zb_v = float(zb_mat[b, t_eval])
                    if np.isfinite(zg_v) and zg_v >= 0.0 and np.isfinite(zb_v):
                        ind_lt0[i] = 100.0 if zb_v < 0.0 else 0.0
                        ind_ltm05[i] = 100.0 if zb_v < -0.5 else 0.0
                        zb_at[i] = zb_v

                df_tmp = df_ev[["basin_id", "cluster_5deg", "basin_class", "ai_oudin", "is_gs_terminated"]].copy()
                df_tmp["_ind_lt0"] = ind_lt0
                df_tmp["_ind_ltm05"] = ind_ltm05
                df_tmp["_zb_at"] = zb_at

                for clock_sub, gs_flag in [("all_00", False), ("GS_terminated", True)]:
                    for s_name, s_fn in strata_defs:
                        mask = s_fn(df_tmp) & df_tmp["_ind_lt0"].notna()
                        if gs_flag:
                            mask = mask & (df_tmp["is_gs_terminated"] == 1)
                        sub = df_tmp[mask]
                        if len(sub) < 20:
                            continue

                        st_p0_ev = cluster_mean_stats(sub, "_ind_lt0", equal_cluster5deg=False)
                        st_p0_eq = cluster_mean_stats(sub, "_ind_lt0", equal_cluster5deg=True)
                        st_p05_ev = cluster_mean_stats(sub, "_ind_ltm05", equal_cluster5deg=False)
                        st_p05_eq = cluster_mean_stats(sub, "_ind_ltm05", equal_cluster5deg=True)
                        st_zb_ev = cluster_mean_stats(sub, "_zb_at", equal_cluster5deg=False)
                        if st_p0_ev is None or st_p05_ev is None:
                            continue

                        rows.append(
                            {
                                "panel": panel_label,
                                "blue_var": bv,
                                "green_var": gv,
                                "clock_subset": clock_sub,
                                "stratum": s_name,
                                "eval_moment": m_tag,
                                "n_cond_events": st_p0_ev["n_events"],
                                "n_basins": st_p0_ev["n_basins"],
                                "n_clusters_5deg": st_p0_ev["n_clusters_5deg"],
                                "prob_blue_lt0_pct_pooled": st_p0_ev["mean"],
                                "se_blue_lt0_pct_cl5": st_p0_ev["se_cl5"],
                                "prob_blue_lt0_pct_eqwt5deg": st_p0_eq["mean"] if st_p0_eq else np.nan,
                                "se_blue_lt0_pct_eqwt5deg": st_p0_eq["se_cl5"] if st_p0_eq else np.nan,
                                "prob_blue_ltm05_pct_pooled": st_p05_ev["mean"],
                                "se_blue_ltm05_pct_cl5": st_p05_ev["se_cl5"],
                                "prob_blue_ltm05_pct_eqwt5deg": st_p05_eq["mean"] if st_p05_eq else np.nan,
                                "se_blue_ltm05_pct_eqwt5deg": st_p05_eq["se_cl5"] if st_p05_eq else np.nan,
                                "mean_z_blue_given_green_rec": st_zb_ev["mean"] if st_zb_ev else np.nan,
                                "se_z_blue_cl5": st_zb_ev["se_cl5"] if st_zb_ev else np.nan,
                                "p_z_blue_lt0_cl5": st_zb_ev["p_cl5"] if st_zb_ev else np.nan,
                            }
                        )

    out_df = pd.DataFrame(rows)
    out_p = OUT_TABLES / "fig1b_conditional_false_relief_prob.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Section 1b -> %s (%d rows)", out_p.name, len(out_df))
    return out_df


def compile_section1c_nested_three_tier_cascade(
    bundle_a: PanelBundle,
    df_a: pd.DataFrame,
    bundle_b5: PanelBundle,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Spatially nests Caravan stations into HydroBASINS Level-5 GRACE polygons and evaluates
    the three-tier recovery cascade on the exact same non-gap GRACE-era drought events:
      Tier 1: Canopy green water `T_green` (`GPP` / `NIRv`)
      Tier 2: River channel streamflow `T_blue(Q_obs)`
      Tier 3: Regional terrestrial water storage `T_blue(CSR / JPL TWSA)`
    plus the 6-month cumulative deficit cascade `Deficit_green_6m -> Deficit_6m(Q_obs) -> Deficit_6m(TWSA)`.
    """
    lev5_gpkg = RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg"
    gdf5 = gpd.read_file(lev5_gpkg)[["HYBAS_ID", "geometry"]].copy()
    gdf5["HYBAS_ID"] = gdf5["HYBAS_ID"].astype(str)

    b5_meta = bundle_b5.meta.copy()
    b5_meta["basin_id"] = b5_meta["basin_id"].astype(str)
    gdf5_valid = gdf5[gdf5["HYBAS_ID"].isin(set(b5_meta["basin_id"]))].copy()

    pa_meta = bundle_a.meta.copy()
    pa_meta["basin_id"] = pa_meta["basin_id"].astype(str)
    pts_c = gpd.GeoDataFrame(pa_meta[["basin_id"]], geometry=gpd.points_from_xy(pa_meta["centroid_lon"], pa_meta["centroid_lat"]), crs=gdf5_valid.crs)
    j_c = gpd.sjoin(pts_c, gdf5_valid, how="inner", predicate="within")[["basin_id", "HYBAS_ID"]].drop_duplicates("basin_id")

    unm = pa_meta[~pa_meta["basin_id"].isin(set(j_c["basin_id"]))]
    if len(unm) > 0 and "gauge_lon" in unm.columns:
        pts_g = gpd.GeoDataFrame(unm[["basin_id"]], geometry=gpd.points_from_xy(unm["gauge_lon"], unm["gauge_lat"]), crs=gdf5_valid.crs)
        j_g = gpd.sjoin(pts_g, gdf5_valid, how="inner", predicate="within")[["basin_id", "HYBAS_ID"]].drop_duplicates("basin_id")
        j_all = pd.concat([j_c, j_g], ignore_index=True).drop_duplicates("basin_id")
    else:
        j_all = j_c

    ev_a = df_a.merge(j_all, on="basin_id", how="inner")
    grace_gap_bool = np.asarray((bundle_b5.times >= GRACE_GAP_START) & (bundle_b5.times <= GRACE_GAP_END), dtype=bool)
    grace_start_idx = int(np.searchsorted(bundle_b5.times, GRACE_VALID_START))

    keep_idx = []
    for idx_r, r in ev_a.iterrows():
        ts_i = bundle_b5.date_to_idx.get(str(r["t_start_date"]), -1)
        te_i = bundle_b5.date_to_idx.get(str(r["t_end_date"]), -1)
        kav_i = int(r["avail_post_mo"])
        if te_i < grace_start_idx or ts_i < 0:
            continue
        if grace_gap_bool[ts_i : min(te_i + kav_i + 1, bundle_b5.n_t)].any():
            continue
        keep_idx.append(idx_r)

    ev_n = ev_a.loc[keep_idx].copy().reset_index(drop=True)
    n_sync = len(ev_n)
    b5_idx_arr = np.array([bundle_b5.id_to_idx.get(str(hid), -1) for hid in ev_n["HYBAS_ID"]], dtype=np.int32)
    te_idx_arr = np.array([bundle_b5.date_to_idx.get(str(d), -1) for d in ev_n["t_end_date"]], dtype=np.int32)
    kav_arr = ev_n["avail_post_mo"].to_numpy(dtype=np.int32)

    for tw_var, tw_tag in [("csr_twsa_cm", "CSR"), ("jpl_twsa_cm", "JPL")]:
        z_tw = bundle_b5.z_det[tw_var]
        t_all = np.full(n_sync, np.nan, dtype=np.float64)
        t_int = np.full(n_sync, np.nan, dtype=np.float64)
        t_s2 = np.full(n_sync, np.nan, dtype=np.float64)
        d6 = np.full(n_sync, np.nan, dtype=np.float64)
        for i in range(n_sync):
            b5 = int(b5_idx_arr[i])
            te = int(te_idx_arr[i])
            ka = int(kav_arr[i])
            if b5 < 0 or te < 0:
                continue
            z1 = z_tw[b5]
            t_all[i], _ = lag_discrete_all00_with_cens(z1, te, ka)
            t_int[i] = lag_submonthly_interp(z1, te, ka)
            t_s2[i], _ = lag_sustained_2m_with_cens(z1, te, ka, bundle_b5.n_t)
            d6[i] = deficit_6m(z1, te, ka)
        ev_n[f"T_twsa_{tw_tag}_all_00"] = t_all
        ev_n[f"T_twsa_{tw_tag}_interp"] = t_int
        ev_n[f"T_twsa_{tw_tag}_sust2m"] = t_s2
        ev_n[f"Def6_twsa_{tw_tag}"] = d6

    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
        ("Regulated_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
        ("High_Reservoir_DOR_ge_10", lambda d: (d["dor_pct"] >= 10.0) & (d["ai_oudin"] >= 0.20)),
        ("High_Irrigation_IRE_ge_5", lambda d: (d["ire_pct"] >= 5.0) & (d["ai_oudin"] >= 0.20)),
    ]

    cascade_specs = [
        ("Lag_all_00_EventPooled", "all_00", "00", False, False, "Recovery_Lag_mo"),
        ("Lag_all_00_Cluster5deg_EqWt", "all_00", "00", False, True, "Recovery_Lag_mo"),
        ("Lag_GS_terminated_EventPooled", "all_00", "00", True, False, "Recovery_Lag_mo"),
        ("Lag_sustained_2m_EventPooled", "sust2m", "sust2m", False, False, "Recovery_Lag_mo"),
        ("Lag_submonthly_Tstar_EventPooled", "interp", "interp", False, False, "Recovery_Lag_mo"),
        ("Deficit_6m_EventPooled", "6m", "6m", False, False, "Deficit_6m_SD_mo"),
        ("Deficit_6m_Cluster5deg_EqWt", "6m", "6m", False, True, "Deficit_6m_SD_mo"),
    ]

    rows: List[Dict[str, object]] = []
    for tw_tag in ["CSR", "JPL"]:
        for gv in ["gpp", "nirv"]:
            for sp_tag, g_suf, q_suf, gs_only, eq_cl5, m_kind in cascade_specs:
                if m_kind == "Recovery_Lag_mo":
                    c1 = f"T_green_{gv}_{g_suf}"
                    c2 = f"T_blue_Q_obs_mm_{q_suf}"
                    c3 = f"T_twsa_{tw_tag}_{g_suf}"
                else:
                    c1 = f"Deficit_green_{gv}_6m"
                    c2 = "Deficit_blue_Q_obs_mm_6m"
                    c3 = f"Def6_twsa_{tw_tag}"

                for s_name, s_fn in strata_defs:
                    mask = s_fn(ev_n)
                    if gs_only:
                        mask = mask & (ev_n["is_gs_terminated"] == 1)
                    sub = ev_n[mask].copy()
                    for cc in [c1, c2, c3]:
                        sub[cc] = pd.to_numeric(sub[cc], errors="coerce")
                    sub = sub.dropna(subset=[c1, c2, c3]).copy()
                    if len(sub) < 20:
                        continue
                    sub["_d12"] = sub[c2] - sub[c1]
                    sub["_d23"] = sub[c3] - sub[c2]
                    sub["_d13"] = sub[c3] - sub[c1]

                    s1 = cluster_mean_stats(sub, c1, equal_cluster5deg=eq_cl5)
                    s2 = cluster_mean_stats(sub, c2, equal_cluster5deg=eq_cl5)
                    s3 = cluster_mean_stats(sub, c3, equal_cluster5deg=eq_cl5)
                    d12 = cluster_mean_stats(sub, "_d12", equal_cluster5deg=eq_cl5)
                    d23 = cluster_mean_stats(sub, "_d23", equal_cluster5deg=eq_cl5)
                    d13 = cluster_mean_stats(sub, "_d13", equal_cluster5deg=eq_cl5)
                    if any(x is None for x in [s1, s2, s3, d12, d23, d13]):
                        continue

                    rows.append(
                        {
                            "grace_product": tw_tag,
                            "green_var": gv,
                            "metric_type": m_kind,
                            "spec": sp_tag,
                            "stratum": s_name,
                            "n_paired_events": d13["n_events"],
                            "n_gauges": d13["n_basins"],
                            "n_lev05_polygons": int(sub["HYBAS_ID"].nunique()),
                            "n_clusters_5deg": d13["n_clusters_5deg"],
                            "tier1_green_mean": s1["mean"],
                            "tier1_green_se_cl5": s1["se_cl5"],
                            "tier2_Q_obs_mean": s2["mean"],
                            "tier2_Q_obs_se_cl5": s2["se_cl5"],
                            "tier3_TWSA_mean": s3["mean"],
                            "tier3_TWSA_se_cl5": s3["se_cl5"],
                            "diff12_Q_minus_Green": d12["mean"],
                            "diff12_se_cl5": d12["se_cl5"],
                            "diff12_p_cl5": d12["p_cl5"],
                            "diff12_median": d12["median"],
                            "diff12_pct_pos": d12["pct_pos"],
                            "diff23_TWSA_minus_Q": d23["mean"],
                            "diff23_se_cl5": d23["se_cl5"],
                            "diff23_p_cl5": d23["p_cl5"],
                            "diff23_median": d23["median"],
                            "diff23_pct_pos": d23["pct_pos"],
                            "diff13_TWSA_minus_Green": d13["mean"],
                            "diff13_se_cl5": d13["se_cl5"],
                            "diff13_p_cl5": d13["p_cl5"],
                            "diff13_median": d13["median"],
                            "diff13_pct_pos": d13["pct_pos"],
                        }
                    )

    out_df = pd.DataFrame(rows)
    out_p = OUT_TABLES / "fig1c_nested_three_tier_cascade.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Section 1c -> %s (%d rows)", out_p.name, len(out_df))
    return out_df


# ===========================================================================
# SECTION 2: Fig. 2 Core Numbers (H2 Strict Nonlinear P Purge & Aridity Phase Transition)
# ===========================================================================
def prepare_h2_nonlinear_sample(df_in: pd.DataFrame, init_blue_col: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
    d = df_in[pd.to_numeric(df_in["P_post_1_3m"], errors="coerce") >= 30.0].copy()
    if len(d) < 35:
        return d, [], []

    p_arr = d["P_post_1_3m"].to_numpy(dtype=np.float64)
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

    b_pmean = d.groupby("basin_id")["P_post_1_3m"].transform("mean")
    rel_p = d["P_post_1_3m"] / np.maximum(b_pmean, 1.0)
    dec_labels = pd.qcut(rel_p.rank(method="first"), 10, labels=False)
    dec_cols = []
    for k in range(1, 10):
        dc = f"wb_P13_dec_{k+1}"
        d[dc] = (dec_labels == k).astype(np.float64)
        dec_cols.append(dc)

    for raw_c, win_c in [
        ("gpp_rewet_1_3m_det", "gpp_rewet_1_3m_det_w199"),
        ("nirv_rewet_1_3m_det", "nirv_rewet_1_3m_det_w199"),
        ("Delta_Et_P_1_3m", "Delta_Et_P_1_3m_w199"),
        ("Delta_GPP_P_1_3m", "Delta_GPP_P_1_3m_w199"),
    ]:
        if raw_c in d.columns:
            d[win_c] = winsorize_1_99(d[raw_c])

    d["I_Delta_Et_P_gt0"] = np.where(
        np.isfinite(pd.to_numeric(d["Delta_Et_P_1_3m"], errors="coerce")),
        (pd.to_numeric(d["Delta_Et_P_1_3m"], errors="coerce") > 0.0).astype(np.float64),
        np.nan,
    )

    s1_ctrls = sp_cols + ["VPD_post_1_3m", init_blue_col]
    for raw_et_col, out_res_col in [
        ("Delta_Et_mm_1_3m", "Et_anom_excess_1_3m"),
        ("Et_post_1_3m", "Et_excess_1_3m"),
    ]:
        d[out_res_col] = np.nan
        if raw_et_col not in d.columns or init_blue_col not in d.columns:
            continue
        req_s1 = [raw_et_col, "basin_id"] + s1_ctrls
        sub1 = d[req_s1].dropna().copy()
        cnt1 = sub1.groupby("basin_id")[raw_et_col].transform("count")
        sub1 = sub1[cnt1 >= 2].copy()
        if len(sub1) >= 35:
            y1_dm = (sub1[raw_et_col] - sub1.groupby("basin_id")[raw_et_col].transform("mean")).to_numpy(dtype=np.float64)
            X1_dm = (sub1[s1_ctrls] - sub1.groupby("basin_id")[s1_ctrls].transform("mean")).to_numpy(dtype=np.float64)
            b1, _, _, _ = np.linalg.lstsq(X1_dm, y1_dm, rcond=1e-10)
            res1 = y1_dm - X1_dm @ b1
            d.loc[sub1.index, out_res_col] = winsorize_1_99(pd.Series(res1, index=sub1.index))

    return d, sp_cols, dec_cols


def compile_section2_h2_interception_and_phase(
    panels: List[Tuple[str, pd.DataFrame, str]],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
        ("Regulated_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
    ]

    ai_bin_edges = [0.20, 0.45, 0.65, 0.85, 1.05, 1.30, 1.65, 99.0]
    ai_bin_labels = [
        "Bin1_0.20_0.45_Arid",
        "Bin2_0.45_0.65_Semiarid",
        "Bin3_0.65_0.85_DrySubhumid",
        "Bin4_0.85_1.05_MoistSubhumid",
        "Bin5_1.05_1.30_LowHumid",
        "Bin6_1.30_1.65_MidHumid",
        "Bin7_ge_1.65_WetHumid",
    ]

    focal_specs = [
        ("gpp_rewet_1_3m_det_w199", "Confounded_Raw_GPP_1_3m_det"),
        ("nirv_rewet_1_3m_det_w199", "Confounded_Raw_NIRv_1_3m_det"),
        ("Delta_Et_P_1_3m_w199", "Transpiration_Partition_Delta_Et_P"),
        ("I_Delta_Et_P_gt0", "Binary_Excess_Partition_I_Delta_Et_P_gt0"),
        ("Delta_GPP_P_1_3m_w199", "PureRS_SIF_Partition_Delta_GPP_P"),
        ("Et_anom_excess_1_3m", "NoDenom_Deseas_Et_anom_excess_mm"),
        ("Et_excess_1_3m", "NoDenom_Raw_Et_excess_mm"),
    ]

    rows_2a: List[Dict[str, object]] = []
    rows_2b: List[Dict[str, object]] = []

    for panel_label, df_ev, bv in panels:
        if panel_label not in {"PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"} or df_ev.empty:
            continue
        init_col = f"{bv}_pre_tend_det"
        if init_col not in df_ev.columns:
            continue
        base_ctrls = ["P_post_1_6m", "spei_min", "drought_duration_mo", "VPD_post_1_3m", init_col]
        dep_list = [
            (f"Deficit_blue_{bv}_6m", "Deficit_blue_6m"),
            (f"T_blue_{bv}_sust2m", "T_blue_sust2m"),
            (f"T_blue_{bv}_00", "T_blue_all00"),
            (f"T_blue_{bv}_interp", "T_blue_interp"),
        ]

        # 2(a): 4 Aridity Strata + Regulated under Primary (Spline4df + 1/P) & Robustness (+ Within-Basin P-Decile FE)
        for s_name, s_fn in strata_defs:
            sub_s = df_ev[s_fn(df_ev)]
            d_nl, sp_cols, dec_cols = prepare_h2_nonlinear_sample(sub_s, init_col)
            if not sp_cols:
                continue

            ctrl_Ladder = [
                ("Primary_Spline4df_InvP", sp_cols + ["inv_P_post_1_3m"] + base_ctrls),
                ("Robust_Spline4df_InvP_WBDecileFE", sp_cols + ["inv_P_post_1_3m"] + dec_cols + base_ctrls),
            ]
            for ctrl_tag, ctrls in ctrl_Ladder:
                for y_col, y_short in dep_list:
                    if y_col not in d_nl.columns:
                        continue
                    for x_col, x_label in focal_specs:
                        if x_col not in d_nl.columns:
                            continue
                        res = fe_ols_cluster(d_nl, y_col, [x_col] + ctrls, cluster_col="cluster_5deg", fe_col="basin_id", min_obs=30)
                        if res is None or x_col not in res["coefs"]:
                            continue
                        cf = res["coefs"][x_col]
                        rows_2a.append(
                            {
                                "panel": panel_label,
                                "blue_var": bv,
                                "stratum": s_name,
                                "spec": ctrl_tag,
                                "dep_var": y_col,
                                "dep_short": y_short,
                                "focal_var": x_col,
                                "focal_label": x_label,
                                "n_events": res["n_obs"],
                                "n_basins_fe": res["n_fe"],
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

        # 2(b): Continuous 7-bin AI phase-transition curve on Reference_Natural
        sub_nat = df_ev[(df_ev["basin_class"] == "Reference_Natural") & (df_ev["ai_oudin"] >= 0.20)].copy()
        sub_nat["ai_bin"] = pd.cut(sub_nat["ai_oudin"], bins=ai_bin_edges, labels=ai_bin_labels, right=False)
        for b_idx_i, b_lab in enumerate(ai_bin_labels):
            sub_b = sub_nat[sub_nat["ai_bin"] == b_lab]
            d_nl_b, sp_b, _ = prepare_h2_nonlinear_sample(sub_b, init_col)
            if not sp_b:
                continue
            ctrls_b = sp_b + ["inv_P_post_1_3m"] + base_ctrls
            ai_mean = float(d_nl_b["ai_oudin"].mean())
            ai_med = float(d_nl_b["ai_oudin"].median())
            for y_col, y_short in [(f"Deficit_blue_{bv}_6m", "Deficit_blue_6m"), (f"T_blue_{bv}_sust2m", "T_blue_sust2m")]:
                if y_col not in d_nl_b.columns:
                    continue
                for x_col, x_label in [
                    ("gpp_rewet_1_3m_det_w199", "Confounded_Raw_GPP_1_3m_det"),
                    ("Delta_Et_P_1_3m_w199", "Transpiration_Partition_Delta_Et_P"),
                    ("Delta_GPP_P_1_3m_w199", "PureRS_SIF_Partition_Delta_GPP_P"),
                    ("Et_anom_excess_1_3m", "NoDenom_Deseas_Et_anom_excess_mm"),
                ]:
                    if x_col not in d_nl_b.columns:
                        continue
                    res_b = fe_ols_cluster(d_nl_b, y_col, [x_col] + ctrls_b, cluster_col="cluster_5deg", fe_col="basin_id", min_obs=30)
                    if res_b is None or x_col not in res_b["coefs"]:
                        continue
                    cfb = res_b["coefs"][x_col]
                    rows_2b.append(
                        {
                            "panel": panel_label,
                            "blue_var": bv,
                            "bin_order": b_idx_i + 1,
                            "ai_bin": b_lab,
                            "ai_bin_lo": ai_bin_edges[b_idx_i],
                            "ai_bin_hi": ai_bin_edges[b_idx_i + 1],
                            "ai_mean": ai_mean,
                            "ai_median": ai_med,
                            "dep_short": y_short,
                            "focal_label": x_label,
                            "n_events": res_b["n_obs"],
                            "n_basins_fe": res_b["n_fe"],
                            "n_clusters_5deg": res_b["n_clusters_5deg"],
                            "beta": cfb["beta"],
                            "se_cl5": cfb["se_cl5"],
                            "beta_std": cfb["beta_std"],
                            "se_std_cl5": cfb["se_std_cl5"],
                            "t_cl5": cfb["t_cl5"],
                            "p_cl5": cfb["p_cl5"],
                        }
                    )

    df_2a = pd.DataFrame(rows_2a)
    df_2b = pd.DataFrame(rows_2b)
    df_2a.to_csv(OUT_TABLES / "fig2a_h2_deconfounded_interception.csv", index=False)
    df_2b.to_csv(OUT_TABLES / "fig2b_h2_aridity_phase_gradient.csv", index=False)
    logger.info("Saved Section 2 -> fig2a (%d rows) & fig2b (%d rows)", len(df_2a), len(df_2b))
    return df_2a, df_2b


# ===========================================================================
# Shared Epoch-Pair First-Difference Engine (Used by Fig. 3 H3a & Fig. 4b H3b)
# ===========================================================================
def build_epoch_pair_basin_diff_table(
    bundle: PanelBundle,
    df_ev_aug: pd.DataFrame,
    bv: str,
    green_vars: List[str],
    p1_years: Tuple[int, int],
    p2_years: Tuple[int, int],
    clock_subset: str = "all_00",
) -> pd.DataFrame:
    yrs = bundle.years_1d
    m1 = (yrs >= p1_years[0]) & (yrs <= p1_years[1])
    m2 = (yrs >= p2_years[0]) & (yrs <= p2_years[1])
    has_q = (bv == "Q_obs_mm")

    tp = bundle.raw["tp_mm"].astype(np.float64)
    vpd = bundle.raw["vpd_kpa"].astype(np.float64)
    keep_meta = [
        c for c in [
            "basin_id", "basin_class", "aridity_zone", "ai_oudin",
            "dor_pct", "ire_pct", "crp_pct", "cluster_5deg", "centroid_lat", "centroid_lon",
        ] if c in bundle.meta.columns
    ]
    base_df = bundle.meta[keep_meta].copy()

    avail_gvs = [gv for gv in green_vars if gv in bundle.raw]
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p_p1 = np.nanmean(tp[:, m1], axis=1)
        p_p2 = np.nanmean(tp[:, m2], axis=1)
        base_df["Delta_P_panel_mm"] = p_p2 - p_p1
        base_df["Delta_VPD_panel_kpa"] = np.nanmean(vpd[:, m2], axis=1) - np.nanmean(vpd[:, m1], axis=1)

        for gv in avail_gvs:
            g_arr = bundle.raw[gv].astype(np.float64)
            g1 = np.nanmean(g_arr[:, m1], axis=1)
            g2 = np.nanmean(g_arr[:, m2], axis=1)
            gsd = np.nanstd(g_arr[:, m1], axis=1, ddof=1)
            base_df[f"Delta_{gv}_raw"] = g2 - g1
            base_df[f"Delta_{gv}_z"] = np.where((gsd > 1e-6) & np.isfinite(gsd), (g2 - g1) / gsd, np.nan)
            base_df[f"Greening_pos_{gv}"] = np.where(np.isfinite(g2 - g1), (g2 > g1).astype(np.float64), np.nan)

        if has_q and "Q_obs_mm" in bundle.raw:
            q_arr = bundle.raw["Q_obs_mm"].astype(np.float64)
            n_q1 = np.isfinite(q_arr[:, m1]).sum(axis=1)
            n_q2 = np.isfinite(q_arr[:, m2]).sum(axis=1)
            q1 = np.where(n_q1 >= 36, np.nanmean(q_arr[:, m1], axis=1), np.nan)
            q2 = np.where(n_q2 >= 36, np.nanmean(q_arr[:, m2], axis=1), np.nan)
            base_df["Delta_Q_mm_panel"] = q2 - q1
            rr1 = np.where(p_p1 >= 10.0, np.clip(q1 / p_p1, 0.0, 2.0), np.nan)
            rr2 = np.where(p_p2 >= 10.0, np.clip(q2 / p_p2, 0.0, 2.0), np.nan)
            base_df["Delta_Q_P_panel"] = rr2 - rr1

    z_ep1: Dict[str, np.ndarray] = {}
    z_ep2: Dict[str, np.ndarray] = {}
    for vn in set([bv] + avail_gvs):
        z_ep1[vn] = compute_epoch_local_z(bundle.raw[vn], bundle.times, p1_years[0], p1_years[1], min_yr_per_mo=4)
        z_ep2[vn] = compute_epoch_local_z(bundle.raw[vn], bundle.times, p2_years[0], p2_years[1], min_yr_per_mo=4)

    ev = df_ev_aug.copy()
    if bundle.is_grace and "touches_grace_gap" in ev.columns:
        ev = ev[ev["touches_grace_gap"] == 0].copy()
    if clock_subset == "GS_terminated":
        ev = ev[ev["is_gs_terminated"] == 1].copy()

    yr = ev["t_end_year"].to_numpy(dtype=np.int32)
    in_p1 = (yr >= p1_years[0]) & (yr <= p1_years[1])
    in_p2 = (yr >= p2_years[0]) & (yr <= p2_years[1])
    ev = ev[in_p1 | in_p2].copy()
    if ev.empty:
        return base_df

    yr_s = ev["t_end_year"].to_numpy(dtype=np.int32)
    is_ep1 = (yr_s >= p1_years[0]) & (yr_s <= p1_years[1])
    b_idx = ev["_b_idx"].to_numpy(dtype=np.int32)
    te_idx = ev["_te_idx"].to_numpy(dtype=np.int32)
    k_av = ev["avail_post_mo"].to_numpy(dtype=np.int32)
    n_s = len(ev)

    tb_epl = np.full(n_s, np.nan, dtype=np.float64)
    tb_epl_int = np.full(n_s, np.nan, dtype=np.float64)
    defb_epl = np.full(n_s, np.nan, dtype=np.float64)
    for i in range(n_s):
        b = int(b_idx[i])
        te = int(te_idx[i])
        ka = int(k_av[i])
        if b < 0 or te < 0:
            continue
        zb = z_ep1[bv][b] if is_ep1[i] else z_ep2[bv][b]
        tb_epl[i], _ = lag_discrete_all00_with_cens(zb, te, ka)
        tb_epl_int[i] = lag_submonthly_interp(zb, te, ka)
        defb_epl[i] = deficit_6m(zb, te, ka)

    ev[f"T_blue_{bv}_eploc_00"] = tb_epl
    ev[f"T_blue_{bv}_eploc_interp"] = tb_epl_int
    ev[f"Deficit_blue_{bv}_eploc_6m"] = defb_epl

    agg_cols = [
        "spei_min", "P_post_1_6m", "VPD_post_1_6m",
        f"T_blue_{bv}_eploc_00", f"T_blue_{bv}_eploc_interp", f"Deficit_blue_{bv}_eploc_6m",
        f"T_blue_{bv}_notrend_00", f"Deficit_blue_{bv}_notrend_6m",
    ]
    if has_q and "Q_P_ratio_1_6m" in ev.columns:
        agg_cols.append("Q_P_ratio_1_6m")

    for gv in avail_gvs:
        tg_epl = np.full(n_s, np.nan, dtype=np.float64)
        tg_epl_int = np.full(n_s, np.nan, dtype=np.float64)
        defg_epl = np.full(n_s, np.nan, dtype=np.float64)
        tg_not = np.full(n_s, np.nan, dtype=np.float64)
        defg_not = np.full(n_s, np.nan, dtype=np.float64)
        zn_g = bundle.z_not[gv]

        for i in range(n_s):
            b = int(b_idx[i])
            te = int(te_idx[i])
            ka = int(k_av[i])
            if b < 0 or te < 0:
                continue
            zg = z_ep1[gv][b] if is_ep1[i] else z_ep2[gv][b]
            tg_epl[i], _ = lag_discrete_all00_with_cens(zg, te, ka)
            tg_epl_int[i] = lag_submonthly_interp(zg, te, ka)
            defg_epl[i] = deficit_6m(zg, te, ka)
            tg_not[i], _ = lag_discrete_all00_with_cens(zn_g[b], te, ka)
            defg_not[i] = deficit_6m(zn_g[b], te, ka)

        ev[f"T_green_{gv}_eploc_all_00"] = tg_epl
        ev[f"Deficit_green_{gv}_eploc_6m"] = defg_epl
        dt_epl = tb_epl - tg_epl
        dd_epl = defb_epl - defg_epl
        ev[f"Delta_T_BG_{bv}_{gv}_eploc_all_00"] = dt_epl
        ev[f"Delta_T_BG_{bv}_{gv}_eploc_interp"] = tb_epl_int - tg_epl_int
        ev[f"Delta_Deficit_BG_{bv}_{gv}_eploc_6m"] = dd_epl
        # Event-paired components so basin-mean d(Blue) - d(Green) === d(Delta_BG) identically
        ev[f"T_blue_{bv}_eploc_00_evp_{gv}"] = np.where(np.isfinite(dt_epl), tb_epl, np.nan)
        ev[f"T_green_{gv}_eploc_all_00_evp"] = np.where(np.isfinite(dt_epl), tg_epl, np.nan)
        ev[f"Deficit_blue_{bv}_eploc_6m_evp_{gv}"] = np.where(np.isfinite(dd_epl), defb_epl, np.nan)
        ev[f"Deficit_green_{gv}_eploc_6m_evp"] = np.where(np.isfinite(dd_epl), defg_epl, np.nan)

        ev[f"T_green_{gv}_notrend_all_00"] = tg_not
        ev[f"Deficit_green_{gv}_notrend_6m"] = defg_not
        ev[f"Delta_T_BG_{bv}_{gv}_notrend_all_00"] = pd.to_numeric(ev[f"T_blue_{bv}_notrend_00"], errors="coerce") - tg_not
        ev[f"Delta_Deficit_BG_{bv}_{gv}_notrend_6m"] = pd.to_numeric(ev[f"Deficit_blue_{bv}_notrend_6m"], errors="coerce") - defg_not

        agg_cols.extend([
            f"T_green_{gv}_eploc_all_00",
            f"Deficit_green_{gv}_eploc_6m",
            f"T_blue_{bv}_eploc_00_evp_{gv}",
            f"T_green_{gv}_eploc_all_00_evp",
            f"Deficit_blue_{bv}_eploc_6m_evp_{gv}",
            f"Deficit_green_{gv}_eploc_6m_evp",
            f"Delta_T_BG_{bv}_{gv}_eploc_all_00",
            f"Delta_T_BG_{bv}_{gv}_eploc_interp",
            f"Delta_Deficit_BG_{bv}_{gv}_eploc_6m",
            f"T_green_{gv}_notrend_all_00",
            f"Deficit_green_{gv}_notrend_6m",
            f"Delta_T_BG_{bv}_{gv}_notrend_all_00",
            f"Delta_Deficit_BG_{bv}_{gv}_notrend_6m",
        ])

    agg_cols = [c for c in dict.fromkeys(agg_cols) if c in ev.columns]
    ev_p1 = ev[(ev["t_end_year"] >= p1_years[0]) & (ev["t_end_year"] <= p1_years[1])]
    ev_p2 = ev[(ev["t_end_year"] >= p2_years[0]) & (ev["t_end_year"] <= p2_years[1])]
    g1 = ev_p1.groupby("basin_id")[agg_cols].mean().add_suffix("_P1")
    g2 = ev_p2.groupby("basin_id")[agg_cols].mean().add_suffix("_P2")
    m_ev = base_df.merge(g1, on="basin_id", how="left").merge(g2, on="basin_id", how="left")
    diff_cols = {f"d_{c}": m_ev[f"{c}_P2"] - m_ev[f"{c}_P1"] for c in agg_cols}
    m_ev = pd.concat([m_ev, pd.DataFrame(diff_cols, index=m_ev.index)], axis=1)

    # Enforce basin-level both-epoch pairing on event-paired components
    paired_cols: Dict[str, pd.Series] = {}
    for gv in avail_gvs:
        k_bg_def = f"d_Delta_Deficit_BG_{bv}_{gv}_eploc_6m"
        kb = f"d_Deficit_blue_{bv}_eploc_6m_evp_{gv}"
        kg = f"d_Deficit_green_{gv}_eploc_6m_evp"
        if {k_bg_def, kb, kg}.issubset(m_ev.columns):
            ok_d = m_ev[k_bg_def].notna()
            paired_cols[f"d_Deficit_blue_{bv}_eploc_6m_paired_{gv}"] = m_ev[kb].where(ok_d, np.nan)
            paired_cols[f"d_Deficit_green_{gv}_eploc_6m_pairedBG"] = m_ev[kg].where(ok_d, np.nan)

        k_bg_t = f"d_Delta_T_BG_{bv}_{gv}_eploc_all_00"
        kbt = f"d_T_blue_{bv}_eploc_00_evp_{gv}"
        kgt = f"d_T_green_{gv}_eploc_all_00_evp"
        if {k_bg_t, kbt, kgt}.issubset(m_ev.columns):
            ok_t = m_ev[k_bg_t].notna()
            paired_cols[f"d_T_blue_{bv}_eploc_00_paired_{gv}"] = m_ev[kbt].where(ok_t, np.nan)
            paired_cols[f"d_T_green_{gv}_eploc_all_00_pairedBG"] = m_ev[kgt].where(ok_t, np.nan)

    if paired_cols:
        m_ev = pd.concat([m_ev, pd.DataFrame(paired_cols, index=m_ev.index)], axis=1)
    return m_ev


# ===========================================================================
# SECTION 3: Fig. 3 Core Numbers (H3a 40-yr & 24-yr Natural Greening Decomposition)
# ===========================================================================
def compile_section3_h3a_natural_decomposition(
    bundle_al: PanelBundle,
    df_al: pd.DataFrame,
    bundle_a: PanelBundle,
    df_a: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    configs = [
        ("1985_2004_vs_2005_2024_40yr", "PanelA_Caravan_Long", bundle_al, df_al, "Q_obs_mm", ["gleam_et_mm"], (1985, 2004), (2005, 2024)),
        ("2001_2012_vs_2013_2024_24yr", "PanelA_Caravan", bundle_a, df_a, "Q_obs_mm", ["gpp", "nirv", "gleam_et_mm"], (2001, 2012), (2013, 2024)),
    ]

    nat_strata: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_WaterLimited_0.2_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
    ]

    for ep_tag, pnl_lbl, bndl, df_ev, bv, gvs, p1, p2 in configs:
        for clock_sub in ["all_00", "GS_terminated"]:
            m_ev = build_epoch_pair_basin_diff_table(bndl, df_ev, bv, gvs, p1, p2, clock_subset=clock_sub)
            ev_ctrls = ["d_P_post_1_6m", "d_VPD_post_1_6m", "d_spei_min"]
            pnl_ctrls = ["Delta_P_panel_mm", "Delta_VPD_panel_kpa"]

            for gv in gvs:
                if f"Delta_{gv}_z" not in m_ev.columns:
                    continue
                target_list: List[Tuple[str, str, List[str], str]] = []
                if clock_sub == "all_00":
                    target_list.extend([
                        ("1_Physical_Baseline_Erosion", "Delta_Q_P_panel", pnl_ctrls, "Multi-year runoff efficiency shift Delta(Q/P)"),
                        ("1_Physical_Baseline_Erosion", "Delta_Q_mm_panel", pnl_ctrls, "Multi-year monthly runoff depth shift Delta(Q_mm)"),
                    ])
                target_list.extend([
                    ("1_Physical_Baseline_Erosion", "d_Q_P_ratio_1_6m", ev_ctrls, "Post-drought 1-6m runoff ratio shift d(Q_post/P_post)"),
                    ("2_Fixed_Historical_Baseline_notrend", f"d_Deficit_blue_{bv}_notrend_6m", ev_ctrls, "Fixed-baseline 6m blue deficit shift d(Deficit_blue_notrend_6m)"),
                    ("2_Fixed_Historical_Baseline_notrend", f"d_Deficit_green_{gv}_notrend_6m", ev_ctrls, "Fixed-baseline 6m green deficit shift d(Deficit_green_notrend_6m)"),
                    ("2_Fixed_Historical_Baseline_notrend", f"d_Delta_Deficit_BG_{bv}_{gv}_notrend_6m", ev_ctrls, "Fixed-baseline 6m BG deficit diff d(Deficit_blue - Deficit_green)"),
                    ("2_Fixed_Historical_Baseline_notrend", f"d_T_blue_{bv}_notrend_00", ev_ctrls, "Fixed-baseline blue recovery lag shift d(T_blue_notrend)"),
                    ("2_Fixed_Historical_Baseline_notrend", f"d_T_green_{gv}_notrend_all_00", ev_ctrls, "Fixed-baseline green recovery lag shift d(T_green_notrend)"),
                    ("2_Fixed_Historical_Baseline_notrend", f"d_Delta_T_BG_{bv}_{gv}_notrend_all_00", ev_ctrls, "Fixed-baseline lag asymmetry shift d(Delta_T_BG_notrend)"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_Delta_T_BG_{bv}_{gv}_eploc_all_00", ev_ctrls, "Epoch-local lag asymmetry shift d(Delta_T_BG_eploc)"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_Delta_T_BG_{bv}_{gv}_eploc_interp", ev_ctrls, "Epoch-local sub-monthly lag asymmetry shift d(Delta_T_BG*_eploc)"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_T_blue_{bv}_eploc_00_paired_{gv}", ev_ctrls, "Epoch-local blue lag shift d(T_blue_eploc) [exact paired sample]"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_T_green_{gv}_eploc_all_00_pairedBG", ev_ctrls, "Epoch-local green lag shift d(T_green_eploc) [exact paired sample]"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_Deficit_blue_{bv}_eploc_6m_paired_{gv}", ev_ctrls, "Epoch-local 6m blue deficit shift d(Deficit_blue_eploc_6m) [exact paired sample]"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_Deficit_green_{gv}_eploc_6m_pairedBG", ev_ctrls, "Epoch-local 6m green deficit shift d(Deficit_green_eploc_6m) [exact paired Canopy Overshoot]"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_Delta_Deficit_BG_{bv}_{gv}_eploc_6m", ev_ctrls, "Epoch-local 6m BG deficit diff d(Deficit_blue - Deficit_green)_eploc"),
                    ("3_Epoch_Local_Baseline_Dynamics", f"d_Deficit_green_{gv}_eploc_6m", ev_ctrls, "Epoch-local 6m green deficit shift d(Deficit_green_eploc_6m) [all green-valid gauges]"),
                ])

                for s_name, s_fn in nat_strata:
                    sub = m_ev[s_fn(m_ev)]
                    if len(sub) < 25:
                        continue
                    for cat_tag, y_col, ctrls, y_desc in target_list:
                        if y_col not in sub.columns:
                            continue
                        for x_col, x_type in [(f"Delta_{gv}_z", f"Continuous_{gv}_Delta_z"), (f"Greening_pos_{gv}", f"Binary_{gv}_Greening_gt_0")]:
                            res = fe_ols_cluster(sub, y_col, [x_col] + ctrls, cluster_col="cluster_5deg", fe_col=None, min_obs=25)
                            if res is None or x_col not in res["coefs"]:
                                continue
                            cf = res["coefs"][x_col]
                            rows.append(
                                {
                                    "epoch_pair": ep_tag,
                                    "panel": pnl_lbl,
                                    "clock_subset": clock_sub,
                                    "stratum": s_name,
                                    "green_var": gv,
                                    "predictor": x_type,
                                    "mechanism_tier": cat_tag,
                                    "dep_var": y_col,
                                    "dep_desc": y_desc,
                                    "n_basins": res["n_obs"],
                                    "n_clusters_5deg": res["n_clusters_5deg"],
                                    "dep_mean_shift": res["y_mean"],
                                    "beta": cf["beta"],
                                    "se_cl5": cf["se_cl5"],
                                    "beta_std": cf["beta_std"],
                                    "se_std_cl5": cf["se_std_cl5"],
                                    "t_cl5": cf["t_cl5"],
                                    "p_cl5": cf["p_cl5"],
                                    "r2": res["r2_within"],
                                }
                            )

    out_df = pd.DataFrame(rows)
    out_p = OUT_TABLES / "fig3_h3a_natural_greening_decomposition.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Section 3 -> %s (%d rows)", out_p.name, len(out_df))
    return out_df


# ===========================================================================
# SECTION 4: Fig. 4 Core Numbers (H3b Anthropogenic Regulation Amplification)
#   (4a) Static Regulation Net Effect under Spatial 5x5 deg FE
#   (4b) 2002-2024 GRACE Multi-Decadal `epoch_local_z` Storage Delay + Interaction Tests
# ===========================================================================
def compile_section4a_static_regulation_net_effect(
    panels: List[Tuple[str, pd.DataFrame, str]],
    logger: logging.Logger,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    req_ctrls = [
        "ai_oudin", "spei_min", "drought_duration_mo", "P_post_1_6m",
        "VPD_post_1_3m", "slope_deg", "kar_pct", "log10_area_km2",
    ]

    for panel_label, df_ev, bv in panels:
        if panel_label not in {"PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL", "PanelB_Lev04_CSR", "PanelB_Lev04_JPL"} or df_ev.empty:
            continue
        d0 = df_ev[df_ev["ai_oudin"] >= 0.20].copy()
        if any(c not in d0.columns for c in req_ctrls):
            continue

        contrasts: List[Tuple[str, pd.DataFrame]] = []
        # 1) Regulated vs Reference_Natural
        c_reg = d0[d0["basin_class"].isin(["Reference_Natural", "Regulated"])].copy()
        c_reg["treat"] = (c_reg["basin_class"] == "Regulated").astype(np.float64)
        contrasts.append(("Regulated_vs_RefNatural", c_reg))

        # 2) High_Reservoir (DOR >= 10%) vs Reference_Natural
        c_res = d0[(d0["basin_class"] == "Reference_Natural") | (d0["dor_pct"] >= 10.0)].copy()
        c_res["treat"] = (c_res["dor_pct"] >= 10.0).astype(np.float64)
        contrasts.append(("High_Reservoir_DOR10_vs_RefNatural", c_res))

        # 3) High_Irrigation (IRE >= 5%) vs Reference_Natural
        c_irr = d0[(d0["basin_class"] == "Reference_Natural") | (d0["ire_pct"] >= 5.0)].copy()
        c_irr["treat"] = (c_irr["ire_pct"] >= 5.0).astype(np.float64)
        contrasts.append(("High_Irrigation_IRE5_vs_RefNatural", c_irr))

        dep_targets = [
            (f"Delta_T_BG_{bv}_gpp_all_00", "Delta_T_BG (GPP, all_00, mo)", False),
            (f"Delta_T_BG_{bv}_gpp_sust2m", "Delta_T_BG (GPP, sustained_2m, mo)", False),
            (f"Delta_T_BG_{bv}_gpp_interp", "Delta_T_BG* (GPP, sub-monthly T*, mo)", False),
            (f"Delta_T_BG_{bv}_gpp_all_00", "Delta_T_BG (GPP, GS_terminated, mo)", True),
            (f"Delta_T_BG_{bv}_nirv_all_00", "Delta_T_BG (NIRv, all_00, mo)", False),
            (f"Delta_T_BG_{bv}_nirv_sust2m", "Delta_T_BG (NIRv, sustained_2m, mo)", False),
            (f"T_blue_{bv}_00", "T_blue (all_00, mo)", False),
            (f"T_blue_{bv}_sust2m", "T_blue (sustained_2m, mo)", False),
            (f"T_blue_{bv}_interp", "T_blue* (sub-monthly T*, mo)", False),
            ("T_green_gpp_all_00", "T_green (GPP, all_00, mo)", False),
            (f"Deficit_blue_{bv}_6m", "Deficit_blue_6m (SD*mo)", False),
            (f"Delta_Deficit_BG_{bv}_gpp_6m", "Delta_Deficit_BG_6m (GPP, SD*mo)", False),
        ]

        for c_name, sub_c in contrasts:
            if len(sub_c) < 40:
                continue
            for y_col, y_desc, gs_only in dep_targets:
                if y_col not in sub_c.columns:
                    continue
                d_use = sub_c[sub_c["is_gs_terminated"] == 1] if gs_only else sub_c
                if len(d_use) < 40:
                    continue

                for spec_tag, fe_c, ctrls in [
                    ("Primary_Spatial5degFE_FullControls", "cluster_5deg", req_ctrls),
                    ("Benchmark_Unadjusted_NoFE", None, []),
                ]:
                    res = fe_ols_cluster(d_use, y_col, ["treat"] + ctrls, cluster_col="cluster_5deg", fe_col=fe_c, min_obs=35)
                    if res is None or "treat" not in res["coefs"]:
                        continue
                    cf = res["coefs"]["treat"]
                    n_tr_ev = int((d_use[y_col].notna() & (d_use["treat"] == 1.0)).sum())
                    n_ct_ev = int((d_use[y_col].notna() & (d_use["treat"] == 0.0)).sum())
                    rows.append(
                        {
                            "panel": panel_label,
                            "blue_var": bv,
                            "contrast": c_name,
                            "spec": spec_tag,
                            "dep_var": y_col,
                            "dep_desc": y_desc,
                            "gs_terminated_only": int(gs_only),
                            "n_events": res["n_obs"],
                            "n_treated_events_raw": n_tr_ev,
                            "n_refnat_events_raw": n_ct_ev,
                            "n_basins": int(d_use[d_use[y_col].notna()]["basin_id"].nunique()),
                            "n_clusters_5deg": res["n_clusters_5deg"],
                            "beta_treat": cf["beta"],
                            "se_cl5": cf["se_cl5"],
                            "beta_std": cf["beta_std"],
                            "se_std_cl5": cf["se_std_cl5"],
                            "t_cl5": cf["t_cl5"],
                            "p_cl5": cf["p_cl5"],
                            "r2_within": res["r2_within"],
                        }
                    )

    out_df = pd.DataFrame(rows)
    out_p = OUT_TABLES / "fig4a_static_regulation_net_effect.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Section 4a -> %s (%d rows)", out_p.name, len(out_df))
    return out_df


def compile_section4b_multidecadal_grace_regulation(
    bundle_b5: PanelBundle,
    df_b5: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    gvs = ["gpp", "nirv", "gleam_et_mm"]
    ev_ctrls = ["d_P_post_1_6m", "d_VPD_post_1_6m", "d_spei_min"]

    sample_groups: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("Reference_Natural", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("Regulated", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
        ("High_Reservoir_DOR_ge_10", lambda d: (d["dor_pct"] >= 10.0) & (d["ai_oudin"] >= 0.20)),
        ("High_Irrigation_IRE_ge_5", lambda d: (d["ire_pct"] >= 5.0) & (d["ai_oudin"] >= 0.20)),
    ]

    for pnl_lbl, bv in [("PanelB_Lev05_CSR", "csr_twsa_cm"), ("PanelB_Lev05_JPL", "jpl_twsa_cm")]:
        for clock_sub in ["all_00", "GS_terminated"]:
            m_ev = build_epoch_pair_basin_diff_table(
                bundle_b5, df_b5, bv, gvs, (2002, 2012), (2013, 2024), clock_subset=clock_sub
            )
            for gv in gvs:
                if f"Delta_{gv}_z" not in m_ev.columns:
                    continue
                dep_targets = [
                    (f"d_Delta_T_BG_{bv}_{gv}_eploc_all_00", "d(Delta_T_BG) epoch_local_z (mo)"),
                    (f"d_Delta_T_BG_{bv}_{gv}_eploc_interp", "d(Delta_T_BG*) epoch_local_z sub-monthly (mo)"),
                    (f"d_T_blue_{bv}_eploc_00", "d(T_blue) epoch_local_z (mo)"),
                    (f"d_Deficit_blue_{bv}_eploc_6m", "d(Deficit_blue_6m) epoch_local_z (SD*mo)"),
                    (f"d_Deficit_green_{gv}_eploc_6m", "d(Deficit_green_6m) epoch_local_z (SD*mo)"),
                    (f"d_Delta_Deficit_BG_{bv}_{gv}_eploc_6m", "d(Deficit_blue - Deficit_green)_6m epoch_local_z"),
                ]

                # 1) Subgroup slopes
                for s_name, s_fn in sample_groups:
                    sub = m_ev[s_fn(m_ev)]
                    if len(sub) < 20:
                        continue
                    for y_col, y_desc in dep_targets:
                        if y_col not in sub.columns:
                            continue
                        for x_col, x_tag in [(f"Delta_{gv}_z", f"Continuous_{gv}_Delta_z"), (f"Greening_pos_{gv}", f"Binary_{gv}_Greening_gt_0")]:
                            res = fe_ols_cluster(sub, y_col, [x_col] + ev_ctrls, cluster_col="cluster_5deg", fe_col=None, min_obs=20)
                            if res is None or x_col not in res["coefs"]:
                                continue
                            cf = res["coefs"][x_col]
                            rows.append(
                                {
                                    "panel": pnl_lbl,
                                    "blue_var": bv,
                                    "clock_subset": clock_sub,
                                    "green_var": gv,
                                    "predictor": x_tag,
                                    "model_type": "Subgroup_Slope",
                                    "sample_or_interaction": s_name,
                                    "dep_var": y_col,
                                    "dep_desc": y_desc,
                                    "n_basins": res["n_obs"],
                                    "n_clusters_5deg": res["n_clusters_5deg"],
                                    "dep_mean_shift": res["y_mean"],
                                    "beta": cf["beta"],
                                    "se_cl5": cf["se_cl5"],
                                    "beta_std": cf["beta_std"],
                                    "se_std_cl5": cf["se_std_cl5"],
                                    "t_cl5": cf["t_cl5"],
                                    "p_cl5": cf["p_cl5"],
                                }
                            )

                # 2) Formal pooled difference-in-slopes interaction: Greening x Management vs Reference_Natural
                x_cont = f"Delta_{gv}_z"
                for int_name, sub_pool, ind_fn in [
                    ("Interaction_Regulated_vs_RefNat", m_ev[(m_ev["ai_oudin"] >= 0.20) & m_ev["basin_class"].isin(["Reference_Natural", "Regulated"])].copy(), lambda d: (d["basin_class"] == "Regulated").astype(float)),
                    ("Interaction_HighRes_DOR10_vs_RefNat", m_ev[(m_ev["ai_oudin"] >= 0.20) & ((m_ev["basin_class"] == "Reference_Natural") | (d_or := m_ev["dor_pct"] >= 10.0))].copy(), lambda d: (d["dor_pct"] >= 10.0).astype(float)),
                    ("Interaction_HighIrr_IRE5_vs_RefNat", m_ev[(m_ev["ai_oudin"] >= 0.20) & ((m_ev["basin_class"] == "Reference_Natural") | (m_ev["ire_pct"] >= 5.0))].copy(), lambda d: (d["ire_pct"] >= 5.0).astype(float)),
                ]:
                    if len(sub_pool) < 50:
                        continue
                    sub_pool["mgmt_ind"] = ind_fn(sub_pool)
                    sub_pool["green_x_mgmt"] = pd.to_numeric(sub_pool[x_cont], errors="coerce") * sub_pool["mgmt_ind"]
                    for y_col, y_desc in dep_targets[:3]:
                        if y_col not in sub_pool.columns:
                            continue
                        res_i = fe_ols_cluster(
                            sub_pool,
                            y_col,
                            ["green_x_mgmt", x_cont, "mgmt_ind"] + ev_ctrls,
                            cluster_col="cluster_5deg",
                            fe_col=None,
                            min_obs=40,
                        )
                        if res_i is None or "green_x_mgmt" not in res_i["coefs"]:
                            continue
                        cfi = res_i["coefs"]["green_x_mgmt"]
                        rows.append(
                            {
                                "panel": pnl_lbl,
                                "blue_var": bv,
                                "clock_subset": clock_sub,
                                "green_var": gv,
                                "predictor": f"Continuous_{gv}_Delta_z_x_Mgmt",
                                "model_type": "Pooled_Interaction_DiffInSlopes",
                                "sample_or_interaction": int_name,
                                "dep_var": y_col,
                                "dep_desc": y_desc,
                                "n_basins": res_i["n_obs"],
                                "n_clusters_5deg": res_i["n_clusters_5deg"],
                                "dep_mean_shift": res_i["y_mean"],
                                "beta": cfi["beta"],
                                "se_cl5": cfi["se_cl5"],
                                "beta_std": cfi["beta_std"],
                                "se_std_cl5": cfi["se_std_cl5"],
                                "t_cl5": cfi["t_cl5"],
                                "p_cl5": cfi["p_cl5"],
                            }
                        )

    out_df = pd.DataFrame(rows)
    out_p = OUT_TABLES / "fig4b_multidecadal_regulation_twsa_diff.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Section 4b -> %s (%d rows)", out_p.name, len(out_df))
    return out_df


# ===========================================================================
# Assemble Master Markdown Statistical Ledger (`MANUSCRIPT_CORE_STATISTICS.md`)
# ===========================================================================
def write_master_markdown_ledger(
    df_1a: pd.DataFrame,
    df_1b: pd.DataFrame,
    df_1c: pd.DataFrame,
    df_2a: pd.DataFrame,
    df_2b: pd.DataFrame,
    df_3: pd.DataFrame,
    df_4a: pd.DataFrame,
    df_4b: pd.DataFrame,
    logger: logging.Logger,
) -> Path:
    md: List[str] = []
    md.append("# *Nature Portfolio* Manuscript & Extended Data Final Statistical Ledger (`MANUSCRIPT_CORE_STATISTICS.md`)")
    md.append("")
    md.append(f"- **Generated UTC**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`")
    md.append("- **Compiler Script**: `src/production/01_compile_manuscript_statistics.py`")
    md.append("")

    # ==================================================================
    # SECTION 1: Abstract & Fig. 1
    # ==================================================================
    md.append("## 1. Abstract & Fig. 1 Core Statistics: Symmetric Green–Blue Recovery Asymmetry, False-Relief Probability & Three-Tier Cascade")
    md.append("")
    md.append("### 1.1 Symmetric Recovery Asymmetry (`Delta_T_BG = T_blue - T_green`) & Annualized False-Relief Window `GRBD (mo/yr)` (`Reference_Natural, AI >= 0.2`)")
    s1a = df_1a[
        df_1a["panel"].isin(["PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"])
        & (df_1a["stratum"] == "RefNat_All_AI_ge_0.2")
    ].copy()
    t1a = pd.DataFrame(
        {
            "Panel": s1a["panel"],
            "Green": s1a["green_var"],
            "Spec": s1a["spec"],
            "N_ev": s1a["n_events"],
            "N_bas": s1a["n_basins"],
            "N_cl5": s1a["n_clusters_5deg"],
            "T_green": s1a["mean_T_green_mo"].round(3),
            "T_blue": s1a["mean_T_blue_mo"].round(3),
            "Mean_dT_BG": s1a["mean_Delta_T_BG_mo"].round(3),
            "SE_cl5": s1a["se_cl5"].round(3),
            "p_cl5": s1a["p_cl5"].apply(fmt_p),
            "Sig": s1a["p_cl5"].apply(sig_tag),
            "Med": s1a["median_Delta_T_BG_mo"].round(3),
            "P75": s1a["p75_Delta_T_BG_mo"].round(2),
            "P90": s1a["p90_Delta_T_BG_mo"].round(2),
            "%Pos": s1a["pct_pos"].round(1),
            "GRBD_<0_(mo/yr)": s1a["GRBD_lt0_mo_yr"].round(2),
            "GRBD_<-0.5_(mo/yr)": s1a["GRBD_ltm05_mo_yr"].round(2),
            "SE_GRBD05": s1a["GRBD_ltm05_se_cl5"].round(3),
            "%GRBD05>=2m": s1a["pct_events_GRBD_ltm05_ge_2mo"].round(1),
        }
    )
    md.append(df_to_md(t1a))
    md.append("")

    md.append("### 1.2 Conditional False-Relief Probability `P(z_blue < 0 | z_green >= 0)` & `P(z_blue < -0.5 | z_green >= 0)` (`Reference_Natural, AI >= 0.2`)")
    s1b = df_1b[
        df_1b["panel"].isin(["PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"])
        & (df_1b["stratum"] == "RefNat_All_AI_ge_0.2")
        & df_1b["eval_moment"].isin(["at_T_green_all00", "at_T_green_sust2m", "post_1m", "post_3m", "post_6m"])
    ].copy()
    t1b = pd.DataFrame(
        {
            "Panel": s1b["panel"],
            "Green": s1b["green_var"],
            "Clock": s1b["clock_subset"],
            "Moment": s1b["eval_moment"],
            "N_cond_ev": s1b["n_cond_events"],
            "N_cl5": s1b["n_clusters_5deg"],
            "P(z_b<0)_%": s1b["prob_blue_lt0_pct_pooled"].round(1),
            "SE_cl5_%": s1b["se_blue_lt0_pct_cl5"].round(2),
            "P(z_b<0)_EqWt5_%": s1b["prob_blue_lt0_pct_eqwt5deg"].round(1),
            "SE_EqWt5_%": s1b["se_blue_lt0_pct_eqwt5deg"].round(2),
            "P(z_b<-0.5)_%": s1b["prob_blue_ltm05_pct_pooled"].round(1),
            "SE05_cl5_%": s1b["se_blue_ltm05_pct_cl5"].round(2),
            "P(z_b<-0.5)_EqWt5_%": s1b["prob_blue_ltm05_pct_eqwt5deg"].round(1),
            "Mean_z_blue": s1b["mean_z_blue_given_green_rec"].round(3),
            "p(z_blue!=0)": s1b["p_z_blue_lt0_cl5"].apply(fmt_p),
        }
    )
    md.append(df_to_md(t1b))
    md.append("")

    md.append("### 1.3 Same-Basin Nested (`Caravan-in-Lev05`) Three-Tier Recovery Propagation: `T_green` -> `T_blue(Q_obs)` -> `T_blue(TWSA)`")
    s1c = df_1c[
        df_1c["stratum"].isin(["RefNat_All_AI_ge_0.2", "Regulated_All_AI_ge_0.2"])
    ].copy()
    t1c = pd.DataFrame(
        {
            "GRACE": s1c["grace_product"],
            "Green": s1c["green_var"],
            "Spec": s1c["spec"],
            "Stratum": s1c["stratum"],
            "N_ev": s1c["n_paired_events"],
            "N_gauge": s1c["n_gauges"],
            "N_L5": s1c["n_lev05_polygons"],
            "N_cl5": s1c["n_clusters_5deg"],
            "Tier1_Green": s1c["tier1_green_mean"].round(3),
            "Tier2_Q_obs": s1c["tier2_Q_obs_mean"].round(3),
            "Tier3_TWSA": s1c["tier3_TWSA_mean"].round(3),
            "d12_(Q-G)": s1c["diff12_Q_minus_Green"].round(3),
            "SE12": s1c["diff12_se_cl5"].round(3),
            "p12_cl5": s1c["diff12_p_cl5"].apply(fmt_p),
            "d23_(TWSA-Q)": s1c["diff23_TWSA_minus_Q"].round(3),
            "SE23": s1c["diff23_se_cl5"].round(3),
            "p23_cl5": s1c["diff23_p_cl5"].apply(fmt_p),
            "d13_(TWSA-G)": s1c["diff13_TWSA_minus_Green"].round(3),
            "SE13": s1c["diff13_se_cl5"].round(3),
            "p13_cl5": s1c["diff13_p_cl5"].apply(fmt_p),
        }
    )
    md.append(df_to_md(t1c))
    md.append("")

    # ==================================================================
    # SECTION 2: Fig. 2
    # ==================================================================
    md.append("## 2. Fig. 2 Core Statistics: H2 Strict Nonlinear-P Deconfounding & Aridity Phase Transition")
    md.append("")
    md.append("> **Locked Primary Model**: `Basin_FE + InitBlueCtrl + P_post_1_3m >= 30 mm + ns(P_post_1_3m, 4 df) + 1/P_post_1_3m + P_post_1_6m + spei_min + drought_duration_mo + VPD_post_1_3m` (with side-by-side `+ Within-Basin P-Decile FE` robustness). Both `beta ± SE_cl5` and standardized `beta_std ± SE_std_cl5` are reported.")
    md.append("")

    md.append("### 2.1 Confounded Raw Canopy Level (`GPP_rewet_1_3m_det`) vs. Partitioning & Denominator-Free Excess Transpiration Across Four Aridity Strata")
    s2a = df_2a[
        df_2a["dep_short"].isin(["Deficit_blue_6m", "T_blue_sust2m"])
        & df_2a["focal_label"].isin([
            "Confounded_Raw_GPP_1_3m_det",
            "Transpiration_Partition_Delta_Et_P",
            "PureRS_SIF_Partition_Delta_GPP_P",
            "NoDenom_Deseas_Et_anom_excess_mm",
        ])
    ].copy()
    t2a = pd.DataFrame(
        {
            "Panel": s2a["panel"],
            "Stratum": s2a["stratum"],
            "Dep_Var": s2a["dep_short"],
            "Spec": s2a["spec"].str.replace("_Spline4df_InvP", ""),
            "Focal_Predictor": s2a["focal_label"],
            "N_ev": s2a["n_events"],
            "N_cl5": s2a["n_clusters_5deg"],
            "beta_std": s2a["beta_std"].round(4),
            "SE_std_cl5": s2a["se_std_cl5"].round(4),
            "beta": s2a["beta"].round(4),
            "SE_cl5": s2a["se_cl5"].round(4),
            "t_cl5": s2a["t_cl5"].round(2),
            "p_cl5": s2a["p_cl5"].apply(fmt_p),
            "Sig": s2a["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t2a))
    md.append("")

    md.append("### 2.2 Seven-Bin Continuous Aridity (`AI`) Phase-Transition Gradient on `Deficit_blue_6m` (`Reference_Natural`, Primary Nonlinear-P Spec)")
    s2b = df_2b[df_2b["dep_short"] == "Deficit_blue_6m"].copy()
    t2b = pd.DataFrame(
        {
            "Panel": s2b["panel"],
            "AI_Bin": s2b["ai_bin"],
            "AI_Med": s2b["ai_median"].round(3),
            "Focal_Predictor": s2b["focal_label"],
            "N_ev": s2b["n_events"],
            "N_bas": s2b["n_basins_fe"],
            "N_cl5": s2b["n_clusters_5deg"],
            "beta_std": s2b["beta_std"].round(4),
            "SE_std_cl5": s2b["se_std_cl5"].round(4),
            "t_cl5": s2b["t_cl5"].round(2),
            "p_cl5": s2b["p_cl5"].apply(fmt_p),
            "Sig": s2b["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t2b))
    md.append("")

    # ==================================================================
    # SECTION 3: Fig. 3
    # ==================================================================
    md.append("## 3. Fig. 3 Core Statistics (H3a): 40-Year Natural Greening — Runoff Baseline Erosion vs. Epoch-Local Dynamical Steady State & Canopy Overshoot")
    md.append("")
    s3 = df_3[
        (df_3["stratum"] == "RefNat_All_AI_ge_0.2")
        & (df_3["clock_subset"] == "all_00")
        & df_3["predictor"].str.startswith("Continuous_")
    ].copy()
    t3 = pd.DataFrame(
        {
            "Epoch_Window": s3["epoch_pair"],
            "Green_Driver": s3["green_var"],
            "Tier": s3["mechanism_tier"],
            "Dep_Diff": s3["dep_var"],
            "N_bas": s3["n_basins"],
            "N_cl5": s3["n_clusters_5deg"],
            "Mean_Shift": s3["dep_mean_shift"].round(4),
            "beta": s3["beta"].round(4),
            "SE_cl5": s3["se_cl5"].round(4),
            "beta_std": s3["beta_std"].round(4),
            "SE_std_cl5": s3["se_std_cl5"].round(4),
            "t_cl5": s3["t_cl5"].round(2),
            "p_cl5": s3["p_cl5"].apply(fmt_p),
            "Sig": s3["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t3))
    md.append("")

    # ==================================================================
    # SECTION 4: Fig. 4
    # ==================================================================
    md.append("## 4. Fig. 4 Core Statistics (H3b): Static Regulation Net Amplification (`Spatial 5°×5° FE`) & Multi-Decadal GRACE Storage Recovery Delay")
    md.append("")
    md.append("### 4.1 Static Anthropogenic Regulation Net Effect (`Spatial 5°×5° FE` + Full Climate, Drought, Topographic, Karst & Area Controls)")
    s4a = df_4a[
        df_4a["panel"].isin(["PanelA_Caravan", "PanelB_Lev05_CSR", "PanelB_Lev05_JPL"])
        & (df_4a["spec"] == "Primary_Spatial5degFE_FullControls")
    ].copy()
    t4a = pd.DataFrame(
        {
            "Panel": s4a["panel"],
            "Contrast_vs_RefNat": s4a["contrast"].str.replace("_vs_RefNatural", ""),
            "Dep_Metric": s4a["dep_desc"],
            "N_ev": s4a["n_events"],
            "N_treat": s4a["n_treated_events_raw"],
            "N_bas": s4a["n_basins"],
            "N_cl5": s4a["n_clusters_5deg"],
            "beta_treat": s4a["beta_treat"].round(4),
            "SE_cl5": s4a["se_cl5"].round(4),
            "t_cl5": s4a["t_cl5"].round(2),
            "p_cl5": s4a["p_cl5"].apply(fmt_p),
            "Sig": s4a["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t4a))
    md.append("")

    md.append("### 4.2 Multi-Decadal (`2002–2012 vs. 2013–2024`) `epoch_local_z` GRACE `TWSA` Recovery Lag & Deficit Shifts Across Natural vs. Regulated Basins")
    s4b = df_4b[
        (df_4b["model_type"] == "Subgroup_Slope")
        & df_4b["predictor"].str.startswith("Continuous_")
        & (
            df_4b["dep_var"].str.endswith("eploc_all_00")
            | df_4b["dep_var"].str.endswith("eploc_00")
            | df_4b["dep_var"].str.contains("Delta_Deficit_BG_")
        )
    ].copy()
    t4b = pd.DataFrame(
        {
            "Panel": s4b["panel"],
            "Clock": s4b["clock_subset"],
            "Green": s4b["green_var"],
            "Sample": s4b["sample_or_interaction"],
            "Dep_Diff": s4b["dep_var"],
            "N_bas": s4b["n_basins"],
            "N_cl5": s4b["n_clusters_5deg"],
            "beta": s4b["beta"].round(4),
            "SE_cl5": s4b["se_cl5"].round(4),
            "beta_std": s4b["beta_std"].round(4),
            "t_cl5": s4b["t_cl5"].round(2),
            "p_cl5": s4b["p_cl5"].apply(fmt_p),
            "Sig": s4b["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t4b))
    md.append("")

    md.append("### 4.3 Pooled Difference-in-Slopes Interaction Tests (`Greening_Delta_z × Management` vs. `Reference_Natural`, `epoch_local_z`)")
    s4bi = df_4b[df_4b["model_type"] == "Pooled_Interaction_DiffInSlopes"].copy()
    t4bi = pd.DataFrame(
        {
            "Panel": s4bi["panel"],
            "Clock": s4bi["clock_subset"],
            "Green": s4bi["green_var"],
            "Interaction_Contrast": s4bi["sample_or_interaction"].str.replace("Interaction_", ""),
            "Dep_Diff": s4bi["dep_var"],
            "N_bas": s4bi["n_basins"],
            "N_cl5": s4bi["n_clusters_5deg"],
            "beta_Interact": s4bi["beta"].round(4),
            "SE_cl5": s4bi["se_cl5"].round(4),
            "t_cl5": s4bi["t_cl5"].round(2),
            "p_cl5": s4bi["p_cl5"].apply(fmt_p),
            "Sig": s4bi["p_cl5"].apply(sig_tag),
        }
    )
    md.append(df_to_md(t4bi))
    md.append("")

    md.append("## 5. Production Table CSV Manifest (`outputs/tables/`)")
    md.append("- `outputs/tables/fig1a_symmetric_asymmetry_and_grbd.csv`")
    md.append("- `outputs/tables/fig1b_conditional_false_relief_prob.csv`")
    md.append("- `outputs/tables/fig1c_nested_three_tier_cascade.csv`")
    md.append("- `outputs/tables/fig2a_h2_deconfounded_interception.csv`")
    md.append("- `outputs/tables/fig2b_h2_aridity_phase_gradient.csv`")
    md.append("- `outputs/tables/fig3_h3a_natural_greening_decomposition.csv`")
    md.append("- `outputs/tables/fig4a_static_regulation_net_effect.csv`")
    md.append("- `outputs/tables/fig4b_multidecadal_regulation_twsa_diff.csv`")
    md.append("")

    out_md = OUT_TABLES / "MANUSCRIPT_CORE_STATISTICS.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Wrote master manuscript ledger -> %s (%d lines)", out_md.name, len(md))
    return out_md


# ===========================================================================
# Main Production Entrypoint
# ===========================================================================
def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Production 01_compile_manuscript_statistics.py ===")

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
    df_a = augment_panel_events(bundle_a, logger)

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
    df_b5 = augment_panel_events(bundle_b5, logger)
    df_b5_clean = df_b5[df_b5["touches_grace_gap"] == 0].copy()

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
    df_b4 = augment_panel_events(bundle_b4, logger)
    df_b4_clean = df_b4[df_b4["touches_grace_gap"] == 0].copy()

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
    df_al = augment_panel_events(
        bundle_al,
        logger,
        external_gs_masks=ext_gs_a,
        external_t2m_pre2000=ext_era,
        external_t2m_2000_2024=ext_t2m_2k,
    )

    df_b5_sub25k = df_b5_clean[df_b5_clean["sub_area_km2"] >= 25000.0].copy()
    panels_all: List[Tuple[str, pd.DataFrame, str]] = [
        ("PanelA_Caravan", df_a, "Q_obs_mm"),
        ("PanelB_Lev05_CSR", df_b5_clean, "csr_twsa_cm"),
        ("PanelB_Lev05_JPL", df_b5_clean, "jpl_twsa_cm"),
        ("PanelB_Lev05_StrictSub25k_CSR", df_b5_sub25k, "csr_twsa_cm"),
        ("PanelB_Lev04_CSR", df_b4_clean, "csr_twsa_cm"),
        ("PanelB_Lev04_JPL", df_b4_clean, "jpl_twsa_cm"),
    ]
    bundle_triples: List[Tuple[str, PanelBundle, pd.DataFrame, str]] = [
        ("PanelA_Caravan", bundle_a, df_a, "Q_obs_mm"),
        ("PanelB_Lev05_CSR", bundle_b5, df_b5_clean, "csr_twsa_cm"),
        ("PanelB_Lev05_JPL", bundle_b5, df_b5_clean, "jpl_twsa_cm"),
        ("PanelB_Lev04_CSR", bundle_b4, df_b4_clean, "csr_twsa_cm"),
        ("PanelB_Lev04_JPL", bundle_b4, df_b4_clean, "jpl_twsa_cm"),
    ]

    logger.info("--- Section 1: Abstract & Fig. 1 Statistics ---")
    df_1a = compile_section1a_asymmetry_and_grbd(panels_all, logger)
    df_1b = compile_section1b_false_relief_probs(bundle_triples, logger)
    df_1c = compile_section1c_nested_three_tier_cascade(bundle_a, df_a, bundle_b5, logger)

    logger.info("--- Section 2: Fig. 2 Deconfounded Interception & Aridity Phase Gradient ---")
    df_2a, df_2b = compile_section2_h2_interception_and_phase(panels_all, logger)

    logger.info("--- Section 3: Fig. 3 Natural Greening Decomposition (1985-2024 & 2001-2024) ---")
    df_3 = compile_section3_h3a_natural_decomposition(bundle_al, df_al, bundle_a, df_a, logger)

    logger.info("--- Section 4: Fig. 4 Static Regulation Net Effect & Multi-Decadal GRACE Delay ---")
    df_4a = compile_section4a_static_regulation_net_effect(panels_all, logger)
    df_4b = compile_section4b_multidecadal_grace_regulation(bundle_b5, df_b5, logger)

    write_master_markdown_ledger(df_1a, df_1b, df_1c, df_2a, df_2b, df_3, df_4a, df_4b, logger)
    logger.info("=== Completed 01_compile_manuscript_statistics.py in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
