#!/usr/bin/env python3
"""
Phase 2 — Module 7: Zero-PET Pure-Precipitation SPI-3/SPI-6 & H1–H2 Multiverse Specification Curve
(`src/phase2/07_multiverse_specification_curve.py`)

Strict Data Isolation:
  - Reads exclusively from cached basin panels in `data/processed/`:
      * `panel_a_caravan_monthly.nc` + `panel_a_caravan_long_1985_2024.nc` (1999 lead-in for rolling P)
      * `caravan_monthly_baseflow_panel.parquet` (`Q_base_mm`, Eckhardt a=0.98, BFI_max=0.80)
      * `panel_b_grace_lev05_monthly.nc` (`csr_twsa_cm`, `jpl_twsa_cm`)
      * `pmlv2_basin_monthly.parquet` (`Ec_pml_mm`)

Methodology:
  1. Zero-PET Pure-Precipitation `SPI-3` & `SPI-6`:
     - Rolling 3-month and 6-month cumulative precipitation `P_mm`.
     - Per-basin, per-calendar-month (1..12 independently) unbiased empirical quantile mapping
       over the unified 2000–2024 baseline via Gringorten plotting position:
         `p = (rank - 0.44) / (N + 0.12)` -> `SPI = clip(Phi^{-1}(p), -3.5, +3.5)`,
       eliminating 100% of PET / temperature inputs and avoiding dry-month Gamma divergence.
  2. H1 Multiverse Matrix (144 Specifications on `Reference_Natural, AI >= 0.2`, symmetric `all_00` clock):
     - 3 drought indices (`SPEI-3`, `SPI-3`, `SPI-6`)
       x 3 peak severity thresholds (`<= -1.0 SD`, `<= -1.28 SD`, `<= -1.5 SD`)
       x 2 recovery thresholds (`>= 0.0 SD`, `>= -0.25 SD`)
       x 2 green-water observables (`GOSIF GPP`, `MODIS NIRv`)
       x 4 blue-water observables (`Caravan Q_obs`, `Caravan Q_base`, `CSR TWSA`, `JPL TWSA`)
     - Reports both Event-Pooled and `5 deg x 5 deg` Cluster Equal-Weighted estimates with
       `5 deg x 5 deg` cluster-robust `SE_cl5` (`df = G - 1`) and two-sided `p_cl5`.
  3. H2 Multiverse Matrix (108 Specifications per domain x 2 domains [`AI >= 0.2` & `AI >= 0.65`] = 216 regressions):
     - 3 drought indices (`SPEI-3 <= -1.28`, `SPI-3 <= -1.28`, `SPI-6 <= -1.28`)
       x 3 orthogonal partitioning predictors (`GLEAM Delta(Et/P)_{1-3m}`, `PML-v2 Delta(Ec/P)_{1-3m}`, `GOSIF Delta(GPP/P)_{1-3m}`)
       x 3 nonlinear P-purge tiers:
           (i)   `Baseline_P30_ns4_invP`: `P >= 30mm + ns(P, 4 df) + 1/P`
           (ii)  `Strict_P30_ns4_invP_PDecFE`: `P >= 30mm + ns(P, 4 df) + 1/P + Within-Basin P-Decile FE`
           (iii) `Loose_P20_ns3_invP`: `P >= 20mm + ns(P, 3 df) + 1/P`
       x 4 blue-water 6-month deficit outcomes (`Q_obs`, `Q_base`, `CSR TWSA`, `JPL TWSA`),
       all enforcing `Basin_FE + InitBlueCtrl`.
  4. Renders high-density publication-grade specification curve figure:
     `outputs/phase2/phase2_batch3_multiverse_curve.png`.
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE2 = PROJECT_ROOT / "outputs" / "phase2"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase2_07_multiverse_specification_curve.log"

MAX_REC_MONTHS = 24
GRACE_GAP_START = pd.Timestamp("2017-07-01")
GRACE_GAP_END = pd.Timestamp("2018-05-01")
GRACE_VALID_START = pd.Timestamp("2002-04-01")

PAL = {
    "green_main": "#5B8A72",
    "q_blue": "#4A749C",
    "base_indigo": "#2B4162",
    "jpl_slate": "#6C7A89",
    "terracotta": "#C46D5E",
    "gold": "#D4A373",
    "grey_cool": "#8D99AE",
    "grey_light": "#D9DCD6",
    "ink": "#22252A",
}


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_mod7")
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


# ===========================================================================
# Step 1: Zero-PET Pure-Precipitation Gringorten SPI-3 & SPI-6 Construction
# ===========================================================================
def compute_gringorten_spi(
    tp_2000_2024: np.ndarray,
    times_300: pd.DatetimeIndex,
    window_mo: int,
    leadin_1999: Optional[np.ndarray] = None,
    min_years_per_month: int = 15,
) -> np.ndarray:
    """
    Construct 100% PET-free empirical SPI-`window_mo` on 2000-01..2024-12 (`(N_basins, 300)`):
      - Rolling `window_mo`-month sum of precipitation `tp_mm` (all `window_mo` months finite).
      - Per basin and calendar month (1..12 independently) over 2000..2024:
          `rank = rankdata(x, method='average')`
          `p = (rank - 0.44) / (N + 0.12)` (Gringorten 1963 unbiased plotting position)
          `SPI = clip(Phi^{-1}(p), -3.5, +3.5)`
    """
    n_b, n_t = tp_2000_2024.shape
    assert n_t == len(times_300) == 300

    if leadin_1999 is not None and leadin_1999.shape[1] >= window_mo - 1:
        lead = leadin_1999[:, -(window_mo - 1) :].astype(np.float64)
        full_p = np.concatenate([lead, tp_2000_2024.astype(np.float64)], axis=1)
        offset = window_mo - 1
    else:
        full_p = tp_2000_2024.astype(np.float64)
        offset = 0

    roll_p = np.full((n_b, n_t), np.nan, dtype=np.float64)
    for t in range(n_t):
        idx_end = t + offset
        idx_start = idx_end - window_mo + 1
        if idx_start < 0:
            continue
        seg = full_p[:, idx_start : idx_end + 1]
        ok = np.isfinite(seg).all(axis=1)
        roll_p[:, t] = np.where(ok, np.sum(seg, axis=1), np.nan)

    spi_out = np.full((n_b, n_t), np.nan, dtype=np.float32)
    months_1d = times_300.month.to_numpy(dtype=np.int32)

    for mo in range(1, 13):
        m_idx = np.where(months_1d == mo)[0]
        sub_m = roll_p[:, m_idx]
        for b in range(n_b):
            vals = sub_m[b]
            fin = np.isfinite(vals)
            n_valid = int(fin.sum())
            if n_valid < min_years_per_month:
                continue
            v_fin = vals[fin]
            if float(np.nanmax(v_fin) - np.nanmin(v_fin)) < 1e-9:
                continue
            ranks = stats.rankdata(v_fin, method="average")
            p_emp = (ranks - 0.44) / (float(n_valid) + 0.12)
            z_emp = np.clip(stats.norm.ppf(p_emp), -3.5, 3.5)
            out_row = np.full(m_idx.size, np.nan, dtype=np.float32)
            out_row[fin] = z_emp.astype(np.float32)
            spi_out[b, m_idx] = out_row

    return spi_out


def compute_detrended_z(mat_bt: np.ndarray, times: pd.DatetimeIndex, min_valid_mo: int = 60) -> np.ndarray:
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_det = np.full((n_b, n_t), np.nan, dtype=np.float32)
    x_all = np.arange(n_t, dtype=np.float64)
    months = times.month.to_numpy(dtype=np.int32)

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
            detrended[b, fin] = ym - float(np.dot(xm_c, ym_c) / sxx) * xm_c

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_idx = np.where(months == mo)[0]
            sub_d = detrended[:, m_idx]
            cnt_d = np.isfinite(sub_d).sum(axis=1)
            mu_d = np.nanmean(sub_d, axis=1)
            sd_d = np.nanstd(sub_d, axis=1, ddof=1)
            ok_d = (cnt_d >= 4) & np.isfinite(sd_d) & (sd_d > 1e-6)
            z_det[:, m_idx] = np.where(ok_d[:, None], (sub_d - mu_d[:, None]) / sd_d[:, None], np.nan).astype(np.float32)
    return z_det


# ===========================================================================
# Step 2: Fast Drought Episode & Event Table Extractor Across Any Index
# ===========================================================================
def identify_all_drought_episodes_1d(idx_1d: np.ndarray) -> Tuple[List[Tuple[int, int, int, float, float]], np.ndarray]:
    """
    Identifies all meteorological drought episodes in `idx_1d`:
      - Episode onset: >= 2 consecutive months with `idx_1d < -1.0`
      - Episode termination `t_end`: first subsequent month with `idx_1d >= -0.5`
    Returns:
      - episodes: list of (t_start, t_end, max_consec_lt_m1, min_val, mean_val)
      - any_starts: sorted int32 array of all episode start indices (for `t_start_next` compound-drought truncation)
    """
    n_t = len(idx_1d)
    all_episodes: List[Tuple[int, int, int, float, float]] = []
    t = 0
    while t < n_t - 2:
        if np.isfinite(idx_1d[t]) and idx_1d[t] < -1.0 and np.isfinite(idx_1d[t + 1]) and idx_1d[t + 1] < -1.0:
            t_start = t
            k = t + 2
            t_end = -1
            aborted = False
            while k < n_t:
                v = idx_1d[k]
                if not np.isfinite(v):
                    aborted = True
                    break
                if v >= -0.5:
                    t_end = k
                    break
                k += 1
            if aborted or t_end < 0:
                break
            seg = idx_1d[t_start:t_end]
            max_run = 0
            cur_run = 0
            for sv in seg:
                if np.isfinite(sv) and sv < -1.0:
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    cur_run = 0
            all_episodes.append((t_start, t_end, max_run, float(np.nanmin(seg)), float(np.nanmean(seg))))
            t = t_end + 1
        else:
            t += 1
    any_starts = np.array([ep[0] for ep in all_episodes], dtype=np.int32)
    return all_episodes, any_starts


def compute_lag_allmo(z_1d: np.ndarray, t_end: int, k_avail: int, thresh: float) -> float:
    if k_avail < 0:
        return np.nan
    n_valid = 0
    for k in range(0, min(MAX_REC_MONTHS, k_avail) + 1):
        val = float(z_1d[t_end + k])
        if np.isfinite(val):
            n_valid += 1
            if val >= thresh:
                return float(k)
    if n_valid < 3:
        return np.nan
    if k_avail >= MAX_REC_MONTHS:
        return float(MAX_REC_MONTHS)
    return np.nan


def compute_deficit_6m(z_1d: np.ndarray, t_end: int, k_avail: int) -> float:
    if k_avail < 6:
        return np.nan
    seg = z_1d[t_end + 1 : t_end + 7]
    fin = seg[np.isfinite(seg)]
    if fin.size < 4:
        return np.nan
    return float(np.mean(np.maximum(0.0, -fin)) * 6.0)


def build_master_candidate_events(
    panel_tag: str,
    meta: pd.DataFrame,
    times_300: pd.DatetimeIndex,
    drought_mat: np.ndarray,
    drought_name: str,
    tp_bt: np.ndarray,
    vpd_bt: np.ndarray,
    gleam_et_bt: np.ndarray,
    ec_pml_bt: np.ndarray,
    gpp_bt: np.ndarray,
    z_greens: Dict[str, np.ndarray],
    z_blues: Dict[str, np.ndarray],
    is_grace_panel: bool = False,
) -> pd.DataFrame:
    """
    Extracts all candidate meteorological drought events with `max_consec_lt_m1 >= 3`
    (i.e. `drought_min <= -1.0 SD`), so subsets `<= -1.0`, `<= -1.28`, and `<= -1.5`
    are exact filters on `drought_min <= peak_thresh`!
    Computes recovery times (`thresh = 0.0` and `-0.25`), 6-month blue deficits,
    pre-termination initial states, and early-rewetting (1-3m) partitioning anomalies.
    """
    n_b, n_t = drought_mat.shape
    months_1d = times_300.month.to_numpy(dtype=np.int32)
    grace_gap_bool = np.asarray((times_300 >= GRACE_GAP_START) & (times_300 <= GRACE_GAP_END), dtype=bool)
    grace_start_idx = int(np.searchsorted(times_300, GRACE_VALID_START))

    # Precompute calendar-month climatologies (N_b, 12)
    tp_clim = np.full((n_b, 12), np.nan)
    gl_clim = np.full((n_b, 12), np.nan)
    ec_clim = np.full((n_b, 12), np.nan)
    gp_clim = np.full((n_b, 12), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m = months_1d == mo
            tp_clim[:, mo - 1] = np.nanmean(tp_bt[:, m], axis=1)
            gl_clim[:, mo - 1] = np.nanmean(gleam_et_bt[:, m], axis=1)
            ec_clim[:, mo - 1] = np.nanmean(ec_pml_bt[:, m], axis=1)
            gp_clim[:, mo - 1] = np.nanmean(gpp_bt[:, m], axis=1)

    meta_recs = meta.to_dict(orient="records")
    rows: List[Dict[str, object]] = []

    for b in range(n_b):
        m_rec = meta_recs[b]
        # Only Reference_Natural with AI >= 0.2 is needed for H1 & H2 Multiverse,
        # but keeping all Reference_Natural AI >= 0.2 directly speeds extraction 2x
        if m_rec.get("basin_class") != "Reference_Natural":
            continue
        ai_val = float(m_rec.get("ai_oudin", np.nan))
        if not np.isfinite(ai_val) or ai_val < 0.20:
            continue

        episodes, any_starts = identify_all_drought_episodes_1d(drought_mat[b])
        if not episodes:
            continue

        for ts, te, max_run, d_min, d_mean in episodes:
            if max_run < 3 or d_min > -1.0:
                continue
            nxt = any_starts[any_starts > te]
            t_next = int(nxt[0]) if nxt.size > 0 else n_t
            t_limit = min(te + MAX_REC_MONTHS, t_next - 1, n_t - 1)
            k_avail = t_limit - te
            if k_avail < 6:
                continue

            if is_grace_panel:
                if te < grace_start_idx:
                    continue
                if grace_gap_bool[ts : min(te + MAX_REC_MONTHS + 1, t_next, n_t)].any():
                    continue

            s13 = slice(te + 1, te + 4)
            s16 = slice(te + 1, te + 7)
            mo13 = months_1d[s13] - 1

            p13 = float(np.sum(tp_bt[b, s13])) if np.isfinite(tp_bt[b, s13]).all() else np.nan
            p16 = float(np.sum(tp_bt[b, s16])) if np.isfinite(tp_bt[b, s16]).all() else np.nan
            vpd13 = float(np.mean(vpd_bt[b, s13])) if np.isfinite(vpd_bt[b, s13]).all() else np.nan
            pc13 = float(np.sum(tp_clim[b, mo13]))

            # Three orthogonal partitioning anomalies (valid whenever P_1_3m >= 15 mm & P_clim >= 15 mm)
            d_et_p, d_ec_p, d_gp_p = np.nan, np.nan, np.nan
            if np.isfinite(p13) and p13 >= 15.0 and np.isfinite(pc13) and pc13 >= 15.0:
                gl_seg = gleam_et_bt[b, s13]
                glc = float(np.sum(gl_clim[b, mo13]))
                if np.isfinite(gl_seg).all() and np.isfinite(glc):
                    d_et_p = float(np.clip(np.sum(gl_seg) / p13, 0.0, 3.0) - np.clip(glc / pc13, 0.0, 3.0))

                ec_seg = ec_pml_bt[b, s13]
                ecc = float(np.sum(ec_clim[b, mo13]))
                if np.isfinite(ec_seg).all() and np.isfinite(ecc):
                    d_ec_p = float((np.sum(ec_seg) / p13) - (ecc / pc13))

                gp_seg = gpp_bt[b, s13]
                gpc = float(np.sum(gp_clim[b, mo13]))
                if np.isfinite(gp_seg).all() and np.isfinite(gpc):
                    d_gp_p = float((np.sum(gp_seg) / p13) - (gpc / pc13))

            rec: Dict[str, object] = {
                "panel": panel_tag,
                "drought_index": drought_name,
                "basin_id": str(m_rec["basin_id"]),
                "cluster_5deg": m_rec.get("cluster_5deg", -1),
                "ai_oudin": ai_val,
                "t_start_date": times_300[ts].strftime("%Y-%m-%d"),
                "t_end_date": times_300[te].strftime("%Y-%m-%d"),
                "drought_duration_mo": int(te - ts),
                "drought_min": d_min,
                "avail_post_mo": int(k_avail),
                "P_post_1_3m": p13,
                "P_post_1_6m": p16,
                "VPD_post_1_3m": vpd13,
                "Delta_Et_P_1_3m": d_et_p,
                "Delta_Ec_pml_P_1_3m": d_ec_p,
                "Delta_GPP_P_1_3m": d_gp_p,
            }

            for gv_key, zg_mat in z_greens.items():
                zg_b = zg_mat[b]
                rec[f"Tg_{gv_key}_00"] = compute_lag_allmo(zg_b, te, k_avail, thresh=0.0)
                rec[f"Tg_{gv_key}_m025"] = compute_lag_allmo(zg_b, te, k_avail, thresh=-0.25)

            for bv_key, zb_mat in z_blues.items():
                zb_b = zb_mat[b]
                rec[f"Tb_{bv_key}_00"] = compute_lag_allmo(zb_b, te, k_avail, thresh=0.0)
                rec[f"Tb_{bv_key}_m025"] = compute_lag_allmo(zb_b, te, k_avail, thresh=-0.25)
                rec[f"Def6_{bv_key}"] = compute_deficit_6m(zb_b, te, k_avail)
                dmin_b = float(np.nanmin(zb_b[ts:te])) if np.isfinite(zb_b[ts:te]).any() else np.nan
                rec[f"Init_{bv_key}"] = float(zb_b[te - 1]) if (te >= 1 and np.isfinite(zb_b[te - 1])) else dmin_b

            rows.append(rec)

    return pd.DataFrame(rows)


# ===========================================================================
# Step 3: Cluster-Robust Statistical Estimators (`5 deg x 5 deg` SE_cl5)
# ===========================================================================
def cluster_lag_diff_stats(df: pd.DataFrame, diff_col: str, cluster_col: str = "cluster_5deg") -> Optional[Dict[str, float]]:
    sub = df[[diff_col, "basin_id", cluster_col]].dropna().copy()
    vals = sub[diff_col].to_numpy(dtype=np.float64)
    n_ev = len(vals)
    if n_ev < 20:
        return None

    n_bas = int(sub["basin_id"].nunique())
    cl_arr = sub[cluster_col].to_numpy()
    uniq_cl, cl_inv = np.unique(cl_arr, return_inverse=True)
    n_cl = len(uniq_cl)
    if n_cl < 5:
        return None

    # 1) Event-pooled cluster-robust mean & SE_cl5 (df = G - 1)
    mu = float(np.mean(vals))
    sd_ev = float(np.std(vals, ddof=1))
    resid = vals - mu
    s_cl = np.zeros(n_cl, dtype=np.float64)
    np.add.at(s_cl, cl_inv, resid)
    adj = (n_cl / float(n_cl - 1)) * ((n_ev - 1) / float(max(n_ev - 1, 1)))
    se_cl5 = float(np.sqrt(adj * np.sum(s_cl ** 2)) / n_ev)
    t_cl5 = (mu / se_cl5) if se_cl5 > 1e-12 else np.nan
    p_cl5 = float(2.0 * stats.t.sf(abs(t_cl5), df=n_cl - 1)) if np.isfinite(t_cl5) else np.nan

    beta_std = (mu / sd_ev) if sd_ev > 1e-12 else np.nan
    se_std_cl5 = (se_cl5 / sd_ev) if sd_ev > 1e-12 else np.nan

    # 2) 5x5-deg Cluster Equal-Weighted mean & SE across G clusters (df = G - 1)
    cl_means = sub.groupby(cluster_col)[diff_col].mean().to_numpy(dtype=np.float64)
    mu_eq = float(np.mean(cl_means))
    sd_eq = float(np.std(cl_means, ddof=1))
    se_eq = float(sd_eq / np.sqrt(n_cl))
    t_eq = (mu_eq / se_eq) if se_eq > 1e-12 else np.nan
    p_eq = float(2.0 * stats.t.sf(abs(t_eq), df=n_cl - 1)) if np.isfinite(t_eq) else np.nan
    beta_std_eq = (mu_eq / sd_ev) if sd_ev > 1e-12 else np.nan
    se_std_eq = (se_eq / sd_ev) if sd_ev > 1e-12 else np.nan

    return {
        "n_events": n_ev,
        "n_basins": n_bas,
        "n_clusters_5deg": n_cl,
        "mean_lag_mo": mu,
        "se_cl5_mo": se_cl5,
        "t_cl5": t_cl5,
        "p_cl5": p_cl5,
        "median_lag_mo": float(np.median(vals)),
        "pct_pos_events": float(100.0 * np.mean(vals > 0.0)),
        "beta_std": beta_std,
        "se_std_cl5": se_std_cl5,
        "eqcl5_mean_lag_mo": mu_eq,
        "eqcl5_se_mo": se_eq,
        "eqcl5_t": t_eq,
        "eqcl5_p": p_eq,
        "eqcl5_beta_std": beta_std_eq,
        "eqcl5_se_std": se_std_eq,
    }


def fe_ols_cluster_focal(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "cluster_5deg",
    fe_col: str = "basin_id",
    min_obs: int = 35,
    min_clusters: int = 5,
) -> Optional[Dict[str, float]]:
    req = list(dict.fromkeys([y_col, cluster_col, fe_col] + list(x_cols)))
    for c in req:
        if c not in df.columns:
            return None

    sub = df[req].copy()
    for c in [y_col] + list(x_cols):
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub = sub[np.isfinite(sub[c])]
    sub = sub.dropna(subset=req)
    if len(sub) < min_obs:
        return None

    fe_counts = sub.groupby(fe_col)[y_col].transform("count")
    sub = sub[fe_counts >= 2].copy()
    if len(sub) < min_obs:
        return None

    n_fe = int(sub[fe_col].nunique())
    y_raw = sub[y_col].to_numpy(dtype=np.float64)
    y_tilde = y_raw - sub.groupby(fe_col)[y_col].transform("mean").to_numpy(dtype=np.float64)
    X_raw = sub[x_cols].to_numpy(dtype=np.float64)
    X_tilde = X_raw - sub.groupby(fe_col)[x_cols].transform("mean").to_numpy(dtype=np.float64)
    param_names = list(x_cols)

    col_norms = np.linalg.norm(X_tilde, axis=0)
    focal_name = x_cols[0]
    if col_norms[0] < 1e-10:
        return None

    keep_mask = col_norms >= 1e-10
    if not np.all(keep_mask):
        X_tilde = X_tilde[:, keep_mask]
        param_names = [p for p, km in zip(param_names, keep_mask) if km]

    n_obs, k_params = X_tilde.shape
    uniq_cl, cl_inv = np.unique(sub[cluster_col].to_numpy(), return_inverse=True)
    n_cl = len(uniq_cl)
    if n_cl < min_clusters or (n_obs - k_params - n_fe) <= 2:
        return None

    scales = np.where(np.linalg.norm(X_tilde, axis=0) > 1e-12, np.linalg.norm(X_tilde, axis=0), 1.0)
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
    vcov = (adj * (xtx_inv_sc @ meat_sc @ xtx_inv_sc)) / np.outer(scales, scales)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    f_idx = param_names.index(focal_name)
    b_f = float(beta[f_idx])
    se_f = float(se[f_idx])
    t_f = (b_f / se_f) if se_f > 1e-14 else np.nan
    p_f = float(2.0 * stats.t.sf(abs(t_f), df=n_cl - 1)) if np.isfinite(t_f) else np.nan

    x_sd = float(np.std(X_raw[:, 0], ddof=1))
    y_sd = float(np.std(y_raw, ddof=1))
    ratio_sd = (x_sd / y_sd) if (y_sd > 1e-12) else np.nan

    ss_res = float(np.dot(resid, resid))
    yc = y_tilde - np.mean(y_tilde)
    ss_tot = float(np.dot(yc, yc))
    r2_w = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan

    return {
        "n_events": n_obs,
        "n_basins": n_fe,
        "n_clusters_5deg": n_cl,
        "beta": b_f,
        "se_cl5": se_f,
        "beta_std": float(b_f * ratio_sd) if np.isfinite(ratio_sd) else np.nan,
        "se_std_cl5": float(se_f * ratio_sd) if np.isfinite(ratio_sd) else np.nan,
        "t_cl5": float(t_f),
        "p_cl5": float(p_f),
        "r2_within": r2_w,
    }


def prepare_h2_purge_sample(
    df_in: pd.DataFrame,
    init_col: str,
    p_min_mm: float,
    spline_df: int,
    add_within_basin_p_decile_fe: bool,
) -> Tuple[pd.DataFrame, List[str]]:
    d = df_in[pd.to_numeric(df_in["P_post_1_3m"], errors="coerce") >= p_min_mm].copy()
    if len(d) < 40:
        return d, []

    p_arr = d["P_post_1_3m"].to_numpy(dtype=np.float64)
    sp_mat = np.asarray(patsy.dmatrix(f'cr(x, df={spline_df}, constraints="center")', {"x": p_arr}))[:, 1:]
    sp_cols = []
    for j in range(sp_mat.shape[1]):
        cn = f"ns_P13_{j+1}"
        cv = sp_mat[:, j]
        sdv = float(np.std(cv, ddof=1))
        d[cn] = (cv - float(np.mean(cv))) / (sdv if sdv > 1e-12 else 1.0)
        sp_cols.append(cn)

    inv_p = 1.0 / p_arr
    inv_sd = float(np.std(inv_p, ddof=1))
    d["inv_P_post_1_3m"] = (inv_p - float(np.mean(inv_p))) / (inv_sd if inv_sd > 1e-12 else 1.0)

    dec_cols: List[str] = []
    if add_within_basin_p_decile_fe:
        b_pmean = d.groupby("basin_id")["P_post_1_3m"].transform("mean")
        rel_p = d["P_post_1_3m"] / np.maximum(b_pmean, 1.0)
        dec_labels = pd.qcut(rel_p.rank(method="first"), 10, labels=False)
        for k in range(1, 10):
            dc = f"wb_P13_dec_{k+1}"
            d[dc] = (dec_labels == k).astype(np.float64)
            dec_cols.append(dc)

    for raw_c in ["Delta_Et_P_1_3m", "Delta_Ec_pml_P_1_3m", "Delta_GPP_P_1_3m"]:
        d[f"{raw_c}_w199"] = winsorize_1_99(d[raw_c])

    ctrls = (
        sp_cols
        + ["inv_P_post_1_3m"]
        + dec_cols
        + ["P_post_1_6m", "drought_min", "drought_duration_mo", "VPD_post_1_3m", init_col]
    )
    return d, ctrls


# ===========================================================================
# Step 4: Specification Curve Visualization (`phase2_batch3_multiverse_curve.png`)
# ===========================================================================
def plot_multiverse_curve(df_h1: pd.DataFrame, df_h2: pd.DataFrame, logger: logging.Logger) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.65,
            "axes.edgecolor": PAL["ink"],
            "text.color": PAL["ink"],
            "axes.grid": False,
        }
    )

    fig = plt.figure(figsize=(9.85, 6.55))
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.25, 1.05],
        width_ratios=[1.0, 1.0],
        hspace=0.10,
        wspace=0.44,
    )

    blue_color_map = {
        "Caravan_Qobs": PAL["q_blue"],
        "Caravan_Qbase_Eck80": PAL["base_indigo"],
        "GRACE_CSR_TWSA": PAL["green_main"],
        "GRACE_JPL_TWSA": PAL["terracotta"],
    }
    blue_label_map = {
        "Caravan_Qobs": "Streamflow (Q_obs)",
        "Caravan_Qbase_Eck80": "Baseflow (Q_base)",
        "GRACE_CSR_TWSA": "CSR TWSA",
        "GRACE_JPL_TWSA": "JPL TWSA",
    }

    # ------------------------------------------------------------------
    # Left Column (Panels a & c): H1 Multiverse (144 Specifications)
    # ------------------------------------------------------------------
    ax_h1 = fig.add_subplot(gs[0, 0])
    ax_h1_bar = fig.add_subplot(gs[1, 0], sharex=ax_h1)
    for ax in (ax_h1, ax_h1_bar):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    s_h1 = df_h1.sort_values("beta_std", ascending=True).reset_index(drop=True)
    x1 = np.arange(1, len(s_h1) + 1, dtype=np.float64)
    y1 = s_h1["beta_std"].to_numpy(dtype=np.float64)
    se1 = s_h1["se_std_cl5"].to_numpy(dtype=np.float64)
    t_crit1 = stats.t.ppf(0.975, df=np.maximum(s_h1["n_clusters_5deg"].to_numpy(dtype=np.int32) - 1, 1))
    ci1_lo = y1 - t_crit1 * se1
    ci1_hi = y1 + t_crit1 * se1

    ax_h1.axhline(0.0, color=PAL["grey_cool"], linestyle="--", linewidth=0.75, zorder=1)
    ax_h1.fill_between(x1, ci1_lo, ci1_hi, color=PAL["grey_light"], alpha=0.65, linewidth=0, zorder=2, label="95% CI (5°×5° cluster)")

    for b_key, b_col in blue_color_map.items():
        m_sig = (s_h1["blue_observable"] == b_key) & (s_h1["p_cl5"] < 0.05) & (s_h1["beta_std"] > 0)
        m_ns = (s_h1["blue_observable"] == b_key) & (~m_sig)
        if m_sig.any():
            ax_h1.scatter(x1[m_sig], y1[m_sig], s=13, color=b_col, edgecolors="none", zorder=4, label=blue_label_map[b_key])
        if m_ns.any():
            ax_h1.scatter(x1[m_ns], y1[m_ns], s=13, facecolors="white", edgecolors=b_col, linewidths=0.75, zorder=4)

    # Also plot 5x5 equal-weighted sorted trend subtly
    y1_eq = s_h1["eqcl5_beta_std"].to_numpy(dtype=np.float64)
    ax_h1.plot(x1, pd.Series(y1_eq).rolling(7, center=True, min_periods=1).mean().to_numpy(), color=PAL["ink"], linestyle=":", linewidth=0.95, alpha=0.75, zorder=3, label="5°×5° eq.-wt. moving mean")

    pct_pos_h1 = 100.0 * float((s_h1["beta_std"] > 0).mean())
    pct_sig_h1 = 100.0 * float(((s_h1["beta_std"] > 0) & (s_h1["p_cl5"] < 0.05)).mean())
    pct_sig_h1_eq = 100.0 * float(((s_h1["eqcl5_beta_std"] > 0) & (s_h1["eqcl5_p"] < 0.05)).mean())
    med_mo_h1 = float(s_h1["mean_lag_mo"].median())
    iqr_lo_h1, iqr_hi_h1 = np.percentile(s_h1["mean_lag_mo"], [25, 75])

    ax_h1.text(
        0.03,
        0.96,
        f"H1: {len(s_h1)} specifications (RefNat AI ≥ 0.2)\n"
        f"Positive: {pct_pos_h1:.1f}% | Sig. positive (P < 0.05): {pct_sig_h1:.1f}%\n"
        f"5°×5° eq.-wt. sig. positive: {pct_sig_h1_eq:.1f}%\n"
        f"Median ΔT_BG = +{med_mo_h1:.2f} mo (IQR +{iqr_lo_h1:.2f} to +{iqr_hi_h1:.2f})",
        transform=ax_h1.transAxes,
        va="top",
        ha="left",
        fontsize=6.0,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": PAL["grey_light"], "alpha": 0.94},
    )
    ax_h1.set_ylabel("Standardized lag ΔT_BG / SD (95% CI)")
    ax_h1.set_title("a  H1 green–blue recovery lag multiverse (144 specs)", loc="left", fontweight="bold", pad=5)
    ax_h1.set_ylim(min(-0.08, float(np.nanmin(ci1_lo)) - 0.04), float(np.nanmax(ci1_hi)) + 0.22)
    ax_h1.legend(loc="lower right", frameon=False, fontsize=5.7, ncol=2, columnspacing=0.7, handletextpad=0.3)
    plt.setp(ax_h1.get_xticklabels(), visible=False)

    # H1 Barcode rows (14 rows)
    h1_rows = [
        ("Blue: Q_obs", s_h1["blue_observable"] == "Caravan_Qobs", PAL["q_blue"]),
        ("Blue: Q_base", s_h1["blue_observable"] == "Caravan_Qbase_Eck80", PAL["base_indigo"]),
        ("Blue: CSR TWSA", s_h1["blue_observable"] == "GRACE_CSR_TWSA", PAL["green_main"]),
        ("Blue: JPL TWSA", s_h1["blue_observable"] == "GRACE_JPL_TWSA", PAL["terracotta"]),
        ("Index: SPEI-3", s_h1["drought_index"] == "SPEI-3", PAL["ink"]),
        ("Index: SPI-3 (0-PET)", s_h1["drought_index"] == "SPI-3", PAL["ink"]),
        ("Index: SPI-6 (0-PET)", s_h1["drought_index"] == "SPI-6", PAL["ink"]),
        ("Peak ≤ −1.0 SD", np.isclose(s_h1["peak_severity_sd"], -1.0), "#52616B"),
        ("Peak ≤ −1.28 SD", np.isclose(s_h1["peak_severity_sd"], -1.28), "#52616B"),
        ("Peak ≤ −1.50 SD", np.isclose(s_h1["peak_severity_sd"], -1.5), "#52616B"),
        ("Recov ≥ 0.0 SD", np.isclose(s_h1["recovery_thresh_sd"], 0.0), PAL["gold"]),
        ("Recov ≥ −0.25 SD", np.isclose(s_h1["recovery_thresh_sd"], -0.25), PAL["gold"]),
        ("Green: GOSIF GPP", s_h1["green_observable"] == "GOSIF_GPP", PAL["green_main"]),
        ("Green: MODIS NIRv", s_h1["green_observable"] == "MODIS_NIRv", PAL["green_main"]),
    ]
    for r_idx, (r_lbl, r_mask, r_col) in enumerate(h1_rows):
        m_arr = np.asarray(r_mask, dtype=bool)
        ax_h1_bar.scatter(x1[m_arr], np.full(int(m_arr.sum()), r_idx), marker="|", s=22, linewidths=0.85, color=r_col)
    for sep_y in [3.5, 6.5, 9.5, 11.5]:
        ax_h1_bar.axhline(sep_y, color="#ECEEEF", linewidth=0.6)
    ax_h1_bar.set_yticks(np.arange(len(h1_rows)))
    ax_h1_bar.set_yticklabels([r[0] for r in h1_rows], fontsize=5.9)
    ax_h1_bar.invert_yaxis()
    ax_h1_bar.set_xlim(0, len(s_h1) + 2)
    ax_h1_bar.set_xlabel("H1 specifications ranked by standardized effect size")

    # ------------------------------------------------------------------
    # Right Column (Panels b & d): H2 Multiverse (108 Specifications)
    # ------------------------------------------------------------------
    ax_h2 = fig.add_subplot(gs[0, 1])
    ax_h2_bar = fig.add_subplot(gs[1, 1], sharex=ax_h2)
    for ax in (ax_h2, ax_h2_bar):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    d2_all = df_h2[df_h2["domain"] == "RefNat_All_AI_ge_0.2"].copy()
    d2_cmp = df_h2[df_h2["domain"] == "RefNat_Competition_AI_ge_0.65"].copy()

    # Merge corresponding AI >= 0.65 competition-domain estimate onto each of the 108 specs
    key_cols = ["blue_observable", "drought_index", "focal_predictor", "p_purge_tier"]
    d2_merged = d2_all.merge(
        d2_cmp[key_cols + ["beta_std", "p_cl5"]].rename(columns={"beta_std": "beta_std_ai065", "p_cl5": "p_cl5_ai065"}),
        on=key_cols,
        how="left",
    )
    s_h2 = d2_merged.sort_values("beta_std", ascending=True).reset_index(drop=True)
    x2 = np.arange(1, len(s_h2) + 1, dtype=np.float64)
    y2 = s_h2["beta_std"].to_numpy(dtype=np.float64)
    se2 = s_h2["se_std_cl5"].to_numpy(dtype=np.float64)
    t_crit2 = stats.t.ppf(0.975, df=np.maximum(s_h2["n_clusters_5deg"].to_numpy(dtype=np.int32) - 1, 1))
    ci2_lo = y2 - t_crit2 * se2
    ci2_hi = y2 + t_crit2 * se2

    ax_h2.axhline(0.0, color=PAL["grey_cool"], linestyle="--", linewidth=0.75, zorder=1)
    ax_h2.fill_between(x2, ci2_lo, ci2_hi, color=PAL["grey_light"], alpha=0.65, linewidth=0, zorder=2, label="95% CI (AI ≥ 0.2)")

    for b_key, b_col in blue_color_map.items():
        m_sig = (s_h2["blue_observable"] == b_key) & (s_h2["p_cl5"] < 0.05) & (s_h2["beta_std"] > 0)
        m_ns = (s_h2["blue_observable"] == b_key) & (~m_sig)
        if m_sig.any():
            ax_h2.scatter(x2[m_sig], y2[m_sig], s=15, color=b_col, edgecolors="none", zorder=4, label=f"{blue_label_map[b_key]} (P<0.05)")
        if m_ns.any():
            ax_h2.scatter(x2[m_ns], y2[m_ns], s=15, facecolors="white", edgecolors=b_col, linewidths=0.85, zorder=4)

    # Overlay sorted AI >= 0.65 competition-domain curve
    y2_cmp_sorted = np.sort(d2_cmp["beta_std"].to_numpy(dtype=np.float64))
    ax_h2.plot(x2, y2_cmp_sorted, color=PAL["terracotta"], linestyle="-.", linewidth=1.15, alpha=0.85, zorder=3, label="Sorted AI ≥ 0.65 domain")

    pct_pos_2a = 100.0 * float((s_h2["beta_std"] > 0).mean())
    pct_sig_2a = 100.0 * float(((s_h2["beta_std"] > 0) & (s_h2["p_cl5"] < 0.05)).mean())
    med_2a = float(s_h2["beta_std"].median())
    pct_pos_2c = 100.0 * float((d2_cmp["beta_std"] > 0).mean())
    pct_sig_2c = 100.0 * float(((d2_cmp["beta_std"] > 0) & (d2_cmp["p_cl5"] < 0.05)).mean())
    med_2c = float(d2_cmp["beta_std"].median())

    ax_h2.text(
        0.03,
        0.96,
        f"H2: {len(s_h2)} specifications (Basin FE + InitCtrl + P-purge)\n"
        f"All AI ≥ 0.2: {pct_pos_2a:.1f}% > 0 | {pct_sig_2a:.1f}% P < 0.05 (med β = +{med_2a:.3f})\n"
        f"AI ≥ 0.65: {pct_pos_2c:.1f}% > 0 | {pct_sig_2c:.1f}% P < 0.05 (med β = +{med_2c:.3f})\n"
        f"(Solid = P < 0.05; open circle = P ≥ 0.05)",
        transform=ax_h2.transAxes,
        va="top",
        ha="left",
        fontsize=5.85,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": PAL["grey_light"], "alpha": 0.94},
    )
    ax_h2.set_ylabel("Std. effect β_std on 6-mo blue deficit")
    ax_h2.set_title("b  H2 transpiration interception multiverse (108 specs)", loc="left", fontweight="bold", pad=5)
    ax_h2.set_ylim(min(-0.08, float(np.nanmin(ci2_lo)) - 0.03), max(float(np.nanmax(ci2_hi)), float(np.nanmax(y2_cmp_sorted))) + 0.16)
    ax_h2.legend(loc="lower right", frameon=False, fontsize=5.4, ncol=2, columnspacing=0.6, handletextpad=0.3)
    plt.setp(ax_h2.get_xticklabels(), visible=False)

    # H2 Barcode rows (13 rows)
    h2_rows = [
        ("Blue: Q_obs", s_h2["blue_observable"] == "Caravan_Qobs", PAL["q_blue"]),
        ("Blue: Q_base", s_h2["blue_observable"] == "Caravan_Qbase_Eck80", PAL["base_indigo"]),
        ("Blue: CSR TWSA", s_h2["blue_observable"] == "GRACE_CSR_TWSA", PAL["green_main"]),
        ("Blue: JPL TWSA", s_h2["blue_observable"] == "GRACE_JPL_TWSA", PAL["terracotta"]),
        ("Index: SPEI-3 (≤−1.28)", s_h2["drought_index"] == "SPEI-3", PAL["ink"]),
        ("Index: SPI-3 (0-PET)", s_h2["drought_index"] == "SPI-3", PAL["ink"]),
        ("Index: SPI-6 (0-PET)", s_h2["drought_index"] == "SPI-6", PAL["ink"]),
        ("Veg: GLEAM Δ(Et/P)", s_h2["focal_predictor"] == "GLEAM_Delta_Et_P", PAL["green_main"]),
        ("Veg: PML-v2 Δ(Ec/P)", s_h2["focal_predictor"] == "PMLv2_Delta_Ec_P", PAL["green_main"]),
        ("Veg: GOSIF Δ(GPP/P)", s_h2["focal_predictor"] == "GOSIF_Delta_GPP_P", PAL["green_main"]),
        ("Purge: P≥20 + ns(3)+1/P", s_h2["p_purge_tier"] == "Loose_P20_ns3_invP", PAL["gold"]),
        ("Purge: P≥30 + ns(4)+1/P", s_h2["p_purge_tier"] == "Baseline_P30_ns4_invP", PAL["gold"]),
        ("Purge: +Basin P-Decile FE", s_h2["p_purge_tier"] == "Strict_P30_ns4_invP_PDecFE", PAL["gold"]),
    ]
    for r_idx, (r_lbl, r_mask, r_col) in enumerate(h2_rows):
        m_arr = np.asarray(r_mask, dtype=bool)
        ax_h2_bar.scatter(x2[m_arr], np.full(int(m_arr.sum()), r_idx), marker="|", s=25, linewidths=0.95, color=r_col)
    for sep_y in [3.5, 6.5, 9.5]:
        ax_h2_bar.axhline(sep_y, color="#ECEEEF", linewidth=0.6)
    ax_h2_bar.set_yticks(np.arange(len(h2_rows)))
    ax_h2_bar.set_yticklabels([r[0] for r in h2_rows], fontsize=5.9)
    ax_h2_bar.invert_yaxis()
    ax_h2_bar.set_xlim(0, len(s_h2) + 2)
    ax_h2_bar.set_xlabel("H2 specifications ranked by standardized effect β_std (AI ≥ 0.2)")

    out_png = OUT_PHASE2 / "phase2_batch3_multiverse_curve.png"
    fig.savefig(out_png, dpi=600, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)
    logger.info("Saved Multiverse Specification Curve figure -> %s (%.2f MB)", out_png.name, out_png.stat().st_size / 1e6)
    return out_png


# ===========================================================================
# Main Pipeline
# ===========================================================================
def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Phase 2 Module 7: Zero-PET SPI-3/SPI-6 & H1-H2 Multiverse Specification Curve ===")

    # 1. Load Panel A (Caravan 4,638) & 1999 lead-in + Eckhardt Baseflow + PML-v2 Ec
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    meta_a["basin_id"] = meta_a["basin_id"].astype(str)

    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        t_var = dsa.variables["time"]
        base_str = t_var.units.split("since", 1)[1].strip()
        times_300 = pd.DatetimeIndex(
            pd.Timestamp(base_str) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D")
        )
        ids_a = [str(x) for x in dsa.variables["basin_id"][:]]
        spei3_a = np.ma.filled(dsa.variables["spei3"][:], np.nan).astype(np.float32)
        tp_a = np.ma.filled(dsa.variables["tp_mm"][:], np.nan).astype(np.float32)
        vpd_a = np.ma.filled(dsa.variables["vpd_kpa"][:], np.nan).astype(np.float32)
        gl_a = np.ma.filled(dsa.variables["gleam_et_mm"][:], np.nan).astype(np.float32)
        gpp_a = np.ma.filled(dsa.variables["gpp"][:], np.nan).astype(np.float32)
        nirv_a = np.ma.filled(dsa.variables["nirv"][:], np.nan).astype(np.float32)
        qobs_a = np.ma.filled(dsa.variables["Q_obs_mm"][:], np.nan).astype(np.float32)

    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as dsl:
        t_var_l = dsl.variables["time"]
        base_l = t_var_l.units.split("since", 1)[1].strip()
        times_480 = pd.DatetimeIndex(
            pd.Timestamp(base_l) + pd.to_timedelta(np.asarray(t_var_l[:], dtype=np.int64), unit="D")
        )
        m_1999 = (times_480 >= pd.Timestamp("1999-08-01")) & (times_480 <= pd.Timestamp("1999-12-01"))
        tp_a_lead99 = np.ma.filled(dsl.variables["tp_mm"][:, m_1999], np.nan).astype(np.float32)

    bf_df = pd.read_parquet(
        PROC_DIR / "caravan_monthly_baseflow_panel.parquet",
        columns=["basin_id", "date", "Q_base_mm"],
    )
    bf_2000 = bf_df[bf_df["date"] >= "2000-01-01"].copy()
    qbase_a = bf_2000["Q_base_mm"].to_numpy(dtype=np.float32).reshape(len(ids_a), len(times_300))

    # 2. Load Panel B (Level-05 GRACE 2,183)
    meta_b = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")
    meta_b["basin_id"] = meta_b["basin_id"].astype(str)

    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        ids_b = [str(x) for x in dsb.variables["basin_id"][:]]
        spei3_b = np.ma.filled(dsb.variables["spei3"][:], np.nan).astype(np.float32)
        tp_b = np.ma.filled(dsb.variables["tp_mm"][:], np.nan).astype(np.float32)
        vpd_b = np.ma.filled(dsb.variables["vpd_kpa"][:], np.nan).astype(np.float32)
        gl_b = np.ma.filled(dsb.variables["gleam_et_mm"][:], np.nan).astype(np.float32)
        gpp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float32)
        nirv_b = np.ma.filled(dsb.variables["nirv"][:], np.nan).astype(np.float32)
        csr_b = np.ma.filled(dsb.variables["csr_twsa_cm"][:], np.nan).astype(np.float32)
        jpl_b = np.ma.filled(dsb.variables["jpl_twsa_cm"][:], np.nan).astype(np.float32)

    # 3. Load PML-v2 Ec (2000-03..2024-12; 2000-01..02 NaN)
    pml_df = pd.read_parquet(PROC_DIR / "pmlv2_basin_monthly.parquet", columns=["panel", "basin_id", "date", "Ec_pml_mm"])
    ec_pml_a = pml_df[pml_df["panel"] == "PanelA_Caravan"]["Ec_pml_mm"].to_numpy(dtype=np.float32).reshape(len(ids_a), len(times_300))
    ec_pml_b = pml_df[pml_df["panel"] == "PanelB_Lev05"]["Ec_pml_mm"].to_numpy(dtype=np.float32).reshape(len(ids_b), len(times_300))

    # 4. Construct Gringorten SPI-3 & SPI-6 (100% Zero-PET)
    logger.info("Constructing zero-PET Gringorten SPI-3 & SPI-6 across 4,638 Panel A + 2,183 Panel B basins...")
    spi3_a = compute_gringorten_spi(tp_a, times_300, window_mo=3, leadin_1999=tp_a_lead99)
    spi6_a = compute_gringorten_spi(tp_a, times_300, window_mo=6, leadin_1999=tp_a_lead99)
    spi3_b = compute_gringorten_spi(tp_b, times_300, window_mo=3, leadin_1999=None)
    spi6_b = compute_gringorten_spi(tp_b, times_300, window_mo=6, leadin_1999=None)

    # Save SPI QC diagnostics
    spi_qc_rows = []
    for p_lbl, sp_ref, s3, s6, p_raw in [
        ("PanelA_Caravan_4638", spei3_a, spi3_a, spi6_a, tp_a),
        ("PanelB_Lev05_2183", spei3_b, spi3_b, spi6_b, tp_b),
    ]:
        m3 = np.isfinite(sp_ref) & np.isfinite(s3)
        m6 = np.isfinite(sp_ref) & np.isfinite(s6)
        m36 = np.isfinite(s3) & np.isfinite(s6)
        spi_qc_rows.append(
            {
                "panel": p_lbl,
                "n_basins": p_raw.shape[0],
                "pct_zero_monthly_precip": float(100.0 * np.mean(p_raw[np.isfinite(p_raw)] <= 0.1)),
                "SPI3_mean": float(np.nanmean(s3)),
                "SPI3_sd": float(np.nanstd(s3)),
                "SPI3_min": float(np.nanmin(s3)),
                "SPI3_max": float(np.nanmax(s3)),
                "SPI6_mean": float(np.nanmean(s6)),
                "SPI6_sd": float(np.nanstd(s6)),
                "corr_SPI3_vs_SPEI3": float(np.corrcoef(s3[m3], sp_ref[m3])[0, 1]),
                "corr_SPI6_vs_SPEI3": float(np.corrcoef(s6[m6], sp_ref[m6])[0, 1]),
                "corr_SPI3_vs_SPI6": float(np.corrcoef(s3[m36], s6[m36])[0, 1]),
            }
        )
    df_spi_qc = pd.DataFrame(spi_qc_rows)
    df_spi_qc.to_csv(OUT_PHASE2 / "mod7_spi_construction_qc.csv", index=False)
    logger.info(
        "Zero-PET SPI QC: Panel A r(SPI3,SPEI3)=%.3f, r(SPI6,SPEI3)=%.3f | Panel B r(SPI3,SPEI3)=%.3f, r(SPI6,SPEI3)=%.3f",
        df_spi_qc.loc[0, "corr_SPI3_vs_SPEI3"],
        df_spi_qc.loc[0, "corr_SPI6_vs_SPEI3"],
        df_spi_qc.loc[1, "corr_SPI3_vs_SPEI3"],
        df_spi_qc.loc[1, "corr_SPI6_vs_SPEI3"],
    )

    # 5. Compute detrended standardized z-scores for green & blue observables
    logger.info("Computing detrended standardized z-anomalies for GPP, NIRv, Q_obs, Q_base, CSR TWSA, JPL TWSA...")
    z_greens_a = {
        "GOSIF_GPP": compute_detrended_z(gpp_a, times_300),
        "MODIS_NIRv": compute_detrended_z(nirv_a, times_300),
    }
    z_blues_a = {
        "Caravan_Qobs": compute_detrended_z(qobs_a, times_300),
        "Caravan_Qbase_Eck80": compute_detrended_z(qbase_a, times_300),
    }
    z_greens_b = {
        "GOSIF_GPP": compute_detrended_z(gpp_b, times_300),
        "MODIS_NIRv": compute_detrended_z(nirv_b, times_300),
    }
    z_blues_b = {
        "GRACE_CSR_TWSA": compute_detrended_z(csr_b, times_300),
        "GRACE_JPL_TWSA": compute_detrended_z(jpl_b, times_300),
    }

    # 6. Build master candidate event tables for SPEI-3, SPI-3, SPI-6 (RefNat AI >= 0.2, peak <= -1.0 SD)
    logger.info("Extracting candidate meteorological drought events across SPEI-3, SPI-3, and SPI-6...")
    ev_master_a: Dict[str, pd.DataFrame] = {}
    ev_master_b: Dict[str, pd.DataFrame] = {}
    for d_name, mat_a, mat_b in [
        ("SPEI-3", spei3_a, spei3_b),
        ("SPI-3", spi3_a, spi3_b),
        ("SPI-6", spi6_a, spi6_b),
    ]:
        ev_master_a[d_name] = build_master_candidate_events(
            "PanelA_Caravan", meta_a, times_300, mat_a, d_name,
            tp_a, vpd_a, gl_a, ec_pml_a, gpp_a, z_greens_a, z_blues_a, is_grace_panel=False,
        )
        ev_master_b[d_name] = build_master_candidate_events(
            "PanelB_Lev05", meta_b, times_300, mat_b, d_name,
            tp_b, vpd_b, gl_b, ec_pml_b, gpp_b, z_greens_b, z_blues_b, is_grace_panel=True,
        )
        logger.info(
            "  [%s] Candidate RefNat (AI>=0.2, <=-1.0 SD) events: Panel A = %d, Panel B (no-gap) = %d",
            d_name, len(ev_master_a[d_name]), len(ev_master_b[d_name]),
        )

    # ------------------------------------------------------------------
    # 7. Run H1 Multiverse (144 Specifications)
    # ------------------------------------------------------------------
    logger.info("Running H1 Multiverse Matrix (144 orthogonal specifications)...")
    h1_rows: List[Dict[str, object]] = []
    spec_id_h1 = 0
    for b_obs, src_dict in [
        ("Caravan_Qobs", ev_master_a),
        ("Caravan_Qbase_Eck80", ev_master_a),
        ("GRACE_CSR_TWSA", ev_master_b),
        ("GRACE_JPL_TWSA", ev_master_b),
    ]:
        for d_idx in ["SPEI-3", "SPI-3", "SPI-6"]:
            df_cand = src_dict[d_idx]
            for pk_th in [-1.0, -1.28, -1.5]:
                # Note: baseline manuscript used `< -1.5` (identical for continuous floats to `<= -1.5`)
                df_pk = df_cand[df_cand["drought_min"] <= pk_th].copy()
                for rec_th, rec_suf in [(0.0, "00"), (-0.25, "m025")]:
                    for g_obs in ["GOSIF_GPP", "MODIS_NIRv"]:
                        spec_id_h1 += 1
                        tg_col = f"Tg_{g_obs}_{rec_suf}"
                        tb_col = f"Tb_{b_obs}_{rec_suf}"
                        df_pk["_diff"] = df_pk[tb_col] - df_pk[tg_col]
                        st = cluster_lag_diff_stats(df_pk, "_diff")
                        if st is None:
                            continue
                        row_h1 = {
                            "spec_id": spec_id_h1,
                            "blue_observable": b_obs,
                            "drought_index": d_idx,
                            "peak_severity_sd": pk_th,
                            "recovery_thresh_sd": rec_th,
                            "green_observable": g_obs,
                        }
                        row_h1.update(st)
                        h1_rows.append(row_h1)

    df_h1 = pd.DataFrame(h1_rows)
    df_h1.to_csv(OUT_PHASE2 / "mod7_h1_multiverse_144specs.csv", index=False)

    # H1 Summary Consistency Table
    def _summarize_h1(sub: pd.DataFrame, group_type: str, group_val: str) -> Dict[str, object]:
        q25_m, q75_m = np.percentile(sub["mean_lag_mo"], [25, 75])
        q25_s, q75_s = np.percentile(sub["beta_std"], [25, 75])
        return {
            "dimension": group_type,
            "level": group_val,
            "n_specs": len(sub),
            "pct_positive_pooled": float(100.0 * (sub["mean_lag_mo"] > 0).mean()),
            "pct_sig_pos_p05_pooled": float(100.0 * ((sub["mean_lag_mo"] > 0) & (sub["p_cl5"] < 0.05)).mean()),
            "pct_positive_eqcl5": float(100.0 * (sub["eqcl5_mean_lag_mo"] > 0).mean()),
            "pct_sig_pos_p05_eqcl5": float(100.0 * ((sub["eqcl5_mean_lag_mo"] > 0) & (sub["eqcl5_p"] < 0.05)).mean()),
            "median_DeltaT_mo": float(sub["mean_lag_mo"].median()),
            "iqr25_DeltaT_mo": float(q25_m),
            "iqr75_DeltaT_mo": float(q75_m),
            "min_DeltaT_mo": float(sub["mean_lag_mo"].min()),
            "max_DeltaT_mo": float(sub["mean_lag_mo"].max()),
            "median_beta_std": float(sub["beta_std"].median()),
            "iqr25_beta_std": float(q25_s),
            "iqr75_beta_std": float(q75_s),
        }

    h1_sum_rows = [_summarize_h1(df_h1, "Overall", "All_144_Specifications")]
    for dim_c in ["blue_observable", "drought_index", "peak_severity_sd", "recovery_thresh_sd", "green_observable"]:
        for val_c, grp_c in df_h1.groupby(dim_c, sort=False):
            h1_sum_rows.append(_summarize_h1(grp_c, dim_c, str(val_c)))
    df_h1_sum = pd.DataFrame(h1_sum_rows)
    df_h1_sum.to_csv(OUT_PHASE2 / "mod7_h1_multiverse_summary.csv", index=False)
    logger.info(
        "H1 Multiverse (%d specs): %.1f%% > 0, %.1f%% sig > 0 (eqcl5: %.1f%% > 0, %.1f%% sig > 0), median DeltaT = +%.2f mo",
        len(df_h1),
        df_h1_sum.loc[0, "pct_positive_pooled"],
        df_h1_sum.loc[0, "pct_sig_pos_p05_pooled"],
        df_h1_sum.loc[0, "pct_positive_eqcl5"],
        df_h1_sum.loc[0, "pct_sig_pos_p05_eqcl5"],
        df_h1_sum.loc[0, "median_DeltaT_mo"],
    )

    # ------------------------------------------------------------------
    # 8. Run H2 Multiverse (108 Specifications x 2 Domains = 216 Regressions)
    # ------------------------------------------------------------------
    logger.info("Running H2 Multiverse Matrix (108 specifications x 2 domains = 216 regressions)...")
    purge_tiers = [
        ("Baseline_P30_ns4_invP", 30.0, 4, False),
        ("Strict_P30_ns4_invP_PDecFE", 30.0, 4, True),
        ("Loose_P20_ns3_invP", 20.0, 3, False),
    ]
    focal_defs = [
        ("GLEAM_Delta_Et_P", "Delta_Et_P_1_3m_w199"),
        ("PMLv2_Delta_Ec_P", "Delta_Ec_pml_P_1_3m_w199"),
        ("GOSIF_Delta_GPP_P", "Delta_GPP_P_1_3m_w199"),
    ]
    domain_defs = [
        ("RefNat_All_AI_ge_0.2", 0.20),
        ("RefNat_Competition_AI_ge_0.65", 0.65),
    ]

    h2_rows: List[Dict[str, object]] = []
    for dom_lbl, ai_cut in domain_defs:
        spec_id_h2 = 0
        for b_obs, src_dict in [
            ("Caravan_Qobs", ev_master_a),
            ("Caravan_Qbase_Eck80", ev_master_a),
            ("GRACE_CSR_TWSA", ev_master_b),
            ("GRACE_JPL_TWSA", ev_master_b),
        ]:
            y_col = f"Def6_{b_obs}"
            init_col = f"Init_{b_obs}"
            for d_idx in ["SPEI-3", "SPI-3", "SPI-6"]:
                df_sub = src_dict[d_idx]
                df_sub = df_sub[(df_sub["drought_min"] <= -1.28) & (df_sub["ai_oudin"] >= ai_cut)].copy()
                for tier_lbl, p_cut, sp_df, use_dec_fe in purge_tiers:
                    d_prep, ctrls = prepare_h2_purge_sample(df_sub, init_col, p_cut, sp_df, use_dec_fe)
                    for foc_lbl, foc_col in focal_defs:
                        spec_id_h2 += 1
                        if not ctrls:
                            continue
                        res = fe_ols_cluster_focal(d_prep, y_col, [foc_col] + ctrls)
                        if res is None:
                            continue
                        row_h2 = {
                            "domain": dom_lbl,
                            "spec_id": spec_id_h2,
                            "blue_observable": b_obs,
                            "drought_index": d_idx,
                            "peak_severity_sd": -1.28,
                            "focal_predictor": foc_lbl,
                            "p_purge_tier": tier_lbl,
                        }
                        row_h2.update(res)
                        h2_rows.append(row_h2)

    df_h2 = pd.DataFrame(h2_rows)
    df_h2.to_csv(OUT_PHASE2 / "mod7_h2_multiverse_specs.csv", index=False)

    def _summarize_h2(sub: pd.DataFrame, dom: str, group_type: str, group_val: str) -> Dict[str, object]:
        q25, q75 = np.percentile(sub["beta_std"], [25, 75])
        return {
            "domain": dom,
            "dimension": group_type,
            "level": group_val,
            "n_specs": len(sub),
            "pct_beta_gt_0": float(100.0 * (sub["beta_std"] > 0).mean()),
            "pct_sig_pos_p05": float(100.0 * ((sub["beta_std"] > 0) & (sub["p_cl5"] < 0.05)).mean()),
            "pct_sig_pos_p10": float(100.0 * ((sub["beta_std"] > 0) & (sub["p_cl5"] < 0.10)).mean()),
            "pct_sig_neg_p05": float(100.0 * ((sub["beta_std"] < 0) & (sub["p_cl5"] < 0.05)).mean()),
            "median_beta_std": float(sub["beta_std"].median()),
            "iqr25_beta_std": float(q25),
            "iqr75_beta_std": float(q75),
            "min_beta_std": float(sub["beta_std"].min()),
            "max_beta_std": float(sub["beta_std"].max()),
        }

    h2_sum_rows = []
    for dom_lbl, _ in domain_defs:
        sub_d = df_h2[df_h2["domain"] == dom_lbl]
        h2_sum_rows.append(_summarize_h2(sub_d, dom_lbl, "Overall", "All_108_Specifications"))
        for dim_c in ["blue_observable", "drought_index", "focal_predictor", "p_purge_tier"]:
            for val_c, grp_c in sub_d.groupby(dim_c, sort=False):
                h2_sum_rows.append(_summarize_h2(grp_c, dom_lbl, dim_c, str(val_c)))
    df_h2_sum = pd.DataFrame(h2_sum_rows)
    df_h2_sum.to_csv(OUT_PHASE2 / "mod7_h2_multiverse_summary.csv", index=False)

    for dom_lbl in ["RefNat_All_AI_ge_0.2", "RefNat_Competition_AI_ge_0.65"]:
        r0 = df_h2_sum[(df_h2_sum["domain"] == dom_lbl) & (df_h2_sum["dimension"] == "Overall")].iloc[0]
        logger.info(
            "H2 Multiverse [%s] (%d specs): %.1f%% beta > 0, %.1f%% sig P<0.05 (%.1f%% P<0.10), %.1f%% sig neg, median beta_std = +%.3f",
            dom_lbl, r0["n_specs"], r0["pct_beta_gt_0"], r0["pct_sig_pos_p05"], r0["pct_sig_pos_p10"], r0["pct_sig_neg_p05"], r0["median_beta_std"],
        )

    # 9. Render Specification Curve Preview Figure
    plot_multiverse_curve(df_h1, df_h2, logger)
    logger.info("=== Completed Phase 2 Module 7 in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
