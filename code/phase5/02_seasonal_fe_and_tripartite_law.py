#!/usr/bin/env python3
"""
Phase 5 (Batch 5.1) — Module 2: Termination-Season / Radiative De-Confounding,
Physical Millimetre (mm/mm) Flux Interception Elasticity & Tripartite Attribution Law
(`src/phase5/02_seasonal_fe_and_tripartite_law.py`)

Strict Data Isolation:
  - Reads exclusively from `data/processed/` panels
    (`events_panel_a_caravan_baseflow.csv`, `panel_a_caravan_monthly.nc`,
     `caravan_monthly_baseflow_panel.parquet`, `events_panel_b_lev05.csv`,
     `panel_b_grace_lev05_monthly.nc`, `pmlv2_basin_monthly.parquet`, and Module 1's
     `events_usgs_boreholes.csv`).

Three Core Components (all with 5x5 deg spatial cluster-robust SE_cl5, df = G - 1, two-sided p_cl5):
  1. Fortress Seasonal & Radiative De-Confounding:
     - S0: Locked H2 (`Basin_FE + InitBlueCtrl + P_1_3m>=30 + ns(P_1_3m,4) + 1/P_1_3m + P_1_6m + VPD_1_3m + spei_min + duration`)
     - S1: S0 + `Termination-Calendar-Month FE` (12 calendar months) + `PET_anom_1_3m`
     - S2: S0 + Saturated `Basin x Termination-Season` Joint FE (`DJF/MAM/JJA/SON` within-basin-within-season!) + `PET_anom_1_3m`
     Evaluated across 5 blue-water observables (`Caravan Q_obs`, `Caravan Q_base`, `CSR TWSA`, `JPL TWSA`, `USGS Boreholes`),
     3 orthogonal vegetation predictors (`GLEAM Delta(Et/P)`, `PML-v2 Delta(Ec/P)`, `GOSIF Delta(GPP/P)`),
     4 aridity strata, and the 7-bin continuous AI phase-transition curve.
  2. Physical Millimetre Flux Elasticity (`mm / mm`):
     - Under `Basin x Termination-Season FE` + initial physical flow (`mm/mo`) + `ns(P_1_3m_mm, 4)` +
       `ns(P_4_6m_mm, 4)` + `PET_1_3m_mm`, quantifies how many `mm` of 1-6m cumulative river discharge
       deficit (`Deficit_Qobs_1_6m_mm`) and perennial baseflow deficit (`Deficit_Qbase_1_6m_mm`) are added
       per `1 mm` of 1-3m excess canopy transpiration (`GLEAM Et_mm` and `PML-v2 Ec_mm`).
  3. Global Tripartite Counterfactual Attribution Law:
     - Decomposes observed green-to-blue lag `Delta_T_BG` and 6-month deficit `D_blue_6m` across all drought
       events into strictly additive shares (`100.0%`):
         (i)   Passive Hydrogeological Storage Geometry (%)
         (ii)  Active Biotic Transpiration Interception Tax (%)
         (iii) Anthropogenic Impoundment & Consumptive Overdraft (%)

Outputs:
  - `outputs/phase5/mod2_seasonal_fe_deconfounding_strata.csv`
  - `outputs/phase5/mod2_seasonal_fe_7bin_phase_curves.csv`
  - `outputs/phase5/mod2_physical_mm_per_mm_elasticity.csv`
  - `outputs/phase5/mod2_tripartite_attribution_ledger.csv`
"""

from __future__ import annotations

import logging
import math
import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE5 = PROJECT_ROOT / "outputs" / "phase5"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase5_02_seasonal_fe_and_tripartite_law.log"

TIME_2000_2024 = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
N_MO = len(TIME_2000_2024)


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE5.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase5_mod2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def winsorize_1_99(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    fin = v[np.isfinite(v)]
    if len(fin) < 20:
        return v
    lo, hi = np.percentile(fin, [1.0, 99.0])
    return v.clip(lower=float(lo), upper=float(hi))


def month_to_season(mo: pd.Series) -> pd.Series:
    m = pd.to_numeric(mo, errors="coerce").fillna(0).astype(int)
    return np.select(
        [m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8]), m.isin([9, 10, 11])],
        ["DJF", "MAM", "JJA", "SON"],
        default="UNK",
    )


def fe_ols_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "cluster_5deg",
    fe_col: Optional[str] = None,
    min_obs: int = 25,
    min_clusters: int = 5,
) -> Optional[Dict[str, object]]:
    req = list(dict.fromkeys([y_col, cluster_col] + list(x_cols) + ([fe_col] if fe_col else [])))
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

    if fe_col is not None:
        cnt = sub.groupby(fe_col)[y_col].transform("count")
        sub = sub[cnt >= 2].copy()
        if len(sub) < min_obs:
            return None
        n_fe = int(sub[fe_col].nunique())
        y_raw = sub[y_col].to_numpy(dtype=np.float64)
        y_tilde = y_raw - sub.groupby(fe_col)[y_col].transform("mean").to_numpy(dtype=np.float64)
        X_raw = sub[x_cols].to_numpy(dtype=np.float64)
        X_tilde = X_raw - sub.groupby(fe_col)[x_cols].transform("mean").to_numpy(dtype=np.float64)

        # Drop any collinear dummy column (while strictly requiring focal predictor x_cols[0] to retain variance)
        col_sds = np.std(X_tilde, axis=0, ddof=1)
        if len(col_sds) == 0 or col_sds[0] < 1e-11:
            return None
        keep_mask = col_sds >= 1e-11
        keep_mask[0] = True
        X_tilde = X_tilde[:, keep_mask]
        col_names = [c for c, k in zip(x_cols, keep_mask) if k]
        k_absorbed = n_fe
    else:
        n_fe = 0
        y_raw = sub[y_col].to_numpy(dtype=np.float64)
        y_tilde = y_raw.copy()
        X_tilde = np.column_stack([np.ones(len(sub), dtype=np.float64), sub[x_cols].to_numpy(dtype=np.float64)])
        col_names = ["const"] + list(x_cols)
        k_absorbed = 0

    n_obs = len(sub)
    uniq_cl, cl_inv = np.unique(sub[cluster_col].to_numpy(dtype=str), return_inverse=True)
    n_cl = len(uniq_cl)
    if n_cl < min_clusters:
        return None

    k_x = X_tilde.shape[1]
    XtX = X_tilde.T @ X_tilde
    XtX_inv = np.linalg.pinv(XtX, rcond=1e-12)
    beta = XtX_inv @ (X_tilde.T @ y_tilde)
    resid = y_tilde - X_tilde @ beta

    S = np.zeros((n_cl, k_x), dtype=np.float64)
    np.add.at(S, cl_inv, X_tilde * resid[:, None])
    meat = S.T @ S
    dof_denom = max(n_obs - k_absorbed - k_x, 1)
    adj = (n_cl / float(n_cl - 1)) * ((n_obs - 1) / float(dof_denom))
    vcov = adj * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    tss = float(np.dot(y_tilde - np.mean(y_tilde), y_tilde - np.mean(y_tilde)))
    rss = float(np.dot(resid, resid))
    r2 = 1.0 - rss / tss if tss > 1e-14 else np.nan

    sd_y = float(np.std(y_raw, ddof=1))
    coefs: Dict[str, Dict[str, float]] = {}
    for idx, cname in enumerate(col_names):
        b_i = float(beta[idx])
        se_i = float(se[idx])
        t_i = b_i / se_i if se_i > 1e-14 else np.nan
        p_i = float(2.0 * stats.t.sf(abs(t_i), df=n_cl - 1)) if np.isfinite(t_i) else np.nan
        if cname != "const" and cname in sub.columns and sd_y > 1e-14:
            sd_x = float(np.std(sub[cname].to_numpy(dtype=np.float64), ddof=1))
            b_std = b_i * (sd_x / sd_y)
            se_std = se_i * (sd_x / sd_y)
        else:
            b_std, se_std = np.nan, np.nan
        coefs[cname] = {
            "beta": b_i,
            "se_cl5": se_i,
            "beta_std": b_std,
            "se_std_cl5": se_std,
            "t_cl5": t_i,
            "p_cl5": p_i,
        }

    return {
        "n_obs": n_obs,
        "n_fe_groups": n_fe,
        "n_clusters_5deg": n_cl,
        "r2_within": r2,
        "coefs": coefs,
    }


def cluster_mean_se(y: np.ndarray, cl_arr: np.ndarray) -> Tuple[float, float, float]:
    fin = np.isfinite(y)
    yv = y[fin].astype(np.float64)
    cv = cl_arr[fin].astype(str)
    n_obs = len(yv)
    if n_obs < 10:
        return np.nan, np.nan, np.nan
    mu = float(np.mean(yv))
    uniq_c, inv_c = np.unique(cv, return_inverse=True)
    n_cl = len(uniq_c)
    if n_cl < 4:
        se = float(np.std(yv, ddof=1) / math.sqrt(n_obs))
        p = float(2.0 * stats.t.sf(abs(mu / se), df=max(n_obs - 1, 1))) if se > 1e-14 else np.nan
        return mu, se, p
    S = np.zeros(n_cl, dtype=np.float64)
    np.add.at(S, inv_c, yv - mu)
    adj = n_cl / float(n_cl - 1)
    se = math.sqrt(max(adj * float(np.dot(S, S)) / float(n_obs * n_obs), 0.0))
    t_v = mu / se if se > 1e-14 else np.nan
    p_v = float(2.0 * stats.t.sf(abs(t_v), df=n_cl - 1)) if np.isfinite(t_v) else np.nan
    return mu, se, p_v


# =============================================================================
# ENRICH PANEL A & PANEL B EVENT TABLES WITH PET_1_3m, PML-v2 Ec & PHYSICAL MM
# =============================================================================
def prepare_enriched_panels(logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    logger.info("Enriching Panel A (Caravan + Baseflow) and Panel B (GRACE Level-05) events with PET, PML-v2 Ec, and physical mm deficits ...")

    # Load PML-v2 monthly parquet
    pml_pq = pd.read_parquet(PROC_DIR / "pmlv2_basin_monthly.parquet")
    pml_a = pml_pq[pml_pq["panel"] == "PanelA_Caravan"].pivot(index="basin_id", columns="date", values="Ec_pml_mm")
    pml_b = pml_pq[pml_pq["panel"] == "PanelB_Lev05"].pivot(index="basin_id", columns="date", values="Ec_pml_mm")
    date_cols = TIME_2000_2024.strftime("%Y-%m-%d").tolist()
    pml_a = pml_a.reindex(columns=date_cols)
    pml_b = pml_b.reindex(columns=date_cols)

    # --- Panel A ---
    eva = pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv")
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        a_ids = [str(x) for x in dsa.variables["basin_id"][:]]
        a_map = {bid: i for i, bid in enumerate(a_ids)}
        tp_a = np.ma.filled(dsa.variables["tp_mm"][:], np.nan).astype(np.float64)
        pet_a = np.ma.filled(dsa.variables["pet_oudin_mm"][:], np.nan).astype(np.float64)
        et_a = np.ma.filled(dsa.variables["gleam_et_mm"][:], np.nan).astype(np.float64)
        qobs_a = np.ma.filled(dsa.variables["Q_obs_mm"][:], np.nan).astype(np.float64)

    ec_a_mat = pml_a.reindex(a_ids).to_numpy(dtype=np.float64)

    # Load monthly separated baseflow for physical mm deficit accounting
    bf_pq = pd.read_parquet(
        PROC_DIR / "caravan_monthly_baseflow_panel.parquet",
        columns=["basin_id", "date", "Q_base_mm", "Q_quick_mm"],
    )
    bf_piv = bf_pq.pivot(index="basin_id", columns="date", values="Q_base_mm").reindex(index=a_ids, columns=date_cols)
    qbase_a = bf_piv.to_numpy(dtype=np.float64)

    # Precompute calendar-month climatologies per Panel A basin
    months_1d = TIME_2000_2024.month.to_numpy(dtype=np.int32)
    n_ba = len(a_ids)
    qobs_clim_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    qbase_clim_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    tp_clim_mo_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    et_clim_mo_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    ec_clim_mo_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    pet_clim_mo_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    ec_p_clim_3m_a = np.full((n_ba, 12), np.nan, dtype=np.float64)
    et_p_mo_p10_a = np.full((n_ba, 12), np.nan, dtype=np.float64)

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            mm = months_1d == mo
            qobs_clim_a[:, mo - 1] = np.nanmean(qobs_a[:, mm], axis=1)
            qbase_clim_a[:, mo - 1] = np.nanmean(qbase_a[:, mm], axis=1)
            tp_clim_mo_a[:, mo - 1] = np.nanmean(tp_a[:, mm], axis=1)
            et_clim_mo_a[:, mo - 1] = np.nanmean(et_a[:, mm], axis=1)
            ec_clim_mo_a[:, mo - 1] = np.nanmean(ec_a_mat[:, mm], axis=1)
            pet_clim_mo_a[:, mo - 1] = np.nanmean(pet_a[:, mm], axis=1)

            t_starts = [t for t in np.where(mm)[0] if t + 2 < N_MO]
            p3 = np.stack([np.sum(tp_a[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            ec3 = np.stack([np.sum(ec_a_mat[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            et3 = np.stack([np.sum(et_a[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            ratio = np.where((p3 >= 15.0) & np.isfinite(ec3), ec3 / p3, np.nan)
            cnt_r = np.isfinite(ratio).sum(axis=1)
            ec_p_clim_3m_a[:, mo - 1] = np.where(cnt_r >= 4, np.nanmean(ratio, axis=1), np.nan)

            r_et = np.where((p3 >= 15.0) & np.isfinite(et3), np.clip(et3 / p3, 0.0, 2.0), np.nan)
            for jb_i in range(n_ba):
                rv = r_et[jb_i][np.isfinite(r_et[jb_i])]
                if rv.size >= 4:
                    et_p_mo_p10_a[jb_i, mo - 1] = float(np.percentile(rv, 10.0))

    date_to_t = {d: idx for idx, d in enumerate(date_cols)}
    n_eva = len(eva)
    pet13_a = np.full(n_eva, np.nan)
    pet_anom13_a = np.full(n_eva, np.nan)
    p46_a = np.full(n_eva, np.nan)
    dp13_mm_a = np.full(n_eva, np.nan)
    dp46_mm_a = np.full(n_eva, np.nan)
    ec13_a = np.full(n_eva, np.nan)
    d_ec_mm13_a = np.full(n_eva, np.nan)
    d_ec_p13_a = np.full(n_eva, np.nan)
    qinit_mm_a = np.full(n_eva, np.nan)
    qbinit_mm_a = np.full(n_eva, np.nan)
    dqinit_mm_a = np.full(n_eva, np.nan)
    dqbinit_mm_a = np.full(n_eva, np.nan)
    qclim16_mm_a = np.full(n_eva, np.nan)
    qbclim16_mm_a = np.full(n_eva, np.nan)
    def_qobs_mm_a = np.full(n_eva, np.nan)
    def_qbase_mm_a = np.full(n_eva, np.nan)
    short_qobs_mm_a = np.full(n_eva, np.nan)
    short_qbase_mm_a = np.full(n_eva, np.nan)
    et_p_phys13_a = np.full(n_eva, np.nan)
    et_p_p10_ev_a = np.full(n_eva, np.nan)

    bids_eva = eva["basin_id"].astype(str).tolist()
    teds_eva = eva["t_end_date"].astype(str).tolist()
    for r_i, (bid, ted) in enumerate(zip(bids_eva, teds_eva)):
        jb = a_map.get(bid)
        te = date_to_t.get(ted)
        if jb is None or te is None or te < 1 or te + 6 >= N_MO:
            continue
        et_p_p10_ev_a[r_i] = et_p_mo_p10_a[jb, months_1d[te + 1] - 1]
        qinit_mm_a[r_i] = qobs_a[jb, te - 1]
        qbinit_mm_a[r_i] = qbase_a[jb, te - 1]
        m_pre = months_1d[te - 1] - 1
        dqinit_mm_a[r_i] = qobs_a[jb, te - 1] - qobs_clim_a[jb, m_pre]
        dqbinit_mm_a[r_i] = qbase_a[jb, te - 1] - qbase_clim_a[jb, m_pre]

        pe_seg = pet_a[jb, te + 1 : te + 4]
        if np.all(np.isfinite(pe_seg)):
            pet13_a[r_i] = float(np.sum(pe_seg))
            pe_cl = sum(pet_clim_mo_a[jb, (months_1d[te + k] - 1)] for k in (1, 2, 3))
            pet_anom13_a[r_i] = pet13_a[r_i] - pe_cl

        p13_seg = tp_a[jb, te + 1 : te + 4]
        et13_seg = et_a[jb, te + 1 : te + 4]
        if np.all(np.isfinite(p13_seg)):
            p13_sum_a = float(np.sum(p13_seg))
            p13_cl = sum(tp_clim_mo_a[jb, (months_1d[te + k] - 1)] for k in (1, 2, 3))
            dp13_mm_a[r_i] = p13_sum_a - p13_cl
            if p13_sum_a >= 15.0 and np.all(np.isfinite(et13_seg)):
                et_p_phys13_a[r_i] = float(np.clip(np.sum(et13_seg) / p13_sum_a, 0.0, 2.0))

        p46_seg = tp_a[jb, te + 4 : te + 7]
        if np.all(np.isfinite(p46_seg)):
            p46_a[r_i] = float(np.sum(p46_seg))
            p46_cl = sum(tp_clim_mo_a[jb, (months_1d[te + k] - 1)] for k in (4, 5, 6))
            dp46_mm_a[r_i] = p46_a[r_i] - p46_cl

        ec_seg = ec_a_mat[jb, te + 1 : te + 4]
        if np.all(np.isfinite(ec_seg)):
            ec13_a[r_i] = float(np.sum(ec_seg))
            ec_cl = sum(ec_clim_mo_a[jb, (months_1d[te + k] - 1)] for k in (1, 2, 3))
            d_ec_mm13_a[r_i] = ec13_a[r_i] - ec_cl
            p13_s = float(np.sum(p13_seg))
            mo1 = months_1d[te + 1] - 1
            if np.all(np.isfinite(p13_seg)) and p13_s > 5.0 and np.isfinite(ec_p_clim_3m_a[jb, mo1]):
                d_ec_p13_a[r_i] = ec13_a[r_i] / p13_s - ec_p_clim_3m_a[jb, mo1]

        qo_6 = qobs_a[jb, te + 1 : te + 7]
        qo_c6 = np.array([qobs_clim_a[jb, months_1d[te + k] - 1] for k in range(1, 7)])
        if np.all(np.isfinite(qo_6)) and np.all(np.isfinite(qo_c6)):
            qclim16_mm_a[r_i] = float(np.sum(qo_c6))
            def_qobs_mm_a[r_i] = float(np.sum(np.maximum(0.0, qo_c6 - qo_6)))
            short_qobs_mm_a[r_i] = float(np.sum(qo_c6 - qo_6))

        qb_6 = qbase_a[jb, te + 1 : te + 7]
        qb_c6 = np.array([qbase_clim_a[jb, months_1d[te + k] - 1] for k in range(1, 7)])
        if np.all(np.isfinite(qb_6)) and np.all(np.isfinite(qb_c6)):
            qbclim16_mm_a[r_i] = float(np.sum(qb_c6))
            def_qbase_mm_a[r_i] = float(np.sum(np.maximum(0.0, qb_c6 - qb_6)))
            short_qbase_mm_a[r_i] = float(np.sum(qb_c6 - qb_6))

    eva["PET_post_1_3m"] = pet13_a
    eva["PET_anom_1_3m"] = pet_anom13_a
    eva["P_post_4_6m"] = p46_a
    eva["Delta_P_1_3m_mm"] = dp13_mm_a
    eva["Delta_P_4_6m_mm"] = dp46_mm_a
    eva["Ec_pml_post_1_3m"] = ec13_a
    eva["Delta_Ec_mm_1_3m"] = d_ec_mm13_a
    eva["Delta_Ec_P_1_3m"] = d_ec_p13_a
    eva["Q_init_mm"] = qinit_mm_a
    eva["Qbase_init_mm"] = qbinit_mm_a
    eva["Delta_Q_init_mm"] = dqinit_mm_a
    eva["Delta_Qbase_init_mm"] = dqbinit_mm_a
    eva["Qclim_1_6m_mm"] = qclim16_mm_a
    eva["Qbase_clim_1_6m_mm"] = qbclim16_mm_a
    eva["Deficit_Qobs_1_6m_mm"] = def_qobs_mm_a
    eva["Deficit_Qbase_1_6m_mm"] = def_qbase_mm_a
    eva["Shortfall_Qobs_1_6m_mm"] = short_qobs_mm_a
    eva["Shortfall_Qbase_1_6m_mm"] = short_qbase_mm_a
    eva["Et_P_phys_1_3m"] = et_p_phys13_a
    eva["Et_P_p10_basin"] = et_p_p10_ev_a
    eva["term_season"] = month_to_season(eva["t_end_month"])
    eva["basin_season_fe"] = eva["basin_id"].astype(str) + "_" + eva["term_season"].astype(str)

    # --- Panel B ---
    evb = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        b_ids = [str(x) for x in dsb.variables["basin_id"][:]]
        b_map = {bid: i for i, bid in enumerate(b_ids)}
        # Also map with hybas5_ prefix if present in events table
        for i, bid in enumerate(b_ids):
            b_map[f"hybas5_{bid}"] = i
        tp_b = np.ma.filled(dsb.variables["tp_mm"][:], np.nan).astype(np.float64)
        pet_b = np.ma.filled(dsb.variables["pet_oudin_mm"][:], np.nan).astype(np.float64)
        gpp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float64)
        et_b = np.ma.filled(dsb.variables["gleam_et_mm"][:], np.nan).astype(np.float64)

    # PML-v2 basin_ids in Panel B may be stored with or without hybas5_
    pml_b_idx = [bid if bid in pml_b.index else f"hybas5_{bid}" for bid in b_ids]
    ec_b_mat = pml_b.reindex(pml_b_idx).to_numpy(dtype=np.float64)

    n_bb = len(b_ids)
    pet_clim_mo_b = np.full((n_bb, 12), np.nan, dtype=np.float64)
    ec_p_clim_3m_b = np.full((n_bb, 12), np.nan, dtype=np.float64)
    gpp_p_clim_3m_b = np.full((n_bb, 12), np.nan, dtype=np.float64)
    et_p_mo_p10_b = np.full((n_bb, 12), np.nan, dtype=np.float64)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            mm = months_1d == mo
            pet_clim_mo_b[:, mo - 1] = np.nanmean(pet_b[:, mm], axis=1)
            t_starts = [t for t in np.where(mm)[0] if t + 2 < N_MO]
            p3 = np.stack([np.sum(tp_b[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            ec3 = np.stack([np.sum(ec_b_mat[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            gp3 = np.stack([np.sum(gpp_b[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            et3 = np.stack([np.sum(et_b[:, t : t + 3], axis=1) for t in t_starts], axis=1)
            r_ec = np.where((p3 >= 15.0) & np.isfinite(ec3), ec3 / p3, np.nan)
            r_gp = np.where((p3 >= 15.0) & np.isfinite(gp3), gp3 / p3, np.nan)
            r_et = np.where((p3 >= 15.0) & np.isfinite(et3), np.clip(et3 / p3, 0.0, 2.0), np.nan)
            ec_p_clim_3m_b[:, mo - 1] = np.where(np.isfinite(r_ec).sum(axis=1) >= 4, np.nanmean(r_ec, axis=1), np.nan)
            gpp_p_clim_3m_b[:, mo - 1] = np.where(np.isfinite(r_gp).sum(axis=1) >= 4, np.nanmean(r_gp, axis=1), np.nan)
            for jb_i in range(n_bb):
                rv = r_et[jb_i][np.isfinite(r_et[jb_i])]
                if rv.size >= 4:
                    et_p_mo_p10_b[jb_i, mo - 1] = float(np.percentile(rv, 10.0))

    n_evb = len(evb)
    pet13_b = np.full(n_evb, np.nan)
    pet_anom13_b = np.full(n_evb, np.nan)
    d_ec_p13_b = np.full(n_evb, np.nan)
    d_gp_p13_b = np.full(n_evb, np.nan)
    et_p_phys13_b = np.full(n_evb, np.nan)
    et_p_p10_ev_b = np.full(n_evb, np.nan)
    for r_i, (bid, ted) in enumerate(zip(evb["basin_id"].astype(str), evb["t_end_date"].astype(str))):
        jb = b_map.get(bid)
        te = date_to_t.get(ted)
        if jb is None or te is None or te < 1 or te + 6 >= N_MO:
            continue
        et_p_p10_ev_b[r_i] = et_p_mo_p10_b[jb, months_1d[te + 1] - 1]
        pe_seg = pet_b[jb, te + 1 : te + 4]
        if np.all(np.isfinite(pe_seg)):
            pet13_b[r_i] = float(np.sum(pe_seg))
            pet_anom13_b[r_i] = pet13_b[r_i] - sum(pet_clim_mo_b[jb, months_1d[te + k] - 1] for k in (1, 2, 3))
        p13_seg = tp_b[jb, te + 1 : te + 4]
        ec_seg = ec_b_mat[jb, te + 1 : te + 4]
        gp_seg = gpp_b[jb, te + 1 : te + 4]
        et_seg = et_b[jb, te + 1 : te + 4]
        if np.all(np.isfinite(p13_seg)):
            p13_s = float(np.sum(p13_seg))
            mo1 = months_1d[te + 1] - 1
            if p13_s >= 15.0 and np.all(np.isfinite(et_seg)):
                et_p_phys13_b[r_i] = float(np.clip(np.sum(et_seg) / p13_s, 0.0, 2.0))
            if p13_s > 5.0:
                if np.all(np.isfinite(ec_seg)) and np.isfinite(ec_p_clim_3m_b[jb, mo1]):
                    d_ec_p13_b[r_i] = float(np.sum(ec_seg)) / p13_s - ec_p_clim_3m_b[jb, mo1]
                if np.all(np.isfinite(gp_seg)) and np.isfinite(gpp_p_clim_3m_b[jb, mo1]):
                    d_gp_p13_b[r_i] = float(np.sum(gp_seg)) / p13_s - gpp_p_clim_3m_b[jb, mo1]

    evb["PET_post_1_3m"] = pet13_b
    evb["PET_anom_1_3m"] = pet_anom13_b
    evb["Delta_Ec_P_1_3m"] = d_ec_p13_b
    evb["Et_P_phys_1_3m"] = et_p_phys13_b
    evb["Et_P_p10_basin"] = et_p_p10_ev_b
    if "Delta_GPP_P_1_3m" not in evb.columns:
        evb["Delta_GPP_P_1_3m"] = d_gp_p13_b
    evb["term_season"] = month_to_season(evb["t_end_month"])
    evb["basin_season_fe"] = evb["basin_id"].astype(str) + "_" + evb["term_season"].astype(str)

    # --- Borehole Events (from Module 1) ---
    well_ev_path = PROC_DIR / "events_usgs_boreholes.csv"
    evw = None
    if well_ev_path.exists():
        evw = pd.read_csv(well_ev_path)
        evw = evw[evw["trigger_index"] == "SPEI3"].copy()
        evw["basin_id"] = evw["well_id"].astype(str)
        evw["basin_class"] = np.where(evw["well_class"] == "Natural_Aquifer_Wells", "Reference_Natural", "Regulated")
        evw["term_season"] = month_to_season(evw["t_end_month"])
        evw["basin_season_fe"] = evw["basin_id"] + "_" + evw["term_season"].astype(str)
        logger.info("Loaded %d USGS borehole SPEI-3 drought episodes from %s.", len(evw), well_ev_path.name)

    return eva, evb, evw


# =============================================================================
# PART 2.1: SEASONAL & RADIATIVE DE-CONFOUNDING (S0 vs S1 vs S2)
# =============================================================================
def add_h2_spline_and_month_dummies(df_in: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    d = df_in[pd.to_numeric(df_in["P_post_1_3m"], errors="coerce") >= 30.0].copy()
    if len(d) < 40:
        return d, [], []
    p_arr = d["P_post_1_3m"].to_numpy(dtype=np.float64)
    sp_mat = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p_arr}))[:, 1:]
    sp_cols = []
    for j in range(sp_mat.shape[1]):
        cn = f"ns_P13_{j+1}"
        cv = sp_mat[:, j]
        sd = float(np.std(cv, ddof=1))
        d[cn] = (cv - float(np.mean(cv))) / (sd if sd > 1e-12 else 1.0)
        sp_cols.append(cn)

    inv_p = 1.0 / p_arr
    inv_sd = float(np.std(inv_p, ddof=1))
    d["inv_P13"] = (inv_p - float(np.mean(inv_p))) / (inv_sd if inv_sd > 1e-12 else 1.0)

    for c_pred in ["Delta_Et_P_1_3m", "Delta_Ec_P_1_3m", "Delta_GPP_P_1_3m", "Et_P_phys_1_3m"]:
        if c_pred in d.columns:
            d[f"{c_pred}_w"] = winsorize_1_99(d[c_pred])

    mo_cols = []
    t_mo = pd.to_numeric(d["t_end_month"], errors="coerce").fillna(1).astype(int)
    for m in range(2, 13):
        mc = f"tmo_fe_{m:02d}"
        d[mc] = (t_mo == m).astype(float)
        mo_cols.append(mc)

    return d, sp_cols, mo_cols


def run_part1_seasonal_fe(eva: pd.DataFrame, evb: pd.DataFrame, evw: Optional[pd.DataFrame], logger: logging.Logger) -> None:
    logger.info("Running Part 2.1: Fortress Seasonal & Radiative De-Confounding (S0 vs S1 vs S2) ...")
    evb_ng = evb[evb["touches_grace_gap"] == 0].copy() if "touches_grace_gap" in evb.columns else evb.copy()

    observables: List[Tuple[str, pd.DataFrame, str, str]] = [
        ("Caravan_Qobs", eva, "Deficit_blue_Q_obs_mm_6m", "Q_obs_mm_pre_tend_det"),
        ("Caravan_Qbase_Eck80", eva, "Def6_Q_base_eck80", "zpre_Q_base_eck80"),
        ("GRACE_CSR_TWSA", evb_ng, "Deficit_blue_csr_twsa_cm_6m", "csr_twsa_cm_pre_tend_det"),
        ("GRACE_JPL_TWSA", evb_ng, "Deficit_blue_jpl_twsa_cm_6m", "jpl_twsa_cm_pre_tend_det"),
    ]
    if evw is not None and len(evw) >= 40:
        observables.append(("USGS_Borehole_Wells", evw, "Deficit_well_6m", "z_well_pre_tend"))

    predictors = [
        ("GLEAM_Delta_Et_P", "Delta_Et_P_1_3m_w"),
        ("PMLv2_Delta_Ec_P", "Delta_Ec_P_1_3m_w"),
        ("GOSIF_Delta_GPP_P", "Delta_GPP_P_1_3m_w"),
    ]

    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Competition_AI_ge_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
    ]

    ai_bins_7 = [
        ("Bin1_0.20_0.45_Arid", 0.20, 0.45),
        ("Bin2_0.45_0.65_Semiarid", 0.45, 0.65),
        ("Bin3_0.65_0.85_DrySubhumid", 0.65, 0.85),
        ("Bin4_0.85_1.05_MoistSubhumid", 0.85, 1.05),
        ("Bin5_1.05_1.30_LowHumid", 1.05, 1.30),
        ("Bin6_1.30_1.65_MidHumid", 1.30, 1.65),
        ("Bin7_ge_1.65_WetHumid", 1.65, 99.0),
    ]

    strata_rows = []
    bin7_rows = []

    for obs_nm, df_obs, y_col, init_col in observables:
        base_ctrls = [init_col, "P_post_1_6m", "VPD_post_1_3m", "spei_min", "drought_duration_mo"]
        for st_nm, st_fn in strata_defs:
            sub_s = df_obs[st_fn(df_obs)].copy()
            d_sp, sp_cols, mo_cols = add_h2_spline_and_month_dummies(sub_s)
            if not sp_cols:
                continue

            specs = [
                ("S0_Locked_BasinFE", "basin_id", sp_cols + ["inv_P13"] + base_ctrls),
                ("S1_BasinFE_TermMonthFE_PETanom", "basin_id", sp_cols + ["inv_P13"] + base_ctrls + ["PET_anom_1_3m"] + mo_cols),
                ("S2_Saturated_Basin_x_Season_FE_PETanom", "basin_season_fe", sp_cols + ["inv_P13"] + base_ctrls + ["PET_anom_1_3m"]),
            ]
            for pred_nm, pred_col in predictors:
                if pred_col not in d_sp.columns:
                    continue
                for sp_tag, fe_c, x_nuis in specs:
                    res = fe_ols_cluster(d_sp, y_col, [pred_col] + x_nuis, cluster_col="cluster_5deg", fe_col=fe_c, min_obs=25)
                    if res and pred_col in res["coefs"]:
                        cf = res["coefs"][pred_col]
                        strata_rows.append(
                            {
                                "blue_observable": obs_nm,
                                "stratum": st_nm,
                                "focal_predictor": pred_nm,
                                "fe_specification": sp_tag,
                                "n_events": res["n_obs"],
                                "n_fe_groups": res["n_fe_groups"],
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

        # 7-bin continuous AI phase-transition curve under S0, S1, and S2!
        nat_all = df_obs[(df_obs["basin_class"] == "Reference_Natural") & (df_obs["ai_oudin"] >= 0.20)].copy()
        for b_lbl, ai_lo, ai_hi in ai_bins_7:
            sub_b = nat_all[(nat_all["ai_oudin"] >= ai_lo) & (nat_all["ai_oudin"] < ai_hi)].copy()
            d_b, sp_cols, mo_cols = add_h2_spline_and_month_dummies(sub_b)
            if not sp_cols:
                continue
            ai_med = float(d_b["ai_oudin"].median())
            for pred_nm, pred_col in predictors:
                if pred_col not in d_b.columns:
                    continue
                for sp_tag, fe_c, x_nuis in [
                    ("S0_Locked_BasinFE", "basin_id", sp_cols + ["inv_P13"] + base_ctrls),
                    ("S1_BasinFE_TermMonthFE_PETanom", "basin_id", sp_cols + ["inv_P13"] + base_ctrls + ["PET_anom_1_3m"] + mo_cols),
                    ("S2_Saturated_Basin_x_Season_FE_PETanom", "basin_season_fe", sp_cols + ["inv_P13"] + base_ctrls + ["PET_anom_1_3m"]),
                ]:
                    res = fe_ols_cluster(d_b, y_col, [pred_col] + x_nuis, cluster_col="cluster_5deg", fe_col=fe_c, min_obs=20, min_clusters=4)
                    if res and pred_col in res["coefs"]:
                        cf = res["coefs"][pred_col]
                        bin7_rows.append(
                            {
                                "blue_observable": obs_nm,
                                "ai_bin": b_lbl,
                                "ai_median": ai_med,
                                "focal_predictor": pred_nm,
                                "fe_specification": sp_tag,
                                "n_events": res["n_obs"],
                                "n_fe_groups": res["n_fe_groups"],
                                "n_clusters_5deg": res["n_clusters_5deg"],
                                "beta_std": cf["beta_std"],
                                "se_std_cl5": cf["se_std_cl5"],
                                "t_cl5": cf["t_cl5"],
                                "p_cl5": cf["p_cl5"],
                            }
                        )

    pd.DataFrame(strata_rows).to_csv(OUT_PHASE5 / "mod2_seasonal_fe_deconfounding_strata.csv", index=False)
    pd.DataFrame(bin7_rows).to_csv(OUT_PHASE5 / "mod2_seasonal_fe_7bin_phase_curves.csv", index=False)
    logger.info("Saved Part 2.1 seasonal-FE tables (%d strata rows, %d 7-bin rows).", len(strata_rows), len(bin7_rows))


# =============================================================================
# PART 2.2: PHYSICAL MILLIMETRE FLUX ELASTICITY (mm / mm)
# =============================================================================
def run_part2_physical_mm_elasticity(eva: pd.DataFrame, logger: logging.Logger) -> None:
    logger.info("Running Part 2.2: Physical Millimetre Flux Interception Elasticity (mm / mm) ...")
    nat = eva[
        (eva["basin_class"] == "Reference_Natural")
        & (eva["ai_oudin"] >= 0.20)
        & np.isfinite(eva["P_post_1_3m"])
        & np.isfinite(eva["P_post_4_6m"])
        & np.isfinite(eva["PET_post_1_3m"])
    ].copy()

    mm_rows = []
    strata_mm: List[Tuple[str, pd.Series]] = [
        ("RefNat_All_AI_ge_0.2", nat["ai_oudin"] >= 0.20),
        ("RefNat_Competition_AI_ge_0.65", nat["ai_oudin"] >= 0.65),
        ("RefNat_Arid_Semiarid_0.2_0.65", (nat["ai_oudin"] >= 0.20) & (nat["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", (nat["ai_oudin"] >= 0.65) & (nat["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", nat["ai_oudin"] >= 1.00),
    ]

    for st_nm, m_st in strata_mm:
        d = nat[m_st].copy()
        if len(d) < 50:
            continue
        p13 = d["P_post_1_3m"].to_numpy(dtype=np.float64)
        p46 = d["P_post_4_6m"].to_numpy(dtype=np.float64)
        dp13 = d["Delta_P_1_3m_mm"].to_numpy(dtype=np.float64)
        dp46 = d["Delta_P_4_6m_mm"].to_numpy(dtype=np.float64)
        sp13 = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p13}))[:, 1:]
        sp46 = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p46}))[:, 1:]
        dsp13 = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": dp13}))[:, 1:]
        dsp46 = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": dp46}))[:, 1:]
        sp_cols, dsp_cols = [], []
        for j in range(sp13.shape[1]):
            c1, c2 = f"ns_p13_mm_{j+1}", f"ns_p46_mm_{j+1}"
            dc1, dc2 = f"ns_dp13_mm_{j+1}", f"ns_dp46_mm_{j+1}"
            d[c1], d[c2] = sp13[:, j], sp46[:, j]
            d[dc1], d[dc2] = dsp13[:, j], dsp46[:, j]
            sp_cols.extend([c1, c2])
            dsp_cols.extend([dc1, dc2])

        t_mo = pd.to_numeric(d["t_end_month"], errors="coerce").fillna(1).astype(int)
        mo_cols = []
        for m in range(2, 13):
            mc = f"tmo_{m:02d}"
            d[mc] = (t_mo == m).astype(float)
            mo_cols.append(mc)

        for et_nm, et_col, is_anom_spec in [
            ("GLEAM_Deseas_Delta_Et_1_3m_mm_WaterBalAnom", "Delta_Et_mm_1_3m", True),
            ("PMLv2_Deseas_Delta_Ec_1_3m_mm_WaterBalAnom", "Delta_Ec_mm_1_3m", True),
            ("GLEAM_Deseas_Delta_Et_1_3m_mm_RawPctrl", "Delta_Et_mm_1_3m", False),
            ("PMLv2_Deseas_Delta_Ec_1_3m_mm_RawPctrl", "Delta_Ec_mm_1_3m", False),
            ("GLEAM_Raw_Et_1_3m_mm_RawPctrl", "Et_post_1_3m", False),
            ("PMLv2_Raw_Ec_1_3m_mm_RawPctrl", "Ec_pml_post_1_3m", False),
        ]:
            if et_col not in d.columns:
                continue
            d[f"{et_col}_w"] = winsorize_1_99(d[et_col])
            for dep_nm, dep_col, init_raw_c, init_anom_c, clim_c in [
                ("Deficit_Qobs_1_6m_mm", "Deficit_Qobs_1_6m_mm", "Q_init_mm", "Delta_Q_init_mm", "Qclim_1_6m_mm"),
                ("Deficit_Qbase_1_6m_mm", "Deficit_Qbase_1_6m_mm", "Qbase_init_mm", "Delta_Qbase_init_mm", "Qbase_clim_1_6m_mm"),
                ("Shortfall_Qobs_1_6m_mm", "Shortfall_Qobs_1_6m_mm", "Q_init_mm", "Delta_Q_init_mm", "Qclim_1_6m_mm"),
                ("Shortfall_Qbase_1_6m_mm", "Shortfall_Qbase_1_6m_mm", "Qbase_init_mm", "Delta_Qbase_init_mm", "Qbase_clim_1_6m_mm"),
            ]:
                d[f"{dep_col}_w"] = winsorize_1_99(d[dep_col])
                if is_anom_spec:
                    d[f"{init_anom_c}_w"] = winsorize_1_99(d[init_anom_c])
                    d[f"{clim_c}_w"] = winsorize_1_99(d[clim_c])
                    x_base = [f"{et_col}_w", f"{init_anom_c}_w", f"{clim_c}_w", "PET_anom_1_3m", "VPD_post_1_3m", "spei_min", "drought_duration_mo"] + dsp_cols
                else:
                    d[f"{init_raw_c}_w"] = winsorize_1_99(d[init_raw_c])
                    x_base = [f"{et_col}_w", f"{init_raw_c}_w", "PET_post_1_3m", "VPD_post_1_3m", "spei_min", "drought_duration_mo"] + sp_cols

                for fe_tag, fe_c, extra_m in [
                    ("Saturated_Basin_x_Season_FE", "basin_season_fe", []),
                    ("Basin_FE_plus_TermMonth_FE", "basin_id", mo_cols),
                    ("Basin_FE", "basin_id", []),
                ]:
                    res = fe_ols_cluster(d, f"{dep_col}_w", x_base + extra_m, cluster_col="cluster_5deg", fe_col=fe_c, min_obs=30)
                    if res and f"{et_col}_w" in res["coefs"]:
                        cf = res["coefs"][f"{et_col}_w"]
                        mm_rows.append(
                            {
                                "stratum": st_nm,
                                "fe_specification": fe_tag,
                                "transpiration_flux_mm": et_nm,
                                "outcome_deficit_mm": dep_nm,
                                "n_events": res["n_obs"],
                                "n_fe_groups": res["n_fe_groups"],
                                "n_clusters_5deg": res["n_clusters_5deg"],
                                "elasticity_mm_per_mm": cf["beta"],
                                "se_mm_per_mm_cl5": cf["se_cl5"],
                                "beta_std": cf["beta_std"],
                                "t_cl5": cf["t_cl5"],
                                "p_cl5": cf["p_cl5"],
                                "r2_within": res["r2_within"],
                            }
                        )

    pd.DataFrame(mm_rows).to_csv(OUT_PHASE5 / "mod2_physical_mm_per_mm_elasticity.csv", index=False)
    logger.info("Saved Part 2.2 physical mm/mm elasticity table (%d rows).", len(mm_rows))


# =============================================================================
# PART 2.3: GLOBAL TRIPARTITE COUNTERFACTUAL ATTRIBUTION LAW
# =============================================================================
def run_part3_tripartite_attribution(eva: pd.DataFrame, evb: pd.DataFrame, logger: logging.Logger) -> None:
    """
    Decomposes observed post-drought lag `Delta_T_BG` and 6-month deficit `D_blue_6m` across all
    drought episodes (`Reference_Natural` and `Regulated` basins, `AI >= 0.20`) into three strictly
    additive physical contributions (`Passive + Biotic + Anthropogenic == Total == 100.0%`):

      1. Anthropogenic Impoundment & Consumptive Overdraft (`Anthro`):
         - Strictly `0.0` in `Reference_Natural` basins.
         - In non-natural / `Regulated` basins (`DOR >= 10%` or `IRE >= 5%`), estimated per aridity
           stratum via controlled spatial-FE regression (`5x5 deg` FE + `ai_oudin`, `spei_min`,
           `drought_duration_mo`, `P_post_1_6m`, `VPD_post_1_3m`, `slope_deg`, `kar_pct`, `log10(area)`),
           augmented in post-2012 regulated basins by the empirical multi-decadal consumptive greening
           shift above matched natural basins.
      2. Active Biotic Transpiration Interception (`Biotic`):
         - Estimated within each aridity stratum (`Arid/Semiarid 0.20-0.65`, `Subhumid 0.65-1.00`,
           `Humid >= 1.00`) from the locked nonlinear-P-purged fixed-effect slope `beta_H2` multiplied
           by active early-rewetting canopy partitioning above each basin's low-demand (25th-percentile)
           non-competing baseline `W_active = max(0, Delta(Et/P)_{1-3m} - P25_basin_or_stratum)`.
      3. Passive Hydrogeological Storage Geometry (`Passive`):
         - The counterfactual intrinsic vadose-to-aquifer filling lag/deficit when both human
           regulation (`Anthro = 0`) and active biotic excess interception (`Biotic = 0`) are turned off:
           `Y_passive = Y_obs - Y_biotic - Y_anthro`.
    """
    logger.info("Running Part 2.3: Global Tripartite Counterfactual Attribution Law ...")
    evb_ng = evb[evb["touches_grace_gap"] == 0].copy() if "touches_grace_gap" in evb.columns else evb.copy()

    configs = [
        ("Caravan_Qobs", "Delta_T_BG_mo", eva, "Delta_T_BG_Q_obs_mm_gpp_all_00", "Q_obs_mm_pre_tend_det"),
        ("Caravan_Qobs", "Deficit_blue_6m_SDmo", eva, "Deficit_blue_Q_obs_mm_6m", "Q_obs_mm_pre_tend_det"),
        ("Caravan_Qbase_Eck80", "Delta_T_BG_mo", eva.assign(dT_qb=eva["T_Q_base_eck80_all_00"] - eva["T_gpp_all_00"]), "dT_qb", "zpre_Q_base_eck80"),
        ("Caravan_Qbase_Eck80", "Deficit_blue_6m_SDmo", eva, "Def6_Q_base_eck80", "zpre_Q_base_eck80"),
        ("GRACE_CSR_TWSA", "Delta_T_BG_mo", evb_ng, "Delta_T_BG_csr_twsa_cm_gpp_all_00", "csr_twsa_cm_pre_tend_det"),
        ("GRACE_CSR_TWSA", "Deficit_blue_6m_SDmo", evb_ng, "Deficit_blue_csr_twsa_cm_6m", "csr_twsa_cm_pre_tend_det"),
        ("GRACE_JPL_TWSA", "Delta_T_BG_mo", evb_ng, "Delta_T_BG_jpl_twsa_cm_gpp_all_00", "jpl_twsa_cm_pre_tend_det"),
        ("GRACE_JPL_TWSA", "Deficit_blue_6m_SDmo", evb_ng, "Deficit_blue_jpl_twsa_cm_6m", "jpl_twsa_cm_pre_tend_det"),
    ]

    aridity_bands = [
        ("Arid_Semiarid_0.2_0.65", 0.20, 0.65),
        ("Subhumid_0.65_1.0", 0.65, 1.00),
        ("Humid_ge_1.0", 1.00, 99.0),
    ]

    trip_rows = []

    for obs_nm, met_type, df_src, y_col, init_col in configs:
        d_all = df_src[
            (df_src["basin_class"].isin(["Reference_Natural", "Regulated"]))
            & (pd.to_numeric(df_src["ai_oudin"], errors="coerce") >= 0.20)
            & np.isfinite(pd.to_numeric(df_src[y_col], errors="coerce"))
        ].copy()
        d_all["log10_area"] = np.log10(np.maximum(pd.to_numeric(d_all["area_km2"], errors="coerce").fillna(100.0), 1.0))
        d_all["is_reg"] = (d_all["basin_class"] == "Regulated").astype(float)
        d_all["is_post2012_reg"] = ((d_all["basin_class"] == "Regulated") & (pd.to_numeric(d_all["t_end_year"], errors="coerce") >= 2013)).astype(float)
        d_all["Delta_Et_P_w"] = winsorize_1_99(d_all["Delta_Et_P_1_3m"])
        d_all["Et_P_phys_w"] = winsorize_1_99(d_all["Et_P_phys_1_3m"])

        # Evaluate TWO transparent counterfactual biotic baselines side-by-side:
        #   1) Primary_Dormant_p10_Physical (Jensen-bias-free physical low-canopy-activity p10 baseline):
        #        W_phys_active = max(0, (Et/P)_{i,e,1-3m} - (Et/P)_{i,p10})
        #      Also records untruncated linear mean check ((Et/P)_{i,e,1-3m} - (Et/P)_{i,p10}) to prove zero Jensen inflation!
        #   2) LowerBound_SuperClimatological_Anomaly (conservative excess-anomaly lower bound):
        #        W_anom_excess = max(0, Delta(Et/P)_{i,e,1-3m})
        for cf_mode in ["Primary_Dormant_p10_Physical", "LowerBound_SuperClimatological_Anomaly"]:
            d_all["comp_biotic"] = 0.0
            d_all["comp_biotic_unclamped_check"] = 0.0
            d_all["comp_anthro"] = 0.0

            for band_nm, a_lo, a_hi in aridity_bands:
                m_band = (d_all["ai_oudin"] >= a_lo) & (d_all["ai_oudin"] < a_hi)
                sub_band = d_all[m_band].copy()
                if len(sub_band) < 40:
                    continue

                # 1) Estimate season- & PET-purged S1 H2 biotic slope on Reference_Natural within aridity band
                #    By exact within-basin-and-calendar-month partial differentiation:
                #      dY / d[(Et/P)_{i,e,1-3m}] |_{i, m(e)} === dY / d[Delta(Et/P)_{i,e,1-3m}] |_{i, m(e)} = beta_S1
                nat_b = sub_band[sub_band["basin_class"] == "Reference_Natural"].copy()
                d_sp, sp_cols, mo_cols = add_h2_spline_and_month_dummies(nat_b)
                beta_bio = 0.0
                if sp_cols:
                    x_s1 = ["Delta_Et_P_1_3m_w"] + sp_cols + ["inv_P13", init_col, "P_post_1_6m", "VPD_post_1_3m", "PET_anom_1_3m", "spei_min", "drought_duration_mo"] + mo_cols
                    res_h2 = fe_ols_cluster(
                        d_sp,
                        y_col,
                        x_s1,
                        cluster_col="cluster_5deg",
                        fe_col="basin_id",
                        min_obs=25,
                        min_clusters=4,
                    )
                    if res_h2 and "Delta_Et_P_1_3m_w" in res_h2["coefs"]:
                        b_raw = float(res_h2["coefs"]["Delta_Et_P_1_3m_w"]["beta"])
                        p_raw = float(res_h2["coefs"]["Delta_Et_P_1_3m_w"]["p_cl5"])
                        # In moisture-limited drylands where active competition is null/negative (beta <= 0), active biotic interception tax is 0
                        beta_bio = max(0.0, b_raw) if np.isfinite(b_raw) else 0.0

                p_ok = pd.to_numeric(sub_band["P_post_1_3m"], errors="coerce").to_numpy(dtype=np.float64) >= 15.0
                if cf_mode == "Primary_Dormant_p10_Physical":
                    w_phys = sub_band["Et_P_phys_w"].to_numpy(dtype=np.float64)
                    w_p10 = pd.to_numeric(sub_band["Et_P_p10_basin"], errors="coerce").to_numpy(dtype=np.float64)
                    fin_w = np.isfinite(w_phys) & np.isfinite(w_p10) & p_ok
                    diff_raw = np.where(fin_w, w_phys - w_p10, 0.0)
                    w_active = np.where(fin_w, np.maximum(0.0, w_phys - w_p10), 0.0)
                else:
                    w_anom = sub_band["Delta_Et_P_w"].to_numpy(dtype=np.float64)
                    fin_w = np.isfinite(w_anom) & p_ok
                    diff_raw = np.where(fin_w, w_anom, 0.0)
                    w_active = np.where(fin_w, np.maximum(0.0, w_anom), 0.0)

                d_all.loc[m_band, "comp_biotic"] = beta_bio * w_active
                d_all.loc[m_band, "comp_biotic_unclamped_check"] = beta_bio * diff_raw

                # 2) Estimate Anthropogenic net excess in Regulated vs matched Natural basins within band
                reg_ctrls = ["is_reg", "is_post2012_reg", "ai_oudin", "spei_min", "drought_duration_mo", "P_post_1_6m", "VPD_post_1_3m", "slope_deg", "kar_pct", "log10_area"]
                res_reg = fe_ols_cluster(sub_band, y_col, reg_ctrls, cluster_col="cluster_5deg", fe_col="cluster_5deg", min_obs=40, min_clusters=4)
                if res_reg and "is_reg" in res_reg["coefs"]:
                    b_reg = float(res_reg["coefs"]["is_reg"]["beta"])
                    b_p12 = float(res_reg["coefs"].get("is_post2012_reg", {}).get("beta", 0.0))
                    d_all.loc[m_band, "comp_anthro"] = sub_band["is_reg"] * b_reg + sub_band["is_post2012_reg"] * b_p12

            d_all["comp_passive"] = d_all[y_col].to_numpy(dtype=np.float64) - d_all["comp_biotic"].to_numpy(dtype=np.float64) - d_all["comp_anthro"].to_numpy(dtype=np.float64)

            # Summarize across strata (Natural, Regulated, Aridity Bands, and Global Pooled)
            slice_defs: List[Tuple[str, pd.Series]] = [
                ("Global_All_Evaluated_Events", pd.Series(True, index=d_all.index)),
                ("Natural_Reference_All", d_all["basin_class"] == "Reference_Natural"),
                ("Regulated_All", d_all["basin_class"] == "Regulated"),
                ("Natural_Arid_Semiarid_0.2_0.65", (d_all["basin_class"] == "Reference_Natural") & (d_all["ai_oudin"] < 0.65)),
                ("Natural_Subhumid_0.65_1.0", (d_all["basin_class"] == "Reference_Natural") & (d_all["ai_oudin"] >= 0.65) & (d_all["ai_oudin"] < 1.00)),
                ("Natural_Humid_ge_1.0", (d_all["basin_class"] == "Reference_Natural") & (d_all["ai_oudin"] >= 1.00)),
                ("Regulated_Arid_Semiarid_0.2_0.65", (d_all["basin_class"] == "Regulated") & (d_all["ai_oudin"] < 0.65)),
                ("Regulated_Subhumid_Humid_ge_0.65", (d_all["basin_class"] == "Regulated") & (d_all["ai_oudin"] >= 0.65)),
            ]

            for sl_nm, sl_m in slice_defs:
                sub_sl = d_all[sl_m].copy()
                if len(sub_sl) < 25:
                    continue
                cl_v = sub_sl["cluster_5deg"].to_numpy(dtype=str)
                tot_m, tot_se, _ = cluster_mean_se(sub_sl[y_col].to_numpy(dtype=np.float64), cl_v)
                pas_m, pas_se, _ = cluster_mean_se(sub_sl["comp_passive"].to_numpy(dtype=np.float64), cl_v)
                bio_m, bio_se, bio_p = cluster_mean_se(sub_sl["comp_biotic"].to_numpy(dtype=np.float64), cl_v)
                bio_unc_m, _, _ = cluster_mean_se(sub_sl["comp_biotic_unclamped_check"].to_numpy(dtype=np.float64), cl_v)
                ant_m, ant_se, ant_p = cluster_mean_se(sub_sl["comp_anthro"].to_numpy(dtype=np.float64), cl_v)
                if not np.isfinite(tot_m) or abs(tot_m) < 1e-9:
                    continue

                trip_rows.append(
                    {
                        "counterfactual_baseline": cf_mode,
                        "blue_observable": obs_nm,
                        "outcome_metric": met_type,
                        "stratum": sl_nm,
                        "n_events": len(sub_sl),
                        "n_basins": int(sub_sl["basin_id"].nunique()),
                        "n_clusters_5deg": int(sub_sl["cluster_5deg"].nunique()),
                        "total_mean": tot_m,
                        "total_se_cl5": tot_se,
                        "passive_hydrogeo_mean": pas_m,
                        "passive_hydrogeo_se_cl5": pas_se,
                        "passive_share_pct": (pas_m / tot_m) * 100.0,
                        "active_biotic_mean": bio_m,
                        "active_biotic_se_cl5": bio_se,
                        "active_biotic_p_cl5": bio_p,
                        "active_biotic_share_pct": (bio_m / tot_m) * 100.0,
                        "active_biotic_unclamped_share_pct": (bio_unc_m / tot_m) * 100.0 if np.isfinite(bio_unc_m) else np.nan,
                        "anthropogenic_mean": ant_m,
                        "anthropogenic_se_cl5": ant_se,
                        "anthropogenic_p_cl5": ant_p,
                        "anthropogenic_share_pct": (ant_m / tot_m) * 100.0,
                        "sum_shares_check_pct": ((pas_m + bio_m + ant_m) / tot_m) * 100.0,
                    }
                )

    pd.DataFrame(trip_rows).to_csv(OUT_PHASE5 / "mod2_tripartite_attribution_ledger.csv", index=False)
    logger.info("Saved Part 2.3 Tripartite Attribution Ledger (%d rows).", len(trip_rows))


def main() -> None:
    logger = setup_logger()
    eva, evb, evw = prepare_enriched_panels(logger)
    run_part1_seasonal_fe(eva, evb, evw, logger)
    run_part2_physical_mm_elasticity(eva, logger)
    run_part3_tripartite_attribution(eva, evb, logger)
    logger.info("Module 2 completed successfully!")


if __name__ == "__main__":
    main()
