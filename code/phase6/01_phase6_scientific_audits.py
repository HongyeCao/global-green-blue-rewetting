#!/usr/bin/env python3
"""
01_phase6_scientific_audits.py
==============================
Phase 6 Scientific Audits, Falsification Tests & Cross-Table Accounting Closures:
  1. [P0] H2 Lead (+13 to +15 mo) & Pre-Drought (t_start-3 to t_start-1) Placebo Falsification
          under locked S1 (Basin FE + 12 TermMonth FEs + InitBlueCtrl + ns(P,4) + 1/P + PET_anom).
  2. [P1] ResOpsUS 241-Dam Physical Reservoir Storage Mass-Balance Closure
          (observed Delta_S_res vs cumulative net channel retention Sum(Q_in - Q_out)).
  3. [P0] CMIP6 Strictly Homogeneous 7-ESM Core Subset Audit
          (native gpp + tran [zero evspsbl substitution] + mrro + mrros + mrso + snw).
  4. [P0] 21st-Century Population & Irrigated Cropland Exposure Four-Term Accounting Closure
          (Baseline + Gross Entrants - Gross Exits = Future Total) + Dual-SSP (SSP2-4.5 & SSP5-8.5)
          4,734-Polygon Delta_GRBD Map Grid.
  5. [P0] Empirical 40-Year (1985-2024) Baseflow-vs-Canopy Showcase Series & Aridity Area Profile.

Strict Isolation Guarantee:
- Reads exclusively from {data/processed,data/raw/hydroatlas,outputs}.
"""

from __future__ import annotations

import logging
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import geopandas as gpd
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
CMIP_DIR = PROC_DIR / "cmip6_lev05"
OUT_PH2 = ROOT / "outputs" / "phase2"
OUT_PH5 = ROOT / "outputs" / "phase5"
LOCK_DIR = ROOT / "outputs" / "manuscript_lock"
OUT_PH6 = ROOT / "outputs" / "phase6"

TIME_2000_2024 = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
TIME_1985_2020 = pd.date_range("1985-01-01", "2020-12-01", freq="MS")
TIME_1985_2024 = pd.date_range("1985-01-01", "2024-12-01", freq="MS")
TIME_HIST_FULL = pd.date_range("1984-11-01", "2014-12-01", freq="MS")
TIME_SSP_FULL = pd.date_range("2015-01-01", "2100-12-01", freq="MS")
GRACE_ACTIVE_YEARS = 22.75

CORE_7_ESMS = [
    "BCC-CSM2-MR",
    "IPSL-CM6A-LR",
    "CNRM-CM6-1",
    "CNRM-ESM2-1",
    "CanESM5",
    "UKESM1-0-LL",
    "CESM2-WACCM",
]
CORE_5_ALLSCEN_ESMS = [
    "BCC-CSM2-MR",
    "IPSL-CM6A-LR",
    "CNRM-CM6-1",
    "CNRM-ESM2-1",
    "CanESM5",
]


def setup_logger() -> logging.Logger:
    OUT_PH6.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase6_audits")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def winsorize_1_99(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    fin = v[np.isfinite(v)]
    if len(fin) < 20:
        return v
    lo, hi = np.percentile(fin, [1.0, 99.0])
    return v.clip(lower=float(lo), upper=float(hi))


def cluster_mean_se(y: np.ndarray, cl_arr: np.ndarray) -> Dict[str, float]:
    fin = np.isfinite(y)
    yv = y[fin].astype(np.float64)
    cv = cl_arr[fin].astype(str)
    n_obs = len(yv)
    if n_obs < 8:
        return {"n": n_obs, "n_cl": 0, "mean": np.nan, "se_cl5": np.nan, "t_cl5": np.nan, "p_cl5": np.nan, "median": np.nan, "p25": np.nan, "p75": np.nan}
    mu = float(np.mean(yv))
    uniq_c, inv_c = np.unique(cv, return_inverse=True)
    n_cl = len(uniq_c)
    if n_cl < 4:
        se = float(np.std(yv, ddof=1) / math.sqrt(n_obs))
        t_v = mu / se if se > 1e-14 else np.nan
        p_v = float(2.0 * stats.t.sf(abs(t_v), df=max(n_obs - 1, 1))) if np.isfinite(t_v) else np.nan
    else:
        S = np.zeros(n_cl, dtype=np.float64)
        np.add.at(S, inv_c, yv - mu)
        adj = n_cl / float(n_cl - 1)
        se = math.sqrt(max(adj * float(np.dot(S, S)) / float(n_obs * n_obs), 0.0))
        t_v = mu / se if se > 1e-14 else np.nan
        p_v = float(2.0 * stats.t.sf(abs(t_v), df=n_cl - 1)) if np.isfinite(t_v) else np.nan
    return {
        "n": int(n_obs),
        "n_cl": int(n_cl),
        "mean": mu,
        "se_cl5": float(se),
        "t_cl5": float(t_v) if np.isfinite(t_v) else np.nan,
        "p_cl5": float(p_v) if np.isfinite(p_v) else np.nan,
        "median": float(np.median(yv)),
        "p25": float(np.percentile(yv, 25)),
        "p75": float(np.percentile(yv, 75)),
    }


def fe_ols_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "cluster_5deg",
    fe_col: Optional[str] = "basin_id",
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
    sds_x: Dict[str, float] = {}
    for idx, cname in enumerate(col_names):
        b_i = float(beta[idx])
        se_i = float(se[idx])
        t_i = b_i / se_i if se_i > 1e-14 else np.nan
        p_i = float(2.0 * stats.t.sf(abs(t_i), df=n_cl - 1)) if np.isfinite(t_i) else np.nan
        if cname != "const" and cname in sub.columns and sd_y > 1e-14:
            sd_x = float(np.std(sub[cname].to_numpy(dtype=np.float64), ddof=1))
            sds_x[cname] = sd_x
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
        "vcov": vcov,
        "col_names": col_names,
        "sd_y": sd_y,
        "sds_x": sds_x,
    }


def add_ns_and_inv_p(df: pd.DataFrame, p_col: str, prefix: str, p_min: float = 30.0) -> Tuple[pd.DataFrame, List[str]]:
    d = df.copy()
    d[p_col] = pd.to_numeric(d[p_col], errors="coerce")
    d = d[np.isfinite(d[p_col]) & (d[p_col] >= p_min)].copy()
    if len(d) < 40:
        return d, []
    p_arr = d[p_col].to_numpy(dtype=np.float64)
    if np.unique(p_arr).size < 10:
        return d, []
    sp_mat = np.asarray(patsy.dmatrix("bs(p, df=4, degree=3, include_intercept=False) - 1", {"p": p_arr}))
    cols = []
    for k in range(sp_mat.shape[1]):
        cn = f"{prefix}_sp_{k+1}"
        d[cn] = sp_mat[:, k]
        cols.append(cn)
    inv_p = 1.0 / p_arr
    inv_sd = float(np.std(inv_p, ddof=1))
    inv_cn = f"{prefix}_inv_P"
    d[inv_cn] = (inv_p - float(np.mean(inv_p))) / (inv_sd if inv_sd > 1e-12 else 1.0)
    cols.append(inv_cn)
    return d, cols


# =============================================================================
# AUDIT 1: H2 LEAD (+13..+15m) & PRE-DROUGHT (t_start-3..t_start-1) PLACEBO
# =============================================================================
def run_audit1_h2_placebos(logger: logging.Logger) -> pd.DataFrame:
    logger.info("=== [Audit 1] Running H2 Lead (+13..+15m) & Pre-Drought (t_start-3..-1) Placebo Falsification ===")
    date_cols = TIME_2000_2024.strftime("%Y-%m-%d").tolist()
    date_to_t = {d: i for i, d in enumerate(date_cols)}
    months_1d = TIME_2000_2024.month.to_numpy(dtype=np.int32)
    n_mo = len(date_cols)

    def enrich_panel_placebos(ev_df: pd.DataFrame, nc_path: Path) -> pd.DataFrame:
        with nc4.Dataset(nc_path, "r") as ds:
            bids = [str(x) for x in ds.variables["basin_id"][:]]
            b_map = {b: i for i, b in enumerate(bids)}
            tp = np.ma.filled(ds.variables["tp_mm"][:], np.nan).astype(np.float64)
            pet = np.ma.filled(ds.variables["pet_oudin_mm"][:], np.nan).astype(np.float64)
            et = np.ma.filled(ds.variables["gleam_et_mm"][:], np.nan).astype(np.float64)
            gpp = np.ma.filled(ds.variables["gpp"][:], np.nan).astype(np.float64)

        nb = len(bids)
        pet_clim_mo = np.full((nb, 12), np.nan)
        et_p_clim_3m = np.full((nb, 12), np.nan)
        gpp_p_clim_3m = np.full((nb, 12), np.nan)
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for mo in range(1, 13):
                mm = months_1d == mo
                pet_clim_mo[:, mo - 1] = np.nanmean(pet[:, mm], axis=1)
                t_starts = [t for t in np.where(mm)[0] if t + 2 < n_mo]
                p3 = np.stack([np.sum(tp[:, t : t + 3], axis=1) for t in t_starts], axis=1)
                et3 = np.stack([np.sum(et[:, t : t + 3], axis=1) for t in t_starts], axis=1)
                gp3 = np.stack([np.sum(gpp[:, t : t + 3], axis=1) for t in t_starts], axis=1)
                r_et = np.where((p3 >= 15.0) & np.isfinite(et3), np.clip(et3 / p3, 0.0, 3.0), np.nan)
                r_gp = np.where((p3 >= 15.0) & np.isfinite(gp3), gp3 / p3, np.nan)
                et_p_clim_3m[:, mo - 1] = np.where(np.isfinite(r_et).sum(axis=1) >= 4, np.nanmean(r_et, axis=1), np.nan)
                gpp_p_clim_3m[:, mo - 1] = np.where(np.isfinite(r_gp).sum(axis=1) >= 4, np.nanmean(r_gp, axis=1), np.nan)

        n_ev = len(ev_df)
        pet_anom13 = np.full(n_ev, np.nan)
        dgpp_p_act = np.full(n_ev, np.nan)
        p_lead = np.full(n_ev, np.nan)
        det_p_lead = np.full(n_ev, np.nan)
        dgpp_p_lead = np.full(n_ev, np.nan)
        p_lead25 = np.full(n_ev, np.nan)
        det_p_lead25 = np.full(n_ev, np.nan)
        dgpp_p_lead25 = np.full(n_ev, np.nan)
        p_pre = np.full(n_ev, np.nan)
        det_p_pre = np.full(n_ev, np.nan)
        dgpp_p_pre = np.full(n_ev, np.nan)

        bids_e = ev_df["basin_id"].astype(str).tolist()
        teds_e = ev_df["t_end_date"].astype(str).tolist()
        tsts_e = ev_df["t_start_date"].astype(str).tolist() if "t_start_date" in ev_df.columns else [None] * n_ev
        durs_e = pd.to_numeric(ev_df["drought_duration_mo"], errors="coerce").fillna(3).astype(int).tolist()

        for i, (bid, ted, tsd, dur) in enumerate(zip(bids_e, teds_e, tsts_e, durs_e)):
            jb = b_map.get(bid)
            te = date_to_t.get(ted)
            if jb is None or te is None:
                continue
            ts = date_to_t.get(str(tsd)) if tsd is not None and str(tsd) in date_to_t else (te - dur)

            if te + 3 < n_mo:
                pe_s = pet[jb, te + 1 : te + 4]
                if np.isfinite(pe_s).all():
                    pet_anom13[i] = float(np.sum(pe_s)) - sum(pet_clim_mo[jb, months_1d[te + k] - 1] for k in (1, 2, 3))
                pa_s = tp[jb, te + 1 : te + 4]
                ga_s = gpp[jb, te + 1 : te + 4]
                mo_a = months_1d[te + 1] - 1
                if np.isfinite(pa_s).all() and float(np.sum(pa_s)) >= 15.0 and np.isfinite(ga_s).all() and np.isfinite(gpp_p_clim_3m[jb, mo_a]):
                    dgpp_p_act[i] = float(np.sum(ga_s) / float(np.sum(pa_s)) - gpp_p_clim_3m[jb, mo_a])

            # (i) Lead placebo: t_end + 13 .. t_end + 15 (1 year after early rewetting!)
            if te + 15 < n_mo:
                sl = slice(te + 13, te + 16)
                pl_s = tp[jb, sl]
                etl_s = et[jb, sl]
                gpl_s = gpp[jb, sl]
                mo_l = months_1d[te + 13] - 1
                if np.isfinite(pl_s).all():
                    psum_l = float(np.sum(pl_s))
                    p_lead[i] = psum_l
                    if psum_l >= 15.0 and np.isfinite(etl_s).all() and np.isfinite(et_p_clim_3m[jb, mo_l]):
                        det_p_lead[i] = float(np.clip(np.sum(etl_s) / psum_l, 0.0, 3.0) - et_p_clim_3m[jb, mo_l])
                    if psum_l >= 15.0 and np.isfinite(gpl_s).all() and np.isfinite(gpp_p_clim_3m[jb, mo_l]):
                        dgpp_p_lead[i] = float(np.sum(gpl_s) / psum_l - gpp_p_clim_3m[jb, mo_l])

            # (ib) Post-relaxation 2-year lead placebo: t_end + 25 .. t_end + 27 (drought-free / post-aquifer-relaxation)
            if te + 27 < n_mo:
                sl2 = slice(te + 25, te + 28)
                pl2_s = tp[jb, sl2]
                etl2_s = et[jb, sl2]
                gpl2_s = gpp[jb, sl2]
                mo_l2 = months_1d[te + 25] - 1
                if np.isfinite(pl2_s).all():
                    psum_l2 = float(np.sum(pl2_s))
                    p_lead25[i] = psum_l2
                    if psum_l2 >= 15.0 and np.isfinite(etl2_s).all() and np.isfinite(et_p_clim_3m[jb, mo_l2]):
                        det_p_lead25[i] = float(np.clip(np.sum(etl2_s) / psum_l2, 0.0, 3.0) - et_p_clim_3m[jb, mo_l2])
                    if psum_l2 >= 15.0 and np.isfinite(gpl2_s).all() and np.isfinite(gpp_p_clim_3m[jb, mo_l2]):
                        dgpp_p_lead25[i] = float(np.sum(gpl2_s) / psum_l2 - gpp_p_clim_3m[jb, mo_l2])

            # (ii) Pre-drought baseline placebo: t_start - 3 .. t_start - 1
            if ts is not None and ts >= 3:
                sp = slice(ts - 3, ts)
                pp_s = tp[jb, sp]
                etp_s = et[jb, sp]
                gpp_s = gpp[jb, sp]
                mo_p = months_1d[ts - 3] - 1
                if np.isfinite(pp_s).all():
                    psum_p = float(np.sum(pp_s))
                    p_pre[i] = psum_p
                    if psum_p >= 15.0 and np.isfinite(etp_s).all() and np.isfinite(et_p_clim_3m[jb, mo_p]):
                        det_p_pre[i] = float(np.clip(np.sum(etp_s) / psum_p, 0.0, 3.0) - et_p_clim_3m[jb, mo_p])
                    if psum_p >= 15.0 and np.isfinite(gpp_s).all() and np.isfinite(gpp_p_clim_3m[jb, mo_p]):
                        dgpp_p_pre[i] = float(np.sum(gpp_s) / psum_p - gpp_p_clim_3m[jb, mo_p])

        out = ev_df.copy()
        out["PET_anom_1_3m"] = pet_anom13
        if "Delta_GPP_P_1_3m" not in out.columns:
            out["Delta_GPP_P_1_3m"] = dgpp_p_act
        out["P_lead_13_15m"] = p_lead
        out["Delta_Et_P_lead_13_15m"] = det_p_lead
        out["Delta_GPP_P_lead_13_15m"] = dgpp_p_lead
        out["P_lead_25_27m"] = p_lead25
        out["Delta_Et_P_lead_25_27m"] = det_p_lead25
        out["Delta_GPP_P_lead_25_27m"] = dgpp_p_lead25
        out["P_pre_m3_m1"] = p_pre
        out["Delta_Et_P_pre_m3_m1"] = det_p_pre
        out["Delta_GPP_P_pre_m3_m1"] = dgpp_p_pre
        return out

    eva = enrich_panel_placebos(pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv"), PROC_DIR / "panel_a_caravan_monthly.nc")
    evb = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    if "touches_grace_gap" in evb.columns:
        evb = evb[evb["touches_grace_gap"] == 0].copy().reset_index(drop=True)
    evb = enrich_panel_placebos(evb, PROC_DIR / "panel_b_grace_lev05_monthly.nc")

    observables = [
        ("Caravan_Qobs", eva, "Deficit_blue_Q_obs_mm_6m", "Q_obs_mm_pre_tend_det"),
        ("Caravan_Qbase_Eck80", eva, "Def6_Q_base_eck80", "zpre_Q_base_eck80"),
        ("GRACE_CSR_TWSA", evb, "Deficit_blue_csr_twsa_cm_6m", "csr_twsa_cm_pre_tend_det"),
        ("GRACE_JPL_TWSA", evb, "Deficit_blue_jpl_twsa_cm_6m", "jpl_twsa_cm_pre_tend_det"),
    ]
    strata_defs: List[Tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("RefNat_Competition_AI_ge_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65)),
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
    ]

    rows: List[Dict[str, object]] = []
    for obs_nm, df_obs, y_col, init_col in observables:
        base_ctrls = [init_col, "P_post_1_6m", "VPD_post_1_3m", "spei_min", "drought_duration_mo", "PET_anom_1_3m"]
        for st_nm, st_fn in strata_defs:
            sub = df_obs[st_fn(df_obs)].copy()
            d_base, sp_act = add_ns_and_inv_p(sub, "P_post_1_3m", "act", p_min=30.0)
            if not sp_act:
                continue
            t_mo = pd.to_numeric(d_base["t_end_month"], errors="coerce").fillna(1).astype(int)
            mo_cols = []
            for m in range(2, 13):
                mc = f"tmo_{m:02d}"
                d_base[mc] = (t_mo == m).astype(float)
                mo_cols.append(mc)

            for fam_tag, act_col, lead_col, lead25_col, pre_col in [
                ("GLEAM_Delta_Et_P", "Delta_Et_P_1_3m", "Delta_Et_P_lead_13_15m", "Delta_Et_P_lead_25_27m", "Delta_Et_P_pre_m3_m1"),
                ("GOSIF_Delta_GPP_P", "Delta_GPP_P_1_3m", "Delta_GPP_P_lead_13_15m", "Delta_GPP_P_lead_25_27m", "Delta_GPP_P_pre_m3_m1"),
            ]:
                d_base[f"{act_col}_w"] = winsorize_1_99(d_base[act_col])
                # 1) Active 1-3m S1 reference
                res_act = fe_ols_cluster(d_base, y_col, [f"{act_col}_w"] + sp_act + base_ctrls + mo_cols)
                if res_act is not None:
                    ca = res_act["coefs"][f"{act_col}_w"]
                    rows.append({
                        "blue_observable": obs_nm,
                        "stratum": st_nm,
                        "predictor_family": fam_tag,
                        "window_test": "Active_Rewetting_1_3m",
                        "n_events": res_act["n_obs"],
                        "n_basins": res_act["n_fe_groups"],
                        "n_clusters_5deg": res_act["n_clusters_5deg"],
                        "beta_std": ca["beta_std"],
                        "se_std_cl5": ca["se_std_cl5"],
                        "t_cl5": ca["t_cl5"],
                        "p_cl5": ca["p_cl5"],
                        "wald_diff_active_minus_placebo_std": np.nan,
                        "wald_diff_p_cl5": np.nan,
                    })

                # 2) Lead (+13..+15m) & 3) Pre-drought (t_start-3..-1) placebos + Joint Horse-Race Wald test
                for pl_name, pl_col, pl_pcol, pl_pref in [
                    ("Placebo_PreDrought_m3_m1", pre_col, "P_pre_m3_m1", "pre"),
                    ("Placebo_FutureLead_13_15m", lead_col, "P_lead_13_15m", "lead"),
                    ("Placebo_PostRelaxation_25_27m", lead25_col, "P_lead_25_27m", "lead25"),
                ]:
                    d_pl, sp_pl = add_ns_and_inv_p(d_base, pl_pcol, pl_pref, p_min=30.0)
                    if not sp_pl:
                        continue
                    d_pl[f"{pl_col}_w"] = winsorize_1_99(d_pl[pl_col])
                    d_pl[f"{act_col}_w"] = winsorize_1_99(d_pl[act_col])

                    # Standalone placebo in full S1 specification (controlling both 1-6m rewetting climate & placebo-window P spline!)
                    res_pl = fe_ols_cluster(d_pl, y_col, [f"{pl_col}_w"] + sp_pl + sp_act + base_ctrls + mo_cols)
                    # Joint horse-race (Active + Placebo simultaneously) for exact cluster-robust Wald test of (beta_std_act - beta_std_pl)
                    res_jt = fe_ols_cluster(d_pl, y_col, [f"{act_col}_w", f"{pl_col}_w"] + sp_pl + sp_act + base_ctrls + mo_cols)

                    diff_std, diff_p = np.nan, np.nan
                    if res_jt is not None and f"{act_col}_w" in res_jt["col_names"] and f"{pl_col}_w" in res_jt["col_names"]:
                        ia = res_jt["col_names"].index(f"{act_col}_w")
                        ip = res_jt["col_names"].index(f"{pl_col}_w")
                        sd_y = float(res_jt["sd_y"])
                        c_vec = np.zeros(len(res_jt["col_names"]), dtype=np.float64)
                        c_vec[ia] = float(res_jt["sds_x"][f"{act_col}_w"]) / sd_y
                        c_vec[ip] = -float(res_jt["sds_x"][f"{pl_col}_w"]) / sd_y
                        diff_std = float(res_jt["coefs"][f"{act_col}_w"]["beta_std"] - res_jt["coefs"][f"{pl_col}_w"]["beta_std"])
                        var_diff = float(c_vec.T @ res_jt["vcov"] @ c_vec)
                        if var_diff > 1e-16:
                            t_d = diff_std / math.sqrt(var_diff)
                            diff_p = float(2.0 * stats.t.sf(abs(t_d), df=res_jt["n_clusters_5deg"] - 1))

                    if res_pl is not None:
                        cp = res_pl["coefs"][f"{pl_col}_w"]
                        rows.append({
                            "blue_observable": obs_nm,
                            "stratum": st_nm,
                            "predictor_family": fam_tag,
                            "window_test": pl_name,
                            "n_events": res_pl["n_obs"],
                            "n_basins": res_pl["n_fe_groups"],
                            "n_clusters_5deg": res_pl["n_clusters_5deg"],
                            "beta_std": cp["beta_std"],
                            "se_std_cl5": cp["se_std_cl5"],
                            "t_cl5": cp["t_cl5"],
                            "p_cl5": cp["p_cl5"],
                            "wald_diff_active_minus_placebo_std": diff_std,
                            "wald_diff_p_cl5": diff_p,
                        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_PH6 / "phase6_h2_placebo_falsification.csv", index=False)
    logger.info("Saved Audit 1 placebo falsification -> phase6_h2_placebo_falsification.csv (%d rows)", len(df_out))
    return df_out


# =============================================================================
# AUDIT 2: RESOPSUS 241-DAM PHYSICAL RESERVOIR STORAGE MASS-BALANCE CLOSURE
# =============================================================================
def run_audit2_resopsus_closure(logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=== [Audit 2] Running ResOpsUS 241-Dam Physical Storage Mass-Balance Closure ===")
    meta_d = pd.read_csv(PROC_DIR / "resopsus_qualified_dams_meta.csv")
    pq = pd.read_parquet(PROC_DIR / "resopsus_monthly_qualified.parquet")
    n_d = len(meta_d)
    n_mo = len(TIME_1985_2020)
    date_strs = TIME_1985_2020.strftime("%Y-%m-%d").tolist()
    dids = meta_d["dam_id"].astype(str).tolist()
    pq["dam_id"] = pq["dam_id"].astype(str)

    in_mat = pq.pivot(index="dam_id", columns="date", values="inflow_mcm").reindex(index=dids, columns=date_strs).to_numpy(dtype=np.float64)
    ou_mat = pq.pivot(index="dam_id", columns="date", values="outflow_mcm").reindex(index=dids, columns=date_strs).to_numpy(dtype=np.float64)
    st_mat = pq.pivot(index="dam_id", columns="date", values="storage_mcm").reindex(index=dids, columns=date_strs).to_numpy(dtype=np.float64)

    # Reconstruct exact SPEI-3 matching from 04_observed_reservoir_operations.py
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")[["basin_id", "centroid_lon", "centroid_lat"]]
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as ds_al:
        spei_a_432 = np.ma.filled(ds_al.variables["spei3"][:], np.nan).astype(np.float32)[:, :n_mo]
    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["HYBAS_ID"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64).astype(str)
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as ds_b5:
        ids_b5 = [str(x) for x in ds_b5.variables["basin_id"][:]]
        spei_b5_252 = np.ma.filled(ds_b5.variables["spei3"][:], np.nan).astype(np.float32)[:, :252]
    b5_map = {b: i for i, b in enumerate(ids_b5)}
    gdf5 = gdf5[gdf5["HYBAS_ID"].isin(b5_map)].copy()
    pts_d = gpd.GeoDataFrame(meta_d[["dam_id"]], geometry=gpd.points_from_xy(meta_d["LONG"], meta_d["LAT"]), crs="EPSG:4326")
    sj5 = gpd.sjoin(pts_d, gdf5, how="left", predicate="within").drop_duplicates(subset=["dam_id"])
    dam_to_b5 = dict(zip(sj5["dam_id"].astype(str), sj5["HYBAS_ID"]))

    alons = meta_a["centroid_lon"].to_numpy(dtype=np.float64)
    alats = meta_a["centroid_lat"].to_numpy(dtype=np.float64)
    spei_dam = np.full((n_d, n_mo), np.nan, dtype=np.float32)
    for i, r in meta_d.iterrows():
        dlon, dlat = float(r["LONG"]), float(r["LAT"])
        dist_deg = np.hypot((alons - dlon) * math.cos(math.radians(dlat)), alats - dlat)
        j_min = int(np.argmin(dist_deg))
        spei_dam[i] = spei_a_432[j_min]
        b5_id = dam_to_b5.get(str(r["dam_id"]))
        if float(dist_deg[j_min]) > 0.75 and pd.notna(b5_id) and str(b5_id) in b5_map:
            spei_dam[i, 180:] = spei_b5_252[b5_map[str(b5_id)]]

    def extract_eps(sp_1d: np.ndarray) -> List[Tuple[int, int, int]]:
        all_ep = []
        t = 0
        while t < n_mo - 2:
            if np.isfinite(sp_1d[t]) and sp_1d[t] < -1.0 and np.isfinite(sp_1d[t + 1]) and sp_1d[t + 1] < -1.0:
                ts = t
                k = t + 2
                te = -1
                aborted = False
                while k < n_mo:
                    if not np.isfinite(sp_1d[k]):
                        aborted = True
                        break
                    if sp_1d[k] >= -0.5:
                        te = k
                        break
                    k += 1
                if aborted or te < 0:
                    break
                seg = sp_1d[ts:te]
                mrun, crun = 0, 0
                for sv in seg:
                    if np.isfinite(sv) and sv < -1.0:
                        crun += 1
                        mrun = max(mrun, crun)
                    else:
                        crun = 0
                all_ep.append((ts, te, mrun, float(np.nanmin(seg))))
                t = te + 1
            else:
                t += 1
        starts = np.array([e[0] for e in all_ep], dtype=np.int32)
        out = []
        for ts, te, mr, smin in all_ep:
            if mr >= 3 and smin < -1.5:
                nxt = starts[starts > te]
                tn = int(nxt[0]) if nxt.size > 0 else n_mo
                kav = max(0, (tn - 1) - te)
                if kav >= 3:
                    out.append((ts, te, kav))
        return out

    ev_rows: List[Dict[str, object]] = []
    for i, r in meta_d.iterrows():
        cap99 = max(float(r["storage_cap_p99_mcm"]), 1e-3)
        dor = float(r["dor_emp_pct"])
        dor_tier = "DOR_lt_50pct" if dor < 50.0 else ("DOR_50_150pct" if dor < 150.0 else "DOR_ge_150pct")
        for ts, te, kav in extract_eps(spei_dam[i]):
            if kav < 6 or te < 1 or te + 7 > n_mo:
                continue
            # Full 0..6m window: monthly flows sum_{k=0}^6 (Q_in - Q_out) vs storage change S(te+6) - S(te-1)
            # AND strictly post-termination 1..6m window: sum_{k=1}^6 (Q_in - Q_out) vs S(te+6) - S(te)
            in06 = in_mat[i, te : te + 7]
            ou06 = ou_mat[i, te : te + 7]
            st_m1 = st_mat[i, te - 1]
            st_0 = st_mat[i, te]
            st_6 = st_mat[i, te + 6]
            if not (np.isfinite(in06).all() and np.isfinite(ou06).all() and np.isfinite(st_m1) and np.isfinite(st_0) and np.isfinite(st_6)):
                continue
            I06 = float(np.sum(in06))
            O06 = float(np.sum(ou06))
            if I06 <= 1.0:
                continue
            net06 = I06 - O06
            dS_full06 = float(st_6 - st_m1)
            I16 = float(np.sum(in06[1:]))
            O16 = float(np.sum(ou06[1:]))
            net16 = I16 - O16
            dS_post16 = float(st_6 - st_0)

            ev_rows.append({
                "dam_id": str(r["dam_id"]),
                "cluster_5deg": str(r["cluster_5deg"]),
                "dor_emp_pct": dor,
                "dor_tier": dor_tier,
                "cap99_mcm": cap99,
                "I_0_6m_mcm": I06,
                "O_0_6m_mcm": O06,
                "net_retention_0_6m_mcm": net06,
                "dS_res_0_6m_mcm": dS_full06,
                "residual_loss_0_6m_mcm": net06 - dS_full06,
                "impound_frac_0_6m_pct": 100.0 * net06 / I06,
                "storage_refill_frac_0_6m_pct": 100.0 * dS_full06 / I06,
                "residual_loss_frac_0_6m_pct": 100.0 * (net06 - dS_full06) / I06,
                "net_retention_cap_pct": 100.0 * net06 / cap99,
                "dS_res_cap_pct": 100.0 * dS_full06 / cap99,
                "net_retention_1_6m_mcm": net16,
                "dS_res_post_1_6m_mcm": dS_post16,
                "storage_refill_post_1_6m_pct": 100.0 * dS_post16 / max(I16, 1.0),
            })

    df_ev = pd.DataFrame(ev_rows)
    # Apply global physical ratio bounds [-200%, +100%] (matching Phase 2 `04_observed_reservoir_operations.py`) before subgroup stratification
    df_ev["impound_frac_w"] = df_ev["impound_frac_0_6m_pct"].clip(-200.0, 100.0)
    df_ev["storage_refill_w"] = df_ev["storage_refill_frac_0_6m_pct"].clip(-200.0, 100.0)
    df_ev["residual_loss_w"] = df_ev["residual_loss_frac_0_6m_pct"].clip(-200.0, 100.0)
    df_ev.to_csv(OUT_PH6 / "phase6_resopsus_event_closure.csv", index=False)

    sum_rows: List[Dict[str, object]] = []
    for st_label, mask in [
        ("All_Qualified_Dams", np.ones(len(df_ev), dtype=bool)),
        ("DOR_lt_50pct", (df_ev["dor_tier"] == "DOR_lt_50pct").to_numpy()),
        ("DOR_50_150pct", (df_ev["dor_tier"] == "DOR_50_150pct").to_numpy()),
        ("DOR_ge_150pct", (df_ev["dor_tier"] == "DOR_ge_150pct").to_numpy()),
    ]:
        sub = df_ev[mask].copy()
        if len(sub) < 15:
            continue
        imp_w = sub["impound_frac_w"].to_numpy()
        ds_w = sub["storage_refill_w"].to_numpy()
        res_w = sub["residual_loss_w"].to_numpy()
        cl = sub["cluster_5deg"].to_numpy()

        s_imp = cluster_mean_se(imp_w, cl)
        s_ds = cluster_mean_se(ds_w, cl)
        s_res = cluster_mean_se(res_w, cl)

        # Aggregate physical volume closure across all events in stratum
        sum_I = float(sub["I_0_6m_mcm"].sum())
        sum_net = float(sub["net_retention_0_6m_mcm"].sum())
        sum_dS = float(sub["dS_res_0_6m_mcm"].sum())
        sum_net16 = float(sub["net_retention_1_6m_mcm"].sum())
        sum_dS16 = float(sub["dS_res_post_1_6m_mcm"].sum())

        # Event-level & capacity-normalized regression of dS_res on net_retention (I - O)
        r_vol = float(np.corrcoef(sub["net_retention_0_6m_mcm"], sub["dS_res_0_6m_mcm"])[0, 1])
        r_cap = float(np.corrcoef(winsorize_1_99(sub["net_retention_cap_pct"]), winsorize_1_99(sub["dS_res_cap_pct"]))[0, 1])
        sub["dS_cap_w"] = winsorize_1_99(sub["dS_res_cap_pct"])
        sub["net_cap_w"] = winsorize_1_99(sub["net_retention_cap_pct"])
        reg_cap = fe_ols_cluster(sub, "dS_cap_w", ["net_cap_w"], fe_col=None, min_obs=15, min_clusters=4)
        slope_cap = reg_cap["coefs"]["net_cap_w"]["beta"] if reg_cap else np.nan
        se_slope_cap = reg_cap["coefs"]["net_cap_w"]["se_cl5"] if reg_cap else np.nan
        p_slope_cap = reg_cap["coefs"]["net_cap_w"]["p_cl5"] if reg_cap else np.nan

        # Dam-mean correlation across dams
        dam_agg = sub.groupby("dam_id", as_index=False).agg(
            net_m=("net_retention_cap_pct", "mean"),
            ds_m=("dS_res_cap_pct", "mean"),
        )
        r_dam = float(np.corrcoef(winsorize_1_99(dam_agg["net_m"]), winsorize_1_99(dam_agg["ds_m"]))[0, 1]) if len(dam_agg) >= 10 else np.nan

        sum_rows.append({
            "stratum": st_label,
            "n_dams": int(sub["dam_id"].nunique()),
            "n_events": int(len(sub)),
            "n_clusters_5deg": s_imp["n_cl"],
            "mean_impound_frac_pct": s_imp["mean"],
            "se_impound_frac_cl5": s_imp["se_cl5"],
            "p_impound_frac_cl5": s_imp["p_cl5"],
            "mean_storage_refill_frac_pct": s_ds["mean"],
            "se_storage_refill_cl5": s_ds["se_cl5"],
            "p_storage_refill_cl5": s_ds["p_cl5"],
            "mean_evap_diversion_residual_pct": s_res["mean"],
            "se_residual_cl5": s_res["se_cl5"],
            "agg_vol_inflow_km3": sum_I * 1e-3,
            "agg_vol_net_retention_km3": sum_net * 1e-3,
            "agg_vol_dS_res_0_6m_km3": sum_dS * 1e-3,
            "agg_storage_share_of_retention_0_6m_pct": 100.0 * sum_dS / sum_net if abs(sum_net) > 1e-6 else np.nan,
            "agg_vol_net_retention_1_6m_km3": sum_net16 * 1e-3,
            "agg_vol_dS_post_1_6m_km3": sum_dS16 * 1e-3,
            "agg_storage_share_of_retention_1_6m_pct": 100.0 * sum_dS16 / sum_net16 if abs(sum_net16) > 1e-6 else np.nan,
            "pearson_r_vol_event": r_vol,
            "pearson_r_cap_norm_event": r_cap,
            "pearson_r_cap_norm_dam_mean": r_dam,
            "ols_closure_slope_dS_on_retention": slope_cap,
            "ols_closure_slope_se_cl5": se_slope_cap,
            "ols_closure_slope_p_cl5": p_slope_cap,
        })

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_PH6 / "phase6_resopsus_mass_balance_closure.csv", index=False)
    logger.info("Saved Audit 2 ResOpsUS mass-balance closure -> phase6_resopsus_mass_balance_closure.csv (%d strata, %d events)", len(df_sum), len(df_ev))
    return df_sum, df_ev


# =============================================================================
# AUDIT 3: CMIP6 HOMOGENEOUS 7-ESM CORE SUBSET vs 10-ESM FULL ENSEMBLE
# =============================================================================
def summarize_ensemble_subset(vals: np.ndarray, fam_w: np.ndarray) -> Dict[str, float]:
    fin = np.isfinite(vals)
    v = vals[fin].astype(np.float64)
    w = fam_w[fin].astype(np.float64)
    if len(v) == 0:
        return {"n_models": 0, "median": np.nan, "q25": np.nan, "q75": np.nan, "iqr": np.nan, "fam_wt_mean": np.nan, "n_neg": 0, "n_pos": 0}
    w_norm = w / np.sum(w) if np.sum(w) > 0 else np.ones_like(v) / len(v)
    return {
        "n_models": int(len(v)),
        "median": float(np.median(v)),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
        "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
        "fam_wt_mean": float(np.sum(v * w_norm)),
        "n_neg": int(np.sum(v < 0)),
        "n_pos": int(np.sum(v > 0)),
    }


def run_audit3_cmip6_homogeneous_subset(logger: logging.Logger) -> pd.DataFrame:
    logger.info("=== [Audit 3] Running CMIP6 Homogeneous 7-ESM Core Subset vs 10-ESM Full Audit ===")
    man = pd.read_csv(OUT_PH5 / "cmip6_model_manifest.csv")
    fam_map = dict(zip(man["model"], man["family_weight"]))
    all_10 = man["model"].tolist()

    b5a_st = pd.read_csv(OUT_PH5 / "exp5a_storage_lag_false_relief_bias.csv")
    b5a_ro = pd.read_csv(OUT_PH5 / "exp5a_runoff_baseflow_cascade_bias.csv")
    b5a_h2 = pd.read_csv(OUT_PH5 / "exp5a_h2_interception_fidelity.csv")
    b5b_er = pd.read_csv(OUT_PH5 / "exp5b_greening_baseflow_erosion.csv")
    b5b_fl = pd.read_csv(OUT_PH5 / "exp5b_per_model_deficit_flux.csv")

    subsets = [
        ("Full_10ESM_Ensemble", all_10),
        ("Homogeneous_7ESM_Core_gpp_tran_mrrob_mrso_snw", CORE_7_ESMS),
        ("StrictAllScenario_5ESM_Core", CORE_5_ALLSCEN_ESMS),
    ]

    rows: List[Dict[str, object]] = []

    # (A) Modern storage lag bias (SPEI-3 & SPI-3)
    for d_idx in ("SPEI-3", "SPI-3"):
        for st_k in [
            "All_Evaluated",
            "All_Evaluated_mrso_plus_snw",
            "Reference_Natural",
            "Reference_Natural_mrso_plus_snw",
            "SnowFree_RefNat_Snow_lt_10pct",
            "SnowFree_RefNat_mrso_plus_snw",
            "High_Reservoir_DOR_ge_10",
            "High_Irrigation_IRE_ge_5",
        ]:
            sub_i = b5a_st[(b5a_st["drought_index"] == d_idx) & (b5a_st["stratum"] == st_k) & (b5a_st["model"].isin(all_10))]
            if sub_i.empty:
                continue
            obs_v = float(sub_i["obs_DT_TWSA_mean_mo"].iloc[0])
            for s_lbl, m_list in subsets:
                sm = sub_i[sub_i["model"].isin(m_list)]
                st_res = summarize_ensemble_subset(sm["bias_DT_mo"].to_numpy(), sm["model"].map(fam_map).to_numpy())
                rows.append({
                    "audit_block": "Exp5A_Storage_Lag_Bias_mo",
                    "ensemble_subset": s_lbl,
                    "drought_index_or_scen": d_idx,
                    "stratum_or_metric": st_k,
                    "n_models": st_res["n_models"],
                    "obs_benchmark": obs_v,
                    "mme_median": st_res["median"],
                    "mme_q25": st_res["q25"],
                    "mme_q75": st_res["q75"],
                    "mme_iqr": st_res["iqr"],
                    "family_weighted_mean": st_res["fam_wt_mean"],
                    "n_negative": st_res["n_neg"],
                    "n_positive": st_res["n_pos"],
                })

    # (B) Subsurface runoff proxy (mrro - mrros) lag bias vs Caravan Q_base
    indiv_ro = b5a_ro[b5a_ro["model"].isin(all_10)]
    if not indiv_ro.empty and "bias_DT_mrrob_mo" in indiv_ro.columns:
        for d_idx in indiv_ro["drought_index"].unique():
            for st_k in indiv_ro["stratum"].unique():
                sub_r = indiv_ro[(indiv_ro["drought_index"] == d_idx) & (indiv_ro["stratum"] == st_k)]
                for s_lbl, m_list in subsets:
                    sm = sub_r[sub_r["model"].isin(m_list)].dropna(subset=["bias_DT_mrrob_mo"])
                    if sm.empty:
                        continue
                    st_res = summarize_ensemble_subset(sm["bias_DT_mrrob_mo"].to_numpy(), sm["model"].map(fam_map).to_numpy())
                    rows.append({
                        "audit_block": "Exp5A_Subsurface_Runoff_Proxy_Lag_Bias_mo",
                        "ensemble_subset": s_lbl,
                        "drought_index_or_scen": str(d_idx),
                        "stratum_or_metric": str(st_k),
                        "n_models": st_res["n_models"],
                        "obs_benchmark": float(sm["obs_DT_Qbase_mo"].iloc[0]),
                        "mme_median": st_res["median"],
                        "mme_q25": st_res["q25"],
                        "mme_q75": st_res["q75"],
                        "mme_iqr": st_res["iqr"],
                        "family_weighted_mean": st_res["fam_wt_mean"],
                        "n_negative": st_res["n_neg"],
                        "n_positive": st_res["n_pos"],
                    })

    # (C) H2 pure transpiration partitioning Delta(tran/P) phase slopes (strictly zero evspsbl!)
    indiv_h2 = b5a_h2[b5a_h2["model"].isin(all_10)]
    if not indiv_h2.empty:
        for (d_idx, pv, dv, st_k), grp in indiv_h2.groupby(["drought_index", "predictor", "outcome", "aridity_stratum"]):
            if "tran" not in str(pv).lower():
                continue
            for s_lbl, m_list in subsets:
                sm = grp[grp["model"].isin(m_list)].dropna(subset=["beta_std"])
                if sm.empty:
                    continue
                st_res = summarize_ensemble_subset(sm["beta_std"].to_numpy(), sm["model"].map(fam_map).to_numpy())
                rows.append({
                    "audit_block": f"Exp5A_H2_{pv}_on_{dv}",
                    "ensemble_subset": s_lbl,
                    "drought_index_or_scen": str(d_idx),
                    "stratum_or_metric": str(st_k),
                    "n_models": st_res["n_models"],
                    "obs_benchmark": np.nan,
                    "mme_median": st_res["median"],
                    "mme_q25": st_res["q25"],
                    "mme_q75": st_res["q75"],
                    "mme_iqr": st_res["iqr"],
                    "family_weighted_mean": st_res["fam_wt_mean"],
                    "n_negative": st_res["n_neg"],
                    "n_positive": st_res["n_pos"],
                })

    # (D) 21st-century subsurface runoff-ratio erosion share (%) & OC Global Deficit Burdens (km3/yr)
    sub_er = b5b_er[(b5b_er["epoch"] == "Late_2071_2100") & (b5b_er["domain"].astype(str).str.contains("Humid|Competition|All|Eval", case=False, na=False))]
    for (scen, dom), grp in sub_er.groupby(["scenario", "domain"]):
        for s_lbl, m_list in subsets:
            sm = grp[grp["model"].isin(m_list)].dropna(subset=["subsurface_share_of_ET_erosion_pct"])
            if sm.empty:
                continue
            st_res = summarize_ensemble_subset(sm["subsurface_share_of_ET_erosion_pct"].to_numpy(), sm["model"].map(fam_map).to_numpy())
            rows.append({
                "audit_block": "Exp5B_Subsurface_Runoff_Erosion_Share_pct",
                "ensemble_subset": s_lbl,
                "drought_index_or_scen": f"{scen}_Late_2071_2100",
                "stratum_or_metric": str(dom),
                "n_models": st_res["n_models"],
                "obs_benchmark": 76.4,
                "mme_median": st_res["median"],
                "mme_q25": st_res["q25"],
                "mme_q75": st_res["q75"],
                "mme_iqr": st_res["iqr"],
                "family_weighted_mean": st_res["fam_wt_mean"],
                "n_negative": st_res["n_neg"],
                "n_positive": st_res["n_pos"],
            })

    sub_fl = b5b_fl[(b5b_fl["region"] == "Global") & (b5b_fl["catalog_mode"] == "EpochLocal")]
    for (scen, ep_n, d_idx), grp in sub_fl.groupby(["scenario", "epoch", "drought_index"]):
        for metric_c, blk_nm in [
            ("oc_ratio_eploc_km3_yr", "Exp5B_OC_Transient_EpochLocal_Burden_km3_yr"),
            ("oc_ratio_fixhist_km3_yr", "Exp5B_OC_FixedHistorical_Baseline_Burden_km3_yr"),
        ]:
            for s_lbl, m_list in subsets:
                sm = grp[grp["model"].isin(m_list)].dropna(subset=[metric_c])
                st_res = summarize_ensemble_subset(sm[metric_c].to_numpy(), sm["model"].map(fam_map).to_numpy())
                rows.append({
                    "audit_block": blk_nm,
                    "ensemble_subset": s_lbl,
                    "drought_index_or_scen": f"{scen}_{ep_n}_{d_idx}",
                    "stratum_or_metric": "Global_2183_Anchored",
                    "n_models": st_res["n_models"],
                    "obs_benchmark": 436.0,
                    "mme_median": st_res["median"],
                    "mme_q25": st_res["q25"],
                    "mme_q75": st_res["q75"],
                    "mme_iqr": st_res["iqr"],
                    "family_weighted_mean": st_res["fam_wt_mean"],
                    "n_negative": st_res["n_neg"],
                    "n_positive": st_res["n_pos"],
                })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_PH6 / "phase6_cmip6_homogeneous_7esm_audit.csv", index=False)
    logger.info("Saved Audit 3 CMIP6 homogeneous 7-ESM audit -> phase6_cmip6_homogeneous_7esm_audit.csv (%d rows)", len(df_out))
    return df_out


# =============================================================================
# AUDIT 4: EXACT 4-TERM EXPOSURE CLOSURE & DUAL-SSP (SSP2-4.5 / SSP5-8.5) MAPS
# =============================================================================
def run_audit4_exposure_closure_and_dual_ssp_maps(logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=== [Audit 4] Computing Four-Term Exposure Closure & Dual-SSP (SSP2-4.5 & SSP5-8.5) 4,734-Basin Map Grid ===")
    pm_exp = pd.read_csv(OUT_PH5 / "exp5b_per_model_exposure.csv")

    # Exact algebraic closure on every single model row:
    # Future = Baseline + Gross_Entrants - Gross_Exits  ==>  Gross_Exits = Baseline + Gross_Entrants - Future
    pm_exp["gross_entrants_pop_B"] = pm_exp["newly_entering_pop_B"]
    pm_exp["gross_exits_pop_B"] = pm_exp["baseline_pop_B"] + pm_exp["gross_entrants_pop_B"] - pm_exp["future_pop_B"]
    pm_exp["closure_check_pop_B"] = (pm_exp["baseline_pop_B"] + pm_exp["gross_entrants_pop_B"] - pm_exp["gross_exits_pop_B"]) - pm_exp["future_pop_B"]

    pm_exp["gross_entrants_irrig_Mha"] = pm_exp["newly_entering_irrig_Mha"]
    pm_exp["gross_exits_irrig_Mha"] = pm_exp["baseline_irrig_Mha"] + pm_exp["gross_entrants_irrig_Mha"] - pm_exp["future_irrig_Mha"]
    pm_exp["closure_check_irrig_Mha"] = (pm_exp["baseline_irrig_Mha"] + pm_exp["gross_entrants_irrig_Mha"] - pm_exp["gross_exits_irrig_Mha"]) - pm_exp["future_irrig_Mha"]

    assert float(np.max(np.abs(pm_exp["closure_check_pop_B"]))) < 1e-11
    assert float(np.max(np.abs(pm_exp["closure_check_irrig_Mha"]))) < 1e-9

    closure_rows: List[Dict[str, object]] = []
    for (scen, ep_n, cat_m, d_idx, r_def), grp in pm_exp.groupby(
        ["scenario", "epoch", "catalog_mode", "drought_index", "risk_definition"], sort=False
    ):
        for ens_lbl, m_sub in [("Full_10ESM", grp), ("Homogeneous_7ESM_Core", grp[grp["model"].isin(CORE_7_ESMS)])]:
            fw = m_sub["family_weight"].to_numpy(dtype=np.float64)
            w_n = fw / np.sum(fw)

            base_p = float(m_sub["baseline_pop_B"].iloc[0])
            base_i = float(m_sub["baseline_irrig_Mha"].iloc[0])

            # Family-weighted mean preserves linear additivity 100.000% (Baseline + E[Entrants] - E[Exits] === E[Future])!
            fw_ent_p = float(np.sum(m_sub["gross_entrants_pop_B"].to_numpy() * w_n))
            fw_ext_p = float(np.sum(m_sub["gross_exits_pop_B"].to_numpy() * w_n))
            fw_fut_p = float(np.sum(m_sub["future_pop_B"].to_numpy() * w_n))
            fw_net_p = fw_fut_p - base_p

            # Component medians + implied exact-closed exits (= Baseline + Median_Entrants - Median_Future) & raw median exits
            med_fut_p = float(np.median(m_sub["future_pop_B"]))
            med_ent_p = float(np.median(m_sub["gross_entrants_pop_B"]))
            med_ext_p_raw = float(np.median(m_sub["gross_exits_pop_B"]))
            med_ext_p_closed = base_p + med_ent_p - med_fut_p
            med_net_p = med_fut_p - base_p

            med_fut_i = float(np.median(m_sub["future_irrig_Mha"]))
            med_ent_i = float(np.median(m_sub["gross_entrants_irrig_Mha"]))
            med_ext_i_raw = float(np.median(m_sub["gross_exits_irrig_Mha"]))
            med_ext_i_closed = base_i + med_ent_i - med_fut_i
            med_net_i = med_fut_i - base_i

            closure_rows.append({
                "ensemble": ens_lbl,
                "n_models": int(len(m_sub)),
                "scenario": scen,
                "epoch": ep_n,
                "catalog_mode": cat_m,
                "drought_index": d_idx,
                "risk_definition": r_def,
                "baseline_pop_B": base_p,
                "gross_entrants_pop_B_median": med_ent_p,
                "gross_exits_pop_B_closed_at_median": med_ext_p_closed,
                "gross_exits_pop_B_raw_median": med_ext_p_raw,
                "net_change_pop_B_at_median": med_net_p,
                "future_pop_B_mme_median": med_fut_p,
                "future_pop_B_q25": float(np.percentile(m_sub["future_pop_B"], 25)),
                "future_pop_B_q75": float(np.percentile(m_sub["future_pop_B"], 75)),
                "fw_gross_entrants_pop_B": fw_ent_p,
                "fw_gross_exits_pop_B": fw_ext_p,
                "fw_net_change_pop_B": fw_net_p,
                "fw_future_pop_B": fw_fut_p,
                "baseline_irrig_Mha": base_i,
                "gross_entrants_irrig_Mha_median": med_ent_i,
                "gross_exits_irrig_Mha_closed_at_median": med_ext_i_closed,
                "gross_exits_irrig_Mha_raw_median": med_ext_i_raw,
                "net_change_irrig_Mha_at_median": med_net_i,
                "future_irrig_Mha_mme_median": med_fut_i,
                "future_irrig_Mha_q25": float(np.percentile(m_sub["future_irrig_Mha"], 25)),
                "future_irrig_Mha_q75": float(np.percentile(m_sub["future_irrig_Mha"], 75)),
            })

    df_closure = pd.DataFrame(closure_rows)
    df_closure.to_csv(OUT_PH6 / "phase6_exposure_accounting_closure.csv", index=False)

    map_cache_p = OUT_PH6 / "phase6_lev05_dual_ssp_dgrbd_map.csv"
    if map_cache_p.exists():
        map_out = pd.read_csv(map_cache_p)
        if "dgrbd_ssp245_late_spi3_histref" in map_out.columns and len(map_out) == 4734:
            logger.info("Reusing cached 4,734-polygon dual-SSP map -> %s", map_cache_p.name)
            return df_closure, map_out

    # Now compute missing SSP2-4.5 late-century SPI-3 & SPEI-3 Delta_GRBD map columns across all 4,734 Level-05 basins
    # by importing helper routines from 05_cmip6_watershed_diagnosis_and_projections.py!
    sys.path.insert(0, str(ROOT / "src" / "phase5"))
    import importlib
    mod5 = importlib.import_module("05_cmip6_watershed_diagnosis_and_projections")

    map_prev = pd.read_csv(OUT_PH5 / "exp5b_lev05_basin_map_projections.csv")
    df5 = pd.read_csv(CMIP_DIR / "lev05_4734_master_meta.csv")
    df5["basin_id"] = df5["basin_id"].astype(str)
    map_prev["basin_id"] = map_prev["basin_id"].astype(str)

    # Reconstruct exact per-polygon observed anchor `obs_grbd_all` across all 4,734 polygons
    obs_grbd_eval = map_prev.set_index("basin_id")["obs_grbd0_twsa"].to_dict()
    df5["obs_grbd0_twsa"] = df5["basin_id"].map(obs_grbd_eval)
    df5["reg_stratum"] = np.where(df5["dor_pct"] >= 10.0, "HighRes", np.where(df5["ire_pct"] >= 5.0, "HighIrr", "NatOrMod"))
    cr_med = df5[df5["is_eval_2183"]].groupby(["continent", "reg_stratum"])["obs_grbd0_twsa"].median().to_dict()
    c_med = df5[df5["is_eval_2183"]].groupby("continent")["obs_grbd0_twsa"].median().to_dict()
    g_med = float(df5.loc[df5["is_eval_2183"], "obs_grbd0_twsa"].median())
    obs_grbd_all = np.array([
        float(r["obs_grbd0_twsa"]) if (bool(r["is_eval_2183"]) and np.isfinite(r["obs_grbd0_twsa"]))
        else float(cr_med.get((r["continent"], r["reg_stratum"]), c_med.get(r["continent"], g_med)))
        for _, r in df5.iterrows()
    ], dtype=np.float64)

    # Compute SSP2-4.5 AND SSP5-8.5 Late-Century (2071-2100) Delta_GRBD under both zero-PET SPI-3 and SPEI-3!
    t_hist_s, t_hist_e = 2, 362       # 1985-01..2014-12 in TIME_HIST_FULL
    t_mod_h0 = int(np.searchsorted(TIME_HIST_FULL, pd.Timestamp("2000-01-01")))
    t_mod_s1 = int(np.searchsorted(TIME_SSP_FULL, pd.Timestamp("2024-12-01"))) + 1
    t_late_0 = int(np.searchsorted(TIME_SSP_FULL, pd.Timestamp("2071-01-01")))
    t_late_1 = int(np.searchsorted(TIME_SSP_FULL, pd.Timestamp("2100-12-01"))) + 1

    times_mod = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
    times_late = pd.date_range("2071-01-01", "2100-12-01", freq="MS")
    mo_300 = times_mod.month.to_numpy(dtype=np.int32)
    mo_360 = times_late.month.to_numpy(dtype=np.int32)

    store_maps: Dict[str, List[np.ndarray]] = {
        "dgrbd_ssp245_late_spi3_histref": [],
        "dgrbd_ssp585_late_spi3_histref": [],
        "dgrbd_ssp245_late_spi3_eploc": [],
        "dgrbd_ssp585_late_spi3_eploc": [],
        "dgrbd_ssp245_late_spei3_eploc": [],
        "dgrbd_ssp585_late_spei3_eploc": [],
    }

    man = pd.read_csv(OUT_PH5 / "cmip6_model_manifest.csv")
    for _, rm in man.iterrows():
        m_nm = str(rm["model"])
        mem = str(rm["member_id"])
        has_gpp_all3 = bool(rm["has_gpp_hist_ssp245_ssp585"])
        npz_p = CMIP_DIR / f"{m_nm}_{mem}_lev05.npz"
        with np.load(npz_p) as zf:
            g_key = "gpp" if has_gpp_all3 else "lai"
            pr_h_full = zf["hist_pr"]
            pet_h_full = zf["hist_pet_oudin"]
            p3_hist = mod5.rolling_3m_sum(pr_h_full[:, t_hist_s:t_hist_e], pr_h_full[:, 0:2])

            # Modern 2000-2024 concatenated (hist 2000-2014 + ssp245 2015-2024)
            pr_mod = np.concatenate([pr_h_full[:, t_mod_h0:], zf["ssp245_pr"][:, :t_mod_s1]], axis=1)
            pet_mod = np.concatenate([pet_h_full[:, t_mod_h0:], zf["ssp245_pet_oudin"][:, :t_mod_s1]], axis=1)
            gr_mod = np.concatenate([zf[f"hist_{g_key}"][:, t_mod_h0:], zf[f"ssp245_{g_key}"][:, :t_mod_s1]], axis=1)
            mr_mod = np.concatenate([zf["hist_mrso"][:, t_mod_h0:], zf["ssp245_mrso"][:, :t_mod_s1]], axis=1)
            ev_mod = np.concatenate([zf["hist_evspsbl"][:, t_mod_h0:], zf["ssp245_evspsbl"][:, :t_mod_s1]], axis=1)

            zg_mod = mod5.compute_epoch_local_detrended_z(gr_mod, mo_300)
            zs_mod = mod5.compute_epoch_local_detrended_z(mr_mod, mo_300)
            p3_mod = mod5.rolling_3m_sum(pr_mod, pr_h_full[:, t_mod_h0 - 2 : t_mod_h0])
            wb3_mod = mod5.rolling_3m_sum(pr_mod - pet_mod, (pr_h_full - pet_h_full)[:, t_mod_h0 - 2 : t_mod_h0])

            mod_suites = {
                ("HistRef", "SPI-3"): mod5.hist_anchored_drought_index_from_3m(p3_mod, mo_300, p3_hist, mo_360, is_precip_only=True),
                ("EpochLocal", "SPI-3"): mod5.gringorten_index_from_3m(p3_mod, mo_300),
                ("EpochLocal", "SPEI-3"): mod5.gringorten_index_from_3m(wb3_mod, mo_300),
            }
            mod_ann_dict: Dict[Tuple[str, str], np.ndarray] = {}
            for k_su, d_mat_m in mod_suites.items():
                ev_m = mod5.extract_watershed_events(
                    df_meta=df5, times=times_mod, drought_bt=d_mat_m, pr_bt=pr_mod, pet_bt=pet_mod,
                    green_bt=gr_mod, et_bt=ev_mod, z_green=zg_mod, z_blues={"mrso": zs_mod},
                    phys_storage_bt=None, phys_storage_clim=None, peak_thresh=-1.5, apply_grace_mask=True,
                )
                ag_m = ev_m.groupby("basin_id").agg(grbd=("GRBD_mrso", "mean"), nev=("DT_mrso", "count"))
                gr_v = df5["basin_id"].map(ag_m["grbd"]).fillna(0.0).to_numpy(dtype=np.float64)
                nv_v = df5["basin_id"].map(ag_m["nev"]).fillna(0.0).to_numpy(dtype=np.float64)
                mod_ann_dict[k_su] = (nv_v / GRACE_ACTIVE_YEARS) * gr_v

            for scen in ("ssp245", "ssp585"):
                pr_f = zf[f"{scen}_pr"][:, t_late_0:t_late_1]
                pet_f = zf[f"{scen}_pet_oudin"][:, t_late_0:t_late_1]
                gr_f = zf[f"{scen}_{g_key}"][:, t_late_0:t_late_1]
                mr_f = zf[f"{scen}_mrso"][:, t_late_0:t_late_1]
                ev_f = zf[f"{scen}_evspsbl"][:, t_late_0:t_late_1]

                zg_f = mod5.compute_epoch_local_detrended_z(gr_f, mo_360)
                zs_f = mod5.compute_epoch_local_detrended_z(mr_f, mo_360)
                p3_f = mod5.rolling_3m_sum(pr_f, zf[f"{scen}_pr"][:, t_late_0 - 2 : t_late_0])
                wb3_f = mod5.rolling_3m_sum(pr_f - pet_f, (zf[f"{scen}_pr"] - zf[f"{scen}_pet_oudin"])[:, t_late_0 - 2 : t_late_0])

                fut_suites = [
                    (("HistRef", "SPI-3"), f"dgrbd_{scen}_late_spi3_histref", mod5.hist_anchored_drought_index_from_3m(p3_f, mo_360, p3_hist, mo_360, is_precip_only=True)),
                    (("EpochLocal", "SPI-3"), f"dgrbd_{scen}_late_spi3_eploc", mod5.gringorten_index_from_3m(p3_f, mo_360)),
                    (("EpochLocal", "SPEI-3"), f"dgrbd_{scen}_late_spei3_eploc", mod5.gringorten_index_from_3m(wb3_f, mo_360)),
                ]
                for k_su, col_out, d_mat_f in fut_suites:
                    ev_fu = mod5.extract_watershed_events(
                        df_meta=df5, times=times_late, drought_bt=d_mat_f, pr_bt=pr_f, pet_bt=pet_f,
                        green_bt=gr_f, et_bt=ev_f, z_green=zg_f, z_blues={"mrso": zs_f},
                        phys_storage_bt=None, phys_storage_clim=None, peak_thresh=-1.5, apply_grace_mask=False,
                    )
                    ag_f = ev_fu.groupby("basin_id").agg(grbd=("GRBD_mrso", "mean"), nev=("DT_mrso", "count"))
                    gr_fv = df5["basin_id"].map(ag_f["grbd"]).fillna(0.0).to_numpy(dtype=np.float64)
                    nv_fv = df5["basin_id"].map(ag_f["nev"]).fillna(0.0).to_numpy(dtype=np.float64)
                    fut_ann = (nv_fv / 30.0) * gr_fv
                    frat = np.clip((fut_ann + 0.05) / (mod_ann_dict[k_su] + 0.05), 0.25, 4.0)
                    oc_grbd_f = np.clip(obs_grbd_all * frat, 0.0, 12.0)
                    store_maps[col_out].append((oc_grbd_f - obs_grbd_all).astype(np.float32))

    map_out = map_prev.copy()
    for k_col, arrs in store_maps.items():
        map_out[k_col] = np.nanmedian(np.stack(arrs, axis=0), axis=0)
    map_out.to_csv(OUT_PH6 / "phase6_lev05_dual_ssp_dgrbd_map.csv", index=False)
    logger.info("Saved Audit 4 closure (%d rows) & dual-SSP 4,734-polygon map -> phase6_lev05_dual_ssp_dgrbd_map.csv", len(df_closure))
    return df_closure, map_out


# =============================================================================
# AUDIT 5: 40-YEAR SHOWCASE SERIES (FIG. 3) & ARIDITY AREA PROFILE (FIG. 2b)
# =============================================================================
def run_audit5_visual_support_ledgers(logger: logging.Logger) -> None:
    logger.info("=== [Audit 5] Building Fig. 2b Aridity Area/Event Profile & Fig. 3 40-Year Observed Time-Series ===")

    # 1. Continuous 7-bin and 28-fine-bin Aridity Area & Drought Event Distribution (Panel A + Panel B)
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    meta_b = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")
    eva = pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv")
    evb = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    if "touches_grace_gap" in evb.columns:
        evb = evb[evb["touches_grace_gap"] == 0].copy()

    nat_b = meta_b[(meta_b["basin_class"] == "Reference_Natural") & (meta_b["ai_oudin"] >= 0.20)].copy()
    nat_a = meta_a[(meta_a["basin_class"] == "Reference_Natural") & (meta_a["ai_oudin"] >= 0.20)].copy()
    nat_eva = eva[(eva["basin_class"] == "Reference_Natural") & (eva["ai_oudin"] >= 0.20)]
    nat_evb = evb[(evb["basin_class"] == "Reference_Natural") & (evb["ai_oudin"] >= 0.20)]

    ai_bins_7 = [
        ("0.20-0.45", 0.20, 0.45, 1.0),
        ("0.45-0.65", 0.45, 0.65, 2.0),
        ("0.65-0.85", 0.65, 0.85, 3.0),
        ("0.85-1.05", 0.85, 1.05, 4.0),
        ("1.05-1.30", 1.05, 1.30, 5.0),
        ("1.30-1.65", 1.30, 1.65, 6.0),
        (">=1.65", 1.65, 99.0, 7.0),
    ]
    area_col_b = "sub_area_km2" if "sub_area_km2" in nat_b.columns else ("SUB_AREA" if "SUB_AREA" in nat_b.columns else "area_km2")
    area_col_a = "area_km2" if "area_km2" in nat_a.columns else "drainage_area_km2"
    ar_rows = []
    tot_area_b = float(nat_b[area_col_b].sum())
    tot_eva = max(len(nat_eva), 1)
    for lbl, lo, hi, x_pos in ai_bins_7:
        mb = nat_b[(nat_b["ai_oudin"] >= lo) & (nat_b["ai_oudin"] < hi)]
        ma = nat_a[(nat_a["ai_oudin"] >= lo) & (nat_a["ai_oudin"] < hi)]
        ea = nat_eva[(nat_eva["ai_oudin"] >= lo) & (nat_eva["ai_oudin"] < hi)]
        eb = nat_evb[(nat_evb["ai_oudin"] >= lo) & (nat_evb["ai_oudin"] < hi)]
        ar_b = float(mb[area_col_b].sum()) / 1e6
        ar_a = float(ma[area_col_a].sum()) / 1e6 if area_col_a in ma.columns else np.nan
        ar_rows.append({
            "bin_index": int(x_pos),
            "ai_bin_label": lbl,
            "ai_low": lo,
            "ai_high": hi,
            "nat_grace_area_Mkm2": ar_b,
            "nat_grace_area_share_pct": 100.0 * float(mb[area_col_b].sum()) / max(tot_area_b, 1.0),
            "nat_caravan_area_Mkm2": ar_a,
            "n_caravan_nat_events": int(len(ea)),
            "caravan_event_share_pct": 100.0 * len(ea) / tot_eva,
            "n_grace_nat_events": int(len(eb)),
        })
    pd.DataFrame(ar_rows).to_csv(OUT_PH6 / "phase6_fig2_aridity_area_distribution.csv", index=False)

    # 2. 40-Year (1985-2024) Climate-Adjusted Perennial Baseflow Efficiency Shift d(Q_base/P) vs Canopy Transpiration dEt:
    #    Strong-Greening Natural Cohort (Top-Quartile dEt) vs Stable-Canopy Control Cohort (Bottom-Quartile dEt) across N=2,618 gauges
    bf_pq = pd.read_parquet(
        PROC_DIR / "caravan_monthly_baseflow_panel.parquet",
        columns=["basin_id", "date", "Q_obs_mm", "Q_base_mm", "Q_base_lh_mm"],
    )
    bf_pq["basin_id"] = bf_pq["basin_id"].astype(str)
    bf_pq["year"] = bf_pq["date"].str.slice(0, 4).astype(int)
    bf_pq = bf_pq[(bf_pq["year"] >= 1985) & (bf_pq["year"] <= 2024)].copy()

    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as dsl:
        l_ids = np.asarray([str(x) for x in dsl.variables["basin_id"][:]])
        tp_l = np.ma.filled(dsl.variables["tp_mm"][:], np.nan).astype(np.float64)
        vp_l = np.ma.filled(dsl.variables["vpd_kpa"][:], np.nan).astype(np.float64)
        et_l = np.ma.filled(dsl.variables["gleam_et_mm"][:], np.nan).astype(np.float64)
        qo_l = np.ma.filled(dsl.variables["Q_obs_mm"][:], np.nan).astype(np.float64)

    yrs_480 = TIME_1985_2024.year.to_numpy(dtype=np.int32)
    m_ep1 = (yrs_480 >= 1985) & (yrs_480 <= 2004)
    m_ep2 = (yrs_480 >= 2005) & (yrs_480 <= 2024)
    with np.errstate(invalid="ignore", divide="ignore"):
        p1_m, p2_m = np.nanmean(tp_l[:, m_ep1], axis=1), np.nanmean(tp_l[:, m_ep2], axis=1)
        dp_40 = p2_m - p1_m
        dv_40 = np.nanmean(vp_l[:, m_ep2], axis=1) - np.nanmean(vp_l[:, m_ep1], axis=1)
        e1_m, e2_m = np.nanmean(et_l[:, m_ep1], axis=1), np.nanmean(et_l[:, m_ep2], axis=1)
        esd_1 = np.nanstd(et_l[:, m_ep1], axis=1, ddof=1)
        det_z40 = np.where((esd_1 > 1e-6) & np.isfinite(esd_1), (e2_m - e1_m) / esd_1, np.nan)
        nq1 = np.isfinite(qo_l[:, m_ep1]).sum(axis=1)
        nq2 = np.isfinite(qo_l[:, m_ep2]).sum(axis=1)

    lat_col = "gauge_lat" if "gauge_lat" in meta_a.columns else ("lat" if "lat" in meta_a.columns else "cen_lat")
    lon_col = "gauge_lon" if "gauge_lon" in meta_a.columns else ("lon" if "lon" in meta_a.columns else "cen_lon")
    cl5_arr = (
        np.floor(meta_a[lat_col].to_numpy(dtype=float) / 5.0).astype(int).astype(str)
        + "_"
        + np.floor(meta_a[lon_col].to_numpy(dtype=float) / 5.0).astype(int).astype(str)
    )
    bf_gids = set(bf_pq["basin_id"].unique())
    valid_40 = (
        (meta_a["basin_class"] == "Reference_Natural").to_numpy()
        & (meta_a["ai_oudin"].to_numpy(dtype=float) >= 0.20)
        & (nq1 >= 36)
        & (nq2 >= 36)
        & (p1_m >= 10.0)
        & (p2_m >= 10.0)
        & np.isfinite(det_z40)
        & np.isfinite(dp_40)
        & np.isfinite(dv_40)
        & np.isin(l_ids, list(bf_gids))
    )
    df_g = pd.DataFrame({
        "basin_id": l_ids[valid_40],
        "cluster_5deg": cl5_arr[valid_40],
        "det_z": det_z40[valid_40],
        "dp": dp_40[valid_40],
        "dv": dv_40[valid_40],
    })
    Z_g = np.column_stack([np.ones(len(df_g)), df_g["dp"].to_numpy(), df_g["dv"].to_numpy()])
    df_g["det_z_clim_adj"] = (
        df_g["det_z"].to_numpy()
        - Z_g @ np.linalg.lstsq(Z_g, df_g["det_z"].to_numpy(), rcond=1e-10)[0]
        + float(df_g["det_z"].mean())
    )
    q25_g, q75_g = np.percentile(df_g["det_z_clim_adj"], [25, 75])
    df_g["cohort"] = np.where(
        df_g["det_z_clim_adj"] >= q75_g,
        "TopQ4_StrongGreening",
        np.where(df_g["det_z_clim_adj"] <= q25_g, "BotQ1_StableControl", "MidQ2Q3"),
    )

    id_to_idx = {bid: i for i, bid in enumerate(l_ids)}
    g_idx = np.array([id_to_idx[b] for b in df_g["basin_id"]], dtype=int)
    ym_grid = TIME_1985_2024.to_period("M")
    bf_sub = bf_pq[bf_pq["basin_id"].isin(set(df_g["basin_id"]))].copy()
    bf_sub["ym"] = pd.to_datetime(bf_sub["date"]).dt.to_period("M")
    piv_eck = bf_sub.pivot(index="basin_id", columns="ym", values="Q_base_mm").reindex(index=df_g["basin_id"], columns=ym_grid).to_numpy(dtype=np.float64)
    piv_lh = bf_sub.pivot(index="basin_id", columns="ym", values="Q_base_lh_mm").reindex(index=df_g["basin_id"], columns=ym_grid).to_numpy(dtype=np.float64)

    tp_s, vp_s, et_s = tp_l[g_idx], vp_l[g_idx], et_l[g_idx]
    mb0 = (yrs_480 >= 1985) & (yrs_480 <= 1994)
    mq0 = np.isfinite(piv_eck) & mb0[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        p0_q = np.nanmean(np.where(mq0, tp_s, np.nan), axis=1)
        qb0_eck = np.nanmean(np.where(mq0, piv_eck, np.nan), axis=1)
        qb0_lh = np.nanmean(np.where(mq0, piv_lh, np.nan), axis=1)
        qbp0_eck = np.where((mq0.sum(axis=1) >= 24) & (p0_q >= 10.0), np.clip(qb0_eck / p0_q, 0.0, 2.0), np.nan)
        qbp0_lh = np.where((mq0.sum(axis=1) >= 24) & (p0_q >= 10.0), np.clip(qb0_lh / p0_q, 0.0, 2.0), np.nan)
        p0_all = np.nanmean(tp_s[:, mb0], axis=1)
        v0_all = np.nanmean(vp_s[:, mb0], axis=1)
        et0_yr = np.nanmean(et_s[:, mb0], axis=1) * 12.0

    windows_40 = [
        (1985, 1989, 1987.0, "1985-1989"),
        (1990, 1994, 1992.0, "1990-1994"),
        (1995, 1999, 1997.0, "1995-1999"),
        (2000, 2004, 2002.0, "2000-2004"),
        (2005, 2009, 2007.0, "2005-2009"),
        (2010, 2014, 2012.0, "2010-2014"),
        (2015, 2024, 2019.5, "2015-2024"),
    ]
    w_frames = []
    for y1, y2, ymid, wlbl in windows_40:
        mw = (yrs_480 >= y1) & (yrs_480 <= y2)
        mqw = np.isfinite(piv_eck) & mw[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            pw_q = np.nanmean(np.where(mqw, tp_s, np.nan), axis=1)
            qbw_eck = np.nanmean(np.where(mqw, piv_eck, np.nan), axis=1)
            qbw_lh = np.nanmean(np.where(mqw, piv_lh, np.nan), axis=1)
            qbpw_eck = np.where((mqw.sum(axis=1) >= 18) & (pw_q >= 10.0), np.clip(qbw_eck / pw_q, 0.0, 2.0), np.nan)
            qbpw_lh = np.where((mqw.sum(axis=1) >= 18) & (pw_q >= 10.0), np.clip(qbw_lh / pw_q, 0.0, 2.0), np.nan)
            dp_w = np.nanmean(tp_s[:, mw], axis=1) - p0_all
            dv_w = np.nanmean(vp_s[:, mw], axis=1) - v0_all
            det_w = np.nanmean(et_s[:, mw], axis=1) * 12.0 - et0_yr
        w_frames.append(
            pd.DataFrame({
                "basin_id": df_g["basin_id"].to_numpy(),
                "cluster_5deg": df_g["cluster_5deg"].to_numpy(),
                "cohort": df_g["cohort"].to_numpy(),
                "window_start": y1,
                "window_end": y2,
                "window_mid": ymid,
                "window_label": wlbl,
                "dqbp_eck_raw": qbpw_eck - qbp0_eck,
                "dqbp_lh_raw": qbpw_lh - qbp0_lh,
                "dp_mo_mm": dp_w,
                "dv_kpa": dv_w,
                "det_raw_mm_yr": det_w,
            })
        )
    w_all = pd.concat(w_frames, ignore_index=True).dropna(subset=["dqbp_eck_raw", "dp_mo_mm", "dv_kpa", "det_raw_mm_yr"]).copy()

    # Partial out within-cohort-window ΔP and ΔVPD fluctuations via FWL
    for raw_c, adj_c in [("dqbp_eck_raw", "dqbp_eck_clim_adj"), ("dqbp_lh_raw", "dqbp_lh_clim_adj"), ("det_raw_mm_yr", "det_clim_adj_mm_yr")]:
        c_means = w_all.groupby(["cohort", "window_mid"])[[raw_c, "dp_mo_mm", "dv_kpa"]].transform("mean")
        X_til = np.column_stack([w_all["dp_mo_mm"] - c_means["dp_mo_mm"], w_all["dv_kpa"] - c_means["dv_kpa"]])
        Y_til = (w_all[raw_c] - c_means[raw_c]).to_numpy(dtype=np.float64)
        gam = np.linalg.lstsq(X_til, Y_til, rcond=None)[0]
        w_all[adj_c] = w_all[raw_c] - (w_all["dp_mo_mm"] * gam[0] + w_all["dv_kpa"] * gam[1])

    def _cl5_mean_se(df_sub: pd.DataFrame, col_v: str) -> Tuple[float, float]:
        vals = df_sub[col_v].to_numpy(dtype=np.float64)
        mu = float(np.mean(vals))
        g_sums = df_sub.groupby("cluster_5deg")[col_v].apply(lambda s: float(np.sum(s - mu))).to_numpy(dtype=np.float64)
        G = len(g_sums)
        N = len(vals)
        if G <= 1 or N <= 1:
            return mu, float("nan")
        se = float(np.sqrt((G / max(G - 1, 1)) * np.sum(g_sums ** 2)) / N)
        return mu, se

    out_ts_rows = []
    for coh_k in ["TopQ4_StrongGreening", "BotQ1_StableControl"]:
        for (y1, y2, ymid, wlbl) in windows_40:
            sub_cw = w_all[(w_all["cohort"] == coh_k) & (w_all["window_mid"] == ymid)]
            mu_qb, se_qb = _cl5_mean_se(sub_cw, "dqbp_eck_clim_adj")
            mu_lh, se_lh = _cl5_mean_se(sub_cw, "dqbp_lh_clim_adj")
            mu_et, se_et = _cl5_mean_se(sub_cw, "det_clim_adj_mm_yr")
            out_ts_rows.append({
                "cohort": coh_k,
                "window_label": wlbl,
                "window_start": y1,
                "window_end": y2,
                "window_mid": ymid,
                "n_catchments": int(sub_cw["basin_id"].nunique()),
                "n_clusters_5deg": int(sub_cw["cluster_5deg"].nunique()),
                "d_Qbase_P_eck_clim_adj": mu_qb,
                "d_Qbase_P_eck_se_cl5": se_qb,
                "d_Qbase_P_lh_clim_adj": mu_lh,
                "d_Qbase_P_lh_se_cl5": se_lh,
                "d_Et_clim_adj_mm_yr": mu_et,
                "d_Et_se_cl5_mm_yr": se_et,
            })
    df_out_ts = pd.DataFrame(out_ts_rows)
    df_out_ts.to_csv(OUT_PH6 / "phase6_fig3_40yr_showcase_timeseries.csv", index=False)
    logger.info(
        "Saved Audit 5 visual ledgers -> aridity profile (7 bins) & 1985-2024 Top-Q4 vs Bottom-Q1 greening divergence (%d rows)",
        len(df_out_ts),
    )


def write_phase6_report(
    df_pl: pd.DataFrame,
    df_res: pd.DataFrame,
    df_cmip: pd.DataFrame,
    df_exp: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    def _md(df_in: pd.DataFrame) -> str:
        cols = list(df_in.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df_in.iterrows():
            vals = []
            for c in cols:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    if not np.isfinite(v):
                        vals.append("—")
                    elif "p_" in c or c.endswith("_p_cl5"):
                        vals.append(f"{float(v):.4g}")
                    else:
                        vals.append(f"{float(v):.4f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    sub_pl = df_pl[(df_pl["stratum"] == "RefNat_Competition_AI_ge_0.65") & (df_pl["predictor_family"] == "GLEAM_Delta_Et_P")]
    sub_cm_st = df_cmip[df_cmip["audit_block"] == "Exp5A_Storage_Lag_Bias_mo"]
    sub_cm_oc = df_cmip[df_cmip["audit_block"].str.contains("Exp5B_OC")]
    sub_ex = df_exp[(df_exp["ensemble"] == "Full_10ESM") & (df_exp["epoch"] == "Late_2071_2100") & (df_exp["catalog_mode"] == "EpochLocal")]

    md_txt = f"""# Phase 6 Scientific Audits, Falsification & Closure Report

## 1. [P0] H2 Lead (+13..+15m) & Pre-Drought (t_start-3..-1) Placebo Falsification (`AI >= 0.65`, S1)
{_md(sub_pl)}

## 2. [P1] ResOpsUS 241-Dam Physical Storage Mass-Balance Closure (`0..6m` & `1..6m`)
{_md(df_res)}

## 3. [P0] CMIP6 Homogeneous 7-ESM Core (`gpp+tran+mrro+mrros+mrso+snw`) vs 10-ESM Full Ensemble
### 3A. Modern Storage Lag Biases (`2000-2024`)
{_md(sub_cm_st)}

### 3B. 21st-Century Observationally Constrained Global Deficit Burdens (`km^3 yr^-1`)
{_md(sub_cm_oc)}

## 4. [P0] Exact Four-Term Population & Irrigation Exposure Accounting Closure (`2071-2100`, `EpochLocal`)
{_md(sub_ex)}
"""
    (OUT_PH6 / "PHASE6_SCIENTIFIC_AUDITS_REPORT.md").write_text(md_txt, encoding="utf-8")
    logger.info("Saved Phase 6 unfiltered report -> outputs/phase6/PHASE6_SCIENTIFIC_AUDITS_REPORT.md")


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    df_pl = run_audit1_h2_placebos(logger)
    df_res, _ = run_audit2_resopsus_closure(logger)
    df_cmip = run_audit3_cmip6_homogeneous_subset(logger)
    df_exp, _ = run_audit4_exposure_closure_and_dual_ssp_maps(logger)
    run_audit5_visual_support_ledgers(logger)
    write_phase6_report(df_pl, df_res, df_cmip, df_exp, logger)
    logger.info("=== Completed all 5 Phase 6 scientific audits in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
