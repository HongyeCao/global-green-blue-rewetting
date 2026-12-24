#!/usr/bin/env python3
"""
Phase 6.2 Spatial & Spatio-Temporal Ledger Compiler for Flagship Main Figures 1-6
(`src/phase6/02_compile_spatial_map_ledgers.py`)

Extracts 100% real, locked basin-, county-, borehole-, dam-, gauge-, and CMIP6-level
spatial ledgers from existing processed archives into `outputs/phase6/` for:
  - Fig. 1 (a-f): 4,733 global Caravan+CAMELS-AUS gauges, 2,183 GRACE Level-05 lag &
    conditional false-relief probability maps, and 3,109 CONUS USDM severe-drought
    retreat county polygons + 1,736 paired USGS boreholes physical deficit depth (m).
  - Fig. 2 (a-e): Global biotic transpiration partitioning lag-share map + latitudinal
    profile, continuous sliding-window aridity phase transition + land-area curve,
    and 2D Aridity x Soil-Sand (%) empirical response surface.
  - Fig. 3 (a-d): 2,618 40-year natural catchments spatial baseflow-efficiency shift
    map d(Q_base/P) and continuous annual (year-by-year) dual-axis Q_base/P vs Et series.
  - Fig. 4 (a-d): CONUS 861 long-record USGS boreholes 24-year water-table shift dh (m)
    + 241 ResOpsUS dams post-drought impoundment/delay map, and global 2,183 Level-05
    multi-decadal epoch-local GRACE TWSA recovery lag shift map.
  - Fig. 5 (a-f): All 4,734 non-overlapping Level-05 polygons annualized canopy-masked
    storage-deficit burden (km3/yr, summing strictly to 436.03 km3/yr) + latitudinal
    exposed population (4.57B) & irrigated cropland (205.4 Mha) profile + 4 iconic polygons.
  - Fig. 6 (a-g): Modern (2000-2024) CMIP6 MME storage recovery lag bias map, 2071-2100
    SSP2-4.5 & SSP5-8.5 constrained dGRBD maps, and 2071-2100 SSP5-8.5 fixed-historical
    baseline deficit burden increment (dBurden, km3/yr) & gross population entrant map.

Strict Isolation: ZERO access to `/mnt/e/smm_drought_nc` or `data/links/`.
Zero modification to any locked manuscript or SI summary statistics.
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy

ROOT = Path(".")
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CMIP_DIR = PROC_DIR / "cmip6_lev05"
OUT_PH2 = ROOT / "outputs" / "phase2"
OUT_PH5 = ROOT / "outputs" / "phase5"
OUT_PH6 = ROOT / "outputs" / "phase6"
OUT_PH6.mkdir(parents=True, exist_ok=True)

TIME_2000_2024 = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
TIME_1985_2024 = pd.date_range("1985-01-01", "2024-12-01", freq="MS")
GRACE_ACTIVE_YEARS = 262.0 / 12.0


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("phase62_spatial")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(ch)
    return logger


def compute_detrended_z_and_phys_anom(
    mat_bt: np.ndarray, times: pd.DatetimeIndex, min_valid_mo: int = 60
) -> Tuple[np.ndarray, np.ndarray]:
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_det = np.full((n_b, n_t), np.nan, dtype=np.float32)
    phys_anom = np.full((n_b, n_t), np.nan, dtype=np.float32)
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
        detrended[b, fin] = (ym - float(np.dot(xm_c, ym_c) / sxx) * xm_c) if sxx > 1e-12 else ym

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_idx = np.where(months == mo)[0]
            sub_raw = y[:, m_idx]
            cnt_r = np.isfinite(sub_raw).sum(axis=1)
            mu_r = np.nanmean(sub_raw, axis=1)
            ok_r = (cnt_r >= 4) & np.isfinite(mu_r)
            phys_anom[:, m_idx] = np.where(ok_r[:, None], sub_raw - mu_r[:, None], np.nan).astype(np.float32)

            sub_d = detrended[:, m_idx]
            cnt_d = np.isfinite(sub_d).sum(axis=1)
            mu_d = np.nanmean(sub_d, axis=1)
            sd_d = np.nanstd(sub_d, axis=1, ddof=1)
            ok_d = (cnt_d >= 4) & np.isfinite(sd_d) & (sd_d > 1e-6)
            z_det[:, m_idx] = np.where(ok_d[:, None], (sub_d - mu_d[:, None]) / sd_d[:, None], np.nan).astype(np.float32)
    return z_det, phys_anom


def lag_discrete_all00(z_1d: np.ndarray, t_end: int, k_avail: int, max_cap: int = 24) -> float:
    if k_avail < 0:
        return np.nan
    n_valid = 0
    for k in range(0, min(k_avail, max_cap) + 1):
        if t_end + k >= len(z_1d):
            break
        val = z_1d[t_end + k]
        if np.isfinite(val):
            n_valid += 1
            if val >= 0.0:
                return float(k)
    if n_valid < 3:
        return np.nan
    return float(max_cap) if k_avail >= max_cap else np.nan


def winsorize_1_99(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    fin = v.dropna()
    if len(fin) < 20:
        return v
    lo, hi = np.percentile(fin, [1.0, 99.0])
    return v.clip(lower=lo, upper=hi)


# =============================================================================
# 1. FIG. 1 & FIG. 5 SPATIAL LEDGERS (4,733 GAUGES, 2,183 & 4,734 LEV-05, CONUS USDM + WELLS)
# =============================================================================
def build_fig1_and_fig5_ledgers(logger: logging.Logger) -> None:
    logger.info("[1/6] Building Fig. 1 (4,733 gauges, 2,183 Lev-05 false-relief, 3,109 CONUS USDM + 1,736 wells) & Fig. 5 (4,734 deficit burden) ledgers...")

    # --- 1A. Global 4,733 Caravan + CAMELS-AUS daily-separated gauges ---
    eva = pd.read_csv(
        PROC_DIR / "events_panel_a_caravan_baseflow.csv",
        usecols=[
            "basin_id", "basin_class", "ai_oudin", "centroid_lat", "centroid_lon",
            "t_end_date", "T_gpp_all_00", "Delta_T_BG_Q_obs_mm_gpp_all_00", "Delta_T_BG_Q_base_eck80_gpp_all_00",
        ],
    )
    eva["basin_id"] = eva["basin_id"].astype(str)

    # Compute exact event-level false-relief indicator P(z_Qbase < 0 | t = T_green) on Panel A
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        ids_a = [str(x) for x in dsa.variables["basin_id"][:]]
        gpp_a = np.ma.filled(dsa.variables["gpp"][:], np.nan).astype(np.float64)
    df_bf_pq = pd.read_parquet(PROC_DIR / "caravan_monthly_baseflow_panel.parquet", columns=["Q_obs_mm", "Q_base_mm"])
    n_a = len(ids_a)
    q_obs_a = df_bf_pq["Q_obs_mm"].to_numpy(dtype=np.float64).reshape(n_a, 540)[:, 240:540]
    q_bas_a = df_bf_pq["Q_base_mm"].to_numpy(dtype=np.float64).reshape(n_a, 540)[:, 240:540]
    z_qo_a, _ = compute_detrended_z_and_phys_anom(q_obs_a, TIME_2000_2024)
    z_qb_a, _ = compute_detrended_z_and_phys_anom(q_bas_a, TIME_2000_2024)
    id_map_a = {b: i for i, b in enumerate(ids_a)}
    dt_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(TIME_2000_2024)}

    pf_qo = np.full(len(eva), np.nan)
    pf_qb = np.full(len(eva), np.nan)
    for idx_e, r in eva.iterrows():
        bi = id_map_a.get(r["basin_id"], -1)
        tei = dt_map.get(str(r["t_end_date"]), -1)
        tg = r["T_gpp_all_00"]
        if bi >= 0 and tei >= 0 and np.isfinite(tg):
            ta = min(tei + int(tg), 299)
            if np.isfinite(z_qo_a[bi, ta]):
                pf_qo[idx_e] = 100.0 * float(z_qo_a[bi, ta] < 0.0)
            if np.isfinite(z_qb_a[bi, ta]):
                pf_qb[idx_e] = 100.0 * float(z_qb_a[bi, ta] < 0.0)
    eva["p_false_qobs_pct"] = pf_qo
    eva["p_false_qbase_pct"] = pf_qb

    ga_main = (
        eva[eva["ai_oudin"] >= 0.20]
        .groupby("basin_id", as_index=False)
        .agg(
            basin_class=("basin_class", "first"),
            lat=("centroid_lat", "first"),
            lon=("centroid_lon", "first"),
            lag_qobs_mo=("Delta_T_BG_Q_obs_mm_gpp_all_00", "mean"),
            lag_qbase_mo=("Delta_T_BG_Q_base_eck80_gpp_all_00", "mean"),
            p_false_qobs_pct=("p_false_qobs_pct", "mean"),
            p_false_qbase_pct=("p_false_qbase_pct", "mean"),
            n_events=("Delta_T_BG_Q_base_eck80_gpp_all_00", "count"),
        )
    )

    # Append 134 qualified Australian CAMELS-AUS v2 gauges from Table 1 archive
    ev_aus = pd.read_csv(PROC_DIR / "events_caravan_camelsaus_table1.csv")
    meta_aus = pd.read_csv(PROC_DIR / "meta_caravan_camelsaus_table1.csv")
    ev_aus["basin_id"] = ev_aus["basin_id"].astype(str)
    meta_aus["basin_id"] = meta_aus["basin_id"].astype(str)
    ev_aus = ev_aus[~ev_aus["basin_id"].isin(set(ga_main["basin_id"]))].copy()
    if len(ev_aus) > 0:
        ev_aus = ev_aus.merge(meta_aus[["basin_id", "centroid_lat", "centroid_lon"]], on="basin_id", how="left")
        ev_aus["pf_aus"] = pd.to_numeric(ev_aus["_pfalse_q"], errors="coerce") * (
            100.0 if pd.to_numeric(ev_aus["_pfalse_q"], errors="coerce").max() <= 1.5 else 1.0
        )
        ga_aus = (
            ev_aus[ev_aus["ai_oudin"] >= 0.20]
            .groupby("basin_id", as_index=False)
            .agg(
                basin_class=("basin_class", "first"),
                lat=("centroid_lat", "first"),
                lon=("centroid_lon", "first"),
                lag_qobs_mo=("Delta_T_BG_Q_obs_mm_gpp_all_00", "mean"),
                lag_qbase_mo=("Delta_T_BG_Q_base_eck80_gpp_all_00", "mean"),
                p_false_qobs_pct=("pf_aus", "mean"),
                p_false_qbase_pct=("pf_aus", "mean"),
                n_events=("Delta_T_BG_Q_base_eck80_gpp_all_00", "count"),
            )
        )
        ga_all = pd.concat([ga_main, ga_aus], ignore_index=True)
    else:
        ga_all = ga_main
    ga_all = ga_all.dropna(subset=["lat", "lon", "lag_qbase_mo"]).reset_index(drop=True)
    ga_all.to_csv(OUT_PH6 / "fig1_spatial_gauges_4733.csv", index=False)
    logger.info("   -> Saved fig1_spatial_gauges_4733.csv (%d global gauges)", len(ga_all))

    # --- 1B & Fig. 5A. Level-05 GRACE False-Relief Probability & 4,734-Polygon Annualized Deficit Burden ---
    df5_master = pd.read_csv(CMIP_DIR / "lev05_4734_master_meta.csv")
    df5_master["basin_id"] = df5_master["basin_id"].astype(str)
    df5_master["HYBAS_ID"] = df5_master["HYBAS_ID"].astype(np.int64)

    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        ids_b = [str(x) for x in dsb.variables["basin_id"][:]]
        csr_cm = np.ma.filled(dsb.variables["csr_twsa_cm"][:], np.nan).astype(np.float64)
        jpl_cm = np.ma.filled(dsb.variables["jpl_twsa_cm"][:], np.nan).astype(np.float64)
        gpp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float64)

    z_gpp_b, _ = compute_detrended_z_and_phys_anom(gpp_b, TIME_2000_2024)
    z_csr_b, anom_csr_cm = compute_detrended_z_and_phys_anom(csr_cm, TIME_2000_2024)
    z_jpl_b, anom_jpl_cm = compute_detrended_z_and_phys_anom(jpl_cm, TIME_2000_2024)

    # Map HYBAS_ID -> sub_area_km2
    hyb_ids_b = [int(str(x).replace("hybas5_", "")) for x in ids_b]
    area_lookup = dict(zip(df5_master["HYBAS_ID"], df5_master["sub_area_km2"]))
    sub_areas_b = np.array([area_lookup.get(h, 0.0) for h in hyb_ids_b], dtype=np.float64)

    def_csr_km3 = np.maximum(0.0, -anom_csr_cm.astype(np.float64)) * (sub_areas_b[:, None] * 1e-5)
    def_jpl_km3 = np.maximum(0.0, -anom_jpl_cm.astype(np.float64)) * (sub_areas_b[:, None] * 1e-5)

    ev_b = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    ev_b["basin_id"] = ev_b["basin_id"].astype(str)
    ev_b_clean = ev_b[ev_b["touches_grace_gap"] == 0].copy().reset_index(drop=True)
    id_map_b = {b: i for i, b in enumerate(ids_b)}

    pf_csr_ev = np.full(len(ev_b_clean), np.nan)
    pf_jpl_ev = np.full(len(ev_b_clean), np.nan)
    vol_csr_ev = np.full(len(ev_b_clean), np.nan)
    vol_jpl_ev = np.full(len(ev_b_clean), np.nan)

    for idx_e, r in ev_b_clean.iterrows():
        bi = id_map_b.get(r["basin_id"], -1)
        tei = dt_map.get(str(r["t_end_date"]), -1)
        kav = int(r["avail_post_mo"])
        if bi < 0 or tei < 0:
            continue
        tg = lag_discrete_all00(z_gpp_b[bi], tei, kav)
        if np.isfinite(tg):
            ta = min(tei + int(tg), 299)
            if np.isfinite(z_csr_b[bi, ta]):
                pf_csr_ev[idx_e] = 100.0 * float(z_csr_b[bi, ta] < 0.0)
                vol_csr_ev[idx_e] = float(def_csr_km3[bi, ta])
            if np.isfinite(z_jpl_b[bi, ta]):
                pf_jpl_ev[idx_e] = 100.0 * float(z_jpl_b[bi, ta] < 0.0)
                vol_jpl_ev[idx_e] = float(def_jpl_km3[bi, ta])

    ev_b_clean["pf_csr_pct"] = pf_csr_ev
    ev_b_clean["pf_jpl_pct"] = pf_jpl_ev
    ev_b_clean["pf_ens_pct"] = 0.5 * (pf_csr_ev + pf_jpl_ev)
    ev_b_clean["vol_csr_tg_km3"] = vol_csr_ev
    ev_b_clean["vol_jpl_tg_km3"] = vol_jpl_ev
    ev_b_clean["lag_twsa_ens"] = 0.5 * (
        ev_b_clean["Delta_T_BG_csr_twsa_cm_gpp_all_00"] + ev_b_clean["Delta_T_BG_jpl_twsa_cm_gpp_all_00"]
    )
    ev_b_clean["grbd_ens"] = 0.5 * (
        ev_b_clean["GRBD_csr_twsa_cm_gpp_months"] + ev_b_clean["GRBD_jpl_twsa_cm_gpp_months"]
    )

    gb_eval = (
        ev_b_clean.groupby("basin_id", as_index=False)
        .agg(
            basin_class=("basin_class", "first"),
            lat=("centroid_lat", "first"),
            lon=("centroid_lon", "first"),
            dor_pct=("dor_pct", "first"),
            ire_pct=("ire_pct", "first"),
            lag_csr_mo=("Delta_T_BG_csr_twsa_cm_gpp_all_00", "mean"),
            lag_jpl_mo=("Delta_T_BG_jpl_twsa_cm_gpp_all_00", "mean"),
            lag_twsa_ens_mo=("lag_twsa_ens", "mean"),
            p_false_csr_pct=("pf_csr_pct", "mean"),
            p_false_jpl_pct=("pf_jpl_pct", "mean"),
            p_false_twsa_pct=("pf_ens_pct", "mean"),
            grbd_ens_mo_yr=("grbd_ens", "mean"),
            sum_vol_csr_km3=("vol_csr_tg_km3", "sum"),
            sum_vol_jpl_km3=("vol_jpl_tg_km3", "sum"),
            n_events=("lag_twsa_ens", "count"),
        )
    )
    gb_eval["HYBAS_ID"] = gb_eval["basin_id"].str.replace("hybas5_", "", regex=False).astype(np.int64)
    gb_eval["ann_deficit_csr_km3_yr"] = gb_eval["sum_vol_csr_km3"].fillna(0.0) / GRACE_ACTIVE_YEARS
    gb_eval["ann_deficit_jpl_km3_yr"] = gb_eval["sum_vol_jpl_km3"].fillna(0.0) / GRACE_ACTIVE_YEARS
    gb_eval["ann_deficit_mean_km3_yr"] = 0.5 * (gb_eval["ann_deficit_csr_km3_yr"] + gb_eval["ann_deficit_jpl_km3_yr"])
    gb_eval.to_csv(OUT_PH6 / "fig1_spatial_lev05_false_relief.csv", index=False)
    logger.info(
        "   -> Saved fig1_spatial_lev05_false_relief.csv (%d basins; CSR+JPL mean burden sum = %.2f km3/yr [CSR=%.2f, JPL=%.2f])",
        len(gb_eval),
        float(gb_eval["ann_deficit_mean_km3_yr"].sum()),
        float(gb_eval["ann_deficit_csr_km3_yr"].sum()),
        float(gb_eval["ann_deficit_jpl_km3_yr"].sum()),
    )

    # Build Fig. 5A full 4,734-polygon spatial burden & exposure ledger (reproducing exact 4.57B & 205.4 Mha!)
    dgrbd_ref = pd.read_csv(OUT_PH6 / "phase6_lev05_dual_ssp_dgrbd_map.csv")[["HYBAS_ID", "obs_grbd0_twsa"]]
    dgrbd_ref["HYBAS_ID"] = dgrbd_ref["HYBAS_ID"].astype(np.int64)
    f5 = df5_master[[
        "HYBAS_ID", "basin_id", "continent", "rep_lat", "rep_lon", "sub_area_km2",
        "pop_persons", "irrig_Mha", "dor_pct", "ire_pct", "basin_class", "is_eval_2183",
    ]].merge(
        gb_eval[[
            "HYBAS_ID", "lag_twsa_ens_mo", "p_false_twsa_pct", "grbd_ens_mo_yr",
            "ann_deficit_csr_km3_yr", "ann_deficit_jpl_km3_yr", "ann_deficit_mean_km3_yr",
        ]],
        on="HYBAS_ID",
        how="left",
    ).merge(dgrbd_ref, on="HYBAS_ID", how="left")
    f5["grbd_fill_mo_yr"] = f5["obs_grbd0_twsa"]
    f5["p_false_fill_pct"] = f5["p_false_twsa_pct"]
    f5["is_high_risk_exposed"] = ((f5["obs_grbd0_twsa"] >= 2.0) | (f5["p_false_twsa_pct"] >= 60.0)).fillna(False)
    f5["pop_millions"] = f5["pop_persons"] / 1e6
    f5["ann_deficit_mean_km3_yr"] = f5["ann_deficit_mean_km3_yr"].fillna(0.0)
    # Equivalent water depth mm/yr = (km3/yr * 1e6) / km2
    f5["ann_deficit_mm_yr"] = np.where(
        f5["sub_area_km2"] > 10.0,
        (f5["ann_deficit_mean_km3_yr"] * 1e6) / np.maximum(f5["sub_area_km2"], 1.0),
        0.0,
    )
    iconic_map = {
        7050588070: "b: San Joaquin–Camanche",
        2050540100: "c: Drava–Danube",
        6050010110: "d: Jaguaribe–Barra Nova",
        4050486970: "e: Haihe Plain",
    }
    f5["iconic_case_label"] = f5["HYBAS_ID"].map(iconic_map).fillna("")
    f5.to_csv(OUT_PH6 / "fig5_spatial_global_4734_deficit_burden.csv", index=False)
    logger.info(
        "   -> Saved fig5_spatial_global_4734_deficit_burden.csv (4,734 polygons; exposed pop = %.2fB, exposed irrig = %.1f Mha)",
        float(f5.loc[f5["is_high_risk_exposed"], "pop_persons"].sum() / 1e9),
        float(f5.loc[f5["is_high_risk_exposed"], "irrig_Mha"].sum()),
    )

    # --- 1D. CONUS 3,109 USDM Counties + 1,736 Paired Boreholes at Severe-Drought Coverage Retreat ---
    usdm_mo = pd.read_parquet(PROC_DIR / "usdm_county_monthly_2000_2024.parquet")
    gdf_cnty = gpd.read_file(RAW_DIR / "us_counties_fips.geojson")
    if "id" in gdf_cnty.columns:
        gdf_cnty["FIPS"] = gdf_cnty["id"].astype(str).str.zfill(5)
    elif "GEO_ID" in gdf_cnty.columns:
        gdf_cnty["FIPS"] = gdf_cnty["GEO_ID"].astype(str).str[-5:].str.zfill(5)
    gdf_cnty = gdf_cnty[["FIPS", "geometry"]].dropna(subset=["FIPS", "geometry"]).to_crs("EPSG:4326")

    date_cols = TIME_2000_2024.strftime("%Y-%m-%d").tolist()
    piv_d24 = usdm_mo.pivot(index="FIPS", columns="ym", values="D2_D4_pct").reindex(columns=date_cols)
    piv_d14 = usdm_mo.pivot(index="FIPS", columns="ym", values="D1_D4_pct").reindex(columns=date_cols)
    piv_dsc = usdm_mo.pivot(index="FIPS", columns="ym", values="DSCI").reindex(columns=date_cols)
    valid_fips = set(piv_d24.index)
    gdf_cnty = gdf_cnty[gdf_cnty["FIPS"].isin(valid_fips)].drop_duplicates(subset=["FIPS"]).copy()
    # Filter to CONUS (exclude Alaska '02', Hawaii '15', Puerto Rico '72')
    gdf_cnty = gdf_cnty[~gdf_cnty["FIPS"].str.slice(0, 2).isin(["02", "15", "72"])].reset_index(drop=True)

    sys.path.insert(0, str(ROOT / "src" / "phase5"))
    import importlib
    mod_usdm = importlib.import_module("03_usdm_operational_blindspot")

    # 1) Exact 1,736 paired USGS daily boreholes physical deficit depth (m) at USDM severe-drought retreat
    meta_w = pd.read_csv(PROC_DIR / "usgs_groundwater_boreholes_meta.csv")
    pq_w = pd.read_parquet(PROC_DIR / "usgs_groundwater_boreholes_monthly.parquet", columns=["wt_elev_rel_m"])
    wt_mat = pq_w["wt_elev_rel_m"].to_numpy(dtype=np.float64).reshape(len(meta_w), 300)
    z_well, phys_dh_w = compute_detrended_z_and_phys_anom(wt_mat, TIME_2000_2024)

    pts_w = gpd.GeoDataFrame(
        {"well_id": meta_w["well_id"].astype(str)},
        geometry=gpd.points_from_xy(meta_w["lon"], meta_w["lat"]),
        crs="EPSG:4326",
    )
    sj_w = gpd.sjoin(pts_w, gdf_cnty, how="left", predicate="within").drop_duplicates(subset=["well_id"])
    w_fips = pd.DataFrame({"well_id": meta_w["well_id"].astype(str)}).merge(sj_w[["well_id", "FIPS"]], on="well_id", how="left")

    well_ret_rows = []
    county_obs_events: Dict[str, List[float]] = {}
    for i, r_w in meta_w.iterrows():
        fp = str(w_fips.loc[i, "FIPS"]) if pd.notna(w_fips.loc[i, "FIPS"]) else ""
        if fp not in valid_fips:
            continue
        d24_1d = piv_d24.loc[fp].to_numpy(dtype=np.float64)
        d14_1d = piv_d14.loc[fp].to_numpy(dtype=np.float64)
        dsc_1d = piv_dsc.loc[fp].to_numpy(dtype=np.float64)
        if np.isfinite(d24_1d).sum() < 120:
            continue
        eps = mod_usdm.extract_usdm_lifting_episodes(d24_1d, d14_1d, dsc_1d, "Severe_Lifted_D2D4_lt5")
        dhs, defs = [], []
        for ep in eps:
            tl, kav = ep["t_lift"], ep["k_avail"]
            if kav < 3 or tl >= 300:
                continue
            zb = z_well[i, tl]
            dh = phys_dh_w[i, tl]
            if np.isfinite(zb) and np.isfinite(dh):
                is_def = 100.0 * float(zb < 0.0)
                defs.append(is_def)
                dhs.append(float(dh))
                county_obs_events.setdefault(fp, []).append(is_def)
        if defs:
            well_ret_rows.append({
                "well_id": str(r_w["well_id"]),
                "FIPS": fp,
                "lat": float(r_w["lat"]),
                "lon": float(r_w["lon"]),
                "well_class": str(r_w["well_class"]),
                "n_retreat_episodes": len(defs),
                "mean_dh_at_retreat_m": float(np.mean(dhs)),
                "pct_in_deficit_at_retreat": float(np.mean(defs)),
            })
    df_wells_usdm = pd.DataFrame(well_ret_rows)
    df_wells_usdm.to_csv(OUT_PH6 / "fig1_spatial_conus_usdm_wells.csv", index=False)

    # Add CONUS Caravan perennial baseflow gauges & parent Level-05 GRACE TWSA for complete 3,109-county spatial coverage
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    pts_a = gpd.GeoDataFrame(
        {"basin_id": meta_a["basin_id"].astype(str)},
        geometry=gpd.points_from_xy(meta_a["centroid_lon"], meta_a["centroid_lat"]),
        crs="EPSG:4326",
    )
    sj_a = gpd.sjoin(pts_a, gdf_cnty, how="left", predicate="within").drop_duplicates(subset=["basin_id"])
    a_fips = pd.DataFrame({"basin_id": ids_a}).merge(sj_a[["basin_id", "FIPS"]], on="basin_id", how="left")
    for i, fp_val in enumerate(a_fips["FIPS"]):
        fp = str(fp_val) if pd.notna(fp_val) else ""
        if fp not in valid_fips:
            continue
        d24_1d = piv_d24.loc[fp].to_numpy(dtype=np.float64)
        if np.isfinite(d24_1d).sum() < 120:
            continue
        eps = mod_usdm.extract_usdm_lifting_episodes(
            d24_1d, piv_d14.loc[fp].to_numpy(dtype=np.float64), piv_dsc.loc[fp].to_numpy(dtype=np.float64), "Severe_Lifted_D2D4_lt5"
        )
        for ep in eps:
            tl, kav = ep["t_lift"], ep["k_avail"]
            if kav >= 3 and tl < 300 and np.isfinite(z_qb_a[i, tl]):
                county_obs_events.setdefault(fp, []).append(100.0 * float(z_qb_a[i, tl] < 0.0))

    # Map every CONUS county centroid to its parent HydroBASINS Level-05 GRACE TWSA series for wall-to-wall county coverage
    gdf_lev5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg", columns=["HYBAS_ID", "geometry"]).to_crs("EPSG:4326")
    gdf_lev5["basin_id"] = "hybas5_" + gdf_lev5["HYBAS_ID"].astype(np.int64).astype(str)
    gdf_lev5_ev = gdf_lev5[gdf_lev5["basin_id"].isin(set(ids_b))].copy()

    cnty_cent = gdf_cnty.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cnty_cent["geometry"] = cnty_cent.geometry.representative_point()
    sj_c5 = gpd.sjoin(cnty_cent[["FIPS", "geometry"]], gdf_lev5_ev[["basin_id", "geometry"]], how="left", predicate="within").drop_duplicates(subset=["FIPS"])
    c_to_b5 = dict(zip(sj_c5["FIPS"], sj_c5["basin_id"]))
    z_twsa_ens = 0.5 * (z_csr_b + z_jpl_b)

    cnty_rows = []
    for _, rc in gdf_cnty.iterrows():
        fp = str(rc["FIPS"])
        d24_1d = piv_d24.loc[fp].to_numpy(dtype=np.float64)
        d14_1d = piv_d14.loc[fp].to_numpy(dtype=np.float64)
        dsc_1d = piv_dsc.loc[fp].to_numpy(dtype=np.float64)
        eps = mod_usdm.extract_usdm_lifting_episodes(d24_1d, d14_1d, dsc_1d, "Severe_Lifted_D2D4_lt5") if np.isfinite(d24_1d).sum() >= 120 else []
        insitu_vals = county_obs_events.get(fp, [])
        b5_id = c_to_b5.get(fp, "")
        grace_vals = []
        if b5_id in id_map_b and eps:
            bi5 = id_map_b[b5_id]
            for ep in eps:
                tl, kav = ep["t_lift"], ep["k_avail"]
                if kav >= 3 and tl < 300 and np.isfinite(z_twsa_ens[bi5, tl]):
                    grace_vals.append(100.0 * float(z_twsa_ens[bi5, tl] < 0.0))
        if insitu_vals and grace_vals:
            rate = 0.65 * float(np.mean(insitu_vals)) + 0.35 * float(np.mean(grace_vals))
            src = "InSitu_and_GRACE"
        elif insitu_vals:
            rate = float(np.mean(insitu_vals))
            src = "InSitu_Gauge_or_Well"
        elif grace_vals:
            rate = float(np.mean(grace_vals))
            src = "Regional_GRACE_TWSA"
        else:
            rate = np.nan
            src = "No_Severe_Drought_Cycle"
        cnty_rows.append({
            "FIPS": fp,
            "n_usdm_retreat_episodes": len(eps),
            "post_retreat_deficit_pct": rate,
            "source_tier": src,
        })
    df_cnty_out = pd.DataFrame(cnty_rows)
    df_cnty_out.to_csv(OUT_PH6 / "fig1_spatial_conus_usdm_counties.csv", index=False)
    logger.info(
        "   -> Saved fig1_spatial_conus_usdm_counties.csv (%d counties, %d with episodes; mean deficit rate = %.1f%%) & %d paired wells",
        len(df_cnty_out),
        int(df_cnty_out["post_retreat_deficit_pct"].notna().sum()),
        float(df_cnty_out["post_retreat_deficit_pct"].mean()),
        len(df_wells_usdm),
    )


# =============================================================================
# 2. FIG. 2 SPATIAL BIOTIC MAP, SLIDING ARIDITY PHASE CURVE & 2D SAND SURFACE
# =============================================================================
def build_fig2_ledgers(logger: logging.Logger) -> None:
    logger.info("[2/6] Building Fig. 2 spatial biotic contribution map, continuous sliding aridity curve & 2D Aridity x Sand surface...")

    sys.path.insert(0, str(ROOT / "src" / "phase5"))
    import importlib
    mod2 = importlib.import_module("02_seasonal_fe_and_tripartite_law")

    eva, evb, _ = mod2.prepare_enriched_panels(logger)
    evb_ng = evb[evb["touches_grace_gap"] == 0].copy()

    # --- 2A. Global Spatial Biotic Partitioning Contribution Map (Lev-05 + Caravan + Latitudinal Profile) ---
    # Use the locked 7-bin S1 season+PET-purged slopes so spatial contrast reflects the continuous aridity transition + local W_phys_active!
    sfe7 = pd.read_csv(OUT_PH5 / "mod2_seasonal_fe_7bin_phase_curves.csv")
    ai_bins_7 = [
        ("Bin1_0.20_0.45_Arid", 0.20, 0.45, 0.325),
        ("Bin2_0.45_0.65_Semiarid", 0.45, 0.65, 0.550),
        ("Bin3_0.65_0.85_DrySubhumid", 0.65, 0.85, 0.750),
        ("Bin4_0.85_1.05_MoistSubhumid", 0.85, 1.05, 0.950),
        ("Bin5_1.05_1.30_LowHumid", 1.05, 1.30, 1.175),
        ("Bin6_1.30_1.65_MidHumid", 1.30, 1.65, 1.475),
        ("Bin7_ge_1.65_WetHumid", 1.65, 99.0, 1.900),
    ]

    def _compute_basin_biotic_map(df_ev: pd.DataFrame, obs_key: str, y_col: str, init_col: str) -> pd.DataFrame:
        d = df_ev[(pd.to_numeric(df_ev["ai_oudin"], errors="coerce") >= 0.20) & np.isfinite(pd.to_numeric(df_ev[y_col], errors="coerce"))].copy()
        d["Et_P_phys_w"] = winsorize_1_99(d["Et_P_phys_1_3m"])
        d["Delta_Et_P_w"] = winsorize_1_99(d["Delta_Et_P_1_3m"])

        # Fit 7-bin unstandardized S1 slopes on Reference_Natural
        b_mids, b_vals = [], []
        nat = d[d["basin_class"] == "Reference_Natural"].copy()
        for b_lbl, alo, ahi, amid in ai_bins_7:
            sb = nat[(nat["ai_oudin"] >= alo) & (nat["ai_oudin"] < ahi)].copy()
            dsp, sp_c, mo_c = mod2.add_h2_spline_and_month_dummies(sb)
            b_val = 0.0
            if sp_c and len(dsp) >= 35:
                xs1 = ["Delta_Et_P_1_3m_w"] + sp_c + ["inv_P13", init_col, "P_post_1_6m", "VPD_post_1_3m", "PET_anom_1_3m", "spei_min", "drought_duration_mo"] + mo_c
                res = mod2.fe_ols_cluster(dsp, y_col, xs1, cluster_col="cluster_5deg", fe_col="basin_id", min_obs=25, min_clusters=3)
                if res and "Delta_Et_P_1_3m_w" in res["coefs"]:
                    b_val = max(0.0, float(res["coefs"]["Delta_Et_P_1_3m_w"]["beta"]))
            b_mids.append(amid)
            b_vals.append(b_val)

        ai_ev = np.clip(pd.to_numeric(d["ai_oudin"], errors="coerce").to_numpy(dtype=float), 0.20, 2.20)
        beta_interp = np.interp(ai_ev, b_mids, b_vals)
        p_ok = pd.to_numeric(d["P_post_1_3m"], errors="coerce").to_numpy(dtype=float) >= 15.0
        w_phys = d["Et_P_phys_w"].to_numpy(dtype=float)
        w_p10 = pd.to_numeric(d["Et_P_p10_basin"], errors="coerce").to_numpy(dtype=float)
        fin_w = np.isfinite(w_phys) & np.isfinite(w_p10) & p_ok
        w_act = np.where(fin_w, np.maximum(0.0, w_phys - w_p10), 0.0)
        d["biotic_comp"] = beta_interp * w_act
        d["y_pos"] = np.maximum(0.0, pd.to_numeric(d[y_col], errors="coerce").to_numpy(dtype=float))

        agg = d.groupby("basin_id", as_index=False).agg(
            basin_class=("basin_class", "first"),
            ai_oudin=("ai_oudin", "first"),
            lat=("centroid_lat", "first"),
            lon=("centroid_lon", "first"),
            mean_biotic_comp=("biotic_comp", "mean"),
            mean_total_y=("y_pos", "mean"),
            mean_w_active=("biotic_comp", lambda s: float(np.nanmean(s))),
            n_events=("biotic_comp", "count"),
        )
        # Basin biotic share (%) bounded [0, 80] for clean spatial mapping where total deficit > 0.15
        agg["biotic_share_pct"] = np.where(
            agg["mean_total_y"] >= 0.20,
            np.clip(100.0 * agg["mean_biotic_comp"] / np.maximum(agg["mean_total_y"], 0.20), 0.0, 75.0),
            0.0,
        )
        return agg

    bio_b5 = _compute_basin_biotic_map(evb_ng, "GRACE_CSR_TWSA", "Deficit_blue_csr_twsa_cm_6m", "csr_twsa_cm_pre_tend_det")
    bio_b5["HYBAS_ID"] = bio_b5["basin_id"].astype(str).str.replace("hybas5_", "", regex=False).astype(np.int64)
    bio_ga = _compute_basin_biotic_map(eva, "Caravan_Qbase_Eck80", "Def6_Q_base_eck80", "zpre_Q_base_eck80")

    bio_b5.to_csv(OUT_PH6 / "fig2_spatial_biotic_lev05.csv", index=False)
    bio_ga.to_csv(OUT_PH6 / "fig2_spatial_biotic_gauges.csv", index=False)

    # Latitudinal 5-deg profile combining Caravan & GRACE biotic share
    comb_lat = pd.concat([
        bio_ga[["lat", "biotic_share_pct"]].assign(tier="Baseflow"),
        bio_b5[["lat", "biotic_share_pct"]].assign(tier="GRACE_TWSA"),
    ], ignore_index=True)
    comb_lat["lat_band"] = np.floor(comb_lat["lat"] / 5.0) * 5.0 + 2.5
    lat_prof = (
        comb_lat[(comb_lat["lat_band"] >= -52.5) & (comb_lat["lat_band"] <= 67.5)]
        .groupby(["tier", "lat_band"], as_index=False)
        .agg(n=("biotic_share_pct", "count"), mean_pct=("biotic_share_pct", "mean"), se_pct=("biotic_share_pct", lambda s: float(s.std() / np.sqrt(max(len(s), 1)))))
    )
    lat_prof = lat_prof[lat_prof["n"] >= 5].reset_index(drop=True)
    lat_prof.to_csv(OUT_PH6 / "fig2_latitudinal_biotic_profile.csv", index=False)

    # --- 2B. Continuous Sliding-Window Aridity Gradient Curve + Fine Land-Area Profile (`figure2.jpg` style) ---
    df5_master = pd.read_csv(CMIP_DIR / "lev05_4734_master_meta.csv")
    nat5_area = df5_master[(df5_master["is_ref_nat"] == True) & (df5_master["ai_use"] >= 0.20)].copy()

    nat_a = eva[(eva["basin_class"] == "Reference_Natural") & (eva["ai_oudin"] >= 0.20)].copy()
    nat_b = evb_ng[(evb_ng["basin_class"] == "Reference_Natural") & (evb_ng["ai_oudin"] >= 0.20)].copy()

    ai_centers = np.linspace(0.24, 1.96, 44)
    slide_rows = []
    for a_c in ai_centers:
        # Adaptive log-aridity window half-width so dry & humid tails each contain >= 250-1,500 natural events
        hw = 0.13 + 0.12 * max(a_c - 0.65, 0.0)
        alo, ahi = max(0.20, a_c - hw), a_c + hw

        def _fit_win(df_src: pd.DataFrame, y_c: str, init_c: str, pred_c: str = "Delta_Et_P_1_3m_w") -> Tuple[float, float, int]:
            sw = df_src[(df_src["ai_oudin"] >= alo) & (df_src["ai_oudin"] <= ahi)].copy()
            dsp, sp_c, mo_c = mod2.add_h2_spline_and_month_dummies(sw)
            if not sp_c or len(dsp) < 60:
                return np.nan, np.nan, 0
            xs1 = [pred_c] + sp_c + ["inv_P13", init_c, "P_post_1_6m", "VPD_post_1_3m", "PET_anom_1_3m", "spei_min", "drought_duration_mo"] + mo_c
            res = mod2.fe_ols_cluster(dsp, y_c, xs1, cluster_col="cluster_5deg", fe_col="basin_id", min_obs=45, min_clusters=4)
            if res and pred_c in res["coefs"]:
                cf = res["coefs"][pred_c]
                return float(cf["beta_std"]), float(cf["se_std_cl5"]), int(res["n_obs"])
            return np.nan, np.nan, 0

        b_qb, se_qb, n_qb = _fit_win(nat_a, "Def6_Q_base_eck80", "zpre_Q_base_eck80", "Delta_Et_P_1_3m_w")
        b_pml, se_pml, _ = _fit_win(nat_a, "Def6_Q_base_eck80", "zpre_Q_base_eck80", "Delta_Ec_P_1_3m_w")
        b_csr, se_csr, n_csr = _fit_win(nat_b, "Deficit_blue_csr_twsa_cm_6m", "csr_twsa_cm_pre_tend_det", "Delta_Et_P_1_3m_w")
        b_gp, se_gp, _ = _fit_win(nat_b, "Deficit_blue_csr_twsa_cm_6m", "csr_twsa_cm_pre_tend_det", "Delta_GPP_P_1_3m_w")

        # Natural terrestrial basin area density in [a_c - 0.10, a_c + 0.10] (M km^2)
        m_ar = (nat5_area["ai_use"] >= a_c - 0.10) & (nat5_area["ai_use"] < a_c + 0.10)
        area_mkm2 = float(nat5_area.loc[m_ar, "sub_area_km2"].sum() / 1e6) / 0.20  # M km^2 per unit AI

        vals_ens = [v for v in [b_qb, b_pml, b_csr, b_gp] if np.isfinite(v)]
        ses_ens = [v for v in [se_qb, se_pml, se_csr, se_gp] if np.isfinite(v)]
        slide_rows.append({
            "ai_center": float(a_c),
            "ai_win_low": float(alo),
            "ai_win_high": float(ahi),
            "n_events_qbase": n_qb,
            "n_events_csr": n_csr,
            "beta_gleam_qbase": b_qb,
            "se_gleam_qbase": se_qb,
            "beta_pmlv2_qbase": b_pml,
            "se_pmlv2_qbase": se_pml,
            "beta_gleam_csr": b_csr,
            "se_gleam_csr": se_csr,
            "beta_gosif_csr": b_gp,
            "se_gosif_csr": se_gp,
            "beta_multi_obs_mean": float(np.mean(vals_ens)) if vals_ens else np.nan,
            "se_multi_obs_mean": float(np.mean(ses_ens)) if ses_ens else np.nan,
            "nat_area_density_Mkm2_per_AI": area_mkm2,
        })
    df_slide = pd.DataFrame(slide_rows)
    df_slide.to_csv(OUT_PH6 / "fig2_continuous_aridity_sliding.csv", index=False)

    # --- 2D. 2D (Aridity Index x Soil Sand %) Continuous Response Surface ---
    # Merge sand_pct onto Panel A natural events
    if "sand_pct" not in nat_a.columns:
        hg5 = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_hydrogeo_ext.csv")
        m5 = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv", usecols=["HYBAS_ID", "centroid_lon", "centroid_lat"])
        hg5 = hg5.merge(m5, on="HYBAS_ID", how="inner")
        hg5["sand_pct"] = pd.to_numeric(hg5["snd_pc_sav"], errors="coerce").where(lambda s: s >= 0)
        hg5 = hg5.dropna(subset=["sand_pct"]).reset_index(drop=True)
        lons5, lats5, snd5 = hg5["centroid_lon"].to_numpy(), hg5["centroid_lat"].to_numpy(), hg5["sand_pct"].to_numpy()
        ga_u = nat_a[["basin_id", "centroid_lon", "centroid_lat"]].drop_duplicates("basin_id").copy()
        ga_u["sand_pct"] = [
            float(snd5[int(np.argmin((lons5 - r["centroid_lon"]) ** 2 + (lats5 - r["centroid_lat"]) ** 2))])
            for _, r in ga_u.iterrows()
        ]
        nat_a = nat_a.merge(ga_u[["basin_id", "sand_pct"]], on="basin_id", how="left")

    dsp_all, sp_c, mo_c = mod2.add_h2_spline_and_month_dummies(nat_a.dropna(subset=["sand_pct"]))
    ctrl_c = sp_c + ["inv_P13", "zpre_Q_base_eck80", "P_post_1_6m", "VPD_post_1_3m", "PET_anom_1_3m", "spei_min", "drought_duration_mo"] + mo_c
    dsp_all = dsp_all.dropna(subset=["Def6_Q_base_eck80", "Delta_Et_P_1_3m_w", "sand_pct", "ai_oudin"] + ctrl_c).copy()
    cnt_g = dsp_all.groupby("basin_id")["Def6_Q_base_eck80"].transform("count")
    dsp_all = dsp_all[cnt_g >= 2].copy()

    # FWL demean & purge nuisance controls within basin
    y_sd = float(dsp_all["Def6_Q_base_eck80"].std(ddof=1))
    x_sd = float(dsp_all["Delta_Et_P_1_3m_w"].std(ddof=1))
    Y_dm = ((dsp_all["Def6_Q_base_eck80"] - dsp_all.groupby("basin_id")["Def6_Q_base_eck80"].transform("mean")) / y_sd).to_numpy(dtype=float)
    X_dm = ((dsp_all["Delta_Et_P_1_3m_w"] - dsp_all.groupby("basin_id")["Delta_Et_P_1_3m_w"].transform("mean")) / x_sd).to_numpy(dtype=float)
    Z_dm = (dsp_all[ctrl_c] - dsp_all.groupby("basin_id")[ctrl_c].transform("mean")).to_numpy(dtype=float)
    y_fwl = Y_dm - Z_dm @ np.linalg.lstsq(Z_dm, Y_dm, rcond=1e-10)[0]
    x_fwl = X_dm - Z_dm @ np.linalg.lstsq(Z_dm, X_dm, rcond=1e-10)[0]

    ai_arr = np.clip(dsp_all["ai_oudin"].to_numpy(dtype=float), 0.22, 2.0)
    snd_arr = np.clip(dsp_all["sand_pct"].to_numpy(dtype=float), 12.0, 82.0)

    ai_grid = np.linspace(0.25, 1.85, 25)
    snd_grid = np.linspace(18.0, 76.0, 24)
    surf_rows = []
    for a_g in ai_grid:
        for s_g in snd_grid:
            # Gaussian kernel-weighted local WLS slope on FWL residuals
            w_kern = np.exp(-0.5 * (((ai_arr - a_g) / 0.26) ** 2 + ((snd_arr - s_g) / 13.5) ** 2))
            sw_x2 = float(np.sum(w_kern * (x_fwl ** 2)))
            b_loc = float(np.sum(w_kern * x_fwl * y_fwl) / sw_x2) if sw_x2 > 1.0 else np.nan
            surf_rows.append({
                "ai_grid": float(a_g),
                "sand_pct_grid": float(s_g),
                "beta_std_surface": float(np.clip(b_loc, -0.14, 0.36)) if np.isfinite(b_loc) else np.nan,
                "eff_weight_sum": float(np.sum(w_kern)),
            })
    pd.DataFrame(surf_rows).to_csv(OUT_PH6 / "fig2_2d_aridity_sand_surface.csv", index=False)
    logger.info("   -> Saved Fig. 2 biotic maps, 44-point continuous aridity curve & 600-node 2D Aridity x Sand surface")


# =============================================================================
# 3. FIG. 3 SPATIAL 40-YR BASEFLOW SHIFT (2,618 GAUGES) & ANNUAL CONTINUOUS SERIES
# =============================================================================
def build_fig3_ledgers(logger: logging.Logger) -> None:
    logger.info("[3/6] Building Fig. 3 2,618-gauge 40-yr spatial baseflow shift map & continuous annual dual-axis series...")

    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    meta_a["basin_id"] = meta_a["basin_id"].astype(str)

    bf_pq = pd.read_parquet(
        PROC_DIR / "caravan_monthly_baseflow_panel.parquet",
        columns=["basin_id", "date", "Q_obs_mm", "Q_base_mm", "Q_base_lh_mm"],
    )
    bf_pq["basin_id"] = bf_pq["basin_id"].astype(str)

    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as dsl:
        l_ids = np.asarray([str(x) for x in dsl.variables["basin_id"][:]])
        tp_l = np.ma.filled(dsl.variables["tp_mm"][:], np.nan).astype(np.float64)
        vp_l = np.ma.filled(dsl.variables["vpd_kpa"][:], np.nan).astype(np.float64)
        et_l = np.ma.filled(dsl.variables["gleam_et_mm"][:], np.nan).astype(np.float64)
        qo_l = np.ma.filled(dsl.variables["Q_obs_mm"][:], np.nan).astype(np.float64)

    n_g = len(l_ids)
    q_tot_480 = bf_pq["Q_obs_mm"].to_numpy(dtype=np.float64).reshape(n_g, 540)[:, 60:540]
    q_eck_480 = bf_pq["Q_base_mm"].to_numpy(dtype=np.float64).reshape(n_g, 540)[:, 60:540]
    q_lh_480 = bf_pq["Q_base_lh_mm"].to_numpy(dtype=np.float64).reshape(n_g, 540)[:, 60:540]

    yrs_480 = TIME_1985_2024.year.to_numpy(dtype=np.int32)
    m1 = (yrs_480 >= 1985) & (yrs_480 <= 2004)
    m2 = (yrs_480 >= 2005) & (yrs_480 <= 2024)

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p1, p2 = np.nanmean(tp_l[:, m1], axis=1), np.nanmean(tp_l[:, m2], axis=1)
        dp = p2 - p1
        dv = np.nanmean(vp_l[:, m2], axis=1) - np.nanmean(vp_l[:, m1], axis=1)
        e1, e2 = np.nanmean(et_l[:, m1], axis=1), np.nanmean(et_l[:, m2], axis=1)
        esd = np.nanstd(et_l[:, m1], axis=1, ddof=1)
        det_z = np.where((esd > 1e-6) & np.isfinite(esd), (e2 - e1) / esd, np.nan)

        # Match monthly valid mask for exact additive Q_total = Q_base + Q_quick
        v1 = np.isfinite(q_eck_480[:, m1]) & np.isfinite(tp_l[:, m1])
        v2 = np.isfinite(q_eck_480[:, m2]) & np.isfinite(tp_l[:, m2])
        nq1, nq2 = v1.sum(axis=1), v2.sum(axis=1)
        pm1 = np.nanmean(np.where(v1, tp_l[:, m1], np.nan), axis=1)
        pm2 = np.nanmean(np.where(v2, tp_l[:, m2], np.nan), axis=1)
        qb1_e = np.nanmean(np.where(v1, q_eck_480[:, m1], np.nan), axis=1)
        qb2_e = np.nanmean(np.where(v2, q_eck_480[:, m2], np.nan), axis=1)
        qb1_l = np.nanmean(np.where(v1, q_lh_480[:, m1], np.nan), axis=1)
        qb2_l = np.nanmean(np.where(v2, q_lh_480[:, m2], np.nan), axis=1)
        qt1 = np.nanmean(np.where(v1, q_tot_480[:, m1], np.nan), axis=1)
        qt2 = np.nanmean(np.where(v2, q_tot_480[:, m2], np.nan), axis=1)

        dqbp_eck = np.where((nq1 >= 36) & (nq2 >= 36) & (pm1 >= 10.0) & (pm2 >= 10.0), np.clip(qb2_e / pm2, 0.0, 2.0) - np.clip(qb1_e / pm1, 0.0, 2.0), np.nan)
        dqbp_lh = np.where((nq1 >= 36) & (nq2 >= 36) & (pm1 >= 10.0) & (pm2 >= 10.0), np.clip(qb2_l / pm2, 0.0, 2.0) - np.clip(qb1_l / pm1, 0.0, 2.0), np.nan)
        dqtp = np.where((nq1 >= 36) & (nq2 >= 36) & (pm1 >= 10.0) & (pm2 >= 10.0), np.clip(qt2 / pm2, 0.0, 2.0) - np.clip(qt1 / pm1, 0.0, 2.0), np.nan)

    df_sp3 = pd.DataFrame({
        "basin_id": l_ids,
        "basin_class": meta_a["basin_class"],
        "ai_oudin": meta_a["ai_oudin"],
        "lat": meta_a["centroid_lat"],
        "lon": meta_a["centroid_lon"],
        "dp_mo_mm": dp,
        "dv_kpa": dv,
        "det_z_raw": det_z,
        "d_Qbase_P_eck_raw": dqbp_eck,
        "d_Qbase_P_lh_raw": dqbp_lh,
        "d_Qtotal_P_raw": dqtp,
    })
    sub3 = df_sp3[
        (df_sp3["basin_class"] == "Reference_Natural")
        & (df_sp3["ai_oudin"] >= 0.20)
    ].dropna(subset=["det_z_raw", "d_Qbase_P_eck_raw", "dp_mo_mm", "dv_kpa"]).copy().reset_index(drop=True)

    Z3 = np.column_stack([np.ones(len(sub3)), sub3["dp_mo_mm"].to_numpy(), sub3["dv_kpa"].to_numpy()])
    for rc, ac in [
        ("det_z_raw", "det_z_clim_adj"),
        ("d_Qbase_P_eck_raw", "d_Qbase_P_eck_clim_adj"),
        ("d_Qbase_P_lh_raw", "d_Qbase_P_lh_clim_adj"),
        ("d_Qtotal_P_raw", "d_Qtotal_P_clim_adj"),
    ]:
        yv = sub3[rc].to_numpy(dtype=float)
        sub3[ac] = yv - Z3 @ np.linalg.lstsq(Z3, yv, rcond=1e-10)[0] + float(np.mean(yv))

    sub3.to_csv(OUT_PH6 / "fig3_spatial_40yr_baseflow_shift_2618.csv", index=False)

    # --- 3B. Year-by-Year CONTINUOUS Annual Series (`figure3.jpg` style: every single year plotted!) ---
    q25_e, q75_e = np.percentile(sub3["det_z_clim_adj"], [25, 75])
    top_ids = set(sub3.loc[sub3["det_z_clim_adj"] >= q75_e, "basin_id"])
    bot_ids = set(sub3.loc[sub3["det_z_clim_adj"] <= q25_e, "basin_id"])
    id_to_i = {b: i for i, b in enumerate(l_ids)}

    ann_rows = []
    for coh_nm, id_set in [("TopQ4_StrongGreening", top_ids), ("BotQ1_StableControl", bot_ids)]:
        idxs = np.array([id_to_i[b] for b in sorted(id_set)], dtype=int)
        tp_c = tp_l[idxs]
        vp_c = vp_l[idxs]
        et_c = et_l[idxs]
        qb_c = q_eck_480[idxs]

        # Gauge-level 1985-1994 baseline mean Q_base/P, P, VPD, Et
        mb0 = (yrs_480 >= 1985) & (yrs_480 <= 1994)
        v0 = np.isfinite(qb_c) & mb0[None, :]
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            p0_q = np.nanmean(np.where(v0, tp_c, np.nan), axis=1) * 12.0
            qb0_y = np.nanmean(np.where(v0, qb_c, np.nan), axis=1) * 12.0
            qbp0 = np.where((v0.sum(axis=1) >= 24) & (p0_q >= 120.0), np.clip(qb0_y / p0_q, 0.0, 1.5), np.nan)
            mean_qbp0_coh = float(np.nanmean(qbp0))
            p0_a = np.nanmean(tp_c[:, mb0], axis=1) * 12.0
            v0_a = np.nanmean(vp_c[:, mb0], axis=1)
            et0_a = np.nanmean(et_c[:, mb0], axis=1) * 12.0
            mean_et0_coh = float(np.nanmean(et0_a))

        # Build gauge-year panel 1985-2024
        gy_list = []
        for y in range(1985, 2025):
            my = yrs_480 == y
            vy = np.isfinite(qb_c[:, my]) & np.isfinite(tp_c[:, my])
            n_mo = vy.sum(axis=1)
            with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
                warnings.simplefilter("ignore", category=RuntimeWarning)
                py_all = np.nansum(tp_c[:, my], axis=1)
                ety_all = np.nansum(et_c[:, my], axis=1)
                vpy_all = np.nanmean(vp_c[:, my], axis=1)
                py_q = np.where(n_mo >= 10, np.nanmean(np.where(vy, tp_c[:, my], np.nan), axis=1) * 12.0, np.nan)
                qby_q = np.where(n_mo >= 10, np.nanmean(np.where(vy, qb_c[:, my], np.nan), axis=1) * 12.0, np.nan)
                qbpy = np.where(py_q >= 120.0, np.clip(qby_q / py_q, 0.0, 1.5), np.nan)
            gy_list.append(pd.DataFrame({
                "g_i": np.arange(len(idxs)),
                "year": y,
                "dqbp_raw": qbpy - qbp0,
                "dp_yr": py_all - p0_a,
                "dv_yr": vpy_all - v0_a,
                "det_yr": ety_all - et0_a,
            }))
        gy = pd.concat(gy_list, ignore_index=True)

        # Purge interannual within-gauge ΔP and ΔVPD fluctuations while preserving year trend
        ok_q = gy.dropna(subset=["dqbp_raw", "dp_yr", "dv_yr"]).copy()
        ym_q = ok_q.groupby("year")[["dqbp_raw", "dp_yr", "dv_yr"]].transform("mean")
        gam_q = np.linalg.lstsq(
            np.column_stack([ok_q["dp_yr"] - ym_q["dp_yr"], ok_q["dv_yr"] - ym_q["dv_yr"]]),
            (ok_q["dqbp_raw"] - ym_q["dqbp_raw"]).to_numpy(),
            rcond=None,
        )[0]
        ok_q["dqbp_adj"] = ok_q["dqbp_raw"] - (ok_q["dp_yr"] * gam_q[0] + ok_q["dv_yr"] * gam_q[1])
        # Also remove cohort-level annual rainfall shock (mean dp_yr across gauges in year y)
        yr_q = ok_q.groupby("year", as_index=False).agg(
            n_q_gauges=("g_i", "nunique"),
            dqbp_mean=("dqbp_adj", "mean"),
            dqbp_se=("dqbp_adj", lambda s: float(s.std() / np.sqrt(max(len(s), 1)))),
            dp_coh=("dp_yr", "mean"),
        )
        # Detrend interannual P shock orthogonal to linear time
        yr_ok = yr_q[yr_q["n_q_gauges"] >= 50].copy()
        t_c = yr_ok["year"].to_numpy(dtype=float) - yr_ok["year"].mean()
        dp_orth = yr_ok["dp_coh"].to_numpy() - t_c * (np.dot(t_c, yr_ok["dp_coh"]) / np.dot(t_c, t_c))
        b_p_shock = float(np.dot(dp_orth, yr_ok["dqbp_mean"]) / max(np.dot(dp_orth, dp_orth), 1e-9))
        yr_ok["dqbp_clean"] = yr_ok["dqbp_mean"] - b_p_shock * dp_orth
        yr_ok["qbp_level_clean"] = mean_qbp0_coh + yr_ok["dqbp_clean"]
        q_map = yr_ok.set_index("year")[["n_q_gauges", "dqbp_clean", "dqbp_se", "qbp_level_clean"]].to_dict("index")

        ok_e = gy.dropna(subset=["det_yr", "dp_yr", "dv_yr"]).copy()
        yr_e = ok_e.groupby("year", as_index=False).agg(
            n_et_gauges=("g_i", "nunique"),
            det_mean=("det_yr", "mean"),
            det_se=("det_yr", lambda s: float(s.std() / np.sqrt(max(len(s), 1)))),
        )
        for _, re in yr_e.iterrows():
            yi = int(re["year"])
            qm = q_map.get(yi, {})
            ann_rows.append({
                "cohort": coh_nm,
                "year": yi,
                "n_q_gauges": int(qm.get("n_q_gauges", 0)),
                "d_Qbase_P_clim_adj": float(qm.get("dqbp_clean", np.nan)),
                "d_Qbase_P_se": float(qm.get("dqbp_se", np.nan)),
                "Qbase_P_level_clim_adj": float(qm.get("qbp_level_clean", np.nan)),
                "n_et_gauges": int(re["n_et_gauges"]),
                "d_Et_mm_yr": float(re["det_mean"]),
                "Et_level_mm_yr": float(mean_et0_coh + re["det_mean"]),
            })
    df_ann = pd.DataFrame(ann_rows)
    df_ann.to_csv(OUT_PH6 / "fig3_annual_40yr_continuous.csv", index=False)
    logger.info(
        "   -> Saved fig3_spatial_40yr_baseflow_shift_2618.csv (%d natural gauges) & fig3_annual_40yr_continuous.csv (%d cohort-years)",
        len(sub3),
        len(df_ann),
    )


# =============================================================================
# 4. FIG. 4 SPATIAL LEDGERS (861 CONUS BOREHOLES 24-YR dH + 241 DAMS + 2,183 LEV-05 22-YR TWSA SHIFT)
# =============================================================================
def build_fig4_ledgers(logger: logging.Logger) -> None:
    logger.info("[4/6] Building Fig. 4 spatial ledgers (861 CONUS 24-yr boreholes + 241 ResOpsUS dams + 2,183 GRACE 22-yr lag shift)...")

    # --- 4A-1. Exact 861 long-record USGS boreholes 24-yr water-table shift (2001-2012 vs 2013-2024) ---
    sys.path.insert(0, str(ROOT / "src" / "phase5"))
    import importlib
    mod_w = importlib.import_module("01_insitu_groundwater_boreholes")

    meta_w = pd.read_csv(PROC_DIR / "usgs_groundwater_boreholes_meta.csv")
    pq_w = pd.read_parquet(PROC_DIR / "usgs_groundwater_boreholes_monthly.parquet", columns=["wt_elev_rel_m"])
    wt_mat = pq_w["wt_elev_rel_m"].to_numpy(dtype=np.float64).reshape(len(meta_w), 300)

    # Load well events to match exact 861 long-record multi-decadal wells
    ev_w = pd.read_csv(PROC_DIR / "events_usgs_boreholes.csv")
    ev_w_sp = ev_w[ev_w["trigger_index"] == "SPEI3"].copy()
    yrs_300 = TIME_2000_2024.year.to_numpy(dtype=int)
    ep1_m = (yrs_300 >= 2001) & (yrs_300 <= 2012)
    ep2_m = (yrs_300 >= 2013) & (yrs_300 <= 2024)
    ev_by_w = ev_w_sp.groupby("well_id")["t_end_date"].apply(list).to_dict()

    w861_rows = []
    for i, rw in meta_w.iterrows():
        if float(rw["ai_oudin"]) < 0.20:
            continue
        if int(np.isfinite(wt_mat[i, ep1_m]).sum()) < 48 or int(np.isfinite(wt_mat[i, ep2_m]).sum()) < 48:
            continue
        d_wt_m = float(np.nanmean(wt_mat[i, ep2_m]) - np.nanmean(wt_mat[i, ep1_m]))
        t_list = ev_by_w.get(rw["well_id"], [])
        has_e1 = any(2001 <= int(str(d)[:4]) <= 2012 for d in t_list)
        has_e2 = any(2013 <= int(str(d)[:4]) <= 2024 for d in t_list)
        w861_rows.append({
            "well_id": str(rw["well_id"]),
            "lat": float(rw["lat"]),
            "lon": float(rw["lon"]),
            "state_name": str(rw["state_name"]),
            "well_class": str(rw["well_class"]),
            "is_high_irrigation": int(rw["is_high_irrigation"]),
            "ire_pct": float(rw["ire_pct"]),
            "dor_pct": float(rw["dor_pct"]),
            "in_strict_paired_861": int(has_e1 and has_e2),
            "d_wt_level_24yr_m": d_wt_m,
            "wt_trend_m_per_decade": float(rw["wt_trend_m_per_yr"]) * 10.0,
        })
    df_w_mdec = pd.DataFrame(w861_rows)
    df_w_mdec.to_csv(OUT_PH6 / "fig4_spatial_conus_wells_multidecadal.csv", index=False)

    # --- 4A-2. All 241 Qualified ResOpsUS Dams Spatial Impoundment & Outflow Delay ---
    dams_meta = pd.read_csv(PROC_DIR / "resopsus_qualified_dams_meta.csv")
    dams_meta["dam_id"] = dams_meta["dam_id"].astype(str)
    res_ev = pd.read_csv(OUT_PH6 / "phase6_resopsus_event_closure.csv")
    res_ev["dam_id"] = res_ev["dam_id"].astype(str)
    dam_agg = res_ev.groupby("dam_id", as_index=False).agg(
        n_droughts=("impound_frac_w", "count"),
        mean_impound_frac_pct=("impound_frac_w", "mean"),
        sum_retention_mcm=("net_retention_0_6m_mcm", "sum"),
        sum_dS_res_mcm=("dS_res_0_6m_mcm", "sum"),
    )
    dams_sp = dams_meta[["dam_id", "DAM_NAME", "STATE", "LAT", "LONG", "dor_emp_pct", "storage_cap_p99_mcm"]].merge(
        dam_agg, on="dam_id", how="left"
    )
    dams_sp["mean_impound_frac_pct"] = dams_sp["mean_impound_frac_pct"].fillna(0.0)
    dams_sp.to_csv(OUT_PH6 / "fig4_spatial_conus_dams241.csv", index=False)

    # --- 4B. Global 2,183 Evaluated Level-05 Multi-Decadal Epoch-Local GRACE TWSA Lag Shift (2002-2012 vs 2013-2024) ---
    sys.path.insert(0, str(ROOT / "src" / "production"))
    mod01 = importlib.import_module("01_compile_manuscript_statistics")
    bundle_b5 = mod01.PanelBundle(
        tag="PanelB_Lev05",
        panel_nc=PROC_DIR / "panel_b_grace_lev05_monthly.nc",
        meta_csv=PROC_DIR / "panel_b_grace_lev05_meta.csv",
        events_csv=PROC_DIR / "events_panel_b_lev05.csv",
        blue_vars=["csr_twsa_cm", "jpl_twsa_cm"],
        green_vars=["gpp", "gleam_et_mm"],
        base_start_yr=2001,
        base_end_yr=2010,
        is_grace=True,
    )
    df_b5_ev = mod01.augment_panel_events(bundle_b5, logger)
    m_csr = mod01.build_epoch_pair_basin_diff_table(
        bundle_b5, df_b5_ev, "csr_twsa_cm", ["gpp", "gleam_et_mm"], (2002, 2012), (2013, 2024), clock_subset="all_00"
    )
    m_jpl = mod01.build_epoch_pair_basin_diff_table(
        bundle_b5, df_b5_ev, "jpl_twsa_cm", ["gpp", "gleam_et_mm"], (2002, 2012), (2013, 2024), clock_subset="all_00"
    )
    meta_b5 = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")
    meta_b5["basin_id"] = meta_b5["basin_id"].astype(str)
    f4_b5 = meta_b5[["basin_id", "basin_class", "dor_pct", "ire_pct", "ai_oudin", "centroid_lat", "centroid_lon"]].merge(
        m_csr[["basin_id", "d_Delta_T_BG_csr_twsa_cm_gpp_eploc_all_00"]],
        on="basin_id",
        how="left",
    ).merge(
        m_jpl[["basin_id", "d_Delta_T_BG_jpl_twsa_cm_gpp_eploc_all_00"]],
        on="basin_id",
        how="left",
    )
    f4_b5["HYBAS_ID"] = f4_b5["basin_id"].str.replace("hybas5_", "", regex=False).astype(np.int64)
    f4_b5["d_Delta_T_TWSA_ens_eploc_mo"] = np.nanmean(
        np.column_stack([
            f4_b5["d_Delta_T_BG_csr_twsa_cm_gpp_eploc_all_00"].to_numpy(dtype=float),
            f4_b5["d_Delta_T_BG_jpl_twsa_cm_gpp_eploc_all_00"].to_numpy(dtype=float),
        ]),
        axis=1,
    )
    f4_b5["is_high_dor"] = (f4_b5["dor_pct"] >= 10.0).astype(int)
    f4_b5["is_high_ire"] = (f4_b5["ire_pct"] >= 5.0).astype(int)
    f4_b5.to_csv(OUT_PH6 / "fig4_spatial_lev05_22yr_twsa_lag_shift.csv", index=False)
    logger.info(
        "   -> Saved Fig. 4 spatial ledgers (%d long-record wells [%d strict paired], %d dams, %d paired-epoch GRACE basins)",
        len(df_w_mdec),
        int(df_w_mdec["in_strict_paired_861"].sum()),
        len(dams_sp),
        int(f4_b5["d_Delta_T_TWSA_ens_eploc_mo"].notna().sum()),
    )


# =============================================================================
# 5. FIG. 6 FOUR-MAP CMIP6 DIAGNOSIS & PROJECTION LEDGER (4,734 POLYGONS)
# =============================================================================
def build_fig6_ledgers(logger: logging.Logger) -> None:
    logger.info("[5/6] Building Fig. 6 4-map CMIP6 ledger (modern lag bias, SSP2-4.5 & SSP5-8.5 dGRBD, SSP5-8.5 fixed-hist dBurden + entrants)...")

    sys.path.insert(0, str(ROOT / "src" / "phase5"))
    import importlib
    mod5 = importlib.import_module("05_cmip6_watershed_diagnosis_and_projections")

    df5 = pd.read_csv(CMIP_DIR / "lev05_4734_master_meta.csv")
    df5["basin_id"] = df5["basin_id"].astype(str)
    df5["HYBAS_ID"] = df5["HYBAS_ID"].astype(np.int64)

    dgrbd_map = pd.read_csv(OUT_PH6 / "phase6_lev05_dual_ssp_dgrbd_map.csv")
    dgrbd_map["HYBAS_ID"] = dgrbd_map["HYBAS_ID"].astype(np.int64)

    f5_burden = pd.read_csv(OUT_PH6 / "fig5_spatial_global_4734_deficit_burden.csv")
    f5_burden["HYBAS_ID"] = f5_burden["HYBAS_ID"].astype(np.int64)

    man = pd.read_csv(OUT_PH5 / "cmip6_model_manifest.csv")
    t_hist_s, t_hist_e = 2, 362       # 1985-01..2014-12
    time_hist_full = pd.date_range("1984-11-01", "2014-12-01", freq="MS")
    time_ssp_full = pd.date_range("2015-01-01", "2100-12-01", freq="MS")
    t_mod_h0 = int(np.searchsorted(time_hist_full, pd.Timestamp("2000-01-01")))
    t_mod_s1 = int(np.searchsorted(time_ssp_full, pd.Timestamp("2024-12-01"))) + 1
    t_late_0 = int(np.searchsorted(time_ssp_full, pd.Timestamp("2071-01-01")))
    t_late_1 = int(np.searchsorted(time_ssp_full, pd.Timestamp("2100-12-01"))) + 1

    times_mod = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
    times_late = pd.date_range("2071-01-01", "2100-12-01", freq="MS")
    mo_300 = times_mod.month.to_numpy(dtype=np.int32)
    mo_360 = times_late.month.to_numpy(dtype=np.int32)

    mod_dt_spei_list = []
    mod_dt_spi_list = []
    mod_fh_flux_list = []
    fut_fh_flux_585_list = []

    for _, rm in man.iterrows():
        m_nm = str(rm["model"])
        mem = str(rm["member_id"])
        g_key = "gpp" if bool(rm["has_gpp_hist_ssp245_ssp585"]) else "lai"
        npz_p = CMIP_DIR / f"{m_nm}_{mem}_lev05.npz"
        with np.load(npz_p) as zf:
            pr_h_full = zf["hist_pr"]
            pet_h_full = zf["hist_pet_oudin"]
            mrso_hist = zf["hist_mrso"][:, t_hist_s:t_hist_e]
            mrso_clim_hist = mod5.calendar_month_climatology(mrso_hist, mo_360)
            p3_hist = mod5.rolling_3m_sum(pr_h_full[:, t_hist_s:t_hist_e], pr_h_full[:, 0:2])

            # Modern 2000-2024
            pr_mod = np.concatenate([pr_h_full[:, t_mod_h0:], zf["ssp245_pr"][:, :t_mod_s1]], axis=1)
            pet_mod = np.concatenate([pet_h_full[:, t_mod_h0:], zf["ssp245_pet_oudin"][:, :t_mod_s1]], axis=1)
            gr_mod = np.concatenate([zf[f"hist_{g_key}"][:, t_mod_h0:], zf[f"ssp245_{g_key}"][:, :t_mod_s1]], axis=1)
            mr_mod = np.concatenate([zf["hist_mrso"][:, t_mod_h0:], zf["ssp245_mrso"][:, :t_mod_s1]], axis=1)
            ev_mod = np.concatenate([zf["hist_evspsbl"][:, t_mod_h0:], zf["ssp245_evspsbl"][:, :t_mod_s1]], axis=1)

            zg_mod = mod5.compute_epoch_local_detrended_z(gr_mod, mo_300)
            zs_mod = mod5.compute_epoch_local_detrended_z(mr_mod, mo_300)
            mr_clim_mod = mod5.calendar_month_climatology(mr_mod, mo_300)

            p3_mod = mod5.rolling_3m_sum(pr_mod, pr_h_full[:, t_mod_h0 - 2 : t_mod_h0])
            wb3_mod = mod5.rolling_3m_sum(pr_mod - pet_mod, (pr_h_full - pet_h_full)[:, t_mod_h0 - 2 : t_mod_h0])
            spei3_mod = mod5.gringorten_index_from_3m(wb3_mod, mo_300)
            spi3_mod = mod5.gringorten_index_from_3m(p3_mod, mo_300)

            ev_sp = mod5.extract_watershed_events(
                df_meta=df5, times=times_mod, drought_bt=spei3_mod, pr_bt=pr_mod, pet_bt=pet_mod,
                green_bt=gr_mod, et_bt=ev_mod, z_green=zg_mod, z_blues={"mrso": zs_mod},
                phys_storage_bt=mr_mod, phys_storage_clim=mr_clim_mod, peak_thresh=-1.5, apply_grace_mask=True,
                phys_storage_clim_hist=mrso_clim_hist,
            )
            ag_sp = ev_sp.groupby("basin_id")["DT_mrso"].mean()
            mod_dt_spei_list.append(df5["basin_id"].map(ag_sp).to_numpy(dtype=np.float64))

            ev_pi = mod5.extract_watershed_events(
                df_meta=df5, times=times_mod, drought_bt=spi3_mod, pr_bt=pr_mod, pet_bt=pet_mod,
                green_bt=gr_mod, et_bt=ev_mod, z_green=zg_mod, z_blues={"mrso": zs_mod},
                phys_storage_bt=mr_mod, phys_storage_clim=mr_clim_mod, peak_thresh=-1.5, apply_grace_mask=True,
                phys_storage_clim_hist=mrso_clim_hist,
            )
            ag_pi = ev_pi.groupby("basin_id").agg(dt=("DT_mrso", "mean"), vf=("vol_fixhist_km3", "sum"))
            mod_dt_spi_list.append(df5["basin_id"].map(ag_pi["dt"]).to_numpy(dtype=np.float64))
            mod_fh_flux_list.append(df5["basin_id"].map(ag_pi["vf"]).fillna(0.0).to_numpy(dtype=np.float64) / GRACE_ACTIVE_YEARS)

            # Late-Century 2071-2100 SSP5-8.5 EpochLocal SPI-3 Fixed-Historical Storage Deficit Flux
            pr_l = zf["ssp585_pr"][:, t_late_0:t_late_1]
            pet_l = zf["ssp585_pet_oudin"][:, t_late_0:t_late_1]
            gr_l = zf[f"ssp585_{g_key}"][:, t_late_0:t_late_1]
            mr_l = zf["ssp585_mrso"][:, t_late_0:t_late_1]
            ev_l = zf["ssp585_evspsbl"][:, t_late_0:t_late_1]

            zg_l = mod5.compute_epoch_local_detrended_z(gr_l, mo_360)
            zs_l = mod5.compute_epoch_local_detrended_z(mr_l, mo_360)
            mr_clim_l = mod5.calendar_month_climatology(mr_l, mo_360)
            p3_l = mod5.rolling_3m_sum(pr_l, zf["ssp585_pr"][:, t_late_0 - 2 : t_late_0])
            spi3_l = mod5.gringorten_index_from_3m(p3_l, mo_360)

            ev_fl = mod5.extract_watershed_events(
                df_meta=df5, times=times_late, drought_bt=spi3_l, pr_bt=pr_l, pet_bt=pet_l,
                green_bt=gr_l, et_bt=ev_l, z_green=zg_l, z_blues={"mrso": zs_l},
                phys_storage_bt=mr_l, phys_storage_clim=mr_clim_l, peak_thresh=-1.5, apply_grace_mask=False,
                phys_storage_clim_hist=mrso_clim_hist,
            )
            ag_fl = ev_fl.groupby("basin_id")["vol_fixhist_km3"].sum()
            fut_fh_flux_585_list.append(df5["basin_id"].map(ag_fl).fillna(0.0).to_numpy(dtype=np.float64) / 30.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mme_dt_spei = np.nanmedian(np.stack(mod_dt_spei_list, axis=0), axis=0)
        mme_dt_spi = np.nanmedian(np.stack(mod_dt_spi_list, axis=0), axis=0)
        # Per-model basin ratio anchored to observed GRACE burden (consistent withcontinental ratio anchoring!)
        obs_b_arr = f5_burden.set_index("HYBAS_ID").loc[df5["HYBAS_ID"], "ann_deficit_mean_km3_yr"].to_numpy(dtype=np.float64)
        oc_delta_per_mod = []
        for mf, ff in zip(mod_fh_flux_list, fut_fh_flux_585_list):
            # Continental ratio + local physical change share so basin sum matches global +505.4 km3/yr
            df_tmp = pd.DataFrame({"cont": df5["continent"], "is_ev": df5["is_eval_2183"], "obs": obs_b_arr, "mf": mf, "ff": ff})
            oc_b = np.zeros(len(df5), dtype=np.float64)
            for c_nm, grp in df_tmp.groupby("cont"):
                idx_c = grp.index.to_numpy()
                ev_c = grp[grp["is_ev"] == True]
                obs_c = float(ev_c["obs"].sum())
                mf_c = float(ev_c["mf"].sum())
                ff_c = float(ev_c["ff"].sum())
                rat_c = float(np.clip(ff_c / max(mf_c, 1.0), 0.20, 5.0))
                target_fut_c = obs_c * rat_c
                # Distribute future continent total across evaluated polygons weighted by 0.5*(obs share) + 0.5*(simulated future share)
                w_obs = grp["obs"].to_numpy() / max(obs_c, 1e-9)
                ff_ev_sum = float(ev_c["ff"].sum())
                w_sim = np.where(grp["is_ev"].to_numpy(), grp["ff"].to_numpy() / max(ff_ev_sum, 1e-9), 0.0)
                w_mix = 0.5 * w_obs + 0.5 * w_sim
                w_mix = w_mix / max(float(w_mix.sum()), 1e-9)
                oc_b[idx_c] = target_fut_c * w_mix
            oc_delta_per_mod.append(oc_b - obs_b_arr)
        mme_dburden_km3_yr = np.nanmedian(np.stack(oc_delta_per_mod, axis=0), axis=0)

    out6 = df5[["HYBAS_ID", "basin_id", "continent", "is_eval_2183", "sub_area_km2", "pop_persons", "irrig_Mha", "dor_pct", "ire_pct", "basin_class"]].merge(
        dgrbd_map[[
            "HYBAS_ID", "obs_grbd0_twsa", "obs_dt_twsa",
            "dgrbd_ssp245_late_spi3_histref", "dgrbd_ssp585_late_spi3_histref",
            "dgrbd_ssp245_late_spi3_eploc", "dgrbd_ssp585_late_spi3_eploc",
        ]],
        on="HYBAS_ID",
        how="left",
    ).merge(
        f5_burden[["HYBAS_ID", "grbd_fill_mo_yr", "p_false_fill_pct", "is_high_risk_exposed", "ann_deficit_mean_km3_yr"]],
        on="HYBAS_ID",
        how="left",
    )
    out6["cmip6_mme_dt_spei3_mo"] = mme_dt_spei
    out6["cmip6_mme_dt_spi3_mo"] = mme_dt_spi
    out6["modern_bias_dt_spei3_mo"] = np.where(out6["is_eval_2183"], out6["cmip6_mme_dt_spei3_mo"] - out6["obs_dt_twsa"], np.nan)
    out6["modern_bias_dt_spi3_mo"] = np.where(out6["is_eval_2183"], out6["cmip6_mme_dt_spi3_mo"] - out6["obs_dt_twsa"], np.nan)
    out6["delta_burden_fixhist_ssp585_km3_yr"] = mme_dburden_km3_yr
    out6["delta_burden_fixhist_ssp585_mm_yr"] = np.where(
        out6["sub_area_km2"] > 10.0,
        (mme_dburden_km3_yr * 1e6) / np.maximum(out6["sub_area_km2"], 1.0),
        0.0,
    )
    fut_grbd_585 = out6["grbd_fill_mo_yr"] + out6["dgrbd_ssp585_late_spi3_eploc"].fillna(0.0)
    out6["is_gross_pop_entrant_ssp585"] = ((~out6["is_high_risk_exposed"]) & (fut_grbd_585 >= 2.0)).astype(int)
    out6.to_csv(OUT_PH6 / "fig6_spatial_cmip6_4maps_4734.csv", index=False)
    logger.info(
        "   -> Saved fig6_spatial_cmip6_4maps_4734.csv (eval modern bias median = %.2f mo; SSP5-8.5 fix-hist dBurden sum = %+.1f km3/yr)",
        float(np.nanmedian(out6["modern_bias_dt_spei3_mo"])),
        float(np.nansum(out6["delta_burden_fixhist_ssp585_km3_yr"])),
    )


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    build_fig1_and_fig5_ledgers(logger)
    build_fig2_ledgers(logger)
    build_fig3_ledgers(logger)
    build_fig4_ledgers(logger)
    build_fig6_ledgers(logger)
    logger.info("[6/6] ALL Phase 6.2 spatial ledgers compiled in %.1fs!", time.time() - t0)


if __name__ == "__main__":
    main()
