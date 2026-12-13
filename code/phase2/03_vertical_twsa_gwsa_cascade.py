#!/usr/bin/env python3
"""
Phase 2 — Module 3: GRACE Vertical Soil Moisture–Groundwater (GWSA) Decomposition & Five-Tier Cascade
(`src/phase2/03_vertical_twsa_gwsa_cascade.py`)

Strict Data Isolation:
  - Extracts 2002-01..2024-12 monthly land-surface water storage components exclusively via
    authenticated Google Earth Engine (`weibei-dryland-research`, high-volume endpoint) onto the
    2,183 Panel B HydroBASINS Level-05 basins (`UP_AREA >= 25,000 km^2, T2m > 0 degC`) using
    exact 0.05-deg sub-pixel cosine-latitude fractional polygon integration (masked over valid land):
      (a) GLDAS-2.1 Noah (`NASA/GLDAS/V021/NOAH/G025/T3H`, symmetric 00Z+12Z daily sampling):
          - `SMSA_gldas_cm`: 4-layer soil moisture sum (0-200 cm, kg/m^2 * 0.1 -> cm)
          - `SWEA_gldas_cm`: snow water equivalent (`SWE_inst` * 0.1 -> cm)
          - `CWSA_gldas_cm`: canopy water storage (`CanopInt_inst` * 0.1 -> cm)
      (b) ERA5-Land (`ECMWF/ERA5_LAND/MONTHLY_AGGR`):
          - `SMSA_era5_cm`: 4-layer volumetric soil water weighted by (7, 21, 72, 189 cm; 0-289 cm -> cm)
          - `SWEA_era5_cm`: `snow_depth_water_equivalent` * 100 -> cm
          - `CWSA_era5_cm`: `skin_reservoir_content` * 100 -> cm
  - Deducts the 2004–2009 calendar-month baseline uniformly across TWSA, SMSA, SWEA, and CWSA
    (strictly preserving GRACE missing/gap months as NaN) to construct 4 subsurface/groundwater ensembles:
      `GWSA_{csr,jpl}_{gldas,era5} = TWSA - SMSA - SWEA - CWSA` (cm).

Outputs:
  - `data/processed/panel_b_vertical_twsa_gwsa_2000_2024.nc`
  - `outputs/phase2/mod3_lev05_vertical_lags.csv`
  - `outputs/phase2/mod3_nested_5tier_cascade.csv`
  - `outputs/phase2/mod3_five_tier_trajectories.csv`
  - `outputs/phase2/mod3_h2_smsa_vs_gwsa_interception.csv`
"""

from __future__ import annotations

import calendar
import concurrent.futures
import logging
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import ee
import geopandas as gpd
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
import requests
from scipy import sparse, stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE2 = PROJECT_ROOT / "outputs" / "phase2"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase2_03_vertical_twsa_gwsa_cascade.log"

VERT_CACHE_NC = PROC_DIR / "panel_b_vertical_twsa_gwsa_2000_2024.nc"
GEE_PROJECT = "weibei-dryland-research"
GEE_HIGHVOL_URL = "https://earthengine-highvolume.googleapis.com"

N_LAT = 540
N_LON = 1440
GRID_WEST, GRID_SOUTH, GRID_EAST, GRID_NORTH = -180.0, -60.0, 180.0, 75.0
SUB_FACTOR = 5
MAX_REC_MONTHS = 24


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_mod3")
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
    if col_norms[param_names.index(focal_name)] < 1e-10:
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
            b_std, se_std = np.nan, np.nan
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
        "coefs": coefs,
    }


def cluster_mean_stats(df: pd.DataFrame, col: str, equal_cluster5deg: bool = False) -> Optional[Dict[str, float]]:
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

    return {
        "n_events": n_ev,
        "n_basins": n_bas,
        "n_clusters_5deg": n_cl,
        "mean": float(c0["beta"]),
        "se_cl5": float(c0["se_cl5"]),
        "t_cl5": float(c0["t_cl5"]),
        "p_cl5": float(c0["p_cl5"]),
        "median": float(np.median(vals)),
        "pct_pos": float(np.mean(vals > 0.0) * 100.0),
    }


# ===========================================================================
# Exact 0.05-deg Sub-Pixel Fractional Cosine-Latitude Polygon Weight Matrix
# ===========================================================================
def build_lev05_weight_matrix(target_hybas_ids: List[int], logger: logging.Logger) -> sparse.csr_matrix:
    gdf = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf["HYBAS_ID"] = pd.to_numeric(gdf["HYBAS_ID"], errors="coerce").astype(np.int64)
    gdf = gdf.set_index("HYBAS_ID").loc[target_hybas_ids].reset_index()

    n_b = len(gdf)
    sub_h = N_LAT * SUB_FACTOR
    sub_w = N_LON * SUB_FACTOR
    transform_sub = from_bounds(GRID_WEST, GRID_SOUTH, GRID_EAST, GRID_NORTH, sub_w, sub_h)

    lats_asc = np.linspace(GRID_SOUTH + 0.125, GRID_NORTH - 0.125, N_LAT, dtype=np.float64)
    cos_lat = np.cos(np.deg2rad(lats_asc))

    # Global fast rasterize pass across non-overlapping HydroBASINS Level-05 polygons
    shapes = [(geom, idx + 1) for idx, geom in enumerate(gdf.geometry) if geom is not None and not geom.is_empty]
    sub_grid = rasterize(
        shapes,
        out_shape=(sub_h, sub_w),
        transform=transform_sub,
        fill=0,
        dtype=np.int32,
        all_touched=False,
    )
    # Flip rows from north-up to ascending latitude [south .. north]
    sub_asc = sub_grid[::-1, :]
    sub_4d = sub_asc.reshape(N_LAT, SUB_FACTOR, N_LON, SUB_FACTOR)

    rows_l, cols_l, vals_l = [], [], []
    # Vectorized sparse extraction from 5x5 sub-blocks
    b_flat = sub_4d.transpose(0, 2, 1, 3).reshape(N_LAT * N_LON, SUB_FACTOR * SUB_FACTOR)
    cos_flat = np.repeat(cos_lat, N_LON)

    has_any = np.any(b_flat > 0, axis=1)
    nz_cells = np.flatnonzero(has_any)
    for cell_idx in nz_cells:
        block = b_flat[cell_idx]
        pos = block[block > 0]
        uniq_b, cnt_b = np.unique(pos, return_counts=True)
        w_cell = cos_flat[cell_idx] * (cnt_b.astype(np.float64) / float(SUB_FACTOR * SUB_FACTOR))
        for bid_1, wv in zip(uniq_b, w_cell):
            rows_l.append(int(bid_1) - 1)
            cols_l.append(int(cell_idx))
            vals_l.append(float(wv))

    W = sparse.coo_matrix((vals_l, (rows_l, cols_l)), shape=(n_b, N_LAT * N_LON), dtype=np.float64).tocsr()

    # Fallback centroid cell for any tiny coastal polygon missed by non-all_touched sub-grid
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    missed = np.flatnonzero(row_sums <= 1e-12)
    if len(missed) > 0:
        W_lil = W.tolil()
        for bi in missed:
            pt = gdf.geometry.iloc[bi].representative_point()
            ri = int(np.clip(np.floor((pt.y - GRID_SOUTH) / 0.25), 0, N_LAT - 1))
            ci = int(np.clip(np.floor((pt.x - GRID_WEST) / 0.25), 0, N_LON - 1))
            W_lil[bi, ri * N_LON + ci] = 1.0
        W = W_lil.tocsr()
        row_sums = np.asarray(W.sum(axis=1)).ravel()

    # Row-normalize W
    inv_rs = sparse.diags(1.0 / np.maximum(row_sums, 1e-12))
    W = (inv_rs @ W).tocsr()
    logger.info("Built Level-05 0.05-deg cosine-area weight matrix: shape=%s, nnz=%d", W.shape, W.nnz)
    return W


def masked_basin_weighted_mean(W: sparse.csr_matrix, grid_2d_asc: np.ndarray) -> np.ndarray:
    flat = grid_2d_asc.ravel().astype(np.float64)
    valid = np.isfinite(flat)
    num = W @ np.where(valid, flat, 0.0)
    den = W @ valid.astype(np.float64)
    return np.where(den >= 0.15, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)


# ===========================================================================
# Parallel GEE Monthly Fetchers for GLDAS-2.1 Noah & ERA5-Land (2002–2024)
# ===========================================================================
def _fetch_one_month_gldas(ym: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
    yr, mo = ym
    ndays = calendar.monthrange(yr, mo)[1]
    idx_list = [f"A{yr:04d}{mo:02d}{d:02d}_{h}" for d in range(1, ndays + 1) for h in ("0000", "1200")]
    start_d = f"{yr:04d}-{mo:02d}-01"
    next_yr, next_mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    end_d = f"{next_yr:04d}-{next_mo:02d}-01"

    ic = (
        ee.ImageCollection("NASA/GLDAS/V021/NOAH/G025/T3H")
        .filterDate(start_d, end_d)
        .filter(ee.Filter.inList("system:index", idx_list))
    )
    mean_img = ic.select([
        "SoilMoi0_10cm_inst",
        "SoilMoi10_40cm_inst",
        "SoilMoi40_100cm_inst",
        "SoilMoi100_200cm_inst",
        "SWE_inst",
        "CanopInt_inst",
    ]).mean()

    sm_cm = (
        mean_img.select([
            "SoilMoi0_10cm_inst",
            "SoilMoi10_40cm_inst",
            "SoilMoi40_100cm_inst",
            "SoilMoi100_200cm_inst",
        ])
        .reduce(ee.Reducer.sum())
        .multiply(0.1)
        .rename("sms_cm")
    )
    swe_cm = mean_img.select("SWE_inst").multiply(0.1).rename("swe_cm")
    cws_cm = mean_img.select("CanopInt_inst").multiply(0.1).rename("cws_cm")
    stacked = ee.Image.cat([sm_cm, swe_cm, cws_cm]).toFloat().unmask(-99999.0)

    params = {
        "format": "GEO_TIFF",
        "crs": "EPSG:4326",
        "crsTransform": [0.25, 0.0, -180.0, 0.0, -0.25, 75.0],
        "dimensions": "1440x540",
    }
    for attempt in range(1, 6):
        try:
            url = stacked.getDownloadURL(params)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with rasterio.MemoryFile(r.content) as mf:
                with mf.open() as src:
                    arr = src.read().astype(np.float32)  # (3, 540, 1440) north-to-south
            arr = np.where(arr <= -90000.0, np.nan, arr)
            return yr, mo, arr[:, ::-1, :]  # ascending lat [-59.875 .. +74.875]
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError(f"GLDAS fetch failed for {yr}-{mo:02d}")


def _fetch_one_month_era5l(ym: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
    yr, mo = ym
    start_d = f"{yr:04d}-{mo:02d}-01"
    next_yr, next_mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    end_d = f"{next_yr:04d}-{next_mo:02d}-01"

    img = ee.Image(ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(start_d, end_d).first())
    sm_cm = (
        img.select("volumetric_soil_water_layer_1").multiply(7.0)
        .add(img.select("volumetric_soil_water_layer_2").multiply(21.0))
        .add(img.select("volumetric_soil_water_layer_3").multiply(72.0))
        .add(img.select("volumetric_soil_water_layer_4").multiply(189.0))
    ).rename("sms_cm")
    swe_cm = img.select("snow_depth_water_equivalent").multiply(100.0).rename("swe_cm")
    cws_cm = img.select("skin_reservoir_content").multiply(100.0).rename("cws_cm")
    stacked = ee.Image.cat([sm_cm, swe_cm, cws_cm]).toFloat().unmask(-99999.0)

    params = {
        "format": "GEO_TIFF",
        "crs": "EPSG:4326",
        "crsTransform": [0.25, 0.0, -180.0, 0.0, -0.25, 75.0],
        "dimensions": "1440x540",
    }
    for attempt in range(1, 6):
        try:
            url = stacked.getDownloadURL(params)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with rasterio.MemoryFile(r.content) as mf:
                with mf.open() as src:
                    arr = src.read().astype(np.float32)
            arr = np.where(arr <= -90000.0, np.nan, arr)
            return yr, mo, arr[:, ::-1, :]
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError(f"ERA5-Land fetch failed for {yr}-{mo:02d}")


def deduct_2004_2009_calmonth_baseline(mat_bt: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """
    Deducts the 2004–2009 calendar-month mean from `(N_basins, N_time)` in `cm`
    so every storage component shares an identical 2004–2009 calendar-month anomaly datum.
    """
    out = np.full_like(mat_bt, np.nan, dtype=np.float32)
    yrs = times.year.to_numpy(dtype=np.int32)
    mos = times.month.to_numpy(dtype=np.int32)
    in_0409 = (yrs >= 2004) & (yrs <= 2009)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for m in range(1, 13):
            idx_all = np.where(mos == m)[0]
            idx_ref = np.where((mos == m) & in_0409)[0]
            mu_ref = np.nanmean(mat_bt[:, idx_ref], axis=1)
            out[:, idx_all] = (mat_bt[:, idx_all] - mu_ref[:, None]).astype(np.float32)
    return out


def build_or_load_vertical_panel(logger: logging.Logger) -> Tuple[pd.DatetimeIndex, List[str], Dict[str, np.ndarray]]:
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as ds_b:
        t_var = ds_b.variables["time"]
        base_str = t_var.units.split("since", 1)[1].strip()
        times_300 = pd.DatetimeIndex(
            pd.Timestamp(base_str) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D")
        )
        basin_ids = [str(x) for x in ds_b.variables["basin_id"][:]]
        csr_raw = np.ma.filled(ds_b.variables["csr_twsa_cm"][:], np.nan).astype(np.float32)
        jpl_raw = np.ma.filled(ds_b.variables["jpl_twsa_cm"][:], np.nan).astype(np.float32)

    want_vars = [
        "SMSA_gldas_cm",
        "SWEA_gldas_cm",
        "CWSA_gldas_cm",
        "SMSA_era5_cm",
        "SWEA_era5_cm",
        "CWSA_era5_cm",
        "TWSA_csr_anom0409_cm",
        "TWSA_jpl_anom0409_cm",
        "GWSA_csr_gldas_cm",
        "GWSA_csr_era5_cm",
        "GWSA_jpl_gldas_cm",
        "GWSA_jpl_era5_cm",
        "GWSA_ens4_cm",
    ]

    if VERT_CACHE_NC.exists():
        with nc4.Dataset(VERT_CACHE_NC, "r") as ds_v:
            if all(v in ds_v.variables for v in want_vars) and len(ds_v.variables["basin_id"]) == len(basin_ids):
                logger.info("Loading cached vertical TWSA/GWSA NetCDF -> %s", VERT_CACHE_NC.name)
                arrs = {v: np.ma.filled(ds_v.variables[v][:], np.nan).astype(np.float32) for v in want_vars}
                return times_300, basin_ids, arrs

    ee.Initialize(project=GEE_PROJECT, opt_url=GEE_HIGHVOL_URL)
    hybas_ints = [int(float(x)) for x in basin_ids]
    W = build_lev05_weight_matrix(hybas_ints, logger)

    n_b, n_t = len(basin_ids), len(times_300)
    ym_to_tidx = {(dt.year, dt.month): i for i, dt in enumerate(times_300)}
    ym_2002_2024 = [(yr, mo) for yr in range(2002, 2025) for mo in range(1, 13)]

    sms_g = np.full((n_b, n_t), np.nan, dtype=np.float32)
    swe_g = np.full((n_b, n_t), np.nan, dtype=np.float32)
    cws_g = np.full((n_b, n_t), np.nan, dtype=np.float32)

    sms_e = np.full((n_b, n_t), np.nan, dtype=np.float32)
    swe_e = np.full((n_b, n_t), np.nan, dtype=np.float32)
    cws_e = np.full((n_b, n_t), np.nan, dtype=np.float32)

    logger.info("Fetching 276 months (2002–2024) of ERA5-Land 4-layer SM + SWE + Canopy water from GEE...")
    t_e0 = time.time()
    done_e = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as ex:
        for yr, mo, arr3 in ex.map(_fetch_one_month_era5l, ym_2002_2024):
            ti = ym_to_tidx[(yr, mo)]
            sms_e[:, ti] = masked_basin_weighted_mean(W, arr3[0])
            swe_e[:, ti] = masked_basin_weighted_mean(W, arr3[1])
            cws_e[:, ti] = masked_basin_weighted_mean(W, arr3[2])
            done_e += 1
            if done_e % 60 == 0 or done_e == len(ym_2002_2024):
                logger.info("  [ERA5-Land] %d / %d months aggregated (%.1f s)", done_e, len(ym_2002_2024), time.time() - t_e0)

    logger.info("Fetching 276 months (2002–2024) of GLDAS-2.1 Noah 4-layer SM + SWE + Canopy water from GEE...")
    t_g0 = time.time()
    done_g = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as ex:
        for yr, mo, arr3 in ex.map(_fetch_one_month_gldas, ym_2002_2024):
            ti = ym_to_tidx[(yr, mo)]
            sms_g[:, ti] = masked_basin_weighted_mean(W, arr3[0])
            swe_g[:, ti] = masked_basin_weighted_mean(W, arr3[1])
            cws_g[:, ti] = masked_basin_weighted_mean(W, arr3[2])
            done_g += 1
            if done_g % 60 == 0 or done_g == len(ym_2002_2024):
                logger.info("  [GLDAS-2.1] %d / %d months aggregated (%.1f s)", done_g, len(ym_2002_2024), time.time() - t_g0)

    # Deduct 2004–2009 calendar-month baseline uniformly across TWSA, SMSA, SWEA, CWSA
    arrs: Dict[str, np.ndarray] = {}
    arrs["SMSA_gldas_cm"] = deduct_2004_2009_calmonth_baseline(sms_g, times_300)
    arrs["SWEA_gldas_cm"] = deduct_2004_2009_calmonth_baseline(swe_g, times_300)
    arrs["CWSA_gldas_cm"] = deduct_2004_2009_calmonth_baseline(cws_g, times_300)

    arrs["SMSA_era5_cm"] = deduct_2004_2009_calmonth_baseline(sms_e, times_300)
    arrs["SWEA_era5_cm"] = deduct_2004_2009_calmonth_baseline(swe_e, times_300)
    arrs["CWSA_era5_cm"] = deduct_2004_2009_calmonth_baseline(cws_e, times_300)

    arrs["TWSA_csr_anom0409_cm"] = deduct_2004_2009_calmonth_baseline(csr_raw, times_300)
    arrs["TWSA_jpl_anom0409_cm"] = deduct_2004_2009_calmonth_baseline(jpl_raw, times_300)

    # Strictly preserve GRACE missing months as NaN
    arrs["GWSA_csr_gldas_cm"] = arrs["TWSA_csr_anom0409_cm"] - arrs["SMSA_gldas_cm"] - arrs["SWEA_gldas_cm"] - arrs["CWSA_gldas_cm"]
    arrs["GWSA_csr_era5_cm"] = arrs["TWSA_csr_anom0409_cm"] - arrs["SMSA_era5_cm"] - arrs["SWEA_era5_cm"] - arrs["CWSA_era5_cm"]
    arrs["GWSA_jpl_gldas_cm"] = arrs["TWSA_jpl_anom0409_cm"] - arrs["SMSA_gldas_cm"] - arrs["SWEA_gldas_cm"] - arrs["CWSA_gldas_cm"]
    arrs["GWSA_jpl_era5_cm"] = arrs["TWSA_jpl_anom0409_cm"] - arrs["SMSA_era5_cm"] - arrs["SWEA_era5_cm"] - arrs["CWSA_era5_cm"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        stack4 = np.stack([
            arrs["GWSA_csr_gldas_cm"],
            arrs["GWSA_csr_era5_cm"],
            arrs["GWSA_jpl_gldas_cm"],
            arrs["GWSA_jpl_era5_cm"],
        ], axis=0)
        n_fin4 = np.isfinite(stack4).sum(axis=0)
        arrs["GWSA_ens4_cm"] = np.where(n_fin4 == 4, np.nanmean(stack4, axis=0), np.nan).astype(np.float32)

    # Save NetCDF cache
    tmp_nc = Path("/tmp") / VERT_CACHE_NC.name
    with nc4.Dataset(tmp_nc, "w", format="NETCDF4") as ds_out:
        ds_out.createDimension("basin", n_b)
        ds_out.createDimension("time", n_t)
        vt = ds_out.createVariable("time", "i4", ("time",))
        vt.units = "days since 2000-01-01 00:00:00"
        vt[:] = (times_300 - pd.Timestamp("2000-01-01")).days.values.astype(np.int32)
        vb = ds_out.createVariable("basin_id", str, ("basin",))
        vb[:] = np.asarray(basin_ids, dtype=object)
        for vn in want_vars:
            vv = ds_out.createVariable(vn, "f4", ("basin", "time"), zlib=True, complevel=4, fill_value=np.nan)
            vv.units = "cm"
            vv[:] = arrs[vn]
    shutil.move(str(tmp_nc), str(VERT_CACHE_NC))
    logger.info("Saved vertical storage & GWSA panel -> %s (%.2f MB)", VERT_CACHE_NC.name, VERT_CACHE_NC.stat().st_size / 1e6)
    return times_300, basin_ids, arrs


# ===========================================================================
# Detrended Standardization, Recovery Lags & 6-Mo Deficit Helpers
# ===========================================================================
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


def deficit_6m(z_1d: np.ndarray, t_end: int, k_avail: int) -> float:
    if k_avail < 6:
        return np.nan
    seg = z_1d[t_end + 1 : t_end + 7]
    fin = seg[np.isfinite(seg)]
    if fin.size < 4:
        return np.nan
    return float(np.mean(np.maximum(0.0, -fin)) * 6.0)


# ===========================================================================
# Five-Tier Recovery Cascade & H2 Subsurface Propagation Analyses
# ===========================================================================
def run_vertical_cascade_analyses(
    times_300: pd.DatetimeIndex,
    basin_ids_b5: List[str],
    vert_arrs: Dict[str, np.ndarray],
    logger: logging.Logger,
) -> None:
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as ds_b:
        raw_b5 = {
            vn: np.ma.filled(ds_b.variables[vn][:], np.nan).astype(np.float32)
            for vn in ["gpp", "nirv", "csr_twsa_cm", "jpl_twsa_cm", "tp_mm", "gleam_et_mm"]
        }

    # Join snow_pct from cached BasinATLAS lev05 dbf
    ext5_csv = RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_hydrogeo_ext.csv"
    df_ext5 = pd.read_csv(ext5_csv)
    snw_map5 = {
        str(int(r["HYBAS_ID"])): (np.nan if float(r["snw_pc_syr"]) <= -900 else float(r["snw_pc_syr"]))
        for _, r in df_ext5.iterrows()
    }

    z_b5: Dict[str, np.ndarray] = {}
    for vn, mat in list(raw_b5.items())[:4] + [
        ("SMSA_gldas_cm", vert_arrs["SMSA_gldas_cm"]),
        ("SMSA_era5_cm", vert_arrs["SMSA_era5_cm"]),
        ("GWSA_csr_gldas_cm", vert_arrs["GWSA_csr_gldas_cm"]),
        ("GWSA_csr_era5_cm", vert_arrs["GWSA_csr_era5_cm"]),
        ("GWSA_jpl_gldas_cm", vert_arrs["GWSA_jpl_gldas_cm"]),
        ("GWSA_jpl_era5_cm", vert_arrs["GWSA_jpl_era5_cm"]),
        ("GWSA_ens4_cm", vert_arrs["GWSA_ens4_cm"]),
    ]:
        z_b5[vn] = compute_detrended_z(mat, times_300)

    id_map5 = {bid: i for i, bid in enumerate(basin_ids_b5)}
    dt_map5 = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(times_300)}
    months_1d = times_300.month.to_numpy(dtype=np.int32)

    ev_b = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    ev_b["basin_id"] = ev_b["basin_id"].astype(str)
    ev_b = ev_b[ev_b["touches_grace_gap"] == 0].copy().reset_index(drop=True)
    ev_b["snow_pct"] = ev_b["basin_id"].map(snw_map5)

    n_evb = len(ev_b)
    b_idx = np.array([id_map5.get(bid, -1) for bid in ev_b["basin_id"]], dtype=np.int32)
    te_idx = np.array([dt_map5.get(str(d), -1) for d in ev_b["t_end_date"]], dtype=np.int32)
    kav_b = ev_b["avail_post_mo"].to_numpy(dtype=np.int32)

    # Extract T_all00, T_interp, Deficit_6m, and zpre for all vertical tiers on Panel B
    ext_cols_b: Dict[str, np.ndarray] = {}
    for vn, zmat in z_b5.items():
        ta = np.full(n_evb, np.nan)
        ti = np.full(n_evb, np.nan)
        d6 = np.full(n_evb, np.nan)
        zp = np.full(n_evb, np.nan)
        for i in range(n_evb):
            bi, tei, kavi = int(b_idx[i]), int(te_idx[i]), int(kav_b[i])
            if bi < 0 or tei < 0:
                continue
            z1 = zmat[bi]
            ta[i] = lag_discrete_all00(z1, tei, kavi)
            ti[i] = lag_submonthly_interp(z1, tei, kavi)
            d6[i] = deficit_6m(z1, tei, kavi)
            if tei >= 1:
                zp[i] = float(z1[tei - 1])
        ext_cols_b[f"T_{vn}_all00"] = ta
        ext_cols_b[f"T_{vn}_interp"] = ti
        ext_cols_b[f"Def6_{vn}"] = d6
        ext_cols_b[f"zpre_{vn}"] = zp

    # Also compute pure-RS Delta(GPP/P)_{1-3m} and deseasonalized Delta_Et_mm_1_3m on Panel B
    n_b5 = len(basin_ids_b5)
    tp_clim5 = np.full((n_b5, 12), np.nan)
    et_clim5 = np.full((n_b5, 12), np.nan)
    gpp_clim5 = np.full((n_b5, 12), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m = months_1d == mo
            tp_clim5[:, mo - 1] = np.nanmean(raw_b5["tp_mm"][:, m], axis=1)
            et_clim5[:, mo - 1] = np.nanmean(raw_b5["gleam_et_mm"][:, m], axis=1)
            gpp_clim5[:, mo - 1] = np.nanmean(raw_b5["gpp"][:, m], axis=1)

    p13_b = pd.to_numeric(ev_b["P_post_1_3m"], errors="coerce").to_numpy(dtype=np.float64)
    et_c13 = np.full(n_evb, np.nan)
    dgpp_p13 = np.full(n_evb, np.nan)
    for i in range(n_evb):
        bi, tei, kavi = int(b_idx[i]), int(te_idx[i]), int(kav_b[i])
        if bi < 0 or tei < 0 or kavi < 3:
            continue
        s13 = slice(tei + 1, tei + 4)
        mo13 = months_1d[s13] - 1
        pc = float(np.sum(tp_clim5[bi, mo13]))
        et_c13[i] = float(np.sum(et_clim5[bi, mo13]))
        g_seg = raw_b5["gpp"][bi, s13]
        if np.isfinite(g_seg).all() and np.isfinite(p13_b[i]) and p13_b[i] >= 15.0 and np.isfinite(pc) and pc >= 15.0:
            dgpp_p13[i] = (float(np.sum(g_seg)) / p13_b[i]) - (float(np.sum(gpp_clim5[bi, mo13])) / pc)
    ext_cols_b["Delta_Et_mm_1_3m"] = pd.to_numeric(ev_b["Et_post_1_3m"], errors="coerce").to_numpy(dtype=np.float64) - et_c13
    ext_cols_b["Delta_GPP_P_1_3m"] = dgpp_p13

    ev_b = pd.concat([ev_b, pd.DataFrame(ext_cols_b, index=ev_b.index)], axis=1)

    # ------------------------------------------------------------------
    # Table 3A: Level-05 Vertical Cascade (Green -> SMSA -> TWSA -> GWSA)
    # ------------------------------------------------------------------
    lev5_strata = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_PureGW_Snow_lt_10pct", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (pd.to_numeric(d["snow_pct"], errors="coerce") < 10.0)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
    ]
    ensembles = [
        ("CSR_GLDAS", "SMSA_gldas_cm", "csr_twsa_cm", "GWSA_csr_gldas_cm"),
        ("CSR_ERA5L", "SMSA_era5_cm", "csr_twsa_cm", "GWSA_csr_era5_cm"),
        ("JPL_GLDAS", "SMSA_gldas_cm", "jpl_twsa_cm", "GWSA_jpl_gldas_cm"),
        ("JPL_ERA5L", "SMSA_era5_cm", "jpl_twsa_cm", "GWSA_jpl_era5_cm"),
        ("ENS4_GLDAS_SM", "SMSA_gldas_cm", "csr_twsa_cm", "GWSA_ens4_cm"),
    ]
    rows_3a: List[Dict[str, object]] = []
    for ens_tag, sm_v, tw_v, gw_v in ensembles:
        for sp_tag, suf, eq_cl5 in [
            ("all_00_EventPooled", "all00", False),
            ("all_00_Cluster5deg_EqWt", "all00", True),
            ("submonthly_Tstar_EventPooled", "interp", False),
        ]:
            cg = f"T_gpp_{suf}"
            cs = f"T_{sm_v}_{suf}"
            ct = f"T_{tw_v}_{suf}"
            cgw = f"T_{gw_v}_{suf}"
            for s_name, s_fn in lev5_strata:
                sub = ev_b[s_fn(ev_b)].dropna(subset=[cg, cs, ct, cgw]).copy()
                if len(sub) < 20:
                    continue
                sub["_d_gw_sm"] = sub[cgw] - sub[cs]
                sub["_d_gw_tw"] = sub[cgw] - sub[ct]
                sub["_d_sm_gr"] = sub[cs] - sub[cg]
                sub["_d_gw_gr"] = sub[cgw] - sub[cg]

                sg = cluster_mean_stats(sub, cg, equal_cluster5deg=eq_cl5)
                ss = cluster_mean_stats(sub, cs, equal_cluster5deg=eq_cl5)
                st = cluster_mean_stats(sub, ct, equal_cluster5deg=eq_cl5)
                sgw = cluster_mean_stats(sub, cgw, equal_cluster5deg=eq_cl5)
                dgw_sm = cluster_mean_stats(sub, "_d_gw_sm", equal_cluster5deg=eq_cl5)
                dgw_tw = cluster_mean_stats(sub, "_d_gw_tw", equal_cluster5deg=eq_cl5)
                dsm_gr = cluster_mean_stats(sub, "_d_sm_gr", equal_cluster5deg=eq_cl5)
                dgw_gr = cluster_mean_stats(sub, "_d_gw_gr", equal_cluster5deg=eq_cl5)
                if any(x is None for x in [sg, ss, st, sgw, dgw_sm, dgw_tw, dsm_gr, dgw_gr]):
                    continue
                rows_3a.append(
                    {
                        "ensemble": ens_tag,
                        "spec": sp_tag,
                        "stratum": s_name,
                        "n_events": dgw_gr["n_events"],
                        "n_basins": dgw_gr["n_basins"],
                        "n_clusters_5deg": dgw_gr["n_clusters_5deg"],
                        "T_green_mo": sg["mean"],
                        "T_SMSA_mo": ss["mean"],
                        "T_TWSA_mo": st["mean"],
                        "T_GWSA_mo": sgw["mean"],
                        "diff_GWSA_minus_SMSA_mo": dgw_sm["mean"],
                        "diff_GWSA_minus_SMSA_se_cl5": dgw_sm["se_cl5"],
                        "diff_GWSA_minus_SMSA_p_cl5": dgw_sm["p_cl5"],
                        "diff_GWSA_minus_TWSA_mo": dgw_tw["mean"],
                        "diff_GWSA_minus_TWSA_se_cl5": dgw_tw["se_cl5"],
                        "diff_GWSA_minus_TWSA_p_cl5": dgw_tw["p_cl5"],
                        "diff_SMSA_minus_Green_mo": dsm_gr["mean"],
                        "diff_SMSA_minus_Green_p_cl5": dsm_gr["p_cl5"],
                        "diff_GWSA_minus_Green_mo": dgw_gr["mean"],
                        "diff_GWSA_minus_Green_se_cl5": dgw_gr["se_cl5"],
                        "diff_GWSA_minus_Green_p_cl5": dgw_gr["p_cl5"],
                    }
                )
    df_3a = pd.DataFrame(rows_3a)
    df_3a.to_csv(OUT_PHASE2 / "mod3_lev05_vertical_lags.csv", index=False)
    logger.info("Saved Level-05 vertical lags -> mod3_lev05_vertical_lags.csv (%d rows)", len(df_3a))

    # ------------------------------------------------------------------
    # Table 3B: Same-Basin Nested Five-Tier Cascade (Caravan-in-Lev05)
    # T_green -> T_Qquick -> T_SMSA -> T_Qbase -> T_TWSA & T_GWSA
    # ------------------------------------------------------------------
    ev_a = pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv")
    ev_a["basin_id"] = ev_a["basin_id"].astype(str)

    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["HYBAS_ID"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64).astype(str)
    gdf5 = gdf5[gdf5["HYBAS_ID"].isin(set(basin_ids_b5))].copy().reset_index(drop=True)

    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")[["basin_id", "centroid_lon", "centroid_lat", "snw_pc_syr"]]
    meta_a["basin_id"] = meta_a["basin_id"].astype(str)
    pts_a = gpd.GeoDataFrame(
        meta_a,
        geometry=gpd.points_from_xy(meta_a["centroid_lon"], meta_a["centroid_lat"]),
        crs="EPSG:4326",
    )
    sj = gpd.sjoin(pts_a, gdf5, how="inner", predicate="within").drop_duplicates(subset=["basin_id"])
    gauge_to_lev5 = dict(zip(sj["basin_id"], sj["HYBAS_ID"]))
    gauge_to_snw = dict(zip(meta_a["basin_id"], pd.to_numeric(meta_a["snw_pc_syr"], errors="coerce")))

    ev_n = ev_a[ev_a["basin_id"].isin(gauge_to_lev5)].copy()
    ev_n["HYBAS_ID"] = ev_n["basin_id"].map(gauge_to_lev5)
    ev_n["snow_pct"] = ev_n["basin_id"].map(gauge_to_snw)
    ev_n = ev_n[pd.to_datetime(ev_n["t_end_date"]) >= pd.Timestamp("2002-04-01")].copy()

    # Exclude GRACE gap window (2017-07..2018-05)
    ts_s = pd.to_datetime(ev_n["t_start_date"])
    te_p12 = pd.to_datetime(ev_n["t_end_date"]) + pd.DateOffset(months=12)
    touches_gap = (ts_s <= pd.Timestamp("2018-05-01")) & (te_p12 >= pd.Timestamp("2017-07-01"))
    ev_n = ev_n[~touches_gap].copy().reset_index(drop=True)

    b5_n = np.array([id_map5.get(h, -1) for h in ev_n["HYBAS_ID"]], dtype=np.int32)
    te_n = np.array([dt_map5.get(str(d), -1) for d in ev_n["t_end_date"]], dtype=np.int32)
    kav_n = ev_n["avail_post_mo"].to_numpy(dtype=np.int32)

    nest_ext: Dict[str, np.ndarray] = {}
    for vn in [
        "SMSA_gldas_cm",
        "SMSA_era5_cm",
        "csr_twsa_cm",
        "jpl_twsa_cm",
        "GWSA_csr_gldas_cm",
        "GWSA_csr_era5_cm",
        "GWSA_jpl_gldas_cm",
        "GWSA_jpl_era5_cm",
        "GWSA_ens4_cm",
    ]:
        zmat = z_b5[vn]
        ta = np.full(len(ev_n), np.nan)
        ti = np.full(len(ev_n), np.nan)
        for i in range(len(ev_n)):
            bi, tei, kavi = int(b5_n[i]), int(te_n[i]), int(kav_n[i])
            if bi < 0 or tei < 0:
                continue
            ta[i] = lag_discrete_all00(zmat[bi], tei, kavi)
            ti[i] = lag_submonthly_interp(zmat[bi], tei, kavi)
        nest_ext[f"T_{vn}_all_00"] = ta
        nest_ext[f"T_{vn}_interp"] = ti
    ev_n = pd.concat([ev_n, pd.DataFrame(nest_ext, index=ev_n.index)], axis=1)

    rows_3b: List[Dict[str, object]] = []
    for ens_tag, sm_v, tw_v, gw_v in ensembles:
        for sp_tag, suf, eq_cl5 in [
            ("all_00_EventPooled", "all_00", False),
            ("all_00_Cluster5deg_EqWt", "all_00", True),
            ("submonthly_Tstar_EventPooled", "interp", False),
        ]:
            c1 = f"T_gpp_{suf}"
            c2 = f"T_Q_quick_eck80_{suf}"
            c3 = f"T_{sm_v}_{suf}"
            c4 = f"T_Q_base_eck80_{suf}"
            c5_tw = f"T_{tw_v}_{suf}"
            c5_gw = f"T_{gw_v}_{suf}"
            for s_name, s_fn in [
                ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
                ("RefNat_PureGW_Snow_lt_10pct", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (pd.to_numeric(d["snow_pct"], errors="coerce") < 10.0)),
            ]:
                sub = ev_n[s_fn(ev_n)].dropna(subset=[c1, c2, c3, c4, c5_tw, c5_gw]).copy()
                if len(sub) < 25:
                    continue
                sub["_d_gw_sm"] = sub[c5_gw] - sub[c3]
                sub["_d_gw_qb"] = sub[c5_gw] - sub[c4]
                sub["_d_gw_tw"] = sub[c5_gw] - sub[c5_tw]
                sub["_d_qb_sm"] = sub[c4] - sub[c3]
                sub["_d_sm_qk"] = sub[c3] - sub[c2]

                s1 = cluster_mean_stats(sub, c1, equal_cluster5deg=eq_cl5)
                s2 = cluster_mean_stats(sub, c2, equal_cluster5deg=eq_cl5)
                s3 = cluster_mean_stats(sub, c3, equal_cluster5deg=eq_cl5)
                s4 = cluster_mean_stats(sub, c4, equal_cluster5deg=eq_cl5)
                s5t = cluster_mean_stats(sub, c5_tw, equal_cluster5deg=eq_cl5)
                s5g = cluster_mean_stats(sub, c5_gw, equal_cluster5deg=eq_cl5)
                d_gw_sm = cluster_mean_stats(sub, "_d_gw_sm", equal_cluster5deg=eq_cl5)
                d_gw_qb = cluster_mean_stats(sub, "_d_gw_qb", equal_cluster5deg=eq_cl5)
                d_gw_tw = cluster_mean_stats(sub, "_d_gw_tw", equal_cluster5deg=eq_cl5)
                d_qb_sm = cluster_mean_stats(sub, "_d_qb_sm", equal_cluster5deg=eq_cl5)
                if any(x is None for x in [s1, s2, s3, s4, s5t, s5g, d_gw_sm, d_gw_qb, d_gw_tw, d_qb_sm]):
                    continue

                rows_3b.append(
                    {
                        "ensemble": ens_tag,
                        "spec": sp_tag,
                        "stratum": s_name,
                        "n_paired_events": s1["n_events"],
                        "n_gauges": s1["n_basins"],
                        "n_lev05_polygons": int(sub["HYBAS_ID"].nunique()),
                        "n_clusters_5deg": s1["n_clusters_5deg"],
                        "tier1_T_green_mo": s1["mean"],
                        "tier1_se_cl5": s1["se_cl5"],
                        "tier2_T_Qquick_mo": s2["mean"],
                        "tier2_se_cl5": s2["se_cl5"],
                        "tier3_T_SMSA_mo": s3["mean"],
                        "tier3_se_cl5": s3["se_cl5"],
                        "tier4_T_Qbase_mo": s4["mean"],
                        "tier4_se_cl5": s4["se_cl5"],
                        "tier5a_T_TWSA_mo": s5t["mean"],
                        "tier5a_se_cl5": s5t["se_cl5"],
                        "tier5b_T_GWSA_mo": s5g["mean"],
                        "tier5b_se_cl5": s5g["se_cl5"],
                        "diff_GWSA_minus_SMSA_mo": d_gw_sm["mean"],
                        "diff_GWSA_minus_SMSA_se_cl5": d_gw_sm["se_cl5"],
                        "diff_GWSA_minus_SMSA_p_cl5": d_gw_sm["p_cl5"],
                        "diff_GWSA_minus_Qbase_mo": d_gw_qb["mean"],
                        "diff_GWSA_minus_Qbase_se_cl5": d_gw_qb["se_cl5"],
                        "diff_GWSA_minus_Qbase_p_cl5": d_gw_qb["p_cl5"],
                        "diff_GWSA_minus_TWSA_mo": d_gw_tw["mean"],
                        "diff_GWSA_minus_TWSA_p_cl5": d_gw_tw["p_cl5"],
                        "diff_Qbase_minus_SMSA_mo": d_qb_sm["mean"],
                        "diff_Qbase_minus_SMSA_p_cl5": d_qb_sm["p_cl5"],
                    }
                )
    df_3b = pd.DataFrame(rows_3b)
    df_3b.to_csv(OUT_PHASE2 / "mod3_nested_5tier_cascade.csv", index=False)
    logger.info("Saved nested 5-tier cascade -> mod3_nested_5tier_cascade.csv (%d rows)", len(df_3b))

    # Also save composite -6..+18 mo trajectories on Level-05 Reference_Natural (GPP, SMSA_gldas, SMSA_era5, TWSA_csr, GWSA_csr_gldas, GWSA_ens4)
    tau_vec = np.arange(-6, 19, dtype=np.int32)
    ev_b_nat = ev_b[(ev_b["basin_class"] == "Reference_Natural") & (ev_b["ai_oudin"] >= 0.20)].copy()
    bi_nat = np.array([id_map5.get(bid, -1) for bid in ev_b_nat["basin_id"]], dtype=np.int32)
    tei_nat = np.array([dt_map5.get(str(d), -1) for d in ev_b_nat["t_end_date"]], dtype=np.int32)
    kav_nat = ev_b_nat["avail_post_mo"].to_numpy(dtype=np.int32)
    cl_nat = ev_b_nat["cluster_5deg"].to_numpy()
    n_t = len(times_300)

    traj_rows = []
    for tv in ["gpp", "SMSA_gldas_cm", "SMSA_era5_cm", "csr_twsa_cm", "GWSA_csr_gldas_cm", "GWSA_csr_era5_cm", "GWSA_ens4_cm"]:
        zmat = z_b5[tv]
        mat_e = np.full((len(ev_b_nat), len(tau_vec)), np.nan)
        for i in range(len(ev_b_nat)):
            bi, tei, kavi = int(bi_nat[i]), int(tei_nat[i]), int(kav_nat[i])
            if bi < 0 or tei < 0:
                continue
            for ki, tau_v in enumerate(tau_vec):
                if tau_v > kavi:
                    continue
                ti = tei + int(tau_v)
                if 0 <= ti < n_t:
                    mat_e[i, ki] = float(zmat[bi, ti])
        for ki, tau_v in enumerate(tau_vec):
            cv = mat_e[:, ki]
            fin = np.isfinite(cv)
            tdf = pd.DataFrame({"y": cv[fin], "cluster_5deg": cl_nat[fin]})
            rt = fe_ols_cluster(tdf, "y", [], cluster_col="cluster_5deg", fe_col=None, min_obs=20)
            traj_rows.append(
                {
                    "variable": tv,
                    "tau_mo": int(tau_v),
                    "n_events": int(fin.sum()),
                    "mean_z_SD": float(rt["coefs"]["const"]["beta"]) if rt else np.nan,
                    "se_cl5_SD": float(rt["coefs"]["const"]["se_cl5"]) if rt else np.nan,
                }
            )
    pd.DataFrame(traj_rows).to_csv(OUT_PHASE2 / "mod3_five_tier_trajectories.csv", index=False)

    # ------------------------------------------------------------------
    # Table 3C: H2 Transpiration Interception Tax — SMSA vs. Deep GWSA
    # ------------------------------------------------------------------
    rows_3c: List[Dict[str, object]] = []
    dep_targets_3c = [
        ("SMSA_gldas_cm", "Deficit_SMSA_GLDAS_6m"),
        ("SMSA_era5_cm", "Deficit_SMSA_ERA5L_6m"),
        ("csr_twsa_cm", "Deficit_TWSA_CSR_6m"),
        ("jpl_twsa_cm", "Deficit_TWSA_JPL_6m"),
        ("GWSA_csr_gldas_cm", "Deficit_GWSA_CSR_GLDAS_6m"),
        ("GWSA_csr_era5_cm", "Deficit_GWSA_CSR_ERA5L_6m"),
        ("GWSA_jpl_gldas_cm", "Deficit_GWSA_JPL_GLDAS_6m"),
        ("GWSA_jpl_era5_cm", "Deficit_GWSA_JPL_ERA5L_6m"),
        ("GWSA_ens4_cm", "Deficit_GWSA_ENS4_6m"),
    ]

    for s_name, s_fn in lev5_strata:
        d_sub = ev_b[s_fn(ev_b) & (pd.to_numeric(ev_b["P_post_1_3m"], errors="coerce") >= 30.0)].copy()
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
        d_sub["Delta_Et_P_1_3m_w199"] = winsorize_1_99(d_sub["Delta_Et_P_1_3m"])
        d_sub["Delta_GPP_P_1_3m_w199"] = winsorize_1_99(d_sub["Delta_GPP_P_1_3m"])

        met_ctrls = sp_cols + ["inv_P_post_1_3m", "P_post_1_6m", "spei_min", "drought_duration_mo", "VPD_post_1_3m"]

        for vn, dep_lbl in dep_targets_3c:
            y_col = f"Def6_{vn}"
            init_c = f"zpre_{vn}"
            # Build ratio-free excess Et orthogonalized against this tier's initial state
            et_res_col = f"_et_exc_{vn}"
            d_sub[et_res_col] = np.nan
            s1_c = sp_cols + ["VPD_post_1_3m", init_c]
            sub1 = d_sub[["Delta_Et_mm_1_3m", "basin_id"] + s1_c].dropna().copy()
            cnt1 = sub1.groupby("basin_id")["Delta_Et_mm_1_3m"].transform("count")
            sub1 = sub1[cnt1 >= 2].copy()
            if len(sub1) >= 35:
                y1_dm = (sub1["Delta_Et_mm_1_3m"] - sub1.groupby("basin_id")["Delta_Et_mm_1_3m"].transform("mean")).to_numpy(dtype=np.float64)
                X1_dm = (sub1[s1_c] - sub1.groupby("basin_id")[s1_c].transform("mean")).to_numpy(dtype=np.float64)
                b1, _, _, _ = np.linalg.lstsq(X1_dm, y1_dm, rcond=1e-10)
                d_sub.loc[sub1.index, et_res_col] = winsorize_1_99(pd.Series(y1_dm - X1_dm @ b1, index=sub1.index))

            for x_col, x_lbl in [
                ("Delta_Et_P_1_3m_w199", "Transpiration_Partition_Delta_Et_P"),
                ("Delta_GPP_P_1_3m_w199", "PureRS_SIF_Partition_Delta_GPP_P"),
                (et_res_col, "NoDenom_Deseas_Et_anom_excess_mm"),
            ]:
                res = fe_ols_cluster(
                    d_sub,
                    y_col=y_col,
                    x_cols=[x_col] + met_ctrls + [init_c],
                    cluster_col="cluster_5deg",
                    fe_col="basin_id",
                    min_obs=35,
                )
                if res is None or x_col not in res["coefs"]:
                    continue
                cf = res["coefs"][x_col]
                rows_3c.append(
                    {
                        "stratum": s_name,
                        "dep_var": dep_lbl,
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

    df_3c = pd.DataFrame(rows_3c)
    df_3c.to_csv(OUT_PHASE2 / "mod3_h2_smsa_vs_gwsa_interception.csv", index=False)
    logger.info("Saved H2 SMSA vs GWSA propagation -> mod3_h2_smsa_vs_gwsa_interception.csv (%d rows)", len(df_3c))


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Phase 2 Module 3: GRACE Vertical TWSA–GWSA Decomposition & Five-Tier Cascade ===")
    times_300, basin_ids_b5, vert_arrs = build_or_load_vertical_panel(logger)
    run_vertical_cascade_analyses(times_300, basin_ids_b5, vert_arrs, logger)
    logger.info("=== Completed Phase 2 Module 3 in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
