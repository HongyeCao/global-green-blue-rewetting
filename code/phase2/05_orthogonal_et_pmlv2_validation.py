#!/usr/bin/env python3
"""
Phase 2 — Module 5: Orthogonal Stomatal-Conductance Evapotranspiration Validation via PML-v2
(`src/phase2/05_orthogonal_et_pmlv2_validation.py`)

Strict Data Isolation:
  - Queries official Google Earth Engine Penman–Monteith–Leuning v2.2a product
    (`projects/pml_evapotranspiration/PML/OUTPUT/PML_V22a`, non-deprecated successor to
    `CAS/IGSNRR/PML/V2_v017`, valid window 2000-03..2024-12 = 298 months; 2000-01..02 strictly NaN),
    extracting pure canopy transpiration `Ec` and total evapotranspiration `ET` (`scale = 0.01 mm/day`,
    converted to monthly depth `mm/month`), and integrating onto:
      * Panel A: 4,638 Caravan gauge catchment polygons (`caravan_qualified_catchments.gpkg`)
      * Panel B: 2,183 HydroBASINS Level-05 polygons (`BasinATLAS_v10_lev05.gpkg`)
    using exact 0.05-deg sub-pixel cosine-latitude fractional polygon weights.
  - Caches tidy monthly panel at `data/processed/pmlv2_basin_monthly.parquet`.

Outputs:
  - `data/processed/pmlv2_basin_monthly.parquet`
  - `outputs/phase2/mod5_pmlv2_vs_gleam_qc.csv`
  - `outputs/phase2/mod5_h2_pmlv2_interception_main.csv`
  - `outputs/phase2/mod5_h2_pmlv2_7bin_aridity_phase.csv`
  - `outputs/phase2/mod5_phase_curve_concordance.csv`
"""

from __future__ import annotations

import calendar
import concurrent.futures
import logging
import math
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
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase2_05_orthogonal_et_pmlv2_validation.log"

PML_PARQUET_OUT = PROC_DIR / "pmlv2_basin_monthly.parquet"
GEE_PROJECT = "weibei-dryland-research"
GEE_HIGHVOL_URL = "https://earthengine-highvolume.googleapis.com"
PML_ASSET_ID = "projects/pml_evapotranspiration/PML/OUTPUT/PML_V22a"

N_LAT = 540
N_LON = 1440
GRID_WEST, GRID_SOUTH, GRID_EAST, GRID_NORTH = -180.0, -60.0, 180.0, 75.0
SUB_FACTOR = 5
MAX_REC_MONTHS = 24


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_mod5")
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
        X_raw = sub[x_cols].to_numpy(dtype=np.float64)
        X_tilde = X_raw - sub.groupby(fe_col)[x_cols].transform("mean").to_numpy(dtype=np.float64)
        param_names = list(x_cols)
    else:
        n_fe = 0
        y_raw = sub[y_col].to_numpy(dtype=np.float64)
        y_tilde = y_raw.copy()
        X_raw = sub[x_cols].to_numpy(dtype=np.float64)
        X_tilde = np.column_stack([np.ones(len(sub), dtype=np.float64), X_raw])
        param_names = ["const"] + list(x_cols)

    col_norms = np.linalg.norm(X_tilde, axis=0)
    focal_name = x_cols[0]
    if col_norms[param_names.index(focal_name)] < 1e-10:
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
        "r2_within": r2_within,
        "coefs": coefs,
    }


# ===========================================================================
# Exact Bounding-Box Fractional Polygon Weight Matrix (Handles Overlapping Polygons)
# ===========================================================================
def build_polygon_weight_matrix(gdf: gpd.GeoDataFrame, logger: logging.Logger, label: str) -> sparse.csr_matrix:
    dlat = (GRID_NORTH - GRID_SOUTH) / N_LAT
    dlon = (GRID_EAST - GRID_WEST) / N_LON
    lats_asc = GRID_SOUTH + (np.arange(N_LAT, dtype=np.float64) + 0.5) * dlat
    cos_lat = np.cos(np.deg2rad(lats_asc))

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []

    for b_idx, geom in enumerate(gdf.geometry.tolist()):
        if geom is None or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(math.floor((minx - GRID_WEST) / dlon)))
        c1 = min(N_LON, int(math.ceil((maxx - GRID_WEST) / dlon)))
        r0 = max(0, int(math.floor((miny - GRID_SOUTH) / dlat)))
        r1 = min(N_LAT, int(math.ceil((maxy - GRID_SOUTH) / dlat)))
        if c1 <= c0 or r1 <= r0:
            continue

        bh, bw = r1 - r0, c1 - c0
        b_west = GRID_WEST + c0 * dlon
        b_east = GRID_WEST + c1 * dlon
        b_south = GRID_SOUTH + r0 * dlat
        b_north = GRID_SOUTH + r1 * dlat

        sf = 1 if (bh * bw > 6400) else (2 if (bh * bw > 900) else SUB_FACTOR)
        sub_h, sub_w = bh * sf, bw * sf
        tfm = from_bounds(b_west, b_south, b_east, b_north, sub_w, sub_h)
        mask_nh = rasterize([(geom, 1)], out_shape=(sub_h, sub_w), transform=tfm, fill=0, dtype=np.uint8, all_touched=False)
        if not mask_nh.any():
            mask_nh = rasterize([(geom, 1)], out_shape=(sub_h, sub_w), transform=tfm, fill=0, dtype=np.uint8, all_touched=True)
        if not mask_nh.any():
            continue

        mask_asc = mask_nh[::-1, :]
        frac = mask_asc.reshape(bh, sf, bw, sf).mean(axis=(1, 3)) if sf > 1 else mask_asc.astype(np.float64)
        nz_r, nz_c = np.nonzero(frac > 0.0)
        if nz_r.size == 0:
            continue

        abs_r = r0 + nz_r
        abs_c = c0 + nz_c
        w = frac[nz_r, nz_c] * cos_lat[abs_r]
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            continue
        w = w / w_sum
        flat_idx = abs_r * N_LON + abs_c
        rows_list.append(np.full(flat_idx.size, b_idx, dtype=np.int32))
        cols_list.append(flat_idx.astype(np.int32))
        vals_list.append(w.astype(np.float64))

    W = sparse.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(len(gdf), N_LAT * N_LON),
        dtype=np.float64,
    )
    logger.info("Built %s polygon weight matrix: shape=%s, nnz=%d", label, W.shape, W.nnz)
    return W


def masked_basin_weighted_mean(W: sparse.csr_matrix, grid_2d_asc: np.ndarray) -> np.ndarray:
    flat = grid_2d_asc.ravel().astype(np.float64)
    valid = np.isfinite(flat)
    num = W @ np.where(valid, flat, 0.0)
    den = W @ valid.astype(np.float64)
    return np.where(den >= 0.15, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)


def _fetch_one_month_pmlv2(ym: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
    yr, mo = ym
    ndays = float(calendar.monthrange(yr, mo)[1])
    start_d = f"{yr:04d}-{mo:02d}-01"
    next_yr, next_mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    end_d = f"{next_yr:04d}-{next_mo:02d}-01"

    # PML_V22a stores daily rates * 100 (0.01 mm/day); monthly total mm = mean_raw * 0.01 * days_in_month
    ic = ee.ImageCollection(PML_ASSET_ID).filterDate(start_d, end_d)
    img = ic.select(["Ec", "ET"]).mean().multiply(0.01 * ndays).toFloat().unmask(-99999.0)
    params = {
        "format": "GEO_TIFF",
        "crs": "EPSG:4326",
        "crsTransform": [0.25, 0.0, -180.0, 0.0, -0.25, 75.0],
        "dimensions": "1440x540",
    }
    for attempt in range(1, 6):
        try:
            url = img.getDownloadURL(params)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with rasterio.MemoryFile(r.content) as mf:
                with mf.open() as src:
                    arr = src.read().astype(np.float32)  # (2, 540, 1440)
            arr = np.where((arr <= -9000.0) | (arr < 0.0), np.nan, arr)
            return yr, mo, arr[:, ::-1, :]  # ascending lat
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError(f"PML-v2 fetch failed for {yr}-{mo:02d}")


def build_or_load_pmlv2_parquet(logger: logging.Logger) -> Tuple[pd.DatetimeIndex, List[str], List[str], Dict[str, np.ndarray]]:
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        t_var = dsa.variables["time"]
        base_str = t_var.units.split("since", 1)[1].strip()
        times_300 = pd.DatetimeIndex(
            pd.Timestamp(base_str) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D")
        )
        ids_a = [str(x) for x in dsa.variables["basin_id"][:]]
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        ids_b = [str(x) for x in dsb.variables["basin_id"][:]]

    n_a, n_b, n_t = len(ids_a), len(ids_b), len(times_300)
    expected_rows = (n_a + n_b) * n_t

    if PML_PARQUET_OUT.exists():
        df_pq = pd.read_parquet(PML_PARQUET_OUT)
        if len(df_pq) == expected_rows and all(c in df_pq.columns for c in ["panel", "basin_id", "date", "Ec_pml_mm", "ET_pml_mm"]):
            logger.info("Loaded cached PML-v2 parquet -> %s (%.2f MB)", PML_PARQUET_OUT.name, PML_PARQUET_OUT.stat().st_size / 1e6)
            sub_a = df_pq[df_pq["panel"] == "PanelA_Caravan"]
            sub_b = df_pq[df_pq["panel"] == "PanelB_Lev05"]
            mats = {
                "Ec_A": sub_a["Ec_pml_mm"].to_numpy(dtype=np.float32).reshape(n_a, n_t),
                "ET_A": sub_a["ET_pml_mm"].to_numpy(dtype=np.float32).reshape(n_a, n_t),
                "Ec_B": sub_b["Ec_pml_mm"].to_numpy(dtype=np.float32).reshape(n_b, n_t),
                "ET_B": sub_b["ET_pml_mm"].to_numpy(dtype=np.float32).reshape(n_b, n_t),
            }
            return times_300, ids_a, ids_b, mats

    ee.Initialize(project=GEE_PROJECT, opt_url=GEE_HIGHVOL_URL)

    gdf_a = gpd.read_file(RAW_DIR / "caravan" / "caravan_qualified_catchments.gpkg")[["gauge_id", "geometry"]]
    gdf_a["gauge_id"] = gdf_a["gauge_id"].astype(str)
    gdf_a = gdf_a.set_index("gauge_id").loc[ids_a].reset_index()
    W_a = build_polygon_weight_matrix(gdf_a, logger, "PanelA_Caravan (4,638)")

    gdf_b = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf_b["HYBAS_ID"] = pd.to_numeric(gdf_b["HYBAS_ID"], errors="coerce").astype(np.int64).astype(str)
    gdf_b = gdf_b.set_index("HYBAS_ID").loc[ids_b].reset_index()
    W_b = build_polygon_weight_matrix(gdf_b, logger, "PanelB_Lev05 (2,183)")

    ec_a = np.full((n_a, n_t), np.nan, dtype=np.float32)
    et_a = np.full((n_a, n_t), np.nan, dtype=np.float32)
    ec_b = np.full((n_b, n_t), np.nan, dtype=np.float32)
    et_b = np.full((n_b, n_t), np.nan, dtype=np.float32)

    # Valid PML-v2 months: 2000-03 .. 2024-12 (298 months; 2000-01 and 2000-02 remain strictly NaN)
    ym_to_tidx = {(dt.year, dt.month): i for i, dt in enumerate(times_300)}
    ym_valid = [(dt.year, dt.month) for dt in times_300 if dt >= pd.Timestamp("2000-03-01")]

    logger.info("Fetching %d months (2000-03..2024-12) of PML-v2.2a Ec & ET from GEE...", len(ym_valid))
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as ex:
        for yr, mo, arr2 in ex.map(_fetch_one_month_pmlv2, ym_valid):
            ti = ym_to_tidx[(yr, mo)]
            ec_a[:, ti] = masked_basin_weighted_mean(W_a, arr2[0])
            et_a[:, ti] = masked_basin_weighted_mean(W_a, arr2[1])
            ec_b[:, ti] = masked_basin_weighted_mean(W_b, arr2[0])
            et_b[:, ti] = masked_basin_weighted_mean(W_b, arr2[1])
            done += 1
            if done % 60 == 0 or done == len(ym_valid):
                logger.info("  [PML-v2] %d / %d months aggregated onto 6,821 basins (%.1f s)", done, len(ym_valid), time.time() - t0)

    date_strs = times_300.strftime("%Y-%m-%d").to_numpy()
    df_a = pd.DataFrame(
        {
            "panel": "PanelA_Caravan",
            "basin_id": np.repeat(np.asarray(ids_a, dtype=object), n_t),
            "date": np.tile(date_strs, n_a),
            "Ec_pml_mm": ec_a.ravel(),
            "ET_pml_mm": et_a.ravel(),
        }
    )
    df_b = pd.DataFrame(
        {
            "panel": "PanelB_Lev05",
            "basin_id": np.repeat(np.asarray(ids_b, dtype=object), n_t),
            "date": np.tile(date_strs, n_b),
            "Ec_pml_mm": ec_b.ravel(),
            "ET_pml_mm": et_b.ravel(),
        }
    )
    df_all = pd.concat([df_a, df_b], ignore_index=True)
    df_all.to_parquet(PML_PARQUET_OUT, index=False, compression="snappy")
    logger.info("Saved PML-v2 monthly panel -> %s (%.2f MB, %d rows)", PML_PARQUET_OUT.name, PML_PARQUET_OUT.stat().st_size / 1e6, len(df_all))

    return times_300, ids_a, ids_b, {"Ec_A": ec_a, "ET_A": et_a, "Ec_B": ec_b, "ET_B": et_b}


# ===========================================================================
# Orthogonal H2 Reproduction & 7-Bin Aridity Phase-Transition Concordance
# ===========================================================================
def attach_pml_rewetting_predictors(
    ev_in: pd.DataFrame,
    times_300: pd.DatetimeIndex,
    panel_ids: List[str],
    ec_pml_bt: np.ndarray,
    tp_bt: np.ndarray,
    gleam_et_bt: np.ndarray,
    gpp_bt: np.ndarray,
) -> pd.DataFrame:
    ev = ev_in.copy()
    id_map = {bid: i for i, bid in enumerate(panel_ids)}
    dt_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(times_300)}
    months_1d = times_300.month.to_numpy(dtype=np.int32)
    n_b = len(panel_ids)

    tp_clim = np.full((n_b, 12), np.nan)
    ec_clim = np.full((n_b, 12), np.nan)
    gl_clim = np.full((n_b, 12), np.nan)
    gp_clim = np.full((n_b, 12), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m = months_1d == mo
            tp_clim[:, mo - 1] = np.nanmean(tp_bt[:, m], axis=1)
            ec_clim[:, mo - 1] = np.nanmean(ec_pml_bt[:, m], axis=1)
            gl_clim[:, mo - 1] = np.nanmean(gleam_et_bt[:, m], axis=1)
            gp_clim[:, mo - 1] = np.nanmean(gpp_bt[:, m], axis=1)

    n_ev = len(ev)
    p13 = pd.to_numeric(ev["P_post_1_3m"], errors="coerce").to_numpy(dtype=np.float64)
    kav = ev["avail_post_mo"].to_numpy(dtype=np.int32)
    bids = ev["basin_id"].astype(str).tolist()
    teds = ev["t_end_date"].astype(str).tolist()

    d_ec_p = np.full(n_ev, np.nan)
    d_ec_mm = np.full(n_ev, np.nan)
    d_gl_mm = np.full(n_ev, np.nan)
    d_gp_p = np.full(n_ev, np.nan)

    for i in range(n_ev):
        bi = id_map.get(bids[i], -1)
        tei = dt_map.get(teds[i], -1)
        if bi < 0 or tei < 0 or kav[i] < 3:
            continue
        s13 = slice(tei + 1, tei + 4)
        mo13 = months_1d[s13] - 1
        pc = float(np.sum(tp_clim[bi, mo13]))
        ecc = float(np.sum(ec_clim[bi, mo13]))
        glc = float(np.sum(gl_clim[bi, mo13]))
        gpc = float(np.sum(gp_clim[bi, mo13]))

        ec_seg = ec_pml_bt[bi, s13]
        gl_seg = gleam_et_bt[bi, s13]
        gp_seg = gpp_bt[bi, s13]

        if np.isfinite(ec_seg).all() and np.isfinite(ecc):
            ec_sum = float(np.sum(ec_seg))
            d_ec_mm[i] = ec_sum - ecc
            if np.isfinite(p13[i]) and p13[i] >= 15.0 and np.isfinite(pc) and pc >= 15.0:
                d_ec_p[i] = (ec_sum / p13[i]) - (ecc / pc)
        if np.isfinite(gl_seg).all() and np.isfinite(glc):
            d_gl_mm[i] = float(np.sum(gl_seg)) - glc
        if np.isfinite(gp_seg).all() and np.isfinite(p13[i]) and p13[i] >= 15.0 and np.isfinite(pc) and pc >= 15.0:
            d_gp_p[i] = (float(np.sum(gp_seg)) / p13[i]) - (gpc / pc)

    ev["Delta_Ec_pml_P_1_3m"] = d_ec_p
    ev["Delta_Ec_pml_mm_1_3m"] = d_ec_mm
    ev["Delta_Et_gleam_mm_1_3m"] = d_gl_mm
    ev["Delta_GPP_P_1_3m"] = d_gp_p
    return ev


def prepare_pml_h2_sample(df_in: pd.DataFrame, init_col: str) -> Tuple[pd.DataFrame, List[str]]:
    d = df_in[pd.to_numeric(df_in["P_post_1_3m"], errors="coerce") >= 30.0].copy()
    if len(d) < 35:
        return d, []

    p_arr = d["P_post_1_3m"].to_numpy(dtype=np.float64)
    sp_mat = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p_arr}))[:, 1:]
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

    d["Delta_Ec_pml_P_1_3m_w199"] = winsorize_1_99(d["Delta_Ec_pml_P_1_3m"])
    d["Delta_Et_P_1_3m_w199"] = winsorize_1_99(d["Delta_Et_P_1_3m"])
    d["Delta_GPP_P_1_3m_w199"] = winsorize_1_99(d["Delta_GPP_P_1_3m"])

    s1_c = sp_cols + ["VPD_post_1_3m", init_col]
    for raw_mm_c, out_exc_c in [
        ("Delta_Ec_pml_mm_1_3m", "Ec_pml_anom_excess_1_3m"),
        ("Delta_Et_gleam_mm_1_3m", "Et_gleam_anom_excess_1_3m"),
    ]:
        d[out_exc_c] = np.nan
        sub1 = d[[raw_mm_c, "basin_id"] + s1_c].dropna().copy()
        cnt1 = sub1.groupby("basin_id")[raw_mm_c].transform("count")
        sub1 = sub1[cnt1 >= 2].copy()
        if len(sub1) >= 35:
            y1_dm = (sub1[raw_mm_c] - sub1.groupby("basin_id")[raw_mm_c].transform("mean")).to_numpy(dtype=np.float64)
            X1_dm = (sub1[s1_c] - sub1.groupby("basin_id")[s1_c].transform("mean")).to_numpy(dtype=np.float64)
            b1, _, _, _ = np.linalg.lstsq(X1_dm, y1_dm, rcond=1e-10)
            d.loc[sub1.index, out_exc_c] = winsorize_1_99(pd.Series(y1_dm - X1_dm @ b1, index=sub1.index))

    ctrls = sp_cols + ["inv_P_post_1_3m", "P_post_1_6m", "spei_min", "drought_duration_mo", "VPD_post_1_3m", init_col]
    return d, ctrls


def lag_sustained_2m(z_1d: np.ndarray, t_end: int, k_avail: int, n_t: int, max_cap: int = MAX_REC_MONTHS) -> float:
    if k_avail < 2:
        return np.nan
    n_pairs = 0
    for k in range(1, min(k_avail, max_cap) + 1):
        if t_end + k + 1 >= n_t or k + 1 > k_avail + (1 if k_avail >= max_cap and t_end + k + 1 < n_t else 0):
            if k + 1 > k_avail:
                break
        z0 = float(z_1d[t_end + k])
        z1 = float(z_1d[t_end + k + 1])
        if np.isfinite(z0) and np.isfinite(z1):
            n_pairs += 1
            if z0 >= 0.0 and z1 >= 0.0:
                return float(k)
    if n_pairs < 2:
        return np.nan
    return float(max_cap) if k_avail >= max_cap else np.nan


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


def run_pmlv2_h2_validation(
    times_300: pd.DatetimeIndex,
    ids_a: List[str],
    ids_b: List[str],
    pml_mats: Dict[str, np.ndarray],
    logger: logging.Logger,
) -> None:
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        tp_a = np.ma.filled(dsa.variables["tp_mm"][:], np.nan).astype(np.float32)
        gl_a = np.ma.filled(dsa.variables["gleam_et_mm"][:], np.nan).astype(np.float32)
        gp_a = np.ma.filled(dsa.variables["gpp"][:], np.nan).astype(np.float32)
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        tp_b = np.ma.filled(dsb.variables["tp_mm"][:], np.nan).astype(np.float32)
        gl_b = np.ma.filled(dsb.variables["gleam_et_mm"][:], np.nan).astype(np.float32)
        gp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float32)
        csr_b = np.ma.filled(dsb.variables["csr_twsa_cm"][:], np.nan).astype(np.float32)
        jpl_b = np.ma.filled(dsb.variables["jpl_twsa_cm"][:], np.nan).astype(np.float32)

    # QC comparison between PML-v2 Ec and GLEAM Et across valid basin-months
    qc_rows = []
    for p_lbl, ec_m, et_m, gl_m in [
        ("PanelA_Caravan", pml_mats["Ec_A"], pml_mats["ET_A"], gl_a),
        ("PanelB_Lev05", pml_mats["Ec_B"], pml_mats["ET_B"], gl_b),
    ]:
        both = np.isfinite(ec_m) & np.isfinite(gl_m)
        r_ec_gl = float(np.corrcoef(ec_m[both], gl_m[both])[0, 1])
        qc_rows.append(
            {
                "panel": p_lbl,
                "n_valid_basin_months": int(both.sum()),
                "PML_Ec_mean_mm_mo": float(np.nanmean(ec_m)),
                "PML_ET_mean_mm_mo": float(np.nanmean(et_m)),
                "GLEAM_Et_mean_mm_mo": float(np.nanmean(gl_m)),
                "corr_monthly_PML_Ec_vs_GLEAM_Et": r_ec_gl,
            }
        )
    pd.DataFrame(qc_rows).to_csv(OUT_PHASE2 / "mod5_pmlv2_vs_gleam_qc.csv", index=False)

    ev_a = pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv")
    ev_a["basin_id"] = ev_a["basin_id"].astype(str)
    ev_a = attach_pml_rewetting_predictors(ev_a, times_300, ids_a, pml_mats["Ec_A"], tp_a, gl_a, gp_a)

    ev_b = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    ev_b["basin_id"] = ev_b["basin_id"].astype(str)
    ev_b = ev_b[ev_b["touches_grace_gap"] == 0].copy().reset_index(drop=True)
    ev_b = attach_pml_rewetting_predictors(ev_b, times_300, ids_b, pml_mats["Ec_B"], tp_b, gl_b, gp_b)

    # Compute T_blue_sust2m on Panel B CSR & JPL
    z_csr = compute_detrended_z(csr_b, times_300)
    z_jpl = compute_detrended_z(jpl_b, times_300)
    id_map_b = {bid: i for i, bid in enumerate(ids_b)}
    dt_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(times_300)}
    ts_csr, ts_jpl = np.full(len(ev_b), np.nan), np.full(len(ev_b), np.nan)
    for i, r in ev_b.iterrows():
        bi = id_map_b.get(str(r["basin_id"]), -1)
        tei = dt_map.get(str(r["t_end_date"]), -1)
        kavi = int(r["avail_post_mo"])
        if bi >= 0 and tei >= 0:
            ts_csr[i] = lag_sustained_2m(z_csr[bi], tei, kavi, len(times_300))
            ts_jpl[i] = lag_sustained_2m(z_jpl[bi], tei, kavi, len(times_300))
    ev_b["T_csr_sust2m"] = ts_csr
    ev_b["T_jpl_sust2m"] = ts_jpl

    blue_targets = [
        ("Caravan_Qobs", ev_a, "Def6_Q_total", "T_Q_total_sust2m", "zpre_Q_total"),
        ("Caravan_Qbase_Eck80", ev_a, "Def6_Q_base_eck80", "T_Q_base_eck80_sust2m", "zpre_Q_base_eck80"),
        ("GRACE_CSR_TWSA", ev_b, "Deficit_blue_csr_twsa_cm_6m", "T_csr_sust2m", "csr_twsa_cm_pre_tend_det"),
        ("GRACE_JPL_TWSA", ev_b, "Deficit_blue_jpl_twsa_cm_6m", "T_jpl_sust2m", "jpl_twsa_cm_pre_tend_det"),
    ]

    strata_defs = [
        ("RefNat_All_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("RefNat_Arid_Semiarid_0.2_0.65", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20) & (d["ai_oudin"] < 0.65)),
        ("RefNat_Subhumid_0.65_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.65) & (d["ai_oudin"] < 1.00)),
        ("RefNat_Humid_ge_1.0", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 1.00)),
    ]

    focals = [
        ("Delta_Ec_pml_P_1_3m_w199", "PMLv2_Transpiration_Partition_Delta_Ec_P"),
        ("Ec_pml_anom_excess_1_3m", "PMLv2_NoDenom_Deseas_Ec_anom_excess_mm"),
        ("Delta_Et_P_1_3m_w199", "GLEAM_Transpiration_Partition_Delta_Et_P"),
        ("Et_gleam_anom_excess_1_3m", "GLEAM_NoDenom_Deseas_Et_anom_excess_mm"),
        ("Delta_GPP_P_1_3m_w199", "GOSIF_PureRS_Partition_Delta_GPP_P"),
    ]

    rows_main: List[Dict[str, object]] = []
    for b_tag, df_src, def_col, sust_col, init_c in blue_targets:
        for s_name, s_fn in strata_defs:
            d_nl, ctrls = prepare_pml_h2_sample(df_src[s_fn(df_src)], init_c)
            if not ctrls:
                continue
            for y_col, y_short in [(def_col, "Deficit_blue_6m"), (sust_col, "T_blue_sust2m")]:
                for x_col, x_lbl in focals:
                    res = fe_ols_cluster(d_nl, y_col, [x_col] + ctrls, cluster_col="cluster_5deg", fe_col="basin_id", min_obs=35)
                    if res is None or x_col not in res["coefs"]:
                        continue
                    cf = res["coefs"][x_col]
                    rows_main.append(
                        {
                            "blue_observable": b_tag,
                            "stratum": s_name,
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
                        }
                    )
    df_main = pd.DataFrame(rows_main)
    df_main.to_csv(OUT_PHASE2 / "mod5_h2_pmlv2_interception_main.csv", index=False)

    # 7-Bin Continuous Aridity Index (AI) Phase-Transition Curve & Cross-Source Concordance
    ai_edges = [0.20, 0.45, 0.65, 0.85, 1.05, 1.30, 1.65, 99.0]
    ai_labels = [
        "Bin1_0.20_0.45_Arid",
        "Bin2_0.45_0.65_Semiarid",
        "Bin3_0.65_0.85_DrySubhumid",
        "Bin4_0.85_1.05_MoistSubhumid",
        "Bin5_1.05_1.30_LowHumid",
        "Bin6_1.30_1.65_MidHumid",
        "Bin7_ge_1.65_WetHumid",
    ]
    rows_7b: List[Dict[str, object]] = []
    for b_tag, df_src, def_col, _, init_c in blue_targets:
        sub_nat = df_src[(df_src["basin_class"] == "Reference_Natural") & (df_src["ai_oudin"] >= 0.20)].copy()
        for b_ord, (lo_a, hi_a, b_lbl) in enumerate(zip(ai_edges[:-1], ai_edges[1:], ai_labels), start=1):
            d_bin = sub_nat[(sub_nat["ai_oudin"] >= lo_a) & (sub_nat["ai_oudin"] < hi_a)]
            d_nl, ctrls = prepare_pml_h2_sample(d_bin, init_c)
            if not ctrls:
                continue
            for x_col, x_lbl in focals:
                res = fe_ols_cluster(d_nl, def_col, [x_col] + ctrls, cluster_col="cluster_5deg", fe_col="basin_id", min_obs=30)
                if res is None or x_col not in res["coefs"]:
                    continue
                cf = res["coefs"][x_col]
                rows_7b.append(
                    {
                        "blue_observable": b_tag,
                        "bin_order": b_ord,
                        "ai_bin": b_lbl,
                        "ai_median": float(d_nl["ai_oudin"].median()),
                        "focal_predictor": x_lbl,
                        "n_events": res["n_obs"],
                        "n_basins": res["n_fe"],
                        "beta_std": cf["beta_std"],
                        "se_std_cl5": cf["se_std_cl5"],
                        "p_cl5": cf["p_cl5"],
                    }
                )
    df_7b = pd.DataFrame(rows_7b)
    df_7b.to_csv(OUT_PHASE2 / "mod5_h2_pmlv2_7bin_aridity_phase.csv", index=False)

    # Compute 7-bin phase-transition concordance correlations across PML-v2, GLEAM, and GOSIF GPP/P
    conc_rows: List[Dict[str, object]] = []
    for b_tag in ["Caravan_Qobs", "Caravan_Qbase_Eck80", "GRACE_CSR_TWSA", "GRACE_JPL_TWSA"]:
        piv = df_7b[df_7b["blue_observable"] == b_tag].pivot(index="bin_order", columns="focal_predictor", values="beta_std")
        for c_pml, c_ref, pair_lbl in [
            ("PMLv2_Transpiration_Partition_Delta_Ec_P", "GLEAM_Transpiration_Partition_Delta_Et_P", "Partition_PMLv2_Ec/P_vs_GLEAM_Et/P"),
            ("PMLv2_Transpiration_Partition_Delta_Ec_P", "GOSIF_PureRS_Partition_Delta_GPP_P", "Partition_PMLv2_Ec/P_vs_GOSIF_GPP/P"),
            ("PMLv2_NoDenom_Deseas_Ec_anom_excess_mm", "GLEAM_NoDenom_Deseas_Et_anom_excess_mm", "NoDenom_PMLv2_ExcessEc_vs_GLEAM_ExcessEt"),
        ]:
            if c_pml in piv.columns and c_ref in piv.columns:
                pair_df = piv[[c_pml, c_ref]].dropna()
                if len(pair_df) >= 5:
                    rp, pp = stats.pearsonr(pair_df[c_pml], pair_df[c_ref])
                    rs, ps = stats.spearmanr(pair_df[c_pml], pair_df[c_ref])
                    conc_rows.append(
                        {
                            "blue_observable": b_tag,
                            "comparison": pair_lbl,
                            "n_bins": len(pair_df),
                            "pearson_r": float(rp),
                            "pearson_p": float(pp),
                            "spearman_rho": float(rs),
                            "spearman_p": float(ps),
                        }
                    )
    pd.DataFrame(conc_rows).to_csv(OUT_PHASE2 / "mod5_phase_curve_concordance.csv", index=False)
    logger.info("Saved PML-v2 H2 validation (%d main rows, %d 7-bin rows, %d concordance checks)", len(df_main), len(df_7b), len(conc_rows))


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Phase 2 Module 5: PML-v2 Orthogonal Transpiration Validation ===")
    times_300, ids_a, ids_b, pml_mats = build_or_load_pmlv2_parquet(logger)
    run_pmlv2_h2_validation(times_300, ids_a, ids_b, pml_mats, logger)
    logger.info("=== Completed Phase 2 Module 5 in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
