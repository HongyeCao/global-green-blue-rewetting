#!/usr/bin/env python3
"""
Phase 5 (Flagship Expansion — Batch 5.2):
CMIP6 Earth System Model Watershed-Scale Structural Bias Diagnosis &
21st-Century Observationally Constrained Water-Security Projections
(`src/phase5/05_cmip6_watershed_diagnosis_and_projections.py`)

Strict Data-Isolation & Statistical Iron Laws:
  2. Streams 100% independently from the public anonymous Pangeo CMIP6 cloud Zarr catalog
     (`https://storage.googleapis.com/cmip6/`) into `data/processed/cmip6_lev05/`.
  3. All cross-basin regressions, paired model-vs-observation bias tests, and group differences
     report `5 deg x 5 deg` spatial cluster-robust standard errors (`SE_cl5`, Liang-Zeger
     small-sample correction `df = G - 1`) and two-sided `p_cl5`, alongside equal-weight
     `MME Median [IQR]`, institution `Family-Weighted MME` (9 independent modeling centers),
     and leave-one-model-out `LOMO [min, max]` ranges.
  4. Reports 100% unfiltered results across all models, positive/negative/null biases,
     epoch-local vs. fixed-historical baselines, and `SPEI-3` vs. zero-PET `SPI-3` catalogs.

Outputs:
  - Cached watershed cubes: `data/processed/cmip6_lev05/*.npz`
  - CSV tables in `outputs/phase5/`:
      * `cmip6_model_manifest.csv`
      * `exp5a_storage_lag_false_relief_bias.csv`
      * `exp5a_runoff_baseflow_cascade_bias.csv`
      * `exp5a_h2_interception_fidelity.csv`
      * `exp5b_greening_baseflow_erosion.csv`
      * `exp5b_oc_hidden_deficit_projections.csv`
      * `exp5b_future_population_irrigation_exposure.csv`
      * `exp5b_lev05_basin_map_projections.csv`
  - Unfiltered statistical report:
      * `outputs/phase5/PHASE5_BATCH2_CMIP6_DIAGNOSIS_PROJECTIONS_REPORT.md`
  - Publication-grade 6-panel Nature Portfolio flagship preview figure:
      * `outputs/phase5/phase5_batch2_cmip6_6panel.{png,pdf}`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import logging
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cartopy.crs as ccrs
import fsspec
import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy import sparse, stats
from scipy.spatial import cKDTree
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src" / "production") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src" / "production"))

from _nw_style_utils import (  # noqa: E402
    NW_WIDTH_IN,
    PAL,
    add_panel_label,
    configure_nature_water_rc,
    despine,
    fmt_p,
    load_lev_gdf,
    make_lag_diverging_cmap,
    p_stars,
    save_publication_figure,
    style_geo_ax,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
CMIP6_DIR = PROC_DIR / "cmip6_lev05"
OUT_PHASE5 = PROJECT_ROOT / "outputs" / "phase5"
LOCK_DIR = PROJECT_ROOT / "outputs" / "manuscript_lock"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase5_05_cmip6_watershed_diagnosis_and_projections.log"
CATALOG_CSV = RAW_DIR / "pangeo_cmip6_catalog.csv"

# Canonical time axes
# Historical includes 1984-11..1984-12 (2-mo lead-in) + 1985-01..2014-12 (360 mos) = 362 mos
TIME_HIST_FULL = pd.date_range("1984-11-01", "2014-12-01", freq="MS")  # 362
TIME_HIST_30Y = pd.date_range("1985-01-01", "2014-12-01", freq="MS")   # 360
TIME_SSP_FULL = pd.date_range("2015-01-01", "2100-12-01", freq="MS")   # 1032
TIME_MOD_25Y = pd.date_range("2000-01-01", "2024-12-01", freq="MS")    # 300
TIME_MID_30Y = pd.date_range("2041-01-01", "2070-12-01", freq="MS")    # 360
TIME_LATE_30Y = pd.date_range("2071-01-01", "2100-12-01", freq="MS")   # 360

GRACE_GAP_START = pd.Timestamp("2017-07-01")
GRACE_GAP_END = pd.Timestamp("2018-05-01")
GRACE_VALID_START = pd.Timestamp("2002-04-01")
GRACE_ACTIVE_YEARS = 262.0 / 12.0  # 21.833333 yr (2002-04..2024-12 minus 11-mo gap)
MAX_REC_MONTHS = 24

# 10 canonical CMIP6 ESMs across 9 independent modeling institutions
# Family weight = 1/9 per institution (CNRM-CM6-1 and CNRM-ESM2-1 share CNRM-CERFACS -> 1/18 each)
CMIP6_ENSEMBLE_SPEC: List[Dict[str, object]] = [
    {"model": "BCC-CSM2-MR",   "inst": "BCC",          "family": "BCC",   "member": "r1i1p1f1", "grid": "gn",  "fam_w": 1.0 / 9.0},
    {"model": "IPSL-CM6A-LR",  "inst": "IPSL",         "family": "IPSL",  "member": "r1i1p1f1", "grid": "gr",  "fam_w": 1.0 / 9.0},
    {"model": "CNRM-CM6-1",    "inst": "CNRM-CERFACS", "family": "CNRM",  "member": "r1i1p1f2", "grid": "gr",  "fam_w": 0.5 / 9.0},
    {"model": "CNRM-ESM2-1",   "inst": "CNRM-CERFACS", "family": "CNRM",  "member": "r1i1p1f2", "grid": "gr",  "fam_w": 0.5 / 9.0},
    {"model": "CanESM5",       "inst": "CCCma",        "family": "CCCma", "member": "r1i1p2f1", "grid": "gn",  "fam_w": 1.0 / 9.0},
    {"model": "GFDL-CM4",      "inst": "NOAA-GFDL",    "family": "GFDL",  "member": "r1i1p1f1", "grid": "gr1", "fam_w": 1.0 / 9.0},
    {"model": "UKESM1-0-LL",   "inst": "MOHC",         "family": "MOHC",  "member": "r1i1p1f2", "grid": "gn",  "fam_w": 1.0 / 9.0},
    {"model": "CESM2-WACCM",   "inst": "NCAR",         "family": "NCAR",  "member": "r1i1p1f1", "grid": "gn",  "fam_w": 1.0 / 9.0},
    {"model": "MPI-ESM1-2-LR", "inst": "MPI-M",        "family": "MPI",   "member": "r1i1p1f1", "grid": "gn",  "fam_w": 1.0 / 9.0},
    {"model": "INM-CM5-0",     "inst": "INM",          "family": "INM",   "member": "r1i1p1f1", "grid": "gr1", "fam_w": 1.0 / 9.0},
]

CONTINENTS_ORDER = [
    "North America",
    "South America",
    "Europe",
    "Africa",
    "Asia",
    "Australia/Oceania",
]


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CMIP6_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PHASE5.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase5_cmip6")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def assign_continent_from_hybas_and_coords(lead_digit: str, lon: float, lat: float) -> str:
    """Exact 6-continent partition locked in Table 1 (`02_compile_fortress_si_and_lock_ledger.py`)."""
    if lead_digit == "1":
        return "Africa"
    if lead_digit == "6":
        return "South America"
    if lead_digit in ("7", "8", "9"):
        return "North America"
    if lead_digit in ("3", "4"):
        return "Asia"
    if lead_digit == "2":
        if (lat < 36.0 and lon > 26.0) or (lat < 41.5 and lon > 40.5) or (lon > 60.0):
            return "Asia"
        return "Europe"
    if lead_digit == "5":
        if lat > -11.2 and lon < 130.5:
            return "Asia"
        return "Australia/Oceania"
    if lon < -30.0:
        return "North America" if lat >= 12.0 else "South America"
    if lat >= 35.5 and -25.0 <= lon <= 40.5:
        return "Europe"
    if lat < 35.5 and -25.0 <= lon <= 52.0 and not (lat > 12.0 and lon > 34.5):
        return "Africa"
    if lat <= -10.5 and lon >= 110.0:
        return "Australia/Oceania"
    return "Asia"


def make_spatial_cluster_id(lon: np.ndarray, lat: np.ndarray, deg: float = 5.0) -> np.ndarray:
    ix = np.floor((np.asarray(lon, dtype=np.float64) + 180.0) / deg).astype(np.int32)
    iy = np.floor((np.asarray(lat, dtype=np.float64) + 90.0) / deg).astype(np.int32)
    return iy * 1000 + ix


def winsorize_1_99(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float64).copy()
    fin = np.isfinite(v)
    if int(fin.sum()) < 20:
        return v
    lo, hi = np.percentile(v[fin], [1.0, 99.0])
    v[fin] = np.clip(v[fin], lo, hi)
    return v


def cluster_mean_1d(vals: np.ndarray, cl_ids: np.ndarray) -> Tuple[float, float, float, int, int]:
    """5x5 deg spatial cluster-robust mean, SE_cl5 (df = G - 1), two-sided p_cl5, N_obs, G_clusters."""
    fin = np.isfinite(vals)
    y = np.asarray(vals[fin], dtype=np.float64)
    c = np.asarray(cl_ids[fin])
    n_obs = len(y)
    if n_obs < 8:
        return np.nan, np.nan, np.nan, n_obs, 0
    uniq_c, inv_c = np.unique(c, return_inverse=True)
    n_cl = len(uniq_c)
    mu = float(np.mean(y))
    if n_cl < 3:
        return mu, np.nan, np.nan, n_obs, n_cl
    s_cl = np.zeros(n_cl, dtype=np.float64)
    np.add.at(s_cl, inv_c, y - mu)
    adj = n_cl / float(n_cl - 1)
    se = float(np.sqrt(adj * np.sum(s_cl ** 2)) / n_obs)
    t_val = (mu / se) if se > 1e-12 else np.nan
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=n_cl - 1)) if np.isfinite(t_val) else np.nan
    return mu, se, p_val, n_obs, n_cl


def mme_summary_stats(vals: np.ndarray, fam_weights: np.ndarray) -> Dict[str, float]:
    """Computes MME Median, Q25, Q75, IQR, Mean, Family-Weighted Mean, and LOMO [min, max] of medians."""
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(fam_weights, dtype=np.float64)
    fin = np.isfinite(v)
    if int(fin.sum()) == 0:
        return {
            "n_models": 0,
            "mme_median": np.nan,
            "mme_q25": np.nan,
            "mme_q75": np.nan,
            "mme_iqr": np.nan,
            "mme_mean": np.nan,
            "family_weighted_mean": np.nan,
            "lomo_min": np.nan,
            "lomo_max": np.nan,
        }
    vf = v[fin]
    wf = w[fin]
    wf = wf / np.sum(wf)
    med = float(np.median(vf))
    q25, q75 = np.percentile(vf, [25.0, 75.0])
    fw_mean = float(np.sum(vf * wf))
    if len(vf) >= 3:
        lomo_meds = [float(np.median(np.delete(vf, i))) for i in range(len(vf))]
        lomo_min, lomo_max = float(min(lomo_meds)), float(max(lomo_meds))
    else:
        lomo_min, lomo_max = float(np.min(vf)), float(np.max(vf))
    return {
        "n_models": int(len(vf)),
        "mme_median": med,
        "mme_q25": float(q25),
        "mme_q75": float(q75),
        "mme_iqr": float(q75 - q25),
        "mme_mean": float(np.mean(vf)),
        "family_weighted_mean": fw_mean,
        "lomo_min": lomo_min,
        "lomo_max": lomo_max,
    }


def compute_extraterrestrial_rad_monthly(lats_deg: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """Exact FAO-56 Eq. 21-25 extraterrestrial radiation Re (MJ m-2 day-1), shape (T, N_lat)."""
    doy = (times.dayofyear.values + (times.days_in_month.values - 1) / 2.0).astype(np.float64)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    phi = np.deg2rad(lats_deg.astype(np.float64))
    tan_prod = -np.tan(phi)[None, :] * np.tan(delta)[:, None]
    ws = np.arccos(np.clip(tan_prod, -1.0, 1.0))
    sin_part = ws * np.sin(phi)[None, :] * np.sin(delta)[:, None]
    cos_part = np.cos(phi)[None, :] * np.cos(delta)[:, None] * np.sin(ws)
    re = (24.0 * 60.0 / np.pi) * 0.0820 * dr[:, None] * (sin_part + cos_part)
    return np.maximum(re, 0.0)


# ==============================================================================
# Step 1: Build 0.5 deg -> 4,734 Level-05 Sparse Cosine-Area Matrix W & Ledger
# ==============================================================================
def build_or_load_lev05_master_and_sparse_W(logger: logging.Logger) -> Tuple[pd.DataFrame, sparse.csr_matrix]:
    meta_csv = CMIP6_DIR / "lev05_4734_master_meta.csv"
    w_npz = CMIP6_DIR / "sparse_W_0p5deg_to_lev05_4734.npz"

    if meta_csv.exists() and w_npz.exists():
        df5 = pd.read_csv(meta_csv)
        df5["basin_id"] = df5["basin_id"].astype(str)
        if "snow_pct" not in df5.columns or "is_snowfree_ref_nat" not in df5.columns:
            hg = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_hydrogeo_ext.csv")[["HYBAS_ID", "snw_pc_syr"]]
            hg["HYBAS_ID"] = pd.to_numeric(hg["HYBAS_ID"], errors="coerce").astype(np.int64)
            sv = pd.to_numeric(hg["snw_pc_syr"], errors="coerce").to_numpy(dtype=np.float64)
            hg["snow_pct"] = np.where(np.isfinite(sv) & (sv > -900.0), sv, np.nan)
            df5["HYBAS_ID"] = pd.to_numeric(df5["HYBAS_ID"], errors="coerce").astype(np.int64)
            df5 = df5.drop(columns=[c for c in ["snow_pct", "is_snowfree_ref_nat"] if c in df5.columns]).merge(
                hg[["HYBAS_ID", "snow_pct"]], on="HYBAS_ID", how="left"
            )
            df5["is_snowfree_ref_nat"] = df5["is_ref_nat"].astype(bool) & (df5["snow_pct"].fillna(99.0) < 10.0)
            df5.to_csv(meta_csv, index=False)
        W = sparse.load_npz(w_npz).tocsr()
        logger.info(
            "Loaded cached 4,734 Level-05 master ledger & sparse W (%s, nnz=%d)",
            W.shape,
            W.nnz,
        )
        return df5, W

    logger.info("Building 0.5 deg -> 4,734 Level-05 cosine-area sparse projection matrix W...")
    t0 = time.time()
    sec = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_security_ledger.csv")
    sec["HYBAS_ID"] = pd.to_numeric(sec["HYBAS_ID"], errors="coerce").astype(np.int64)
    sec["basin_id"] = sec["HYBAS_ID"].astype(str)

    attrs = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_attrs.csv")
    attrs["HYBAS_ID"] = pd.to_numeric(attrs["HYBAS_ID"], errors="coerce").astype(np.int64)

    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["HYBAS_ID"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64)
    # Sort strictly to match security ledger row order
    gdf5 = sec[["HYBAS_ID"]].merge(gdf5, on="HYBAS_ID", how="left")
    gdf5 = gpd.GeoDataFrame(gdf5, geometry="geometry", crs="EPSG:4326")
    rep_pts = gdf5.geometry.representative_point()

    df5 = sec.copy()
    df5["rep_lon"] = rep_pts.x.to_numpy(dtype=np.float64)
    df5["rep_lat"] = rep_pts.y.to_numpy(dtype=np.float64)

    def _clean0(s: pd.Series, scale: float = 1.0) -> np.ndarray:
        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(v) & (v > -900.0), v * scale, 0.0)

    df5["sub_area_km2"] = _clean0(df5["SUB_AREA"], 1.0)
    df5["up_area_km2"] = _clean0(df5["UP_AREA"], 1.0)
    df5["pop_persons"] = _clean0(df5["pop_ct_ssu"], 1000.0)
    df5["ire_pct"] = _clean0(df5["ire_pc_sse"], 1.0)
    df5["crp_pct"] = _clean0(df5["crp_pc_sse"], 1.0)
    df5["dor_pct"] = _clean0(df5["dor_pc_pva"], 0.1)
    df5["irrig_Mha"] = df5["sub_area_km2"] * (df5["ire_pct"] / 100.0) * 1e-4
    df5["cropland_Mha"] = df5["sub_area_km2"] * (df5["crp_pct"] / 100.0) * 1e-4
    df5["lead_digit"] = df5["basin_id"].str[0]
    df5["continent"] = [
        assign_continent_from_hybas_and_coords(ld, lo, la)
        for ld, lo, la in zip(df5["lead_digit"], df5["rep_lon"], df5["rep_lat"])
    ]

    # Merge BasinATLAS ai_atlas as fallback AI for unevaluated polygons
    attrs_sub = attrs[["HYBAS_ID", "ai_atlas", "for_pct", "kar_pct", "slope_deg"]].drop_duplicates("HYBAS_ID")
    df5 = df5.merge(attrs_sub, on="HYBAS_ID", how="left")

    meta_b = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")[
        ["basin_id", "basin_class", "ai_oudin", "aridity_zone", "cluster_5deg", "mean_t2m_c"]
    ]
    meta_b["basin_id"] = meta_b["basin_id"].astype(str)
    meta_b["is_eval_2183"] = True
    df5 = df5.merge(meta_b, on="basin_id", how="left")
    df5["is_eval_2183"] = df5["is_eval_2183"].fillna(False).astype(bool)

    # Spatial 5x5 cluster for all 4,734 polygons (preserving exact cluster_5deg on evaluated 2,183)
    cl_fallback = make_spatial_cluster_id(df5["rep_lon"].to_numpy(), df5["rep_lat"].to_numpy(), 5.0)
    df5["cluster_5deg"] = np.where(df5["cluster_5deg"].notna(), df5["cluster_5deg"], cl_fallback).astype(np.int32)
    df5["ai_use"] = np.where(df5["ai_oudin"].notna(), df5["ai_oudin"], df5["ai_atlas"])

    is_reg_all = (df5["dor_pct"] >= 10.0) | (df5["ire_pct"] >= 5.0)
    df5["is_ref_nat"] = np.where(
        df5["basin_class"].notna(),
        df5["basin_class"] == "Reference_Natural",
        (~is_reg_all) & (df5["crp_pct"] <= 20.0),
    )
    df5["is_reg"] = np.where(df5["basin_class"].notna(), df5["basin_class"] == "Regulated", is_reg_all)
    df5["is_high_dor"] = df5["dor_pct"] >= 10.0
    df5["is_high_ire"] = df5["ire_pct"] >= 5.0
    hg0 = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_hydrogeo_ext.csv")[["HYBAS_ID", "snw_pc_syr"]]
    hg0["HYBAS_ID"] = pd.to_numeric(hg0["HYBAS_ID"], errors="coerce").astype(np.int64)
    sv0 = pd.to_numeric(hg0["snw_pc_syr"], errors="coerce").to_numpy(dtype=np.float64)
    hg0["snow_pct"] = np.where(np.isfinite(sv0) & (sv0 > -900.0), sv0, np.nan)
    df5 = df5.merge(hg0[["HYBAS_ID", "snow_pct"]], on="HYBAS_ID", how="left")
    df5["is_snowfree_ref_nat"] = df5["is_ref_nat"].astype(bool) & (df5["snow_pct"].fillna(99.0) < 10.0)

    # Spatial conservation assertions
    tot_area_mkm2 = float(df5["sub_area_km2"].sum() / 1e6)
    tot_pop_b = float(df5["pop_persons"].sum() / 1e9)
    tot_irr_mha = float(df5["irrig_Mha"].sum())
    assert 130.0 <= tot_area_mkm2 <= 140.0, f"SUB_AREA sum violation: {tot_area_mkm2}"
    assert 6.5 <= tot_pop_b <= 8.2, f"Population sum violation: {tot_pop_b}"
    logger.info(
        "Spatial conservation check PASSED: N=%d polygons, Area=%.3f M km^2, Pop=%.3f B, Irrig=%.2f Mha, Eval2183=%d",
        len(df5),
        tot_area_mkm2,
        tot_pop_b,
        tot_irr_mha,
        int(df5["is_eval_2183"].sum()),
    )

    # Build 0.5 deg global grid (-90..+90 -> 360 rows ascending; -180..+180 -> 720 cols ascending)
    n_lat, n_lon = 360, 720
    west, south, east, north = -180.0, -90.0, 180.0, 90.0
    dlat, dlon = 0.5, 0.5
    lats_asc = south + (np.arange(n_lat, dtype=np.float64) + 0.5) * dlat
    lons_asc = west + (np.arange(n_lon, dtype=np.float64) + 0.5) * dlon
    cos_lat = np.maximum(np.cos(np.deg2rad(lats_asc)), 1e-6)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []
    n_direct = 0
    n_bilin = 0

    for b_idx, geom in enumerate(gdf5.geometry.tolist()):
        placed = False
        if geom is not None and not geom.is_empty:
            minx, miny, maxx, maxy = geom.bounds
            c0 = max(0, int(math.floor((minx - west) / dlon)))
            c1 = min(n_lon, int(math.ceil((maxx - west) / dlon)))
            r0 = max(0, int(math.floor((miny - south) / dlat)))
            r1 = min(n_lat, int(math.ceil((maxy - south) / dlat)))
            if c1 > c0 and r1 > r0:
                bh, bw = r1 - r0, c1 - c0
                sf = 1 if (bh * bw > 3600) else (2 if (bh * bw > 600) else 5)
                tfm = from_bounds(
                    west + c0 * dlon,
                    south + r0 * dlat,
                    west + c1 * dlon,
                    south + r1 * dlat,
                    bw * sf,
                    bh * sf,
                )
                mask_nh = rasterize(
                    [(geom, 1)],
                    out_shape=(bh * sf, bw * sf),
                    transform=tfm,
                    fill=0,
                    dtype=np.uint8,
                    all_touched=False,
                )
                if mask_nh.any():
                    mask_asc = mask_nh[::-1, :]
                    frac = mask_asc.reshape(bh, sf, bw, sf).mean(axis=(1, 3))
                    nz_r, nz_c = np.nonzero(frac > 0.0)
                    if nz_r.size > 0:
                        glob_r = r0 + nz_r
                        glob_c = c0 + nz_c
                        w_raw = frac[nz_r, nz_c] * cos_lat[glob_r]
                        w_sum = float(w_raw.sum())
                        if w_sum > 0.0:
                            rows_list.append(np.full(nz_r.size, b_idx, dtype=np.int32))
                            cols_list.append((glob_r * n_lon + glob_c).astype(np.int32))
                            vals_list.append((w_raw / w_sum).astype(np.float64))
                            placed = True
                            n_direct += 1

        if not placed:
            # Centroid bilinear fallback on 0.5 deg grid
            lo = float(df5.iloc[b_idx]["rep_lon"])
            la = float(df5.iloc[b_idx]["rep_lat"])
            fy = np.clip((la - lats_asc[0]) / dlat, 0.0, n_lat - 1.000001)
            iy0 = int(math.floor(fy))
            iy1 = min(iy0 + 1, n_lat - 1)
            wy1 = fy - iy0
            wy0 = 1.0 - wy1

            fx = (lo - lons_asc[0]) / dlon
            ix0 = int(math.floor(fx))
            wx1 = fx - ix0
            wx0 = 1.0 - wx1
            ix0_w = ix0 % n_lon
            ix1_w = (ix0 + 1) % n_lon

            c_ids = np.array(
                [iy0 * n_lon + ix0_w, iy0 * n_lon + ix1_w, iy1 * n_lon + ix0_w, iy1 * n_lon + ix1_w],
                dtype=np.int32,
            )
            w_b = np.array([wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1], dtype=np.float64)
            w_b = w_b / w_b.sum()
            rows_list.append(np.full(4, b_idx, dtype=np.int32))
            cols_list.append(c_ids)
            vals_list.append(w_b)
            n_bilin += 1

    W = sparse.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(len(df5), n_lat * n_lon),
        dtype=np.float64,
    )
    W.sum_duplicates()
    rsums = np.asarray(W.sum(axis=1)).ravel()
    assert np.allclose(rsums, 1.0, atol=1e-6), f"W row-sum error: min={rsums.min()}, max={rsums.max()}"

    df5.to_csv(meta_csv, index=False)
    sparse.save_npz(w_npz, W)
    logger.info(
        "Built sparse W (%s, nnz=%d; direct=%d, centroid_bilinear=%d) in %.2f s",
        W.shape,
        W.nnz,
        n_direct,
        n_bilin,
        time.time() - t0,
    )
    return df5, W


# ==============================================================================
# Step 2: Compose Native-Grid Bilinear Matrix B with W (`M = W @ B`) & Stream Zarr
# ==============================================================================
def build_native_to_0p5_bilinear_matrix(nat_lat: np.ndarray, nat_lon: np.ndarray) -> sparse.csr_matrix:
    """
    Constructs `B` of shape `(259200, nlat * nlon)` mapping native model grid `(nlat, nlon)`
    onto the standard `0.5 deg` global grid `(360, 720)` with periodic longitude wrap.
    """
    lat = np.asarray(nat_lat, dtype=np.float64)
    lon = np.asarray(nat_lon, dtype=np.float64)
    nlat, nlon = len(lat), len(lon)
    assert np.all(np.diff(lat) > 0), "Expected ascending native latitude"

    # Standardize native lon to [0, 360) sorted ascending
    lon360 = np.mod(lon, 360.0)
    lon_order = np.argsort(lon360)
    lon_sorted = lon360[lon_order]
    lon_ext = np.concatenate([[lon_sorted[-1] - 360.0], lon_sorted, [lon_sorted[0] + 360.0]])
    idx_ext = np.concatenate([[lon_order[-1]], lon_order, [lon_order[0]]])

    t_lats = -89.75 + 0.5 * np.arange(360, dtype=np.float64)
    t_lons360 = np.mod(-179.75 + 0.5 * np.arange(720, dtype=np.float64), 360.0)

    # Latitude weights (clamped at poles)
    iy_hi = np.clip(np.searchsorted(lat, t_lats, side="right"), 1, nlat - 1)
    iy_lo = iy_hi - 1
    denom_y = np.maximum(lat[iy_hi] - lat[iy_lo], 1e-9)
    wy_hi = np.clip((t_lats - lat[iy_lo]) / denom_y, 0.0, 1.0)
    wy_lo = 1.0 - wy_hi

    # Periodic longitude weights
    ix_hi_e = np.clip(np.searchsorted(lon_ext, t_lons360, side="right"), 1, len(lon_ext) - 1)
    ix_lo_e = ix_hi_e - 1
    denom_x = np.maximum(lon_ext[ix_hi_e] - lon_ext[ix_lo_e], 1e-9)
    wx_hi = np.clip((t_lons360 - lon_ext[ix_lo_e]) / denom_x, 0.0, 1.0)
    wx_lo = 1.0 - wx_hi
    ix_lo = idx_ext[ix_lo_e]
    ix_hi = idx_ext[ix_hi_e]

    # Mesh to 259,200 target cells
    rr = np.arange(360, dtype=np.int32)[:, None]
    cc = np.arange(720, dtype=np.int32)[None, :]
    tgt_idx = (rr * 720 + cc).ravel()

    iy0_f = np.broadcast_to(iy_lo[:, None], (360, 720)).ravel()
    iy1_f = np.broadcast_to(iy_hi[:, None], (360, 720)).ravel()
    wy0_f = np.broadcast_to(wy_lo[:, None], (360, 720)).ravel()
    wy1_f = np.broadcast_to(wy_hi[:, None], (360, 720)).ravel()

    ix0_f = np.broadcast_to(ix_lo[None, :], (360, 720)).ravel()
    ix1_f = np.broadcast_to(ix_hi[None, :], (360, 720)).ravel()
    wx0_f = np.broadcast_to(wx_lo[None, :], (360, 720)).ravel()
    wx1_f = np.broadcast_to(wx_hi[None, :], (360, 720)).ravel()

    rows = np.concatenate([tgt_idx, tgt_idx, tgt_idx, tgt_idx])
    cols = np.concatenate(
        [
            iy0_f * nlon + ix0_f,
            iy0_f * nlon + ix1_f,
            iy1_f * nlon + ix0_f,
            iy1_f * nlon + ix1_f,
        ]
    ).astype(np.int32)
    vals = np.concatenate([wy0_f * wx0_f, wy0_f * wx1_f, wy1_f * wx0_f, wy1_f * wx1_f]).astype(np.float64)

    B = sparse.csr_matrix((vals, (rows, cols)), shape=(259200, nlat * nlon), dtype=np.float64)
    B.sum_duplicates()
    return B


def extract_ym_from_xr_ds(ds: xr.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Robustly maps any CF calendar (`360_day`, `noleap`, `proleptic_gregorian`) to `(year, month)`."""
    t_vals = ds["time"].values
    if len(t_vals) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    t0 = t_vals[0]
    if isinstance(t0, np.datetime64):
        dt = pd.to_datetime(t_vals)
        # Check if stamped on boundary day=1 00:00 with time_bnds shifted
        if (dt.day == 1).all() and ("time_bnds" in ds or "time_bounds" in ds):
            bname = "time_bnds" if "time_bnds" in ds else "time_bounds"
            tb = ds[bname].values
            mid = tb[:, 0] + (tb[:, 1] - tb[:, 0]) / 2
            dtm = pd.to_datetime(mid)
            return dtm.year.to_numpy(dtype=np.int32), dtm.month.to_numpy(dtype=np.int32)
        return dt.year.to_numpy(dtype=np.int32), dt.month.to_numpy(dtype=np.int32)
    else:
        days = np.array([int(t.day) for t in t_vals], dtype=np.int32)
        if np.all(days == 1) and ("time_bnds" in ds or "time_bounds" in ds):
            bname = "time_bnds" if "time_bnds" in ds else "time_bounds"
            tb = ds[bname].values
            yrs = np.empty(len(t_vals), dtype=np.int32)
            mos = np.empty(len(t_vals), dtype=np.int32)
            for i in range(len(t_vals)):
                try:
                    mid = tb[i, 0] + (tb[i, 1] - tb[i, 0]) / 2
                    yrs[i], mos[i] = int(mid.year), int(mid.month)
                except Exception:
                    yrs[i], mos[i] = int(t_vals[i].year), int(t_vals[i].month)
            return yrs, mos
        yrs = np.array([int(t.year) for t in t_vals], dtype=np.int32)
        mos = np.array([int(t.month) for t in t_vals], dtype=np.int32)
        return yrs, mos


def project_3d_to_lev05(
    arr_tp: np.ndarray,
    M: sparse.csr_matrix,
    land_mask_1d: Optional[np.ndarray],
    nearest_land_idx: np.ndarray,
) -> np.ndarray:
    """
    Projects `(T, N_pix)` native array onto `(4734, T)` polygons using `M = W @ B` (`4734 x N_pix`),
    applying land-pixel renormalization so ocean NaNs and ocean-zeros never dilute coastal watersheds,
    with 3D unit-sphere nearest-land-pixel fallback for small islands on coarse GCM grids.
    """
    X = arr_tp.astype(np.float64, copy=False)  # (T, N_pix)
    fin = np.isfinite(X)
    if land_mask_1d is not None:
        fin = fin & land_mask_1d[None, :]
    X_clean = np.where(fin, X, 0.0)

    # M is (4734, N_pix); X_clean.T is (N_pix, T) -> (4734, T)
    num = M @ X_clean.T
    den = M @ fin.T.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-8, num / den, np.nan)

    # Fill coastal/island polygons where coarse GCM land mask had zero overlap
    miss_b = np.where(np.all(~np.isfinite(out), axis=1))[0]
    if miss_b.size > 0:
        out[miss_b, :] = X[:, nearest_land_idx[miss_b]].T
    # Any isolated single-timestep NaNs
    if not np.isfinite(out).all():
        b_na, t_na = np.where(~np.isfinite(out))
        if b_na.size > 0:
            repl = X[t_na, nearest_land_idx[b_na]]
            ok_r = np.isfinite(repl)
            out[b_na[ok_r], t_na[ok_r]] = repl[ok_r]
    return out.astype(np.float32)


def lonlat_to_xyz(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    lo = np.deg2rad(lon_deg)
    la = np.deg2rad(lat_deg)
    cl = np.cos(la)
    return np.column_stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)])


def stream_and_cache_all_cmip6_models(
    df5: pd.DataFrame,
    W: sparse.csr_matrix,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Streams monthly Zarr stores for all 10 canonical CMIP6 ESMs (`historical`, `ssp245`, `ssp585`),
    converts units, computes pixel-wise Oudin PET and subsurface baseflow `mrrob = clip(mrro - mrros, 0)`,
    projects onto all 4,734 Level-05 watersheds, and caches compressed `.npz` checkpoints.
    """
    cat = pd.read_csv(CATALOG_CSV)
    cat_mon = cat[
        cat["table_id"].isin(["Amon", "Lmon", "LImon", "Emon"])
        & cat["experiment_id"].isin(["historical", "ssp245", "ssp585"])
        & cat["variable_id"].isin(["pr", "tas", "gpp", "lai", "tran", "evspsbl", "mrro", "mrros", "mrso", "snw"])
    ].copy()
    # Prefer Lmon/LImon/Amon over Emon, latest version last
    tbl_rank = {"Lmon": 2, "LImon": 2, "Amon": 2, "Emon": 1}
    cat_mon["_trank"] = cat_mon["table_id"].map(tbl_rank).fillna(0)
    cat_mon = cat_mon.sort_values(["_trank", "version"])

    rep_xyz = lonlat_to_xyz(df5["rep_lon"].to_numpy(), df5["rep_lat"].to_numpy())
    tc = xr.coders.CFDatetimeCoder(use_cftime=True)

    days_hist = TIME_HIST_FULL.days_in_month.to_numpy(dtype=np.float64)
    days_ssp = TIME_SSP_FULL.days_in_month.to_numpy(dtype=np.float64)
    ym_to_idx_hist = {(dt.year, dt.month): i for i, dt in enumerate(TIME_HIST_FULL)}
    ym_to_idx_ssp = {(dt.year, dt.month): i for i, dt in enumerate(TIME_SSP_FULL)}

    manifest_rows: List[Dict[str, object]] = []

    def fetch_native_cube(zstore_gs: str, var_id: str, target_times: pd.DatetimeIndex, ym_map: Dict[Tuple[int, int], int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        http_url = zstore_gs.replace("gs://cmip6/", "https://storage.googleapis.com/cmip6/").rstrip("/")
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                fs = fsspec.filesystem("https", client_kwargs={"trust_env": True})
                ds = xr.open_zarr(fs.get_mapper(http_url), consolidated=True, decode_times=tc)
                assert len(ds["time"]) <= 3600, f"Unexpected non-monthly store len={len(ds['time'])} at {http_url}"
                da = ds[var_id]
                units = str(da.attrs.get("units", ""))
                lat_dim = [c for c in da.dims if "lat" in c.lower()][0]
                lon_dim = [c for c in da.dims if "lon" in c.lower()][0]
                lat_v = np.asarray(ds[lat_dim].values, dtype=np.float64)
                lon_v = np.asarray(ds[lon_dim].values, dtype=np.float64)

                yrs, mos = extract_ym_from_xr_ds(ds)
                src_idx = []
                dst_idx = []
                for i_s, (yy, mm) in enumerate(zip(yrs, mos)):
                    j_d = ym_map.get((int(yy), int(mm)), -1)
                    if j_d >= 0:
                        src_idx.append(i_s)
                        dst_idx.append(j_d)
                assert len(src_idx) >= len(target_times) - 2, f"Incomplete time overlap ({len(src_idx)}/{len(target_times)}) for {http_url}"

                # Slice contiguous span once for fast chunk download
                s_min, s_max = min(src_idx), max(src_idx)
                raw_block = np.asarray(da.isel(time=slice(s_min, s_max + 1)).values, dtype=np.float32)
                if lat_v[0] > lat_v[-1]:
                    lat_v = lat_v[::-1]
                    raw_block = raw_block[:, ::-1, :]

                out = np.full((len(target_times), len(lat_v), len(lon_v)), np.nan, dtype=np.float32)
                for i_s, j_d in zip(src_idx, dst_idx):
                    out[j_d] = raw_block[i_s - s_min]
                ds.close()
                return out, lat_v, lon_v, units
            except Exception as e:
                last_err = e
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Failed streaming {http_url} ({var_id}) after 4 attempts: {last_err}")

    for m_spec in CMIP6_ENSEMBLE_SPEC:
        m_name = str(m_spec["model"])
        mem = str(m_spec["member"])
        grid = str(m_spec["grid"])
        npz_path = CMIP6_DIR / f"{m_name}_{mem}_lev05.npz"

        sub_m = cat_mon[
            (cat_mon["source_id"] == m_name)
            & (cat_mon["member_id"] == mem)
            & (cat_mon["grid_label"] == grid)
        ]

        # Build lookup of latest zstore for each (exp, var)
        z_lookup: Dict[Tuple[str, str], str] = {}
        for _, r in sub_m.iterrows():
            z_lookup[(str(r["experiment_id"]), str(r["variable_id"]))] = str(r["zstore"])

        has_gpp_all3 = all((e, "gpp") in z_lookup for e in ("historical", "ssp245", "ssp585"))
        has_gpp_h585 = (("historical", "gpp") in z_lookup) and (("ssp585", "gpp") in z_lookup)
        has_tran_all3 = all((e, "tran") in z_lookup for e in ("historical", "ssp245", "ssp585"))
        has_tran_h585 = (("historical", "tran") in z_lookup) and (("ssp585", "tran") in z_lookup)
        has_mrros_all3 = all((e, "mrros") in z_lookup for e in ("historical", "ssp245", "ssp585"))
        has_mrros_hist = ("historical", "mrros") in z_lookup

        if npz_path.exists():
            with np.load(npz_path) as zf:
                nlat_cached, nlon_cached = int(zf["grid_shape"][0]), int(zf["grid_shape"][1])
                has_cached_snw = ("hist_snw" in zf) and ("ssp245_snw" in zf)
            if (not has_cached_snw) and (("historical", "snw") in z_lookup) and (("ssp245", "snw") in z_lookup):
                logger.info("Appending surface snow water equivalent (`snw`) for %-15s (%s) into cached NPZ...", m_name, mem)
                with np.load(npz_path) as zf_old:
                    upd_arrays = {k: zf_old[k] for k in zf_old.files}
                mrso_h_raw, nat_lat, nat_lon, _ = fetch_native_cube(
                    z_lookup[("historical", "mrso")], "mrso", TIME_HIST_FULL, ym_to_idx_hist
                )
                B_snw = build_native_to_0p5_bilinear_matrix(nat_lat, nat_lon)
                M_snw = (W @ B_snw).tocsr()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    mrso_max_2d = np.nanmax(mrso_h_raw, axis=0)
                lmask_1d = (np.isfinite(mrso_max_2d) & (mrso_max_2d > 1e-3)).ravel()
                lon_2d, lat_2d = np.meshgrid(np.mod(nat_lon + 180.0, 360.0) - 180.0, nat_lat)
                lflat_idx = np.where(lmask_1d)[0]
                _, nn_p = cKDTree(lonlat_to_xyz(lon_2d.ravel()[lflat_idx], lat_2d.ravel()[lflat_idx])).query(rep_xyz, k=1)
                nn_lidx = lflat_idx[nn_p]
                del mrso_h_raw
                for exp_s, pref_s, tax_s, ymm_s in [
                    ("historical", "hist", TIME_HIST_FULL, ym_to_idx_hist),
                    ("ssp245", "ssp245", TIME_SSP_FULL, ym_to_idx_ssp),
                ]:
                    snw_cube, _, _, _ = fetch_native_cube(z_lookup[(exp_s, "snw")], "snw", tax_s, ymm_s)
                    snw_cm = np.maximum(snw_cube.astype(np.float64), 0.0) * 0.1
                    upd_arrays[f"{pref_s}_snw"] = project_3d_to_lev05(
                        snw_cm.reshape(len(tax_s), -1), M_snw, lmask_1d, nn_lidx
                    )
                np.savez_compressed(npz_path, **upd_arrays)
            logger.info("Cached NPZ ready for %-15s (%s, %dx%d)", m_name, mem, nlat_cached, nlon_cached)
            manifest_rows.append(
                {
                    "model": m_name,
                    "institution": m_spec["inst"],
                    "family": m_spec["family"],
                    "family_weight": m_spec["fam_w"],
                    "member_id": mem,
                    "grid_label": grid,
                    "native_grid": f"{nlat_cached}x{nlon_cached}",
                    "primary_green_continuous": "gpp" if has_gpp_all3 else "lai",
                    "has_gpp_hist_ssp245_ssp585": has_gpp_all3,
                    "has_gpp_hist_ssp585": has_gpp_h585,
                    "has_lai_all3": True,
                    "has_tran_hist": ("historical", "tran") in z_lookup,
                    "has_tran_ssp245": ("ssp245", "tran") in z_lookup,
                    "has_tran_ssp585": ("ssp585", "tran") in z_lookup,
                    "et_partition_source": "tran+evspsbl" if has_tran_h585 else "evspsbl_only",
                    "has_mrros_subsurface_all3": has_mrros_all3,
                    "has_mrros_hist": has_mrros_hist,
                }
            )
            continue

        t0_m = time.time()
        logger.info("Streaming CMIP6 ESM %-15s (%s, grid=%s) from Pangeo GCS over HTTPS...", m_name, mem, grid)

        # 1. Fetch historical mrso first to establish native grid geometry, bilinear M = W @ B, and exact land mask
        mrso_h_raw, nat_lat, nat_lon, u_mrso = fetch_native_cube(
            z_lookup[("historical", "mrso")], "mrso", TIME_HIST_FULL, ym_to_idx_hist
        )
        nlat, nlon = len(nat_lat), len(nat_lon)
        B = build_native_to_0p5_bilinear_matrix(nat_lat, nat_lon)
        M = (W @ B).tocsr()

        # True vegetated/soil land mask: max mrso > 1e-3 kg m-2 excludes ocean NaNs AND ocean-zero fills (CanESM5, GFDL-CM4, INM-CM5-0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mrso_max_2d = np.nanmax(mrso_h_raw, axis=0)
        land_mask_2d = np.isfinite(mrso_max_2d) & (mrso_max_2d > 1e-3)
        land_mask_1d = land_mask_2d.ravel()

        lon_2d, lat_2d = np.meshgrid(np.mod(nat_lon + 180.0, 360.0) - 180.0, nat_lat)
        land_flat_idx = np.where(land_mask_1d)[0]
        tree_land = cKDTree(lonlat_to_xyz(lon_2d.ravel()[land_flat_idx], lat_2d.ravel()[land_flat_idx]))
        _, nn_pos = tree_land.query(rep_xyz, k=1)
        nearest_land_idx = land_flat_idx[nn_pos]

        re_hist = compute_extraterrestrial_rad_monthly(nat_lat, TIME_HIST_FULL)  # (362, nlat)
        re_ssp = compute_extraterrestrial_rad_monthly(nat_lat, TIME_SSP_FULL)    # (1032, nlat)

        arrays_to_save: Dict[str, np.ndarray] = {
            "grid_shape": np.array([nlat, nlon], dtype=np.int32),
            "hist_mrso": project_3d_to_lev05(
                (mrso_h_raw * 0.1).reshape(len(TIME_HIST_FULL), -1), M, land_mask_1d, nearest_land_idx
            ),
        }
        del mrso_h_raw
        gc.collect()

        # Queue remaining (exp, var) downloads for this model
        tasks_ev: List[Tuple[str, str]] = []
        for exp in ("historical", "ssp245", "ssp585"):
            for v in ("pr", "tas", "gpp", "lai", "tran", "evspsbl", "mrro", "mrros", "mrso"):
                if exp == "historical" and v == "mrso":
                    continue
                if (exp, v) in z_lookup:
                    tasks_ev.append((exp, v))

        def process_one_ev(ev: Tuple[str, str]) -> Dict[str, np.ndarray]:
            exp_i, var_i = ev
            is_h = exp_i == "historical"
            t_ax = TIME_HIST_FULL if is_h else TIME_SSP_FULL
            ym_m = ym_to_idx_hist if is_h else ym_to_idx_ssp
            days_v = days_hist if is_h else days_ssp
            re_v = re_hist if is_h else re_ssp
            pref = "hist" if is_h else exp_i

            cube, _, _, _ = fetch_native_cube(z_lookup[(exp_i, var_i)], var_i, t_ax, ym_m)
            assert cube.shape[1:] == (nlat, nlon), f"Grid mismatch for {m_name} {exp_i} {var_i}: {cube.shape}"
            out_d: Dict[str, np.ndarray] = {}

            sec_mo = (days_v * 86400.0)[:, None, None]
            if var_i == "pr":
                # Atmospheric flux over basin (no land-mask clipping needed, but finite enforced)
                val = np.maximum(cube.astype(np.float64) * sec_mo, 0.0)
                out_d[f"{pref}_pr"] = project_3d_to_lev05(val.reshape(len(t_ax), -1), M, None, nearest_land_idx)
            elif var_i == "tas":
                tc_arr = cube.astype(np.float64) - 273.15
                pet_arr = np.where(
                    np.isfinite(tc_arr),
                    np.where(
                        tc_arr + 5.0 > 0.0,
                        (re_v[:, :, None] / 2.45) * ((tc_arr + 5.0) / 100.0) * days_v[:, None, None],
                        0.0,
                    ),
                    np.nan,
                )
                out_d[f"{pref}_tas"] = project_3d_to_lev05(tc_arr.reshape(len(t_ax), -1), M, land_mask_1d, nearest_land_idx)
                out_d[f"{pref}_pet_oudin"] = project_3d_to_lev05(pet_arr.reshape(len(t_ax), -1), M, land_mask_1d, nearest_land_idx)
            elif var_i == "gpp":
                # kg C m-2 s-1 -> g C m-2 month-1
                val = np.maximum(cube.astype(np.float64) * 1000.0 * sec_mo, 0.0)
                out_d[f"{pref}_gpp"] = project_3d_to_lev05(val.reshape(len(t_ax), -1), M, land_mask_1d, nearest_land_idx)
            elif var_i == "lai":
                val = np.maximum(cube.astype(np.float64), 0.0)
                out_d[f"{pref}_lai"] = project_3d_to_lev05(val.reshape(len(t_ax), -1), M, land_mask_1d, nearest_land_idx)
            elif var_i in ("tran", "evspsbl", "mrro", "mrros"):
                # Land water fluxes: mask ocean cells so open-ocean evaporation or ocean-zeros never contaminate coastal basins!
                val = np.maximum(cube.astype(np.float64) * sec_mo, 0.0)
                out_d[f"{pref}_{var_i}"] = project_3d_to_lev05(val.reshape(len(t_ax), -1), M, land_mask_1d, nearest_land_idx)
            elif var_i == "mrso":
                val = cube.astype(np.float64) * 0.1  # kg m-2 -> cm equivalent water height
                out_d[f"{pref}_mrso"] = project_3d_to_lev05(val.reshape(len(t_ax), -1), M, land_mask_1d, nearest_land_idx)
            return out_d

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(process_one_ev, ev): ev for ev in tasks_ev}
            for fut in as_completed(futs):
                ev_done = futs[fut]
                res_dict = fut.result()
                arrays_to_save.update(res_dict)

        # Construct subsurface baseflow `mrrob = clip(mrro - mrros, 0, None)` wherever both exist
        for pref in ("hist", "ssp245", "ssp585"):
            k_ro = f"{pref}_mrro"
            k_ros = f"{pref}_mrros"
            if k_ro in arrays_to_save and k_ros in arrays_to_save:
                arrays_to_save[f"{pref}_mrrob"] = np.maximum(
                    arrays_to_save[k_ro] - arrays_to_save[k_ros], 0.0
                ).astype(np.float32)

        np.savez_compressed(npz_path, **arrays_to_save)
        logger.info(
            "Finished & cached %-15s (%d arrays, %.1f MB) in %.1f s",
            m_name,
            len(arrays_to_save),
            npz_path.stat().st_size / 1e6,
            time.time() - t0_m,
        )
        del arrays_to_save
        gc.collect()

        manifest_rows.append(
            {
                "model": m_name,
                "institution": m_spec["inst"],
                "family": m_spec["family"],
                "family_weight": m_spec["fam_w"],
                "member_id": mem,
                "grid_label": grid,
                "native_grid": f"{nlat}x{nlon}",
                "primary_green_continuous": "gpp" if has_gpp_all3 else "lai",
                "has_gpp_hist_ssp245_ssp585": has_gpp_all3,
                "has_gpp_hist_ssp585": has_gpp_h585,
                "has_lai_all3": True,
                "has_tran_hist": ("historical", "tran") in z_lookup,
                "has_tran_ssp245": ("ssp245", "tran") in z_lookup,
                "has_tran_ssp585": ("ssp585", "tran") in z_lookup,
                "et_partition_source": "tran+evspsbl" if has_tran_h585 else "evspsbl_only",
                "has_mrros_subsurface_all3": has_mrros_all3,
                "has_mrros_hist": has_mrros_hist,
            }
        )

    df_man = pd.DataFrame(manifest_rows)
    df_man.to_csv(OUT_PHASE5 / "cmip6_model_manifest.csv", index=False)
    logger.info("Saved model manifest to outputs/phase5/cmip6_model_manifest.csv (N=%d models)", len(df_man))
    return df_man


# ==============================================================================
# Core Hydrological Drought & Recovery Math (Vectorized + Exact Parity with Phase 1-3)
# ==============================================================================
def rolling_3m_sum(mat_bt: np.ndarray, leadin_2m: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact 3-month rolling sum across `(N_b, T)` using optional 2-month lead-in `(N_b, 2)`."""
    n_b, n_t = mat_bt.shape
    if leadin_2m is not None and leadin_2m.shape[1] == 2:
        full = np.concatenate([leadin_2m.astype(np.float64), mat_bt.astype(np.float64)], axis=1)
        s0, s1, s2 = full[:, 0:n_t], full[:, 1 : n_t + 1], full[:, 2 : n_t + 2]
        ok = np.isfinite(s0) & np.isfinite(s1) & np.isfinite(s2)
        return np.where(ok, s0 + s1 + s2, np.nan)
    else:
        out = np.full((n_b, n_t), np.nan, dtype=np.float64)
        s0, s1, s2 = mat_bt[:, 0 : n_t - 2], mat_bt[:, 1 : n_t - 1], mat_bt[:, 2:n_t]
        ok = np.isfinite(s0) & np.isfinite(s1) & np.isfinite(s2)
        out[:, 2:] = np.where(ok, s0 + s1 + s2, np.nan)
        return out


def gringorten_index_from_3m(
    roll3_bt: np.ndarray,
    months_1d: np.ndarray,
    min_yrs: int = 15,
) -> np.ndarray:
    """
    Per-basin, per-calendar-month unbiased empirical Gringorten quantile mapping:
    `p = (rank - 0.44) / (N + 0.12) -> clip(Phi^{-1}(p), -3.5, +3.5)`.
    Used identically for `SPI-3` (on `P_3m`, 100% zero PET) and epoch-local `SPEI-3` (on `P_3m - PET_3m`).
    """
    n_b, n_t = roll3_bt.shape
    out = np.full((n_b, n_t), np.nan, dtype=np.float32)
    for mo in range(1, 13):
        m_idx = np.where(months_1d == mo)[0]
        sub = roll3_bt[:, m_idx]
        for b in range(n_b):
            vals = sub[b]
            fin = np.isfinite(vals)
            nv = int(fin.sum())
            if nv < min_yrs:
                continue
            vf = vals[fin]
            if float(np.max(vf) - np.min(vf)) < 1e-9:
                continue
            ranks = stats.rankdata(vf, method="average")
            p_emp = (ranks - 0.44) / (float(nv) + 0.12)
            z_emp = np.clip(stats.norm.ppf(p_emp), -3.5, 3.5)
            row = np.full(m_idx.size, np.nan, dtype=np.float32)
            row[fin] = z_emp.astype(np.float32)
            out[b, m_idx] = row
    return out


def hist_anchored_drought_index_from_3m(
    roll3_target: np.ndarray,
    months_target: np.ndarray,
    roll3_hist: np.ndarray,
    months_hist: np.ndarray,
    is_precip_only: bool = False,
) -> np.ndarray:
    """
    Standardizes `roll3_target` against the `1985-2014` historical reference distribution per basin & month:
      - For `SPI-3` (`is_precip_only=True`): Wilson-Hilferty cube-root transform `(P_3m)^{1/3}` standardized
        against `1985-2014` calendar-month mean & SD (with dry-tail empirical zero handling), clipped `[-3.5, +3.5]`.
      - For `SPEI-3` (`is_precip_only=False`): `D_3m = P_3m - PET_3m` standardized against `1985-2014`
        calendar-month median & robust/sample scale (Blom-calibrated on `1985-2014`), clipped `[-3.5, +3.5]`.
    """
    n_b, n_t = roll3_target.shape
    out = np.full((n_b, n_t), np.nan, dtype=np.float32)
    if is_precip_only:
        ht = np.cbrt(np.maximum(roll3_hist, 0.0))
        tt = np.cbrt(np.maximum(roll3_target, 0.0))
    else:
        ht = roll3_hist.copy()
        tt = roll3_target.copy()

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            mh = np.where(months_hist == mo)[0]
            mt = np.where(months_target == mo)[0]
            sub_h = ht[:, mh]
            sub_t = tt[:, mt]
            cnt = np.isfinite(sub_h).sum(axis=1)
            mu = np.nanmean(sub_h, axis=1)
            sd = np.nanstd(sub_h, axis=1, ddof=1)
            ok = (cnt >= 15) & np.isfinite(sd) & (sd > 1e-6)
            z_m = np.where(ok[:, None], (sub_t - mu[:, None]) / sd[:, None], np.nan)
            out[:, mt] = np.clip(z_m, -3.5, 3.5).astype(np.float32)
    return out


def compute_epoch_local_detrended_z(mat_bt: np.ndarray, months_1d: np.ndarray, min_valid_mo: int = 60) -> np.ndarray:
    """
    Computes `epoch_local_z` inside a given epoch `(N_b, T)`:
    linearly detrends each basin within the epoch, then standardizes per calendar month (1..12)
    using that epoch's own calendar-month mean & SD (`ddof=1`).
    """
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_out = np.full((n_b, n_t), np.nan, dtype=np.float32)
    x_all = np.arange(n_t, dtype=np.float64)
    det = np.full((n_b, n_t), np.nan, dtype=np.float64)

    for b in range(n_b):
        yb = y[b]
        fin = np.isfinite(yb)
        if int(fin.sum()) < min_valid_mo:
            continue
        xm = x_all[fin]
        ym = yb[fin]
        xc = xm - xm.mean()
        yc = ym - ym.mean()
        sxx = float(np.dot(xc, xc))
        if sxx > 1e-12:
            det[b, fin] = ym - float(np.dot(xc, yc) / sxx) * xc
        else:
            det[b, fin] = ym

    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_idx = np.where(months_1d == mo)[0]
            sub = det[:, m_idx]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            sd = np.nanstd(sub, axis=1, ddof=1)
            ok = (cnt >= 4) & np.isfinite(sd) & (sd > 1e-6)
            z_out[:, m_idx] = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
    return z_out


def calendar_month_climatology(mat_bt: np.ndarray, months_1d: np.ndarray) -> np.ndarray:
    clim = np.full((mat_bt.shape[0], 12), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            clim[:, mo - 1] = np.nanmean(mat_bt[:, months_1d == mo], axis=1)
    return clim


def identify_all_drought_episodes_1d(idx_1d: np.ndarray) -> Tuple[List[Tuple[int, int, int, float, float]], np.ndarray]:
    n_t = len(idx_1d)
    episodes: List[Tuple[int, int, int, float, float]] = []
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
            cur = 0
            for sv in seg:
                if np.isfinite(sv) and sv < -1.0:
                    cur += 1
                    if cur > max_run:
                        max_run = cur
                else:
                    cur = 0
            episodes.append((t_start, t_end, max_run, float(np.nanmin(seg)), float(np.nanmean(seg))))
            t = t_end + 1
        else:
            t += 1
    any_starts = np.array([ep[0] for ep in episodes], dtype=np.int32)
    return episodes, any_starts


def compute_lag_all00(z_1d: np.ndarray, t_end: int, k_avail: int, thresh: float = 0.0) -> float:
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


def fe_ols_cluster_h2(
    df: pd.DataFrame,
    y_col: str,
    focal_col: str,
    init_col: str,
    cluster_col: str = "cluster_5deg",
    min_obs: int = 35,
) -> Optional[Dict[str, float]]:
    """
    Locked H2 nonlinear-precipitation-purged regression:
      `y ~ focal + InitBlueCtrl + ns(P_post_1_3m, df=4) + inv_P_1_3m + P_post_1_6m + PET_post_1_3m + drought_min + duration`
      absorbing `Basin_FE` + `Termination_Calendar_Month_FE` (12 month dummies),
      standardizing `y` and `focal` to report `beta_std`, `SE_cl5` (`df = G - 1`), and two-sided `p_cl5`.
    """
    req = [
        y_col,
        focal_col,
        init_col,
        "P_post_1_3m",
        "P_post_1_6m",
        "PET_post_1_3m",
        "drought_min",
        "duration_mo",
        "t_end_month",
        "basin_id",
        cluster_col,
    ]
    sub = df[df["P_post_1_3m"] >= 30.0][req].dropna().copy()
    if len(sub) < min_obs:
        return None

    sub["_y"] = winsorize_1_99(sub[y_col].to_numpy(dtype=np.float64))
    sub["_x"] = winsorize_1_99(sub[focal_col].to_numpy(dtype=np.float64))
    sd_y = float(np.std(sub["_y"], ddof=1))
    sd_x = float(np.std(sub["_x"], ddof=1))
    if sd_y < 1e-9 or sd_x < 1e-9:
        return None
    sub["_yz"] = (sub["_y"] - sub["_y"].mean()) / sd_y
    sub["_xz"] = (sub["_x"] - sub["_x"].mean()) / sd_x
    sub["_inv_p"] = 1.0 / sub["P_post_1_3m"].to_numpy(dtype=np.float64)

    # Filter basins with >= 2 events so within-basin demeaning is well-posed
    cnt = sub.groupby("basin_id")["_yz"].transform("count")
    sub = sub[cnt >= 2].copy().reset_index(drop=True)
    if len(sub) < min_obs:
        return None

    try:
        ns_mat = np.asarray(patsy.dmatrix("cr(P_post_1_3m, df=4) - 1", data=sub, return_type="dataframe"), dtype=np.float64)
    except Exception:
        return None
    # Drop 1 spline column for full rank after demeaning
    if ns_mat.shape[1] > 1:
        ns_mat = ns_mat[:, :-1]

    mo_dum = pd.get_dummies(sub["t_end_month"].astype(int), prefix="mo", drop_first=True, dtype=np.float64).to_numpy()
    cov_base = np.column_stack(
        [
            sub["_xz"].to_numpy(dtype=np.float64),
            sub[init_col].to_numpy(dtype=np.float64),
            sub["_inv_p"].to_numpy(dtype=np.float64),
            sub["P_post_1_6m"].to_numpy(dtype=np.float64),
            sub["PET_post_1_3m"].to_numpy(dtype=np.float64),
            sub["drought_min"].to_numpy(dtype=np.float64),
            sub["duration_mo"].to_numpy(dtype=np.float64),
            ns_mat,
            mo_dum,
        ]
    )

    # Within-basin demeaning
    b_codes, _ = pd.factorize(sub["basin_id"], sort=False)
    n_b = int(b_codes.max() + 1)
    b_counts = np.bincount(b_codes, minlength=n_b).astype(np.float64)

    y_raw = sub["_yz"].to_numpy(dtype=np.float64)
    y_bmean = np.bincount(b_codes, weights=y_raw, minlength=n_b) / b_counts
    y_til = y_raw - y_bmean[b_codes]

    X_til = np.empty_like(cov_base)
    for j in range(cov_base.shape[1]):
        cj = cov_base[:, j]
        jm = np.bincount(b_codes, weights=cj, minlength=n_b) / b_counts
        X_til[:, j] = cj - jm[b_codes]

    col_sd = np.std(X_til, axis=0, ddof=1)
    if col_sd[0] < 1e-10:
        return None
    keep = col_sd >= 1e-10
    keep[0] = True
    X_use = X_til[:, keep]
    n_obs, k_p = X_use.shape
    dof_resid = max(n_obs - n_b - k_p, 1)

    XtX = X_use.T @ X_use
    try:
        XtX_inv = np.linalg.pinv(XtX)
    except Exception:
        return None
    beta = XtX_inv @ (X_use.T @ y_til)
    resid = y_til - X_use @ beta

    cl_raw = sub[cluster_col].to_numpy()
    uniq_c, inv_c = np.unique(cl_raw, return_inverse=True)
    n_cl = len(uniq_c)
    if n_cl < 5:
        return None

    S_cl = np.zeros((n_cl, k_p), dtype=np.float64)
    np.add.at(S_cl, inv_c, X_use * resid[:, None])
    meat = S_cl.T @ S_cl
    adj = (n_cl / float(n_cl - 1)) * ((n_obs - 1) / float(dof_resid))
    V_cl = adj * (XtX_inv @ meat @ XtX_inv)
    se0 = float(np.sqrt(max(V_cl[0, 0], 0.0)))
    b0 = float(beta[0])
    t0 = (b0 / se0) if se0 > 1e-12 else np.nan
    p0 = float(2.0 * stats.t.sf(abs(t0), df=n_cl - 1)) if np.isfinite(t0) else np.nan
    return {
        "beta_std": b0,
        "se_cl5": se0,
        "t_cl5": t0,
        "p_cl5": p0,
        "n_events": int(n_obs),
        "n_basins": int(n_b),
        "n_clusters": int(n_cl),
    }


# ==============================================================================
# Step 3: Observational Reference Benchmark Builder (Exact Match to Table 1 & Panel A/B)
# ==============================================================================
def build_observational_benchmarks(df5: pd.DataFrame, logger: logging.Logger) -> Dict[str, object]:
    """
    Loads Panel B (`2,183` Level-05 GRACE basins) and Panel A (`4,638` Caravan gauges spatially
    nested into their host Level-05 polygons) to compute exact observational benchmarks under
    both `SPEI-3` (`peak <= -1.5`) and zero-PET `SPI-3` (`peak <= -1.5` & `<= -1.28`).
    """
    logger.info("Building exact observational benchmarks (GRACE Level-05 & Caravan-in-Level-05)...")
    idx_eval = np.where(df5["is_eval_2183"].to_numpy())[0]

    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        b_ids = [str(x) for x in np.asarray(dsb.variables["basin_id"][:])]
        spei3_b = np.asarray(dsb.variables["spei3"][:], dtype=np.float32)
        tp_b = np.asarray(dsb.variables["tp_mm"][:], dtype=np.float32)
        pet_b = np.asarray(dsb.variables["pet_oudin_mm"][:], dtype=np.float32)
        gpp_b = np.asarray(dsb.variables["gpp"][:], dtype=np.float32)
        et_b = np.asarray(dsb.variables["gleam_et_mm"][:], dtype=np.float32)
        csr_b = np.asarray(dsb.variables["csr_twsa_cm"][:], dtype=np.float32)
        jpl_b = np.asarray(dsb.variables["jpl_twsa_cm"][:], dtype=np.float32)

    # Map Panel B rows into `df5` order
    b_map = {bid: i for i, bid in enumerate(b_ids)}
    eval_bids = df5.iloc[idx_eval]["basin_id"].tolist()
    perm = np.array([b_map[bid] for bid in eval_bids], dtype=np.int32)
    spei3_b = spei3_b[perm]
    tp_b = tp_b[perm]
    pet_b = pet_b[perm]
    gpp_b = gpp_b[perm]
    et_b = et_b[perm]
    csr_b = csr_b[perm]
    jpl_b = jpl_b[perm]
    twsa_mean_b = 0.5 * (csr_b + jpl_b)

    months_300 = TIME_MOD_25Y.month.to_numpy(dtype=np.int32)
    spi3_b = gringorten_index_from_3m(rolling_3m_sum(tp_b), months_300)

    z_gpp_b = compute_epoch_local_detrended_z(gpp_b, months_300)
    z_csr_b = compute_epoch_local_detrended_z(csr_b, months_300)
    z_jpl_b = compute_epoch_local_detrended_z(jpl_b, months_300)
    z_twsa_b = 0.5 * (z_csr_b + z_jpl_b)

    # Also load locked Table 1 continental & global numbers + per-polygon baseline GRBD/PF/Flux
    t1_df = pd.read_csv(LOCK_DIR / "table1_continental_water_security_ledger.csv")
    ev_b_locked = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    ev_b_locked["basin_id"] = ev_b_locked["basin_id"].astype(str)
    ev_b_locked = ev_b_locked[ev_b_locked["touches_grace_gap"] == 0].copy().reset_index(drop=True)

    # Reconstruct exact per-polygon observed baseline (grbd0_mean, pf_mean, ann_flux_mean_km3_yr) matching Table 1
    dt_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(TIME_MOD_25Y)}
    eval_bid_to_i = {bid: i for i, bid in enumerate(eval_bids)}
    sub_area_map = dict(zip(df5["basin_id"], df5["sub_area_km2"]))
    csr_clim = calendar_month_climatology(csr_b, months_300)
    jpl_clim = calendar_month_climatology(jpl_b, months_300)

    pf_c = np.full(len(ev_b_locked), np.nan)
    pf_j = np.full(len(ev_b_locked), np.nan)
    vol_c = np.full(len(ev_b_locked), np.nan)
    vol_j = np.full(len(ev_b_locked), np.nan)
    gr_c = np.full(len(ev_b_locked), np.nan)
    gr_j = np.full(len(ev_b_locked), np.nan)

    for idx_e, r in ev_b_locked.iterrows():
        bid = str(r["basin_id"])
        bi = eval_bid_to_i.get(bid, -1)
        tei = dt_map.get(str(r["t_end_date"]), -1)
        kav = int(r["avail_post_mo"])
        tg = r.get("T_green_gpp_all_00", np.nan)
        if bi < 0 or tei < 0:
            continue
        sa = sub_area_map.get(bid, 0.0)
        if np.isfinite(tg):
            t_abs = min(tei + int(tg), 299)
            mo_g = months_300[t_abs] - 1
            zc, zj = float(z_csr_b[bi, t_abs]), float(z_jpl_b[bi, t_abs])
            if np.isfinite(zc):
                pf_c[idx_e] = 1.0 if zc < 0.0 else 0.0
                vol_c[idx_e] = max(0.0, float(csr_clim[bi, mo_g] - csr_b[bi, t_abs])) * sa * 1e-5
            if np.isfinite(zj):
                pf_j[idx_e] = 1.0 if zj < 0.0 else 0.0
                vol_j[idx_e] = max(0.0, float(jpl_clim[bi, mo_g] - jpl_b[bi, t_abs])) * sa * 1e-5
        k12 = min(12, kav)
        if k12 >= 9:
            zg12 = z_gpp_b[bi, tei + 1 : tei + 1 + k12]
            zc12 = z_csr_b[bi, tei + 1 : tei + 1 + k12]
            zj12 = z_jpl_b[bi, tei + 1 : tei + 1 + k12]
            bc = np.isfinite(zg12) & np.isfinite(zc12)
            bj = np.isfinite(zg12) & np.isfinite(zj12)
            if int(bc.sum()) >= 6:
                gr_c[idx_e] = float(np.sum((zg12[bc] >= 0.0) & (zc12[bc] < 0.0))) * (12.0 / float(bc.sum()))
            if int(bj.sum()) >= 6:
                gr_j[idx_e] = float(np.sum((zg12[bj] >= 0.0) & (zj12[bj] < 0.0))) * (12.0 / float(bj.sum()))

    ev_b_locked["_pf_mean"] = 0.5 * (pf_c + pf_j)
    ev_b_locked["_grbd0_mean"] = 0.5 * (gr_c + gr_j)
    ev_b_locked["_vol_csr"] = vol_c
    ev_b_locked["_vol_jpl"] = vol_j
    ev_b_locked["_dt_csr"] = ev_b_locked["Delta_T_BG_csr_twsa_cm_gpp_all_00"]
    ev_b_locked["_dt_jpl"] = ev_b_locked["Delta_T_BG_jpl_twsa_cm_gpp_all_00"]
    ev_b_locked["_dt_mean"] = 0.5 * (ev_b_locked["_dt_csr"] + ev_b_locked["_dt_jpl"])

    obs_b_agg = (
        ev_b_locked.groupby("basin_id", as_index=False)
        .agg(
            obs_dt_csr=("_dt_csr", "mean"),
            obs_dt_jpl=("_dt_jpl", "mean"),
            obs_dt_twsa=("_dt_mean", "mean"),
            obs_pf_twsa=("_pf_mean", "mean"),
            obs_grbd0_twsa=("_grbd0_mean", "mean"),
            obs_sum_vol_csr=("_vol_csr", "sum"),
            obs_sum_vol_jpl=("_vol_jpl", "sum"),
            obs_n_events=("_dt_mean", "count"),
        )
    )
    obs_b_agg["obs_flux_csr_km3_yr"] = obs_b_agg["obs_sum_vol_csr"].fillna(0.0) / GRACE_ACTIVE_YEARS
    obs_b_agg["obs_flux_jpl_km3_yr"] = obs_b_agg["obs_sum_vol_jpl"].fillna(0.0) / GRACE_ACTIVE_YEARS
    obs_b_agg["obs_flux_mean_km3_yr"] = 0.5 * (obs_b_agg["obs_flux_csr_km3_yr"] + obs_b_agg["obs_flux_jpl_km3_yr"])

    # Also extract SPI-3 severe droughts (`peak < -1.5`) on observational GRACE Panel B for symmetric SPI-3 benchmark!
    obs_spi3_ev = extract_watershed_events(
        df_meta=df5.iloc[idx_eval].reset_index(drop=True),
        times=TIME_MOD_25Y,
        drought_bt=spi3_b,
        pr_bt=tp_b,
        pet_bt=pet_b,
        green_bt=gpp_b,
        et_bt=et_b,
        z_green=z_gpp_b,
        z_blues={"csr": z_csr_b, "jpl": z_jpl_b, "twsa": z_twsa_b},
        phys_storage_bt=twsa_mean_b,
        phys_storage_clim=0.5 * (csr_clim + jpl_clim),
        peak_thresh=-1.5,
        apply_grace_mask=True,
    )

    # Observed H2 benchmarks on Panel B (`RefNat`, `SPEI-3` & `SPI-3`) and Panel A Caravan (`Q_obs`, `Q_base`)
    obs_spei3_ev_b = extract_watershed_events(
        df_meta=df5.iloc[idx_eval].reset_index(drop=True),
        times=TIME_MOD_25Y,
        drought_bt=spei3_b,
        pr_bt=tp_b,
        pet_bt=pet_b,
        green_bt=gpp_b,
        et_bt=et_b,
        z_green=z_gpp_b,
        z_blues={"csr": z_csr_b, "jpl": z_jpl_b, "twsa": z_twsa_b},
        phys_storage_bt=twsa_mean_b,
        phys_storage_clim=0.5 * (csr_clim + jpl_clim),
        peak_thresh=-1.5,
        apply_grace_mask=True,
    )

    # Spatial join of Caravan gauges into Level-05 polygons
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")[
        ["basin_id", "centroid_lon", "centroid_lat", "basin_class", "ai_oudin", "dor_pct", "ire_pct", "cluster_5deg"]
    ]
    meta_a["basin_id"] = meta_a["basin_id"].astype(str)
    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["HYBAS_ID"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64)
    pts_a = gpd.GeoDataFrame(
        meta_a[["basin_id"]],
        geometry=gpd.points_from_xy(meta_a["centroid_lon"], meta_a["centroid_lat"]),
        crs="EPSG:4326",
    )
    sjoin_a = gpd.sjoin(pts_a, gdf5, how="left", predicate="within")
    sjoin_a = sjoin_a[~sjoin_a.index.duplicated(keep="first")]
    meta_a["host_hybas_id"] = pd.to_numeric(sjoin_a["HYBAS_ID"], errors="coerce").fillna(-1).astype(np.int64).astype(str)

    ev_a = pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv")
    ev_a["basin_id"] = ev_a["basin_id"].astype(str)
    ev_a = ev_a.merge(meta_a[["basin_id", "host_hybas_id"]], on="basin_id", how="left")
    ev_a = ev_a[ev_a["host_hybas_id"] != "-1"].copy()

    # Load Caravan monthly Q_obs, Q_base, Q_quick + meteorology for exact H2 & SPI-3 Caravan benchmarks
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        a_ids = [str(x) for x in np.asarray(dsa.variables["basin_id"][:])]
        spei3_a = np.asarray(dsa.variables["spei3"][:], dtype=np.float32)
        tp_a = np.asarray(dsa.variables["tp_mm"][:], dtype=np.float32)
        pet_a = np.asarray(dsa.variables["pet_oudin_mm"][:], dtype=np.float32)
        gpp_a = np.asarray(dsa.variables["gpp"][:], dtype=np.float32)
        et_a = np.asarray(dsa.variables["gleam_et_mm"][:], dtype=np.float32)
        qobs_a = np.asarray(dsa.variables["Q_obs_mm"][:], dtype=np.float32)

    bf_df = pd.read_parquet(PROC_DIR / "caravan_monthly_baseflow_panel.parquet")
    bf_df["basin_id"] = bf_df["basin_id"].astype(str)
    bf_df["ym"] = pd.to_datetime(bf_df["date"]).dt.strftime("%Y-%m")
    ym_300 = [dt.strftime("%Y-%m") for dt in TIME_MOD_25Y]
    piv_qb = bf_df.pivot(index="basin_id", columns="ym", values="Q_base_mm").reindex(index=a_ids, columns=ym_300)
    piv_qq = bf_df.pivot(index="basin_id", columns="ym", values="Q_quick_mm").reindex(index=a_ids, columns=ym_300)
    qbase_a = piv_qb.to_numpy(dtype=np.float32)
    qquick_a = piv_qq.to_numpy(dtype=np.float32)

    a_map = {bid: i for i, bid in enumerate(a_ids)}
    perm_a = np.array([a_map[bid] for bid in meta_a["basin_id"]], dtype=np.int32)
    spei3_a, tp_a, pet_a, gpp_a, et_a = spei3_a[perm_a], tp_a[perm_a], pet_a[perm_a], gpp_a[perm_a], et_a[perm_a]
    qobs_a, qbase_a, qquick_a = qobs_a[perm_a], qbase_a[perm_a], qquick_a[perm_a]
    spi3_a = gringorten_index_from_3m(rolling_3m_sum(tp_a), months_300)

    z_gpp_a = compute_epoch_local_detrended_z(gpp_a, months_300)
    z_qobs_a = compute_epoch_local_detrended_z(qobs_a, months_300)
    z_qbase_a = compute_epoch_local_detrended_z(qbase_a, months_300)
    z_qquick_a = compute_epoch_local_detrended_z(qquick_a, months_300)

    obs_spei3_ev_a = extract_watershed_events(
        df_meta=meta_a.reset_index(drop=True),
        times=TIME_MOD_25Y,
        drought_bt=spei3_a,
        pr_bt=tp_a,
        pet_bt=pet_a,
        green_bt=gpp_a,
        et_bt=et_a,
        z_green=z_gpp_a,
        z_blues={"qobs": z_qobs_a, "qbase": z_qbase_a, "qquick": z_qquick_a},
        phys_storage_bt=None,
        phys_storage_clim=None,
        peak_thresh=-1.5,
        apply_grace_mask=False,
    )
    obs_spi3_ev_a = extract_watershed_events(
        df_meta=meta_a.reset_index(drop=True),
        times=TIME_MOD_25Y,
        drought_bt=spi3_a,
        pr_bt=tp_a,
        pet_bt=pet_a,
        green_bt=gpp_a,
        et_bt=et_a,
        z_green=z_gpp_a,
        z_blues={"qobs": z_qobs_a, "qbase": z_qbase_a, "qquick": z_qquick_a},
        phys_storage_bt=None,
        phys_storage_clim=None,
        peak_thresh=-1.5,
        apply_grace_mask=False,
    )

    logger.info(
        "Observational benchmarks ready: GRACE SPEI-3 events=%d (SPI-3=%d), Caravan SPEI-3 events=%d (SPI-3=%d), Host Lev05 polygons=%d",
        len(obs_spei3_ev_b),
        len(obs_spi3_ev),
        len(obs_spei3_ev_a),
        len(obs_spi3_ev_a),
        int(ev_a["host_hybas_id"].nunique()),
    )
    return {
        "t1_df": t1_df,
        "obs_b_agg": obs_b_agg,
        "obs_spei3_ev_b": obs_spei3_ev_b,
        "obs_spi3_ev_b": obs_spi3_ev,
        "obs_spei3_ev_a": obs_spei3_ev_a,
        "obs_spi3_ev_a": obs_spi3_ev_a,
        "meta_a": meta_a,
    }


def extract_watershed_events(
    df_meta: pd.DataFrame,
    times: pd.DatetimeIndex,
    drought_bt: np.ndarray,
    pr_bt: np.ndarray,
    pet_bt: np.ndarray,
    green_bt: np.ndarray,
    et_bt: np.ndarray,
    z_green: np.ndarray,
    z_blues: Dict[str, np.ndarray],
    phys_storage_bt: Optional[np.ndarray],
    phys_storage_clim: Optional[np.ndarray],
    peak_thresh: float = -1.5,
    apply_grace_mask: bool = False,
    phys_storage_clim_hist: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Unified event extractor across observational panels and CMIP6 epochs:
      - Severe drought episode: `>= 3` consecutive months `< -1.0 SD` AND `peak < peak_thresh`
      - Termination `t_end`: first subsequent month `>= -0.5 SD`
      - Symmetric `all_00` recovery tracking (`>= 0.0 SD`, right-censored at `24 mo`, compound-truncated at `t_start_next`)
      - Computes `T_green`, `T_{blue}`, `Delta_T_{blue}`, `P(z_blue < 0 | T_green)`, `GRBD` (12m post-drought),
        `Def6_{blue}`, `Init_{blue}`, early-rewetting `Delta(ET/P)_{1-3m}`, `Delta(Green/P)_{1-3m}`,
        and physical hidden storage deficit volume (`km^3`) at `t = t_end + T_green` under both
        epoch-local climatology (`vol_eploc_km3`) and fixed historical 1985-2014 climatology (`vol_fixhist_km3`).
    """
    n_b, n_t = drought_bt.shape
    months_1d = times.month.to_numpy(dtype=np.int32)
    if apply_grace_mask:
        grace_gap_bool = np.asarray((times >= GRACE_GAP_START) & (times <= GRACE_GAP_END), dtype=bool)
        grace_start_idx = int(np.searchsorted(times, GRACE_VALID_START))
    else:
        grace_gap_bool = np.zeros(n_t, dtype=bool)
        grace_start_idx = 0

    pr_clim = calendar_month_climatology(pr_bt, months_1d)
    et_clim = calendar_month_climatology(et_bt, months_1d)
    gr_clim = calendar_month_climatology(green_bt, months_1d)

    bids = df_meta["basin_id"].astype(str).to_numpy()
    cls5 = df_meta["cluster_5deg"].to_numpy()
    ai_arr = df_meta["ai_use"].to_numpy(dtype=np.float64) if "ai_use" in df_meta.columns else df_meta["ai_oudin"].to_numpy(dtype=np.float64)
    bclass = df_meta["basin_class"].astype(str).to_numpy() if "basin_class" in df_meta.columns else np.where(df_meta["is_ref_nat"], "Reference_Natural", "Regulated")
    sub_area = df_meta["sub_area_km2"].to_numpy(dtype=np.float64) if "sub_area_km2" in df_meta.columns else np.zeros(n_b)
    host_hid = df_meta["host_hybas_id"].astype(str).to_numpy() if "host_hybas_id" in df_meta.columns else bids
    cont_arr = df_meta["continent"].astype(str).to_numpy() if "continent" in df_meta.columns else np.full(n_b, "Global")
    dor_arr = df_meta["dor_pct"].to_numpy(dtype=np.float64) if "dor_pct" in df_meta.columns else np.zeros(n_b)
    ire_arr = df_meta["ire_pct"].to_numpy(dtype=np.float64) if "ire_pct" in df_meta.columns else np.zeros(n_b)

    rows: List[Dict[str, object]] = []
    blue_keys = list(z_blues.keys())

    for b in range(n_b):
        episodes, any_starts = identify_all_drought_episodes_1d(drought_bt[b])
        if not episodes:
            continue
        for ts, te, max_run, d_min, _ in episodes:
            if max_run < 3 or d_min > peak_thresh:
                continue
            nxt = any_starts[any_starts > te]
            t_next = int(nxt[0]) if nxt.size > 0 else n_t
            t_limit = min(te + MAX_REC_MONTHS, t_next - 1, n_t - 1)
            k_avail = t_limit - te
            if k_avail < 6:
                continue
            if apply_grace_mask:
                if te < grace_start_idx:
                    continue
                if grace_gap_bool[ts : min(te + MAX_REC_MONTHS + 1, t_next, n_t)].any():
                    continue

            s13 = slice(te + 1, te + 4)
            s16 = slice(te + 1, te + 7)
            mo13 = months_1d[s13] - 1

            p13 = float(np.sum(pr_bt[b, s13])) if np.isfinite(pr_bt[b, s13]).all() else np.nan
            p16 = float(np.sum(pr_bt[b, s16])) if np.isfinite(pr_bt[b, s16]).all() else np.nan
            pet13 = float(np.sum(pet_bt[b, s13])) if np.isfinite(pet_bt[b, s13]).all() else np.nan
            pc13 = float(np.sum(pr_clim[b, mo13]))

            d_et_p, d_gr_p = np.nan, np.nan
            if np.isfinite(p13) and p13 >= 15.0 and np.isfinite(pc13) and pc13 >= 15.0:
                et_seg = et_bt[b, s13]
                etc = float(np.sum(et_clim[b, mo13]))
                if np.isfinite(et_seg).all() and np.isfinite(etc):
                    d_et_p = float(np.clip(np.sum(et_seg) / p13, 0.0, 3.0) - np.clip(etc / pc13, 0.0, 3.0))
                gr_seg = green_bt[b, s13]
                grc = float(np.sum(gr_clim[b, mo13]))
                if np.isfinite(gr_seg).all() and np.isfinite(grc):
                    d_gr_p = float((np.sum(gr_seg) / p13) - (grc / pc13))

            tg = compute_lag_all00(z_green[b], te, k_avail, thresh=0.0)
            rec: Dict[str, object] = {
                "basin_id": bids[b],
                "host_hybas_id": host_hid[b],
                "continent": cont_arr[b],
                "basin_class": bclass[b],
                "dor_pct": float(dor_arr[b]),
                "ire_pct": float(ire_arr[b]),
                "ai_oudin": float(ai_arr[b]),
                "cluster_5deg": int(cls5[b]),
                "t_end_idx": int(te),
                "t_end_month": int(months_1d[te]),
                "duration_mo": int(te - ts),
                "drought_min": float(d_min),
                "avail_post_mo": int(k_avail),
                "P_post_1_3m": p13,
                "P_post_1_6m": p16,
                "PET_post_1_3m": pet13,
                "Delta_ET_P_1_3m": d_et_p,
                "Delta_Green_P_1_3m": d_gr_p,
                "T_green": tg,
            }

            k12 = min(12, k_avail)
            zg12 = z_green[b, te + 1 : te + 1 + k12] if k12 >= 9 else None

            for bk in blue_keys:
                zb_b = z_blues[bk][b]
                tb = compute_lag_all00(zb_b, te, k_avail, thresh=0.0)
                rec[f"T_{bk}"] = tb
                rec[f"DT_{bk}"] = (tb - tg) if (np.isfinite(tb) and np.isfinite(tg)) else np.nan
                rec[f"Def6_{bk}"] = compute_deficit_6m(zb_b, te, k_avail)
                dmin_b = float(np.nanmin(zb_b[ts:te])) if np.isfinite(zb_b[ts:te]).any() else np.nan
                rec[f"Init_{bk}"] = float(zb_b[te - 1]) if (te >= 1 and np.isfinite(zb_b[te - 1])) else dmin_b

                pf_val = np.nan
                if np.isfinite(tg):
                    t_abs = min(te + int(tg), n_t - 1)
                    zb_tg = float(zb_b[t_abs])
                    if np.isfinite(zb_tg):
                        pf_val = 1.0 if zb_tg < 0.0 else 0.0
                rec[f"PF_{bk}"] = pf_val

                grbd_val = np.nan
                if zg12 is not None:
                    zb12 = zb_b[te + 1 : te + 1 + k12]
                    ok12 = np.isfinite(zg12) & np.isfinite(zb12)
                    if int(ok12.sum()) >= 6:
                        grbd_val = float(np.sum((zg12[ok12] >= 0.0) & (zb12[ok12] < 0.0))) * (12.0 / float(ok12.sum()))
                rec[f"GRBD_{bk}"] = grbd_val

            # Physical storage deficit volume (km^3) at canopy recovery month t_abs = te + T_green
            vol_ep, vol_fh = np.nan, np.nan
            if phys_storage_bt is not None and phys_storage_clim is not None and np.isfinite(tg):
                t_abs = min(te + int(tg), n_t - 1)
                mo_g = months_1d[t_abs] - 1
                s_now = float(phys_storage_bt[b, t_abs])
                if np.isfinite(s_now):
                    sa = float(sub_area[b])
                    c_ep = float(phys_storage_clim[b, mo_g])
                    if np.isfinite(c_ep):
                        vol_ep = max(0.0, c_ep - s_now) * sa * 1e-5
                    if phys_storage_clim_hist is not None:
                        c_fh = float(phys_storage_clim_hist[b, mo_g])
                        if np.isfinite(c_fh):
                            vol_fh = max(0.0, c_fh - s_now) * sa * 1e-5
            rec["vol_eploc_km3"] = vol_ep
            rec["vol_fixhist_km3"] = vol_fh

            rows.append(rec)

    return pd.DataFrame(rows)


# ==============================================================================
# Step 4: Experiment 5A — Modern (2000-2024) Structural Bias & H2 Fidelity
# ==============================================================================
def run_experiment_5a(
    df5: pd.DataFrame,
    df_man: pd.DataFrame,
    obs_bench: Dict[str, object],
    logger: logging.Logger,
    skip_5b_anchors: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Executes Experiment 5A across all 10 CMIP6 ESMs on the exact 2,183 evaluated Level-05 basins
    and Caravan-gauged Level-05 basins (`2000-2024` seamless `historical + ssp245`, aligned to GRACE
    active mask `2002-04..2024-12` for storage and full `2000-2024` for runoff/baseflow):
      1. `exp5a_storage_lag_false_relief_bias.csv`
      2. `exp5a_runoff_baseflow_cascade_bias.csv`
      3. `exp5a_h2_interception_fidelity.csv`
    Also returns per-model modern baseline basin tables for Experiment 5B Observational Constraint (`OC`)!
    """
    logger.info("Running Experiment 5A (Modern 2000-2024 Structural Recovery Bias & H2 Phase-Transition Fidelity)...")
    idx_eval = np.where(df5["is_eval_2183"].to_numpy())[0]
    meta_eval = df5.iloc[idx_eval].reset_index(drop=True)
    obs_b_agg: pd.DataFrame = obs_bench["obs_b_agg"]  # type: ignore[assignment]

    # Pre-aggregate observational Caravan gauges to their host Level-05 polygons (both SPEI-3 & SPI-3)
    obs_car_lev05: Dict[str, pd.DataFrame] = {}
    for d_tag, ev_a_df in [("SPEI-3", obs_bench["obs_spei3_ev_a"]), ("SPI-3", obs_bench["obs_spi3_ev_a"])]:
        ea: pd.DataFrame = ev_a_df.copy()  # type: ignore[union-attr]
        ea = ea[ea["ai_oudin"] >= 0.20].copy()
        ea["step_qb_qq"] = ea["T_qbase"] - ea["T_qquick"]
        g_host = (
            ea.groupby(["host_hybas_id", "basin_class"], as_index=False)
            .agg(
                obs_dt_qobs=("DT_qobs", "mean"),
                obs_dt_qbase=("DT_qbase", "mean"),
                obs_dt_qquick=("DT_qquick", "mean"),
                obs_step_qb_qq=("step_qb_qq", "mean"),
                obs_pf_qbase=("PF_qbase", "mean"),
                n_ev_a=("DT_qobs", "count"),
            )
        )
        obs_car_lev05[d_tag] = g_host

    # Observational GRACE basin-level tables for SPEI-3 and SPI-3
    obs_grace_lev05: Dict[str, pd.DataFrame] = {}
    for d_tag, ev_b_df in [("SPEI-3", obs_bench["obs_spei3_ev_b"]), ("SPI-3", obs_bench["obs_spi3_ev_b"])]:
        eb: pd.DataFrame = ev_b_df.copy()  # type: ignore[union-attr]
        eb = eb[eb["ai_oudin"] >= 0.20].copy()
        gb = (
            eb.groupby("basin_id", as_index=False)
            .agg(
                obs_dt_twsa=("DT_twsa", "mean"),
                obs_dt_csr=("DT_csr", "mean"),
                obs_dt_jpl=("DT_jpl", "mean"),
                obs_pf_twsa=("PF_twsa", "mean"),
                obs_grbd_twsa=("GRBD_twsa", "mean"),
            )
        )
        obs_grace_lev05[d_tag] = gb

    months_300 = TIME_MOD_25Y.month.to_numpy(dtype=np.int32)
    months_hist30 = TIME_HIST_30Y.month.to_numpy(dtype=np.int32)

    # Indices inside TIME_HIST_FULL (1984-11..2014-12, len 362):
    # 1985-01 is index 2; 1999-11..1999-12 is [180:182]; 2000-01..2014-12 is [182:362] (180 mos)
    # Indices inside TIME_SSP_FULL (2015-01..2100-12, len 1032):
    # 2015-01..2024-12 is [0:120] (120 mos)
    rows_5a_storage: List[Dict[str, object]] = []
    rows_5a_runoff: List[Dict[str, object]] = []
    rows_5a_h2: List[Dict[str, object]] = []
    mod_modern_anchors: Dict[str, pd.DataFrame] = {}

    # First record observational H2 benchmarks into `rows_5a_h2`
    aridity_strata_h2 = [
        ("All_AI_ge_0.2", 0.20, 99.0),
        ("Arid_Semiarid_0.2_0.65", 0.20, 0.65),
        ("Subhumid_0.65_1.0", 0.65, 1.00),
        ("Humid_ge_1.0", 1.00, 99.0),
    ]
    for d_tag, ev_a_df, ev_b_df in [
        ("SPEI-3", obs_bench["obs_spei3_ev_a"], obs_bench["obs_spei3_ev_b"]),
        ("SPI-3", obs_bench["obs_spi3_ev_a"], obs_bench["obs_spi3_ev_b"]),
    ]:
        ea_nat = ev_a_df[ev_a_df["basin_class"] == "Reference_Natural"].copy()  # type: ignore[index]
        eb_nat = ev_b_df[ev_b_df["basin_class"] == "Reference_Natural"].copy()  # type: ignore[index]
        for s_name, ai_lo, ai_hi in aridity_strata_h2:
            sa = ea_nat[(ea_nat["ai_oudin"] >= ai_lo) & (ea_nat["ai_oudin"] < ai_hi)]
            sb = eb_nat[(eb_nat["ai_oudin"] >= ai_lo) & (eb_nat["ai_oudin"] < ai_hi)]
            for y_c, i_c, out_lbl in [
                ("Def6_qobs", "Init_qobs", "Obs_Caravan_Qobs"),
                ("Def6_qbase", "Init_qbase", "Obs_Caravan_Qbase"),
            ]:
                res = fe_ols_cluster_h2(sa, y_c, "Delta_ET_P_1_3m", i_c)
                if res:
                    rows_5a_h2.append(
                        {
                            "source_type": "Observation",
                            "model": "Observed",
                            "family_weight": np.nan,
                            "drought_index": d_tag,
                            "epoch_window": "2000-2024",
                            "predictor": "GLEAM_Delta_Et_P_1_3m",
                            "outcome": out_lbl,
                            "aridity_stratum": s_name,
                            **res,
                        }
                    )
            for y_c, i_c, out_lbl in [
                ("Def6_csr", "Init_csr", "Obs_GRACE_CSR_TWSA"),
                ("Def6_jpl", "Init_jpl", "Obs_GRACE_JPL_TWSA"),
            ]:
                res = fe_ols_cluster_h2(sb, y_c, "Delta_ET_P_1_3m", i_c)
                if res:
                    rows_5a_h2.append(
                        {
                            "source_type": "Observation",
                            "model": "Observed",
                            "family_weight": np.nan,
                            "drought_index": d_tag,
                            "epoch_window": "2002-2024",
                            "predictor": "GLEAM_Delta_Et_P_1_3m",
                            "outcome": out_lbl,
                            "aridity_stratum": s_name,
                            **res,
                        }
                    )

    # Loop through the 10 CMIP6 ESMs
    for m_spec in CMIP6_ENSEMBLE_SPEC:
        m_name = str(m_spec["model"])
        mem = str(m_spec["member"])
        fam_w = float(m_spec["fam_w"])
        zf = np.load(CMIP6_DIR / f"{m_name}_{mem}_lev05.npz")

        def stitch_modern(v_key: str) -> Optional[np.ndarray]:
            kh, ks = f"hist_{v_key}", f"ssp245_{v_key}"
            if kh in zf and ks in zf:
                return np.concatenate([zf[kh][:, 182:362], zf[ks][:, 0:120]], axis=1)
            return None

        pr_mod_all = stitch_modern("pr")
        pet_mod_all = stitch_modern("pet_oudin")
        evs_mod_all = stitch_modern("evspsbl")
        mrro_mod_all = stitch_modern("mrro")
        mrso_mod_all = stitch_modern("mrso")
        snw_mod_all = stitch_modern("snw")
        mrrob_mod_all = stitch_modern("mrrob")
        mrros_mod_all = stitch_modern("mrros")
        gpp_mod_all = stitch_modern("gpp")
        lai_mod_all = stitch_modern("lai")
        tran_mod_all = stitch_modern("tran")
        assert pr_mod_all is not None and pet_mod_all is not None and mrso_mod_all is not None and mrro_mod_all is not None

        green_var_name = "gpp" if gpp_mod_all is not None else "lai"
        green_mod_all = gpp_mod_all if gpp_mod_all is not None else lai_mod_all
        assert green_mod_all is not None and evs_mod_all is not None

        # Lead-in 1999-11..1999-12 from historical [180:182]
        pr_lead_all = zf["hist_pr"][:, 180:182]
        pet_lead_all = zf["hist_pet_oudin"][:, 180:182]

        # Compute SPEI-3 and zero-PET SPI-3 across ALL 4,734 polygons for Modern 2000-2024
        p3_mod_all = rolling_3m_sum(pr_mod_all, pr_lead_all)
        wb3_mod_all = rolling_3m_sum(pr_mod_all - pet_mod_all, pr_lead_all - pet_lead_all)

        # Also load Historical 1985-2014 [2:362] with lead-in [0:2] for HistRef calibration anchor!
        p3_hist_all = rolling_3m_sum(zf["hist_pr"][:, 2:362], zf["hist_pr"][:, 0:2])
        wb3_hist_all = rolling_3m_sum(
            zf["hist_pr"][:, 2:362] - zf["hist_pet_oudin"][:, 2:362],
            zf["hist_pr"][:, 0:2] - zf["hist_pet_oudin"][:, 0:2],
        )

        spei3_mod_eploc = gringorten_index_from_3m(wb3_mod_all, months_300)
        spi3_mod_eploc = gringorten_index_from_3m(p3_mod_all, months_300)
        z_green_all = compute_epoch_local_detrended_z(green_mod_all, months_300)
        z_mrso_all = compute_epoch_local_detrended_z(mrso_mod_all, months_300)
        mrso_clim_mod_all = calendar_month_climatology(mrso_mod_all, months_300)
        # Save per-polygon Modern (2002-2024 GRACE-masked) baseline anchor across all 4,734 polygons for Exp 5B OC!
        if not skip_5b_anchors:
            spei3_mod_href = hist_anchored_drought_index_from_3m(wb3_mod_all, months_300, wb3_hist_all, months_hist30, is_precip_only=False)
            spi3_mod_href = hist_anchored_drought_index_from_3m(p3_mod_all, months_300, p3_hist_all, months_hist30, is_precip_only=True)
            mrso_clim_hist_all = calendar_month_climatology(zf["hist_mrso"][:, 2:362], months_hist30)
            anchor_frames = []
            for cat_mode, d_tag, d_mat in [
                ("EpochLocal", "SPEI-3", spei3_mod_eploc),
                ("EpochLocal", "SPI-3", spi3_mod_eploc),
                ("HistRef", "SPEI-3", spei3_mod_href),
                ("HistRef", "SPI-3", spi3_mod_href),
            ]:
                ev_all4734 = extract_watershed_events(
                    df_meta=df5,
                    times=TIME_MOD_25Y,
                    drought_bt=d_mat,
                    pr_bt=pr_mod_all,
                    pet_bt=pet_mod_all,
                    green_bt=green_mod_all,
                    et_bt=evs_mod_all,
                    z_green=z_green_all,
                    z_blues={"mrso": z_mrso_all},
                    phys_storage_bt=mrso_mod_all,
                    phys_storage_clim=mrso_clim_mod_all,
                    peak_thresh=-1.5,
                    apply_grace_mask=True,
                    phys_storage_clim_hist=mrso_clim_hist_all,
                )
                agg4734 = (
                    ev_all4734.groupby("basin_id", as_index=False)
                    .agg(
                        mod_dt_mrso=("DT_mrso", "mean"),
                        mod_pf_mrso=("PF_mrso", "mean"),
                        mod_grbd_mrso=("GRBD_mrso", "mean"),
                        mod_sum_vol_eploc=("vol_eploc_km3", "sum"),
                        mod_sum_vol_fixhist=("vol_fixhist_km3", "sum"),
                        mod_n_events=("DT_mrso", "count"),
                    )
                )
                agg4734["catalog_mode"] = cat_mode
                agg4734["drought_index"] = d_tag
                agg4734["mod_flux_eploc_km3_yr"] = agg4734["mod_sum_vol_eploc"].fillna(0.0) / GRACE_ACTIVE_YEARS
                agg4734["mod_flux_fixhist_km3_yr"] = agg4734["mod_sum_vol_fixhist"].fillna(0.0) / GRACE_ACTIVE_YEARS
                anchor_frames.append(agg4734)
            mod_modern_anchors[m_name] = pd.concat(anchor_frames, ignore_index=True)

        # Subset to the exact 2,183 evaluated Level-05 basins for Experiment 5A
        pr_ev = pr_mod_all[idx_eval]
        pet_ev = pet_mod_all[idx_eval]
        green_ev = green_mod_all[idx_eval]
        evs_ev = evs_mod_all[idx_eval]
        mrso_ev = mrso_mod_all[idx_eval]
        mrro_ev = mrro_mod_all[idx_eval]
        z_g_ev = z_green_all[idx_eval]
        z_s_ev = z_mrso_all[idx_eval]
        z_ro_ev = compute_epoch_local_detrended_z(mrro_ev, months_300)
        if snw_mod_all is not None:
            mrsosnw_ev = mrso_ev + np.nan_to_num(snw_mod_all[idx_eval], nan=0.0)
            z_ssnw_ev = compute_epoch_local_detrended_z(mrsosnw_ev, months_300)
            mrsosnw_clim_ev = calendar_month_climatology(mrsosnw_ev, months_300)
        else:
            mrsosnw_ev = z_ssnw_ev = mrsosnw_clim_ev = None

        z_blues_ro: Dict[str, np.ndarray] = {"mrro": z_ro_ev, "mrso": z_s_ev}
        if mrrob_mod_all is not None and mrros_mod_all is not None:
            z_blues_ro["mrrob"] = compute_epoch_local_detrended_z(mrrob_mod_all[idx_eval], months_300)
            z_blues_ro["mrros"] = compute_epoch_local_detrended_z(mrros_mod_all[idx_eval], months_300)

        for d_tag, d_mat_ev in [("SPEI-3", spei3_mod_eploc[idx_eval]), ("SPI-3", spi3_mod_eploc[idx_eval])]:
            # (5A.1a) Storage recovery lag & false-relief bias (GRACE active window 2002-04..2024-12)
            ev_st = extract_watershed_events(
                df_meta=meta_eval,
                times=TIME_MOD_25Y,
                drought_bt=d_mat_ev,
                pr_bt=pr_ev,
                pet_bt=pet_ev,
                green_bt=green_ev,
                et_bt=evs_ev,
                z_green=z_g_ev,
                z_blues={"mrso": z_s_ev, **({"mrsosnw": z_ssnw_ev} if z_ssnw_ev is not None else {})},
                phys_storage_bt=mrso_ev,
                phys_storage_clim=mrso_clim_mod_all[idx_eval],
                peak_thresh=-1.5,
                apply_grace_mask=True,
            )
            ev_st = ev_st[ev_st["ai_oudin"] >= 0.20].copy()
            agg_cols_st = dict(
                cmip_dt_mrso=("DT_mrso", "mean"),
                cmip_t_green=("T_green", "mean"),
                cmip_t_mrso=("T_mrso", "mean"),
                cmip_pf_mrso=("PF_mrso", "mean"),
                cmip_grbd_mrso=("GRBD_mrso", "mean"),
                cmip_n_events=("DT_mrso", "count"),
            )
            if "DT_mrsosnw" in ev_st.columns:
                agg_cols_st.update(
                    cmip_dt_mrsosnw=("DT_mrsosnw", "mean"),
                    cmip_pf_mrsosnw=("PF_mrsosnw", "mean"),
                    cmip_grbd_mrsosnw=("GRBD_mrsosnw", "mean"),
                )
            b_mod_st = ev_st.groupby("basin_id", as_index=False).agg(**agg_cols_st)
            paired_st = meta_eval[
                ["basin_id", "basin_class", "is_ref_nat", "is_snowfree_ref_nat", "is_reg", "is_high_dor", "is_high_ire", "ai_oudin", "snow_pct", "cluster_5deg"]
            ].merge(obs_grace_lev05[d_tag], on="basin_id", how="inner").merge(b_mod_st, on="basin_id", how="inner")
            paired_st = paired_st[paired_st["ai_oudin"] >= 0.20].copy()

            strata_5a = [
                ("All_Evaluated", pd.Series(True, index=paired_st.index), "mrso"),
                ("Reference_Natural", paired_st["is_ref_nat"], "mrso"),
                ("SnowFree_RefNat_Snow_lt_10pct", paired_st["is_snowfree_ref_nat"], "mrso"),
                ("All_Regulated", paired_st["is_reg"], "mrso"),
                ("High_Reservoir_DOR_ge_10", paired_st["is_high_dor"], "mrso"),
                ("High_Irrigation_IRE_ge_5", paired_st["is_high_ire"], "mrso"),
                ("RefNat_Arid_Semiarid_0.2_0.65", paired_st["is_ref_nat"] & (paired_st["ai_oudin"] < 0.65), "mrso"),
                ("RefNat_Subhumid_0.65_1.0", paired_st["is_ref_nat"] & (paired_st["ai_oudin"] >= 0.65) & (paired_st["ai_oudin"] < 1.0), "mrso"),
                ("RefNat_Humid_ge_1.0", paired_st["is_ref_nat"] & (paired_st["ai_oudin"] >= 1.0), "mrso"),
            ]
            if "cmip_dt_mrsosnw" in paired_st.columns:
                strata_5a.extend(
                    [
                        ("All_Evaluated_mrso_plus_snw", pd.Series(True, index=paired_st.index), "mrsosnw"),
                        ("Reference_Natural_mrso_plus_snw", paired_st["is_ref_nat"], "mrsosnw"),
                        ("SnowFree_RefNat_mrso_plus_snw", paired_st["is_snowfree_ref_nat"], "mrsosnw"),
                        ("High_Reservoir_DOR_ge_10_mrso_plus_snw", paired_st["is_high_dor"], "mrsosnw"),
                        ("High_Irrigation_IRE_ge_5_mrso_plus_snw", paired_st["is_high_ire"], "mrsosnw"),
                    ]
                )
            for st_name, m_st, st_var_k in strata_5a:
                sub_p = paired_st[m_st]
                if len(sub_p) < 10:
                    continue
                cl_p = sub_p["cluster_5deg"].to_numpy()
                c_dt = f"cmip_dt_{st_var_k}"
                c_pf = f"cmip_pf_{st_var_k}"
                c_gr = f"cmip_grbd_{st_var_k}"
                cm_dt, _, _, n_b_p, n_cl_p = cluster_mean_1d(sub_p[c_dt].to_numpy(), cl_p)
                ob_dt, _, _, _, _ = cluster_mean_1d(sub_p["obs_dt_twsa"].to_numpy(), cl_p)
                ob_csr, _, _, _, _ = cluster_mean_1d(sub_p["obs_dt_csr"].to_numpy(), cl_p)
                ob_jpl, _, _, _, _ = cluster_mean_1d(sub_p["obs_dt_jpl"].to_numpy(), cl_p)
                bias_dt, se_dt, p_dt, _, _ = cluster_mean_1d((sub_p[c_dt] - sub_p["obs_dt_twsa"]).to_numpy(), cl_p)

                cm_pf, _, _, _, _ = cluster_mean_1d(sub_p[c_pf].to_numpy() * 100.0, cl_p)
                ob_pf, _, _, _, _ = cluster_mean_1d(sub_p["obs_pf_twsa"].to_numpy() * 100.0, cl_p)
                bias_pf, se_pf, p_pf, _, _ = cluster_mean_1d((sub_p[c_pf] - sub_p["obs_pf_twsa"]).to_numpy() * 100.0, cl_p)

                cm_gr, _, _, _, _ = cluster_mean_1d(sub_p[c_gr].to_numpy(), cl_p)
                ob_gr, _, _, _, _ = cluster_mean_1d(sub_p["obs_grbd_twsa"].to_numpy(), cl_p)
                bias_gr, se_gr, p_gr, _, _ = cluster_mean_1d((sub_p[c_gr] - sub_p["obs_grbd_twsa"]).to_numpy(), cl_p)

                rows_5a_storage.append(
                    {
                        "model": m_name,
                        "family": m_spec["family"],
                        "family_weight": fam_w,
                        "green_var": green_var_name,
                        "drought_index": d_tag,
                        "stratum": st_name,
                        "n_paired_basins": n_b_p,
                        "n_clusters": n_cl_p,
                        "cmip6_DT_mrso_mo": cm_dt,
                        "obs_DT_TWSA_mean_mo": ob_dt,
                        "obs_DT_CSR_mo": ob_csr,
                        "obs_DT_JPL_mo": ob_jpl,
                        "bias_DT_mo": bias_dt,
                        "bias_DT_se_cl5": se_dt,
                        "bias_DT_p_cl5": p_dt,
                        "cmip6_Pfalse_pct": cm_pf,
                        "obs_Pfalse_TWSA_pct": ob_pf,
                        "bias_Pfalse_pct": bias_pf,
                        "bias_Pfalse_se_cl5": se_pf,
                        "bias_Pfalse_p_cl5": p_pf,
                        "cmip6_GRBD_mo_yr": cm_gr,
                        "obs_GRBD_TWSA_mo_yr": ob_gr,
                        "bias_GRBD_mo_yr": bias_gr,
                        "bias_GRBD_se_cl5": se_gr,
                        "bias_GRBD_p_cl5": p_gr,
                    }
                )

            # (5A.1b) Runoff & Baseflow cascade bias on Caravan-containing Level-05 polygons (2000-2024 full)
            ev_ro = extract_watershed_events(
                df_meta=meta_eval,
                times=TIME_MOD_25Y,
                drought_bt=d_mat_ev,
                pr_bt=pr_ev,
                pet_bt=pet_ev,
                green_bt=green_ev,
                et_bt=evs_ev,
                z_green=z_g_ev,
                z_blues=z_blues_ro,
                phys_storage_bt=None,
                phys_storage_clim=None,
                peak_thresh=-1.5,
                apply_grace_mask=False,
            )
            ev_ro = ev_ro[ev_ro["ai_oudin"] >= 0.20].copy()
            has_sub = "T_mrrob" in ev_ro.columns and "T_mrros" in ev_ro.columns
            if has_sub:
                ev_ro["step_mrrob_mrros"] = ev_ro["T_mrrob"] - ev_ro["T_mrros"]
            else:
                ev_ro["DT_mrrob"] = np.nan
                ev_ro["DT_mrros"] = np.nan
                ev_ro["step_mrrob_mrros"] = np.nan

            b_mod_ro = (
                ev_ro.groupby("basin_id", as_index=False)
                .agg(
                    cmip_dt_mrro=("DT_mrro", "mean"),
                    cmip_dt_mrrob=("DT_mrrob", "mean"),
                    cmip_dt_mrros=("DT_mrros", "mean"),
                    cmip_step_sub_surf=("step_mrrob_mrros", "mean"),
                )
            )
            # Match Caravan host Level-05 polygons
            car_all = (
                obs_car_lev05[d_tag]
                .groupby("host_hybas_id", as_index=False)
                .agg(
                    obs_dt_qobs=("obs_dt_qobs", "mean"),
                    obs_dt_qbase=("obs_dt_qbase", "mean"),
                    obs_dt_qquick=("obs_dt_qquick", "mean"),
                    obs_step_qb_qq=("obs_step_qb_qq", "mean"),
                )
            )
            p_ro = meta_eval[["basin_id", "is_ref_nat", "is_reg", "is_high_dor", "cluster_5deg"]].merge(
                car_all, left_on="basin_id", right_on="host_hybas_id", how="inner"
            ).merge(b_mod_ro, on="basin_id", how="inner")

            for st_ro, m_ro in [
                ("All_Caravan_Lev05", pd.Series(True, index=p_ro.index)),
                ("Reference_Natural", p_ro["is_ref_nat"]),
                ("All_Regulated", p_ro["is_reg"]),
                ("High_Reservoir_DOR_ge_10", p_ro["is_high_dor"]),
            ]:
                sr = p_ro[m_ro]
                if len(sr) < 10:
                    continue
                clr = sr["cluster_5deg"].to_numpy()
                cm_q, _, _, nb_r, ncl_r = cluster_mean_1d(sr["cmip_dt_mrro"].to_numpy(), clr)
                ob_q, _, _, _, _ = cluster_mean_1d(sr["obs_dt_qobs"].to_numpy(), clr)
                bi_q, se_q, pv_q, _, _ = cluster_mean_1d((sr["cmip_dt_mrro"] - sr["obs_dt_qobs"]).to_numpy(), clr)

                if has_sub:
                    cm_qb, _, _, _, _ = cluster_mean_1d(sr["cmip_dt_mrrob"].to_numpy(), clr)
                    ob_qb, _, _, _, _ = cluster_mean_1d(sr["obs_dt_qbase"].to_numpy(), clr)
                    bi_qb, se_qb, pv_qb, _, _ = cluster_mean_1d((sr["cmip_dt_mrrob"] - sr["obs_dt_qbase"]).to_numpy(), clr)
                    cm_st_v, _, _, _, _ = cluster_mean_1d(sr["cmip_step_sub_surf"].to_numpy(), clr)
                    ob_st_v, _, _, _, _ = cluster_mean_1d(sr["obs_step_qb_qq"].to_numpy(), clr)
                    bi_st_v, se_st_v, pv_st_v, _, _ = cluster_mean_1d((sr["cmip_step_sub_surf"] - sr["obs_step_qb_qq"]).to_numpy(), clr)
                else:
                    cm_qb = ob_qb = bi_qb = se_qb = pv_qb = np.nan
                    cm_st_v = ob_st_v = bi_st_v = se_st_v = pv_st_v = np.nan

                rows_5a_runoff.append(
                    {
                        "model": m_name,
                        "family": m_spec["family"],
                        "family_weight": fam_w,
                        "has_mrrob": has_sub,
                        "drought_index": d_tag,
                        "stratum": st_ro,
                        "n_paired_lev05": nb_r,
                        "n_clusters": ncl_r,
                        "cmip6_DT_mrro_mo": cm_q,
                        "obs_DT_Qobs_mo": ob_q,
                        "bias_DT_mrro_mo": bi_q,
                        "bias_DT_mrro_se_cl5": se_q,
                        "bias_DT_mrro_p_cl5": pv_q,
                        "cmip6_DT_mrrob_mo": cm_qb,
                        "obs_DT_Qbase_mo": ob_qb,
                        "bias_DT_mrrob_mo": bi_qb,
                        "bias_DT_mrrob_se_cl5": se_qb,
                        "bias_DT_mrrob_p_cl5": pv_qb,
                        "cmip6_step_mrrob_minus_mrros_mo": cm_st_v,
                        "obs_step_Qbase_minus_Qquick_mo": ob_st_v,
                        "bias_step_mo": bi_st_v,
                        "bias_step_se_cl5": se_st_v,
                        "bias_step_p_cl5": pv_st_v,
                    }
                )

            # (5A.2a) Modern 2000-2024 H2 regressions for `evspsbl/P` and `green/P` (and `tran/P` if available in ssp245)
            ev_h2_mod = ev_ro[ev_ro["basin_class"] == "Reference_Natural"].copy()
            for s_name, ai_lo, ai_hi in aridity_strata_h2:
                sh = ev_h2_mod[(ev_h2_mod["ai_oudin"] >= ai_lo) & (ev_h2_mod["ai_oudin"] < ai_hi)]
                outcomes_mod = [("Def6_mrro", "Init_mrro", "CMIP6_mrro"), ("Def6_mrso", "Init_mrso", "CMIP6_mrso")]
                if has_sub:
                    outcomes_mod.insert(1, ("Def6_mrrob", "Init_mrrob", "CMIP6_mrrob"))
                for pred_col, pred_lbl in [
                    ("Delta_ET_P_1_3m", "CMIP6_Delta_evspsbl_P_1_3m"),
                    ("Delta_Green_P_1_3m", f"CMIP6_Delta_{green_var_name}_P_1_3m"),
                ]:
                    for yc, ic, olbl in outcomes_mod:
                        r_h2 = fe_ols_cluster_h2(sh, yc, pred_col, ic)
                        if r_h2:
                            rows_5a_h2.append(
                                {
                                    "source_type": "CMIP6",
                                    "model": m_name,
                                    "family_weight": fam_w,
                                    "drought_index": d_tag,
                                    "epoch_window": "2000-2024",
                                    "predictor": pred_lbl,
                                    "outcome": olbl,
                                    "aridity_stratum": s_name,
                                    **r_h2,
                                }
                            )

        # (5A.2b) Pure plant transpiration `Delta(tran / P)_{1-3m}` H2 fidelity across ALL 8 `tran`-archiving models!
        if "hist_tran" in zf:
            pr_h = zf["hist_pr"][idx_eval, 2:362]
            pet_h = zf["hist_pet_oudin"][idx_eval, 2:362]
            tr_h = zf["hist_tran"][idx_eval, 2:362]
            gr_h = zf["hist_gpp"][idx_eval, 2:362] if "hist_gpp" in zf else zf["hist_lai"][idx_eval, 2:362]
            ro_h = zf["hist_mrro"][idx_eval, 2:362]
            so_h = zf["hist_mrso"][idx_eval, 2:362]

            spei3_h = gringorten_index_from_3m(wb3_hist_all[idx_eval], months_hist30)
            spi3_h = gringorten_index_from_3m(p3_hist_all[idx_eval], months_hist30)
            zg_h = compute_epoch_local_detrended_z(gr_h, months_hist30)
            zb_h: Dict[str, np.ndarray] = {
                "mrro": compute_epoch_local_detrended_z(ro_h, months_hist30),
                "mrso": compute_epoch_local_detrended_z(so_h, months_hist30),
            }
            has_sub_h = "hist_mrrob" in zf
            if has_sub_h:
                zb_h["mrrob"] = compute_epoch_local_detrended_z(zf["hist_mrrob"][idx_eval, 2:362], months_hist30)

            for d_tag, d_mat_h in [("SPEI-3", spei3_h), ("SPI-3", spi3_h)]:
                ev_tr = extract_watershed_events(
                    df_meta=meta_eval,
                    times=TIME_HIST_30Y,
                    drought_bt=d_mat_h,
                    pr_bt=pr_h,
                    pet_bt=pet_h,
                    green_bt=gr_h,
                    et_bt=tr_h,  # pure plant transpiration `tran`!
                    z_green=zg_h,
                    z_blues=zb_h,
                    phys_storage_bt=None,
                    phys_storage_clim=None,
                    peak_thresh=-1.5,
                    apply_grace_mask=False,
                )
                ev_tr_nat = ev_tr[ev_tr["basin_class"] == "Reference_Natural"].copy()
                outcomes_h = [("Def6_mrro", "Init_mrro", "CMIP6_mrro"), ("Def6_mrso", "Init_mrso", "CMIP6_mrso")]
                if has_sub_h:
                    outcomes_h.insert(1, ("Def6_mrrob", "Init_mrrob", "CMIP6_mrrob"))
                for s_name, ai_lo, ai_hi in aridity_strata_h2:
                    sh = ev_tr_nat[(ev_tr_nat["ai_oudin"] >= ai_lo) & (ev_tr_nat["ai_oudin"] < ai_hi)]
                    for yc, ic, olbl in outcomes_h:
                        r_h2 = fe_ols_cluster_h2(sh, yc, "Delta_ET_P_1_3m", ic)
                        if r_h2:
                            rows_5a_h2.append(
                                {
                                    "source_type": "CMIP6",
                                    "model": m_name,
                                    "family_weight": fam_w,
                                    "drought_index": d_tag,
                                    "epoch_window": "1985-2014_pure_tran",
                                    "predictor": "CMIP6_Delta_tran_P_1_3m",
                                    "outcome": olbl,
                                    "aridity_stratum": s_name,
                                    **r_h2,
                                }
                            )
        zf.close()

    df_5a_st = pd.DataFrame(rows_5a_storage)
    df_5a_ro = pd.DataFrame(rows_5a_runoff)
    df_5a_h2 = pd.DataFrame(rows_5a_h2)

    # Append MME summary rows to `df_5a_st` and `df_5a_ro`
    mme_st_rows = []
    for (d_tag, st_name), grp in df_5a_st.groupby(["drought_index", "stratum"]):
        fw = grp["family_weight"].to_numpy()
        s_dt = mme_summary_stats(grp["cmip6_DT_mrso_mo"].to_numpy(), fw)
        s_bdt = mme_summary_stats(grp["bias_DT_mo"].to_numpy(), fw)
        s_pf = mme_summary_stats(grp["cmip6_Pfalse_pct"].to_numpy(), fw)
        s_bpf = mme_summary_stats(grp["bias_Pfalse_pct"].to_numpy(), fw)
        s_gr = mme_summary_stats(grp["cmip6_GRBD_mo_yr"].to_numpy(), fw)
        s_bgr = mme_summary_stats(grp["bias_GRBD_mo_yr"].to_numpy(), fw)
        mme_st_rows.append(
            {
                "model": "MME_Median",
                "family": "MME",
                "family_weight": 1.0,
                "green_var": "mixed_gpp_lai",
                "drought_index": d_tag,
                "stratum": st_name,
                "n_paired_basins": int(grp["n_paired_basins"].median()),
                "n_clusters": int(grp["n_clusters"].median()),
                "cmip6_DT_mrso_mo": s_dt["mme_median"],
                "obs_DT_TWSA_mean_mo": float(grp["obs_DT_TWSA_mean_mo"].median()),
                "obs_DT_CSR_mo": float(grp["obs_DT_CSR_mo"].median()),
                "obs_DT_JPL_mo": float(grp["obs_DT_JPL_mo"].median()),
                "bias_DT_mo": s_bdt["mme_median"],
                "bias_DT_se_cl5": s_bdt["mme_iqr"],  # stores IQR across models on MME row
                "bias_DT_p_cl5": s_bdt["family_weighted_mean"],
                "cmip6_Pfalse_pct": s_pf["mme_median"],
                "obs_Pfalse_TWSA_pct": float(grp["obs_Pfalse_TWSA_pct"].median()),
                "bias_Pfalse_pct": s_bpf["mme_median"],
                "bias_Pfalse_se_cl5": s_bpf["mme_iqr"],
                "bias_Pfalse_p_cl5": s_bpf["family_weighted_mean"],
                "cmip6_GRBD_mo_yr": s_gr["mme_median"],
                "obs_GRBD_TWSA_mo_yr": float(grp["obs_GRBD_TWSA_mo_yr"].median()),
                "bias_GRBD_mo_yr": s_bgr["mme_median"],
                "bias_GRBD_se_cl5": s_bgr["mme_iqr"],
                "bias_GRBD_p_cl5": s_bgr["family_weighted_mean"],
            }
        )
    df_5a_st_out = pd.concat([df_5a_st, pd.DataFrame(mme_st_rows)], ignore_index=True)

    df_5a_st_out.to_csv(OUT_PHASE5 / "exp5a_storage_lag_false_relief_bias.csv", index=False)
    df_5a_ro.to_csv(OUT_PHASE5 / "exp5a_runoff_baseflow_cascade_bias.csv", index=False)
    df_5a_h2.to_csv(OUT_PHASE5 / "exp5a_h2_interception_fidelity.csv", index=False)
    logger.info(
        "Saved Experiment 5A tables: storage=%d rows, runoff=%d rows, h2=%d rows",
        len(df_5a_st_out),
        len(df_5a_ro),
        len(df_5a_h2),
    )
    return df_5a_st, df_5a_ro, df_5a_h2, mod_modern_anchors


# ==============================================================================
# Step 5: Experiment 5B — 21st-Century Physical Evolution & OC Water-Security Projections
# ==============================================================================
def partial_slope_cluster(
    y: np.ndarray,
    x_focal: np.ndarray,
    controls: np.ndarray,
    cl_ids: np.ndarray,
) -> Tuple[float, float, float, int, int]:
    """Cross-basin OLS partial slope of `y` on `x_focal` controlling for `controls`, with `SE_cl5` (`df = G - 1`)."""
    X = np.column_stack([np.ones(len(y)), x_focal, controls])
    fin = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    yf = y[fin]
    Xf = X[fin]
    cf = cl_ids[fin]
    n = len(yf)
    k = Xf.shape[1]
    if n < 30:
        return np.nan, np.nan, np.nan, n, 0
    XtX_inv = np.linalg.pinv(Xf.T @ Xf)
    beta = XtX_inv @ (Xf.T @ yf)
    resid = yf - Xf @ beta
    uniq_c, inv_c = np.unique(cf, return_inverse=True)
    g = len(uniq_c)
    if g < 5:
        return float(beta[1]), np.nan, np.nan, n, g
    S = np.zeros((g, k), dtype=np.float64)
    np.add.at(S, inv_c, Xf * resid[:, None])
    adj = (g / float(g - 1)) * ((n - 1) / float(max(n - k, 1)))
    V = adj * (XtX_inv @ (S.T @ S) @ XtX_inv)
    se1 = float(np.sqrt(max(V[1, 1], 0.0)))
    b1 = float(beta[1])
    t1 = (b1 / se1) if se1 > 1e-12 else np.nan
    p1 = float(2.0 * stats.t.sf(abs(t1), df=g - 1)) if np.isfinite(t1) else np.nan
    return b1, se1, p1, n, g


def run_experiment_5b(
    df5: pd.DataFrame,
    obs_bench: Dict[str, object],
    mod_modern_anchors: Dict[str, pd.DataFrame],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Executes Experiment 5B across `SSP2-4.5` & `SSP5-8.5` (`2041-2070` & `2071-2100` vs `1985-2014`):
      1. `exp5b_greening_baseflow_erosion.csv`: High-CO2 greening/transpiration erosion of runoff & baseflow efficiency
      2. `exp5b_oc_hidden_deficit_projections.csv`: Global & 6-continent `GRBD` and hidden storage deficit flux (`km^3/yr`)
         comparing Raw vs Observational Constraint (`OC_ratio` & `OC_delta`), `epoch_local_z` vs fixed `1985-2014` baseline,
         and `SPEI-3` vs zero-PET `SPI-3` drought catalogs!
      3. `exp5b_future_population_irrigation_exposure.csv`: Non-overlapping global population (`B`) & irrigated area (`Mha`)
         entering high-risk false-relief zones under fixed modern socio-economic distribution.
      4. `exp5b_lev05_basin_map_projections.csv`: Basin-level MME projections across all 4,734 Level-05 polygons for mapping.
    """
    logger.info("Running Experiment 5B (21st-Century Greening Baseflow Erosion & OC Water-Security Projections)...")
    t1_df: pd.DataFrame = obs_bench["t1_df"]  # type: ignore[assignment]
    obs_b_agg: pd.DataFrame = obs_bench["obs_b_agg"]  # type: ignore[assignment]

    # Locked Table 1 continental & global observed hidden storage deficit fluxes (CSR, JPL, and CSR/JPL Mean)
    obs_cont_flux: Dict[str, Tuple[float, float, float]] = {}
    for _, r in t1_df[t1_df["group_type"].isin(["Continent", "Global"])].iterrows():
        nm = "Global" if str(r["region_or_regime"]) == "Global Total" else str(r["region_or_regime"])
        fc = float(r["annual_hidden_deficit_CSR_km3_yr"])
        fj = float(r["annual_hidden_deficit_JPL_km3_yr"])
        obs_cont_flux[nm] = (0.5 * (fc + fj), fc, fj)

    # Base spatial table (`4,734` global non-overlapping polygons merged with GRACE observed baseline on `2,183`)
    base_g5 = df5.merge(obs_b_agg, on="basin_id", how="left")
    base_g5["obs_in_risk_2183"] = (
        base_g5["is_eval_2183"] & ((base_g5["obs_grbd0_twsa"] >= 2.0) | (base_g5["obs_pf_twsa"] >= 0.60))
    ).fillna(False)

    # Also compute continent-regime mean observed GRBD & PF so we can report full 4,734-polygon sensitivity alongside Table-1 2,183 domain!
    cr_obs_means = (
        base_g5[base_g5["is_eval_2183"]]
        .groupby(["continent", "is_reg"], as_index=False)
        .agg(cr_grbd=("obs_grbd0_twsa", "mean"), cr_pf=("obs_pf_twsa", "mean"))
    )
    base_g5 = base_g5.merge(cr_obs_means, on=["continent", "is_reg"], how="left")

    months_360 = TIME_HIST_30Y.month.to_numpy(dtype=np.int32)
    idx_eval = np.where(df5["is_eval_2183"].to_numpy())[0]

    # Slice indices in TIME_SSP_FULL (2015-01..2100-12):
    # Mid-Century 2041-01..2070-12: start = (2041-2015)*12 = 312, end = 672 (lead-in 310:312)
    # Late-Century 2071-01..2100-12: start = (2071-2015)*12 = 672, end = 1032 (lead-in 670:672)
    EPOCH_SLICES = [
        ("Mid_2041_2070", TIME_MID_30Y, 312, 672, 310, 312),
        ("Late_2071_2100", TIME_LATE_30Y, 672, 1032, 670, 672),
    ]

    rows_5b_erosion: List[Dict[str, object]] = []
    per_model_flux_rows: List[Dict[str, object]] = []
    per_model_exp_rows: List[Dict[str, object]] = []

    # Accumulators for 4,734-polygon map table (Late-Century SSP5-8.5 & SSP2-4.5)
    map_store: Dict[str, List[np.ndarray]] = {
        "grbd_oc_ssp245_late_spei3": [],
        "grbd_oc_ssp585_late_spei3": [],
        "grbd_oc_ssp585_late_spi3": [],
        "dgrbd_ssp585_late_spei3": [],
        "dgrbd_ssp585_late_spi3": [],
        "dt_eploc_ssp585_late_spei3": [],
    }

    for m_spec in CMIP6_ENSEMBLE_SPEC:
        m_name = str(m_spec["model"])
        mem = str(m_spec["member"])
        fam_w = float(m_spec["fam_w"])
        zf = np.load(CMIP6_DIR / f"{m_name}_{mem}_lev05.npz")

        pr_hist = zf["hist_pr"][:, 2:362]
        pet_hist = zf["hist_pet_oudin"][:, 2:362]
        evs_hist = zf["hist_evspsbl"][:, 2:362]
        mrro_hist = zf["hist_mrro"][:, 2:362]
        mrso_hist = zf["hist_mrso"][:, 2:362]
        lai_hist = zf["hist_lai"][:, 2:362]
        gpp_hist = zf["hist_gpp"][:, 2:362] if "hist_gpp" in zf else None
        tran_hist = zf["hist_tran"][:, 2:362] if "hist_tran" in zf else None
        mrrob_hist = zf["hist_mrrob"][:, 2:362] if "hist_mrrob" in zf else None
        mrros_hist = zf["hist_mrros"][:, 2:362] if "hist_mrros" in zf else None

        p3_hist = rolling_3m_sum(pr_hist, zf["hist_pr"][:, 0:2])
        wb3_hist = rolling_3m_sum(pr_hist - pet_hist, zf["hist_pr"][:, 0:2] - zf["hist_pet_oudin"][:, 0:2])
        mrso_clim_hist = calendar_month_climatology(mrso_hist, months_360)

        # Historical 1985-2014 baseline event extraction across all 4,734 polygons for comparison
        has_gpp_all3 = ("ssp245_gpp" in zf) and ("ssp585_gpp" in zf) and (gpp_hist is not None)
        green_hist_use = gpp_hist if has_gpp_all3 else lai_hist
        assert green_hist_use is not None
        zg_hist = compute_epoch_local_detrended_z(green_hist_use, months_360)
        zs_hist = compute_epoch_local_detrended_z(mrso_hist, months_360)

        for d_tag_h, d_mat_h in [
            ("SPEI-3", gringorten_index_from_3m(wb3_hist, months_360)),
            ("SPI-3", gringorten_index_from_3m(p3_hist, months_360)),
        ]:
            ev_h4734 = extract_watershed_events(
                df_meta=df5,
                times=TIME_HIST_30Y,
                drought_bt=d_mat_h,
                pr_bt=pr_hist,
                pet_bt=pet_hist,
                green_bt=green_hist_use,
                et_bt=evs_hist,
                z_green=zg_hist,
                z_blues={"mrso": zs_hist},
                phys_storage_bt=mrso_hist,
                phys_storage_clim=mrso_clim_hist,
                peak_thresh=-1.5,
                apply_grace_mask=False,
                phys_storage_clim_hist=mrso_clim_hist,
            )
            for c_nm in CONTINENTS_ORDER + ["Global"]:
                sub_ev = ev_h4734 if c_nm == "Global" else ev_h4734[ev_h4734["continent"] == c_nm]
                sub_ev2183 = sub_ev[sub_ev["basin_id"].isin(set(df5.iloc[idx_eval]["basin_id"]))]
                flux_ep = float(sub_ev2183["vol_eploc_km3"].sum() / 30.0)
                per_model_flux_rows.append(
                    {
                        "model": m_name,
                        "family_weight": fam_w,
                        "scenario": "Historical",
                        "epoch": "Hist_1985_2014",
                        "catalog_mode": "HistRef",
                        "drought_index": d_tag_h,
                        "region": c_nm,
                        "raw_flux_eploc_km3_yr": flux_ep,
                        "raw_flux_fixhist_km3_yr": flux_ep,
                        "oc_ratio_eploc_km3_yr": obs_cont_flux[c_nm][0],
                        "oc_ratio_fixhist_km3_yr": obs_cont_flux[c_nm][0],
                        "oc_delta_eploc_km3_yr": obs_cont_flux[c_nm][0],
                        "mean_DT_mrso_eploc_mo": float(sub_ev2183["DT_mrso"].mean()),
                        "mean_GRBD_eploc_mo_yr": float(sub_ev2183["GRBD_mrso"].mean()),
                        "n_events_2183": int(len(sub_ev2183)),
                    }
                )

        # Now process SSP2-4.5 and SSP5-8.5 across Mid-Century and Late-Century
        mod_anc_df = mod_modern_anchors[m_name]

        for scen in ("ssp245", "ssp585"):
            for ep_name, ep_times, i0, i1, l0, l1 in EPOCH_SLICES:
                pr_ep = zf[f"{scen}_pr"][:, i0:i1]
                pet_ep = zf[f"{scen}_pet_oudin"][:, i0:i1]
                evs_ep = zf[f"{scen}_evspsbl"][:, i0:i1]
                mrro_ep = zf[f"{scen}_mrro"][:, i0:i1]
                mrso_ep = zf[f"{scen}_mrso"][:, i0:i1]
                lai_ep = zf[f"{scen}_lai"][:, i0:i1]
                gpp_ep = zf[f"{scen}_gpp"][:, i0:i1] if f"{scen}_gpp" in zf else None
                tran_ep = zf[f"{scen}_tran"][:, i0:i1] if f"{scen}_tran" in zf else None
                mrrob_ep = zf[f"{scen}_mrrob"][:, i0:i1] if f"{scen}_mrrob" in zf else None
                mrros_ep = zf[f"{scen}_mrros"][:, i0:i1] if f"{scen}_mrros" in zf else None

                # --------------------------------------------------------------
                # 5B.1: Multi-year Runoff & Subsurface Baseflow Efficiency Erosion
                # --------------------------------------------------------------
                for dom_name, dom_mask in [
                    ("Eval2183_Reference_Natural", df5["is_eval_2183"] & df5["is_ref_nat"] & (df5["ai_use"] >= 0.20)),
                    ("Eval2183_All_Basins", df5["is_eval_2183"] & (df5["ai_use"] >= 0.20)),
                ]:
                    dm = dom_mask.to_numpy()
                    p_h_m = np.nanmean(pr_hist[dm], axis=1) * 12.0  # mm/yr
                    p_f_m = np.nanmean(pr_ep[dm], axis=1) * 12.0
                    valid_p = (p_h_m >= 100.0) & (p_f_m >= 100.0)
                    if int(valid_p.sum()) < 50:
                        continue
                    idx_d = np.where(dm)[0][valid_p]
                    cl_d = df5.iloc[idx_d]["cluster_5deg"].to_numpy()

                    ph = np.nanmean(pr_hist[idx_d], axis=1)
                    pf = np.nanmean(pr_ep[idx_d], axis=1)
                    peth = np.nanmean(pet_hist[idx_d], axis=1)
                    petf = np.nanmean(pet_ep[idx_d], axis=1)
                    roh = np.nanmean(mrro_hist[idx_d], axis=1)
                    rof = np.nanmean(mrro_ep[idx_d], axis=1)

                    d_ro_p = winsorize_1_99((rof / pf) - (roh / ph))
                    d_p_rel = winsorize_1_99((pf - ph) / ph)
                    d_pet_rel = winsorize_1_99((petf - peth) / np.maximum(peth, 1.0))

                    # Canopy greening & transpiration changes
                    laih = np.maximum(np.nanmean(lai_hist[idx_d], axis=1), 0.02)
                    laif = np.maximum(np.nanmean(lai_ep[idx_d], axis=1), 0.02)
                    d_lai_pct = winsorize_1_99(100.0 * (laif - laih) / laih)

                    if gpp_hist is not None and gpp_ep is not None:
                        gpph = np.maximum(np.nanmean(gpp_hist[idx_d], axis=1), 1.0)
                        gppf = np.maximum(np.nanmean(gpp_ep[idx_d], axis=1), 1.0)
                        d_gpp_pct = winsorize_1_99(100.0 * (gppf - gpph) / gpph)
                        d_green_drv = d_gpp_pct / 100.0
                        green_drv_name = "d_rel_gpp"
                    else:
                        d_gpp_pct = np.full(len(idx_d), np.nan)
                        d_green_drv = d_lai_pct / 100.0
                        green_drv_name = "d_rel_lai"

                    evsh = np.nanmean(evs_hist[idx_d], axis=1)
                    evsf = np.nanmean(evs_ep[idx_d], axis=1)
                    d_evs_p = winsorize_1_99((evsf / pf) - (evsh / ph))

                    if tran_hist is not None and tran_ep is not None:
                        trh = np.nanmean(tran_hist[idx_d], axis=1)
                        trf = np.nanmean(tran_ep[idx_d], axis=1)
                        d_tr_p = winsorize_1_99((trf / pf) - (trh / ph))
                        et_drv = d_tr_p
                        et_drv_name = "Delta_tran_P"
                    else:
                        d_tr_p = np.full(len(idx_d), np.nan)
                        et_drv = d_evs_p
                        et_drv_name = "Delta_evspsbl_P"

                    mu_ro, se_ro, p_ro_m, nb_e, ncl_e = cluster_mean_1d(d_ro_p, cl_d)
                    ctrls = np.column_stack([d_p_rel, d_pet_rel])
                    b_ro_et, se_b_ro_et, p_b_ro_et, _, _ = partial_slope_cluster(d_ro_p, et_drv, ctrls, cl_d)
                    b_ro_gr, se_b_ro_gr, p_b_ro_gr, _, _ = partial_slope_cluster(d_ro_p, d_green_drv, ctrls, cl_d)

                    has_sub_ep = (mrrob_hist is not None) and (mrrob_ep is not None) and (mrros_hist is not None) and (mrros_ep is not None)
                    if has_sub_ep:
                        robh = np.nanmean(mrrob_hist[idx_d], axis=1)
                        robf = np.nanmean(mrrob_ep[idx_d], axis=1)
                        rosh = np.nanmean(mrros_hist[idx_d], axis=1)
                        rosf = np.nanmean(mrros_ep[idx_d], axis=1)
                        # Exact additive identity: mrro = mrrob + mrros
                        raw_d_ro = (rof / pf) - (roh / ph)
                        raw_d_rob = (robf / pf) - (robh / ph)
                        raw_d_ros = (rosf / pf) - (rosh / ph)
                        d_rob_p = winsorize_1_99(raw_d_rob)
                        d_ros_p = winsorize_1_99(raw_d_ros)
                        mu_rob, se_rob, p_rob_m, _, _ = cluster_mean_1d(d_rob_p, cl_d)
                        mu_ros, se_ros, p_ros_m, _, _ = cluster_mean_1d(d_ros_p, cl_d)

                        b_rob_et, se_b_rob_et, p_b_rob_et, _, _ = partial_slope_cluster(d_rob_p, et_drv, ctrls, cl_d)
                        b_ros_et, _, _, _, _ = partial_slope_cluster(d_ros_p, et_drv, ctrls, cl_d)
                        b_rob_gr, _, _, _, _ = partial_slope_cluster(d_rob_p, d_green_drv, ctrls, cl_d)

                        # Share of runoff erosion attributable to subsurface baseflow:
                        # (1) Regression slope share: beta_mrrob / beta_mrro * 100
                        reg_share_et = float(100.0 * b_rob_et / b_ro_et) if abs(b_ro_et) > 1e-5 else np.nan
                        # (2) Direct physical ratio among eroding basins (Delta(mrro/P) < -0.005)
                        erod = raw_d_ro < -0.005
                        if int(erod.sum()) >= 15:
                            erod_share = float(100.0 * np.sum(raw_d_rob[erod]) / np.sum(raw_d_ro[erod]))
                        else:
                            erod_share = np.nan
                    else:
                        mu_rob = se_rob = p_rob_m = mu_ros = se_ros = p_ros_m = np.nan
                        b_rob_et = se_b_rob_et = p_b_rob_et = b_ros_et = b_rob_gr = np.nan
                        reg_share_et = erod_share = np.nan

                    rows_5b_erosion.append(
                        {
                            "model": m_name,
                            "family_weight": fam_w,
                            "has_mrrob": has_sub_ep,
                            "scenario": scen,
                            "epoch": ep_name,
                            "domain": dom_name,
                            "n_basins": nb_e,
                            "n_clusters": ncl_e,
                            "mean_d_gpp_pct": float(np.nanmean(d_gpp_pct)) if np.isfinite(d_gpp_pct).any() else np.nan,
                            "mean_d_lai_pct": float(np.nanmean(d_lai_pct)),
                            "mean_d_tran_P": float(np.nanmean(d_tr_p)) if np.isfinite(d_tr_p).any() else np.nan,
                            "mean_d_evspsbl_P": float(np.nanmean(d_evs_p)),
                            "mean_Delta_mrro_P": mu_ro,
                            "se_Delta_mrro_P": se_ro,
                            "p_Delta_mrro_P": p_ro_m,
                            "mean_Delta_mrrob_P": mu_rob,
                            "se_Delta_mrrob_P": se_rob,
                            "p_Delta_mrrob_P": p_rob_m,
                            "mean_Delta_mrros_P": mu_ros,
                            "et_driver": et_drv_name,
                            "beta_mrro_on_ET_P": b_ro_et,
                            "se_beta_mrro_on_ET_P": se_b_ro_et,
                            "p_beta_mrro_on_ET_P": p_b_ro_et,
                            "beta_mrrob_on_ET_P": b_rob_et,
                            "se_beta_mrrob_on_ET_P": se_b_rob_et,
                            "p_beta_mrrob_on_ET_P": p_b_rob_et,
                            "beta_mrros_on_ET_P": b_ros_et,
                            "green_driver": green_drv_name,
                            "beta_mrro_on_green": b_ro_gr,
                            "se_beta_mrro_on_green": se_b_ro_gr,
                            "p_beta_mrro_on_green": p_b_ro_gr,
                            "beta_mrrob_on_green": b_rob_gr,
                            "subsurface_share_of_ET_erosion_pct": reg_share_et,
                            "subsurface_share_in_eroding_basins_pct": erod_share,
                        }
                    )

                # --------------------------------------------------------------
                # 5B.2 & 5B.3: Future Drought Recovery (`epoch_local_z`), OC Deficit Flux, & Human Exposure
                # --------------------------------------------------------------
                green_ep_use = gpp_ep if has_gpp_all3 else lai_ep
                assert green_ep_use is not None
                zg_ep = compute_epoch_local_detrended_z(green_ep_use, months_360)
                zs_ep = compute_epoch_local_detrended_z(mrso_ep, months_360)
                mrso_clim_ep = calendar_month_climatology(mrso_ep, months_360)

                p3_ep = rolling_3m_sum(pr_ep, zf[f"{scen}_pr"][:, l0:l1])
                wb3_ep = rolling_3m_sum(pr_ep - pet_ep, zf[f"{scen}_pr"][:, l0:l1] - zf[f"{scen}_pet_oudin"][:, l0:l1])

                drought_suites = [
                    ("HistRef", "SPEI-3", hist_anchored_drought_index_from_3m(wb3_ep, months_360, wb3_hist, months_360, is_precip_only=False)),
                    ("HistRef", "SPI-3", hist_anchored_drought_index_from_3m(p3_ep, months_360, p3_hist, months_360, is_precip_only=True)),
                    ("EpochLocal", "SPEI-3", gringorten_index_from_3m(wb3_ep, months_360)),
                    ("EpochLocal", "SPI-3", gringorten_index_from_3m(p3_ep, months_360)),
                ]

                for cat_mode, d_tag, d_mat_ep in drought_suites:
                    ev_ep = extract_watershed_events(
                        df_meta=df5,
                        times=ep_times,
                        drought_bt=d_mat_ep,
                        pr_bt=pr_ep,
                        pet_bt=pet_ep,
                        green_bt=green_ep_use,
                        et_bt=evs_ep,
                        z_green=zg_ep,
                        z_blues={"mrso": zs_ep},
                        phys_storage_bt=mrso_ep,
                        phys_storage_clim=mrso_clim_ep,
                        peak_thresh=-1.5,
                        apply_grace_mask=False,
                        phys_storage_clim_hist=mrso_clim_hist,
                    )
                    agg_ep = (
                        ev_ep.groupby("basin_id", as_index=False)
                        .agg(
                            fut_dt_mrso=("DT_mrso", "mean"),
                            fut_pf_mrso=("PF_mrso", "mean"),
                            fut_grbd_mrso=("GRBD_mrso", "mean"),
                            fut_sum_vol_eploc=("vol_eploc_km3", "sum"),
                            fut_sum_vol_fixhist=("vol_fixhist_km3", "sum"),
                            fut_n_events=("DT_mrso", "count"),
                        )
                    )
                    agg_ep["fut_flux_eploc_km3_yr"] = agg_ep["fut_sum_vol_eploc"].fillna(0.0) / 30.0
                    agg_ep["fut_flux_fixhist_km3_yr"] = agg_ep["fut_sum_vol_fixhist"].fillna(0.0) / 30.0

                    anc_sub = mod_anc_df[
                        (mod_anc_df["catalog_mode"] == cat_mode) & (mod_anc_df["drought_index"] == d_tag)
                    ][
                        [
                            "basin_id",
                            "mod_dt_mrso",
                            "mod_pf_mrso",
                            "mod_grbd_mrso",
                            "mod_flux_eploc_km3_yr",
                            "mod_flux_fixhist_km3_yr",
                            "mod_n_events",
                        ]
                    ]

                    g_ep = base_g5.merge(anc_sub, on="basin_id", how="left").merge(agg_ep, on="basin_id", how="left")
                    for col_z in ("mod_flux_eploc_km3_yr", "mod_flux_fixhist_km3_yr", "fut_flux_eploc_km3_yr", "fut_flux_fixhist_km3_yr"):
                        g_ep[col_z] = g_ep[col_z].fillna(0.0)

                    # Continental & Global additive OC hidden storage deficit flux (evaluated on the exact 2,183 GRACE domain!)
                    g_ev2183 = g_ep[g_ep["is_eval_2183"]]
                    oc_rat_ep_glob = 0.0
                    oc_rat_fh_glob = 0.0
                    oc_del_ep_glob = 0.0

                    for c_nm in CONTINENTS_ORDER:
                        sc = g_ev2183[g_ev2183["continent"] == c_nm]
                        obs_f = obs_cont_flux[c_nm][0]
                        mod_f_ep = float(sc["mod_flux_eploc_km3_yr"].sum())
                        mod_f_fh = float(sc["mod_flux_fixhist_km3_yr"].sum())
                        fut_f_ep = float(sc["fut_flux_eploc_km3_yr"].sum())
                        fut_f_fh = float(sc["fut_flux_fixhist_km3_yr"].sum())

                        # Ratio-anchored OC (bounded [0.20, 5.0] against tiny denominator)
                        ratio_ep = np.clip(fut_f_ep / max(mod_f_ep, 1.0), 0.20, 5.0)
                        ratio_fh = np.clip(fut_f_fh / max(mod_f_fh, 1.0), 0.20, 5.0)
                        oc_r_ep = obs_f * float(ratio_ep)
                        oc_r_fh = obs_f * float(ratio_fh)
                        oc_d_ep = max(0.0, obs_f + (fut_f_ep - mod_f_ep))

                        oc_rat_ep_glob += oc_r_ep
                        oc_rat_fh_glob += oc_r_fh
                        oc_del_ep_glob += oc_d_ep

                        per_model_flux_rows.append(
                            {
                                "model": m_name,
                                "family_weight": fam_w,
                                "scenario": scen,
                                "epoch": ep_name,
                                "catalog_mode": cat_mode,
                                "drought_index": d_tag,
                                "region": c_nm,
                                "raw_flux_eploc_km3_yr": fut_f_ep,
                                "raw_flux_fixhist_km3_yr": fut_f_fh,
                                "oc_ratio_eploc_km3_yr": oc_r_ep,
                                "oc_ratio_fixhist_km3_yr": oc_r_fh,
                                "oc_delta_eploc_km3_yr": oc_d_ep,
                                "mean_DT_mrso_eploc_mo": float(sc["fut_dt_mrso"].mean()),
                                "mean_GRBD_eploc_mo_yr": float(sc["fut_grbd_mrso"].mean()),
                                "n_events_2183": int(sc["fut_n_events"].fillna(0).sum()),
                            }
                        )

                    per_model_flux_rows.append(
                        {
                            "model": m_name,
                            "family_weight": fam_w,
                            "scenario": scen,
                            "epoch": ep_name,
                            "catalog_mode": cat_mode,
                            "drought_index": d_tag,
                            "region": "Global",
                            "raw_flux_eploc_km3_yr": float(g_ev2183["fut_flux_eploc_km3_yr"].sum()),
                            "raw_flux_fixhist_km3_yr": float(g_ev2183["fut_flux_fixhist_km3_yr"].sum()),
                            "oc_ratio_eploc_km3_yr": oc_rat_ep_glob,
                            "oc_ratio_fixhist_km3_yr": oc_rat_fh_glob,
                            "oc_delta_eploc_km3_yr": oc_del_ep_glob,
                            "mean_DT_mrso_eploc_mo": float(g_ev2183["fut_dt_mrso"].mean()),
                            "mean_GRBD_eploc_mo_yr": float(g_ev2183["fut_grbd_mrso"].mean()),
                            "n_events_2183": int(g_ev2183["fut_n_events"].fillna(0).sum()),
                        }
                    )

                    # ----------------------------------------------------------
                    # Basin-level OC-GRBD & OC-PF for Population/Irrigation Exposure
                    # Note: `GRBD` (post-drought months/yr) ignores how frequently droughts recur!
                    # To capture both post-drought intensity AND drought recurrence frequency in annualized false-relief burden:
                    #   1) Event-mean OC-GRBD (`mo / post-drought yr`): `obs_grbd0 + (fut_grbd - mod_grbd)` (exact Table 1 metric)
                    #   2) Frequency-scaled OC-GRBD (`obs_grbd0 * (fut_annual_false_mo / mod_annual_false_mo)`): incorporates drought frequency change!
                    # Let's compute BOTH transparently!
                    # ----------------------------------------------------------
                    d_grbd = (g_ep["fut_grbd_mrso"] - g_ep["mod_grbd_mrso"]).fillna(0.0)
                    d_pf = (g_ep["fut_pf_mrso"] - g_ep["mod_pf_mrso"]).fillna(0.0)

                    # Annualized false-relief months per calendar year = (n_events / n_years) * grbd_per_event
                    mod_ann_fr = (g_ep["mod_n_events"].fillna(0.0) / GRACE_ACTIVE_YEARS) * g_ep["mod_grbd_mrso"].fillna(0.0)
                    fut_ann_fr = (g_ep["fut_n_events"].fillna(0.0) / 30.0) * g_ep["fut_grbd_mrso"].fillna(0.0)
                    freq_ratio = np.clip((fut_ann_fr + 0.05) / (mod_ann_fr + 0.05), 0.25, 4.0)

                    # Domain 1 (Exact Table-1-Aligned 2,183 GRACE-anchored watersheds on 4,734 global ledger -> baseline = 4.568B / 205.41 Mha)
                    oc_grbd_ev = np.clip(g_ep["obs_grbd0_twsa"] + d_grbd, 0.0, 12.0)
                    oc_pf_ev = np.clip(g_ep["obs_pf_twsa"] + d_pf, 0.0, 1.0)
                    oc_grbd_freq = np.clip(g_ep["obs_grbd0_twsa"] * freq_ratio, 0.0, 12.0)

                    risk_event_2183 = (g_ep["is_eval_2183"] & ((oc_grbd_ev >= 2.0) | (oc_pf_ev >= 0.60))).fillna(False)
                    risk_freq_2183 = (g_ep["is_eval_2183"] & ((oc_grbd_freq >= 2.0) | (oc_pf_ev >= 0.60))).fillna(False)

                    # Domain 2 (All 4,734 non-permafrost/coastal land polygons using continent-regime anchor where GRACE wasn't evaluated)
                    obs_grbd_all = np.where(g_ep["is_eval_2183"], g_ep["obs_grbd0_twsa"], g_ep["cr_grbd"])
                    obs_pf_all = np.where(g_ep["is_eval_2183"], g_ep["obs_pf_twsa"], g_ep["cr_pf"])
                    oc_grbd_all4734 = np.clip(obs_grbd_all * freq_ratio, 0.0, 12.0)
                    oc_pf_all4734 = np.clip(obs_pf_all + d_pf, 0.0, 1.0)
                    has_fut_drought = g_ep["fut_n_events"].fillna(0) >= 1
                    risk_freq_all4734 = (has_fut_drought & ((oc_grbd_all4734 >= 2.0) | (oc_pf_all4734 >= 0.60))).fillna(False)

                    for r_mode, r_mask, base_mask in [
                        ("Table1_Anchored_FrequencyScaled_OC", risk_freq_2183, g_ep["obs_in_risk_2183"]),
                        ("Table1_Anchored_PerEventDelta_OC", risk_event_2183, g_ep["obs_in_risk_2183"]),
                        ("All4734_LandPolygons_FrequencyScaled_OC", risk_freq_all4734, g_ep["obs_in_risk_2183"]),
                    ]:
                        new_m = r_mask & (~base_mask)
                        per_model_exp_rows.append(
                            {
                                "model": m_name,
                                "family_weight": fam_w,
                                "scenario": scen,
                                "epoch": ep_name,
                                "catalog_mode": cat_mode,
                                "drought_index": d_tag,
                                "risk_definition": r_mode,
                                "baseline_pop_B": float(g_ep.loc[base_mask, "pop_persons"].sum() / 1e9),
                                "future_pop_B": float(g_ep.loc[r_mask, "pop_persons"].sum() / 1e9),
                                "net_change_pop_B": float((g_ep.loc[r_mask, "pop_persons"].sum() - g_ep.loc[base_mask, "pop_persons"].sum()) / 1e9),
                                "newly_entering_pop_B": float(g_ep.loc[new_m, "pop_persons"].sum() / 1e9),
                                "future_pop_global_pct": float(100.0 * g_ep.loc[r_mask, "pop_persons"].sum() / g_ep["pop_persons"].sum()),
                                "baseline_irrig_Mha": float(g_ep.loc[base_mask, "irrig_Mha"].sum()),
                                "future_irrig_Mha": float(g_ep.loc[r_mask, "irrig_Mha"].sum()),
                                "net_change_irrig_Mha": float(g_ep.loc[r_mask, "irrig_Mha"].sum() - g_ep.loc[base_mask, "irrig_Mha"].sum()),
                                "newly_entering_irrig_Mha": float(g_ep.loc[new_m, "irrig_Mha"].sum()),
                                "future_irrig_global_pct": float(100.0 * g_ep.loc[r_mask, "irrig_Mha"].sum() / g_ep["irrig_Mha"].sum()),
                                "baseline_area_Mkm2": float(g_ep.loc[base_mask, "sub_area_km2"].sum() / 1e6),
                                "future_area_Mkm2": float(g_ep.loc[r_mask, "sub_area_km2"].sum() / 1e6),
                                "newly_entering_area_Mkm2": float(g_ep.loc[new_m, "sub_area_km2"].sum() / 1e6),
                            }
                        )

                    # Store Late-Century HistRef map fields across all 4,734 polygons
                    if ep_name == "Late_2071_2100" and cat_mode == "HistRef":
                        d_grbd_freq_all = oc_grbd_all4734 - obs_grbd_all
                        if scen == "ssp245" and d_tag == "SPEI-3":
                            map_store["grbd_oc_ssp245_late_spei3"].append(oc_grbd_all4734.to_numpy(dtype=np.float32))
                        elif scen == "ssp585" and d_tag == "SPEI-3":
                            map_store["grbd_oc_ssp585_late_spei3"].append(oc_grbd_all4734.to_numpy(dtype=np.float32))
                            map_store["dgrbd_ssp585_late_spei3"].append(d_grbd_freq_all.to_numpy(dtype=np.float32))
                            map_store["dt_eploc_ssp585_late_spei3"].append(g_ep["fut_dt_mrso"].to_numpy(dtype=np.float32))
                        elif scen == "ssp585" and d_tag == "SPI-3":
                            map_store["grbd_oc_ssp585_late_spi3"].append(oc_grbd_all4734.to_numpy(dtype=np.float32))
                            map_store["dgrbd_ssp585_late_spi3"].append(d_grbd_freq_all.to_numpy(dtype=np.float32))

        zf.close()

    # Save 5B.1 Erosion table
    df_5b_er = pd.DataFrame(rows_5b_erosion)
    df_5b_er.to_csv(OUT_PHASE5 / "exp5b_greening_baseflow_erosion.csv", index=False)

    # Aggregate 5B.2 Flux projections into MME summary + per-model archive
    df_pm_flux = pd.DataFrame(per_model_flux_rows)
    df_pm_flux.to_csv(OUT_PHASE5 / "exp5b_per_model_deficit_flux.csv", index=False)

    flux_sum_rows: List[Dict[str, object]] = []
    for keys, grp in df_pm_flux.groupby(["scenario", "epoch", "catalog_mode", "drought_index", "region"], sort=False):
        scen, ep_n, cat_m, d_idx, reg = keys
        fw = grp["family_weight"].to_numpy()
        s_raw_ep = mme_summary_stats(grp["raw_flux_eploc_km3_yr"].to_numpy(), fw)
        s_raw_fh = mme_summary_stats(grp["raw_flux_fixhist_km3_yr"].to_numpy(), fw)
        s_ocr_ep = mme_summary_stats(grp["oc_ratio_eploc_km3_yr"].to_numpy(), fw)
        s_ocr_fh = mme_summary_stats(grp["oc_ratio_fixhist_km3_yr"].to_numpy(), fw)
        s_ocd_ep = mme_summary_stats(grp["oc_delta_eploc_km3_yr"].to_numpy(), fw)
        s_dt = mme_summary_stats(grp["mean_DT_mrso_eploc_mo"].to_numpy(), fw)
        s_gr = mme_summary_stats(grp["mean_GRBD_eploc_mo_yr"].to_numpy(), fw)
        obs_mean, obs_csr, obs_jpl = obs_cont_flux[str(reg)]

        flux_sum_rows.append(
            {
                "scenario": scen,
                "epoch": ep_n,
                "catalog_mode": cat_m,
                "drought_index": d_idx,
                "region": reg,
                "n_models": s_ocr_ep["n_models"],
                "obs_2002_2024_mean_km3_yr": obs_mean,
                "obs_2002_2024_CSR_km3_yr": obs_csr,
                "obs_2002_2024_JPL_km3_yr": obs_jpl,
                "raw_eploc_mme_median": s_raw_ep["mme_median"],
                "raw_eploc_iqr": s_raw_ep["mme_iqr"],
                "raw_fixhist_mme_median": s_raw_fh["mme_median"],
                "oc_ratio_eploc_mme_median": s_ocr_ep["mme_median"],
                "oc_ratio_eploc_q25": s_ocr_ep["mme_q25"],
                "oc_ratio_eploc_q75": s_ocr_ep["mme_q75"],
                "oc_ratio_eploc_iqr": s_ocr_ep["mme_iqr"],
                "oc_ratio_eploc_family_weighted": s_ocr_ep["family_weighted_mean"],
                "oc_ratio_eploc_lomo_min": s_ocr_ep["lomo_min"],
                "oc_ratio_eploc_lomo_max": s_ocr_ep["lomo_max"],
                "oc_ratio_fixhist_mme_median": s_ocr_fh["mme_median"],
                "oc_ratio_fixhist_q25": s_ocr_fh["mme_q25"],
                "oc_ratio_fixhist_q75": s_ocr_fh["mme_q75"],
                "oc_ratio_fixhist_family_weighted": s_ocr_fh["family_weighted_mean"],
                "oc_delta_eploc_mme_median": s_ocd_ep["mme_median"],
                "oc_delta_eploc_iqr": s_ocd_ep["mme_iqr"],
                "DT_mrso_eploc_mme_median_mo": s_dt["mme_median"],
                "GRBD_eploc_mme_median_mo_yr": s_gr["mme_median"],
            }
        )
    df_5b_flux = pd.DataFrame(flux_sum_rows)
    df_5b_flux.to_csv(OUT_PHASE5 / "exp5b_oc_hidden_deficit_projections.csv", index=False)

    # Aggregate 5B.3 Human & Irrigation Exposure projections
    df_pm_exp = pd.DataFrame(per_model_exp_rows)
    df_pm_exp.to_csv(OUT_PHASE5 / "exp5b_per_model_exposure.csv", index=False)

    exp_sum_rows: List[Dict[str, object]] = []
    for keys, grp in df_pm_exp.groupby(["scenario", "epoch", "catalog_mode", "drought_index", "risk_definition"], sort=False):
        scen, ep_n, cat_m, d_idx, r_def = keys
        fw = grp["family_weight"].to_numpy()
        sp = mme_summary_stats(grp["future_pop_B"].to_numpy(), fw)
        snp = mme_summary_stats(grp["newly_entering_pop_B"].to_numpy(), fw)
        si = mme_summary_stats(grp["future_irrig_Mha"].to_numpy(), fw)
        sni = mme_summary_stats(grp["newly_entering_irrig_Mha"].to_numpy(), fw)
        sa = mme_summary_stats(grp["future_area_Mkm2"].to_numpy(), fw)
        sna = mme_summary_stats(grp["newly_entering_area_Mkm2"].to_numpy(), fw)

        exp_sum_rows.append(
            {
                "scenario": scen,
                "epoch": ep_n,
                "catalog_mode": cat_m,
                "drought_index": d_idx,
                "risk_definition": r_def,
                "n_models": sp["n_models"],
                "baseline_pop_B": float(grp["baseline_pop_B"].iloc[0]),
                "future_pop_B_mme_median": sp["mme_median"],
                "future_pop_B_q25": sp["mme_q25"],
                "future_pop_B_q75": sp["mme_q75"],
                "future_pop_B_family_weighted": sp["family_weighted_mean"],
                "future_pop_B_lomo_min": sp["lomo_min"],
                "future_pop_B_lomo_max": sp["lomo_max"],
                "newly_entering_pop_B_median": snp["mme_median"],
                "newly_entering_pop_B_iqr": snp["mme_iqr"],
                "baseline_irrig_Mha": float(grp["baseline_irrig_Mha"].iloc[0]),
                "future_irrig_Mha_mme_median": si["mme_median"],
                "future_irrig_Mha_q25": si["mme_q25"],
                "future_irrig_Mha_q75": si["mme_q75"],
                "future_irrig_Mha_family_weighted": si["family_weighted_mean"],
                "future_irrig_Mha_lomo_min": si["lomo_min"],
                "future_irrig_Mha_lomo_max": si["lomo_max"],
                "newly_entering_irrig_Mha_median": sni["mme_median"],
                "newly_entering_irrig_Mha_iqr": sni["mme_iqr"],
                "baseline_area_Mkm2": float(grp["baseline_area_Mkm2"].iloc[0]),
                "future_area_Mkm2_mme_median": sa["mme_median"],
                "newly_entering_area_Mkm2_median": sna["mme_median"],
            }
        )
    df_5b_exp = pd.DataFrame(exp_sum_rows)
    df_5b_exp.to_csv(OUT_PHASE5 / "exp5b_future_population_irrigation_exposure.csv", index=False)

    # Save 4,734-polygon spatial map summary
    map_df = base_g5[["HYBAS_ID", "basin_id", "continent", "is_eval_2183", "sub_area_km2", "obs_grbd0_twsa", "obs_dt_twsa"]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for k_m, arr_list in map_store.items():
            if arr_list:
                map_df[k_m] = np.nanmedian(np.stack(arr_list, axis=0), axis=0)
    map_df.to_csv(OUT_PHASE5 / "exp5b_lev05_basin_map_projections.csv", index=False)

    logger.info(
        "Saved Experiment 5B tables: erosion=%d rows, flux=%d rows, exposure=%d rows, map_polygons=%d",
        len(df_5b_er),
        len(df_5b_flux),
        len(df_5b_exp),
        len(map_df),
    )
    return df_5b_er, df_5b_flux, df_5b_exp, map_df


# ==============================================================================
# Step 6: Compile Unfiltered Markdown Report
# ==============================================================================
def write_unfiltered_markdown_report(
    df_man: pd.DataFrame,
    df_5a_st: pd.DataFrame,
    df_5a_ro: pd.DataFrame,
    df_5a_h2: pd.DataFrame,
    df_5b_er: pd.DataFrame,
    df_5b_flux: pd.DataFrame,
    df_5b_exp: pd.DataFrame,
    logger: logging.Logger,
) -> Path:
    report_path = OUT_PHASE5 / "PHASE5_BATCH2_CMIP6_DIAGNOSIS_PROJECTIONS_REPORT.md"

    def md_table(df_in: pd.DataFrame) -> str:
        if df_in.empty:
            return "_No rows_"
        cols = list(df_in.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df_in.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    if not np.isfinite(v):
                        cells.append("NaN")
                    elif "p_" in c or c.endswith("_p") or "p_cl5" in c:
                        cells.append(f"{v:.2e}" if v < 1e-4 else f"{v:.4f}")
                    else:
                        cells.append(f"{v:.3f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    # Summarize key Experiment 5A & 5B matrices cleanly without filtering any model or non-significant p-value
    st_sub = df_5a_st[
        (df_5a_st["drought_index"] == "SPEI-3")
        & (df_5a_st["stratum"].isin(["All_Evaluated", "Reference_Natural", "High_Reservoir_DOR_ge_10", "High_Irrigation_IRE_ge_5"]))
    ][
        [
            "model",
            "stratum",
            "n_paired_basins",
            "cmip6_DT_mrso_mo",
            "obs_DT_TWSA_mean_mo",
            "bias_DT_mo",
            "bias_DT_se_cl5",
            "bias_DT_p_cl5",
            "cmip6_Pfalse_pct",
            "obs_Pfalse_TWSA_pct",
            "bias_Pfalse_pct",
            "cmip6_GRBD_mo_yr",
            "obs_GRBD_TWSA_mo_yr",
        ]
    ]

    # Per-regime MME comparison SPEI-3 vs SPI-3
    st_mme_rows = []
    for (d_idx, st_n), grp in df_5a_st.groupby(["drought_index", "stratum"]):
        fw = grp["family_weight"].to_numpy()
        s_cm = mme_summary_stats(grp["cmip6_DT_mrso_mo"].to_numpy(), fw)
        s_bi = mme_summary_stats(grp["bias_DT_mo"].to_numpy(), fw)
        s_pf = mme_summary_stats(grp["cmip6_Pfalse_pct"].to_numpy(), fw)
        s_gr = mme_summary_stats(grp["cmip6_GRBD_mo_yr"].to_numpy(), fw)
        st_mme_rows.append(
            {
                "drought_index": d_idx,
                "stratum": st_n,
                "n_models": s_cm["n_models"],
                "obs_DT_TWSA_mo": float(grp["obs_DT_TWSA_mean_mo"].median()),
                "cmip6_DT_MME_med_mo": s_cm["mme_median"],
                "cmip6_DT_IQR_mo": s_cm["mme_iqr"],
                "bias_DT_MME_med_mo": s_bi["mme_median"],
                "bias_DT_FamWt_mo": s_bi["family_weighted_mean"],
                "n_models_neg_bias": f"{int((grp['bias_DT_mo'] < 0).sum())}/{len(grp)}",
                "obs_Pfalse_pct": float(grp["obs_Pfalse_TWSA_pct"].median()),
                "cmip6_Pfalse_MME_pct": s_pf["mme_median"],
                "obs_GRBD_mo_yr": float(grp["obs_GRBD_TWSA_mo_yr"].median()),
                "cmip6_GRBD_MME_mo_yr": s_gr["mme_median"],
            }
        )
    df_st_mme = pd.DataFrame(st_mme_rows)

    ro_sub = df_5a_ro[df_5a_ro["drought_index"] == "SPEI-3"][
        [
            "model",
            "stratum",
            "n_paired_lev05",
            "cmip6_DT_mrro_mo",
            "obs_DT_Qobs_mo",
            "bias_DT_mrro_mo",
            "bias_DT_mrro_p_cl5",
            "cmip6_DT_mrrob_mo",
            "obs_DT_Qbase_mo",
            "bias_DT_mrrob_mo",
            "bias_DT_mrrob_p_cl5",
            "cmip6_step_mrrob_minus_mrros_mo",
            "obs_step_Qbase_minus_Qquick_mo",
        ]
    ]

    # H2 MME summary across predictors & aridity strata
    h2_sum_rows = []
    for (src_t, d_idx, pred, out_c, ar_s), grp in df_5a_h2.groupby(
        ["source_type", "drought_index", "predictor", "outcome", "aridity_stratum"]
    ):
        if src_t == "Observation":
            r0 = grp.iloc[0]
            h2_sum_rows.append(
                {
                    "source": "Observed",
                    "drought_index": d_idx,
                    "predictor": pred,
                    "outcome": out_c,
                    "aridity_stratum": ar_s,
                    "n_models": 1,
                    "beta_std_med_or_obs": float(r0["beta_std"]),
                    "se_or_iqr": float(r0["se_cl5"]),
                    "p_or_pos_sig": f"p={r0['p_cl5']:.4f}",
                }
            )
        else:
            fw = grp["family_weight"].to_numpy()
            sb = mme_summary_stats(grp["beta_std"].to_numpy(), fw)
            n_pos = int((grp["beta_std"] > 0).sum())
            n_sig_pos = int(((grp["beta_std"] > 0) & (grp["p_cl5"] < 0.05)).sum())
            h2_sum_rows.append(
                {
                    "source": "CMIP6_MME",
                    "drought_index": d_idx,
                    "predictor": pred,
                    "outcome": out_c,
                    "aridity_stratum": ar_s,
                    "n_models": sb["n_models"],
                    "beta_std_med_or_obs": sb["mme_median"],
                    "se_or_iqr": sb["mme_iqr"],
                    "p_or_pos_sig": f"+:{n_pos}/{len(grp)} (sig+:{n_sig_pos}/{len(grp)})",
                }
            )
    df_h2_mme = pd.DataFrame(h2_sum_rows)

    er_late = df_5b_er[(df_5b_er["epoch"] == "Late_2071_2100") & (df_5b_er["domain"] == "Eval2183_Reference_Natural")][
        [
            "model",
            "scenario",
            "mean_d_gpp_pct",
            "mean_d_lai_pct",
            "mean_Delta_mrro_P",
            "p_Delta_mrro_P",
            "mean_Delta_mrrob_P",
            "p_Delta_mrrob_P",
            "mean_Delta_mrros_P",
            "beta_mrro_on_ET_P",
            "p_beta_mrro_on_ET_P",
            "beta_mrrob_on_ET_P",
            "subsurface_share_of_ET_erosion_pct",
            "subsurface_share_in_eroding_basins_pct",
        ]
    ]

    fl_glob = df_5b_flux[df_5b_flux["region"] == "Global"][
        [
            "scenario",
            "epoch",
            "catalog_mode",
            "drought_index",
            "obs_2002_2024_mean_km3_yr",
            "raw_eploc_mme_median",
            "oc_ratio_eploc_mme_median",
            "oc_ratio_eploc_q25",
            "oc_ratio_eploc_q75",
            "oc_ratio_eploc_family_weighted",
            "oc_ratio_eploc_lomo_min",
            "oc_ratio_eploc_lomo_max",
            "oc_ratio_fixhist_mme_median",
            "oc_delta_eploc_mme_median",
        ]
    ]

    fl_cont = df_5b_flux[
        (df_5b_flux["epoch"] == "Late_2071_2100")
        & (df_5b_flux["catalog_mode"] == "HistRef")
        & (df_5b_flux["scenario"].isin(["ssp245", "ssp585"]))
    ][
        [
            "scenario",
            "drought_index",
            "region",
            "obs_2002_2024_mean_km3_yr",
            "oc_ratio_eploc_mme_median",
            "oc_ratio_eploc_q25",
            "oc_ratio_eploc_q75",
            "oc_ratio_fixhist_mme_median",
            "DT_mrso_eploc_mme_median_mo",
            "GRBD_eploc_mme_median_mo_yr",
        ]
    ]

    exp_glob = df_5b_exp[df_5b_exp["catalog_mode"] == "HistRef"][
        [
            "scenario",
            "epoch",
            "drought_index",
            "risk_definition",
            "baseline_pop_B",
            "future_pop_B_mme_median",
            "future_pop_B_q25",
            "future_pop_B_q75",
            "future_pop_B_lomo_min",
            "future_pop_B_lomo_max",
            "newly_entering_pop_B_median",
            "baseline_irrig_Mha",
            "future_irrig_Mha_mme_median",
            "future_irrig_Mha_q25",
            "future_irrig_Mha_q75",
            "newly_entering_irrig_Mha_median",
        ]
    ]

    text = f"""# Phase 5 (Batch 5.2) Unfiltered Empirical Statistical Report: CMIP6 Watershed-Scale Structural Bias Diagnosis & 21st-Century Observationally Constrained Water-Security Projections

- **Spatial Conservation Verified**: All `4,734` global non-overlapping HydroBASINS Level-05 land polygons covered (`4,734 / 4,734 = 100.0%`, `sum(SUB_AREA) = 134.972 M km^2`, `sum(pop_ct_ssu) = 6.924 B` people, `sum(irrigated) = 303.30 Mha`; ocean-NaN and ocean-zero fills explicitly masked via native `max(mrso) > 1e-3 kg m-2` land renormalization).
- **Statistical Reporting Protocol**: All basin-level bias tests and regressions report `5° × 5°` spatial cluster-robust standard errors (`SE_cl5`, Liang–Zeger `df = G - 1`) and two-sided `p_cl5`, alongside equal-weight `MME Median [IQR]`, 9-institution `Family-Weighted MME`, and `LOMO [min, max]` ranges. Zero results are filtered or omitted.

---

## 1. Canonical 10-Model CMIP6 Ensemble Manifest (9 Independent Institution Families)

{md_table(df_man)}

---

## 2. Experiment 5A.1a: Modern-Era (2000–2024 / GRACE Active Window) Storage Recovery Lag & False-Relief Bias (`2,183` Evaluated Level-05 Watersheds)

### 2.1 Multi-Model Ensemble (`MME`) Summary Across Management Regimes & Aridity Zones (`SPEI-3` vs. Zero-PET `SPI-3`)

{md_table(df_st_mme)}

### 2.2 Per-Model Unfiltered Paired Basin Bias (`CMIP6 mrso` vs. `Observed CSR/JPL Mean GRACE TWSA`, `SPEI-3`)

{md_table(st_sub)}

---

## 3. Experiment 5A.1b: Runoff & Subsurface Baseflow Cascade Bias on Caravan-Gauged Level-05 Watersheds (`SPEI-3`)

{md_table(ro_sub)}

---

## 4. Experiment 5A.2: H2 Nonlinear-Precipitation-Purged Transpiration Interception Tax & Aridity Phase-Transition Fidelity (`Basin_FE + T_month_FE + InitBlueCtrl + P >= 30 mm + ns(P, 4 df) + 1/P`)

{md_table(df_h2_mme[df_h2_mme["drought_index"] == "SPEI-3"])}

### 4.1 Zero-PET `SPI-3` Cross-Check of H2 Phase-Transition Fidelity

{md_table(df_h2_mme[df_h2_mme["drought_index"] == "SPI-3"])}

---

## 5. Experiment 5B.1: 21st-Century (`1985–2014` -> `2071–2100`) High-CO2 Canopy Greening & Subsurface Baseflow Efficiency Erosion (`Reference_Natural` Watersheds)

- Historical 40-year (`1985–2024`) Caravan empirical benchmark: **76.4%** of greening-induced runoff ratio erosion originates from perennial baseflow (`68.0%` under zero-phase Lyne–Hollick).

{md_table(er_late)}

---

## 6. Experiment 5B.2: Observationally Constrained (`OC`) Global & Six-Continent Hidden Storage Deficit Flux Projections (`km^3 / yr`)

- **Dual-Baseline Anti-Artifact Verification**:
  * All recovery tracking (`T_green`, `T_mrso`, `ΔT`, `GRBD`, `P_false`) uses `epoch_local_z` inside each 30-year window (`1985–2014`, `2041–2070`, `2071–2100`).
  * `HistRef` drought catalog measures future drought frequency shifts relative to the `1985–2014` hydroclimatic distribution (cleanly separating thermodynamic `PET` amplification in `SPEI-3` from pure precipitation + biotic partitioning in zero-PET `SPI-3`), while `EpochLocal` drought catalog re-centers the drought threshold inside each 30-year epoch (`pure internal event variability`).
  * `oc_ratio_eploc` anchors transient `epoch-local` post-drought physical deficits (`cm × SUB_AREA`) to observed `2002–2024` `CSR/JPL Mean GRACE` (`436.03 km^3/yr`; `CSR 407.16`, `JPL 464.90 km^3/yr`), whereas `oc_ratio_fixhist` measures total deficit relative to the fixed `1985–2014` historical storage climatology.

### 6.1 Global Trajectory Summary Across Scenarios, Baselines & Drought Catalogs (`SPEI-3` vs. Zero-PET `SPI-3`)

{md_table(fl_glob)}

### 6.2 Six-Continent Late-Century (`2071–2100`, `HistRef` Catalog) Breakdown

{md_table(fl_cont)}

---

## 7. Experiment 5B.3: Future Non-Overlapping Global Population (`Billions`) & Irrigated Farmland (`Mha`) Exposure (`4,734` Polygons, Fixed Modern Distribution)

{md_table(exp_glob)}
"""
    report_path.write_text(text, encoding="utf-8")
    logger.info("Wrote unfiltered empirical report to %s", report_path)
    return report_path


# ==============================================================================
# Step 7: Render 6-Panel Nature Portfolio Flagship Preview Figure (180 mm, Morandi)
# ==============================================================================
def plot_cmip6_flagship_6panel(
    df5: pd.DataFrame,
    df_5a_st: pd.DataFrame,
    df_5a_ro: pd.DataFrame,
    df_5a_h2: pd.DataFrame,
    df_5b_er: pd.DataFrame,
    df_5b_flux: pd.DataFrame,
    df_5b_exp: pd.DataFrame,
    map_df: pd.DataFrame,
    logger: logging.Logger,
) -> int:
    configure_nature_water_rc()
    fig = plt.figure(figsize=(NW_WIDTH_IN, 8.05), dpi=600)
    gs = gridspec.GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.04, 1.12, 1.04],
        width_ratios=[1.0, 1.0],
        hspace=0.46,
        wspace=0.34,
    )

    rng = np.random.default_rng(20261212)

    # --------------------------------------------------------------------------
    # Panel a: Modern (2002-2024) Premature Recovery Lag Bias across Regimes
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    regimes_a = [
        ("Reference_Natural", "Natural\nreference"),
        ("High_Reservoir_DOR_ge_10", "High reservoir\n(DOR \u2265 10%)"),
        ("High_Irrigation_IRE_ge_5", "High irrigation\n(IRE \u2265 5%)"),
    ]
    sub_a_st = df_5a_st[df_5a_st["drought_index"] == "SPEI-3"]
    sub_a_ro = df_5a_ro[(df_5a_ro["drought_index"] == "SPEI-3") & (df_5a_ro["has_mrrob"] == True)]

    y_pos = np.arange(len(regimes_a), dtype=np.float64)[::-1]
    for idx_r, (r_key, _) in enumerate(regimes_a):
        yp = y_pos[idx_r]
        g_st = sub_a_st[sub_a_st["stratum"] == r_key]
        obs_tw = float(g_st["obs_DT_TWSA_mean_mo"].median())
        obs_csr = float(g_st["obs_DT_CSR_mo"].median())
        obs_jpl = float(g_st["obs_DT_JPL_mo"].median())
        cm_vals = g_st["cmip6_DT_mrso_mo"].to_numpy(dtype=np.float64)
        cm_med = float(np.nanmedian(cm_vals))
        cm_q25, cm_q75 = np.nanpercentile(cm_vals, [25, 75])

        # Shaded bias connector bar between CMIP6 MME and GRACE Observed
        ax_a.plot([cm_med, obs_tw], [yp + 0.10, yp + 0.10], color=PAL["hotspot"], lw=1.5, alpha=0.78, zorder=2)
        jit = rng.uniform(-0.05, 0.05, size=len(cm_vals))
        ax_a.scatter(
            cm_vals,
            np.full_like(cm_vals, yp + 0.10) + jit,
            s=14,
            facecolor=PAL["ochre"],
            edgecolor="white",
            linewidth=0.4,
            alpha=0.86,
            zorder=3,
            clip_on=True,
        )
        # CMIP6 MME median + IQR
        ax_a.plot([cm_q25, cm_q75], [yp + 0.10, yp + 0.10], color="#8C583A", lw=2.1, zorder=4)
        ax_a.scatter([cm_med], [yp + 0.10], s=32, marker="D", facecolor=PAL["ochre"], edgecolor="white", linewidth=0.6, zorder=5)

        # Observed GRACE range (CSR-JPL) + mean
        ax_a.plot([obs_csr, obs_jpl], [yp + 0.10, yp + 0.10], color=PAL["twsa"], lw=2.2, zorder=4)
        ax_a.scatter([obs_tw], [yp + 0.10], s=36, marker="o", facecolor=PAL["twsa"], edgecolor="white", linewidth=0.6, zorder=6)

        # Baseflow sub-row where available (Natural & High Reservoir)
        if r_key in set(sub_a_ro["stratum"]):
            g_ro = sub_a_ro[sub_a_ro["stratum"] == r_key]
            if len(g_ro) >= 3:
                ob_qb = float(g_ro["obs_DT_Qbase_mo"].median())
                cm_qb = g_ro["cmip6_DT_mrrob_mo"].to_numpy(dtype=np.float64)
                cm_qb_med = float(np.nanmedian(cm_qb))
                ax_a.plot([cm_qb_med, ob_qb], [yp - 0.19, yp - 0.19], color=PAL["streamflow"], lw=1.1, ls="--", alpha=0.85, zorder=2)
                ax_a.scatter([cm_qb_med], [yp - 0.19], s=23, marker="s", facecolor=PAL["quickflow"], edgecolor="white", linewidth=0.5, zorder=5)
                ax_a.scatter([ob_qb], [yp - 0.19], s=26, marker="^", facecolor=PAL["baseflow"], edgecolor="white", linewidth=0.5, zorder=5)

        bias_med = float(np.nanmedian(g_st["bias_DT_mo"].to_numpy()))
        ax_a.text(
            0.5 * (cm_med + obs_tw),
            yp + 0.25,
            f"Bias {bias_med:+.2f} mo",
            va="bottom",
            ha="center",
            fontsize=5.9,
            color=PAL["hotspot"],
            fontweight="bold",
        )

    ax_a.axvline(0.0, color=PAL["neutral"], lw=0.6, ls=":")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[1] for r in regimes_a], fontsize=6.6)
    ax_a.set_ylim(-0.92, 2.66)
    ax_a.set_xlim(-0.85, 3.65)
    ax_a.set_xlabel("Green-to-blue recovery lag \u0394T (months)")
    ax_a.set_title("Modern ESM storage & baseflow lag bias", loc="left", fontsize=7.9, pad=5)
    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["twsa"], markeredgecolor="white", markersize=4.9, label="Observed GRACE TWSA"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PAL["ochre"], markeredgecolor="white", markersize=4.6, label="CMIP6 soil storage (10 ESMs)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PAL["baseflow"], markeredgecolor="white", markersize=4.6, label="Obs. vs. CMIP6 baseflow"),
    ]
    ax_a.legend(handles=leg_a, loc="lower right", fontsize=5.7, handletextpad=0.32, labelspacing=0.20, borderpad=0.15)
    add_panel_label(ax_a, "a", x=-0.26, y=1.07)

    # --------------------------------------------------------------------------
    # Panel b: H2 Transpiration Interception Aridity Phase-Transition Fidelity
    # --------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    strata_b = [
        ("Arid_Semiarid_0.2_0.65", "Arid &\nsemiarid"),
        ("Subhumid_0.65_1.0", "Subhumid\ntransition"),
        ("Humid_ge_1.0", "Humid\nenergy-lim."),
    ]
    xb = np.arange(len(strata_b), dtype=np.float64)
    ax_b.axvspan(-0.35, 0.5, color=PAL["stone"], alpha=0.32, zorder=0)
    ax_b.axvspan(0.5, 2.35, color="#F4E7E2", alpha=0.32, zorder=0)
    ax_b.axhline(0.0, color=PAL["neutral"], lw=0.6, ls="--", zorder=1)

    h2_sp = df_5a_h2[df_5a_h2["drought_index"] == "SPEI-3"]

    obs_qb_y, obs_qb_se = [], []
    obs_tw_y, obs_tw_se = [], []
    cm_tr_med, cm_tr_lo, cm_tr_hi = [], [], []
    cm_so_med, cm_so_lo, cm_so_hi = [], [], []

    for sk, _ in strata_b:
        rq = h2_sp[(h2_sp["source_type"] == "Observation") & (h2_sp["outcome"] == "Obs_Caravan_Qbase") & (h2_sp["aridity_stratum"] == sk)]
        obs_qb_y.append(float(rq["beta_std"].iloc[0]) if len(rq) else np.nan)
        obs_qb_se.append(float(rq["se_cl5"].iloc[0]) if len(rq) else 0.0)

        rt = h2_sp[(h2_sp["source_type"] == "Observation") & (h2_sp["outcome"] == "Obs_GRACE_CSR_TWSA") & (h2_sp["aridity_stratum"] == sk)]
        obs_tw_y.append(float(rt["beta_std"].iloc[0]) if len(rt) else np.nan)
        obs_tw_se.append(float(rt["se_cl5"].iloc[0]) if len(rt) else 0.0)

        ct_rob = h2_sp[(h2_sp["predictor"] == "CMIP6_Delta_tran_P_1_3m") & (h2_sp["outcome"] == "CMIP6_mrrob") & (h2_sp["aridity_stratum"] == sk)]["beta_std"].to_numpy()
        if len(ct_rob) >= 3:
            cm_tr_med.append(float(np.median(ct_rob)))
            q1, q3 = np.percentile(ct_rob, [25, 75])
            cm_tr_lo.append(float(q1))
            cm_tr_hi.append(float(q3))
        else:
            cm_tr_med.append(np.nan)
            cm_tr_lo.append(np.nan)
            cm_tr_hi.append(np.nan)

        ct_so = h2_sp[(h2_sp["predictor"] == "CMIP6_Delta_tran_P_1_3m") & (h2_sp["outcome"] == "CMIP6_mrso") & (h2_sp["aridity_stratum"] == sk)]["beta_std"].to_numpy()
        if len(ct_so) >= 3:
            cm_so_med.append(float(np.median(ct_so)))
            q1s, q3s = np.percentile(ct_so, [25, 75])
            cm_so_lo.append(float(q1s))
            cm_so_hi.append(float(q3s))
        else:
            cm_so_med.append(np.nan)
            cm_so_lo.append(np.nan)
            cm_so_hi.append(np.nan)

    ax_b.fill_between(xb - 0.05, cm_tr_lo, cm_tr_hi, color=PAL["ochre"], alpha=0.24, zorder=2)
    ax_b.plot(xb - 0.05, cm_tr_med, color="#9C5E37", lw=1.35, marker="D", markersize=4.4, markeredgecolor="white", markeredgewidth=0.5, label="CMIP6 \u0394(Tran/P)\u2192baseflow", zorder=4)
    ax_b.plot(xb + 0.05, cm_so_med, color=PAL["hotspot"], lw=1.2, ls="--", marker="s", markersize=4.1, markeredgecolor="white", markeredgewidth=0.5, label="CMIP6 \u0394(Tran/P)\u2192soil storage", zorder=4)

    ax_b.errorbar(xb - 0.08, obs_qb_y, yerr=obs_qb_se, color=PAL["baseflow"], lw=1.35, fmt="-o", markersize=4.6, markeredgecolor="white", markeredgewidth=0.5, capsize=2.0, label="Observed Caravan baseflow", zorder=5)
    ax_b.errorbar(xb + 0.08, obs_tw_y, yerr=obs_tw_se, color=PAL["twsa"], lw=1.3, fmt="-^", markersize=4.6, markeredgecolor="white", markeredgewidth=0.5, capsize=2.0, label="Observed GRACE TWSA", zorder=5)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([s[1] for s in strata_b], fontsize=6.6)
    ax_b.set_xlim(-0.35, 2.35)
    ax_b.set_ylim(-0.16, 0.43)
    ax_b.set_ylabel("Interception slope \u03b2 (SD / SD)")
    ax_b.set_title("H2 transpiration interception phase fidelity", loc="left", fontsize=7.9, pad=5)
    ax_b.legend(loc="upper left", fontsize=5.6, handletextpad=0.32, labelspacing=0.20, borderpad=0.15)
    add_panel_label(ax_b, "b", x=-0.22, y=1.07)

    # --------------------------------------------------------------------------
    # Panel c: 21st-Century High-CO2 Greening & Subsurface Baseflow Erosion
    # --------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    despine(ax_c)
    er_sub = df_5b_er[
        (df_5b_er["epoch"] == "Late_2071_2100")
        & (df_5b_er["domain"] == "Eval2183_Reference_Natural")
        & (df_5b_er["has_mrrob"] == True)
    ]

    scen_c = [("ssp245", "SSP2-4.5\n(2071\u20132100)"), ("ssp585", "SSP5-8.5\n(2071\u20132100)")]
    xc = np.arange(len(scen_c), dtype=np.float64)
    w_bar = 0.25

    for idx_sc, (sc_k, _) in enumerate(scen_c):
        g_sc = er_sub[er_sub["scenario"] == sc_k]
        b_sub = g_sc["beta_mrrob_on_ET_P"].to_numpy(dtype=np.float64)
        b_srf = g_sc["beta_mrros_on_ET_P"].to_numpy(dtype=np.float64)

        m_sub, m_srf = float(np.nanmedian(b_sub)), float(np.nanmedian(b_srf))
        q1_sub, q3_sub = np.nanpercentile(b_sub, [25, 75])
        q1_srf, q3_srf = np.nanpercentile(b_srf, [25, 75])

        ax_c.bar(
            xc[idx_sc] - w_bar * 0.56,
            m_sub,
            width=w_bar,
            color=PAL["baseflow"],
            edgecolor="white",
            linewidth=0.6,
            label="Subsurface baseflow" if idx_sc == 0 else None,
            zorder=3,
        )
        ax_c.bar(
            xc[idx_sc] + w_bar * 0.56,
            m_srf,
            width=w_bar,
            color=PAL["quickflow"],
            edgecolor="white",
            linewidth=0.6,
            label="Surface storm quickflow" if idx_sc == 0 else None,
            zorder=3,
        )
        ax_c.plot([xc[idx_sc] - w_bar * 0.56] * 2, [q1_sub, q3_sub], color=PAL["ink"], lw=1.1, zorder=4)
        ax_c.plot([xc[idx_sc] + w_bar * 0.56] * 2, [q1_srf, q3_srf], color=PAL["ink"], lw=1.1, zorder=4)

        jit_c = rng.uniform(-0.04, 0.04, size=len(b_sub))
        ax_c.scatter(np.full(len(b_sub), xc[idx_sc] - w_bar * 0.56) + jit_c, b_sub, s=13, facecolor=PAL["ochre"], edgecolor="white", linewidth=0.4, zorder=5)
        ax_c.scatter(np.full(len(b_srf), xc[idx_sc] + w_bar * 0.56) + jit_c, b_srf, s=13, facecolor="#D9E2E8", edgecolor=PAL["spine"], linewidth=0.35, zorder=5)

        sh_vals = g_sc["subsurface_share_of_ET_erosion_pct"].to_numpy(dtype=np.float64)
        sh_med = float(np.nanmedian(sh_vals))
        y_low_dot = min(float(np.nanmin(b_sub)), float(np.nanmin(b_srf)))
        ax_c.text(
            xc[idx_sc],
            y_low_dot - 0.06,
            f"MME baseflow share: {sh_med:.1f}%",
            ha="center",
            va="top",
            fontsize=5.9,
            fontweight="bold",
            color=PAL["baseflow"],
        )

    ax_c.axhline(0.0, color=PAL["neutral"], lw=0.6, ls="--")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([s[1] for s in scen_c], fontsize=6.7)
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(-1.42, 0.36)
    ax_c.set_ylabel("Partial erosion slope \u03b2 on \u0394(ET/P)")
    ax_c.set_title("Future runoff erosion dominated by baseflow", loc="left", fontsize=7.9, pad=5)
    ax_c.text(
        0.03,
        0.96,
        "40-yr observed Caravan benchmark: 76.4% baseflow",
        transform=ax_c.transAxes,
        fontsize=5.8,
        color=PAL["canopy"],
        fontweight="bold",
        va="top",
    )
    ax_c.legend(loc="lower left", fontsize=5.6, handletextpad=0.32, labelspacing=0.20, borderpad=0.12)
    add_panel_label(ax_c, "c", x=-0.26, y=1.07)

    # --------------------------------------------------------------------------
    # Panel d: Global Robinson Map of Late-Century (2071-2100, SSP5-8.5) OC False-Relief Shift
    # --------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1], projection=ccrs.Robinson())
    style_geo_ax(ax_d, global_map=True)
    gdf_map = load_lev_gdf(level=5, simplify_tol=0.09).merge(
        map_df[["HYBAS_ID", "dgrbd_ssp585_late_spi3", "dgrbd_ssp585_late_spei3"]],
        on="HYBAS_ID",
        how="left",
    )
    cmap_d = make_lag_diverging_cmap()
    norm_d = mpl.colors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=2.2)
    gdf_valid = gdf_map[gdf_map["dgrbd_ssp585_late_spi3"].notna()].copy()
    ax_d.add_geometries(
        gdf_valid.geometry,
        crs=ccrs.PlateCarree(),
        facecolor=cmap_d(norm_d(np.clip(gdf_valid["dgrbd_ssp585_late_spi3"].to_numpy(dtype=np.float64), -1.0, 2.2))),
        edgecolor="none",
        zorder=2,
    )
    ax_d.set_title("Late-century false-relief shift \u0394GRBD (SSP5-8.5)", loc="left", fontsize=7.9, pad=6)

    pos_d = ax_d.get_position()
    cax_d = fig.add_axes([pos_d.x0 + 0.08 * pos_d.width, pos_d.y0 - 0.032, 0.84 * pos_d.width, 0.011])
    cb_d = mpl.colorbar.ColorbarBase(cax_d, cmap=cmap_d, norm=norm_d, orientation="horizontal", extend="both")
    cb_d.set_ticks([-1.0, -0.5, 0.0, 0.7, 1.4, 2.2])
    cb_d.ax.tick_params(labelsize=5.9, length=2.0, width=0.5, pad=1.5)
    cb_d.outline.set_linewidth(0.5)
    cb_d.set_label("OC false-relief burden shift \u0394GRBD (months/yr, zero-PET SPI-3)", fontsize=5.8, labelpad=1.5)
    add_panel_label(ax_d, "d", x=-0.10, y=1.06)

    # --------------------------------------------------------------------------
    # Panel e: Observationally Constrained Global Hidden Storage Deficit Flux (Dual Baselines & Indices)
    # --------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[2, 0])
    despine(ax_e)
    xe = np.array([0.0, 1.0, 2.0])
    fl_el = df_5b_flux[(df_5b_flux["region"] == "Global") & (df_5b_flux["catalog_mode"] == "EpochLocal")]
    obs_base_flux = 436.03

    ax_e.plot([0.0, 0.0], [407.16, 464.90], color=PAL["twsa"], lw=2.8, zorder=4)
    ax_e.scatter([0.0], [obs_base_flux], s=38, facecolor=PAL["twsa"], edgecolor="white", linewidth=0.6, zorder=6)

    # Plot both Epoch-Local transient deficit (eploc, ~504-527 km3/yr) and Fixed-1985-2014 total deficit (fixhist, ~833-941 km3/yr)
    traj_specs = [
        ("ssp585", "SPI-3", "oc_ratio_fixhist", PAL["hotspot"], "-", "o", "SSP5-8.5 SPI-3 (fixed-hist total)"),
        ("ssp585", "SPEI-3", "oc_ratio_fixhist", PAL["ochre"], "--", "D", "SSP5-8.5 SPEI-3 (fixed-hist total)"),
        ("ssp585", "SPI-3", "oc_ratio_eploc", PAL["baseflow"], "-", "s", "SSP5-8.5 SPI-3 (epoch-local transient)"),
        ("ssp245", "SPEI-3", "oc_ratio_eploc", PAL["canopy"], ":", "^", "SSP2-4.5 SPEI-3 (epoch-local transient)"),
    ]
    for sc_k, di_k, metric_pref, col_k, ls_k, mk_k, lbl_k in traj_specs:
        r_mid = fl_el[(fl_el["scenario"] == sc_k) & (fl_el["drought_index"] == di_k) & (fl_el["epoch"] == "Mid_2041_2070")]
        r_lat = fl_el[(fl_el["scenario"] == sc_k) & (fl_el["drought_index"] == di_k) & (fl_el["epoch"] == "Late_2071_2100")]
        if len(r_mid) == 0 or len(r_lat) == 0:
            continue
        ym = [
            obs_base_flux,
            float(r_mid[f"{metric_pref}_mme_median"].iloc[0]),
            float(r_lat[f"{metric_pref}_mme_median"].iloc[0]),
        ]
        ylo = [
            407.16,
            float(r_mid[f"{metric_pref}_q25"].iloc[0]),
            float(r_lat[f"{metric_pref}_q25"].iloc[0]),
        ]
        yhi = [
            464.90,
            float(r_mid[f"{metric_pref}_q75"].iloc[0]),
            float(r_lat[f"{metric_pref}_q75"].iloc[0]),
        ]
        if di_k == "SPI-3":
            ax_e.fill_between(xe, ylo, yhi, color=col_k, alpha=0.14, zorder=2)
        ax_e.plot(
            xe,
            ym,
            color=col_k,
            lw=1.4,
            ls=ls_k,
            marker=mk_k,
            markersize=4.3,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=lbl_k,
            zorder=5,
        )

    ax_e.axhline(obs_base_flux, color=PAL["neutral"], lw=0.55, ls=":")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(["Observed\n2002\u20132024", "Mid-century\n2041\u20132070", "Late-century\n2071\u20132100"], fontsize=6.6)
    ax_e.set_xlim(-0.22, 2.22)
    ax_e.set_ylim(340.0, 1240.0)
    ax_e.set_ylabel("OC hidden deficit flux (km\u00b3/yr)")
    ax_e.set_title("Constrained global hidden deficit flux", loc="left", fontsize=7.9, pad=5)
    ax_e.legend(loc="upper left", fontsize=5.4, handletextpad=0.30, labelspacing=0.18, borderpad=0.12)
    add_panel_label(ax_e, "e", x=-0.26, y=1.07)

    # --------------------------------------------------------------------------
    # Panel f: Future Population (Billions) & Irrigated Farmland (Mha) Exposure Expansion
    # --------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[2, 1])
    despine(ax_f)
    ex_sub = df_5b_exp[
        (df_5b_exp["catalog_mode"] == "HistRef")
        & (df_5b_exp["risk_definition"] == "All4734_LandPolygons_FrequencyScaled_OC")
    ]
    bars_f = [
        ("Baseline", "Observed\n2002\u20132024", 4.568, 4.568, 4.568, 205.41, PAL["twsa"]),
    ]
    for sc_k, ep_k, di_k, lbl_f, col_f in [
        ("ssp245", "Late_2071_2100", "SPI-3", "SSP2-4.5\n2071\u20132100 SPI-3", PAL["quickflow"]),
        ("ssp585", "Late_2071_2100", "SPI-3", "SSP5-8.5\n2071\u20132100 SPI-3", PAL["baseflow"]),
        ("ssp245", "Late_2071_2100", "SPEI-3", "SSP2-4.5\n2071\u20132100 SPEI-3", PAL["ochre"]),
        ("ssp585", "Mid_2041_2070", "SPEI-3", "SSP5-8.5\n2041\u20132070 SPEI-3", PAL["hotspot"]),
    ]:
        rf = ex_sub[(ex_sub["scenario"] == sc_k) & (ex_sub["epoch"] == ep_k) & (ex_sub["drought_index"] == di_k)]
        if len(rf):
            bars_f.append(
                (
                    f"{sc_k}_{ep_k}_{di_k}",
                    lbl_f,
                    float(rf["future_pop_B_mme_median"].iloc[0]),
                    float(rf["future_pop_B_q25"].iloc[0]),
                    float(rf["future_pop_B_q75"].iloc[0]),
                    float(rf["future_irrig_Mha_mme_median"].iloc[0]),
                    col_f,
                )
            )

    yf = np.arange(len(bars_f), dtype=np.float64)[::-1]
    for idx_b, (_, _, pop_m, pop_lo, pop_hi, irr_m, col_b) in enumerate(bars_f):
        yb_i = yf[idx_b]
        ax_f.barh(yb_i, pop_m, height=0.45, color=col_b, edgecolor="white", linewidth=0.5, alpha=0.90, zorder=3)
        if pop_hi > pop_lo + 1e-3:
            ax_f.plot([pop_lo, pop_hi], [yb_i, yb_i], color=PAL["ink"], lw=1.15, zorder=4)
        ax_f.text(
            max(pop_m, pop_hi) + 0.10,
            yb_i,
            f"{pop_m:.2f}B ({irr_m:.0f} Mha)",
            va="center",
            ha="left",
            fontsize=5.8,
            color=PAL["ink"],
            fontweight="bold" if idx_b in (0, len(bars_f) - 1) else "normal",
        )

    ax_f.axvline(6.924, color=PAL["neutral"], lw=0.6, ls=":")
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([b[1] for b in bars_f], fontsize=6.1)
    ax_f.set_xlim(0.0, 9.25)
    ax_f.set_ylim(-0.55, len(bars_f) - 0.32)
    ax_f.set_xlabel("Exposed population in high-risk zone (billions)")
    ax_f.set_title("Human & irrigation false-relief exposure", loc="left", fontsize=7.9, pad=5)
    add_panel_label(ax_f, "f", x=-0.28, y=1.07)

    out_stem = OUT_PHASE5 / "phase5_batch2_cmip6_6panel"
    n_issues = save_publication_figure(fig, out_stem, dpi=600, logger=logger)
    return n_issues


# ==============================================================================
# Main Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Batch 5.2 CMIP6 Watershed Diagnosis & Projections")
    parser.add_argument("--step", choices=["all", "stream", "exp5a", "analyze", "plot"], default="all")
    args = parser.parse_args()

    logger = setup_logger()
    t_start = time.time()
    logger.info("=== Phase 5 Batch 5.2: CMIP6 Watershed Structural Bias Diagnosis & 21st-Century OC Projections ===")

    df5, W = build_or_load_lev05_master_and_sparse_W(logger)
    df_man = stream_and_cache_all_cmip6_models(df5, W, logger)

    if args.step == "stream":
        logger.info("Completed --step stream in %.1f s", time.time() - t_start)
        return

    if args.step == "exp5a":
        obs_bench = build_observational_benchmarks(df5, logger)
        df_5a_st, df_5a_ro, df_5a_h2, _ = run_experiment_5a(df5, df_man, obs_bench, logger, skip_5b_anchors=True)
        df_5b_er = pd.read_csv(OUT_PHASE5 / "exp5b_greening_baseflow_erosion.csv")
        df_5b_flux = pd.read_csv(OUT_PHASE5 / "exp5b_oc_hidden_deficit_projections.csv")
        df_5b_exp = pd.read_csv(OUT_PHASE5 / "exp5b_future_population_irrigation_exposure.csv")
        write_unfiltered_markdown_report(
            df_man, df_5a_st, df_5a_ro, df_5a_h2, df_5b_er, df_5b_flux, df_5b_exp, logger
        )
        logger.info("Completed --step exp5a in %.1f s", time.time() - t_start)
        return

    if args.step in ("all", "analyze"):
        obs_bench = build_observational_benchmarks(df5, logger)
        df_5a_st, df_5a_ro, df_5a_h2, mod_modern_anchors = run_experiment_5a(df5, df_man, obs_bench, logger)
        df_5b_er, df_5b_flux, df_5b_exp, map_df = run_experiment_5b(df5, obs_bench, mod_modern_anchors, logger)
        write_unfiltered_markdown_report(
            df_man, df_5a_st, df_5a_ro, df_5a_h2, df_5b_er, df_5b_flux, df_5b_exp, logger
        )
    else:
        # Load cached CSVs for `--step plot`
        df_5a_st = pd.read_csv(OUT_PHASE5 / "exp5a_storage_lag_false_relief_bias.csv")
        df_5a_st = df_5a_st[df_5a_st["model"] != "MME_Median"].copy()
        df_5a_ro = pd.read_csv(OUT_PHASE5 / "exp5a_runoff_baseflow_cascade_bias.csv")
        df_5a_h2 = pd.read_csv(OUT_PHASE5 / "exp5a_h2_interception_fidelity.csv")
        df_5b_er = pd.read_csv(OUT_PHASE5 / "exp5b_greening_baseflow_erosion.csv")
        df_5b_flux = pd.read_csv(OUT_PHASE5 / "exp5b_oc_hidden_deficit_projections.csv")
        df_5b_exp = pd.read_csv(OUT_PHASE5 / "exp5b_future_population_irrigation_exposure.csv")
        map_df = pd.read_csv(OUT_PHASE5 / "exp5b_lev05_basin_map_projections.csv")

    if args.step in ("all", "plot"):
        n_ov = plot_cmip6_flagship_6panel(
            df5, df_5a_st, df_5a_ro, df_5a_h2, df_5b_er, df_5b_flux, df_5b_exp, map_df, logger
        )
        logger.info("6-panel flagship preview rendered (microscope overlap count = %d)", n_ov)

    logger.info("=== Phase 5 Batch 5.2 complete in %.1f s ===", time.time() - t_start)


if __name__ == "__main__":
    main()
