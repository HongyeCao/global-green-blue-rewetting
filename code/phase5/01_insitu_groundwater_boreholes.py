#!/usr/bin/env python3
"""
Phase 5 (Batch 5.1) — Module 1: Thousand-Scale USGS In-Situ Groundwater Borehole Validation
(`src/phase5/01_insitu_groundwater_boreholes.py`)

Strict Data Isolation:
  - Streams daily observed borehole water levels (`parameter_code = 72019`: Depth to water level,
    feet below land surface; `2000-01-01`..`2024-12-31`) from the official USGS Water Data API
    (`https://api.waterdata.usgs.gov/ogcapi/v0/collections/{time-series-metadata,daily}`),
    keeping boreholes with `>= 15` valid daily observations per month across `>= 120` valid months
    (`>= 10` years) in 2000-2024.
  - Mandatory Physical Sign Self-Check:
      `depth_m = depth_ft * 0.3048`
      `wt_elev_rel_m = -depth_m`
    so that POSITIVE anomalies (`z_well > 0`, `Delta_h_m > 0`) strictly represent RISING / WETTER
    groundwater tables, and NEGATIVE anomalies (`z_well < 0`, `Delta_h_m < 0`) strictly represent
    FALLING / DRIER groundwater deficits.
  - Extracts exact 0.25-deg CONUS well-collar monthly ERA5-Land meteorology (`P`, `T2m`, `VPD`,
    Oudin `PET` -> exact well-collar `SPEI-3` & zero-PET Gringorten `SPI-3`) and PML-v2 (`GPP`, `Ec`)
    via authenticated Google Earth Engine (`weibei-dryland-research`), while spatially matching
    each borehole to local `GOSIF GPP`, `MODIS NIRv`, `GLEAM Et`, `BasinATLAS v1.0 Level-06`
    (`Natural_Aquifer_Wells`: `DOR < 10%, IRE < 5%, CRP <= 20%` vs `Irrigated_Regulated_Wells`)
    and `Level-05 GRACE` (`CSR/JPL TWSA` & 4-ensemble `GWSA`).

Outputs:
  - `data/processed/usgs_groundwater_boreholes_monthly.parquet`
  - `data/processed/usgs_groundwater_boreholes_meta.csv`
  - `data/processed/events_usgs_boreholes.csv`
  - `outputs/phase5/mod1_well_sign_and_sample_qc.csv`
  - `outputs/phase5/mod1_well_h1_recovery_lags.csv`
  - `outputs/phase5/mod1_well_conditional_false_relief.csv`
  - `outputs/phase5/mod1_well_trajectories.csv`
  - `outputs/phase5/mod1_well_vs_grace_crosscalib.csv`
  - `outputs/phase5/mod1_well_natural_vs_irrigated_static.csv`
  - `outputs/phase5/mod1_well_multidecadal_epoch_local.csv`
"""

from __future__ import annotations

import calendar
import concurrent.futures
import io
import logging
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ee
import geopandas as gpd
import netCDF4 as nc4
import numpy as np
import pandas as pd
import requests
from scipy import stats
from scipy.special import ndtri

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE5 = PROJECT_ROOT / "outputs" / "phase5"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase5_01_insitu_groundwater_boreholes.log"

WELL_PQ_OUT = PROC_DIR / "usgs_groundwater_boreholes_monthly.parquet"
WELL_META_OUT = PROC_DIR / "usgs_groundwater_boreholes_meta.csv"
WELL_EVENTS_OUT = PROC_DIR / "events_usgs_boreholes.csv"
CONUS_FORCING_CACHE = PROC_DIR / "conus_0p25_era5l_pmlv2_2000_2024.npz"

GEE_PROJECT = "weibei-dryland-research"
GEE_HIGHVOL_URL = "https://earthengine-highvolume.googleapis.com"
PML_ASSET_ID = "projects/pml_evapotranspiration/PML/OUTPUT/PML_V22a"
ERA5L_ASSET_ID = "ECMWF/ERA5_LAND/MONTHLY_AGGR"

USGS_OGC_BASE = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"

# CONUS + AK/HI/PR bounding grid for 0.25-deg well-collar GEE extraction (CONUS covers >98% of wells: [-126, 24, -66, 50])
CONUS_WEST, CONUS_SOUTH, CONUS_EAST, CONUS_NORTH = -126.0, 24.0, -66.0, 50.0
CELL_DEG = 0.25
CONUS_NLON = int(round((CONUS_EAST - CONUS_WEST) / CELL_DEG))   # 240
CONUS_NLAT = int(round((CONUS_NORTH - CONUS_SOUTH) / CELL_DEG)) # 104

TIME_2000_2024 = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
N_MO = len(TIME_2000_2024)  # 300
MAX_REC_MONTHS = 24


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE5.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase5_mod1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


# =============================================================================
# Spatial Cluster-Robust Statistical Primitives (5x5 deg, df = G - 1)
# =============================================================================
def cluster_mean_test(
    df: pd.DataFrame,
    col: str,
    unit_col: str = "well_id",
    cluster_col: str = "cluster_5deg",
    min_obs: int = 12,
) -> Optional[Dict[str, float]]:
    sub = df[[cluster_col, unit_col, col]].copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub[np.isfinite(sub[col])].dropna()
    if len(sub) < min_obs:
        return None

    y = sub[col].to_numpy(dtype=np.float64)
    n_obs = len(y)
    n_units = int(sub[unit_col].nunique())
    uniq_cl, cl_inv = np.unique(sub[cluster_col].to_numpy(dtype=str), return_inverse=True)
    n_cl = len(uniq_cl)
    mu = float(np.mean(y))
    resid = y - mu

    if n_cl >= 4:
        S = np.zeros(n_cl, dtype=np.float64)
        np.add.at(S, cl_inv, resid)
        adj = (n_cl / float(n_cl - 1)) * ((n_obs - 1) / float(max(n_obs - 1, 1)))
        var_mu = adj * float(np.dot(S, S)) / float(n_obs * n_obs)
        se = math.sqrt(max(var_mu, 0.0))
        t_val = (mu / se) if se > 1e-14 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n_cl - 1)) if np.isfinite(t_val) else np.nan
    else:
        se = float(np.std(y, ddof=1) / math.sqrt(max(n_obs, 1)))
        t_val = (mu / se) if se > 1e-14 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=max(n_obs - 1, 1))) if np.isfinite(t_val) else np.nan

    nz = y[y != 0.0]
    p_wilc = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else np.nan
    return {
        "n_obs": n_obs,
        "n_units": n_units,
        "n_clusters_5deg": n_cl,
        "mean": mu,
        "se_cl5": se,
        "t_cl5": t_val,
        "p_cl5": p_val,
        "median": float(np.median(y)),
        "p25": float(np.percentile(y, 25)),
        "p75": float(np.percentile(y, 75)),
        "p90": float(np.percentile(y, 90)),
        "pct_pos": float(np.mean(y > 0.0) * 100.0),
        "pct_neg": float(np.mean(y < 0.0) * 100.0),
        "p_wilcoxon": p_wilc,
    }


def fe_ols_cluster(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "cluster_5deg",
    fe_col: Optional[str] = None,
    min_obs: int = 20,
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
        if len(x_cols) > 0:
            X_raw = sub[x_cols].to_numpy(dtype=np.float64)
            X_tilde = X_raw - sub.groupby(fe_col)[x_cols].transform("mean").to_numpy(dtype=np.float64)
        else:
            X_tilde = np.empty((len(sub), 0), dtype=np.float64)
        col_names = list(x_cols)
        k_absorbed = n_fe
    else:
        n_fe = 0
        y_raw = sub[y_col].to_numpy(dtype=np.float64)
        y_tilde = y_raw.copy()
        if len(x_cols) > 0:
            X_tilde = np.column_stack([np.ones(len(sub), dtype=np.float64), sub[x_cols].to_numpy(dtype=np.float64)])
            col_names = ["const"] + list(x_cols)
        else:
            X_tilde = np.ones((len(sub), 1), dtype=np.float64)
            col_names = ["const"]
        k_absorbed = 0

    n_obs = len(sub)
    uniq_cl, cl_inv = np.unique(sub[cluster_col].to_numpy(dtype=str), return_inverse=True)
    n_cl = len(uniq_cl)
    if n_cl < min_clusters:
        return None

    k_x = X_tilde.shape[1]
    if k_x == 0:
        return None

    XtX = X_tilde.T @ X_tilde
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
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


# =============================================================================
# STEP 1: PULL DAILY 72019 GROUNDWATER BOREHOLES VIA USGS NWIS DV REST API
# =============================================================================
US_STATE_CODES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL",
    "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME",
    "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "PR",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
    "WI", "WY",
]


def _curl_get_text(url: str, max_time: int = 120, retries: int = 4) -> str:
    """Fetch RDB text reliably via curl --compressed (avoids Python OpenSSL 3.0 EOF drops on NWIS Tomcat)."""
    for att in range(1, retries + 1):
        try:
            proc = subprocess.run(
                [
                    "curl",
                    "-sS",
                    "-L",
                    "--compressed",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    str(max_time),
                    url,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                if "<html" in proc.stdout[:300].lower() and "error" in proc.stdout[:600].lower():
                    time.sleep(1.5 * att)
                    continue
                return proc.stdout
        except Exception:
            pass
        time.sleep(1.8 * att)
    return ""


def _parse_nwis_dv_rdb(txt: str, state_cd: str, site_days: Dict[str, Dict[str, float]], site_state: Dict[str, str]) -> int:
    """
    Parse multi-site USGS NWIS `dv/?format=rdb` output for parameterCd=72019.
    Stitches daily depth-to-water (feet below land surface) across statistic codes:
      priority: 00003 (Daily Mean) > 00008 (Daily Median) > 0.5*(00001+00002) > 00002 > 00001.
    """
    if not txt or len(txt) < 90:
        return 0

    idx_00003: List[int] = []
    idx_00008: List[int] = []
    idx_00001: List[int] = []
    idx_00002: List[int] = []
    idx_site = 1
    idx_dt = 2
    expect_fmt_line = False
    n_parsed_rows = 0

    for raw_ln in txt.splitlines():
        if not raw_ln or raw_ln[0] == "#":
            continue
        parts = raw_ln.split("\t")
        if parts[0] == "agency_cd":
            idx_site = parts.index("site_no") if "site_no" in parts else 1
            idx_dt = parts.index("datetime") if "datetime" in parts else 2
            idx_00003 = [j for j, c in enumerate(parts) if c.endswith("_72019_00003")]
            idx_00008 = [j for j, c in enumerate(parts) if c.endswith("_72019_00008")]
            idx_00001 = [j for j, c in enumerate(parts) if c.endswith("_72019_00001")]
            idx_00002 = [j for j, c in enumerate(parts) if c.endswith("_72019_00002")]
            expect_fmt_line = True
            continue
        if expect_fmt_line:
            expect_fmt_line = False
            continue
        if len(parts) <= idx_dt:
            continue

        sno = parts[idx_site].strip()
        dt_s = parts[idx_dt].strip()[:10]
        if not sno or len(dt_s) < 10 or dt_s < "2000-01-01" or dt_s > "2024-12-31":
            continue

        def _first_valid(col_idxs: List[int]) -> float:
            for cj in col_idxs:
                if cj < len(parts):
                    vs = parts[cj].strip()
                    if vs:
                        try:
                             vf = float(vs)
                             if -30.0 <= vf <= 2500.0:
                                 return vf
                        except ValueError:
                            pass
            return math.nan

        val = _first_valid(idx_00003)
        if math.isnan(val):
            val = _first_valid(idx_00008)
        if math.isnan(val):
            v1 = _first_valid(idx_00001)
            v2 = _first_valid(idx_00002)
            if not math.isnan(v1) and not math.isnan(v2):
                val = 0.5 * (v1 + v2)
            elif not math.isnan(v2):
                val = v2
            else:
                val = v1

        if math.isnan(val):
            continue

        dmap = site_days.get(sno)
        if dmap is None:
            dmap = {}
            site_days[sno] = dmap
            site_state[sno] = state_cd
        dmap[dt_s] = val
        n_parsed_rows += 1

    return n_parsed_rows


def _aggregate_daily_map_to_qualified(
    site_days: Dict[str, Dict[str, float]],
    site_state: Dict[str, str],
) -> Tuple[List[dict], List[np.ndarray], List[np.ndarray]]:
    qual_sites: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    for sno, dmap in site_days.items():
        if len(dmap) < 1800:
            continue
        dts = list(dmap.keys())
        vals = np.fromiter(dmap.values(), dtype=np.float64, count=len(dmap))
        m_idx = np.array([(int(d[:4]) - 2000) * 12 + (int(d[5:7]) - 1) for d in dts], dtype=np.int32)
        ok = (m_idx >= 0) & (m_idx < N_MO)
        m_idx = m_idx[ok]
        vals = vals[ok]

        cnt_mo = np.bincount(m_idx, minlength=N_MO).astype(np.int32)
        sum_ft = np.bincount(m_idx, weights=vals, minlength=N_MO)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth_ft_mo = np.where(cnt_mo >= 15, sum_ft / np.maximum(cnt_mo, 1), np.nan)
        n_valid_mo = int(np.isfinite(depth_ft_mo).sum())
        if n_valid_mo >= 120:
            depth_m_mo = (depth_ft_mo * 0.3048).astype(np.float32)
            qual_sites[sno] = (depth_m_mo, cnt_mo, n_valid_mo)

    sno_list = sorted(qual_sites.keys())
    if not sno_list:
        return [], [], []

    site_batches = [sno_list[i : i + 75] for i in range(0, len(sno_list), 75)]
    coord_map: Dict[str, dict] = {}

    def _pull_site_batch(batch: List[str]) -> str:
        url = f"https://waterservices.usgs.gov/nwis/site/?format=rdb&sites={','.join(batch)}"
        return _curl_get_text(url, max_time=90, retries=4)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for stxt in ex.map(_pull_site_batch, site_batches):
            if not stxt:
                continue
            hdr: List[str] = []
            skip_fmt = False
            for ln in stxt.splitlines():
                if not ln or ln[0] == "#":
                    continue
                ps = ln.split("\t")
                if ps[0] == "agency_cd":
                    hdr = ps
                    skip_fmt = True
                    continue
                if skip_fmt:
                    skip_fmt = False
                    continue
                if not hdr or len(ps) < 6:
                    continue
                row = dict(zip(hdr, ps))
                sn = row.get("site_no", "").strip()
                try:
                    la = float(row.get("dec_lat_va", ""))
                    lo = float(row.get("dec_long_va", ""))
                except ValueError:
                    continue
                if sn and np.isfinite(la) and np.isfinite(lo) and (-170.0 <= lo <= -64.0) and (17.0 <= la <= 72.0):
                    coord_map[sn] = {
                        "station_nm": row.get("station_nm", "").strip(),
                        "site_tp_cd": row.get("site_tp_cd", "").strip(),
                        "lat": la,
                        "lon": lo,
                        "huc_cd": row.get("huc_cd", "").strip(),
                    }

    kept_meta: List[dict] = []
    depth_list: List[np.ndarray] = []
    vdays_list: List[np.ndarray] = []
    for sno in sno_list:
        if sno not in coord_map:
            continue
        d_mo, c_mo, n_vmo = qual_sites[sno]
        wt_mo = -d_mo
        cm = coord_map[sno]
        kept_meta.append(
            {
                "well_id": f"USGS-{sno}",
                "site_no": sno,
                "station_name": cm["station_nm"],
                "site_type": cm["site_tp_cd"],
                "state_name": site_state.get(sno, ""),
                "huc12": cm["huc_cd"],
                "lon": cm["lon"],
                "lat": cm["lat"],
                "n_valid_months_2000_2024": n_vmo,
                "mean_depth_m": float(np.nanmean(d_mo)),
                "sd_wt_elev_m": float(np.nanstd(wt_mo, ddof=1)),
            }
        )
        depth_list.append(d_mo)
        vdays_list.append(c_mo)
    return kept_meta, depth_list, vdays_list


FIVE_YR_CHUNKS = [
    ("2000-01-01", "2004-12-31"),
    ("2005-01-01", "2009-12-31"),
    ("2010-01-01", "2014-12-31"),
    ("2015-01-01", "2019-12-31"),
    ("2020-01-01", "2024-12-31"),
]


def fetch_and_aggregate_usgs_boreholes(logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if WELL_PQ_OUT.exists() and WELL_META_OUT.exists():
        logger.info("Loading cached USGS groundwater boreholes from %s ...", WELL_PQ_OUT.name)
        df_pq = pd.read_parquet(WELL_PQ_OUT)
        meta_w = pd.read_csv(WELL_META_OUT)
        # Top-up check for dense Floridan Aquifer (FL) if previously skipped by 12-yr chunk timeout
        if int((meta_w["state_name"] == "FL").sum()) == 0:
            logger.info("Topping up dense Floridan Aquifer (FL) in 5-year chunks ...")
            fl_days: Dict[str, Dict[str, float]] = {}
            fl_state: Dict[str, str] = {}

            def _pull_fl(win: Tuple[str, str]) -> str:
                d0, d1 = win
                u = (
                    f"https://waterservices.usgs.gov/nwis/dv/?format=rdb"
                    f"&stateCd=FL&parameterCd=72019&statCd=00001,00002,00003,00008"
                    f"&startDT={d0}&endDT={d1}"
                )
                return _curl_get_text(u, max_time=300, retries=3)

            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                for txt_fl in ex.map(_pull_fl, FIVE_YR_CHUNKS):
                    _parse_nwis_dv_rdb(txt_fl, "FL", fl_days, fl_state)

            fl_meta, fl_dlist, fl_clist = _aggregate_daily_map_to_qualified(fl_days, fl_state)
            existing_ids = set(meta_w["well_id"].astype(str))
            new_m, new_pq = [], []
            date_strs = TIME_2000_2024.strftime("%Y-%m-%d").to_numpy()
            for mr, dm, cm in zip(fl_meta, fl_dlist, fl_clist):
                if mr["well_id"] in existing_ids:
                    continue
                la_b = int(math.floor(mr["lat"] / 5.0) * 5.0)
                lo_b = int(math.floor(mr["lon"] / 5.0) * 5.0)
                mr["cluster_5deg"] = f"lat{la_b:+03d}_lon{lo_b:+04d}"
                new_m.append(mr)
                new_pq.append(
                    pd.DataFrame(
                        {
                            "well_id": np.repeat(mr["well_id"], N_MO),
                            "date": date_strs,
                            "valid_days": cm,
                            "depth_below_surface_m": dm,
                            "wt_elev_rel_m": -dm,
                        }
                    )
                )
            if new_m:
                meta_w = pd.concat([meta_w, pd.DataFrame(new_m)], ignore_index=True).sort_values("well_id").reset_index(drop=True)
                df_pq = pd.concat([df_pq] + new_pq, ignore_index=True)
                w_order = {w: idx for idx, w in enumerate(meta_w["well_id"])}
                df_pq["_ord"] = df_pq["well_id"].map(w_order)
                df_pq = df_pq.sort_values(["_ord", "date"]).drop(columns=["_ord"]).reset_index(drop=True)
                meta_w.to_csv(WELL_META_OUT, index=False)
                df_pq.to_parquet(WELL_PQ_OUT, index=False, compression="snappy")
                logger.info("Added %d qualified FL boreholes -> total %d boreholes cached!", len(new_m), len(meta_w))
        return meta_w, df_pq

    logger.info(
        "Streaming nationwide USGS NWIS daily 72019 groundwater levels across %d states/territories (2000-2024) ...",
        len(US_STATE_CODES),
    )
    chunks = [(st, d0, d1) for st in US_STATE_CODES for (d0, d1) in FIVE_YR_CHUNKS]

    def _pull_chunk(task: Tuple[str, str, str]) -> Tuple[str, str]:
        st, d0, d1 = task
        url = (
            f"https://waterservices.usgs.gov/nwis/dv/?format=rdb"
            f"&stateCd={st}&parameterCd=72019&statCd=00001,00002,00003,00008"
            f"&startDT={d0}&endDT={d1}"
        )
        return st, _curl_get_text(url, max_time=300, retries=4)

    site_days: Dict[str, Dict[str, float]] = {}
    site_state: Dict[str, str] = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for k_done, (st_cd, rdb_txt) in enumerate(ex.map(_pull_chunk, chunks), start=1):
            _parse_nwis_dv_rdb(rdb_txt, st_cd, site_days, site_state)
            if k_done % 20 == 0 or k_done == len(chunks):
                logger.info(
                    "  Streamed %d / %d state-epoch RDB chunks (%.1fs elapsed, %d unique raw 72019 boreholes seen) ...",
                    k_done,
                    len(chunks),
                    time.time() - t0,
                    len(site_days),
                )

    # Aggregate daily observations to monthly panels (strictly >= 15 valid days/month and >= 120 valid months in 2000-2024)
    qual_sites: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    for sno, dmap in site_days.items():
        if len(dmap) < 1800:
            continue
        dts = list(dmap.keys())
        vals = np.fromiter(dmap.values(), dtype=np.float64, count=len(dmap))
        m_idx = np.array([(int(d[:4]) - 2000) * 12 + (int(d[5:7]) - 1) for d in dts], dtype=np.int32)
        ok = (m_idx >= 0) & (m_idx < N_MO)
        m_idx = m_idx[ok]
        vals = vals[ok]

        cnt_mo = np.bincount(m_idx, minlength=N_MO).astype(np.int32)
        sum_ft = np.bincount(m_idx, weights=vals, minlength=N_MO)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth_ft_mo = np.where(cnt_mo >= 15, sum_ft / np.maximum(cnt_mo, 1), np.nan)
        n_valid_mo = int(np.isfinite(depth_ft_mo).sum())
        if n_valid_mo >= 120:
            depth_m_mo = (depth_ft_mo * 0.3048).astype(np.float32)
            qual_sites[sno] = (depth_m_mo, cnt_mo, n_valid_mo)

    site_days.clear()
    logger.info(
        "Pre-qualified %d daily recorder boreholes (>=15 valid days/mo, >=120 valid months in 2000-2024). Fetching coordinates ...",
        len(qual_sites),
    )

    # Batch-fetch exact coordinates & HUC codes from NWIS site service (batches of 75 site numbers)
    sno_list = sorted(qual_sites.keys())
    site_batches = [sno_list[i : i + 75] for i in range(0, len(sno_list), 75)]
    coord_map: Dict[str, dict] = {}

    def _pull_site_batch(batch: List[str]) -> str:
        url = f"https://waterservices.usgs.gov/nwis/site/?format=rdb&sites={','.join(batch)}"
        return _curl_get_text(url, max_time=90, retries=4)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for stxt in ex.map(_pull_site_batch, site_batches):
            if not stxt:
                continue
            hdr: List[str] = []
            skip_fmt = False
            for ln in stxt.splitlines():
                if not ln or ln[0] == "#":
                    continue
                ps = ln.split("\t")
                if ps[0] == "agency_cd":
                    hdr = ps
                    skip_fmt = True
                    continue
                if skip_fmt:
                    skip_fmt = False
                    continue
                if not hdr or len(ps) < 6:
                    continue
                row = dict(zip(hdr, ps))
                sn = row.get("site_no", "").strip()
                try:
                    la = float(row.get("dec_lat_va", ""))
                    lo = float(row.get("dec_long_va", ""))
                except ValueError:
                    continue
                if sn and np.isfinite(la) and np.isfinite(lo) and (-170.0 <= lo <= -64.0) and (17.0 <= la <= 72.0):
                    coord_map[sn] = {
                        "station_nm": row.get("station_nm", "").strip(),
                        "site_tp_cd": row.get("site_tp_cd", "").strip(),
                        "lat": la,
                        "lon": lo,
                        "huc_cd": row.get("huc_cd", "").strip(),
                    }

    kept_meta: List[dict] = []
    depth_list: List[np.ndarray] = []
    vdays_list: List[np.ndarray] = []
    for sno in sno_list:
        if sno not in coord_map:
            continue
        d_mo, c_mo, n_vmo = qual_sites[sno]
        wt_mo = -d_mo
        cm = coord_map[sno]
        kept_meta.append(
            {
                "well_id": f"USGS-{sno}",
                "site_no": sno,
                "station_name": cm["station_nm"],
                "site_type": cm["site_tp_cd"],
                "state_name": site_state.get(sno, ""),
                "huc12": cm["huc_cd"],
                "lon": cm["lon"],
                "lat": cm["lat"],
                "n_valid_months_2000_2024": n_vmo,
                "mean_depth_m": float(np.nanmean(d_mo)),
                "sd_wt_elev_m": float(np.nanstd(wt_mo, ddof=1)),
            }
        )
        depth_list.append(d_mo)
        vdays_list.append(c_mo)

    logger.info(
        "Completed USGS NWIS borehole ingestion in %.1fs: %d strictly qualified daily wells (>=15d/mo, >=120 mos in 2000-2024).",
        time.time() - t0,
        len(kept_meta),
    )

    meta_w = pd.DataFrame(kept_meta).sort_values("well_id").reset_index(drop=True)
    orig_idx = {r["well_id"]: i for i, r in enumerate(kept_meta)}
    ord_arr = [orig_idx[wid] for wid in meta_w["well_id"]]
    depth_mat = np.vstack([depth_list[i] for i in ord_arr])       # (N_wells, 300), positive downward (m)
    wt_elev_mat = -depth_mat                                      # (N_wells, 300), upward elevation relative to land surface (m)
    vdays_mat = np.vstack([vdays_list[i] for i in ord_arr])

    lat_b = (np.floor(meta_w["lat"].to_numpy() / 5.0) * 5.0).astype(int)
    lon_b = (np.floor(meta_w["lon"].to_numpy() / 5.0) * 5.0).astype(int)
    meta_w["cluster_5deg"] = [f"lat{la:+03d}_lon{lo:+04d}" for la, lo in zip(lat_b, lon_b)]

    n_w = len(meta_w)
    date_strs = TIME_2000_2024.strftime("%Y-%m-%d").to_numpy()
    df_pq = pd.DataFrame(
        {
            "well_id": np.repeat(meta_w["well_id"].to_numpy(dtype=object), N_MO),
            "date": np.tile(date_strs, n_w),
            "valid_days": vdays_mat.ravel(),
            "depth_below_surface_m": depth_mat.ravel(),
            "wt_elev_rel_m": wt_elev_mat.ravel(),
        }
    )

    meta_w.to_csv(WELL_META_OUT, index=False)
    df_pq.to_parquet(WELL_PQ_OUT, index=False, compression="snappy")
    logger.info("Cached %d boreholes (%d well-months) -> %s", n_w, len(df_pq), WELL_PQ_OUT.name)
    return meta_w, df_pq


# =============================================================================
# STEP 2: EXACT 0.25-DEG GEE CONUS WELL-COLLAR METEOROLOGY & PML-V2 EXTRACTION
# =============================================================================
def compute_extraterrestrial_rad_monthly(lats_deg: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """FAO-56 monthly extraterrestrial radiation Re (MJ m-2 day-1), shape (T, N_lat)."""
    doy = (times.day_of_year.values + (times.days_in_month.values - 1) / 2.0).astype(np.float64)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    phi = np.deg2rad(lats_deg.astype(np.float64))
    tan_prod = -np.tan(phi)[None, :] * np.tan(delta)[:, None]
    ws = np.arccos(np.clip(tan_prod, -1.0, 1.0))
    sin_part = ws * np.sin(phi)[None, :] * np.sin(delta)[:, None]
    cos_part = np.cos(phi)[None, :] * np.cos(delta)[:, None] * np.sin(ws)
    re = (24.0 * 60.0 / np.pi) * 0.0820 * dr[:, None] * (sin_part + cos_part)
    return np.maximum(re, 0.0)


def compute_gringorten_spi_matrix(p_mat: np.ndarray, k_scale: int, times: pd.DatetimeIndex) -> np.ndarray:
    """Compute 100% PET-free empirical Gringorten SPI-k (k=3 or 6) across (N_sites, T)."""
    n_s, n_t = p_mat.shape
    # Rolling k-month precipitation sum
    p_roll = np.full((n_s, n_t), np.nan, dtype=np.float64)
    for t in range(k_scale - 1, n_t):
        win = p_mat[:, t - k_scale + 1 : t + 1]
        ok = np.all(np.isfinite(win), axis=1)
        p_roll[ok, t] = np.sum(win[ok], axis=1)

    spi = np.full((n_s, n_t), np.nan, dtype=np.float32)
    months = times.month.to_numpy(dtype=np.int32)
    for mo in range(1, 13):
        m_idx = np.where(months == mo)[0]
        sub = p_roll[:, m_idx]
        for i in range(n_s):
            v = sub[i]
            fin = np.isfinite(v)
            n_v = int(fin.sum())
            if n_v < 10:
                continue
            ranks = stats.rankdata(v[fin], method="average")
            prob = (ranks - 0.44) / (float(n_v) + 0.12)
            z = np.clip(ndtri(np.clip(prob, 1e-6, 1.0 - 1e-6)), -3.5, 3.5)
            out_row = np.full(len(m_idx), np.nan, dtype=np.float32)
            out_row[fin] = z.astype(np.float32)
            spi[i, m_idx] = out_row
    return spi


def fetch_conus_0p25_forcing_and_pml(logger: logging.Logger) -> Dict[str, np.ndarray]:
    """
    Fetch exact 0.25-deg CONUS [-126.. -66, 24..50] (104 x 240) monthly ERA5-Land
    (tp_mm, t2m_c, vpd_kpa) and PML-v2.2a (GPP, Ec) for 2000-01..2024-12 via GEE
    """
    if CONUS_FORCING_CACHE.exists():
        logger.info("Loading cached 0.25-deg CONUS ERA5-Land & PML-v2 cube from %s ...", CONUS_FORCING_CACHE.name)
        npz = np.load(CONUS_FORCING_CACHE)
        return {k: npz[k] for k in npz.files}

    logger.info("Initializing GEE high-volume session (%s) to extract 0.25-deg CONUS ERA5-Land & PML-v2 ...", GEE_PROJECT)
    ee.Initialize(project=GEE_PROJECT, opt_url=GEE_HIGHVOL_URL)
    era_ic = ee.ImageCollection(ERA5L_ASSET_ID)
    pml_ic = ee.ImageCollection(PML_ASSET_ID)

    # Grid transform: North-to-South rows [50.0 -> 24.0], West-to-East cols [-126.0 -> -66.0]
    grid_spec = {
        "dimensions": {"width": CONUS_NLON, "height": CONUS_NLAT},
        "affineTransform": {
            "scaleX": CELL_DEG,
            "shearX": 0.0,
            "translateX": CONUS_WEST,
            "shearY": 0.0,
            "scaleY": -CELL_DEG,
            "translateY": CONUS_NORTH,
        },
        "crsCode": "EPSG:4326",
    }

    tp_cube = np.full((N_MO, CONUS_NLAT, CONUS_NLON), np.nan, dtype=np.float32)
    t2_cube = np.full((N_MO, CONUS_NLAT, CONUS_NLON), np.nan, dtype=np.float32)
    vp_cube = np.full((N_MO, CONUS_NLAT, CONUS_NLON), np.nan, dtype=np.float32)
    gpp_pml_cube = np.full((N_MO, CONUS_NLAT, CONUS_NLON), np.nan, dtype=np.float32)
    ec_pml_cube = np.full((N_MO, CONUS_NLAT, CONUS_NLON), np.nan, dtype=np.float32)

    def _fetch_month(m_idx: int) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray]]:
        ts = TIME_2000_2024[m_idx]
        yr, mo = int(ts.year), int(ts.month)
        ndays = float(calendar.monthrange(yr, mo)[1])
        d_start = f"{yr:04d}-{mo:02d}-01"
        d_end = f"{yr + 1:04d}-01-01" if mo == 12 else f"{yr:04d}-{mo + 1:02d}-01"

        # 1) ERA5-Land monthly
        era_img = (
            era_ic.filterDate(d_start, d_end)
            .select(["total_precipitation_sum", "temperature_2m", "dewpoint_temperature_2m"])
            .first()
            .unmask(-9999.0)
        )
        era_arr = None
        for att in range(1, 5):
            try:
                raw_e = ee.data.computePixels({"expression": era_img, "fileFormat": "NUMPY_NDARRAY", "grid": grid_spec})
                a_tp = np.asarray(raw_e["total_precipitation_sum"], dtype=np.float32)
                a_tk = np.asarray(raw_e["temperature_2m"], dtype=np.float32)
                a_dk = np.asarray(raw_e["dewpoint_temperature_2m"], dtype=np.float32)
                a_tp = np.where(a_tp > -900.0, np.maximum(a_tp * 1000.0, 0.0), np.nan)
                tc = np.where(a_tk > 100.0, a_tk - 273.15, np.nan)
                td = np.where(a_dk > 100.0, a_dk - 273.15, np.nan)
                es = 0.6108 * np.exp((17.27 * tc) / (tc + 237.3))
                ea = 0.6108 * np.exp((17.27 * td) / (td + 237.3))
                vpd = np.maximum(es - ea, 0.0)
                era_arr = np.stack([a_tp, tc, vpd], axis=0).astype(np.float32)
                break
            except Exception:
                time.sleep(1.5 * att)

        # 2) PML-v2.2a monthly (available 2000-03..2024-12; scale = 0.01 per day -> * 0.01 * ndays)
        pml_arr = None
        if not (yr == 2000 and mo in (1, 2)):
            pml_img = (
                pml_ic.filterDate(d_start, d_end)
                .select(["GPP", "Ec"])
                .mean()
                .multiply(0.01 * ndays)
                .unmask(-9999.0)
            )
            for att in range(1, 5):
                try:
                    raw_p = ee.data.computePixels({"expression": pml_img, "fileFormat": "NUMPY_NDARRAY", "grid": grid_spec})
                    a_gp = np.asarray(raw_p["GPP"], dtype=np.float32)
                    a_ec = np.asarray(raw_p["Ec"], dtype=np.float32)
                    a_gp = np.where(a_gp > -900.0, np.maximum(a_gp, 0.0), np.nan)
                    a_ec = np.where(a_ec > -900.0, np.maximum(a_ec, 0.0), np.nan)
                    pml_arr = np.stack([a_gp, a_ec], axis=0).astype(np.float32)
                    break
                except Exception:
                    time.sleep(1.5 * att)

        return m_idx, era_arr, pml_arr

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for k_done, (m_i, e_a, p_a) in enumerate(ex.map(_fetch_month, range(N_MO)), start=1):
            if e_a is not None:
                tp_cube[m_i] = e_a[0]
                t2_cube[m_i] = e_a[1]
                vp_cube[m_i] = e_a[2]
            if p_a is not None:
                gpp_pml_cube[m_i] = p_a[0]
                ec_pml_cube[m_i] = p_a[1]
            if k_done % 75 == 0:
                logger.info("  GEE CONUS 0.25-deg extraction: %d / %d months (%.1fs) ...", k_done, N_MO, time.time() - t0)

    # Compute Oudin PET (mm/month) across CONUS latitudes (North-to-South centers: 49.875 .. 24.125)
    lats_conus = CONUS_NORTH - (np.arange(CONUS_NLAT, dtype=np.float64) + 0.5) * CELL_DEG
    re_t_lat = compute_extraterrestrial_rad_monthly(lats_conus, TIME_2000_2024)  # (300, 104)
    ndays_vec = TIME_2000_2024.days_in_month.to_numpy(dtype=np.float64)[:, None, None]
    # Oudin (2005): PET (mm/day) = Re / (lambda * rho) * (T + 5) / 100 for T + 5 > 0, lambda = 2.45 MJ/kg
    pet_daily = np.where(
        t2_cube + 5.0 > 0.0,
        (re_t_lat[:, :, None] / 2.45) * ((t2_cube + 5.0) / 100.0),
        0.0,
    )
    pet_cube = np.where(np.isfinite(t2_cube), pet_daily * ndays_vec, np.nan).astype(np.float32)

    out_dict = {
        "lats": lats_conus.astype(np.float32),
        "lons": (CONUS_WEST + (np.arange(CONUS_NLON, dtype=np.float64) + 0.5) * CELL_DEG).astype(np.float32),
        "tp_mm": tp_cube,
        "t2m_c": t2_cube,
        "vpd_kpa": vp_cube,
        "pet_oudin_mm": pet_cube,
        "gpp_pml": gpp_pml_cube,
        "ec_pml_mm": ec_pml_cube,
    }
    np.savez_compressed(CONUS_FORCING_CACHE, **out_dict)
    logger.info("Cached 0.25-deg CONUS ERA5-Land & PML-v2 cube -> %s (%.1fs)", CONUS_FORCING_CACHE.name, time.time() - t0)
    return out_dict


# =============================================================================
# STEP 3: ANOMALY STANDARDIZATION, DROUGHT EXTRACTION & THREE CORE TESTS
# =============================================================================
def compute_detrended_z_and_phys_anom(
    mat_bt: np.ndarray,
    times: pd.DatetimeIndex,
    min_valid_mo: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - z_det: linearly detrended calendar-month standardized z-score (N, T)
      - phys_anom: raw physical anomaly relative to full-record calendar-month climatology (N, T),
        preserving exact physical units (e.g., metres of water-table elevation anomaly Delta_h_m).
    """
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
        if sxx > 1e-12:
            detrended[b, fin] = ym - float(np.dot(xm_c, ym_c) / sxx) * xm_c
        else:
            detrended[b, fin] = ym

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

            sub_r = y[:, m_idx]
            mu_r = np.nanmean(sub_r, axis=1)
            phys_anom[:, m_idx] = np.where(cnt_d[:, None] >= 4, sub_r - mu_r[:, None], np.nan).astype(np.float32)

    return z_det, phys_anom


def compute_epoch_local_z(mat_bt: np.ndarray, times: pd.DatetimeIndex, ep_mask: np.ndarray) -> np.ndarray:
    """Within-epoch calendar-month z-score over boolean mask `ep_mask`."""
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_ep = np.full((n_b, n_t), np.nan, dtype=np.float32)
    months = times.month.to_numpy(dtype=np.int32)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_idx = np.where((months == mo) & ep_mask)[0]
            if m_idx.size < 4:
                continue
            sub = y[:, m_idx]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            sd = np.nanstd(sub, axis=1, ddof=1)
            ok = (cnt >= 4) & np.isfinite(sd) & (sd > 1e-6)
            z_ep[:, m_idx] = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
    return z_ep


def identify_severe_droughts(idx_1d: np.ndarray, peak_thresh: float = -1.5) -> List[Dict[str, float]]:
    """Exact main-text severe meteorological drought identification."""
    n_t = len(idx_1d)
    all_episodes: List[Tuple[int, int, int, float]] = []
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
            max_run, cur_run = 0, 0
            for sv in seg:
                if np.isfinite(sv) and sv < -1.0:
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 0
            all_episodes.append((t_start, t_end, max_run, float(np.nanmin(seg))))
            t = t_end + 1
        else:
            t += 1

    any_starts = np.array([ep[0] for ep in all_episodes], dtype=np.int32)
    severe: List[Dict[str, float]] = []
    for ts, te, max_run, sp_min in all_episodes:
        if max_run >= 3 and sp_min < peak_thresh:
            nxt = any_starts[any_starts > te]
            t_next = int(nxt[0]) if nxt.size > 0 else n_t
            severe.append(
                {
                    "t_start": ts,
                    "t_end": te,
                    "duration_mo": te - ts,
                    "idx_min": sp_min,
                    "idx_mean": float(np.nanmean(idx_1d[ts:te])),
                    "k_avail": max(0, (t_next - 1) - te),
                }
            )
    return severe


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


def lag_sustained_2m(z_1d: np.ndarray, t_end: int, k_avail: int, max_cap: int = MAX_REC_MONTHS) -> float:
    if k_avail < 2:
        return np.nan
    n_valid = 0
    for k in range(1, min(k_avail - 1, max_cap - 1) + 1):
        v1 = z_1d[t_end + k]
        v2 = z_1d[t_end + k + 1]
        if np.isfinite(v1) and np.isfinite(v2):
            n_valid += 1
            if v1 >= 0.0 and v2 >= 0.0:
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
                            return float(max(0.0, -1.0 + (-zm1) / denom)) if denom > 1e-12 else 0.0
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


def run_borehole_analyses(meta_w: pd.DataFrame, df_pq: pd.DataFrame, conus_cube: Dict[str, np.ndarray], logger: logging.Logger) -> None:
    n_w = len(meta_w)
    wt_mat = df_pq["wt_elev_rel_m"].to_numpy(dtype=np.float32).reshape(n_w, N_MO)

    # 1. Spatial linkage to BasinATLAS Level-06 (local aquifer regime) and Level-05 (GRACE cross-calib)
    logger.info("Spatially joining %d boreholes to BasinATLAS Level-06, Level-05 and processed panels ...", n_w)
    pts_w = gpd.GeoDataFrame(
        meta_w[["well_id", "lon", "lat"]],
        geometry=gpd.points_from_xy(meta_w["lon"], meta_w["lat"]),
        crs="EPSG:4326",
    )

    gdf6 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev06.gpkg")[
        ["HYBAS_ID", "dor_pc_pva", "ire_pc_sse", "crp_pc_sse", "for_pc_sse", "kar_pc_sse", "slp_dg_sav", "geometry"]
    ]
    sj6 = gpd.sjoin(pts_w, gdf6, how="left", predicate="within").drop_duplicates(subset=["well_id"])
    # Decode official HydroATLAS v1.0 scale factors: dor_pc_pva (/10 -> %), slp_dg_sav (/10 -> deg); percentages ire, crp, for, kar, snd, cly, snw are integer % (-999 -> NaN)
    def _dec(s: pd.Series, scale: float = 1.0) -> np.ndarray:
        v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        v = np.where(v < -900.0, np.nan, v * scale)
        return v

    sj6 = meta_w[["well_id"]].merge(sj6.drop(columns=["geometry", "lon", "lat", "index_right"], errors="ignore"), on="well_id", how="left")
    meta_w["hybas_lev06_id"] = pd.to_numeric(sj6["HYBAS_ID"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
    meta_w["dor_pct"] = _dec(sj6["dor_pc_pva"], 0.1)
    meta_w["ire_pct"] = _dec(sj6["ire_pc_sse"], 1.0)
    meta_w["crp_pct"] = _dec(sj6["crp_pc_sse"], 1.0)
    meta_w["for_pct"] = _dec(sj6["for_pc_sse"], 1.0)
    meta_w["kar_pct"] = _dec(sj6["kar_pc_sse"], 1.0)
    meta_w["slope_deg"] = _dec(sj6["slp_dg_sav"], 0.1)

    # Strict classification requested by prompt:
    # Natural_Aquifer_Wells: DOR < 10%, IRE < 5%, CRP <= 20%
    # Irrigated_Regulated_Wells: complement (DOR >= 10% or IRE >= 5% or CRP > 20%), plus specific High_Irrigation (IRE >= 5%) & High_Cropland_Irrigated (IRE >= 5% or CRP > 20%)
    is_nat = (meta_w["dor_pct"].fillna(0) < 10.0) & (meta_w["ire_pct"].fillna(0) < 5.0) & (meta_w["crp_pct"].fillna(0) <= 20.0)
    meta_w["well_class"] = np.where(is_nat, "Natural_Aquifer_Wells", "Irrigated_Regulated_Wells")
    meta_w["is_high_irrigation"] = (meta_w["ire_pct"].fillna(0) >= 5.0).astype(int)

    # Spatial join to Level-05 GRACE polygons + HydroATLAS hydrogeological extension (gwt_cm_sav, snd_pc_sav, cly_pc_sav, snw_pc_syr)
    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["HYBAS_ID_str"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64).astype(str)
    sj5 = gpd.sjoin(pts_w, gdf5[["HYBAS_ID_str", "geometry"]], how="left", predicate="within").drop_duplicates(subset=["well_id"])
    sj5 = meta_w[["well_id"]].merge(sj5[["well_id", "HYBAS_ID_str"]], on="well_id", how="left")
    meta_w["hybas_lev05_id"] = sj5["HYBAS_ID_str"].fillna("")

    hg5_path = RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_hydrogeo_ext.csv"
    if hg5_path.exists():
        hg5 = pd.read_csv(hg5_path)
        hg5["hybas_lev05_id"] = pd.to_numeric(hg5["HYBAS_ID"], errors="coerce").fillna(-1).astype(np.int64).astype(str)
        hg_m = meta_w[["hybas_lev05_id"]].merge(
            hg5[["hybas_lev05_id", "gwt_cm_sav", "snd_pc_sav", "cly_pc_sav", "snw_pc_syr"]].drop_duplicates("hybas_lev05_id"),
            on="hybas_lev05_id",
            how="left",
        )
        meta_w["gwt_cm_atlas"] = _dec(hg_m["gwt_cm_sav"], 1.0)
        meta_w["sand_pct"] = _dec(hg_m["snd_pc_sav"], 1.0)
        meta_w["clay_pct"] = _dec(hg_m["cly_pc_sav"], 1.0)
        meta_w["snow_pct"] = _dec(hg_m["snw_pc_syr"], 1.0)
    else:
        for c_empty in ["gwt_cm_atlas", "sand_pct", "clay_pct", "snow_pct"]:
            meta_w[c_empty] = np.nan

    # Load Panel A (Caravan) and Panel B (Level-05) monthly cubes for GOSIF GPP, MODIS NIRv, GLEAM Et, SPEI-3
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")[["basin_id", "centroid_lon", "centroid_lat"]]
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        spei_a = np.ma.filled(dsa.variables["spei3"][:], np.nan).astype(np.float32)
        gpp_a = np.ma.filled(dsa.variables["gpp"][:], np.nan).astype(np.float32)
        nirv_a = np.ma.filled(dsa.variables["nirv"][:], np.nan).astype(np.float32)
        et_a = np.ma.filled(dsa.variables["gleam_et_mm"][:], np.nan).astype(np.float32)
        tp_a = np.ma.filled(dsa.variables["tp_mm"][:], np.nan).astype(np.float32)
        t2_a = np.ma.filled(dsa.variables["t2m_c"][:], np.nan).astype(np.float32)
        vp_a = np.ma.filled(dsa.variables["vpd_kpa"][:], np.nan).astype(np.float32)
        pet_a = np.ma.filled(dsa.variables["pet_oudin_mm"][:], np.nan).astype(np.float32)

    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        b5_ids = [str(x).replace("hybas5_", "") for x in dsb.variables["basin_id"][:]]
        b5_map = {bid: i for i, bid in enumerate(b5_ids)}
        spei_b = np.ma.filled(dsb.variables["spei3"][:], np.nan).astype(np.float32)
        gpp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float32)
        nirv_b = np.ma.filled(dsb.variables["nirv"][:], np.nan).astype(np.float32)
        et_b = np.ma.filled(dsb.variables["gleam_et_mm"][:], np.nan).astype(np.float32)
        tp_b = np.ma.filled(dsb.variables["tp_mm"][:], np.nan).astype(np.float32)
        t2_b = np.ma.filled(dsb.variables["t2m_c"][:], np.nan).astype(np.float32)
        vp_b = np.ma.filled(dsb.variables["vpd_kpa"][:], np.nan).astype(np.float32)
        pet_b = np.ma.filled(dsb.variables["pet_oudin_mm"][:], np.nan).astype(np.float32)
        csr_b = np.ma.filled(dsb.variables["csr_twsa_cm"][:], np.nan).astype(np.float32)
        jpl_b = np.ma.filled(dsb.variables["jpl_twsa_cm"][:], np.nan).astype(np.float32)

    with nc4.Dataset(PROC_DIR / "panel_b_vertical_twsa_gwsa_2000_2024.nc", "r") as dsv:
        gwsa_csr_gld = np.ma.filled(dsv.variables["GWSA_csr_gldas_cm"][:], np.nan).astype(np.float32)
        gwsa_csr_era = np.ma.filled(dsv.variables["GWSA_csr_era5_cm"][:], np.nan).astype(np.float32)
        gwsa_jpl_gld = np.ma.filled(dsv.variables["GWSA_jpl_gldas_cm"][:], np.nan).astype(np.float32)
        gwsa_jpl_era = np.ma.filled(dsv.variables["GWSA_jpl_era5_cm"][:], np.nan).astype(np.float32)
        gwsa_ens4 = np.ma.filled(dsv.variables["GWSA_ens4_cm"][:], np.nan).astype(np.float32)

    # Assemble per-well monthly matrices (N_wells, 300):
    # - Exact 0.25-deg pixel ERA5-Land meteorology & PML-v2 (GPP, Ec) for CONUS wells (fallback to nearest Panel A/B for AK/HI/PR)
    # - GOSIF GPP, MODIS NIRv, GLEAM Et, SPEI-3 from inverse-distance Caravan catchments within <=0.50 deg (median CONUS distance ~0.18 deg!), falling back to containing Level-05 polygon if >0.50 deg
    tp_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    t2_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    vp_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    pet_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    spei_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    gpp_gosif_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    nirv_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    et_gleam_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    gpp_pml_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)
    ec_pml_w = np.full((n_w, N_MO), np.nan, dtype=np.float32)

    alons = meta_a["centroid_lon"].to_numpy(dtype=np.float64)
    alats = meta_a["centroid_lat"].to_numpy(dtype=np.float64)

    for i, r in meta_w.iterrows():
        wlon, wlat = float(r["lon"]), float(r["lat"])
        cos_p = math.cos(math.radians(wlat))
        dists = np.hypot((alons - wlon) * cos_p, alats - wlat)
        j_near = int(np.argmin(dists))
        d_near = float(dists[j_near])
        b5_id = str(r["hybas_lev05_id"])

        if d_near <= 0.60:
            # Inverse-distance average over up to 3 Caravan catchments within 0.60 deg (~0.25 deg local resolution)
            k3 = np.argsort(dists)[:3]
            k3 = [k for k in k3 if dists[k] <= 0.60]
            wts = np.array([1.0 / max(dists[k], 0.05) ** 2 for k in k3], dtype=np.float64)
            wts /= wts.sum()
            spei_w[i] = np.tensordot(wts, spei_a[k3], axes=(0, 0))
            gpp_gosif_w[i] = np.tensordot(wts, gpp_a[k3], axes=(0, 0))
            nirv_w[i] = np.tensordot(wts, nirv_a[k3], axes=(0, 0))
            et_gleam_w[i] = np.tensordot(wts, et_a[k3], axes=(0, 0))
            tp_w[i] = np.tensordot(wts, tp_a[k3], axes=(0, 0))
            t2_w[i] = np.tensordot(wts, t2_a[k3], axes=(0, 0))
            vp_w[i] = np.tensordot(wts, vp_a[k3], axes=(0, 0))
            pet_w[i] = np.tensordot(wts, pet_a[k3], axes=(0, 0))
        elif b5_id in b5_map:
            jb = b5_map[b5_id]
            spei_w[i] = spei_b[jb]
            gpp_gosif_w[i] = gpp_b[jb]
            nirv_w[i] = nirv_b[jb]
            et_gleam_w[i] = et_b[jb]
            tp_w[i] = tp_b[jb]
            t2_w[i] = t2_b[jb]
            vp_w[i] = vp_b[jb]
            pet_w[i] = pet_b[jb]
        else:
            spei_w[i] = spei_a[j_near]
            gpp_gosif_w[i] = gpp_a[j_near]
            nirv_w[i] = nirv_a[j_near]
            et_gleam_w[i] = et_a[j_near]
            tp_w[i] = tp_a[j_near]
            t2_w[i] = t2_a[j_near]
            vp_w[i] = vp_a[j_near]
            pet_w[i] = pet_a[j_near]

        # Override meteorology & PML-v2 with exact 0.25-deg well-collar GEE pixel inside CONUS!
        if CONUS_WEST <= wlon < CONUS_EAST and CONUS_SOUTH < wlat <= CONUS_NORTH:
            c_idx = min(max(int((wlon - CONUS_WEST) / CELL_DEG), 0), CONUS_NLON - 1)
            r_idx = min(max(int((CONUS_NORTH - wlat) / CELL_DEG), 0), CONUS_NLAT - 1)
            p_px = conus_cube["tp_mm"][:, r_idx, c_idx]
            if np.isfinite(p_px).sum() >= 240:
                tp_w[i] = p_px
                t2_w[i] = conus_cube["t2m_c"][:, r_idx, c_idx]
                vp_w[i] = conus_cube["vpd_kpa"][:, r_idx, c_idx]
                pet_w[i] = conus_cube["pet_oudin_mm"][:, r_idx, c_idx]
            gp_px = conus_cube["gpp_pml"][:, r_idx, c_idx]
            ec_px = conus_cube["ec_pml_mm"][:, r_idx, c_idx]
            if np.isfinite(ec_px).sum() >= 200:
                gpp_pml_w[i] = gp_px
                ec_pml_w[i] = ec_px

    # Compute exact well-collar zero-PET Gringorten SPI-3 and empirical Gringorten SPEI-3 (P - PET_oudin)
    spi3_w = compute_gringorten_spi_matrix(tp_w, 3, TIME_2000_2024)
    wb_w = tp_w - pet_w
    spei3_collar = compute_gringorten_spi_matrix(wb_w, 3, TIME_2000_2024)
    # Use exact 0.25-deg well-collar SPEI-3 where valid, otherwise Panel A/B SPEI-3
    has_collar = np.isfinite(spei3_collar).sum(axis=1) >= 240
    spei_use = np.where(has_collar[:, None], spei3_collar, spei_w)

    # Climate aridity AI = mean(P) / mean(PET)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p_ann = np.nanmean(tp_w, axis=1) * 12.0
        pet_ann = np.nanmean(pet_w, axis=1) * 12.0
        ai_w = np.where(pet_ann > 10.0, p_ann / pet_ann, np.nan)
    meta_w["ai_oudin"] = ai_w
    meta_w["mean_t2m_c"] = np.nanmean(t2_w, axis=1)

    # Linear trend of physical water table elevation (m / yr) over 2000-2024
    x_yr = np.arange(N_MO, dtype=np.float64) / 12.0
    trends_m_yr = np.full(n_w, np.nan, dtype=np.float64)
    for i in range(n_w):
        yi = wt_mat[i].astype(np.float64)
        fin = np.isfinite(yi)
        if int(fin.sum()) >= 120:
            xc = x_yr[fin] - x_yr[fin].mean()
            yc = yi[fin] - yi[fin].mean()
            trends_m_yr[i] = float(np.dot(xc, yc) / np.dot(xc, xc))
    meta_w["wt_trend_m_per_yr"] = trends_m_yr
    meta_w.to_csv(WELL_META_OUT, index=False)

    # Standardize anomalies
    z_well, dh_phys_m = compute_detrended_z_and_phys_anom(wt_mat, TIME_2000_2024, min_valid_mo=120)
    z_gpp, _ = compute_detrended_z_and_phys_anom(gpp_gosif_w, TIME_2000_2024, min_valid_mo=120)
    z_nirv, _ = compute_detrended_z_and_phys_anom(nirv_w, TIME_2000_2024, min_valid_mo=120)
    z_gpp_pml, _ = compute_detrended_z_and_phys_anom(gpp_pml_w, TIME_2000_2024, min_valid_mo=120)

    # =========================================================================
    # MANDATORY PHYSICAL SIGN SELF-CHECK
    # =========================================================================
    well_spi_corrs = []
    for i in range(n_w):
        ok = np.isfinite(z_well[i]) & np.isfinite(spi3_w[i])
        if int(ok.sum()) >= 80:
            r_c = float(np.corrcoef(z_well[i, ok], spi3_w[i, ok])[0, 1])
            if np.isfinite(r_c):
                well_spi_corrs.append(r_c)
    mean_r_spi = float(np.mean(well_spi_corrs))
    pct_pos_r_spi = float(np.mean(np.array(well_spi_corrs) > 0.0) * 100.0)
    logger.info(
        "[SIGN SELF-CHECK] Borehole z_well vs zero-PET SPI-3 across %d wells: mean r = %+.3f (%.1f%% positive)!",
        len(well_spi_corrs),
        mean_r_spi,
        pct_pos_r_spi,
    )
    assert mean_r_spi > 0.10 and pct_pos_r_spi > 70.0, (
        f"CRITICAL SIGN ERROR: z_well vs SPI-3 mean r = {mean_r_spi:.3f} must be strongly positive!"
    )

    qc_rows = [
        {
            "total_qualified_wells": n_w,
            "n_natural_aquifer_wells": int((meta_w["well_class"] == "Natural_Aquifer_Wells").sum()),
            "n_irrigated_regulated_wells": int((meta_w["well_class"] == "Irrigated_Regulated_Wells").sum()),
            "n_high_irrigation_wells_IRE_ge_5": int(meta_w["is_high_irrigation"].sum()),
            "n_clusters_5deg": int(meta_w["cluster_5deg"].nunique()),
            "median_valid_months": float(meta_w["n_valid_months_2000_2024"].median()),
            "median_depth_below_surface_m": float(meta_w["mean_depth_m"].median()),
            "sign_check_mean_r_zwell_vs_SPI3": mean_r_spi,
            "sign_check_pct_positive_r_SPI3": pct_pos_r_spi,
            "mean_wt_trend_natural_m_yr": float(meta_w.loc[meta_w["well_class"] == "Natural_Aquifer_Wells", "wt_trend_m_per_yr"].mean()),
            "mean_wt_trend_irrigated_m_yr": float(meta_w.loc[meta_w["well_class"] == "Irrigated_Regulated_Wells", "wt_trend_m_per_yr"].mean()),
        }
    ]
    pd.DataFrame(qc_rows).to_csv(OUT_PHASE5 / "mod1_well_sign_and_sample_qc.csv", index=False)

    # Calendar-month climatologies for H2 partitioning anomalies (for Module 2 reuse!)
    months_1d = TIME_2000_2024.month.to_numpy(dtype=np.int32)
    et_p_clim = np.full((n_w, 12), np.nan, dtype=np.float64)
    ec_p_clim = np.full((n_w, 12), np.nan, dtype=np.float64)
    gpp_p_clim = np.full((n_w, 12), np.nan, dtype=np.float64)
    pet_clim = np.full((n_w, 12), np.nan, dtype=np.float64)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i in range(n_w):
            for mo in range(1, 13):
                m_mask = months_1d == mo
                # 3-month rolling climatology starting at month mo
                idxs = [t for t in np.where(m_mask)[0] if t + 2 < N_MO]
                if len(idxs) >= 5:
                    p3s = np.array([np.sum(tp_w[i, t : t + 3]) for t in idxs])
                    et3s = np.array([np.sum(et_gleam_w[i, t : t + 3]) for t in idxs])
                    ec3s = np.array([np.sum(ec_pml_w[i, t : t + 3]) for t in idxs])
                    gp3s = np.array([np.sum(gpp_gosif_w[i, t : t + 3]) for t in idxs])
                    pe3s = np.array([np.sum(pet_w[i, t : t + 3]) for t in idxs])
                    okp = np.isfinite(p3s) & (p3s >= 15.0)
                    if okp.sum() >= 4:
                        et_p_clim[i, mo - 1] = float(np.nanmean(et3s[okp] / p3s[okp]))
                        ec_p_clim[i, mo - 1] = float(np.nanmean(ec3s[okp] / p3s[okp]))
                        gpp_p_clim[i, mo - 1] = float(np.nanmean(gp3s[okp] / p3s[okp]))
                    pet_clim[i, mo - 1] = float(np.nanmean(pe3s))

    # Active growing-season mask per well: months where climatological GOSIF GPP >= 25% of annual peak AND climatological T2m > 0 C
    gs_mask = np.zeros((n_w, 12), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i in range(n_w):
            g_m = np.array([np.nanmean(gpp_gosif_w[i, months_1d == mo]) for mo in range(1, 13)])
            t_m = np.array([np.nanmean(t2_w[i, months_1d == mo]) for mo in range(1, 13)])
            if np.isfinite(g_m).any():
                g_pk = float(np.nanmax(g_m))
                gs_mask[i] = (g_m >= 0.25 * g_pk) & (t_m > 0.0)

    # =========================================================================
    # EXTRACT BOREHOLE DROUGHT-REWETTING EVENTS (SPEI-3 primary + Zero-PET SPI-3)
    # =========================================================================
    ev_rows: List[Dict[str, object]] = []
    tau_vec = np.arange(-6, 19, dtype=np.int32)
    traj_acc: Dict[str, Dict[str, List[np.ndarray]]] = {
        wc: {"gpp": [], "nirv": [], "z_well": [], "dh_m": []}
        for wc in ["Natural_Aquifer_Wells", "Irrigated_Regulated_Wells"]
    }

    for trig_name, trig_mat, pk_th in [("SPEI3", spei_use, -1.5), ("SPI3_zeroPET", spi3_w, -1.28)]:
        for i, r in meta_w.iterrows():
            ai_i = float(r["ai_oudin"])
            if not np.isfinite(ai_i) or ai_i < 0.20:
                continue
            eps = identify_severe_droughts(trig_mat[i], peak_thresh=pk_th)
            for e_idx, ep in enumerate(eps):
                ts = int(ep["t_start"])
                te = int(ep["t_end"])
                kav = int(ep["k_avail"])
                if kav < 3 or te < 2 or te + 6 >= N_MO:
                    continue

                # Require drought suppression (<0 SD during [ts, te]) for paired lag tracking
                zw_seg = z_well[i, ts : te + 1]
                zg_seg = z_gpp[i, ts : te + 1]
                zn_seg = z_nirv[i, ts : te + 1]
                zp_seg = z_gpp_pml[i, ts : te + 1]
                w_sup = np.isfinite(zw_seg).any() and float(np.nanmin(zw_seg)) < 0.0
                g_sup = np.isfinite(zg_seg).any() and float(np.nanmin(zg_seg)) < 0.0
                n_sup = np.isfinite(zn_seg).any() and float(np.nanmin(zn_seg)) < 0.0
                p_sup = np.isfinite(zp_seg).any() and float(np.nanmin(zp_seg)) < 0.0

                tw_00 = lag_discrete_all00(z_well[i], te, kav) if w_sup else np.nan
                tw_st = lag_submonthly_interp(z_well[i], te, kav) if w_sup else np.nan
                tw_s2 = lag_sustained_2m(z_well[i], te, kav) if w_sup else np.nan

                tg_00 = lag_discrete_all00(z_gpp[i], te, kav) if g_sup else np.nan
                tg_st = lag_submonthly_interp(z_gpp[i], te, kav) if g_sup else np.nan
                tg_s2 = lag_sustained_2m(z_gpp[i], te, kav) if g_sup else np.nan

                tn_00 = lag_discrete_all00(z_nirv[i], te, kav) if n_sup else np.nan
                tn_st = lag_submonthly_interp(z_nirv[i], te, kav) if n_sup else np.nan

                tpml_00 = lag_discrete_all00(z_gpp_pml[i], te, kav) if p_sup else np.nan

                # Physical water-table anomaly (metres) and z_well at t = T_green (when canopy declares recovery!)
                zw_at_tg, dh_at_tg = np.nan, np.nan
                if np.isfinite(tg_00):
                    t_rec = te + int(round(tg_00))
                    if t_rec < N_MO:
                        zw_at_tg = float(z_well[i, t_rec])
                        dh_at_tg = float(dh_phys_m[i, t_rec])

                # Post +1m, +3m, +6m status
                def _at_k(arr: np.ndarray, k_off: int) -> float:
                    return float(arr[te + k_off]) if (te + k_off < N_MO and k_off <= kav) else np.nan

                # 6-month cumulative borehole deficit (SD*mo and m*mo)
                zw_1_6 = z_well[i, te + 1 : min(te + 7, te + kav + 1)]
                dh_1_6 = dh_phys_m[i, te + 1 : min(te + 7, te + kav + 1)]
                def6_sd = float(np.sum(np.maximum(0.0, -zw_1_6[np.isfinite(zw_1_6)]))) if (len(zw_1_6) == 6 and np.isfinite(zw_1_6).sum() >= 5) else np.nan
                def6_m_mo = float(np.sum(np.maximum(0.0, -dh_1_6[np.isfinite(dh_1_6)]))) if (len(dh_1_6) == 6 and np.isfinite(dh_1_6).sum() >= 5) else np.nan

                # Post 1-3m & 1-6m forcing and partitioning predictors (for Module 2!)
                p13 = float(np.sum(tp_w[i, te + 1 : te + 4])) if np.all(np.isfinite(tp_w[i, te + 1 : te + 4])) else np.nan
                p16 = float(np.sum(tp_w[i, te + 1 : te + 7])) if np.all(np.isfinite(tp_w[i, te + 1 : te + 7])) else np.nan
                vpd13 = float(np.mean(vp_w[i, te + 1 : te + 4])) if np.all(np.isfinite(vp_w[i, te + 1 : te + 4])) else np.nan
                pet13 = float(np.sum(pet_w[i, te + 1 : te + 4])) if np.all(np.isfinite(pet_w[i, te + 1 : te + 4])) else np.nan
                et13 = float(np.sum(et_gleam_w[i, te + 1 : te + 4])) if np.all(np.isfinite(et_gleam_w[i, te + 1 : te + 4])) else np.nan
                ec13 = float(np.sum(ec_pml_w[i, te + 1 : te + 4])) if np.all(np.isfinite(ec_pml_w[i, te + 1 : te + 4])) else np.nan
                gp13 = float(np.sum(gpp_gosif_w[i, te + 1 : te + 4])) if np.all(np.isfinite(gpp_gosif_w[i, te + 1 : te + 4])) else np.nan

                mo1 = int(TIME_2000_2024[te + 1].month)
                d_et_p = (et13 / p13 - et_p_clim[i, mo1 - 1]) if (np.isfinite(p13) and p13 > 5.0 and np.isfinite(et13) and np.isfinite(et_p_clim[i, mo1 - 1])) else np.nan
                d_ec_p = (ec13 / p13 - ec_p_clim[i, mo1 - 1]) if (np.isfinite(p13) and p13 > 5.0 and np.isfinite(ec13) and np.isfinite(ec_p_clim[i, mo1 - 1])) else np.nan
                d_gp_p = (gp13 / p13 - gpp_p_clim[i, mo1 - 1]) if (np.isfinite(p13) and p13 > 5.0 and np.isfinite(gp13) and np.isfinite(gpp_p_clim[i, mo1 - 1])) else np.nan
                pet_anom13 = (pet13 - pet_clim[i, mo1 - 1]) if (np.isfinite(pet13) and np.isfinite(pet_clim[i, mo1 - 1])) else np.nan

                t_end_mo = int(TIME_2000_2024[te].month)
                is_gs_term = int(gs_mask[i, t_end_mo - 1] and np.isfinite(t2_w[i, te]) and float(t2_w[i, te]) > 0.0)

                ev_rows.append(
                    {
                        "trigger_index": trig_name,
                        "well_id": r["well_id"],
                        "event_id": f"{r['well_id']}_{trig_name}_{e_idx+1}",
                        "state_name": r["state_name"],
                        "lon": float(r["lon"]),
                        "lat": float(r["lat"]),
                        "cluster_5deg": r["cluster_5deg"],
                        "hybas_lev06_id": r["hybas_lev06_id"],
                        "hybas_lev05_id": r["hybas_lev05_id"],
                        "well_class": r["well_class"],
                        "is_high_irrigation": int(r["is_high_irrigation"]),
                        "ai_oudin": ai_i,
                        "dor_pct": float(r["dor_pct"]) if np.isfinite(r["dor_pct"]) else np.nan,
                        "ire_pct": float(r["ire_pct"]) if np.isfinite(r["ire_pct"]) else np.nan,
                        "crp_pct": float(r["crp_pct"]) if np.isfinite(r["crp_pct"]) else np.nan,
                        "for_pct": float(r["for_pct"]) if np.isfinite(r["for_pct"]) else np.nan,
                        "sand_pct": float(r["sand_pct"]) if np.isfinite(r["sand_pct"]) else np.nan,
                        "slope_deg": float(r["slope_deg"]) if np.isfinite(r["slope_deg"]) else np.nan,
                        "kar_pct": float(r["kar_pct"]) if np.isfinite(r["kar_pct"]) else np.nan,
                        "mean_depth_m": float(r["mean_depth_m"]),
                        "t_start_date": TIME_2000_2024[ts].strftime("%Y-%m-%d"),
                        "t_end_date": TIME_2000_2024[te].strftime("%Y-%m-%d"),
                        "t_end_year": int(TIME_2000_2024[te].year),
                        "t_end_month": t_end_mo,
                        "is_gs_terminated": is_gs_term,
                        "drought_duration_mo": int(ep["duration_mo"]),
                        "spei_min": float(ep["idx_min"]),
                        "avail_post_mo": kav,
                        "P_post_1_3m": p13,
                        "P_post_1_6m": p16,
                        "VPD_post_1_3m": vpd13,
                        "PET_post_1_3m": pet13,
                        "PET_anom_1_3m": pet_anom13,
                        "Et_post_1_3m": et13,
                        "Ec_pml_post_1_3m": ec13,
                        "Delta_Et_P_1_3m": d_et_p,
                        "Delta_Ec_P_1_3m": d_ec_p,
                        "Delta_GPP_P_1_3m": d_gp_p,
                        "z_well_pre_tend": float(z_well[i, te - 1]) if te >= 1 else np.nan,
                        "T_well_all_00": tw_00,
                        "T_well_Tstar": tw_st,
                        "T_well_sust2m": tw_s2,
                        "T_green_gpp_all_00": tg_00,
                        "T_green_gpp_Tstar": tg_st,
                        "T_green_gpp_sust2m": tg_s2,
                        "T_green_nirv_all_00": tn_00,
                        "T_green_nirv_Tstar": tn_st,
                        "T_green_pml_all_00": tpml_00,
                        "Delta_T_well_gpp_all_00": tw_00 - tg_00 if (np.isfinite(tw_00) and np.isfinite(tg_00)) else np.nan,
                        "Delta_T_well_gpp_Tstar": tw_st - tg_st if (np.isfinite(tw_st) and np.isfinite(tg_st)) else np.nan,
                        "Delta_T_well_gpp_sust2m": tw_s2 - tg_s2 if (np.isfinite(tw_s2) and np.isfinite(tg_s2)) else np.nan,
                        "Delta_T_well_nirv_all_00": tw_00 - tn_00 if (np.isfinite(tw_00) and np.isfinite(tn_00)) else np.nan,
                        "Delta_T_well_nirv_Tstar": tw_st - tn_st if (np.isfinite(tw_st) and np.isfinite(tn_st)) else np.nan,
                        "Delta_T_well_pml_all_00": tw_00 - tpml_00 if (np.isfinite(tw_00) and np.isfinite(tpml_00)) else np.nan,
                        "z_well_at_Tgreen": zw_at_tg,
                        "Delta_h_m_at_Tgreen": dh_at_tg,
                        "Deficit_depth_m_at_Tgreen": max(0.0, -dh_at_tg) if np.isfinite(dh_at_tg) else np.nan,
                        "z_gpp_post1m": _at_k(z_gpp[i], 1),
                        "z_gpp_post3m": _at_k(z_gpp[i], 3),
                        "z_gpp_post6m": _at_k(z_gpp[i], 6),
                        "z_well_post1m": _at_k(z_well[i], 1),
                        "z_well_post3m": _at_k(z_well[i], 3),
                        "z_well_post6m": _at_k(z_well[i], 6),
                        "dh_m_post1m": _at_k(dh_phys_m[i], 1),
                        "dh_m_post3m": _at_k(dh_phys_m[i], 3),
                        "dh_m_post6m": _at_k(dh_phys_m[i], 6),
                        "Deficit_well_6m": def6_sd,
                        "Deficit_well_phys_m_mo_6m": def6_m_mo,
                    }
                )

                # Store composite trajectory (-6 .. +18 mo) for primary SPEI3
                if trig_name == "SPEI3" and te >= 6 and te + 18 < N_MO and kav >= 12:
                    wc_k = str(r["well_class"])
                    traj_acc[wc_k]["gpp"].append(z_gpp[i, te - 6 : te + 19].astype(np.float64))
                    traj_acc[wc_k]["nirv"].append(z_nirv[i, te - 6 : te + 19].astype(np.float64))
                    traj_acc[wc_k]["z_well"].append(z_well[i, te - 6 : te + 19].astype(np.float64))
                    traj_acc[wc_k]["dh_m"].append(dh_phys_m[i, te - 6 : te + 19].astype(np.float64))

    df_ev = pd.DataFrame(ev_rows)
    df_ev.to_csv(WELL_EVENTS_OUT, index=False)
    logger.info("Extracted %d borehole drought episodes -> %s", len(df_ev), WELL_EVENTS_OUT.name)

    # Save trajectories
    traj_rows = []
    for wc_k, d_acc in traj_acc.items():
        if not d_acc["z_well"]:
            continue
        for v_nm, arr_list in d_acc.items():
            mat_tr = np.vstack(arr_list)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mu_tr = np.nanmean(mat_tr, axis=0)
                cnt_tr = np.isfinite(mat_tr).sum(axis=0)
                se_tr = np.nanstd(mat_tr, axis=0, ddof=1) / np.sqrt(np.maximum(cnt_tr, 1))
            for k_t, tau in enumerate(tau_vec):
                traj_rows.append(
                    {
                        "well_class": wc_k,
                        "variable": v_nm,
                        "tau_mo": int(tau),
                        "n_events": int(cnt_tr[k_t]),
                        "mean": float(mu_tr[k_t]),
                        "se_naive": float(se_tr[k_t]),
                    }
                )
    pd.DataFrame(traj_rows).to_csv(OUT_PHASE5 / "mod1_well_trajectories.csv", index=False)

    # =========================================================================
    # TEST 1A: SYMMETRIC-CLOCK BOREHOLE RECOVERY LAGS & FALSE RELIEF
    # =========================================================================
    lag_rows = []
    for trig_k in ["SPEI3", "SPI3_zeroPET"]:
        sub_tr = df_ev[df_ev["trigger_index"] == trig_k]
        for st_name, st_mask in [
            ("Natural_Aquifer_Wells", sub_tr["well_class"] == "Natural_Aquifer_Wells"),
            ("Irrigated_Regulated_Wells", sub_tr["well_class"] == "Irrigated_Regulated_Wells"),
            ("High_Irrigation_IRE_ge_5", sub_tr["is_high_irrigation"] == 1),
            ("All_Qualified_Wells", pd.Series(True, index=sub_tr.index)),
        ]:
            d_st = sub_tr[st_mask].copy()
            for spec_nm, tg_c, tw_c, dt_c, gs_only, eq_wt in [
                ("all_00_EventPooled_GPP", "T_green_gpp_all_00", "T_well_all_00", "Delta_T_well_gpp_all_00", False, False),
                ("all_00_Cluster5deg_EqWt_GPP", "T_green_gpp_all_00", "T_well_all_00", "Delta_T_well_gpp_all_00", False, True),
                ("GS_terminated_EventPooled_GPP", "T_green_gpp_all_00", "T_well_all_00", "Delta_T_well_gpp_all_00", True, False),
                ("sustained_2m_EventPooled_GPP", "T_green_gpp_sust2m", "T_well_sust2m", "Delta_T_well_gpp_sust2m", False, False),
                ("submonthly_Tstar_EventPooled_GPP", "T_green_gpp_Tstar", "T_well_Tstar", "Delta_T_well_gpp_Tstar", False, False),
                ("all_00_EventPooled_NIRv", "T_green_nirv_all_00", "T_well_all_00", "Delta_T_well_nirv_all_00", False, False),
                ("submonthly_Tstar_EventPooled_NIRv", "T_green_nirv_Tstar", "T_well_Tstar", "Delta_T_well_nirv_Tstar", False, False),
                ("all_00_EventPooled_PML_CollarGPP", "T_green_pml_all_00", "T_well_all_00", "Delta_T_well_pml_all_00", False, False),
            ]:
                d_sp = d_st[d_st["is_gs_terminated"] == 1].copy() if gs_only else d_st.copy()
                d_sp = d_sp[np.isfinite(d_sp[dt_c]) & np.isfinite(d_sp[tg_c]) & np.isfinite(d_sp[tw_c])].copy()
                if len(d_sp) < 15:
                    continue
                if not eq_wt:
                    res = cluster_mean_test(d_sp, dt_c, unit_col="well_id", cluster_col="cluster_5deg")
                    if res is None:
                        continue
                    tg_m = float(d_sp[tg_c].mean())
                    tw_m = float(d_sp[tw_c].mean())
                else:
                    w_m = d_sp.groupby(["cluster_5deg", "well_id"], as_index=False)[[dt_c, tg_c, tw_c]].mean()
                    c_m = w_m.groupby("cluster_5deg", as_index=False)[[dt_c, tg_c, tw_c]].mean()
                    if len(c_m) < 5:
                        continue
                    c_m["well_id"] = c_m["cluster_5deg"]
                    res = cluster_mean_test(c_m, dt_c, unit_col="well_id", cluster_col="cluster_5deg", min_obs=5)
                    if res is None:
                        continue
                    res["n_obs"] = len(d_sp)
                    res["n_units"] = int(d_sp["well_id"].nunique())
                    tg_m = float(c_m[tg_c].mean())
                    tw_m = float(c_m[tw_c].mean())

                lag_rows.append(
                    {
                        "trigger_index": trig_k,
                        "stratum": st_name,
                        "spec": spec_nm,
                        "n_paired_events": res["n_obs"],
                        "n_wells": res["n_units"],
                        "n_clusters_5deg": res["n_clusters_5deg"],
                        "mean_T_green_mo": tg_m,
                        "mean_T_well_mo": tw_m,
                        "mean_Delta_T_well_mo": res["mean"],
                        "se_cl5_mo": res["se_cl5"],
                        "t_cl5": res["t_cl5"],
                        "p_cl5": res["p_cl5"],
                        "median_lag_mo": res["median"],
                        "p75_lag_mo": res["p75"],
                        "p90_lag_mo": res["p90"],
                        "pct_pos_events": res["pct_pos"],
                    }
                )
    pd.DataFrame(lag_rows).to_csv(OUT_PHASE5 / "mod1_well_h1_recovery_lags.csv", index=False)

    # Conditional false-relief probabilities & actual physical water-table deficit depth (metres!)
    prob_rows = []
    ev_spei = df_ev[df_ev["trigger_index"] == "SPEI3"].copy()
    for st_name, st_mask in [
        ("Natural_Aquifer_Wells", ev_spei["well_class"] == "Natural_Aquifer_Wells"),
        ("Irrigated_Regulated_Wells", ev_spei["well_class"] == "Irrigated_Regulated_Wells"),
        ("High_Irrigation_IRE_ge_5", ev_spei["is_high_irrigation"] == 1),
        ("All_Qualified_Wells", pd.Series(True, index=ev_spei.index)),
    ]:
        d_st = ev_spei[st_mask].copy()
        for mom_nm, cond_mask, zw_col, dh_col in [
            ("at_T_green", np.isfinite(d_st["T_green_gpp_all_00"]) & np.isfinite(d_st["z_well_at_Tgreen"]), "z_well_at_Tgreen", "Delta_h_m_at_Tgreen"),
            ("post_1m_given_green_ge0", (d_st["z_gpp_post1m"] >= 0.0) & np.isfinite(d_st["z_well_post1m"]), "z_well_post1m", "dh_m_post1m"),
            ("post_3m_given_green_ge0", (d_st["z_gpp_post3m"] >= 0.0) & np.isfinite(d_st["z_well_post3m"]), "z_well_post3m", "dh_m_post3m"),
            ("post_6m_given_green_ge0", (d_st["z_gpp_post6m"] >= 0.0) & np.isfinite(d_st["z_well_post6m"]), "z_well_post6m", "dh_m_post6m"),
        ]:
            sub_m = d_st[cond_mask].copy()
            if len(sub_m) < 15:
                continue
            sub_m["ind_lt0"] = (sub_m[zw_col] < 0.0).astype(float) * 100.0
            sub_m["ind_ltm05"] = (sub_m[zw_col] < -0.5).astype(float) * 100.0
            sub_m["def_depth_m"] = np.maximum(0.0, -sub_m[dh_col])

            r_p0 = cluster_mean_test(sub_m, "ind_lt0")
            r_p05 = cluster_mean_test(sub_m, "ind_ltm05")
            r_zw = cluster_mean_test(sub_m, zw_col)
            r_dh = cluster_mean_test(sub_m, dh_col)
            r_def = cluster_mean_test(sub_m, "def_depth_m")
            # Also physical depth among wells actually in deficit (<0 SD)
            sub_def_only = sub_m[sub_m[zw_col] < 0.0]
            mean_dh_among_def = float(sub_def_only[dh_col].mean()) if len(sub_def_only) > 0 else np.nan

            if r_p0 and r_dh and r_def:
                prob_rows.append(
                    {
                        "stratum": st_name,
                        "moment": mom_nm,
                        "n_cond_events": r_p0["n_obs"],
                        "n_wells": r_p0["n_units"],
                        "n_clusters_5deg": r_p0["n_clusters_5deg"],
                        "prob_well_lt0_pct": r_p0["mean"],
                        "se_prob_lt0_cl5": r_p0["se_cl5"],
                        "prob_well_ltm05_pct": r_p05["mean"] if r_p05 else np.nan,
                        "se_prob_ltm05_cl5": r_p05["se_cl5"] if r_p05 else np.nan,
                        "mean_z_well": r_zw["mean"] if r_zw else np.nan,
                        "p_z_well_cl5": r_zw["p_cl5"] if r_zw else np.nan,
                        "mean_Delta_h_m_all": r_dh["mean"],
                        "se_Delta_h_m_cl5": r_dh["se_cl5"],
                        "p_Delta_h_m_cl5": r_dh["p_cl5"],
                        "mean_deficit_depth_m_uncond": r_def["mean"],
                        "se_deficit_depth_m_cl5": r_def["se_cl5"],
                        "mean_Delta_h_m_among_deficit_wells": mean_dh_among_def,
                    }
                )
    pd.DataFrame(prob_rows).to_csv(OUT_PHASE5 / "mod1_well_conditional_false_relief.csv", index=False)

    # =========================================================================
    # TEST 1B: BOREHOLE VS. GRACE SATELLITE CROSS-CALIBRATION (Level-05 >= 3 wells)
    # =========================================================================
    # Standardize GRACE series across 2002-04..2024-12
    z_csr_b, _ = compute_detrended_z_and_phys_anom(csr_b, TIME_2000_2024, min_valid_mo=100)
    z_jpl_b, _ = compute_detrended_z_and_phys_anom(jpl_b, TIME_2000_2024, min_valid_mo=100)
    z_gwc_gld, _ = compute_detrended_z_and_phys_anom(gwsa_csr_gld, TIME_2000_2024, min_valid_mo=100)
    z_gwc_era, _ = compute_detrended_z_and_phys_anom(gwsa_csr_era, TIME_2000_2024, min_valid_mo=100)
    z_gwj_gld, _ = compute_detrended_z_and_phys_anom(gwsa_jpl_gld, TIME_2000_2024, min_valid_mo=100)
    z_gwj_era, _ = compute_detrended_z_and_phys_anom(gwsa_jpl_era, TIME_2000_2024, min_valid_mo=100)
    z_gwe4, _ = compute_detrended_z_and_phys_anom(gwsa_ens4, TIME_2000_2024, min_valid_mo=100)

    poly_counts = meta_w[meta_w["hybas_lev05_id"].isin(b5_map)].groupby("hybas_lev05_id")["well_id"].count()
    qual_polys = poly_counts[poly_counts >= 3].index.tolist()
    logger.info("Found %d Level-05 GRACE polygons containing >= 3 qualified USGS monitoring wells.", len(qual_polys))

    grace_products = [
        ("CSR_TWSA", z_csr_b),
        ("JPL_TWSA", z_jpl_b),
        ("GWSA_CSR_GLDAS", z_gwc_gld),
        ("GWSA_CSR_ERA5L", z_gwc_era),
        ("GWSA_JPL_GLDAS", z_gwj_gld),
        ("GWSA_JPL_ERA5L", z_gwj_era),
        ("GWSA_ENS4", z_gwe4),
    ]

    poly_corr_records = []
    poly_event_records = []

    for pid in qual_polys:
        jb = b5_map[pid]
        w_sub = meta_w[meta_w["hybas_lev05_id"] == pid]
        w_idxs = w_sub.index.to_numpy()
        cl_p = str(w_sub["cluster_5deg"].iloc[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            zw_poly = np.nanmean(z_well[w_idxs], axis=0)

        for pname, z_gmat in grace_products:
            zg_p = z_gmat[jb]
            ok = np.isfinite(zw_poly) & np.isfinite(zg_p)
            if int(ok.sum()) >= 60:
                pr, _ = stats.pearsonr(zw_poly[ok], zg_p[ok])
                sr, _ = stats.spearmanr(zw_poly[ok], zg_p[ok])
                poly_corr_records.append(
                    {
                        "hybas_lev05_id": pid,
                        "cluster_5deg": cl_p,
                        "n_wells_in_poly": len(w_idxs),
                        "grace_product": pname,
                        "n_overlap_months": int(ok.sum()),
                        "pearson_r": float(pr),
                        "spearman_rho": float(sr),
                    }
                )

        # Extract polygon-level severe droughts on spei_b[jb] (2002-04..2024-12)
        eps_p = identify_severe_droughts(spei_b[jb], peak_thresh=-1.5)
        for ep in eps_p:
            ts, te, kav = int(ep["t_start"]), int(ep["t_end"]), int(ep["k_avail"])
            # Exclude GRACE inter-mission gap (2017-07..2018-05 = indices 210..220)
            if TIME_2000_2024[te] < pd.Timestamp("2002-04-01") or kav < 4:
                continue
            if te <= 220 and te + min(kav, 18) >= 210:
                continue
            tw_p = lag_discrete_all00(zw_poly, te, kav)
            for pname, z_gmat in grace_products:
                tg_p = lag_discrete_all00(z_gmat[jb], te, kav)
                if np.isfinite(tw_p) and np.isfinite(tg_p):
                    poly_event_records.append(
                        {
                            "hybas_lev05_id": pid,
                            "cluster_5deg": cl_p,
                            "n_wells_in_poly": len(w_idxs),
                            "grace_product": pname,
                            "T_well_poly_mo": tw_p,
                            "T_grace_mo": tg_p,
                            "diff_GRACE_minus_Well_mo": tg_p - tw_p,
                        }
                    )

    df_pcorr = pd.DataFrame(poly_corr_records)
    df_pev = pd.DataFrame(poly_event_records)

    cc_summary = []
    for min_w in [3, 5]:
        for pname, _ in grace_products:
            sc = df_pcorr[(df_pcorr["grace_product"] == pname) & (df_pcorr["n_wells_in_poly"] >= min_w)].copy()
            se_ev = df_pev[(df_pev["grace_product"] == pname) & (df_pev["n_wells_in_poly"] >= min_w)].copy()
            if len(sc) < 5:
                continue
            rc = cluster_mean_test(sc, "pearson_r", unit_col="hybas_lev05_id", cluster_col="cluster_5deg", min_obs=5)
            rs = cluster_mean_test(sc, "spearman_rho", unit_col="hybas_lev05_id", cluster_col="cluster_5deg", min_obs=5)
            rd = cluster_mean_test(se_ev, "diff_GRACE_minus_Well_mo", unit_col="hybas_lev05_id", cluster_col="cluster_5deg", min_obs=8) if len(se_ev) >= 8 else None
            lag_r = float(np.corrcoef(se_ev["T_well_poly_mo"], se_ev["T_grace_mo"])[0, 1]) if len(se_ev) >= 8 else np.nan
            if rc:
                cc_summary.append(
                    {
                        "min_wells_threshold": f">={min_w}_wells",
                        "grace_product": pname,
                        "n_polygons": rc["n_units"],
                        "n_clusters_5deg": rc["n_clusters_5deg"],
                        "mean_ts_pearson_r": rc["mean"],
                        "se_pearson_r_cl5": rc["se_cl5"],
                        "p_pearson_r_cl5": rc["p_cl5"],
                        "median_ts_pearson_r": rc["median"],
                        "pct_positive_r": rc["pct_pos"],
                        "mean_ts_spearman_rho": rs["mean"] if rs else np.nan,
                        "n_paired_droughts": rd["n_obs"] if rd else 0,
                        "mean_T_well_poly_mo": float(se_ev["T_well_poly_mo"].mean()) if len(se_ev) else np.nan,
                        "mean_T_grace_mo": float(se_ev["T_grace_mo"].mean()) if len(se_ev) else np.nan,
                        "diff_T_grace_minus_well_mo": rd["mean"] if rd else np.nan,
                        "se_diff_lag_cl5": rd["se_cl5"] if rd else np.nan,
                        "p_diff_lag_cl5": rd["p_cl5"] if rd else np.nan,
                        "recovery_time_corr_r": lag_r,
                    }
                )
    pd.DataFrame(cc_summary).to_csv(OUT_PHASE5 / "mod1_well_vs_grace_crosscalib.csv", index=False)

    # =========================================================================
    # TEST 1C: NATURAL AQUIFER WELLS VS. IRRIGATED/PUMPED WELLS (STATIC & MULTI-DECADAL)
    # =========================================================================
    # Static spatial-FE (5x5 deg FE + hydroclimatic controls) comparing Irrigated/Regulated & High-Irrigation vs Natural
    stat_rows = []
    ev_s = ev_spei.copy()
    ev_s["treat_IrrReg"] = (ev_s["well_class"] == "Irrigated_Regulated_Wells").astype(float)
    ctrl_s = ["ai_oudin", "spei_min", "drought_duration_mo", "P_post_1_6m", "VPD_post_1_3m", "slope_deg", "kar_pct"]

    for treat_name, sub_df, t_col in [
        ("Irrigated_Regulated_vs_Natural", ev_s, "treat_IrrReg"),
        (
            "High_Irrigation_IRE5_vs_Natural",
            ev_s[(ev_s["well_class"] == "Natural_Aquifer_Wells") | (ev_s["is_high_irrigation"] == 1)].copy(),
            "is_high_irrigation",
        ),
    ]:
        for dep_c, dep_desc in [
            ("Delta_T_well_gpp_all_00", "Green-to-well lag Delta_T_well (GPP, mo)"),
            ("Delta_T_well_gpp_Tstar", "Sub-monthly lag Delta_T*_well (GPP, mo)"),
            ("T_well_all_00", "Borehole recovery time T_well (mo)"),
            ("Deficit_well_6m", "6-mo borehole deficit (SD*mo)"),
            ("Delta_h_m_at_Tgreen", "Physical water-table anomaly at T_green (m)"),
            ("Deficit_depth_m_at_Tgreen", "Physical deficit depth at T_green (m)"),
        ]:
            # Unadjusted difference (no spatial FE) and 5x5 deg spatial-FE controlled difference
            for spec_tag, fe_c, x_c in [
                ("Unadjusted_CrossSection", None, [t_col]),
                ("Spatial_5deg_FE_HydroControls", "cluster_5deg", [t_col] + ctrl_s),
            ]:
                m_res = fe_ols_cluster(sub_df, dep_c, x_c, cluster_col="cluster_5deg", fe_col=fe_c, min_obs=30)
                if m_res and t_col in m_res["coefs"]:
                    cf = m_res["coefs"][t_col]
                    stat_rows.append(
                        {
                            "contrast": treat_name,
                            "specification": spec_tag,
                            "dep_var": dep_c,
                            "dep_description": dep_desc,
                            "n_events": m_res["n_obs"],
                            "n_clusters_5deg": m_res["n_clusters_5deg"],
                            "beta_treat": cf["beta"],
                            "se_cl5": cf["se_cl5"],
                            "t_cl5": cf["t_cl5"],
                            "p_cl5": cf["p_cl5"],
                        }
                    )
    # Also well-level multi-year physical water-table trend dh/dt (m/yr)
    meta_tr = meta_w[np.isfinite(meta_w["wt_trend_m_per_yr"]) & np.isfinite(meta_w["ai_oudin"])].copy()
    meta_tr["treat_IrrReg"] = (meta_tr["well_class"] == "Irrigated_Regulated_Wells").astype(float)
    for t_nm, d_t, tc in [
        ("Irrigated_Regulated_vs_Natural", meta_tr, "treat_IrrReg"),
        (
            "High_Irrigation_IRE5_vs_Natural",
            meta_tr[(meta_tr["well_class"] == "Natural_Aquifer_Wells") | (meta_tr["is_high_irrigation"] == 1)].copy(),
            "is_high_irrigation",
        ),
    ]:
        mr = fe_ols_cluster(d_t, "wt_trend_m_per_yr", [tc, "ai_oudin"], cluster_col="cluster_5deg", fe_col="cluster_5deg", min_obs=30)
        if mr and tc in mr["coefs"]:
            cf = mr["coefs"][tc]
            stat_rows.append(
                {
                    "contrast": t_nm,
                    "specification": "Spatial_5deg_FE_WellLevel_25yr_Trend",
                    "dep_var": "wt_trend_m_per_yr",
                    "dep_description": "2000-2024 physical water-table trend dh/dt (m/yr)",
                    "n_events": mr["n_obs"],
                    "n_clusters_5deg": mr["n_clusters_5deg"],
                    "beta_treat": cf["beta"],
                    "se_cl5": cf["se_cl5"],
                    "t_cl5": cf["t_cl5"],
                    "p_cl5": cf["p_cl5"],
                }
            )
    pd.DataFrame(stat_rows).to_csv(OUT_PHASE5 / "mod1_well_natural_vs_irrigated_static.csv", index=False)

    # Multi-decadal 2001-2012 vs 2013-2024 under epoch_local_z
    years_1d = TIME_2000_2024.year.to_numpy(dtype=np.int32)
    ep1_mask = (years_1d >= 2001) & (years_1d <= 2012)
    ep2_mask = (years_1d >= 2013) & (years_1d <= 2024)

    zw_eploc = np.where(
        ep1_mask[None, :],
        compute_epoch_local_z(wt_mat, TIME_2000_2024, ep1_mask),
        np.where(ep2_mask[None, :], compute_epoch_local_z(wt_mat, TIME_2000_2024, ep2_mask), np.nan),
    )
    zg_eploc = np.where(
        ep1_mask[None, :],
        compute_epoch_local_z(gpp_gosif_w, TIME_2000_2024, ep1_mask),
        np.where(ep2_mask[None, :], compute_epoch_local_z(gpp_gosif_w, TIME_2000_2024, ep2_mask), np.nan),
    )

    ep_well_rows = []
    for i, r in meta_w.iterrows():
        ai_i = float(r["ai_oudin"])
        if not np.isfinite(ai_i) or ai_i < 0.20:
            continue
        # Require >= 48 valid well months in EACH epoch
        if int(np.isfinite(wt_mat[i, ep1_mask]).sum()) < 48 or int(np.isfinite(wt_mat[i, ep2_mask]).sum()) < 48:
            continue
        eps = identify_severe_droughts(spei_use[i], peak_thresh=-1.5)
        e1_dt, e2_dt, e1_tw, e2_tw, e1_df, e2_df, e1_sp, e2_sp = [], [], [], [], [], [], [], []
        for ep in eps:
            te, kav = int(ep["t_end"]), int(ep["k_avail"])
            yr_e = int(TIME_2000_2024[te].year)
            if kav < 3 or yr_e < 2001:
                continue
            tw_l = lag_discrete_all00(zw_eploc[i], te, kav)
            tg_l = lag_discrete_all00(zg_eploc[i], te, kav)
            zw6 = zw_eploc[i, te + 1 : min(te + 7, N_MO)]
            df_l = float(np.sum(np.maximum(0.0, -zw6[np.isfinite(zw6)]))) if np.isfinite(zw6).sum() >= 4 else np.nan
            if 2001 <= yr_e <= 2012:
                if np.isfinite(tw_l) and np.isfinite(tg_l):
                    e1_dt.append(tw_l - tg_l)
                    e1_tw.append(tw_l)
                if np.isfinite(df_l):
                    e1_df.append(df_l)
                e1_sp.append(float(ep["idx_min"]))
            elif 2013 <= yr_e <= 2024:
                if np.isfinite(tw_l) and np.isfinite(tg_l):
                    e2_dt.append(tw_l - tg_l)
                    e2_tw.append(tw_l)
                if np.isfinite(df_l):
                    e2_df.append(df_l)
                e2_sp.append(float(ep["idx_min"]))

        if not (e1_dt and e2_dt):
            continue

        ep_well_rows.append(
            {
                "well_id": r["well_id"],
                "cluster_5deg": r["cluster_5deg"],
                "well_class": r["well_class"],
                "is_high_irrigation": int(r["is_high_irrigation"]),
                "d_Delta_T_well_eploc": float(np.mean(e2_dt) - np.mean(e1_dt)),
                "d_T_well_eploc": float(np.mean(e2_tw) - np.mean(e1_tw)),
                "d_Deficit_well_eploc_6m": float(np.mean(e2_df) - np.mean(e1_df)) if (e1_df and e2_df) else np.nan,
                "d_wt_level_m": float(np.nanmean(wt_mat[i, ep2_mask]) - np.nanmean(wt_mat[i, ep1_mask])),
                "Delta_P": float(np.nanmean(tp_w[i, ep2_mask]) - np.nanmean(tp_w[i, ep1_mask])),
                "Delta_VPD": float(np.nanmean(vp_w[i, ep2_mask]) - np.nanmean(vp_w[i, ep1_mask])),
                "Delta_SPEI_min": float(np.mean(e2_sp) - np.mean(e1_sp)),
                "Delta_GPP": float(np.nanmean(gpp_gosif_w[i, ep2_mask]) - np.nanmean(gpp_gosif_w[i, ep1_mask])),
                "Delta_NIRv": float(np.nanmean(nirv_w[i, ep2_mask]) - np.nanmean(nirv_w[i, ep1_mask])),
                "Delta_Et": float(np.nanmean(et_gleam_w[i, ep2_mask]) - np.nanmean(et_gleam_w[i, ep1_mask])),
                "Delta_Ec_pml": float(np.nanmean(ec_pml_w[i, ep2_mask]) - np.nanmean(ec_pml_w[i, ep1_mask])),
            }
        )

    df_epw = pd.DataFrame(ep_well_rows)
    mdec_rows = []
    if len(df_epw) >= 30:
        for drv in ["Delta_GPP", "Delta_NIRv", "Delta_Et", "Delta_Ec_pml"]:
            sd_d = float(df_epw[drv].std(ddof=1))
            df_epw[f"{drv}_z"] = (df_epw[drv] - float(df_epw[drv].mean())) / (sd_d if sd_d > 1e-12 else 1.0)
            for grp_nm, grp_m in [
                ("Natural_Aquifer_Wells", df_epw["well_class"] == "Natural_Aquifer_Wells"),
                ("Irrigated_Regulated_Wells", df_epw["well_class"] == "Irrigated_Regulated_Wells"),
                ("High_Irrigation_IRE_ge_5", df_epw["is_high_irrigation"] == 1),
            ]:
                sub_g = df_epw[grp_m].copy()
                for dep_y in ["d_Delta_T_well_eploc", "d_T_well_eploc", "d_Deficit_well_eploc_6m", "d_wt_level_m"]:
                    res_m = fe_ols_cluster(
                        sub_g,
                        dep_y,
                        [f"{drv}_z", "Delta_P", "Delta_VPD", "Delta_SPEI_min"],
                        cluster_col="cluster_5deg",
                        fe_col=None,
                        min_obs=20,
                    )
                    if res_m and f"{drv}_z" in res_m["coefs"]:
                        cf = res_m["coefs"][f"{drv}_z"]
                        mdec_rows.append(
                            {
                                "model_type": "Subgroup_Slope",
                                "green_driver": drv,
                                "stratum": grp_nm,
                                "dep_var": dep_y,
                                "n_wells": res_m["n_obs"],
                                "n_clusters_5deg": res_m["n_clusters_5deg"],
                                "beta_per_sd_green": cf["beta"],
                                "se_cl5": cf["se_cl5"],
                                "beta_std": cf["beta_std"],
                                "t_cl5": cf["t_cl5"],
                                "p_cl5": cf["p_cl5"],
                            }
                        )
            # Pooled interaction: Irrigated_Regulated vs Natural
            df_int = df_epw.copy()
            df_int["is_irr"] = (df_int["well_class"] == "Irrigated_Regulated_Wells").astype(float)
            df_int["interact"] = df_int[f"{drv}_z"] * df_int["is_irr"]
            for dep_y in ["d_Delta_T_well_eploc", "d_T_well_eploc", "d_wt_level_m"]:
                res_i = fe_ols_cluster(
                    df_int,
                    dep_y,
                    [f"{drv}_z", "is_irr", "interact", "Delta_P", "Delta_VPD", "Delta_SPEI_min"],
                    cluster_col="cluster_5deg",
                    fe_col=None,
                    min_obs=30,
                )
                if res_i and "interact" in res_i["coefs"]:
                    cf = res_i["coefs"]["interact"]
                    mdec_rows.append(
                        {
                            "model_type": "Pooled_Interaction_IrrReg_vs_Natural",
                            "green_driver": drv,
                            "stratum": "Interact_IrrReg_x_Greening",
                            "dep_var": dep_y,
                            "n_wells": res_i["n_obs"],
                            "n_clusters_5deg": res_i["n_clusters_5deg"],
                            "beta_per_sd_green": cf["beta"],
                            "se_cl5": cf["se_cl5"],
                            "beta_std": cf["beta_std"],
                            "t_cl5": cf["t_cl5"],
                            "p_cl5": cf["p_cl5"],
                        }
                    )

    pd.DataFrame(mdec_rows).to_csv(OUT_PHASE5 / "mod1_well_multidecadal_epoch_local.csv", index=False)
    logger.info("Module 1 completed! Saved all 7 output CSVs to %s", OUT_PHASE5)


def main() -> None:
    logger = setup_logger()
    meta_w, df_pq = fetch_and_aggregate_usgs_boreholes(logger)
    conus_cube = fetch_conus_0p25_forcing_and_pml(logger)
    run_borehole_analyses(meta_w, df_pq, conus_cube, logger)


if __name__ == "__main__":
    main()
