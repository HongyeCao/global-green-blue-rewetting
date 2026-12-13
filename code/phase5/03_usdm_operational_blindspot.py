#!/usr/bin/env python3
"""
Phase 5 (Batch 5.1) — Module 3: Empirical Proof of Premature Drought Lifting in Official
U.S. Drought Monitor (USDM) Operational Declarations (2000–2024)
(`src/phase5/03_usdm_operational_blindspot.py`)

Strict Data Isolation:
  - Pulls official weekly county-level USDM area-percentage statistics (`None, D0, D1, D2, D3, D4`,
    `statisticsType=1`, `2000-01-01`..`2024-12-31`) across all 48 CONUS states + DC from:
      `https://usdmdataservices.unl.edu/api/CountyStatistics/GetDroughtSeverityStatisticsByAreaPercent`
  - Aggregates to monthly county series (`data/processed/usdm_county_monthly_2000_2024.parquet`)
    and performs exact county-FIPS spatial matching (area-weighted polygon overlay for Level-05
    GRACE & Caravan polygons; exact point-in-county join for USGS boreholes & ResOpsUS dams) across:
      1. CONUS Caravan Stream Gauges (`Q_obs`, perennial `Q_base`, `GOSIF GPP`, `MODIS NIRv`)
      2. CONUS USGS Groundwater Boreholes (`z_well`, physical `Delta_h_m`, `GOSIF GPP`, `MODIS NIRv`)
      3. CONUS ResOpsUS 241 Gauged Reservoirs (`Storage`, `Outflow`, `Inflow`, `GOSIF GPP`)
      4. CONUS HydroBASINS Level-05 GRACE Basins (`CSR TWSA`, `JPL TWSA`, 4-ensemble `GWSA`, `GPP`, `NIRv`)
  - Tests two official USDM severe-drought-to-lifting regimes (after `>= 2` consecutive months of
    `D2+D3+D4 >= 20%` or `DSCI >= 200`):
      (i)  Severe Drought Lifted (`D2-D4 < 5%`)
      (ii) Full Drought Lifted (`D1-D4 < 10%`)
    Quantifying canopy synchronization vs subsurface/reservoir deficit persistence at `t = t_lift_USDM`
    and `+3 months`, plus remaining months to true hydrological recovery after official USDM lifting
    (all with 5x5 deg spatial cluster-robust `SE_cl5`, `df = G - 1`, and two-sided `p_cl5`).

Outputs:
  - `data/processed/usdm_county_monthly_2000_2024.parquet`
  - `outputs/phase5/mod3_usdm_lifting_blindspot_summary.csv`
  - `outputs/phase5/mod3_usdm_trajectories_around_lift.csv`
"""

from __future__ import annotations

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

import geopandas as gpd
import netCDF4 as nc4
import numpy as np
import pandas as pd
import requests
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE5 = PROJECT_ROOT / "outputs" / "phase5"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase5_03_usdm_operational_blindspot.log"

USDM_PQ_OUT = PROC_DIR / "usdm_county_monthly_2000_2024.parquet"
COUNTIES_GEOJSON = RAW_DIR / "us_counties_fips.geojson"
COUNTIES_URL = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
USDM_API_URL = "https://usdmdataservices.unl.edu/api/CountyStatistics/GetDroughtSeverityStatisticsByAreaPercent"

CONUS_STATES = [
    "AL", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA",
    "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA",
    "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
    "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]

TIME_2000_2024 = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
N_MO = len(TIME_2000_2024)
MAX_REM_MONTHS = 24


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE5.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase5_mod3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def cluster_mean_test(
    df: pd.DataFrame,
    col: str,
    unit_col: str = "unit_id",
    cluster_col: str = "cluster_5deg",
    min_obs: int = 10,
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
        adj = n_cl / float(n_cl - 1)
        se = math.sqrt(max(adj * float(np.dot(S, S)) / float(n_obs * n_obs), 0.0))
        t_val = mu / se if se > 1e-14 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n_cl - 1)) if np.isfinite(t_val) else np.nan
    else:
        se = float(np.std(y, ddof=1) / math.sqrt(max(n_obs, 1)))
        t_val = mu / se if se > 1e-14 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=max(n_obs - 1, 1))) if np.isfinite(t_val) else np.nan

    return {
        "n_events": n_obs,
        "n_units": n_units,
        "n_clusters_5deg": n_cl,
        "mean": mu,
        "se_cl5": se,
        "t_cl5": t_val,
        "p_cl5": p_val,
        "median": float(np.median(y)),
        "p75": float(np.percentile(y, 75)),
    }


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
    return z_det


# =============================================================================
# STEP 1: FETCH 2000-2024 USDM WEEKLY COUNTY DATA & AGGREGATE TO MONTHLY
# =============================================================================
def fetch_usdm_county_monthly(logger: logging.Logger) -> pd.DataFrame:
    if USDM_PQ_OUT.exists():
        logger.info("Loading cached USDM county monthly dataset from %s ...", USDM_PQ_OUT.name)
        return pd.read_parquet(USDM_PQ_OUT)

    logger.info("Downloading 2000-2024 official weekly USDM statistics across 48 CONUS states + DC ...")

    def _fetch_state(st: str) -> Optional[pd.DataFrame]:
        url = f"{USDM_API_URL}?aoi={st}&startdate=1/1/2000&enddate=12/31/2024&statisticsType=1"
        for att in range(1, 5):
            txt = ""
            try:
                r = requests.get(url, headers={"User-Agent": "NatureWater-Research/1.0", "Accept": "text/csv, */*"}, timeout=60)
                if r.status_code == 200 and len(r.text) > 100:
                    txt = r.text
            except Exception:
                pass
            if not txt:
                proc = subprocess.run(
                    ["curl", "-sS", "-L", "--compressed", "--connect-timeout", "20", "--max-time", "90", url],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                if proc.returncode == 0 and len(proc.stdout) > 100:
                    txt = proc.stdout
            if txt and "FIPS" in txt[:200]:
                try:
                    df = pd.read_csv(io.StringIO(txt), dtype={"FIPS": str, "MapDate": str})
                    df["FIPS"] = df["FIPS"].str.strip().str.zfill(5)
                    for col in ["None", "D0", "D1", "D2", "D3", "D4"]:
                        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                    df["ym"] = df["MapDate"].str.slice(0, 4) + "-" + df["MapDate"].str.slice(4, 6) + "-01"
                    df = df[(df["ym"] >= "2000-01-01") & (df["ym"] <= "2024-12-01")].copy()
                    m_df = df.groupby(["FIPS", "State", "ym"], as_index=False)[["None", "D0", "D1", "D2", "D3", "D4"]].mean()
                    m_df["D2_D4_pct"] = m_df["D2"] + m_df["D3"] + m_df["D4"]
                    m_df["D1_D4_pct"] = m_df["D1"] + m_df["D2_D4_pct"]
                    m_df["DSCI"] = 1.0 * m_df["D0"] + 2.0 * m_df["D1"] + 3.0 * m_df["D2"] + 4.0 * m_df["D3"] + 5.0 * m_df["D4"]
                    return m_df
                except Exception:
                    pass
            time.sleep(1.5 * att)
        return None

    t0 = time.time()
    dfs: List[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for st_code, res in zip(CONUS_STATES, ex.map(_fetch_state, CONUS_STATES)):
            if res is not None and len(res) > 0:
                dfs.append(res)
            else:
                logger.warning("State %s returned empty USDM data!", st_code)

    usdm_mo = pd.concat(dfs, ignore_index=True)
    tot_sum = (usdm_mo["None"] + usdm_mo["D0"] + usdm_mo["D1_D4_pct"]).median()
    logger.info(
        "Fetched USDM monthly history for %d CONUS counties (%d county-months in %.1fs; area-sum median = %.2f%%).",
        usdm_mo["FIPS"].nunique(),
        len(usdm_mo),
        time.time() - t0,
        tot_sum,
    )
    usdm_mo.to_parquet(USDM_PQ_OUT, index=False, compression="snappy")
    return usdm_mo


def load_us_counties_gdf(logger: logging.Logger) -> gpd.GeoDataFrame:
    if not COUNTIES_GEOJSON.exists():
        logger.info("Downloading US 5-digit County FIPS boundary GeoJSON -> %s ...", COUNTIES_GEOJSON.name)
        r = requests.get(COUNTIES_URL, headers={"User-Agent": "NatureWater-Research/1.0"}, timeout=45)
        r.raise_for_status()
        COUNTIES_GEOJSON.write_bytes(r.content)
    gdf_c = gpd.read_file(COUNTIES_GEOJSON)
    if "id" in gdf_c.columns:
        gdf_c["FIPS"] = gdf_c["id"].astype(str).str.zfill(5)
    elif "GEO_ID" in gdf_c.columns:
        gdf_c["FIPS"] = gdf_c["GEO_ID"].astype(str).str[-5:].str.zfill(5)
    gdf_c = gdf_c[["FIPS", "geometry"]].dropna(subset=["FIPS", "geometry"]).copy()
    if gdf_c.crs is None:
        gdf_c = gdf_c.set_crs("EPSG:4326")
    else:
        gdf_c = gdf_c.to_crs("EPSG:4326")
    return gdf_c


# =============================================================================
# STEP 2: EXTRACT OFFICIAL USDM SEVERE-DROUGHT -> LIFTING EPISODES
# =============================================================================
def extract_usdm_lifting_episodes(
    d24_1d: np.ndarray,
    d14_1d: np.ndarray,
    dsci_1d: np.ndarray,
    lift_mode: str,
) -> List[Dict[str, int]]:
    """
    Identifies official USDM severe-drought-to-lifting cycles:
      - Enters severe drought when (D2_D4_pct >= 20% OR DSCI >= 200) for >= 2 consecutive months.
      - Official lifting month `t_lift` is the first subsequent month where:
          * lift_mode == 'Severe_Lifted_D2D4_lt5':  D2_D4_pct < 5.0%
          * lift_mode == 'Full_Lifted_D1D4_lt10':   D1_D4_pct < 10.0%
    """
    n_t = len(d24_1d)
    sev_cond = (d24_1d >= 20.0) | (dsci_1d >= 200.0)
    lift_cond = (d24_1d < 5.0) if lift_mode == "Severe_Lifted_D2D4_lt5" else (d14_1d < 10.0)

    episodes: List[Tuple[int, int]] = []
    t = 0
    while t < n_t - 2:
        if np.isfinite(d24_1d[t]) and np.isfinite(d24_1d[t + 1]) and sev_cond[t] and sev_cond[t + 1]:
            t_start = t
            k = t + 2
            t_lift = -1
            while k < n_t:
                if not np.isfinite(d24_1d[k]):
                    break
                if lift_cond[k]:
                    t_lift = k
                    break
                k += 1
            if t_lift < 0:
                break
            episodes.append((t_start, t_lift))
            t = t_lift + 1
        else:
            t += 1

    starts = np.array([e[0] for e in episodes], dtype=np.int32)
    out: List[Dict[str, int]] = []
    for ts, tl in episodes:
        nxt = starts[starts > tl]
        t_next = int(nxt[0]) if nxt.size > 0 else n_t
        out.append({"t_start": ts, "t_lift": tl, "k_avail": max(0, (t_next - 1) - tl)})
    return out


def remaining_months_to_recovery(z_1d: np.ndarray, t_lift: int, k_avail: int, max_cap: int = MAX_REM_MONTHS) -> float:
    """Months remaining from `t_lift` until `z_1d >= 0.0 SD` (0 if already >= 0 at `t_lift`)."""
    n_valid = 0
    for k in range(0, min(k_avail, max_cap) + 1):
        v = z_1d[t_lift + k]
        if np.isfinite(v):
            n_valid += 1
            if v >= 0.0:
                return float(k)
    if n_valid < 3:
        return np.nan
    if k_avail >= max_cap:
        return float(max_cap)
    return np.nan


def evaluate_tier_against_usdm(
    tier_name: str,
    unit_ids: List[str],
    clusters: List[str],
    regimes: List[str],
    d24_mat: np.ndarray,
    d14_mat: np.ndarray,
    dsci_mat: np.ndarray,
    z_gpp: np.ndarray,
    z_nirv: Optional[np.ndarray],
    blue_dict: Dict[str, np.ndarray],
    phys_well_dh: Optional[np.ndarray] = None,
) -> Tuple[List[dict], List[dict]]:
    summary_rows: List[dict] = []
    traj_rows: List[dict] = []
    tau_vec = np.arange(-6, 13, dtype=np.int32)

    for lift_mode in ["Severe_Lifted_D2D4_lt5", "Full_Lifted_D1D4_lt10"]:
        ev_records: List[dict] = []
        tr_store: Dict[str, List[np.ndarray]] = {"USDM_D2D4": [], "GPP": []}
        for bk in blue_dict:
            tr_store[bk] = []

        for i, (uid, cl5, reg) in enumerate(zip(unit_ids, clusters, regimes)):
            if np.isfinite(d24_mat[i]).sum() < 120:
                continue
            eps = extract_usdm_lifting_episodes(d24_mat[i], d14_mat[i], dsci_mat[i], lift_mode)
            for ep in eps:
                ts, tl, kav = ep["t_start"], ep["t_lift"], ep["k_avail"]
                if kav < 3 or tl >= N_MO:
                    continue

                zg0 = float(z_gpp[i, tl]) if np.isfinite(z_gpp[i, tl]) else np.nan
                zg3 = float(z_gpp[i, tl + 3]) if (tl + 3 < N_MO and kav >= 3 and np.isfinite(z_gpp[i, tl + 3])) else np.nan
                zn0 = float(z_nirv[i, tl]) if (z_nirv is not None and np.isfinite(z_nirv[i, tl])) else np.nan

                rec_base = {
                    "unit_id": uid,
                    "cluster_5deg": cl5,
                    "regime": reg,
                    "t_lift": tl,
                    "z_gpp_at_lift": zg0,
                    "gpp_rec0_pct": float(zg0 >= 0.0) * 100.0 if np.isfinite(zg0) else np.nan,
                    "gpp_near_norm_m025_pct": float(zg0 >= -0.25) * 100.0 if np.isfinite(zg0) else np.nan,
                    "nirv_rec0_pct": float(zn0 >= 0.0) * 100.0 if np.isfinite(zn0) else np.nan,
                    "gpp_rec_p3m_pct": float(zg3 >= 0.0) * 100.0 if np.isfinite(zg3) else np.nan,
                }

                for bk, bmat in blue_dict.items():
                    zb0 = float(bmat[i, tl]) if np.isfinite(bmat[i, tl]) else np.nan
                    zb3 = float(bmat[i, tl + 3]) if (tl + 3 < N_MO and kav >= 3 and np.isfinite(bmat[i, tl + 3])) else np.nan
                    # Require that blue water actually dropped below 0 during [ts..tl] to compute post-lift remaining lag
                    b_seg = bmat[i, ts : tl + 1]
                    b_sup = np.isfinite(b_seg).any() and float(np.nanmin(b_seg)) < 0.0
                    t_rem = remaining_months_to_recovery(bmat[i], tl, kav) if np.isfinite(zb0) else np.nan
                    t_rem_given_def = remaining_months_to_recovery(bmat[i], tl, kav) if (np.isfinite(zb0) and zb0 < 0.0) else np.nan

                    r_b = dict(rec_base)
                    r_b["blue_observable"] = bk
                    r_b["z_blue_at_lift"] = zb0
                    r_b["blue_def_lt0_at_lift_pct"] = float(zb0 < 0.0) * 100.0 if np.isfinite(zb0) else np.nan
                    r_b["blue_def_ltm05_at_lift_pct"] = float(zb0 < -0.5) * 100.0 if np.isfinite(zb0) else np.nan
                    r_b["blue_def_lt0_given_green_ok_pct"] = (
                        float(zb0 < 0.0) * 100.0 if (np.isfinite(zb0) and np.isfinite(zg0) and zg0 >= 0.0) else np.nan
                    )
                    r_b["blue_def_lt0_p3m_pct"] = float(zb3 < 0.0) * 100.0 if np.isfinite(zb3) else np.nan
                    r_b["blue_def_ltm05_p3m_pct"] = float(zb3 < -0.5) * 100.0 if np.isfinite(zb3) else np.nan
                    r_b["rem_lag_all_lifts_mo"] = t_rem if b_sup else np.nan
                    r_b["rem_lag_among_unrecovered_mo"] = t_rem_given_def
                    if phys_well_dh is not None:
                        dh0 = float(phys_well_dh[i, tl]) if np.isfinite(phys_well_dh[i, tl]) else np.nan
                        r_b["phys_dh_m_at_lift"] = dh0
                        r_b["phys_def_depth_m_at_lift"] = max(0.0, -dh0) if np.isfinite(dh0) else np.nan
                    ev_records.append(r_b)

                if tl >= 6 and tl + 12 < N_MO and kav >= 9:
                    tr_store["USDM_D2D4"].append(d24_mat[i, tl - 6 : tl + 13].astype(np.float64))
                    tr_store["GPP"].append(z_gpp[i, tl - 6 : tl + 13].astype(np.float64))
                    for bk, bmat in blue_dict.items():
                        tr_store[bk].append(bmat[i, tl - 6 : tl + 13].astype(np.float64))

        df_e = pd.DataFrame(ev_records)
        if df_e.empty:
            continue

        for bk in blue_dict:
            sub_b = df_e[df_e["blue_observable"] == bk]
            reg_slices = [("All_CONUS", pd.Series(True, index=sub_b.index))]
            for rg_u in sorted(sub_b["regime"].dropna().unique()):
                reg_slices.append((str(rg_u), sub_b["regime"] == rg_u))

            for rg_lbl, rg_m in reg_slices:
                d_s = sub_b[rg_m].copy()
                if len(d_s) < 12:
                    continue
                c_gp0 = cluster_mean_test(d_s, "gpp_rec0_pct")
                c_gp25 = cluster_mean_test(d_s, "gpp_near_norm_m025_pct")
                c_nv0 = cluster_mean_test(d_s, "nirv_rec0_pct") if d_s["nirv_rec0_pct"].notna().sum() >= 12 else None
                c_bd0 = cluster_mean_test(d_s, "blue_def_lt0_at_lift_pct")
                c_bd05 = cluster_mean_test(d_s, "blue_def_ltm05_at_lift_pct")
                c_bd_g = cluster_mean_test(d_s, "blue_def_lt0_given_green_ok_pct")
                c_bd3 = cluster_mean_test(d_s, "blue_def_lt0_p3m_pct")
                c_bd3_05 = cluster_mean_test(d_s, "blue_def_ltm05_p3m_pct")
                c_zb = cluster_mean_test(d_s, "z_blue_at_lift")
                c_rem = cluster_mean_test(d_s, "rem_lag_all_lifts_mo")
                c_rem_u = cluster_mean_test(d_s, "rem_lag_among_unrecovered_mo")
                c_dh = cluster_mean_test(d_s, "phys_dh_m_at_lift") if "phys_dh_m_at_lift" in d_s.columns else None

                if c_bd0 is None:
                    continue
                summary_rows.append(
                    {
                        "observational_tier": tier_name,
                        "usdm_lift_criterion": lift_mode,
                        "blue_observable": bk,
                        "regime_stratum": rg_lbl,
                        "n_lift_episodes": c_bd0["n_events"],
                        "n_units": c_bd0["n_units"],
                        "n_clusters_5deg": c_bd0["n_clusters_5deg"],
                        "gpp_recovered_ge0_at_lift_pct": c_gp0["mean"] if c_gp0 else np.nan,
                        "gpp_near_normal_gem025_at_lift_pct": c_gp25["mean"] if c_gp25 else np.nan,
                        "nirv_recovered_ge0_at_lift_pct": c_nv0["mean"] if c_nv0 else np.nan,
                        "blue_in_deficit_lt0_at_lift_pct": c_bd0["mean"],
                        "se_blue_lt0_at_lift_cl5": c_bd0["se_cl5"],
                        "blue_severe_deficit_ltm05_at_lift_pct": c_bd05["mean"] if c_bd05 else np.nan,
                        "se_blue_ltm05_at_lift_cl5": c_bd05["se_cl5"] if c_bd05 else np.nan,
                        "blue_deficit_given_green_ge0_at_lift_pct": c_bd_g["mean"] if c_bd_g else np.nan,
                        "blue_in_deficit_lt0_post3m_pct": c_bd3["mean"] if c_bd3 else np.nan,
                        "blue_severe_deficit_ltm05_post3m_pct": c_bd3_05["mean"] if c_bd3_05 else np.nan,
                        "mean_z_blue_at_lift": c_zb["mean"] if c_zb else np.nan,
                        "p_z_blue_lt0_cl5": c_zb["p_cl5"] if c_zb else np.nan,
                        "rem_lag_all_lifts_mean_mo": c_rem["mean"] if c_rem else np.nan,
                        "rem_lag_all_lifts_se_cl5": c_rem["se_cl5"] if c_rem else np.nan,
                        "rem_lag_all_lifts_p_cl5": c_rem["p_cl5"] if c_rem else np.nan,
                        "rem_lag_among_unrecovered_mean_mo": c_rem_u["mean"] if c_rem_u else np.nan,
                        "rem_lag_among_unrecovered_median_mo": c_rem_u["median"] if c_rem_u else np.nan,
                        "rem_lag_among_unrecovered_p75_mo": c_rem_u["p75"] if c_rem_u else np.nan,
                        "mean_phys_Delta_h_m_at_lift": c_dh["mean"] if c_dh else np.nan,
                        "p_phys_Delta_h_m_cl5": c_dh["p_cl5"] if c_dh else np.nan,
                    }
                )

        # Save trajectories around t = t_lift_USDM
        if tr_store["GPP"]:
            for vk, arrs in tr_store.items():
                if not arrs:
                    continue
                mat_v = np.vstack(arrs)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    mu_v = np.nanmean(mat_v, axis=0)
                    cnt_v = np.isfinite(mat_v).sum(axis=0)
                    se_v = np.nanstd(mat_v, axis=0, ddof=1) / np.sqrt(np.maximum(cnt_v, 1))
                for kt, tau in enumerate(tau_vec):
                    traj_rows.append(
                        {
                            "observational_tier": tier_name,
                            "usdm_lift_criterion": lift_mode,
                            "variable": vk,
                            "tau_from_usdm_lift_mo": int(tau),
                            "n_episodes": int(cnt_v[kt]),
                            "mean": float(mu_v[kt]),
                            "se": float(se_v[kt]),
                        }
                    )

    return summary_rows, traj_rows


def main() -> None:
    logger = setup_logger()
    usdm_mo = fetch_usdm_county_monthly(logger)
    gdf_cnty = load_us_counties_gdf(logger)

    date_cols = TIME_2000_2024.strftime("%Y-%m-%d").tolist()
    piv_d24 = usdm_mo.pivot(index="FIPS", columns="ym", values="D2_D4_pct").reindex(columns=date_cols)
    piv_d14 = usdm_mo.pivot(index="FIPS", columns="ym", values="D1_D4_pct").reindex(columns=date_cols)
    piv_dsc = usdm_mo.pivot(index="FIPS", columns="ym", values="DSCI").reindex(columns=date_cols)
    valid_fips = set(piv_d24.index)
    gdf_cnty = gdf_cnty[gdf_cnty["FIPS"].isin(valid_fips)].copy()

    def _points_to_usdm(lons: np.ndarray, lats: np.ndarray, ids: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = gpd.GeoDataFrame({"uid": ids}, geometry=gpd.points_from_xy(lons, lats), crs="EPSG:4326")
        sj = gpd.sjoin(pts, gdf_cnty, how="left", predicate="within").drop_duplicates(subset=["uid"])
        sj = pd.DataFrame({"uid": ids}).merge(sj[["uid", "FIPS"]], on="uid", how="left")
        matched = sj["FIPS"].isin(valid_fips).to_numpy()
        fips_list = sj["FIPS"].fillna("").tolist()
        n_u = len(ids)
        m24 = np.full((n_u, N_MO), np.nan, dtype=np.float32)
        m14 = np.full((n_u, N_MO), np.nan, dtype=np.float32)
        mds = np.full((n_u, N_MO), np.nan, dtype=np.float32)
        for idx_u, fp in enumerate(fips_list):
            if fp in valid_fips:
                m24[idx_u] = piv_d24.loc[fp].to_numpy(dtype=np.float32)
                m14[idx_u] = piv_d14.loc[fp].to_numpy(dtype=np.float32)
                mds[idx_u] = piv_dsc.loc[fp].to_numpy(dtype=np.float32)
        return matched, m24, m14, mds

    all_sum_rows: List[dict] = []
    all_tr_rows: List[dict] = []

    # -------------------------------------------------------------------------
    # TIER 1: CONUS CARAVAN STREAM GAUGES (Q_obs & Perennial Q_base)
    # -------------------------------------------------------------------------
    logger.info("Matching USDM to Tier 1: CONUS Caravan Stream Gauges ...")
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        a_ids = [str(x) for x in dsa.variables["basin_id"][:]]
        qobs_a = np.ma.filled(dsa.variables["Q_obs_mm"][:], np.nan).astype(np.float32)
        gpp_a = np.ma.filled(dsa.variables["gpp"][:], np.nan).astype(np.float32)
        nirv_a = np.ma.filled(dsa.variables["nirv"][:], np.nan).astype(np.float32)
    meta_a = meta_a.set_index("basin_id").reindex(a_ids).reset_index()

    bf_pq = pd.read_parquet(PROC_DIR / "caravan_monthly_baseflow_panel.parquet", columns=["basin_id", "date", "Q_base_mm", "Q_quick_mm"])
    qbase_a = bf_pq.pivot(index="basin_id", columns="date", values="Q_base_mm").reindex(index=a_ids, columns=date_cols).to_numpy(dtype=np.float32)

    m_conus_a, d24_a, d14_a, dsc_a = _points_to_usdm(
        meta_a["centroid_lon"].to_numpy(dtype=np.float64),
        meta_a["centroid_lat"].to_numpy(dtype=np.float64),
        a_ids,
    )
    keep_a = m_conus_a & (pd.to_numeric(meta_a["ai_oudin"], errors="coerce").fillna(0) >= 0.20).to_numpy()
    idx_a = np.where(keep_a)[0]
    logger.info("  Matched %d CONUS Caravan gauges (AI >= 0.20) to USDM counties.", len(idx_a))

    z_gpp_a = compute_detrended_z(gpp_a[idx_a], TIME_2000_2024)
    z_nirv_a = compute_detrended_z(nirv_a[idx_a], TIME_2000_2024)
    z_qobs_a = compute_detrended_z(qobs_a[idx_a], TIME_2000_2024)
    z_qbase_a = compute_detrended_z(qbase_a[idx_a], TIME_2000_2024)

    s1, t1 = evaluate_tier_against_usdm(
        tier_name="1_CONUS_Caravan_Gauges",
        unit_ids=[a_ids[k] for k in idx_a],
        clusters=meta_a.iloc[idx_a]["cluster_5deg"].astype(str).tolist(),
        regimes=meta_a.iloc[idx_a]["basin_class"].astype(str).tolist(),
        d24_mat=d24_a[idx_a],
        d14_mat=d14_a[idx_a],
        dsci_mat=dsc_a[idx_a],
        z_gpp=z_gpp_a,
        z_nirv=z_nirv_a,
        blue_dict={"Perennial_Baseflow_Qbase": z_qbase_a, "Total_Streamflow_Qobs": z_qobs_a},
    )
    all_sum_rows.extend(s1)
    all_tr_rows.extend(t1)

    # -------------------------------------------------------------------------
    # TIER 2: CONUS USGS GROUNDWATER BOREHOLES (Module 1)
    # -------------------------------------------------------------------------
    well_meta_p = PROC_DIR / "usgs_groundwater_boreholes_meta.csv"
    well_pq_p = PROC_DIR / "usgs_groundwater_boreholes_monthly.parquet"
    if well_meta_p.exists() and well_pq_p.exists():
        logger.info("Matching USDM to Tier 2: CONUS USGS Groundwater Boreholes ...")
        meta_w = pd.read_csv(well_meta_p)
        pq_w = pd.read_parquet(well_pq_p)
        n_w = len(meta_w)
        wt_mat = pq_w["wt_elev_rel_m"].to_numpy(dtype=np.float32).reshape(n_w, N_MO)

        m_conus_w, d24_w, d14_w, dsc_w = _points_to_usdm(
            meta_w["lon"].to_numpy(dtype=np.float64),
            meta_w["lat"].to_numpy(dtype=np.float64),
            meta_w["well_id"].astype(str).tolist(),
        )
        keep_w = m_conus_w & (pd.to_numeric(meta_w["ai_oudin"], errors="coerce").fillna(0) >= 0.20).to_numpy()
        idx_w = np.where(keep_w)[0]
        logger.info("  Matched %d CONUS USGS groundwater boreholes to USDM counties.", len(idx_w))

        # Match nearest Caravan/Level-05 GOSIF GPP & MODIS NIRv for each borehole
        alons = meta_a["centroid_lon"].to_numpy(dtype=np.float64)
        alats = meta_a["centroid_lat"].to_numpy(dtype=np.float64)
        gpp_w = np.full((len(idx_w), N_MO), np.nan, dtype=np.float32)
        nirv_w = np.full((len(idx_w), N_MO), np.nan, dtype=np.float32)
        for pos, wi in enumerate(idx_w):
            wlon, wlat = float(meta_w.loc[wi, "lon"]), float(meta_w.loc[wi, "lat"])
            dists = np.hypot((alons - wlon) * math.cos(math.radians(wlat)), alats - wlat)
            j_min = int(np.argmin(dists))
            gpp_w[pos] = gpp_a[j_min]
            nirv_w[pos] = nirv_a[j_min]

        z_gpp_w = compute_detrended_z(gpp_w, TIME_2000_2024)
        z_nirv_w = compute_detrended_z(nirv_w, TIME_2000_2024)
        z_well_sub = compute_detrended_z(wt_mat[idx_w], TIME_2000_2024, min_valid_mo=100)

        # Physical water-table anomaly in metres relative to calendar-month climatology
        dh_w = np.full_like(wt_mat[idx_w], np.nan)
        mos = TIME_2000_2024.month.to_numpy(dtype=np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for mo in range(1, 13):
                mm = mos == mo
                sub_m = wt_mat[idx_w][:, mm]
                dh_w[:, mm] = sub_m - np.nanmean(sub_m, axis=1, keepdims=True)

        s2, t2 = evaluate_tier_against_usdm(
            tier_name="2_CONUS_USGS_Groundwater_Boreholes",
            unit_ids=meta_w.iloc[idx_w]["well_id"].astype(str).tolist(),
            clusters=meta_w.iloc[idx_w]["cluster_5deg"].astype(str).tolist(),
            regimes=meta_w.iloc[idx_w]["well_class"].astype(str).tolist(),
            d24_mat=d24_w[idx_w],
            d14_mat=d14_w[idx_w],
            dsci_mat=dsc_w[idx_w],
            z_gpp=z_gpp_w,
            z_nirv=z_nirv_w,
            blue_dict={"USGS_Borehole_WaterLevel_h": z_well_sub},
            phys_well_dh=dh_w,
        )
        all_sum_rows.extend(s2)
        all_tr_rows.extend(t2)

    # -------------------------------------------------------------------------
    # TIER 3: CONUS RESOPSUS 241 GAUGED RESERVOIRS (2000-2020 overlap)
    # -------------------------------------------------------------------------
    logger.info("Matching USDM to Tier 3: CONUS ResOpsUS 241 Gauged Reservoirs ...")
    meta_d = pd.read_csv(PROC_DIR / "resopsus_qualified_dams_meta.csv")
    pq_d = pd.read_parquet(PROC_DIR / "resopsus_monthly_qualified.parquet")
    pq_d = pq_d[(pq_d["date"] >= "2000-01-01") & (pq_d["date"] <= "2024-12-01")].copy()
    d_ids = meta_d["dam_id"].astype(str).tolist()
    sto_d = pq_d.pivot(index="dam_id", columns="date", values="storage_mcm").reindex(index=d_ids, columns=date_cols).to_numpy(dtype=np.float32)
    out_d = pq_d.pivot(index="dam_id", columns="date", values="outflow_mcm").reindex(index=d_ids, columns=date_cols).to_numpy(dtype=np.float32)

    m_conus_d, d24_d, d14_d, dsc_d = _points_to_usdm(
        meta_d["LONG"].to_numpy(dtype=np.float64),
        meta_d["LAT"].to_numpy(dtype=np.float64),
        d_ids,
    )
    idx_d = np.where(m_conus_d)[0]
    alons = meta_a["centroid_lon"].to_numpy(dtype=np.float64)
    alats = meta_a["centroid_lat"].to_numpy(dtype=np.float64)
    gpp_d = np.full((len(idx_d), N_MO), np.nan, dtype=np.float32)
    nirv_d = np.full((len(idx_d), N_MO), np.nan, dtype=np.float32)
    for pos, di in enumerate(idx_d):
        dlon, dlat = float(meta_d.loc[di, "LONG"]), float(meta_d.loc[di, "LAT"])
        dists = np.hypot((alons - dlon) * math.cos(math.radians(dlat)), alats - dlat)
        jm = int(np.argmin(dists))
        gpp_d[pos] = gpp_a[jm]
        nirv_d[pos] = nirv_a[jm]

    dor_tier = np.where(meta_d.iloc[idx_d]["dor_emp_pct"].fillna(0) >= 50.0, "High_DOR_ge_50pct", "LowMod_DOR_lt_50pct")
    s3, t3 = evaluate_tier_against_usdm(
        tier_name="3_CONUS_ResOpsUS_Reservoirs",
        unit_ids=[d_ids[k] for k in idx_d],
        clusters=meta_d.iloc[idx_d]["cluster_5deg"].astype(str).tolist(),
        regimes=dor_tier.tolist(),
        d24_mat=d24_d[idx_d],
        d14_mat=d14_d[idx_d],
        dsci_mat=dsc_d[idx_d],
        z_gpp=compute_detrended_z(gpp_d, TIME_2000_2024),
        z_nirv=compute_detrended_z(nirv_d, TIME_2000_2024),
        blue_dict={
            "Reservoir_Storage": compute_detrended_z(sto_d[idx_d], TIME_2000_2024, min_valid_mo=80),
            "Dam_Downstream_Outflow": compute_detrended_z(out_d[idx_d], TIME_2000_2024, min_valid_mo=80),
        },
    )
    all_sum_rows.extend(s3)
    all_tr_rows.extend(t3)

    # -------------------------------------------------------------------------
    # TIER 4: CONUS HYDROBASINS LEVEL-05 GRACE BASINS (Area-Weighted County Overlay!)
    # -------------------------------------------------------------------------
    logger.info("Matching USDM to Tier 4: CONUS HydroBASINS Level-05 GRACE Basins via area-weighted polygon overlay ...")
    meta_b = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        b_ids = [str(x).replace("hybas5_", "") for x in dsb.variables["basin_id"][:]]
        gpp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float32)
        nirv_b = np.ma.filled(dsb.variables["nirv"][:], np.nan).astype(np.float32)
        csr_b = np.ma.filled(dsb.variables["csr_twsa_cm"][:], np.nan).astype(np.float32)
        jpl_b = np.ma.filled(dsb.variables["jpl_twsa_cm"][:], np.nan).astype(np.float32)
    with nc4.Dataset(PROC_DIR / "panel_b_vertical_twsa_gwsa_2000_2024.nc", "r") as dsv:
        gwsa_b = np.ma.filled(dsv.variables["GWSA_ens4_cm"][:], np.nan).astype(np.float32)

    meta_b["hybas_clean"] = meta_b["HYBAS_ID"].astype(np.int64).astype(str)
    meta_b = meta_b.set_index("hybas_clean").reindex(b_ids).reset_index()

    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["hybas_clean"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64).astype(str)
    gdf5 = gdf5[gdf5["hybas_clean"].isin(set(b_ids))].to_crs("EPSG:4326")
    # Pre-filter to North American bounding box
    gdf5_na = gdf5.cx[-126.0:-65.0, 24.0:51.0].copy()
    gdf5_ea = gdf5_na.to_crs("EPSG:5070")
    gdf_cnty_ea = gdf_cnty.to_crs("EPSG:5070")
    gdf5_ea["poly_area_m2"] = gdf5_ea.geometry.area

    inter = gpd.overlay(gdf5_ea[["hybas_clean", "poly_area_m2", "geometry"]], gdf_cnty_ea[["FIPS", "geometry"]], how="intersection")
    inter["w_area"] = inter.geometry.area
    cov_by_b = inter.groupby("hybas_clean")["w_area"].sum() / gdf5_ea.set_index("hybas_clean")["poly_area_m2"]
    conus_b5_set = set(cov_by_b[cov_by_b >= 0.45].index)

    idx_b_list = [i for i, bid in enumerate(b_ids) if bid in conus_b5_set and float(meta_b.loc[i, "ai_oudin"]) >= 0.20]
    n_cb = len(idx_b_list)
    d24_b = np.full((n_cb, N_MO), np.nan, dtype=np.float32)
    d14_b = np.full((n_cb, N_MO), np.nan, dtype=np.float32)
    dsc_b = np.full((n_cb, N_MO), np.nan, dtype=np.float32)

    for pos, bi in enumerate(idx_b_list):
        bid = b_ids[bi]
        sub_ov = inter[inter["hybas_clean"] == bid]
        sub_ov = sub_ov[sub_ov["FIPS"].isin(valid_fips)]
        if len(sub_ov) == 0:
            continue
        w_v = sub_ov["w_area"].to_numpy(dtype=np.float64, copy=True)
        w_v = w_v / w_v.sum()
        fps = sub_ov["FIPS"].tolist()
        d24_b[pos] = np.tensordot(w_v, piv_d24.loc[fps].to_numpy(dtype=np.float64), axes=(0, 0))
        d14_b[pos] = np.tensordot(w_v, piv_d14.loc[fps].to_numpy(dtype=np.float64), axes=(0, 0))
        dsc_b[pos] = np.tensordot(w_v, piv_dsc.loc[fps].to_numpy(dtype=np.float64), axes=(0, 0))

    logger.info("  Matched %d CONUS Level-05 GRACE polygons (>=45%% CONUS county coverage, AI >= 0.20).", n_cb)

    # Mask GRACE inter-mission gap (2017-07..2018-05) naturally via NaN in GRACE series
    s4, t4 = evaluate_tier_against_usdm(
        tier_name="4_CONUS_GRACE_Level05_Basins",
        unit_ids=[b_ids[k] for k in idx_b_list],
        clusters=meta_b.iloc[idx_b_list]["cluster_5deg"].astype(str).tolist(),
        regimes=meta_b.iloc[idx_b_list]["basin_class"].astype(str).tolist(),
        d24_mat=d24_b,
        d14_mat=d14_b,
        dsci_mat=dsc_b,
        z_gpp=compute_detrended_z(gpp_b[idx_b_list], TIME_2000_2024),
        z_nirv=compute_detrended_z(nirv_b[idx_b_list], TIME_2000_2024),
        blue_dict={
            "CSR_GRACE_TWSA": compute_detrended_z(csr_b[idx_b_list], TIME_2000_2024, min_valid_mo=100),
            "JPL_GRACE_TWSA": compute_detrended_z(jpl_b[idx_b_list], TIME_2000_2024, min_valid_mo=100),
            "GRACE_4Ensemble_GWSA": compute_detrended_z(gwsa_b[idx_b_list], TIME_2000_2024, min_valid_mo=100),
        },
    )
    all_sum_rows.extend(s4)
    all_tr_rows.extend(t4)

    df_sum_out = pd.DataFrame(all_sum_rows)
    df_tr_out = pd.DataFrame(all_tr_rows)
    df_sum_out.to_csv(OUT_PHASE5 / "mod3_usdm_lifting_blindspot_summary.csv", index=False)
    df_tr_out.to_csv(OUT_PHASE5 / "mod3_usdm_trajectories_around_lift.csv", index=False)
    logger.info("Module 3 completed! Saved %d USDM summary rows -> %s", len(df_sum_out), OUT_PHASE5 / "mod3_usdm_lifting_blindspot_summary.csv")


if __name__ == "__main__":
    main()
