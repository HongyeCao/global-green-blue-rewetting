#!/usr/bin/env python3
"""
Phase 2 — Module 4: Direct Observational Verification of Post-Drought Reservoir Impoundment
via ResOpsUS (`src/phase2/04_observed_reservoir_operations.py`)

Strict Data Isolation:
  - Streams official ResOpsUS (Steyaert et al., 2022, Zenodo record `5893641`) attributes and
    daily dam operation records (`inflow`, `storage`, `outflow`) via HTTP Range requests,
    caching the monthly qualified dam panel (`valid_days >= 25` for all 3 variables simultaneously,
    `>= 120` valid joint months = `>= 10` years) at:
      `data/processed/resopsus_monthly_qualified.parquet`
  - Links each dam spatially to its local/containing HydroBASINS Level-05 / Caravan catchment
    `SPEI-3` and `GOSIF GPP` series in `data/processed/` and extracts severe meteorological
    drought termination events using the exact main-text criterion (`>= 3` consecutive months
    `SPEI-3 < -1.0`, peak `SPEI-3 < -1.5`, terminating at `SPEI-3 >= -0.5`).

Outputs:
  - `data/processed/resopsus_monthly_qualified.parquet`
  - `outputs/phase2/mod4_resopsus_dam_summary.csv`
  - `outputs/phase2/mod4_resopsus_recovery_lags.csv`
  - `outputs/phase2/mod4_resopsus_impoundment_metrics.csv`
  - `outputs/phase2/mod4_resopsus_trajectories.csv`
"""

from __future__ import annotations

import concurrent.futures
import io
import logging
import math
import struct
import sys
import time
import warnings
import zipfile
import zlib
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
OUT_PHASE2 = PROJECT_ROOT / "outputs" / "phase2"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase2_04_observed_reservoir_operations.log"

RESOPS_ZENODO_URL = "https://zenodo.org/api/records/5893641/files/ResOpsUS.zip/content"
RESOPS_PQ_OUT = PROC_DIR / "resopsus_monthly_qualified.parquet"
RESOPS_META_OUT = PROC_DIR / "resopsus_qualified_dams_meta.csv"

MONTHLY_1985_2020 = pd.date_range("1985-01-01", "2020-12-01", freq="MS")  # 432 months
N_MO = len(MONTHLY_1985_2020)
DAYS_IN_MO = MONTHLY_1985_2020.days_in_month.to_numpy(dtype=np.float64)
MAX_REC_MONTHS = 24


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_mod4")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def winsorize_2_98(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    fin = v[np.isfinite(v)]
    if len(fin) < 20:
        return v
    lo, hi = np.percentile(fin, [2.0, 98.0])
    return v.clip(lower=float(lo), upper=float(hi))


def cluster_mean_test(df: pd.DataFrame, col: str, cluster_col: str = "cluster_5deg") -> Optional[Dict[str, float]]:
    sub = df[[cluster_col, "dam_id", col]].copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub[np.isfinite(sub[col])].dropna()
    if len(sub) < 12:
        return None

    y = sub[col].to_numpy(dtype=np.float64)
    n_obs = len(y)
    n_dams = int(sub["dam_id"].nunique())
    uniq_cl, cl_inv = np.unique(sub[cluster_col].to_numpy(), return_inverse=True)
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
        se = float(np.std(y, ddof=1) / math.sqrt(n_obs))
        t_val = (mu / se) if se > 1e-14 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n_obs - 1)) if np.isfinite(t_val) else np.nan

    nz = y[y != 0.0]
    p_wilc = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 10 else np.nan
    return {
        "n_events": n_obs,
        "n_dams": n_dams,
        "n_clusters_5deg": n_cl,
        "mean": mu,
        "se_cl5": se,
        "t_cl5": t_val,
        "p_cl5": p_val,
        "median": float(np.median(y)),
        "p25": float(np.percentile(y, 25)),
        "p75": float(np.percentile(y, 75)),
        "pct_pos": float(np.mean(y > 0.0) * 100.0),
        "pct_neg": float(np.mean(y < 0.0) * 100.0),
        "p_wilcoxon": p_wilc,
    }


# ===========================================================================
# Seekable HTTP Range Reader for Zenodo ResOpsUS.zip
# ===========================================================================
class HttpRangeReader:
    def __init__(self, orig_url: str, tail_cache_bytes: int = 4 * 1024 * 1024) -> None:
        self.orig_url = orig_url
        self.session = requests.Session()
        r = self.session.get(self.orig_url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0
        self.tail_start = max(0, self.size - tail_cache_bytes)
        rt = self.session.get(
            self.orig_url,
            headers={"Range": f"bytes={self.tail_start}-{self.size - 1}"},
            allow_redirects=True,
            timeout=60,
        )
        rt.raise_for_status()
        self.tail_buf = rt.content

    def fetch_range(self, start: int, end: int) -> bytes:
        end = min(end, self.size - 1)
        for attempt in range(1, 6):
            try:
                r = self.session.get(
                    self.orig_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    allow_redirects=True,
                    timeout=120,
                )
                r.raise_for_status()
                return r.content
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 * attempt)
        return b""

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.size - 1, self.pos + n - 1)
        if self.pos >= self.tail_start:
            s0 = self.pos - self.tail_start
            s1 = end - self.tail_start + 1
            data = self.tail_buf[s0:s1]
            self.pos += len(data)
            return data
        data = self.fetch_range(self.pos, end)
        self.pos += len(data)
        return data


def _fetch_and_aggregate_dam_member(args: Tuple[int, zipfile.ZipInfo]) -> Optional[Tuple[int, Dict[str, np.ndarray], Dict[str, float]]]:
    dam_id, zinfo = args
    span = zinfo.compress_size + 512 + len(zinfo.filename.encode("utf-8"))
    for attempt in range(1, 6):
        try:
            r = requests.get(
                RESOPS_ZENODO_URL,
                headers={"Range": f"bytes={zinfo.header_offset}-{zinfo.header_offset + span - 1}"},
                allow_redirects=True,
                timeout=90,
            )
            r.raise_for_status()
            blob = r.content
            break
        except Exception:
            if attempt == 5:
                return None
            time.sleep(2 * attempt)

    if blob[:4] != b"PK\x03\x04":
        return None
    fn_len, ex_len = struct.unpack("<HH", blob[26:30])
    comp = blob[30 + fn_len + ex_len : 30 + fn_len + ex_len + zinfo.compress_size]
    raw_csv = comp if zinfo.compress_type == zipfile.ZIP_STORED else zlib.decompress(comp, -15)

    df = pd.read_csv(io.BytesIO(raw_csv), usecols=["date", "storage", "inflow", "outflow"])
    dates = pd.to_datetime(df["date"], errors="coerce")
    stor = pd.to_numeric(df["storage"], errors="coerce").to_numpy(dtype=np.float64)
    infl = pd.to_numeric(df["inflow"], errors="coerce").to_numpy(dtype=np.float64)
    outf = pd.to_numeric(df["outflow"], errors="coerce").to_numpy(dtype=np.float64)

    # Physical non-negativity & conversion from m3/s to MCM/day (* 0.0864)
    stor = np.where(np.isfinite(stor) & (stor >= 0.0), stor, np.nan)
    infl_mcm_d = np.where(np.isfinite(infl) & (infl >= 0.0), infl * 0.0864, np.nan)
    outf_mcm_d = np.where(np.isfinite(outf) & (outf >= 0.0), outf * 0.0864, np.nan)

    ym = (dates.dt.year.to_numpy(dtype=np.float64) - 1985) * 12 + (dates.dt.month.to_numpy(dtype=np.float64) - 1)
    in_win = np.isfinite(ym) & (ym >= 0) & (ym < N_MO)
    if not np.any(in_win):
        return None

    ym_i = ym[in_win].astype(np.int64)
    st_s = stor[in_win]
    in_s = infl_mcm_d[in_win]
    ou_s = outf_mcm_d[in_win]

    # Strictly require valid daily observation on ALL THREE variables simultaneously (>= 25 days/month)
    joint_valid = np.isfinite(st_s) & np.isfinite(in_s) & np.isfinite(ou_s)
    v_days = np.bincount(ym_i[joint_valid], minlength=N_MO).astype(np.uint8)
    keep = v_days >= 25
    n_valid_months = int(keep.sum())
    if n_valid_months < 120:  # Strictly >= 10 years (120 valid joint months)
        return None

    in_mo = np.full(N_MO, np.nan, dtype=np.float32)
    ou_mo = np.full(N_MO, np.nan, dtype=np.float32)
    st_mo = np.full(N_MO, np.nan, dtype=np.float32)

    yv = ym_i[joint_valid]
    scale_m = DAYS_IN_MO[keep] / v_days[keep].astype(np.float64)
    in_mo[keep] = (np.bincount(yv, weights=in_s[joint_valid], minlength=N_MO)[keep] * scale_m).astype(np.float32)
    ou_mo[keep] = (np.bincount(yv, weights=ou_s[joint_valid], minlength=N_MO)[keep] * scale_m).astype(np.float32)
    st_mo[keep] = (np.bincount(yv, weights=st_s[joint_valid], minlength=N_MO)[keep] / v_days[keep].astype(np.float64)).astype(np.float32)

    mean_ann_inflow = float(np.nanmean(in_mo) * 12.0)
    cap_p99 = float(np.nanpercentile(st_mo, 99))
    mean_stor = float(np.nanmean(st_mo))
    if mean_ann_inflow <= 1.0 or cap_p99 <= 0.1:
        return None

    dor_emp_pct = (cap_p99 / mean_ann_inflow) * 100.0
    stats_d = {
        "n_valid_joint_months": n_valid_months,
        "mean_annual_inflow_mcm": mean_ann_inflow,
        "mean_annual_outflow_mcm": float(np.nanmean(ou_mo) * 12.0),
        "mean_storage_mcm": mean_stor,
        "storage_cap_p99_mcm": cap_p99,
        "dor_emp_pct": dor_emp_pct,
    }
    arrs_d = {
        "valid_days": v_days,
        "inflow_mcm": in_mo,
        "outflow_mcm": ou_mo,
        "storage_mcm": st_mo,
    }
    return dam_id, arrs_d, stats_d


def build_or_load_resopsus(logger: logging.Logger) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    if RESOPS_PQ_OUT.exists() and RESOPS_META_OUT.exists():
        meta_d = pd.read_csv(RESOPS_META_OUT)
        df_pq = pd.read_parquet(RESOPS_PQ_OUT)
        n_d = len(meta_d)
        if len(df_pq) == n_d * N_MO:
            logger.info("Loaded cached ResOpsUS qualified panel: %d dams x %d months", n_d, N_MO)
            mats = {
                c: df_pq[c].to_numpy(dtype=np.float32).reshape(n_d, N_MO)
                for c in ["inflow_mcm", "outflow_mcm", "storage_mcm"]
            }
            return meta_d, mats

    logger.info("Connecting to Zenodo 5893641 (ResOpsUS.zip) via HTTP Range reader...")
    reader = HttpRangeReader(RESOPS_ZENODO_URL)
    with zipfile.ZipFile(reader) as zf:
        info_map = {zi.filename: zi for zi in zf.infolist()}
        raw_attr = reader.read_zip_member_oneshot = None  # fetch attributes directly
        def _read_attr(path_in_zip: str) -> pd.DataFrame:
            zi = info_map[path_in_zip]
            span = zi.compress_size + 512 + len(zi.filename.encode("utf-8"))
            blob = reader.fetch_range(zi.header_offset, zi.header_offset + span - 1)
            fn_l, ex_l = struct.unpack("<HH", blob[26:30])
            comp = blob[30 + fn_l + ex_l : 30 + fn_l + ex_l + zi.compress_size]
            raw = comp if zi.compress_type == zipfile.ZIP_STORED else zlib.decompress(comp, -15)
            return pd.read_csv(io.BytesIO(raw))

        df_attr = _read_attr("ResOpsUS/attributes/reservoir_attributes.csv")
        df_inv = _read_attr("ResOpsUS/attributes/time_series_inventory.csv")

    df_cand = df_attr.merge(df_inv[["DAM_ID", "STORAGE", "INFLOW", "OUTFLOW"]], on="DAM_ID", how="inner")
    df_cand["LONG"] = pd.to_numeric(df_cand["LONG"], errors="coerce")
    df_cand["LAT"] = pd.to_numeric(df_cand["LAT"], errors="coerce")
    df_cand = df_cand[
        (df_cand["STORAGE"] == 1)
        & (df_cand["INFLOW"] == 1)
        & (df_cand["OUTFLOW"] == 1)
        & np.isfinite(df_cand["LONG"])
        & np.isfinite(df_cand["LAT"])
    ].copy()

    tasks = []
    for _, r in df_cand.iterrows():
        did = int(r["DAM_ID"])
        zpath = f"ResOpsUS/time_series_all/ResOpsUS_{did}.csv"
        if zpath in info_map:
            tasks.append((did, info_map[zpath]))

    logger.info("Streaming & filtering %d candidate ResOpsUS dams with STORAGE+INFLOW+OUTFLOW...", len(tasks))
    kept_ids: List[int] = []
    in_list, ou_list, st_list, vd_list = [], [], [], []
    stat_map: Dict[int, Dict[str, float]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for res in ex.map(_fetch_and_aggregate_dam_member, tasks):
            if res is not None:
                did, arr_d, st_d = res
                kept_ids.append(did)
                in_list.append(arr_d["inflow_mcm"])
                ou_list.append(arr_d["outflow_mcm"])
                st_list.append(arr_d["storage_mcm"])
                vd_list.append(arr_d["valid_days"])
                stat_map[did] = st_d

    meta_d = df_cand[df_cand["DAM_ID"].isin(set(kept_ids))].copy()
    id_order = {did: i for i, did in enumerate(kept_ids)}
    meta_d["_ord"] = meta_d["DAM_ID"].map(id_order)
    meta_d = meta_d.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    meta_d["dam_id"] = meta_d["DAM_ID"].astype(int).astype(str)

    for k_st in ["n_valid_joint_months", "mean_annual_inflow_mcm", "mean_annual_outflow_mcm", "mean_storage_mcm", "storage_cap_p99_mcm", "dor_emp_pct"]:
        meta_d[k_st] = [stat_map[int(d)][k_st] for d in meta_d["DAM_ID"]]

    # Assign 5x5 deg spatial cluster ID
    lat_b = (np.floor(meta_d["LAT"].to_numpy() / 5.0) * 5.0).astype(int)
    lon_b = (np.floor(meta_d["LONG"].to_numpy() / 5.0) * 5.0).astype(int)
    meta_d["cluster_5deg"] = [f"lat{la:+03d}_lon{lo:+04d}" for la, lo in zip(lat_b, lon_b)]

    mats = {
        "inflow_mcm": np.vstack(in_list),
        "outflow_mcm": np.vstack(ou_list),
        "storage_mcm": np.vstack(st_list),
    }
    vd_mat = np.vstack(vd_list)

    n_d = len(meta_d)
    date_strs = MONTHLY_1985_2020.strftime("%Y-%m-%d").to_numpy()
    df_pq = pd.DataFrame(
        {
            "dam_id": np.repeat(meta_d["dam_id"].to_numpy(dtype=object), N_MO),
            "date": np.tile(date_strs, n_d),
            "valid_days": vd_mat.ravel(),
            "inflow_mcm": mats["inflow_mcm"].ravel(),
            "outflow_mcm": mats["outflow_mcm"].ravel(),
            "storage_mcm": mats["storage_mcm"].ravel(),
        }
    )
    meta_d.to_csv(RESOPS_META_OUT, index=False)
    df_pq.to_parquet(RESOPS_PQ_OUT, index=False, compression="snappy")
    logger.info("Saved %d qualified ResOpsUS dams (>=10 yrs joint >=25d/mo) -> %s", n_d, RESOPS_PQ_OUT.name)
    return meta_d, mats


# ===========================================================================
# Drought Event Identification, Standardization & Impoundment Verification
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


def identify_drought_episodes(spei_1d: np.ndarray) -> List[Dict[str, float]]:
    n_t = len(spei_1d)
    all_episodes: List[Tuple[int, int, int, float]] = []
    t = 0
    while t < n_t - 2:
        if np.isfinite(spei_1d[t]) and spei_1d[t] < -1.0 and np.isfinite(spei_1d[t + 1]) and spei_1d[t + 1] < -1.0:
            t_start = t
            k = t + 2
            t_end = -1
            aborted = False
            while k < n_t:
                v = spei_1d[k]
                if not np.isfinite(v):
                    aborted = True
                    break
                if v >= -0.5:
                    t_end = k
                    break
                k += 1
            if aborted or t_end < 0:
                break
            seg = spei_1d[t_start:t_end]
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
        if max_run >= 3 and sp_min < -1.5:
            nxt = any_starts[any_starts > te]
            t_next = int(nxt[0]) if nxt.size > 0 else n_t
            severe.append(
                {
                    "t_start": ts,
                    "t_end": te,
                    "duration_mo": te - ts,
                    "spei_min": sp_min,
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


def run_resopsus_analyses(meta_d: pd.DataFrame, mats: Dict[str, np.ndarray], logger: logging.Logger) -> None:
    # Spatially link each dam to local SPEI-3 (1985-2020) and GOSIF GPP (2000-2020) from processed panels
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")[["basin_id", "centroid_lon", "centroid_lat"]]
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as ds_al:
        spei_a_480 = np.ma.filled(ds_al.variables["spei3"][:], np.nan).astype(np.float32)[:, :N_MO]  # 1985-01..2020-12
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as ds_as:
        gpp_a_252 = np.ma.filled(ds_as.variables["gpp"][:], np.nan).astype(np.float32)[:, :252]  # 2000-01..2020-12

    # Also load Level-05 polygon SPEI-3 & GPP for any dam >0.75 deg from nearest Caravan gauge
    gdf5 = gpd.read_file(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05.gpkg")[["HYBAS_ID", "geometry"]]
    gdf5["HYBAS_ID"] = pd.to_numeric(gdf5["HYBAS_ID"], errors="coerce").astype(np.int64).astype(str)
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as ds_b5:
        ids_b5 = [str(x) for x in ds_b5.variables["basin_id"][:]]
        spei_b5_252 = np.ma.filled(ds_b5.variables["spei3"][:], np.nan).astype(np.float32)[:, :252]
        gpp_b5_252 = np.ma.filled(ds_b5.variables["gpp"][:], np.nan).astype(np.float32)[:, :252]
    b5_id_to_row = {bid: i for i, bid in enumerate(ids_b5)}
    gdf5 = gdf5[gdf5["HYBAS_ID"].isin(b5_id_to_row)].copy()

    pts_d = gpd.GeoDataFrame(meta_d[["dam_id"]], geometry=gpd.points_from_xy(meta_d["LONG"], meta_d["LAT"]), crs="EPSG:4326")
    sj5 = gpd.sjoin(pts_d, gdf5, how="left", predicate="within").drop_duplicates(subset=["dam_id"])
    dam_to_b5 = dict(zip(sj5["dam_id"], sj5["HYBAS_ID"]))

    n_d = len(meta_d)
    spei_dam = np.full((n_d, N_MO), np.nan, dtype=np.float32)
    gpp_dam = np.full((n_d, N_MO), np.nan, dtype=np.float32)  # populated on 2000-01..2020-12 (indices 180..431)

    alons = meta_a["centroid_lon"].to_numpy(dtype=np.float64)
    alats = meta_a["centroid_lat"].to_numpy(dtype=np.float64)
    match_dists = []

    for i, r in meta_d.iterrows():
        dlon, dlat = float(r["LONG"]), float(r["LAT"])
        cos_phi = math.cos(math.radians(dlat))
        dist_deg = np.hypot((alons - dlon) * cos_phi, alats - dlat)
        j_min = int(np.argmin(dist_deg))
        d_min = float(dist_deg[j_min])
        match_dists.append(d_min)

        spei_dam[i] = spei_a_480[j_min]
        gpp_dam[i, 180:] = gpp_a_252[j_min]

        # If dam is >0.75 deg from any Caravan catchment and sits inside a Panel B Level-05 polygon, use exact polygon 2000-2020 SPEI/GPP
        b5_id = dam_to_b5.get(str(r["dam_id"]))
        if d_min > 0.75 and pd.notna(b5_id) and str(b5_id) in b5_id_to_row:
            rb5 = b5_id_to_row[str(b5_id)]
            spei_dam[i, 180:] = spei_b5_252[rb5]
            gpp_dam[i, 180:] = gpp_b5_252[rb5]

    meta_d["nearest_caravan_deg"] = match_dists

    z_in = compute_detrended_z(mats["inflow_mcm"], MONTHLY_1985_2020)
    z_ou = compute_detrended_z(mats["outflow_mcm"], MONTHLY_1985_2020)
    z_st = compute_detrended_z(mats["storage_mcm"], MONTHLY_1985_2020)
    z_gp = np.full((n_d, N_MO), np.nan, dtype=np.float32)
    z_gp[:, 180:] = compute_detrended_z(gpp_dam[:, 180:], MONTHLY_1985_2020[180:], min_valid_mo=48)

    # Multi-year calendar-month climatologies of inflow & outflow per dam for seasonal release-ratio baseline
    months_1d = MONTHLY_1985_2020.month.to_numpy(dtype=np.int32)
    in_clim = np.full((n_d, 12), np.nan, dtype=np.float64)
    ou_clim = np.full((n_d, 12), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m = months_1d == mo
            in_clim[:, mo - 1] = np.nanmean(mats["inflow_mcm"][:, m], axis=1)
            ou_clim[:, mo - 1] = np.nanmean(mats["outflow_mcm"][:, m], axis=1)

    # Extract severe drought events & impoundment metrics
    ev_rows: List[Dict[str, object]] = []
    tau_vec = np.arange(-6, 19, dtype=np.int32)
    traj_store = {k: [] for k in ["gpp", "inflow", "outflow", "storage"]}
    traj_cl = []

    for i, r in meta_d.iterrows():
        eps = identify_drought_episodes(spei_dam[i])
        cap99 = float(r["storage_cap_p99_mcm"])
        for ep in eps:
            te = int(ep["t_end"])
            kav = int(ep["k_avail"])
            if kav < 3:
                continue

            tin_0 = lag_discrete_all00(z_in[i], te, kav)
            tou_0 = lag_discrete_all00(z_ou[i], te, kav)
            tst_0 = lag_discrete_all00(z_st[i], te, kav)
            tgp_0 = lag_discrete_all00(z_gp[i], te, kav) if te >= 182 else np.nan

            tin_s = lag_submonthly_interp(z_in[i], te, kav)
            tou_s = lag_submonthly_interp(z_ou[i], te, kav)
            tst_s = lag_submonthly_interp(z_st[i], te, kav)
            tgp_s = lag_submonthly_interp(z_gp[i], te, kav) if te >= 182 else np.nan

            # Direct physical impoundment over t = 0..6 mo (and t = 0..3 mo)
            imp_frac_06, rel_anom_06, dstor_pct_06 = np.nan, np.nan, np.nan
            imp_frac_03, rel_anom_03 = np.nan, np.nan

            if kav >= 6 and te + 7 <= N_MO:
                s06 = slice(te, te + 7)
                in_s06 = mats["inflow_mcm"][i, s06]
                ou_s06 = mats["outflow_mcm"][i, s06]
                fin06 = np.isfinite(in_s06) & np.isfinite(ou_s06)
                if int(fin06.sum()) >= 5:
                    in_sum = float(np.sum(in_s06[fin06]))
                    ou_sum = float(np.sum(ou_s06[fin06]))
                    mo_idx = months_1d[s06][fin06] - 1
                    in_c_sum = float(np.sum(in_clim[i, mo_idx]))
                    ou_c_sum = float(np.sum(ou_clim[i, mo_idx]))
                    if in_sum > 1.0 and in_c_sum > 1.0:
                        imp_frac_06 = (in_sum - ou_sum) / in_sum
                        rel_anom_06 = (ou_sum / in_sum) - (ou_c_sum / in_c_sum)
                if te >= 1 and np.isfinite(mats["storage_mcm"][i, te + 6]) and np.isfinite(mats["storage_mcm"][i, te - 1]):
                    dstor_pct_06 = ((float(mats["storage_mcm"][i, te + 6]) - float(mats["storage_mcm"][i, te - 1])) / cap99) * 100.0

            if kav >= 3 and te + 4 <= N_MO:
                s03 = slice(te, te + 4)
                in_s03 = mats["inflow_mcm"][i, s03]
                ou_s03 = mats["outflow_mcm"][i, s03]
                fin03 = np.isfinite(in_s03) & np.isfinite(ou_s03)
                if int(fin03.sum()) >= 3:
                    in_sum3 = float(np.sum(in_s03[fin03]))
                    ou_sum3 = float(np.sum(ou_s03[fin03]))
                    mo_idx3 = months_1d[s03][fin03] - 1
                    in_c3 = float(np.sum(in_clim[i, mo_idx3]))
                    ou_c3 = float(np.sum(ou_clim[i, mo_idx3]))
                    if in_sum3 > 0.5 and in_c3 > 0.5:
                        imp_frac_03 = (in_sum3 - ou_sum3) / in_sum3
                        rel_anom_03 = (ou_sum3 / in_sum3) - (ou_c3 / in_c3)

            ev_rows.append(
                {
                    "dam_id": str(r["dam_id"]),
                    "dam_name": str(r["DAM_NAME"]),
                    "state": str(r["STATE"]),
                    "cluster_5deg": str(r["cluster_5deg"]),
                    "dor_emp_pct": float(r["dor_emp_pct"]),
                    "t_end_date": MONTHLY_1985_2020[te].strftime("%Y-%m-%d"),
                    "t_end_year": int(MONTHLY_1985_2020[te].year),
                    "spei_min": ep["spei_min"],
                    "duration_mo": ep["duration_mo"],
                    "T_green_all00": tgp_0,
                    "T_inflow_all00": tin_0,
                    "T_outflow_all00": tou_0,
                    "T_storage_all00": tst_0,
                    "T_green_interp": tgp_s,
                    "T_inflow_interp": tin_s,
                    "T_outflow_interp": tou_s,
                    "T_storage_interp": tst_s,
                    "impoundment_frac_0_6m": imp_frac_06,
                    "delta_release_ratio_0_6m": rel_anom_06,
                    "delta_storage_pct_cap_0_6m": dstor_pct_06,
                    "impoundment_frac_0_3m": imp_frac_03,
                    "delta_release_ratio_0_3m": rel_anom_03,
                }
            )

            # Store trajectory if at least inflow/outflow/storage are valid near t_end
            if np.isfinite(tin_0) and np.isfinite(tou_0) and np.isfinite(tst_0):
                for tk, zm in [("gpp", z_gp), ("inflow", z_in), ("outflow", z_ou), ("storage", z_st)]:
                    seg_t = np.full(len(tau_vec), np.nan)
                    for ki, tv in enumerate(tau_vec):
                        if tv > kav:
                            continue
                        ti = te + int(tv)
                        if 0 <= ti < N_MO:
                            seg_t[ki] = float(zm[i, ti])
                    traj_store[tk].append(seg_t)
                traj_cl.append(str(r["cluster_5deg"]))

    df_ev = pd.DataFrame(ev_rows)
    dor_med = float(meta_d["dor_emp_pct"].median())
    df_ev["impoundment_frac_0_6m_w"] = winsorize_2_98(df_ev["impoundment_frac_0_6m"])
    df_ev["delta_release_ratio_0_6m_w"] = winsorize_2_98(df_ev["delta_release_ratio_0_6m"])
    df_ev["impoundment_frac_0_3m_w"] = winsorize_2_98(df_ev["impoundment_frac_0_3m"])
    df_ev["delta_release_ratio_0_3m_w"] = winsorize_2_98(df_ev["delta_release_ratio_0_3m"])

    # Dam summary CSV
    df_dam_sum = pd.DataFrame(
        [
            {
                "n_qualified_dams": len(meta_d),
                "n_clusters_5deg": int(meta_d["cluster_5deg"].nunique()),
                "n_total_drought_events": len(df_ev),
                "median_valid_years": float(meta_d["n_valid_joint_months"].median() / 12.0),
                "median_dor_emp_pct": dor_med,
                "p25_dor_emp_pct": float(meta_d["dor_emp_pct"].quantile(0.25)),
                "p75_dor_emp_pct": float(meta_d["dor_emp_pct"].quantile(0.75)),
                "median_nearest_caravan_deg": float(meta_d["nearest_caravan_deg"].median()),
            }
        ]
    )
    df_dam_sum.to_csv(OUT_PHASE2 / "mod4_resopsus_dam_summary.csv", index=False)

    strata = [
        ("All_Qualified_Dams", lambda d: pd.Series(True, index=d.index)),
        ("LowMod_DOR_lt_50pct", lambda d: d["dor_emp_pct"] < 50.0),
        ("High_DOR_50_to_150pct", lambda d: (d["dor_emp_pct"] >= 50.0) & (d["dor_emp_pct"] < 150.0)),
        ("VeryHigh_MultiYr_DOR_ge_150pct", lambda d: d["dor_emp_pct"] >= 150.0),
        (f"Below_Median_DOR_le_{dor_med:.0f}pct", lambda d: d["dor_emp_pct"] <= dor_med),
        (f"Above_Median_DOR_gt_{dor_med:.0f}pct", lambda d: d["dor_emp_pct"] > dor_med),
    ]

    # 1) Recovery Lag Hierarchy Table
    lag_rows: List[Dict[str, object]] = []
    for sp_tag, suf in [("all_00", "all00"), ("submonthly_Tstar", "interp")]:
        cin = f"T_inflow_{suf}"
        cou = f"T_outflow_{suf}"
        cst = f"T_storage_{suf}"
        cgp = f"T_green_{suf}"
        for s_name, s_fn in strata:
            # 1985-2020 full paired dam records
            sub = df_ev[s_fn(df_ev)].dropna(subset=[cin, cou, cst]).copy()
            if len(sub) < 15:
                continue
            sub["_d_out_in"] = sub[cou] - sub[cin]
            sub["_d_sto_in"] = sub[cst] - sub[cin]
            sub["_d_sto_out"] = sub[cst] - sub[cou]

            sin = cluster_mean_test(sub, cin)
            sou = cluster_mean_test(sub, cou)
            sst = cluster_mean_test(sub, cst)
            doi = cluster_mean_test(sub, "_d_out_in")
            dsi = cluster_mean_test(sub, "_d_sto_in")
            dso = cluster_mean_test(sub, "_d_sto_out")

            # Also check 2000-2020 GPP-paired T_green
            sub_g = sub.dropna(subset=[cgp])
            sgp = cluster_mean_test(sub_g, cgp) if len(sub_g) >= 15 else None

            if any(x is None for x in [sin, sou, sst, doi, dsi, dso]):
                continue
            lag_rows.append(
                {
                    "period": "1985_2020_FullRecord",
                    "spec": sp_tag,
                    "stratum": s_name,
                    "n_paired_events": sin["n_events"],
                    "n_dams": sin["n_dams"],
                    "n_clusters_5deg": sin["n_clusters_5deg"],
                    "T_green_2000_2020_mo": sgp["mean"] if sgp else np.nan,
                    "T_inflow_mo": sin["mean"],
                    "T_inflow_se_cl5": sin["se_cl5"],
                    "T_outflow_mo": sou["mean"],
                    "T_outflow_se_cl5": sou["se_cl5"],
                    "T_storage_mo": sst["mean"],
                    "T_storage_se_cl5": sst["se_cl5"],
                    "diff_Outflow_minus_Inflow_mo": doi["mean"],
                    "diff_Outflow_minus_Inflow_se_cl5": doi["se_cl5"],
                    "diff_Outflow_minus_Inflow_p_cl5": doi["p_cl5"],
                    "diff_Outflow_minus_Inflow_pct_pos": doi["pct_pos"],
                    "diff_Storage_minus_Inflow_mo": dsi["mean"],
                    "diff_Storage_minus_Inflow_se_cl5": dsi["se_cl5"],
                    "diff_Storage_minus_Inflow_p_cl5": dsi["p_cl5"],
                    "diff_Storage_minus_Outflow_mo": dso["mean"],
                    "diff_Storage_minus_Outflow_se_cl5": dso["se_cl5"],
                    "diff_Storage_minus_Outflow_p_cl5": dso["p_cl5"],
                }
            )
    pd.DataFrame(lag_rows).to_csv(OUT_PHASE2 / "mod4_resopsus_recovery_lags.csv", index=False)

    # 2) Direct Post-Drought Impoundment Fraction & Release-Ratio Suppression Table
    imp_rows: List[Dict[str, object]] = []
    for s_name, s_fn in strata:
        sub = df_ev[s_fn(df_ev)].copy()
        for m_col, m_desc in [
            ("impoundment_frac_0_6m_w", "Impoundment_Fraction_(In-Out)/In_0_6m"),
            ("delta_release_ratio_0_6m_w", "Delta_Release_Ratio_(Out/In)_vs_Clim_0_6m"),
            ("delta_storage_pct_cap_0_6m", "Storage_Refill_Gain_Pct_Capacity_0_6m"),
            ("impoundment_frac_0_3m_w", "Impoundment_Fraction_(In-Out)/In_0_3m"),
            ("delta_release_ratio_0_3m_w", "Delta_Release_Ratio_(Out/In)_vs_Clim_0_3m"),
        ]:
            st = cluster_mean_test(sub, m_col)
            if st is None:
                continue
            imp_rows.append(
                {
                    "stratum": s_name,
                    "metric": m_desc,
                    "n_events": st["n_events"],
                    "n_dams": st["n_dams"],
                    "n_clusters_5deg": st["n_clusters_5deg"],
                    "mean": st["mean"],
                    "se_cl5": st["se_cl5"],
                    "t_cl5": st["t_cl5"],
                    "p_cl5": st["p_cl5"],
                    "median": st["median"],
                    "p25": st["p25"],
                    "p75": st["p75"],
                    "pct_pos": st["pct_pos"],
                    "pct_neg": st["pct_neg"],
                    "p_wilcoxon": st["p_wilcoxon"],
                }
            )
    pd.DataFrame(imp_rows).to_csv(OUT_PHASE2 / "mod4_resopsus_impoundment_metrics.csv", index=False)

    # 3) Composite Trajectories (-6 .. +18 mo)
    cl_arr = np.asarray(traj_cl, dtype=object)
    t_rows = []
    for tk in ["gpp", "inflow", "outflow", "storage"]:
        mat_t = np.vstack(traj_store[tk])
        for ki, tv in enumerate(tau_vec):
            cv = mat_t[:, ki]
            fin = np.isfinite(cv)
            if int(fin.sum()) < 15:
                continue
            tdf = pd.DataFrame({"dam_id": np.arange(int(fin.sum())), "cluster_5deg": cl_arr[fin], "y": cv[fin]})
            rt = cluster_mean_test(tdf, "y")
            t_rows.append(
                {
                    "variable": tk,
                    "tau_mo": int(tv),
                    "n_events": int(fin.sum()),
                    "mean_z_SD": rt["mean"] if rt else np.nan,
                    "se_cl5_SD": rt["se_cl5"] if rt else np.nan,
                }
            )
    pd.DataFrame(t_rows).to_csv(OUT_PHASE2 / "mod4_resopsus_trajectories.csv", index=False)
    logger.info("Saved ResOpsUS impoundment verification tables (%d events across %d dams)", len(df_ev), len(meta_d))


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Phase 2 Module 4: ResOpsUS Observed Reservoir Impoundment Verification ===")
    meta_d, mats = build_or_load_resopsus(logger)
    run_resopsus_analyses(meta_d, mats, logger)
    logger.info("=== Completed Phase 2 Module 4 in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
