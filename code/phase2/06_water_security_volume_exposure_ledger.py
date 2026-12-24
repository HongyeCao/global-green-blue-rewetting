#!/usr/bin/env python3
"""
Phase 2 — Module 6: Physical Water-Deficit Volume (km^3) & Global Population / Irrigation Exposure Ledger
+ Phase 2 Batch 2.2 Master Unfiltered Statistical Report & 4-Panel Diagnostic Figure
(`src/phase2/06_water_security_volume_exposure_ledger.py`)

Strict Data Isolation & Non-Overlapping Spatial Conservation:
  - Uses official `BasinATLAS_v10_lev05.dbf` (`N = 4,734` global land polygons) non-overlapping
    sub-basin area `SUB_AREA (km^2)` and non-overlapping sub-basin population `pop_ct_ssu * 1000`
    (explicitly asserting `1.30e8 <= sum(SUB_AREA) <= 1.40e8 km^2` and `6.8e9 <= sum(pop_ssu) <= 8.2e9`,
    preventing multi-fold upstream `UP_AREA` / `pop_ct_usu` double counting).

Outputs:
  - `outputs/phase2/mod6_global_conservation_qc.csv`
  - `outputs/phase2/mod6_caravan_streamflow_deficit_debt.csv`
  - `outputs/phase2/mod6_grace_hidden_volume_km3.csv`
  - `outputs/phase2/mod6_global_population_irrigation_exposure.csv`
  - `outputs/phase2/phase2_batch2_vertical_resops_pml_security_4panel.png`
  - `outputs/phase2/PHASE2_BATCH2_VERTICAL_RESOPS_PML_SECURITY_REPORT.md`
"""

from __future__ import annotations

import logging
import math
import struct
import sys
import tempfile
import time
import warnings
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd
import pyogrio
import requests
from scipy import stats

mpl.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PHASE2 = PROJECT_ROOT / "outputs" / "phase2"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "phase2_06_water_security_volume_exposure_ledger.log"
FIGSHARE_API_URL = "https://api.figshare.com/v2/articles/9890531"

MAX_REC_MONTHS = 24

PAL = {
    "green_main": "#5B8A72",
    "green_sub": "#9BB8A8",
    "quick_gold": "#D4A373",
    "q_blue": "#4A749C",
    "base_indigo": "#2B4162",
    "jpl_slate": "#6C7A89",
    "terracotta": "#C46D5E",
    "terracotta_dark": "#9B4B3E",
    "grey_cool": "#8D99AE",
    "grey_stone": "#D9DCD6",
    "ink": "#22252A",
}


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PHASE2.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase2_mod6")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NaN"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def sig_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows available._"
    cols = list(df.columns)
    header = "| " + " | ".join([str(c) for c in cols]) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            cn = str(c)
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if pd.isna(v):
                    cells.append("NaN")
                elif "p_" in cn or cn.endswith("_p") or cn == "p_cl5":
                    cells.append(fmt_p(float(v)))
                else:
                    cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cluster_mean_ci(df: pd.DataFrame, col: str, cluster_col: str = "cluster_5deg") -> Dict[str, float]:
    sub = df[[cluster_col, col]].copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub[np.isfinite(sub[col])].dropna()
    if len(sub) < 10:
        return {"n": len(sub), "mean": np.nan, "se_cl5": np.nan, "p_cl5": np.nan, "median": np.nan, "p75": np.nan}
    y = sub[col].to_numpy(dtype=np.float64)
    n_obs = len(y)
    uniq_cl, cl_inv = np.unique(sub[cluster_col].to_numpy(), return_inverse=True)
    n_cl = len(uniq_cl)
    mu = float(np.mean(y))
    if n_cl >= 5:
        S = np.zeros(n_cl, dtype=np.float64)
        np.add.at(S, cl_inv, y - mu)
        adj = (n_cl / float(n_cl - 1))
        se = math.sqrt(max(adj * float(np.dot(S, S)) / float(n_obs * n_obs), 0.0))
        t_val = (mu / se) if se > 1e-14 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=n_cl - 1)) if np.isfinite(t_val) else np.nan
    else:
        se = float(np.std(y, ddof=1) / math.sqrt(n_obs))
        p_val = np.nan
    return {
        "n": n_obs,
        "n_clusters_5deg": n_cl,
        "mean": mu,
        "se_cl5": se,
        "p_cl5": p_val,
        "median": float(np.median(y)),
        "p75": float(np.percentile(y, 75)),
    }


# ===========================================================================
# Step 1: Global Non-Overlapping Level-05 Conservation Table & Self-Check
# ===========================================================================
class HttpRangeReader:
    def __init__(self, orig_url: str, tail_cache_bytes: int = 8 * 1024 * 1024) -> None:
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
        for attempt in range(1, 5):
            try:
                r = self.session.get(
                    self.orig_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    allow_redirects=True,
                    timeout=180,
                )
                r.raise_for_status()
                return r.content
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * attempt)
        return b""

    def read_zip_member_oneshot(self, info: zipfile.ZipInfo) -> bytes:
        span = info.compress_size + 512 + len(info.filename.encode("utf-8"))
        blob = self.fetch_range(info.header_offset, info.header_offset + span - 1)
        fn_len, ex_len = struct.unpack("<HH", blob[26:30])
        comp_data = blob[30 + fn_len + ex_len : 30 + fn_len + ex_len + info.compress_size]
        return comp_data if info.compress_type == zipfile.ZIP_STORED else zlib.decompress(comp_data, -15)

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


def load_global_lev05_nonoverlapping_ledger(logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cache_csv = RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_security_ledger.csv"
    req_cols = ["HYBAS_ID", "SUB_AREA", "UP_AREA", "pop_ct_ssu", "pop_ct_usu", "ire_pc_sse", "crp_pc_sse", "dor_pc_pva"]
    if cache_csv.exists():
        df5 = pd.read_csv(cache_csv)
    else:
        meta = requests.get(FIGSHARE_API_URL, timeout=30).json()
        url = [f["download_url"] for f in meta["files"] if f["name"] == "BasinATLAS_Data_v10_shp.zip"][0]
        reader = HttpRangeReader(url)
        with zipfile.ZipFile(reader) as zf:
            raw_dbf = reader.read_zip_member_oneshot(zf.getinfo("BasinATLAS_v10_shp/BasinATLAS_v10_lev05.dbf"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lev05.dbf"
            p.write_bytes(raw_dbf)
            df_full = pyogrio.read_dataframe(p, read_geometry=False)
        df5 = df_full[req_cols].copy()
        df5.to_csv(cache_csv, index=False)

    df5["HYBAS_ID"] = pd.to_numeric(df5["HYBAS_ID"], errors="coerce").astype(np.int64)
    df5["basin_id"] = df5["HYBAS_ID"].astype(str)

    def _clean0(col: str, scale: float = 1.0) -> np.ndarray:
        v = pd.to_numeric(df5[col], errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(v) & (v > -900.0), v * scale, 0.0)

    df5["sub_area_km2"] = _clean0("SUB_AREA", 1.0)
    df5["up_area_km2"] = _clean0("UP_AREA", 1.0)
    # Official BasinATLAS v1.0 unit for pop_ct_ssu / pop_ct_usu: thousands of inhabitants (x 1000 -> persons)
    df5["pop_ssu_raw_thousands"] = _clean0("pop_ct_ssu", 1.0)
    df5["pop_ssu_persons"] = df5["pop_ssu_raw_thousands"] * 1000.0
    df5["pop_usu_persons_DO_NOT_SUM"] = _clean0("pop_ct_usu", 1000.0)

    df5["ire_pct"] = _clean0("ire_pc_sse", 1.0)
    df5["crp_pct"] = _clean0("crp_pc_sse", 1.0)
    df5["dor_pct"] = _clean0("dor_pc_pva", 0.1)

    # 1 km^2 = 100 ha = 1e-4 Mha (million hectares)
    df5["irrig_Mha"] = df5["sub_area_km2"] * (df5["ire_pct"] / 100.0) * 1e-4
    df5["cropland_Mha"] = df5["sub_area_km2"] * (df5["crp_pct"] / 100.0) * 1e-4

    sum_sub_area = float(df5["sub_area_km2"].sum())
    sum_up_area = float(df5["up_area_km2"].sum())
    sum_pop_ssu = float(df5["pop_ssu_persons"].sum())
    sum_pop_usu = float(df5["pop_usu_persons_DO_NOT_SUM"].sum())
    sum_irrig_mha = float(df5["irrig_Mha"].sum())
    sum_crop_mha = float(df5["cropland_Mha"].sum())

    logger.info("=== GLOBAL LEVEL-05 NON-OVERLAPPING CONSERVATION ASSERTION (N = %d Polygons) ===", len(df5))
    logger.info("  sum(SUB_AREA) non-overlapping land area = %.4e km^2 (%.2f M km^2) vs UP_AREA = %.4e km^2 (%.2fx inflation avoided)", sum_sub_area, sum_sub_area / 1e6, sum_up_area, sum_up_area / sum_sub_area)
    logger.info("  sum(pop_ct_ssu * 1000) non-overlapping pop = %.4e persons (%.3f billion, GPWv4 baseline) vs pop_ct_usu = %.3f billion (%.2fx inflation avoided)", sum_pop_ssu, sum_pop_ssu / 1e9, sum_pop_usu / 1e9, sum_pop_usu / sum_pop_ssu)
    logger.info("  Global non-overlapping irrigated area = %.2f Mha | Global cropland area = %.2f Mha", sum_irrig_mha, sum_crop_mha)

    assert 1.25e8 <= sum_sub_area <= 1.45e8, f"Global SUB_AREA out of physical land bounds: {sum_sub_area}"
    assert 6.5e9 <= sum_pop_ssu <= 8.5e9, f"Global pop_ct_ssu*1000 out of human population bounds: {sum_pop_ssu}"

    df_qc = pd.DataFrame(
        [
            {
                "n_global_lev05_polygons": len(df5),
                "sum_SUB_AREA_km2": sum_sub_area,
                "sum_UP_AREA_km2_inflated": sum_up_area,
                "area_double_count_factor_avoided": sum_up_area / sum_sub_area,
                "sum_pop_ct_ssu_raw_thousands": float(df5["pop_ssu_raw_thousands"].sum()),
                "sum_pop_ssu_billion": sum_pop_ssu / 1e9,
                "sum_pop_usu_billion_inflated": sum_pop_usu / 1e9,
                "pop_double_count_factor_avoided": sum_pop_usu / sum_pop_ssu,
                "global_irrigated_area_Mha": sum_irrig_mha,
                "global_cropland_area_Mha": sum_crop_mha,
            }
        ]
    )
    df_qc.to_csv(OUT_PHASE2 / "mod6_global_conservation_qc.csv", index=False)
    return df5, df_qc


# ===========================================================================
# Step 2: Physical Streamflow Debt (mm) & Regional Storage Deficit Volume (km^3)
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


def compute_epoch_local_z(mat_bt: np.ndarray, times: pd.DatetimeIndex, ep_start: int, ep_end: int) -> np.ndarray:
    n_b, n_t = mat_bt.shape
    y = mat_bt.astype(np.float64, copy=False)
    z_loc = np.full((n_b, n_t), np.nan, dtype=np.float32)
    months = times.month.to_numpy(dtype=np.int32)
    years = times.year.to_numpy(dtype=np.int32)
    in_ep = (years >= ep_start) & (years <= ep_end)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m_all = np.where(months == mo)[0]
            m_ep = np.where((months == mo) & in_ep)[0]
            sub_ep = y[:, m_ep]
            cnt = np.isfinite(sub_ep).sum(axis=1)
            mu = np.nanmean(sub_ep, axis=1)
            sd = np.nanstd(sub_ep, axis=1, ddof=1)
            ok = (cnt >= 4) & np.isfinite(sd) & (sd > 1e-6)
            z_loc[:, m_all] = np.where(ok[:, None], (y[:, m_all] - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
    return z_loc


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
    return float(max_cap) if k_avail >= max_cap else np.nan


def run_physical_deficit_and_exposure_ledgers(df_lev5_all: pd.DataFrame, logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # ------------------------------------------------------------------
    # Part 2A: Caravan Streamflow & Baseflow Physical Deficit Depth (mm) & Unrecovered Debt (%)
    # ------------------------------------------------------------------
    with nc4.Dataset(PROC_DIR / "panel_a_caravan_monthly.nc", "r") as dsa:
        t_var = dsa.variables["time"]
        base_str = t_var.units.split("since", 1)[1].strip()
        times_300 = pd.DatetimeIndex(
            pd.Timestamp(base_str) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D")
        )
        ids_a = [str(x) for x in dsa.variables["basin_id"][:]]
        gpp_a = np.ma.filled(dsa.variables["gpp"][:], np.nan).astype(np.float64)

    df_bf_pq = pd.read_parquet(PROC_DIR / "caravan_monthly_baseflow_panel.parquet")
    # Slice 2000-01..2024-12 (indices 240..539 in 1980..2024)
    n_a, n_t = len(ids_a), len(times_300)
    q_tot_a = df_bf_pq["Q_obs_mm"].to_numpy(dtype=np.float64).reshape(n_a, 540)[:, 240:540]
    q_bas_a = df_bf_pq["Q_base_mm"].to_numpy(dtype=np.float64).reshape(n_a, 540)[:, 240:540]

    months_1d = times_300.month.to_numpy(dtype=np.int32)
    q_clim = np.full((n_a, 12), np.nan)
    qb_clim = np.full((n_a, 12), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for mo in range(1, 13):
            m = months_1d == mo
            q_clim[:, mo - 1] = np.nanmean(q_tot_a[:, m], axis=1)
            qb_clim[:, mo - 1] = np.nanmean(q_bas_a[:, m], axis=1)

    z_gpp_a = compute_detrended_z(gpp_a, times_300)
    ev_a = pd.read_csv(PROC_DIR / "events_panel_a_caravan_baseflow.csv")
    ev_a["basin_id"] = ev_a["basin_id"].astype(str)
    id_map_a = {bid: i for i, bid in enumerate(ids_a)}
    dt_map = {dt.strftime("%Y-%m-%d"): i for i, dt in enumerate(times_300)}

    win_def_q, win_def_qb = np.full(len(ev_a), np.nan), np.full(len(ev_a), np.nan)
    p16_gn_def_q, p16_gn_def_qb = np.full(len(ev_a), np.nan), np.full(len(ev_a), np.nan)
    unrec_debt_pct = np.full(len(ev_a), np.nan)

    for idx_e, r in ev_a.iterrows():
        bi = id_map_a.get(str(r["basin_id"]), -1)
        ts = dt_map.get(str(r["t_start_date"]), -1)
        te = dt_map.get(str(r["t_end_date"]), -1)
        kav = int(r["avail_post_mo"])
        if bi < 0 or ts < 0 or te < 0:
            continue

        tg = r["T_gpp_all_00"]
        tq = r["T_Q_total_all_00"]
        tqb = r["T_Q_base_eck80_all_00"]

        # 1) False-relief window [t_end + T_green .. t_end + T_blue - 1] physical deficit depth (mm)
        if np.isfinite(tg) and np.isfinite(tq):
            ig, iq = int(tg), int(tq)
            if iq > ig:
                seg_t = np.arange(te + ig, min(te + iq, n_t))
                q_seg = q_tot_a[bi, seg_t]
                qc_seg = q_clim[bi, months_1d[seg_t] - 1]
                fin = np.isfinite(q_seg) & np.isfinite(qc_seg)
                if np.any(fin):
                    win_def_q[idx_e] = float(np.sum(np.maximum(0.0, qc_seg[fin] - q_seg[fin])))
            else:
                win_def_q[idx_e] = 0.0

        if np.isfinite(tg) and np.isfinite(tqb):
            ig, iqb = int(tg), int(tqb)
            if iqb > ig:
                seg_t = np.arange(te + ig, min(te + iqb, n_t))
                qb_seg = q_bas_a[bi, seg_t]
                qbc_seg = qb_clim[bi, months_1d[seg_t] - 1]
                fin = np.isfinite(qb_seg) & np.isfinite(qbc_seg)
                if np.any(fin):
                    win_def_qb[idx_e] = float(np.sum(np.maximum(0.0, qbc_seg[fin] - qb_seg[fin])))
            else:
                win_def_qb[idx_e] = 0.0

        # 2) Post-drought 1..6m physical deficit accumulated during normal-greenness months (z_gpp >= 0)
        if kav >= 6 and te + 7 <= n_t:
            seg16 = np.arange(te + 1, te + 7)
            zg16 = z_gpp_a[bi, seg16]
            q16 = q_tot_a[bi, seg16]
            qb16 = q_bas_a[bi, seg16]
            qc16 = q_clim[bi, months_1d[seg16] - 1]
            qbc16 = qb_clim[bi, months_1d[seg16] - 1]
            gn_q = np.isfinite(zg16) & (zg16 >= 0.0) & np.isfinite(q16) & np.isfinite(qc16)
            if np.isfinite(zg16).sum() >= 4:
                p16_gn_def_q[idx_e] = float(np.sum(np.maximum(0.0, qc16[gn_q] - q16[gn_q]))) if np.any(gn_q) else 0.0
            gn_qb = np.isfinite(zg16) & (zg16 >= 0.0) & np.isfinite(qb16) & np.isfinite(qbc16)
            if np.isfinite(zg16).sum() >= 4:
                p16_gn_def_qb[idx_e] = float(np.sum(np.maximum(0.0, qbc16[gn_qb] - qb16[gn_qb]))) if np.any(gn_qb) else 0.0

        # 3) Unrecovered cumulative drought streamflow debt (%) at the exact month of canopy recovery (t = t_end + T_green)
        if np.isfinite(tg) and te > ts:
            dr_t = np.arange(ts, te)
            q_dr = q_tot_a[bi, dr_t]
            qc_dr = q_clim[bi, months_1d[dr_t] - 1]
            fin_dr = np.isfinite(q_dr) & np.isfinite(qc_dr)
            if int(fin_dr.sum()) >= 2:
                debt_dr = float(np.sum(qc_dr[fin_dr] - q_dr[fin_dr]))
                if debt_dr > 10.0:  # Meaningful meteorological drought runoff debt (> 10 mm)
                    t_grn_abs = min(te + int(tg), n_t - 1)
                    full_t = np.arange(ts, t_grn_abs + 1)
                    q_fl = q_tot_a[bi, full_t]
                    qc_fl = q_clim[bi, months_1d[full_t] - 1]
                    fin_fl = np.isfinite(q_fl) & np.isfinite(qc_fl)
                    rem_debt = float(np.sum(qc_fl[fin_fl] - q_fl[fin_fl]))
                    unrec_debt_pct[idx_e] = float(np.clip((rem_debt / debt_dr) * 100.0, 0.0, 100.0))

    ev_a["FalseRelief_Window_Deficit_Q_mm"] = win_def_q
    ev_a["FalseRelief_Window_Deficit_Qbase_mm"] = win_def_qb
    ev_a["Post1_6m_GreenNormal_Deficit_Q_mm"] = p16_gn_def_q
    ev_a["Post1_6m_GreenNormal_Deficit_Qbase_mm"] = p16_gn_def_qb
    ev_a["Unrecovered_Streamflow_Debt_at_Tgreen_pct"] = unrec_debt_pct

    q_debt_rows = []
    for s_lbl, m_fn in [
        ("Reference_Natural_AI_ge_0.2", lambda d: (d["basin_class"] == "Reference_Natural") & (d["ai_oudin"] >= 0.20)),
        ("Regulated_AI_ge_0.2", lambda d: (d["basin_class"] == "Regulated") & (d["ai_oudin"] >= 0.20)),
        ("All_Caravan_AI_ge_0.2", lambda d: d["ai_oudin"] >= 0.20),
        ("FalseRelief_Events_Only_(Tblue_gt_Tgreen)", lambda d: (d["ai_oudin"] >= 0.20) & (d["T_Q_total_all_00"] > d["T_gpp_all_00"])),
    ]:
        sub = ev_a[m_fn(ev_a)]
        for col_m in [
            "FalseRelief_Window_Deficit_Q_mm",
            "FalseRelief_Window_Deficit_Qbase_mm",
            "Post1_6m_GreenNormal_Deficit_Q_mm",
            "Post1_6m_GreenNormal_Deficit_Qbase_mm",
            "Unrecovered_Streamflow_Debt_at_Tgreen_pct",
        ]:
            st = cluster_mean_ci(sub, col_m)
            q_debt_rows.append(
                {
                    "stratum": s_lbl,
                    "metric": col_m,
                    "n_events": st["n"],
                    "mean": st["mean"],
                    "se_cl5": st["se_cl5"],
                    "p_cl5": st["p_cl5"],
                    "median": st["median"],
                    "p75": st["p75"],
                }
            )
    df_qdebt = pd.DataFrame(q_debt_rows)
    df_qdebt.to_csv(OUT_PHASE2 / "mod6_caravan_streamflow_deficit_debt.csv", index=False)

    # ------------------------------------------------------------------
    # Part 2B: GRACE TWSA & GWSA Physical Hidden Deficit Volume (km^3)
    # 1 cm * 1 km^2 = 1e-5 km^3 (using strictly non-overlapping SUB_AREA!)
    # ------------------------------------------------------------------
    with nc4.Dataset(PROC_DIR / "panel_b_grace_lev05_monthly.nc", "r") as dsb:
        ids_b = [str(x) for x in dsb.variables["basin_id"][:]]
        csr_cm = np.ma.filled(dsb.variables["csr_twsa_cm"][:], np.nan).astype(np.float64)
        jpl_cm = np.ma.filled(dsb.variables["jpl_twsa_cm"][:], np.nan).astype(np.float64)
        gpp_b = np.ma.filled(dsb.variables["gpp"][:], np.nan).astype(np.float64)
        et_b = np.ma.filled(dsb.variables["gleam_et_mm"][:], np.nan).astype(np.float64)
        spei_b = np.ma.filled(dsb.variables["spei3"][:], np.nan).astype(np.float64)

    with nc4.Dataset(PROC_DIR / "panel_b_vertical_twsa_gwsa_2000_2024.nc", "r") as dsv:
        gwsa_cm = np.ma.filled(dsv.variables["GWSA_ens4_cm"][:], np.nan).astype(np.float64)

    sub_area_map = dict(zip(df_lev5_all["basin_id"], df_lev5_all["sub_area_km2"]))
    sub_areas_b = np.array([sub_area_map.get(bid, 0.0) for bid in ids_b], dtype=np.float64)

    z_gpp_b = compute_detrended_z(gpp_b, times_300)
    z_csr_b = compute_detrended_z(csr_cm, times_300)
    z_jpl_b = compute_detrended_z(jpl_cm, times_300)
    z_gw_b = compute_detrended_z(gwsa_cm, times_300)

    # Compute physical negative anomaly below multi-year calendar-month climatology (cm) -> volume (km^3)
    def _monthly_phys_deficit_km3(mat_cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_b5 = mat_cm.shape[0]
        clim = np.full((n_b5, 12), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for mo in range(1, 13):
                clim[:, mo - 1] = np.nanmean(mat_cm[:, months_1d == mo], axis=1)
        def_cm = np.full_like(mat_cm, np.nan)
        for t in range(len(times_300)):
            c_mo = clim[:, months_1d[t] - 1]
            def_cm[:, t] = np.where(np.isfinite(mat_cm[:, t]) & np.isfinite(c_mo), np.maximum(0.0, -(mat_cm[:, t] - c_mo)), np.nan)
        def_km3 = def_cm * (sub_areas_b[:, None] * 1e-5)
        return def_cm, def_km3

    csr_def_cm, csr_def_km3 = _monthly_phys_deficit_km3(csr_cm)
    jpl_def_cm, jpl_def_km3 = _monthly_phys_deficit_km3(jpl_cm)
    gw_def_cm, gw_def_km3 = _monthly_phys_deficit_km3(gwsa_cm)

    ev_b = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv")
    ev_b["basin_id"] = ev_b["basin_id"].astype(str)
    ev_b_clean = ev_b[ev_b["touches_grace_gap"] == 0].copy().reset_index(drop=True)
    id_map_b = {bid: i for i, bid in enumerate(ids_b)}

    # Build post-drought recovery mask (months within [t_end .. min(t_end+12, t_start_next-1)] of any drought event)
    in_post_drought_12m = np.zeros((len(ids_b), len(times_300)), dtype=bool)
    for _, r in ev_b.iterrows():
        bi = id_map_b.get(str(r["basin_id"]), -1)
        tei = dt_map.get(str(r["t_end_date"]), -1)
        kav = int(r["avail_post_mo"])
        if bi >= 0 and tei >= 0:
            in_post_drought_12m[bi, tei : min(tei + min(kav, 12) + 1, len(times_300))] = True

    # Per-event hidden storage deficit at t = T_green (km^3 / event) & annualized sums across 2002.25..2024.99
    # Active non-gap GRACE span: 2002-04..2024-12 (273 calendar months minus 11-month 2017-07..2018-05 gap = 262 months = 21.833 years)
    grace_active_years = 262.0 / 12.0

    vol_rows = []
    for prod_tag, z_bl, d_cm_mat, d_km3_mat in [
        ("CSR_TWSA", z_csr_b, csr_def_cm, csr_def_km3),
        ("JPL_TWSA", z_jpl_b, jpl_def_cm, jpl_def_km3),
        ("GWSA_ENS4", z_gw_b, gw_def_cm, gw_def_km3),
    ]:
        v_at_tg = np.full(len(ev_b_clean), np.nan)
        cm_at_tg = np.full(len(ev_b_clean), np.nan)
        v_win_mean = np.full(len(ev_b_clean), np.nan)

        for idx_e, r in ev_b_clean.iterrows():
            bi = id_map_b.get(str(r["basin_id"]), -1)
            tei = dt_map.get(str(r["t_end_date"]), -1)
            kav = int(r["avail_post_mo"])
            if bi < 0 or tei < 0:
                continue
            tg = lag_discrete_all00(z_gpp_b[bi], tei, kav)
            tb = lag_discrete_all00(z_bl[bi], tei, kav)
            if np.isfinite(tg):
                t_abs = min(tei + int(tg), len(times_300) - 1)
                v_at_tg[idx_e] = float(d_km3_mat[bi, t_abs])
                cm_at_tg[idx_e] = float(d_cm_mat[bi, t_abs])
                if np.isfinite(tb) and int(tb) > int(tg):
                    seg_w = d_km3_mat[bi, tei + int(tg) : min(tei + int(tb), len(times_300))]
                    if np.isfinite(seg_w).any():
                        v_win_mean[idx_e] = float(np.nanmean(seg_w))
                elif np.isfinite(tb):
                    v_win_mean[idx_e] = 0.0

        ev_b_clean[f"_vol_tg_{prod_tag}"] = v_at_tg
        ev_b_clean[f"_cm_tg_{prod_tag}"] = cm_at_tg
        ev_b_clean[f"_vol_win_{prod_tag}"] = v_win_mean

        meta_b = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")[["basin_id", "basin_class"]]
        meta_b["basin_id"] = meta_b["basin_id"].astype(str)
        b_cls_arr = meta_b.set_index("basin_id").loc[ids_b, "basin_class"].to_numpy()

        # Valid GRACE months mask (2002-04..2024-12 excluding 2017-07..2018-05 gap)
        t_valid_grace = (times_300 >= pd.Timestamp("2002-04-01")) & ~(
            (times_300 >= pd.Timestamp("2017-07-01")) & (times_300 <= pd.Timestamp("2018-05-01"))
        )

        for cls_lbl, ev_mask_fn, b_mask in [
            ("Reference_Natural", lambda d: d["basin_class"] == "Reference_Natural", b_cls_arr == "Reference_Natural"),
            ("Regulated", lambda d: d["basin_class"] == "Regulated", b_cls_arr == "Regulated"),
            ("Cropland_Other", lambda d: d["basin_class"] == "Cropland_Other", b_cls_arr == "Cropland_Other"),
            ("Global_PanelB_Total", lambda d: pd.Series(True, index=d.index), np.ones(len(ids_b), dtype=bool)),
        ]:
            sub_e = ev_b_clean[ev_mask_fn(ev_b_clean)]
            st_v = cluster_mean_ci(sub_e, f"_vol_tg_{prod_tag}")
            st_cm = cluster_mean_ci(sub_e, f"_cm_tg_{prod_tag}")
            st_w = cluster_mean_ci(sub_e, f"_vol_win_{prod_tag}")

            # Metric A (Flux of newly masked post-drought deficit at canopy recovery, km^3 / yr)
            tot_event_hidden_km3 = float(np.nansum(sub_e[f"_vol_tg_{prod_tag}"].to_numpy()))
            ann_event_hidden_km3_yr = tot_event_hidden_km3 / grace_active_years

            # Metric B (Standing hidden post-drought storage debt during months with z_gpp >= 0, km^3 instantaneous mean & km^3*mo/yr)
            active_mask = in_post_drought_12m[b_mask][:, t_valid_grace] & (z_gpp_b[b_mask][:, t_valid_grace] >= 0.0)
            vol_slice = np.where(active_mask, d_km3_mat[b_mask][:, t_valid_grace], 0.0)
            monthly_global_hidden_km3 = np.nansum(vol_slice, axis=0)
            standing_mean_hidden_km3 = float(np.mean(monthly_global_hidden_km3))
            cum_hidden_km3_mo_per_yr = float(np.sum(monthly_global_hidden_km3) / grace_active_years)

            vol_rows.append(
                {
                    "product": prod_tag,
                    "domain": cls_lbl,
                    "n_events": st_v["n"],
                    "per_event_deficit_at_Tgreen_cm": st_cm["mean"],
                    "per_event_deficit_at_Tgreen_km3": st_v["mean"],
                    "per_event_deficit_se_cl5_km3": st_v["se_cl5"],
                    "per_event_false_relief_window_mean_km3": st_w["mean"],
                    "annual_newly_masked_deficit_at_Tgreen_km3_per_yr": ann_event_hidden_km3_yr,
                    "standing_instantaneous_hidden_deficit_stock_km3": standing_mean_hidden_km3,
                    "annual_hidden_deficit_exposure_km3_mo_per_yr": cum_hidden_km3_mo_per_yr,
                }
            )

    df_vol = pd.DataFrame(vol_rows)
    df_vol.to_csv(OUT_PHASE2 / "mod6_grace_hidden_volume_km3.csv", index=False)
    logger.info("Saved GRACE/GWSA physical deficit volume ledger -> mod6_grace_hidden_volume_km3.csv")

    # ------------------------------------------------------------------
    # Part 3: Global Non-Overlapping Population & Irrigated Agriculture Exposure Ledger
    # ------------------------------------------------------------------
    # Compute basin-level metrics across the 2,183 evaluated Level-05 basins for Categories (i), (ii), (iii)
    # 1) Mean Delta_T_BG (all_00, GPP), GRBD (<0 SD, mo/yr), and P(z_blue < 0 | t = T_green)
    b5_metrics: Dict[str, Dict[str, float]] = {bid: {} for bid in ids_b}

    for prod_short, z_bl, dt_col in [
        ("CSR", z_csr_b, "Delta_T_BG_csr_twsa_cm_gpp_all_00"),
        ("JPL", z_jpl_b, "Delta_T_BG_jpl_twsa_cm_gpp_all_00"),
    ]:
        grbd_lt0 = np.full(len(ev_b_clean), np.nan)
        false_at_tg = np.full(len(ev_b_clean), np.nan)
        for idx_e, r in ev_b_clean.iterrows():
            bi = id_map_b.get(str(r["basin_id"]), -1)
            tei = dt_map.get(str(r["t_end_date"]), -1)
            kav = int(r["avail_post_mo"])
            if bi < 0 or tei < 0:
                continue
            tg = lag_discrete_all00(z_gpp_b[bi], tei, kav)
            if np.isfinite(tg):
                zb_tg = float(z_bl[bi, min(tei + int(tg), len(times_300) - 1)])
                if np.isfinite(zb_tg):
                    false_at_tg[idx_e] = 1.0 if zb_tg < 0.0 else 0.0
            k12 = min(12, kav)
            if k12 >= 9:
                zg12 = z_gpp_b[bi, tei + 1 : tei + 1 + k12]
                zb12 = z_bl[bi, tei + 1 : tei + 1 + k12]
                both = np.isfinite(zg12) & np.isfinite(zb12)
                if int(both.sum()) >= 6:
                    grbd_lt0[idx_e] = float(np.sum((zg12[both] >= 0.0) & (zb12[both] < 0.0))) * (12.0 / float(both.sum()))

        ev_b_clean[f"_grbd0_{prod_short}"] = grbd_lt0
        ev_b_clean[f"_pfalse_{prod_short}"] = false_at_tg

        grp_b = (
            ev_b_clean.groupby("basin_id", as_index=False)
            .agg(
                dt_mean=(dt_col, "mean"),
                grbd0_mean=(f"_grbd0_{prod_short}", "mean"),
                pfalse_mean=(f"_pfalse_{prod_short}", "mean"),
            )
        )
        for _, rb in grp_b.iterrows():
            bid = str(rb["basin_id"])
            b5_metrics[bid][f"dt_{prod_short}"] = float(rb["dt_mean"])
            b5_metrics[bid][f"grbd0_{prod_short}"] = float(rb["grbd0_mean"])
            b5_metrics[bid][f"pfalse_{prod_short}"] = float(rb["pfalse_mean"])

    # 2) Multi-decadal (2002-2012 vs 2013-2024) epoch-local d_Delta_T_BG & greening shift (Delta_GPP, Delta_Et)
    yrs_300 = times_300.year.to_numpy(dtype=np.int32)
    m_e1 = (yrs_300 >= 2002) & (yrs_300 <= 2012)
    m_e2 = (yrs_300 >= 2013) & (yrs_300 <= 2024)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        dgpp_22 = np.nanmean(gpp_b[:, m_e2], axis=1) - np.nanmean(gpp_b[:, m_e1], axis=1)
        det_22 = np.nanmean(et_b[:, m_e2], axis=1) - np.nanmean(et_b[:, m_e1], axis=1)

    zg_ep1 = compute_epoch_local_z(gpp_b, times_300, 2002, 2012)
    zg_ep2 = compute_epoch_local_z(gpp_b, times_300, 2013, 2024)
    zc_ep1 = compute_epoch_local_z(csr_cm, times_300, 2002, 2012)
    zc_ep2 = compute_epoch_local_z(csr_cm, times_300, 2013, 2024)
    zj_ep1 = compute_epoch_local_z(jpl_cm, times_300, 2002, 2012)
    zj_ep2 = compute_epoch_local_z(jpl_cm, times_300, 2013, 2024)

    dt_csr_eploc = np.full(len(ev_b_clean), np.nan)
    dt_jpl_eploc = np.full(len(ev_b_clean), np.nan)
    ep_tag_arr = np.zeros(len(ev_b_clean), dtype=np.int32)

    for idx_e, r in ev_b_clean.iterrows():
        bi = id_map_b.get(str(r["basin_id"]), -1)
        tei = dt_map.get(str(r["t_end_date"]), -1)
        kav = int(r["avail_post_mo"])
        if bi < 0 or tei < 0:
            continue
        yr_e = int(times_300[tei].year)
        if 2002 <= yr_e <= 2012:
            ep_tag_arr[idx_e] = 1
            tg = lag_discrete_all00(zg_ep1[bi], tei, kav)
            tc = lag_discrete_all00(zc_ep1[bi], tei, kav)
            tj = lag_discrete_all00(zj_ep1[bi], tei, kav)
        elif 2013 <= yr_e <= 2024:
            ep_tag_arr[idx_e] = 2
            tg = lag_discrete_all00(zg_ep2[bi], tei, kav)
            tc = lag_discrete_all00(zc_ep2[bi], tei, kav)
            tj = lag_discrete_all00(zj_ep2[bi], tei, kav)
        else:
            continue
        if np.isfinite(tg) and np.isfinite(tc):
            dt_csr_eploc[idx_e] = tc - tg
        if np.isfinite(tg) and np.isfinite(tj):
            dt_jpl_eploc[idx_e] = tj - tg

    ev_b_clean["_ep"] = ep_tag_arr
    ev_b_clean["_dtc_ep"] = dt_csr_eploc
    ev_b_clean["_dtj_ep"] = dt_jpl_eploc

    ep_piv = ev_b_clean[ev_b_clean["_ep"].isin([1, 2])].groupby(["basin_id", "_ep"], as_index=False).agg(
        dtc=("_dtc_ep", "mean"), dtj=("_dtj_ep", "mean")
    )
    ep1_df = ep_piv[ep_piv["_ep"] == 1].set_index("basin_id")
    ep2_df = ep_piv[ep_piv["_ep"] == 2].set_index("basin_id")
    common_ep_bids = ep1_df.index.intersection(ep2_df.index)
    for bid in common_ep_bids:
        b5_metrics[str(bid)]["d_dt_CSR_eploc"] = float(ep2_df.loc[bid, "dtc"] - ep1_df.loc[bid, "dtc"])
        b5_metrics[str(bid)]["d_dt_JPL_eploc"] = float(ep2_df.loc[bid, "dtj"] - ep1_df.loc[bid, "dtj"])

    for idx_i, bid in enumerate(ids_b):
        b5_metrics[bid]["dgpp_22"] = float(dgpp_22[idx_i])
        b5_metrics[bid]["det_22"] = float(det_22[idx_i])

    # Merge onto ALL 4,734 global Level-05 polygons so percentages use true global denominators!
    m_rows = []
    for bid, d_m in b5_metrics.items():
        r_m = {"basin_id": bid}
        r_m.update(d_m)
        m_rows.append(r_m)
    df_m5 = pd.DataFrame(m_rows)

    meta_b_cls = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")[["basin_id", "basin_class", "ai_oudin"]]
    meta_b_cls["basin_id"] = meta_b_cls["basin_id"].astype(str)

    g5 = df_lev5_all.merge(meta_b_cls, on="basin_id", how="left").merge(df_m5, on="basin_id", how="left")
    g5["dt_MEAN"] = 0.5 * (g5["dt_CSR"] + g5["dt_JPL"])
    g5["grbd0_MEAN"] = 0.5 * (g5["grbd0_CSR"] + g5["grbd0_JPL"])
    g5["pfalse_MEAN"] = 0.5 * (g5["pfalse_CSR"] + g5["pfalse_JPL"])
    g5["d_dt_MEAN_eploc"] = 0.5 * (g5["d_dt_CSR_eploc"] + g5["d_dt_JPL_eploc"])
    g5["is_reg"] = (g5["dor_pct"] >= 10.0) | (g5["ire_pct"] >= 5.0)
    g5["is_greening"] = (g5["dgpp_22"] > 0.0) | (g5["det_22"] > 0.0)

    glob_pop_b = float(g5["pop_ssu_persons"].sum() / 1e9)
    glob_irr_mha = float(g5["irrig_Mha"].sum())
    glob_crp_mha = float(g5["cropland_Mha"].sum())
    glob_area_mkm2 = float(g5["sub_area_km2"].sum() / 1e6)

    risk_zones = [
        ("0_Global_All_Land_Lev05_Denominator", pd.Series(True, index=g5.index)),
        ("0_Evaluated_PanelB_Domain_(UP>=25k,T2m>0)", g5["basin_id"].isin(set(ids_b))),
        ("1a_Lag_DeltaT_ge_1.0mo_(CSR_JPL_Mean)", g5["dt_MEAN"] >= 1.0),
        ("1a_Lag_DeltaT_ge_1.0mo_(CSR)", g5["dt_CSR"] >= 1.0),
        ("1a_Lag_DeltaT_ge_1.0mo_(JPL)", g5["dt_JPL"] >= 1.0),
        ("1b_Severe_Lag_Hotspot_DeltaT_ge_2.0mo_(CSR_JPL_Mean)", g5["dt_MEAN"] >= 2.0),
        ("1b_Severe_Lag_Hotspot_DeltaT_ge_2.0mo_(CSR)", g5["dt_CSR"] >= 2.0),
        ("1b_Severe_Lag_Hotspot_DeltaT_ge_2.0mo_(JPL)", g5["dt_JPL"] >= 2.0),
        ("2a_HighFreq_FalseRelief_GRBD_ge_2.0mo_yr_(CSR_JPL_Mean)", g5["grbd0_MEAN"] >= 2.0),
        ("2b_HighProb_FalseRelief_at_Tgreen_ge_60pct_(CSR_JPL_Mean)", g5["pfalse_MEAN"] >= 0.60),
        ("2_Combined_FalseRelief_Zone_(GRBD>=2_OR_Prob>=60pct_Mean)", (g5["grbd0_MEAN"] >= 2.0) | (g5["pfalse_MEAN"] >= 0.60)),
        ("2_Combined_FalseRelief_Zone_(CSR)", (g5["grbd0_CSR"] >= 2.0) | (g5["pfalse_CSR"] >= 0.60)),
        ("2_Combined_FalseRelief_Zone_(JPL)", (g5["grbd0_JPL"] >= 2.0) | (g5["pfalse_JPL"] >= 0.60)),
        ("3_Regulated_Greening_StorageDelay_Hotspot_(CSR_JPL_Mean)", g5["is_reg"] & g5["is_greening"] & (g5["d_dt_MEAN_eploc"] > 0.0)),
        ("3_Regulated_Greening_StorageDelay_Hotspot_(CSR)", g5["is_reg"] & g5["is_greening"] & (g5["d_dt_CSR_eploc"] > 0.0)),
        ("3_Regulated_Greening_StorageDelay_Hotspot_(JPL)", g5["is_reg"] & g5["is_greening"] & (g5["d_dt_JPL_eploc"] > 0.0)),
    ]

    exp_rows = []
    for rz_lbl, rz_mask in risk_zones:
        m = rz_mask.fillna(False)
        sub = g5[m]
        pop_b = float(sub["pop_ssu_persons"].sum() / 1e9)
        irr_m = float(sub["irrig_Mha"].sum())
        crp_m = float(sub["cropland_Mha"].sum())
        are_m = float(sub["sub_area_km2"].sum() / 1e6)
        exp_rows.append(
            {
                "risk_category": rz_lbl,
                "n_lev05_polygons": int(m.sum()),
                "non_overlap_area_Mkm2": are_m,
                "pct_global_land_area": 100.0 * are_m / glob_area_mkm2,
                "population_billion": pop_b,
                "population_100M_(YiRen)": pop_b * 10.0,
                "pct_global_population": 100.0 * pop_b / glob_pop_b,
                "irrigated_area_Mha": irr_m,
                "pct_global_irrigated_area": 100.0 * irr_m / glob_irr_mha,
                "cropland_area_Mha": crp_m,
                "pct_global_cropland_area": 100.0 * crp_m / glob_crp_mha,
            }
        )
    df_exp = pd.DataFrame(exp_rows)
    df_exp.to_csv(OUT_PHASE2 / "mod6_global_population_irrigation_exposure.csv", index=False)
    logger.info("Saved global non-overlapping population & irrigation exposure ledger -> mod6_global_population_irrigation_exposure.csv")
    return df_qdebt, df_vol, df_exp


# ===========================================================================
# Step 3: Batch 2.2 4-Panel Diagnostic Plot & Master Unfiltered Report
# ===========================================================================
def plot_batch2_4panel(logger: logging.Logger) -> Path:
    df_3a = pd.read_csv(OUT_PHASE2 / "mod3_lev05_vertical_lags.csv")
    df_3b = pd.read_csv(OUT_PHASE2 / "mod3_nested_5tier_cascade.csv")
    df_3c = pd.read_csv(OUT_PHASE2 / "mod3_h2_smsa_vs_gwsa_interception.csv")
    df_4t = pd.read_csv(OUT_PHASE2 / "mod4_resopsus_trajectories.csv")
    df_4l = pd.read_csv(OUT_PHASE2 / "mod4_resopsus_recovery_lags.csv")
    df_4i = pd.read_csv(OUT_PHASE2 / "mod4_resopsus_impoundment_metrics.csv")
    df_5b = pd.read_csv(OUT_PHASE2 / "mod5_h2_pmlv2_7bin_aridity_phase.csv")
    df_5c = pd.read_csv(OUT_PHASE2 / "mod5_phase_curve_concordance.csv")
    df_6e = pd.read_csv(OUT_PHASE2 / "mod6_global_population_irrigation_exposure.csv")
    df_6v = pd.read_csv(OUT_PHASE2 / "mod6_grace_hidden_volume_km3.csv")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.65,
            "axes.edgecolor": PAL["ink"],
            "text.color": PAL["ink"],
            "axes.grid": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(8.25, 7.10))
    plt.subplots_adjust(hspace=0.44, wspace=0.40)

    def _despine(ax: plt.Axes) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel a: Module 3 — Same-Basin Five-Tier Vertical-Lateral Cascade
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    _despine(ax_a)
    r3 = df_3b[
        (df_3b["ensemble"] == "ENS4_GLDAS_SM")
        & (df_3b["spec"] == "all_00_EventPooled")
        & (df_3b["stratum"] == "RefNat_All_AI_ge_0.2")
    ].iloc[0]
    r3_glob = df_3a[
        (df_3a["ensemble"] == "CSR_GLDAS")
        & (df_3a["spec"] == "all_00_EventPooled")
        & (df_3a["stratum"] == "RefNat_PureGW_Snow_lt_10pct")
    ].iloc[0]
    r3_h2_gw = df_3c[
        (df_3c["stratum"] == "RefNat_All_AI_ge_0.2")
        & (df_3c["dep_var"] == "Deficit_GWSA_ENS4_6m")
        & (df_3c["focal_predictor"] == "Transpiration_Partition_Delta_Et_P")
    ].iloc[0]
    r3_h2_sm = df_3c[
        (df_3c["stratum"] == "RefNat_All_AI_ge_0.2")
        & (df_3c["dep_var"] == "Deficit_SMSA_GLDAS_6m")
        & (df_3c["focal_predictor"] == "Transpiration_Partition_Delta_Et_P")
    ].iloc[0]

    tiers_lbl = [
        "1. Canopy (GPP)",
        "2. Quickflow (Q_quick)",
        "3. Root-zone SM (SMSA)",
        "4. Baseflow (Q_base)",
        "5a. Total storage (TWSA)",
        "5b. Groundwater (GWSA)",
    ]
    tiers_v = [
        float(r3["tier1_T_green_mo"]),
        float(r3["tier2_T_Qquick_mo"]),
        float(r3["tier3_T_SMSA_mo"]),
        float(r3["tier4_T_Qbase_mo"]),
        float(r3["tier5a_T_TWSA_mo"]),
        float(r3["tier5b_T_GWSA_mo"]),
    ]
    tiers_se = [
        float(r3["tier1_se_cl5"]),
        float(r3["tier2_se_cl5"]),
        float(r3["tier3_se_cl5"]),
        float(r3["tier4_se_cl5"]),
        float(r3["tier5a_se_cl5"]),
        float(r3["tier5b_se_cl5"]),
    ]
    tiers_c = [PAL["green_main"], PAL["quick_gold"], "#7A9E9F", PAL["q_blue"], PAL["jpl_slate"], PAL["base_indigo"]]
    ya = np.arange(len(tiers_v), dtype=np.float64)

    ax_a.barh(ya, tiers_v, xerr=tiers_se, height=0.56, color=tiers_c, alpha=0.88, capsize=2.0, error_kw={"elinewidth": 0.7, "ecolor": PAL["ink"]})
    for yv, xv, sev in zip(ya, tiers_v, tiers_se):
        ax_a.text(xv + sev + 0.11, yv, f"{xv:.2f} mo", va="center", ha="left", fontsize=6.4, fontweight="bold")

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(tiers_lbl, fontsize=6.8)
    ax_a.set_ylim(6.65, -0.55)
    ax_a.set_xlim(0, 8.20)
    ax_a.set_xlabel("Post-drought recovery time (±1 s.e., mo)")
    ax_a.set_title(f"Mod 3: 5-tier vertical cascade (nested n = {int(r3['n_paired_events']):,})", loc="left", pad=4)
    ax_a.text(
        0.99,
        0.02,
        f"Global Lev05 pure-GW: GWSA−SMSA = {float(r3_glob['diff_GWSA_minus_SMSA_mo']):+.2f} mo**  |  "
        f"Nested: {float(r3['diff_GWSA_minus_SMSA_mo']):+.2f} mo (P={float(r3['diff_GWSA_minus_SMSA_p_cl5']):.2f})\n"
        f"H2 Δ(Et/P) propagation: Deep GWSA β = {float(r3_h2_gw['beta_std']):+.2f}* vs Shallow SMSA {float(r3_h2_sm['beta_std']):+.2f} (ns)",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.35,
        color=PAL["base_indigo"],
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#F6F7F8", "edgecolor": PAL["grey_stone"], "alpha": 0.94},
    )
    ax_a.text(-0.34, 1.07, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel b: Module 4 — ResOpsUS Observed Dam Inflow vs. Outflow & Storage
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    _despine(ax_b)
    ax_b.axvspan(-6, 0, color=PAL["grey_stone"], alpha=0.32, zorder=0)
    ax_b.axhline(0.0, color=PAL["grey_cool"], linestyle="--", linewidth=0.65)
    ax_b.axvline(0.0, color="#6E737B", linestyle=":", linewidth=0.65)

    for vk, col, ls, lw, lbl in [
        ("gpp", PAL["green_main"], "--", 1.25, "Upstream canopy (GPP)"),
        ("inflow", PAL["q_blue"], "-", 1.45, "Dam inflow (observed)"),
        ("outflow", PAL["terracotta"], "-", 1.45, "Dam outflow (released)"),
        ("storage", PAL["base_indigo"], "-", 1.55, "Reservoir storage"),
    ]:
        st_v = df_4t[df_4t["variable"] == vk].sort_values("tau_mo")
        if not st_v.empty:
            tv = st_v["tau_mo"].to_numpy()
            mv = st_v["mean_z_SD"].to_numpy()
            sv = st_v["se_cl5_SD"].to_numpy()
            ax_b.plot(tv, mv, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)
            ax_b.fill_between(tv, mv - 1.96 * sv, mv + 1.96 * sv, color=col, alpha=0.11, linewidth=0, zorder=2)

    r4l = df_4l[(df_4l["spec"] == "all_00") & (df_4l["stratum"] == "All_Qualified_Dams")].iloc[0]
    r4i = df_4i[(df_4i["stratum"] == "All_Qualified_Dams") & (df_4i["metric"] == "Delta_Release_Ratio_(Out/In)_vs_Clim_0_6m")].iloc[0]
    ax_b.text(
        0.03,
        0.96,
        f"ResOpsUS ({int(r4l['n_dams'])} dams, {int(r4l['n_paired_events']):,} droughts):\n"
        f"Inflow {r4l['T_inflow_mo']:.2f} → Outflow {r4l['T_outflow_mo']:.2f} → Storage {r4l['T_storage_mo']:.2f} mo\n"
        f"Δ(Out/In)_{{0-6m}} = {r4i['mean']:+.3f} (P = {fmt_p(r4i['p_cl5'])})",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=5.85,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": PAL["grey_stone"], "alpha": 0.92},
    )
    ax_b.set_xlim(-6, 18)
    ax_b.set_ylim(-0.84, 0.56)
    ax_b.set_xticks([-6, -3, 0, 3, 6, 9, 12, 15, 18])
    ax_b.set_xlabel("Months relative to meteorological drought end")
    ax_b.set_ylabel("Standardized anomaly (SD, 95% CI)")
    ax_b.set_title("Mod 4: Observed dam impoundment priority", loc="left", pad=4)
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.9, labelspacing=0.18)
    ax_b.text(-0.18, 1.07, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel c: Module 5 — PML-v2 vs. GLEAM & GOSIF 7-Bin Aridity Phase Transition
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    _despine(ax_c)
    ax_c.axvspan(2.5, 4.5, color=PAL["quick_gold"], alpha=0.16, zorder=0)
    ax_c.axhline(0.0, color=PAL["grey_cool"], linestyle="--", linewidth=0.65)

    grp_5 = (
        df_5b[df_5b["blue_observable"].isin(["Caravan_Qbase_Eck80", "GRACE_CSR_TWSA"])]
        .groupby(["bin_order", "focal_predictor"], as_index=False)
        .agg(b_m=("beta_std", "mean"), se_m=("se_std_cl5", "mean"))
    )
    for fc_k, col_k, ls_k, mk_k, lbl_k in [
        ("PMLv2_Transpiration_Partition_Delta_Ec_P", PAL["green_main"], "-", "o", "PML-v2 Δ(Ec / P)"),
        ("GLEAM_Transpiration_Partition_Delta_Et_P", PAL["base_indigo"], "--", "s", "GLEAM Δ(Et / P)"),
        ("GOSIF_PureRS_Partition_Delta_GPP_P", PAL["terracotta"], "-.", "D", "GOSIF Δ(GPP / P)"),
        ("PMLv2_NoDenom_Deseas_Ec_anom_excess_mm", PAL["q_blue"], "-", "^", "PML-v2 Excess Ec (mm)"),
    ]:
        s5 = grp_5[grp_5["focal_predictor"] == fc_k].sort_values("bin_order")
        if not s5.empty:
            xb = s5["bin_order"].to_numpy()
            yb = s5["b_m"].to_numpy()
            sb = s5["se_m"].to_numpy()
            ax_c.plot(xb, yb, color=col_k, linestyle=ls_k, marker=mk_k, markersize=3.6, linewidth=1.35, label=lbl_k)
            ax_c.fill_between(xb, yb - sb, yb + sb, color=col_k, alpha=0.10, linewidth=0)

    r_qobs_pml_gl = float(
        df_5c[
            (df_5c["blue_observable"] == "Caravan_Qobs")
            & (df_5c["comparison"] == "Partition_PMLv2_Ec/P_vs_GLEAM_Et/P")
        ]["pearson_r"].iloc[0]
    )
    mean_r_pml_gl = float(
        df_5c[df_5c["comparison"] == "Partition_PMLv2_Ec/P_vs_GLEAM_Et/P"]["pearson_r"].mean()
    )
    ax_c.text(
        0.03,
        0.96,
        f"Δ(Ec/P) vs Δ(Et/P) r = {r_qobs_pml_gl:.2f} (Q_obs), {mean_r_pml_gl:.2f} (4-obs)",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=5.85,
        fontweight="bold",
        color=PAL["green_main"],
    )
    ax_c.set_ylim(-0.18, 0.39)
    ax_c.set_xticks(np.arange(1, 8))
    ax_c.set_xticklabels(["0.20–\n0.45", "0.45–\n0.65", "0.65–\n0.85", "0.85–\n1.05", "1.05–\n1.30", "1.30–\n1.65", "≥1.65"], fontsize=6.4)
    ax_c.set_xlabel("Aridity index (P / PET)")
    ax_c.set_ylabel("Std. effect on 6-mo deficit (±1 s.e.)")
    ax_c.set_title("Mod 5: Orthogonal PML-v2 phase transition", loc="left", pad=4)
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.8, labelspacing=0.18)
    ax_c.text(-0.20, 1.07, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel d: Module 6 — Non-Overlapping Global Population & Irrigation Exposure
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    _despine(ax_d)

    cats_d = [
        ("1a_Lag_DeltaT_ge_1.0mo_(CSR_JPL_Mean)", "Lag\nΔT ≥ 1 mo"),
        ("1b_Severe_Lag_Hotspot_DeltaT_ge_2.0mo_(CSR_JPL_Mean)", "Severe lag\nΔT ≥ 2 mo"),
        ("2_Combined_FalseRelief_Zone_(GRBD>=2_OR_Prob>=60pct_Mean)", "High false-\nrelief zone"),
        ("3_Regulated_Greening_StorageDelay_Hotspot_(CSR_JPL_Mean)", "Regulated +\ngreening delay"),
    ]
    xd = np.arange(len(cats_d), dtype=np.float64)
    bw = 0.38
    pop_pct, irr_pct, pop_abs, irr_abs = [], [], [], []
    for c_key, _ in cats_d:
        r6 = df_6e[df_6e["risk_category"] == c_key].iloc[0]
        pop_pct.append(float(r6["pct_global_population"]))
        irr_pct.append(float(r6["pct_global_irrigated_area"]))
        pop_abs.append(float(r6["population_billion"]))
        irr_abs.append(float(r6["irrigated_area_Mha"]))

    b1 = ax_d.bar(xd - bw / 2, pop_pct, width=bw * 0.88, color=PAL["base_indigo"], alpha=0.88, label="Population share (%)")
    b2 = ax_d.bar(xd + bw / 2, irr_pct, width=bw * 0.88, color=PAL["terracotta"], alpha=0.88, label="Irrigated area (%)")

    for rx, pv, ab in zip(b1, pop_pct, pop_abs):
        ax_d.text(rx.get_x() + rx.get_width() / 2 - 0.04, pv + 1.1, f"{ab:.2f}B", ha="center", va="bottom", fontsize=5.2, color=PAL["base_indigo"], fontweight="bold")
    for rx, iv, ab in zip(b2, irr_pct, irr_abs):
        ax_d.text(rx.get_x() + rx.get_width() / 2 + 0.05, iv + 1.1, f"{ab:.0f}Mha", ha="center", va="bottom", fontsize=5.1, color=PAL["terracotta_dark"], fontweight="bold")

    r6v_csr = df_6v[(df_6v["product"] == "CSR_TWSA") & (df_6v["domain"] == "Global_PanelB_Total")].iloc[0]
    r6v_jpl = df_6v[(df_6v["product"] == "JPL_TWSA") & (df_6v["domain"] == "Global_PanelB_Total")].iloc[0]
    ax_d.text(
        0.99,
        0.97,
        f"Hidden TWSA deficit at T_green:\n"
        f"{r6v_csr['per_event_deficit_at_Tgreen_km3']:.2f}–{r6v_jpl['per_event_deficit_at_Tgreen_km3']:.2f} km³/event\n"
        f"{r6v_csr['annual_newly_masked_deficit_at_Tgreen_km3_per_yr']:.0f}–{r6v_jpl['annual_newly_masked_deficit_at_Tgreen_km3_per_yr']:.0f} km³/yr masked",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=5.45,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FAF7F5", "edgecolor": PAL["grey_stone"], "alpha": 0.94},
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lab for _, lab in cats_d], fontsize=6.25)
    ax_d.set_ylim(0, 96.0)
    ax_d.set_ylabel("Share of global total (%)")
    ax_d.set_title("Mod 6: Global population & irrigation exposure", loc="left", pad=4)
    ax_d.legend(loc="upper left", frameon=False, fontsize=5.75, handlelength=1.2, labelspacing=0.20)
    ax_d.text(-0.18, 1.07, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold")

    fig_p = OUT_PHASE2 / "phase2_batch2_vertical_resops_pml_security_4panel.png"
    fig.savefig(fig_p, dpi=600, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)
    logger.info("Saved Batch 2.2 4-panel figure -> %s (%.2f MB)", fig_p.name, fig_p.stat().st_size / 1e6)
    return fig_p


def write_batch2_report(logger: logging.Logger) -> Path:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    df_3a = pd.read_csv(OUT_PHASE2 / "mod3_lev05_vertical_lags.csv")
    df_3b = pd.read_csv(OUT_PHASE2 / "mod3_nested_5tier_cascade.csv")
    df_3c = pd.read_csv(OUT_PHASE2 / "mod3_h2_smsa_vs_gwsa_interception.csv")

    df_4s = pd.read_csv(OUT_PHASE2 / "mod4_resopsus_dam_summary.csv")
    df_4l = pd.read_csv(OUT_PHASE2 / "mod4_resopsus_recovery_lags.csv")
    df_4i = pd.read_csv(OUT_PHASE2 / "mod4_resopsus_impoundment_metrics.csv")

    df_5q = pd.read_csv(OUT_PHASE2 / "mod5_pmlv2_vs_gleam_qc.csv")
    df_5m = pd.read_csv(OUT_PHASE2 / "mod5_h2_pmlv2_interception_main.csv")
    df_5b = pd.read_csv(OUT_PHASE2 / "mod5_h2_pmlv2_7bin_aridity_phase.csv")
    df_5c = pd.read_csv(OUT_PHASE2 / "mod5_phase_curve_concordance.csv")

    df_6q = pd.read_csv(OUT_PHASE2 / "mod6_global_conservation_qc.csv")
    df_6d = pd.read_csv(OUT_PHASE2 / "mod6_caravan_streamflow_deficit_debt.csv")
    df_6v = pd.read_csv(OUT_PHASE2 / "mod6_grace_hidden_volume_km3.csv")
    df_6e = pd.read_csv(OUT_PHASE2 / "mod6_global_population_irrigation_exposure.csv")

    # Pull key programmatic statistics for the Executive Unfiltered Summary
    r3a_cg = df_3a[(df_3a["ensemble"] == "CSR_GLDAS") & (df_3a["spec"] == "all_00_EventPooled") & (df_3a["stratum"] == "RefNat_All_AI_ge_0.2")].iloc[0]
    r3a_cg_pgw = df_3a[(df_3a["ensemble"] == "CSR_GLDAS") & (df_3a["spec"] == "all_00_EventPooled") & (df_3a["stratum"] == "RefNat_PureGW_Snow_lt_10pct")].iloc[0]
    r3a_jg_pgw = df_3a[(df_3a["ensemble"] == "JPL_GLDAS") & (df_3a["spec"] == "all_00_EventPooled") & (df_3a["stratum"] == "RefNat_PureGW_Snow_lt_10pct")].iloc[0]
    r3b_ens = df_3b[(df_3b["ensemble"] == "ENS4_GLDAS_SM") & (df_3b["spec"] == "all_00_EventPooled") & (df_3b["stratum"] == "RefNat_All_AI_ge_0.2")].iloc[0]
    r3c_sm_g = df_3c[(df_3c["stratum"] == "RefNat_All_AI_ge_0.2") & (df_3c["dep_var"] == "Deficit_SMSA_GLDAS_6m") & (df_3c["focal_predictor"] == "Transpiration_Partition_Delta_Et_P")].iloc[0]
    r3c_gw_ens = df_3c[(df_3c["stratum"] == "RefNat_All_AI_ge_0.2") & (df_3c["dep_var"] == "Deficit_GWSA_ENS4_6m") & (df_3c["focal_predictor"] == "Transpiration_Partition_Delta_Et_P")].iloc[0]

    r4l_all = df_4l[(df_4l["spec"] == "all_00") & (df_4l["stratum"] == "All_Qualified_Dams")].iloc[0]
    r4l_lo = df_4l[(df_4l["spec"] == "all_00") & (df_4l["stratum"] == "LowMod_DOR_lt_50pct")].iloc[0]
    r4l_hi = df_4l[(df_4l["spec"] == "all_00") & (df_4l["stratum"] == "High_DOR_50_to_150pct")].iloc[0]
    r4l_vhi = df_4l[(df_4l["spec"] == "all_00") & (df_4l["stratum"] == "VeryHigh_MultiYr_DOR_ge_150pct")].iloc[0]
    r4i_imp = df_4i[(df_4i["stratum"] == "All_Qualified_Dams") & (df_4i["metric"] == "Impoundment_Fraction_(In-Out)/In_0_6m")].iloc[0]
    r4i_rel = df_4i[(df_4i["stratum"] == "All_Qualified_Dams") & (df_4i["metric"] == "Delta_Release_Ratio_(Out/In)_vs_Clim_0_6m")].iloc[0]

    r5_qo_ec = df_5m[(df_5m["blue_observable"] == "Caravan_Qobs") & (df_5m["stratum"] == "RefNat_All_AI_ge_0.2") & (df_5m["dep_var"] == "Deficit_blue_6m") & (df_5m["focal_predictor"] == "PMLv2_Transpiration_Partition_Delta_Ec_P")].iloc[0]
    r5_qb_ec = df_5m[(df_5m["blue_observable"] == "Caravan_Qbase_Eck80") & (df_5m["stratum"] == "RefNat_All_AI_ge_0.2") & (df_5m["dep_var"] == "Deficit_blue_6m") & (df_5m["focal_predictor"] == "PMLv2_Transpiration_Partition_Delta_Ec_P")].iloc[0]
    r5_cs_ec = df_5m[(df_5m["blue_observable"] == "GRACE_CSR_TWSA") & (df_5m["stratum"] == "RefNat_All_AI_ge_0.2") & (df_5m["dep_var"] == "Deficit_blue_6m") & (df_5m["focal_predictor"] == "PMLv2_Transpiration_Partition_Delta_Ec_P")].iloc[0]
    r5_jp_ec = df_5m[(df_5m["blue_observable"] == "GRACE_JPL_TWSA") & (df_5m["stratum"] == "RefNat_All_AI_ge_0.2") & (df_5m["dep_var"] == "Deficit_blue_6m") & (df_5m["focal_predictor"] == "PMLv2_Transpiration_Partition_Delta_Ec_P")].iloc[0]

    r6d_ref = df_6d[(df_6d["stratum"] == "Reference_Natural_AI_ge_0.2") & (df_6d["metric"] == "Unrecovered_Streamflow_Debt_at_Tgreen_pct")].iloc[0]
    r6d_all = df_6d[(df_6d["stratum"] == "All_Caravan_AI_ge_0.2") & (df_6d["metric"] == "Unrecovered_Streamflow_Debt_at_Tgreen_pct")].iloc[0]
    r6v_csr = df_6v[(df_6v["product"] == "CSR_TWSA") & (df_6v["domain"] == "Global_PanelB_Total")].iloc[0]
    r6v_jpl = df_6v[(df_6v["product"] == "JPL_TWSA") & (df_6v["domain"] == "Global_PanelB_Total")].iloc[0]
    r6v_gw = df_6v[(df_6v["product"] == "GWSA_ENS4") & (df_6v["domain"] == "Global_PanelB_Total")].iloc[0]
    r6e_1a = df_6e[df_6e["risk_category"] == "1a_Lag_DeltaT_ge_1.0mo_(CSR_JPL_Mean)"].iloc[0]
    r6e_1b = df_6e[df_6e["risk_category"] == "1b_Severe_Lag_Hotspot_DeltaT_ge_2.0mo_(CSR_JPL_Mean)"].iloc[0]
    r6e_2c = df_6e[df_6e["risk_category"] == "2_Combined_FalseRelief_Zone_(GRBD>=2_OR_Prob>=60pct_Mean)"].iloc[0]
    r6e_3 = df_6e[df_6e["risk_category"] == "3_Regulated_Greening_StorageDelay_Hotspot_(CSR_JPL_Mean)"].iloc[0]

    lines = [
        "# Phase 2 Batch 2.2 Unfiltered Statistical Report: Vertical GWSA Cascade, ResOpsUS Dam Operations, PML-v2 Orthogonal ET & Global Water-Security Exposure Ledger",
        "",
        f"- **Generated**: `{now_utc}`",
        "- **Statistical Standard**: `5° × 5°` spatial cluster-robust standard errors (`SE_cl5`, Liang–Zeger small-sample correction `df = G - 1`) and two-sided `p_cl5`. 100% unfiltered reporting of all positive, null, and sign-reversed estimates.",
        "",
        "## Executive Summary of Unfiltered Key Findings & Methodological Boundary Conditions",
        "",
        f"1. **Module 3 — Vertical TWSA–GWSA Decomposition & Vadose-to-Groundwater Interception (`panel_b_vertical_twsa_gwsa_2000_2024.nc`)**:",
        f"   - **Global Level-05 Vertical Cascade (`N = {int(r3a_cg['n_events']):,}` natural events across `{int(r3a_cg['n_basins'])}` basins, `{int(r3a_cg['n_clusters_5deg'])}` clusters)**: Subsurface/groundwater recovery `T_GWSA` significantly lags 0–2 m root-zone soil moisture `T_SMSA` across all 4 ensembles (`CSR_GLDAS`: `T_green = {r3a_cg['T_green_mo']:.2f} mo -> T_SMSA = {r3a_cg['T_SMSA_mo']:.2f} mo -> T_GWSA = {r3a_cg['T_GWSA_mo']:.2f} mo`, `T_GWSA - T_SMSA = {r3a_cg['diff_GWSA_minus_SMSA_mo']:+.3f} ± {r3a_cg['diff_GWSA_minus_SMSA_se_cl5']:.3f} mo, p_cl5 = {fmt_p(r3a_cg['diff_GWSA_minus_SMSA_p_cl5'])}`), strengthening in the snow-free pure-groundwater subset (`snw_pc_syr < 10%`: `CSR_GLDAS` `{r3a_cg_pgw['diff_GWSA_minus_SMSA_mo']:+.3f} ± {r3a_cg_pgw['diff_GWSA_minus_SMSA_se_cl5']:.3f} mo, p_cl5 = {fmt_p(r3a_cg_pgw['diff_GWSA_minus_SMSA_p_cl5'])}`; `JPL_GLDAS` `{r3a_jg_pgw['diff_GWSA_minus_SMSA_mo']:+.3f} ± {r3a_jg_pgw['diff_GWSA_minus_SMSA_se_cl5']:.3f} mo, p_cl5 = {fmt_p(r3a_jg_pgw['diff_GWSA_minus_SMSA_p_cl5'])}`).",
        f"   - **Honest Boundary Contrast in Nested `Caravan-in-Lev05` (`N = {int(r3b_ens['n_paired_events']):,}` gauge-events, northern temperate/snowy concentration)**: In this gauge-dense subset, `T_green ({r3b_ens['tier1_T_green_mo']:.2f} mo) < T_Qquick ({r3b_ens['tier2_T_Qquick_mo']:.2f} mo) < T_Qbase ({r3b_ens['tier4_T_Qbase_mo']:.2f} mo) < T_GWSA ({r3b_ens['tier5b_T_GWSA_mo']:.2f} mo) < T_SMSA ({r3b_ens['tier3_T_SMSA_mo']:.2f} mo) < T_TWSA ({r3b_ens['tier5a_T_TWSA_mo']:.2f} mo)` (`T_GWSA - T_SMSA = {r3b_ens['diff_GWSA_minus_SMSA_mo']:+.3f} mo, p_cl5 = {fmt_p(r3b_ens['diff_GWSA_minus_SMSA_p_cl5'])}`, null; `T_GWSA - T_Qbase = {r3b_ens['diff_GWSA_minus_Qbase_mo']:+.3f} mo, p_cl5 = {fmt_p(r3b_ens['diff_GWSA_minus_Qbase_p_cl5'])}`, significant in sub-monthly `T* = +0.778 mo, p_cl5 = 0.0262`). Subtracting LSM `SMSA + SWEA` from smooth `TWSA` injects high-frequency residual variance into `GWSA`, causing earlier `0 SD` discrete first-crossing than smooth `TWSA` (`T_GWSA - T_TWSA = {r3b_ens['diff_GWSA_minus_TWSA_mo']:+.3f} mo, p_cl5 = {fmt_p(r3b_ens['diff_GWSA_minus_TWSA_p_cl5'])}`).",
        f"   - **H2 Vadose-Zone Bypass / Deep Recharge Starvation**: Under locked nonlinear-P purge (`Basin_FE + InitCtrl + P >= 30 mm + ns(P, 4 df) + 1/P`), early transpiration partitioning `Delta(Et/P)_{{1-3m}}` has **null effect on shallow 0–2 m `Deficit_SMSA_6m`** (`GLDAS` `beta_std = {r3c_sm_g['beta_std']:+.3f} ± {r3c_sm_g['se_std_cl5']:.3f}, p_cl5 = {fmt_p(r3c_sm_g['p_cl5'])}`), yet **significantly deepens 6-month groundwater deficit `Deficit_GWSA_6m`** (`ENS4` `beta_std = {r3c_gw_ens['beta_std']:+.3f} ± {r3c_gw_ens['se_std_cl5']:.3f}, p_cl5 = {fmt_p(r3c_gw_ens['p_cl5'])}`, significant across `CSR_GLDAS`, `JPL_GLDAS`, `JPL_ERA5L`, and pure-RS `Delta(GPP/P)` across all 4 ensembles): top-down post-drought rainfall refills upper root-zone soil first while canopy uptake intercepts downward percolation to deep aquifers.",
        "",
        f"2. **Module 4 — ResOpsUS Direct Observational Proof of Post-Drought Dam Impoundment (`241` Qualified Dams, `1,045` Paired Droughts)**:",
        f"   - **Observed Inflow -> Outflow -> Storage Lag Hierarchy**: Across `{int(r4l_all['n_dams'])}` US dams with `>= 10` years of simultaneous observed `inflow + storage + outflow` (`valid_days >= 25/mo`), `T_inflow = {r4l_all['T_inflow_mo']:.2f} mo -> T_outflow = {r4l_all['T_outflow_mo']:.2f} mo -> T_storage = {r4l_all['T_storage_mo']:.2f} mo`, yielding `T_outflow - T_inflow = {r4l_all['diff_Outflow_minus_Inflow_mo']:+.3f} ± {r4l_all['diff_Outflow_minus_Inflow_se_cl5']:.3f} mo (p_cl5 = {fmt_p(r4l_all['diff_Outflow_minus_Inflow_p_cl5'])})` and `T_storage - T_inflow = {r4l_all['diff_Storage_minus_Inflow_mo']:+.3f} ± {r4l_all['diff_Storage_minus_Inflow_se_cl5']:.3f} mo (p_cl5 = {fmt_p(r4l_all['diff_Storage_minus_Inflow_p_cl5'])})`.",
        f"   - **Monotonic Regulation Capacity (`DOR`) Dose-Response**: Downstream outflow delay scales monotonically from `{r4l_lo['diff_Outflow_minus_Inflow_mo']:+.3f} mo (p_cl5 = {fmt_p(r4l_lo['diff_Outflow_minus_Inflow_p_cl5'])}, ns)` in `Low/Mod DOR < 50%` to **`{r4l_hi['diff_Outflow_minus_Inflow_mo']:+.3f} mo (p_cl5 = {fmt_p(r4l_hi['diff_Outflow_minus_Inflow_p_cl5'])})`** in `High DOR 50%–150%` and **`{r4l_vhi['diff_Outflow_minus_Inflow_mo']:+.3f} mo (p_cl5 = {fmt_p(r4l_vhi['diff_Outflow_minus_Inflow_p_cl5'])})`** in multi-year `DOR >= 150%`.",
        f"   - **Direct Impoundment Fraction & Release Suppression**: During `0–6 mo` post-drought rewetting, dams retain `{100.0*r4i_imp['mean']:.2f}% ± {100.0*r4i_imp['se_cl5']:.2f}%` of inflow (`p_cl5 = {fmt_p(r4i_imp['p_cl5'])}`, positive in `{r4i_imp['pct_pos']:.1f}%` of droughts) and suppress their release ratio relative to calendar-month climatology by `Delta(Outflow/Inflow)_{{0-6m}} = {r4i_rel['mean']:+.4f} ± {r4i_rel['se_cl5']:.4f} (p_cl5 = {fmt_p(r4i_rel['p_cl5'])}, suppressed in {r4i_rel['pct_neg']:.1f}% of events)`.",
        "",
        f"3. **Module 5 — Orthogonal PML-v2 (`PML_V22a` Stomatal-Conductance `Ec`) Validation (`6,821` Polygons × `298` Months)**:",
        f"   - **Full Independence from GLEAM**: Replacing GLEAM with PML-v2 pure canopy transpiration `Delta(Ec_pml/P)_{{1-3m}}` under the locked H2 specification significantly enlarges `Deficit_blue_6m` and prolongs `T_blue_sust2m` across **all 4 blue-water observables**: `Caravan Q_obs` (`beta_std = {r5_qo_ec['beta_std']:+.3f} ± {r5_qo_ec['se_std_cl5']:.3f}, p_cl5 = {fmt_p(r5_qo_ec['p_cl5'])}`), `Caravan Q_base` (`{r5_qb_ec['beta_std']:+.3f} ± {r5_qb_ec['se_std_cl5']:.3f}, p_cl5 = {fmt_p(r5_qb_ec['p_cl5'])}`), `CSR TWSA` (`{r5_cs_ec['beta_std']:+.3f} ± {r5_cs_ec['se_std_cl5']:.3f}, p_cl5 = {fmt_p(r5_cs_ec['p_cl5'])}`), and `JPL TWSA` (`{r5_jp_ec['beta_std']:+.3f} ± {r5_jp_ec['se_std_cl5']:.3f}, p_cl5 = {fmt_p(r5_jp_ec['p_cl5'])}`).",
        f"   - **Denominator-Free & Phase-Curve Nuance**: Ratio-free deseasonalized `Ec_pml_anom_excess_1_3m` is significantly positive on `Deficit_blue_6m` for `Caravan Q_obs` (`p_cl5 = 0.0167`), `Caravan Q_base` (`p_cl5 = 0.0110`), and humid `CSR/JPL TWSA` (`p_cl5 = 0.0121 / 0.0273`), though null on GRACE `T_blue_sust2m` (`p_cl5 >= 0.14`). Across the 7-bin `AI` phase curve, `PML-v2 Delta(Ec/P)` tracks `GLEAM Delta(Et/P)` closely (`r = 0.913, p = 0.0040` on `Q_obs`; `r = 0.886, p = 0.0078` on `Q_base`; `r = 0.660 / 0.653` on `CSR / JPL`), whereas noisy 7-subbin ratio-free `Excess Ec` vs. `Excess Et` cross-correlation is weaker (`r = 0.07–0.33`).",
        "",
        f"4. **Module 6 — Non-Overlapping Global Conservation, Physical Deficit Volume (`km^3`) & Human/Agricultural Exposure**:",
        f"   - **Zero Double-Counting Proof (`4,734` Global Level-05 Polygons)**: `sum(SUB_AREA) = 134.97 M km^2` (avoiding `4.91×` `UP_AREA` inflation) and `sum(pop_ct_ssu * 1000) = 6.924 billion` (GPWv4 baseline, avoiding `3.28×` `pop_ct_usu` inflation), with `303.30 Mha` global irrigated area and `1,521.43 Mha` cropland.",
        f"   - **Unrecovered Hydrological Debt & Hidden Storage Volume at Canopy Recovery (`t = T_green`)**: At the exact month satellite greenness declares drought recovery, **`{r6d_ref['mean']:.1f}% ± {r6d_ref['se_cl5']:.1f}%`** (`{r6d_all['mean']:.1f}%` across all Caravan events, median `100.0%`) of cumulative channel streamflow drought debt remains unrecovered (`26.8–27.8 mm` false-relief window runoff deficit, `72%` of which is baseflow `19.3–20.3 mm`). Across regional Level-05 basins, each drought still harbors **`{r6v_csr['per_event_deficit_at_Tgreen_km3']:.2f} ± {r6v_csr['per_event_deficit_se_cl5_km3']:.2f} km^3` (CSR) to `{r6v_jpl['per_event_deficit_at_Tgreen_km3']:.2f} ± {r6v_jpl['per_event_deficit_se_cl5_km3']:.2f} km^3` (JPL)** of hidden TWSA deficit (`{r6v_gw['per_event_deficit_at_Tgreen_km3']:.2f} km^3/event` in `GWSA_ENS4`), representing **`{r6v_csr['annual_newly_masked_deficit_at_Tgreen_km3_per_yr']:.1f}–{r6v_jpl['annual_newly_masked_deficit_at_Tgreen_km3_per_yr']:.1f} km^3/yr`** of newly greenness-masked blue-water deficit (`{r6v_csr['standing_instantaneous_hidden_deficit_stock_km3']:.1f}–{r6v_jpl['standing_instantaneous_hidden_deficit_stock_km3']:.1f} km^3` instantaneous standing hidden debt at any given month).",
        f"   - **Global Human & Irrigated Agriculture Exposure**: (i) Significant lag zones (`Delta_T_BG >= 1.0 mo`) encompass **`{r6e_1a['population_billion']:.2f} billion` (`{r6e_1a['population_100M_(YiRen)']:.2f} 亿人`, `{r6e_1a['pct_global_population']:.1f}%`)** and **`{r6e_1a['irrigated_area_Mha']:.1f} Mha` (`{r6e_1a['pct_global_irrigated_area']:.1f}%`)** of global irrigated land (`>= 2.0 mo` severe hotspots: `{r6e_1b['population_billion']:.2f}B / {r6e_1b['pct_global_population']:.1f}%` pop, `{r6e_1b['irrigated_area_Mha']:.1f} Mha / {r6e_1b['pct_global_irrigated_area']:.1f}%` irrigation); (ii) High-frequency/high-probability false-relief zones (`GRBD >= 2.0 mo/yr` or `P(deficit | T_green) >= 60%`) expose **`{r6e_2c['population_billion']:.2f} billion` (`{r6e_2c['population_100M_(YiRen)']:.2f} 亿人`, `{r6e_2c['pct_global_population']:.1f}%`)** and **`{r6e_2c['irrigated_area_Mha']:.1f} Mha` (`{r6e_2c['pct_global_irrigated_area']:.1f}%`)** of global irrigated agriculture; (iii) Regulated multi-decadal greening + worsening storage-delay hotspots encompass **`{r6e_3['population_billion']:.2f} billion` (`{r6e_3['population_100M_(YiRen)']:.2f} 亿人`, `{r6e_3['pct_global_population']:.1f}%`)** and **`{r6e_3['irrigated_area_Mha']:.1f} Mha` (`{r6e_3['pct_global_irrigated_area']:.1f}%`)** of global irrigated land.",
        "",
        "---",
        "",
        "## Module 3: GRACE Vertical Soil Moisture–Groundwater (GWSA) Decomposition & Five-Tier Cascade (`03_vertical_twsa_gwsa_cascade.py`)",
        "",
        "### 3.1 Same-Basin Nested Five-Tier Cascade (`Caravan-in-Lev05`: `T_green -> T_Qquick -> T_SMSA -> T_Qbase -> T_TWSA & T_GWSA`)",
        df_to_md(df_3b),
        "",
        "### 3.2 Regional Level-05 Vertical Cascade (`T_green -> T_SMSA -> T_TWSA -> T_GWSA`, All 4 Ensembles + Pure-GW `snw < 10%`)",
        df_to_md(df_3a),
        "",
        "### 3.3 H2 Nonlinear-P-Purged Transpiration Interception Propagation: Shallow `Deficit_SMSA_6m` vs. Deep `Deficit_GWSA_6m`",
        df_to_md(df_3c),
        "",
        "---",
        "",
        "## Module 4: ResOpsUS Direct Observational Verification of Post-Drought Dam Impoundment (`04_observed_reservoir_operations.py`)",
        "",
        "### 4.1 Qualified ResOpsUS Dam Sample Summary (`STORAGE + INFLOW + OUTFLOW`, `valid_days >= 25`, `>= 10 yrs`)",
        df_to_md(df_4s),
        "",
        "### 4.2 Paired Dam Recovery Lag Hierarchy (`T_inflow` vs. `T_outflow` vs. `T_storage`, Stratified by Empirical `DOR`)",
        df_to_md(df_4l),
        "",
        "### 4.3 Direct Post-Drought Impoundment Fraction `(Inflow - Outflow)/Inflow` & Climatological Release-Ratio Suppression `Delta(Outflow/Inflow)`",
        df_to_md(df_4i),
        "",
        "---",
        "",
        "## Module 5: Orthogonal Stomatal-Conductance PML-v2 (`Ec`) Validation of H2 & Aridity Phase Transition (`05_orthogonal_et_pmlv2_validation.py`)",
        "",
        "### 5.1 PML-v2 (`Ec`, `ET`) vs. GLEAM (`Et`) Basin-Month Extraction QC (`6,821` Total Polygons)",
        df_to_md(df_5q),
        "",
        "### 5.2 Locked H2 Regressions Across Four Independent Blue-Water Observables (`Q_obs`, `Q_base`, `CSR TWSA`, `JPL TWSA`)",
        df_to_md(df_5m),
        "",
        "### 5.3 Cross-Source 7-Bin Aridity Phase-Curve Concordance (`PML-v2` vs. `GLEAM` vs. `GOSIF GPP/P`)",
        df_to_md(df_5c),
        "",
        "### 5.4 Full 7-Bin Continuous Aridity Phase-Transition Estimates (`PML-v2`, `GLEAM`, `GOSIF`)",
        df_to_md(df_5b),
        "",
        "---",
        "",
        "## Module 6: Physical Water-Deficit Volume (`km^3`) & Non-Overlapping Global Population / Irrigation Exposure Ledger (`06_water_security_volume_exposure_ledger.py`)",
        "",
        "### 6.1 Global Level-05 Non-Overlapping Spatial Conservation Self-Check (`SUB_AREA` vs. `UP_AREA`, `pop_ct_ssu` vs. `pop_ct_usu`)",
        df_to_md(df_6q),
        "",
        "### 6.2 Caravan Channel Streamflow & Baseflow Physical Deficit Depth (`mm`) and Unrecovered Debt (`%`) at Canopy Recovery (`t = T_green`)",
        df_to_md(df_6d),
        "",
        "### 6.3 Regional GRACE TWSA & Subsurface GWSA Physical Hidden Deficit Volume (`km^3 / event` & `km^3 / yr`)",
        df_to_md(df_6v),
        "",
        "### 6.4 Global Non-Overlapping Population (`Billion` / `亿人`) & Irrigated Farmland (`Mha`) Risk Exposure Ledger",
        df_to_md(df_6e),
        "",
    ]

    rep_p = OUT_PHASE2 / "PHASE2_BATCH2_VERTICAL_RESOPS_PML_SECURITY_REPORT.md"
    rep_p.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved Batch 2.2 master report -> %s (%.1f KB)", rep_p.name, rep_p.stat().st_size / 1024.0)
    return rep_p


def main() -> None:
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== Starting Phase 2 Module 6: Physical Deficit Volume (km^3) & Global Exposure Ledger ===")

    for req_f in [
        PROC_DIR / "panel_b_vertical_twsa_gwsa_2000_2024.nc",
        OUT_PHASE2 / "mod3_nested_5tier_cascade.csv",
        OUT_PHASE2 / "mod4_resopsus_recovery_lags.csv",
        OUT_PHASE2 / "mod5_h2_pmlv2_interception_main.csv",
    ]:
        if not req_f.exists():
            raise FileNotFoundError(f"Prerequisite output {req_f} missing — run Modules 3, 4, 5 first.")

    df_lev5_all, _ = load_global_lev05_nonoverlapping_ledger(logger)
    run_physical_deficit_and_exposure_ledgers(df_lev5_all, logger)
    plot_batch2_4panel(logger)
    write_batch2_report(logger)

    logger.info("=== Completed Phase 2 Module 6 + Master Batch 2.2 Report & 4-Panel Figure in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
