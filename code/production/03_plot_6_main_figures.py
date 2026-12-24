#!/usr/bin/env python3
"""
Phase 6.3 Flagship Layout Overhaul ("减密扩图 + 无缝色彩点亮"):
Render All 6 Nature Portfolio Main Figures (`src/production/03_plot_6_main_figures.py`)

Design Rules Enforced Globally:
  1. Seamless Polygon Color Brightening: Every global/regional Level-05 polygon map uses
     `edgecolor='face', linewidth=0.03` (zero dark-grey/charcoal/navy internal polygon outlines),
     with unevaluated land in bright warm grey `#F2F3F5` and crisp top-layer coastlines & main
     country borders (`#333B42, linewidth=0.45`). CONUS county maps use ultra-fine white silk
     borders (`edgecolor='#FFFFFF', linewidth=0.06`).
  2. De-Crowded 3-to-4 Large-Panel Architecture (180 mm double-column width):
     - Fig. 1 (a-d, 180 x 195 mm): (a) Global 4,679-gauge perennial baseflow lag map (~14.8 cm)
       + flush Flow/Base/Well boxplots; (b) Global 2,183-basin GRACE TWSA lag seamless map (~14.8 cm)
       + flush CSR/JPL/Reg boxplots (sharing 1 prominent colorbar); (c) CONUS 3,099-county USDM
       retreat deficit map + paired USGS boreholes dh; (d) -6 to +18 mo multi-tier trajectories.
     - Fig. 2 (a-c, 180 x 165 mm): (a) Giant global biotic transpiration partitioning share map
       (~14.8 cm) + flush 5-deg latitudinal profile; (b) Continuous dual-tone aridity phase-transition
       spectrum + right-axis natural area curve & elasticity/fine-soil badge; (c) 100% counterfactual
       lag & deficit decomposition bars.
     - Fig. 3 (a-c, 180 x 165 mm): (a) High-resolution 3-continent 40-yr (1985-2024) climate-adjusted
       baseflow efficiency shift d(Q_base/P) spatial map matrix (n = 2,618); (b) Continuous 40-yr
       annual dual-axis Q_base/P decline vs canopy Et rise + embedded dual-filter split bar;
       (c) Epoch-local river stationarity vs 3-source canopy overshoot mirrored butterfly.
     - Fig. 4 (a-c, 180 x 175 mm): (a) Full-width (~16.8 cm) global 22-yr epoch-local GRACE TWSA
       lag-shift seamless panorama; (b) CONUS long-record USGS boreholes 24-yr water-table shift dh
       + 241 delicate ResOpsUS dams (55% smaller triangles); (c) 241 ResOpsUS dams trajectories,
       dS_res mass-balance closure & DOR inset.
     - Fig. 5 (a-c, 180 x 155 mm): (a) Giant global 4,734-basin annualized canopy-masked storage-
       deficit burden seamless map + flush latitudinal Pop (4.57B) & Irrig (205.4 Mha) profile,
       highlighting b & c contrast polygons; (b) Brazil Jaguaribe natural baseflow drought profile;
       (c) China Haihe Plain irrigated/regulated aquifer drought profile.
     - Fig. 6 (a-d, 180 x 145 mm): Pure 2x2 equal-sized (~8.7 cm each) global seamless polygon map
       matrix — (a) Modern CMIP6 storage lag bias; (b) 2071-2100 SSP2-4.5 constrained dGRBD;
       (c) 2071-2100 SSP5-8.5 constrained dGRBD; (d) 2071-2100 SSP5-8.5 fixed-baseline dBurden
       with subtle stippling over newly entering high-risk population hotspots.

"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nw_style_utils import (  # noqa: E402
    FIG_MAIN_DIR,
    NW_WIDTH_IN,
    PAL,
    PHASE2_DIR,
    PROC_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    TABLES_DIR,
    add_panel_label,
    configure_nature_water_rc,
    despine,
    fmt_p,
    load_lev_gdf,
    p_stars,
    save_publication_figure,
    setup_logger,
)

PHASE5_DIR = PROJECT_ROOT / "outputs" / "phase5"
PHASE6_DIR = PROJECT_ROOT / "outputs" / "phase6"

LAND_SEAMLESS_BG = "#F2F3F5"
COAST_INK = "#333B42"


# =============================================================================
# LUMINOUS HIGH-CONTRAST NATURE WATER HYDROLOGICAL COLORMAPS & SEAMLESS MAPS
# =============================================================================
def cmap_rdbu_rev_hydro() -> LinearSegmentedColormap:
    """High-contrast hydrological cool-to-warm diverging (blue < 0, clean ivory 0, amber-crimson > 0)."""
    return LinearSegmentedColormap.from_list(
        "nw_rdbu_rev",
        [
            (0.00, "#184A8C"),
            (0.16, "#4A8EC2"),
            (0.2857, "#F8F8F5"),
            (0.48, "#F4CB7E"),
            (0.74, "#DC683B"),
            (1.00, "#7C181B"),
        ],
        N=256,
    )


def cmap_rdbu_hydro() -> LinearSegmentedColormap:
    """High-contrast red-to-blue diverging (crimson < 0 [depletion/early bias], clean ivory 0, deep blue > 0)."""
    return LinearSegmentedColormap.from_list(
        "nw_rdbu",
        [
            (0.00, "#7C181B"),
            (0.22, "#CF4E36"),
            (0.38, "#F2A672"),
            (0.50, "#F8F8F5"),
            (0.66, "#76B2D8"),
            (0.85, "#286CA1"),
            (1.00, "#133868"),
        ],
        N=256,
    )


def cmap_ylorrd_hydro() -> LinearSegmentedColormap:
    """Luminous sequential hydrological risk/deficit ramp (ivory-sand -> gold-amber -> terracotta -> crimson)."""
    return LinearSegmentedColormap.from_list(
        "nw_ylorrd",
        [
            (0.00, "#F8F6EE"),
            (0.18, "#F7E094"),
            (0.40, "#F1AD50"),
            (0.64, "#E06838"),
            (0.84, "#B32B23"),
            (1.00, "#5B0F14"),
        ],
        N=256,
    )


def cmap_brbg_biotic() -> LinearSegmentedColormap:
    """Luminous arid-to-vegetated biotic partitioning ramp (warm ivory 0% -> sage-emerald -> deep teal-indigo)."""
    return LinearSegmentedColormap.from_list(
        "nw_biotic",
        [
            (0.00, "#F3F0E6"),
            (0.16, "#D7E6D4"),
            (0.36, "#7EC09B"),
            (0.58, "#2F8A70"),
            (0.80, "#1E5B6E"),
            (1.00, "#133352"),
        ],
        N=256,
    )


def style_seamless_map(
    ax: plt.Axes,
    extent: Optional[List[float]] = None,
    global_map: bool = True,
    add_states: bool = False,
    hi_res: bool = False,
) -> None:
    """Apply bright #F2F3F5 land base and crisp top-layer #333B42 coastlines & main country borders."""
    if global_map:
        ax.set_global()
    elif extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    res = "50m" if (hi_res or not global_map) else "110m"
    ax.add_feature(cfeature.LAND.with_scale(res), facecolor=LAND_SEAMLESS_BG, edgecolor="none", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale(res), linewidth=0.38, edgecolor=COAST_INK, alpha=0.72, zorder=7)
    ax.add_feature(cfeature.COASTLINE.with_scale(res), linewidth=0.45, edgecolor=COAST_INK, zorder=8)
    if add_states:
        ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.30, edgecolor=COAST_INK, alpha=0.68, zorder=7)
    ax.spines["geo"].set_linewidth(0.50)
    ax.spines["geo"].set_edgecolor("#4A525D")


def draw_slim_boxplot(
    ax: plt.Axes,
    data_list: List[np.ndarray],
    colors: List[str],
    labels: List[str],
    ylabel: str,
    ylim: Tuple[float, float],
    zero_line: bool = True,
    ref_50: bool = False,
) -> None:
    """Compact Nature-style vertical boxplot (median bar, IQR box, P10-P90 whisker, white mean dot)."""
    despine(ax)
    if zero_line:
        ax.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.6, zorder=1)
    if ref_50:
        ax.axhline(50.0, color=PAL["hotspot"], linestyle=":", linewidth=0.6, alpha=0.75, zorder=1)
    xs = np.arange(len(data_list), dtype=float)
    bw = 0.44
    for i, (arr, col) in enumerate(zip(data_list, colors)):
        v = arr[np.isfinite(arr)]
        if v.size < 5:
            continue
        p10, q25, med, q75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
        mn = float(np.mean(v))
        ax.plot([i, i], [p10, p90], color=col, linewidth=0.90, zorder=2)
        ax.add_patch(
            FancyBboxPatch(
                (i - bw / 2, q25), bw, max(q75 - q25, 0.04),
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor=col, alpha=0.36, edgecolor=col, linewidth=0.80, zorder=3,
            )
        )
        ax.plot([i - bw / 2, i + bw / 2], [med, med], color=col, linewidth=1.35, zorder=4)
        ax.scatter([i], [mn], s=14, facecolor="white", edgecolor=col, linewidths=0.85, zorder=5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_xlim(-0.58, len(data_list) - 0.42)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", labelsize=5.8, pad=1.5, length=2.0)
    ax.tick_params(axis="x", labelsize=5.8, pad=1.8, length=1.8)
    ax.set_title(ylabel, fontsize=6.2, pad=3.0)


# =============================================================================
# MAIN FIGURE 1 (Panels a-d, 180 x 195 mm):
#   a: Row 1 Full-Width (~14.8 cm) Global 4,679-Gauge Baseflow Lag Map + Flush Boxplots
#   b: Row 2 Full-Width (~14.8 cm) Global 2,183-Basin GRACE TWSA Lag Seamless Map + Flush Boxplots
#      (a & b share 1 prominent horizontal colorbar)
#   c: Row 3 Left (~9.4 cm) CONUS 3,099-County USDM Retreat Deficit Map + Paired USGS Boreholes
#   d: Row 3 Right (~8.0 cm) Multi-Tier Synchronized Recovery Trajectories (-6 to +18 mo)
# =============================================================================
def plot_fig1(logger) -> None:
    g_sp = pd.read_csv(PHASE6_DIR / "fig1_spatial_gauges_4733.csv")
    b5_sp = pd.read_csv(PHASE6_DIR / "fig1_spatial_lev05_false_relief.csv")
    cnty_sp = pd.read_csv(PHASE6_DIR / "fig1_spatial_conus_usdm_counties.csv")
    cnty_sp["FIPS"] = cnty_sp["FIPS"].astype(str).str.zfill(5)
    wells_usdm = pd.read_csv(PHASE6_DIR / "fig1_spatial_conus_usdm_wells.csv")
    ev_wells = pd.read_csv(PROC_DIR / "events_usgs_boreholes.csv", usecols=["trigger_index", "well_id", "well_class", "Delta_T_well_gpp_all_00"])
    npz = np.load(PROC_DIR / "event_trajectories_composite.npz", allow_pickle=True)
    bf_tr = pd.read_csv(PHASE2_DIR / "test1a_storm_pulse_trajectories.csv")
    w_tr = pd.read_csv(PHASE5_DIR / "mod1_well_trajectories.csv")

    gdf5 = load_lev_gdf(5, simplify_tol=0.06).merge(
        b5_sp[["HYBAS_ID", "lag_twsa_ens_mo", "lag_csr_mo", "lag_jpl_mo", "basin_class"]],
        on="HYBAS_ID", how="inner",
    )
    cnty_gdf = gpd.read_file(RAW_DIR / "us_counties_fips.geojson")
    cnty_gdf["FIPS"] = cnty_gdf["id"].astype(str).str.zfill(5)
    non_conus_fp = {"02", "15", "60", "66", "69", "72", "78"}
    cnty_gdf = cnty_gdf[~cnty_gdf["STATE"].astype(str).str.zfill(2).isin(non_conus_fp)].copy()
    cnty_gdf = cnty_gdf.merge(cnty_sp[["FIPS", "post_retreat_deficit_pct"]], on="FIPS", how="left")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 7.82))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.10, 1.10, 0.14, 1.20], hspace=0.35)

    cmap_lag = cmap_rdbu_rev_hydro()
    norm_lag = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=5.0)

    # ---- Row 1: Panel a (Full-Width ~14.8 cm Global Gauge Baseflow Lag Map + Flush Boxplots) ----
    gs_a = gs[0].subgridspec(1, 2, width_ratios=[4.35, 0.86], wspace=0.08)
    ax_ma = fig.add_subplot(gs_a[0, 0], projection=ccrs.Robinson())
    style_seamless_map(ax_ma, global_map=True)

    g_plot = g_sp.dropna(subset=["lag_qbase_mo"]).copy()
    g_plot["dt_val"] = g_plot["lag_qbase_mo"].to_numpy(dtype=float)
    g_ord = g_plot.reindex(g_plot["dt_val"].abs().sort_values().index)
    ax_ma.scatter(
        g_ord["lon"], g_ord["lat"], c=g_ord["dt_val"], cmap=cmap_lag, norm=norm_lag,
        s=5.8, marker="o", alpha=0.90, edgecolors="white", linewidths=0.14,
        transform=ccrs.PlateCarree(), zorder=6,
    )
    ax_ma.set_title("Global perennial baseflow recovery lag (4,679 stream gauges)", fontsize=7.1, pad=4.0)
    add_panel_label(ax_ma, "a", x=-0.05, y=1.10)

    ax_ba = fig.add_subplot(gs_a[0, 1])
    w_nat = ev_wells[(ev_wells["trigger_index"] == "SPEI3") & (ev_wells["well_class"] == "Natural_Aquifer_Wells")].groupby("well_id")["Delta_T_well_gpp_all_00"].mean().to_numpy(dtype=float)
    g_nat = g_sp[g_sp["basin_class"] == "Reference_Natural"]
    draw_slim_boxplot(
        ax_ba,
        [g_nat["lag_qobs_mo"].to_numpy(dtype=float), g_nat["lag_qbase_mo"].to_numpy(dtype=float), w_nat],
        [PAL["streamflow"], PAL["baseflow"], PAL["gwsa"]],
        ["Flow", "Base", "Well"],
        "ΔT (mo)",
        (-1.4, 8.2),
    )

    # ---- Row 2: Panel b (Full-Width ~14.8 cm Global GRACE TWSA Lag Seamless Map + Flush Boxplots) ----
    gs_b = gs[1].subgridspec(1, 2, width_ratios=[4.35, 0.86], wspace=0.08)
    ax_mb = fig.add_subplot(gs_b[0, 0], projection=ccrs.Robinson())
    style_seamless_map(ax_mb, global_map=True)
    gdf5.dropna(subset=["lag_twsa_ens_mo"]).plot(
        column="lag_twsa_ens_mo", ax=ax_mb, transform=ccrs.PlateCarree(),
        cmap=cmap_lag, norm=norm_lag, edgecolor="face", linewidth=0.03, zorder=3,
    )
    ax_mb.set_title("Regional GRACE TWSA recovery lag (2,183 Level-05 basins)", fontsize=7.1, pad=4.0)
    add_panel_label(ax_mb, "b", x=-0.05, y=1.10)

    ax_bb = fig.add_subplot(gs_b[0, 1])
    b_nat = b5_sp[b5_sp["basin_class"] == "Reference_Natural"]
    b_reg = b5_sp[b5_sp["basin_class"] != "Reference_Natural"]
    draw_slim_boxplot(
        ax_bb,
        [b_nat["lag_csr_mo"].to_numpy(dtype=float), b_nat["lag_jpl_mo"].to_numpy(dtype=float), b_reg["lag_twsa_ens_mo"].to_numpy(dtype=float)],
        [PAL["twsa"], "#4E6A85", PAL["hotspot"]],
        ["CSR", "JPL", "Reg"],
        "ΔT (mo)",
        (-1.4, 6.2),
    )

    # Shared prominent colorbar for a & b
    gs_cb1 = gs[2].subgridspec(1, 3, width_ratios=[0.18, 0.64, 0.18])
    cax1 = fig.add_subplot(gs_cb1[0, 1])
    p1 = cax1.get_position()
    cax1.set_position([p1.x0, p1.y0 + p1.height * 0.85, p1.width, 0.0090])
    sm1 = plt.cm.ScalarMappable(cmap=cmap_lag, norm=norm_lag)
    sm1.set_array([])
    cb1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal", extend="both")
    cb1.set_ticks([-2, -1, 0, 1, 2, 3, 4, 5])
    cb1.ax.tick_params(labelsize=6.0, length=1.8, pad=1.2)
    cb1.outline.set_linewidth(0.45)
    cb1.set_label("Symmetric-clock green-to-blue hydrological recovery lag, $\\Delta T = T_{\\mathrm{blue}} - T_{\\mathrm{green}}$ (months; a, b)", fontsize=6.1, labelpad=1.5)

    # ---- Row 3: Panels c (CONUS County USDM Retreat Deficit Map + Wells) & d (Multi-Tier Trajectories) ----
    gs_bot = gs[3].subgridspec(1, 2, width_ratios=[1.16, 1.00], wspace=0.24)

    gs_c = gs_bot[0, 0].subgridspec(2, 1, height_ratios=[1.0, 0.08], hspace=0.08)
    ax_mc = fig.add_subplot(gs_c[0, 0], projection=ccrs.PlateCarree())
    style_seamless_map(ax_mc, extent=[-124.8, -66.6, 24.4, 49.6], global_map=False, add_states=True, hi_res=True)

    cmap_prob = cmap_ylorrd_hydro()
    norm_prob = Normalize(vmin=25.0, vmax=88.0)

    c_na = cnty_gdf[cnty_gdf["post_retreat_deficit_pct"].isna()]
    c_ok = cnty_gdf[cnty_gdf["post_retreat_deficit_pct"].notna()]
    if not c_na.empty:
        c_na.plot(ax=ax_mc, transform=ccrs.PlateCarree(), facecolor=LAND_SEAMLESS_BG, edgecolor="#FFFFFF", linewidth=0.05, zorder=1)
    c_ok.plot(
        column="post_retreat_deficit_pct", ax=ax_mc, transform=ccrs.PlateCarree(),
        cmap=cmap_prob, norm=norm_prob, edgecolor="#FFFFFF", linewidth=0.06, zorder=2,
    )

    w_conus = wells_usdm[(wells_usdm["lon"] >= -124.8) & (wells_usdm["lon"] <= -66.6) & (wells_usdm["lat"] >= 24.4) & (wells_usdm["lat"] <= 49.6)].copy()
    w_def = w_conus[w_conus["mean_dh_at_retreat_m"] < 0]
    w_rec = w_conus[w_conus["mean_dh_at_retreat_m"] >= 0]
    ax_mc.scatter(
        w_rec["lon"], w_rec["lat"], s=4.5, marker="o", facecolor="#2B83BA",
        edgecolor="white", linewidths=0.16, alpha=0.80, transform=ccrs.PlateCarree(), zorder=9,
    )
    ax_mc.scatter(
        w_def["lon"], w_def["lat"], s=6.5, marker="v", facecolor="#13294B",
        edgecolor="white", linewidths=0.18, alpha=0.88, transform=ccrs.PlateCarree(), zorder=10,
    )
    ax_mc.text(
        0.02, 0.03,
        "62.5%–68.3% still in deficit\nPaired wells: −0.39 m (▽ < 0 m)",
        transform=ax_mc.transAxes, fontsize=5.35, fontweight="bold", color="#7C181B", ha="left", va="bottom",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.45},
        zorder=12,
    )
    ax_mc.set_title("CONUS county deficit at USDM retreat & paired boreholes", fontsize=6.65, pad=3.5)
    add_panel_label(ax_mc, "c", x=-0.05, y=1.08)

    cax_c = fig.add_subplot(gs_c[1, 0])
    pc = cax_c.get_position()
    cax_c.set_position([pc.x0 + 0.01, pc.y0 + pc.height * 0.35, pc.width - 0.02, 0.0082])
    sm_c = plt.cm.ScalarMappable(cmap=cmap_prob, norm=norm_prob)
    sm_c.set_array([])
    cb_c = fig.colorbar(sm_c, cax=cax_c, orientation="horizontal", extend="both")
    cb_c.set_ticks([25, 40, 55, 70, 85])
    cb_c.ax.tick_params(labelsize=5.5, length=1.5, pad=1.0)
    cb_c.outline.set_linewidth(0.42)
    cb_c.set_label("Hydrological deficit rate at USDM retreat (%)", fontsize=5.65, labelpad=1.2)

    # Panel d: Multi-Tier Synchronized Recovery Trajectories (-6 to +18 mo)
    ax_d = fig.add_subplot(gs_bot[0, 1])
    despine(ax_d)
    ax_d.axvspan(-6, 0, color=PAL["stone"], alpha=0.35, lw=0, zorder=0)
    ax_d.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65, zorder=1)
    ax_d.axvline(0.0, color="#7A8490", linestyle=":", linewidth=0.65, zorder=1)

    tau_l = npz["lev05_tau"]
    nat_l = npz["lev05_basin_class"] == "Reference_Natural"
    m_l = (tau_l >= -6) & (tau_l <= 18)
    t_x = tau_l[m_l].astype(float)
    y_gpp = np.nanmean(npz["lev05_gpp"][nat_l][:, m_l], axis=0)
    y_nirv = np.nanmean(npz["lev05_nirv"][nat_l][:, m_l], axis=0)
    y_csr = np.nanmean(npz["lev05_csr_twsa_cm"][nat_l][:, m_l], axis=0)

    sub_bf = bf_tr[(bf_tr["tau_mo"] >= -6) & (bf_tr["tau_mo"] <= 18)]
    y_qq = sub_bf[sub_bf["variable"] == "Q_quick_eck80"].sort_values("tau_mo")["mean_z_SD"].to_numpy()
    y_qt = sub_bf[sub_bf["variable"] == "Q_total"].sort_values("tau_mo")["mean_z_SD"].to_numpy()
    y_qb = sub_bf[sub_bf["variable"] == "Q_base_eck80"].sort_values("tau_mo")["mean_z_SD"].to_numpy()
    sub_wt = w_tr[(w_tr["well_class"] == "Natural_Aquifer_Wells") & (w_tr["variable"] == "z_well") & (w_tr["tau_mo"] >= -6) & (w_tr["tau_mo"] <= 18)].sort_values("tau_mo")

    m_post = (t_x >= 0) & (t_x <= 12)
    ax_d.fill_between(
        t_x[m_post], np.minimum(y_csr[m_post], y_gpp[m_post]), y_gpp[m_post],
        where=(y_gpp[m_post] > y_csr[m_post]), color=PAL["hotspot"], alpha=0.22, lw=0, zorder=2,
    )

    for tx_i, yv_i, col_i, ls_i, lw_i, mk_i, lbl_i in [
        (t_x, y_gpp, PAL["canopy"], "-", 1.45, "o", "Canopy GPP"),
        (t_x, y_nirv, PAL["canopy_light"], "--", 1.10, None, "MODIS NIRv"),
        (t_x, y_qq, PAL["quickflow"], "-.", 1.15, None, "Quickflow"),
        (t_x, y_qt, PAL["streamflow"], "-", 1.25, None, "Streamflow"),
        (t_x, y_qb, PAL["baseflow"], "-", 1.40, "D", "Baseflow"),
        (sub_wt["tau_mo"].to_numpy(dtype=float), sub_wt["mean"].to_numpy(dtype=float), PAL["gwsa"], ":", 1.30, "^", "USGS wells"),
        (t_x, y_csr, PAL["twsa"], "-", 1.50, "s", "GRACE TWSA"),
    ]:
        ax_d.plot(tx_i, yv_i, color=col_i, linestyle=ls_i, linewidth=lw_i, label=lbl_i, zorder=4)
        if mk_i is not None:
            idx_m = np.isin(tx_i, [-6, -3, 0, 3, 6, 9, 12, 15, 18])
            ax_d.scatter(tx_i[idx_m], yv_i[idx_m], s=14, marker=mk_i, color=col_i, edgecolors="white", linewidths=0.45, zorder=5)

    idx0 = int(np.where(t_x == 0)[0][0])
    ax_d.annotate(
        "t = 0 storm pulse", xy=(0.0, float(y_qq[idx0])), xytext=(-6.0, 0.28),
        fontsize=5.2, fontweight="bold", color="#3A6278",
        arrowprops={"arrowstyle": "->", "color": PAL["quickflow"], "lw": 0.65},
    )
    ax_d.annotate(
        "False-relief (~59% < 0) | 84.0% debt",
        xy=(2.6, -0.15), xytext=(2.8, 0.28),
        fontsize=5.0, fontweight="bold", color="#85382E",
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.92, "lw": 0.38},
        arrowprops={"arrowstyle": "->", "color": PAL["hotspot"], "lw": 0.65},
    )
    ax_d.legend(
        loc="lower right", ncol=2, fontsize=4.7, handlelength=0.95, handletextpad=0.20,
        columnspacing=0.40, labelspacing=0.12, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
    )
    ax_d.set_xlim(-6.4, 18.8)
    ax_d.set_ylim(-1.08, 0.42)
    ax_d.set_xticks([-6, -3, 0, 3, 6, 9, 12, 15, 18])
    ax_d.set_xlabel("Months relative to drought termination")
    ax_d.set_ylabel("Standardized anomaly (SD)")
    ax_d.set_title("Synchronized canopy-to-subsurface recovery", fontsize=6.65, pad=3.5)
    add_panel_label(ax_d, "d", x=-0.16, y=1.08)

    save_publication_figure(fig, FIG_MAIN_DIR / "Fig1_Global_Green_Blue_Cascade", dpi=600, logger=logger)


# =============================================================================
# MAIN FIGURE 2 (Panels a-c, 180 x 165 mm):
#   a: Top Row (54% height) Giant Global Biotic Partitioning Share Seamless Map + Flush 5-deg Lat Profile
#   b: Bottom-Left (~9.6 cm) Continuous Dual-Tone Aridity Phase Spectrum + Right-Axis Area Curve & Badge
#   c: Bottom-Right (~7.8 cm) Counterfactual Lag & Deficit Decomposition Bars (100%)
# =============================================================================
def plot_fig2(logger) -> None:
    b5_bio = pd.read_csv(PHASE6_DIR / "fig2_spatial_biotic_lev05.csv")
    ga_bio = pd.read_csv(PHASE6_DIR / "fig2_spatial_biotic_gauges.csv")
    lat_bio = pd.read_csv(PHASE6_DIR / "fig2_latitudinal_biotic_profile.csv")
    cont_ai = pd.read_csv(PHASE6_DIR / "fig2_continuous_aridity_sliding.csv")
    df_p7 = pd.read_csv(PHASE2_DIR / "mod5_h2_pmlv2_7bin_aridity_phase.csv")
    df_tri = pd.read_csv(PHASE5_DIR / "mod2_tripartite_attribution_ledger.csv")

    gdf5 = load_lev_gdf(5, simplify_tol=0.06).merge(
        b5_bio[["HYBAS_ID", "biotic_share_pct"]], on="HYBAS_ID", how="left",
    )

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.50))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.26, 0.11, 1.04], hspace=0.30)

    # ---- Row 1: Panel a (Giant ~14.8 cm Global Seamless Map + Flush 5-deg Latitudinal Profile) ----
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[4.35, 0.90], wspace=0.10)
    ax_ma = fig.add_subplot(gs_top[0, 0], projection=ccrs.Robinson())
    style_seamless_map(ax_ma, global_map=True)

    cmap_bio = cmap_brbg_biotic()
    norm_bio = Normalize(vmin=0.0, vmax=48.0)

    gdf5.dropna(subset=["biotic_share_pct"]).plot(
        column="biotic_share_pct", ax=ax_ma, transform=ccrs.PlateCarree(),
        cmap=cmap_bio, norm=norm_bio, edgecolor="face", linewidth=0.03, zorder=3,
    )
    ga_ord = ga_bio.sort_values("biotic_share_pct")
    ax_ma.scatter(
        ga_ord["lon"], ga_ord["lat"], c=ga_ord["biotic_share_pct"], cmap=cmap_bio, norm=norm_bio,
        s=4.5, marker="o", alpha=0.88, edgecolors="white", linewidths=0.14,
        transform=ccrs.PlateCarree(), zorder=6,
    )
    ax_ma.set_title("Global counterfactual early-rewetting biotic transpiration partitioning share (%)", fontsize=7.2, pad=4.0)
    add_panel_label(ax_ma, "a", x=-0.03, y=1.07)

    ax_lat = fig.add_subplot(gs_top[0, 1])
    despine(ax_lat)
    sg = lat_bio[(lat_bio["tier"] == "Baseflow") & (lat_bio["lat_band"] >= -52.5) & (lat_bio["lat_band"] <= 67.5)].sort_values("lat_band")
    sl = lat_bio[(lat_bio["tier"] == "GRACE_TWSA") & (lat_bio["lat_band"] >= -52.5) & (lat_bio["lat_band"] <= 67.5)].sort_values("lat_band")
    ax_lat.fill_betweenx(sg["lat_band"], sg["mean_pct"] - sg["se_pct"], sg["mean_pct"] + sg["se_pct"], color=PAL["baseflow"], alpha=0.22, lw=0)
    ax_lat.plot(sg["mean_pct"], sg["lat_band"], color=PAL["baseflow"], linewidth=1.35, label="Baseflow")
    ax_lat.plot(sl["mean_pct"], sl["lat_band"], color="#2F8A70", linewidth=1.25, linestyle="--", label="TWSA")
    ax_lat.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.55)
    ax_lat.set_ylim(-55, 68)
    ax_lat.set_xlim(0, 44)
    ax_lat.set_yticks([-45, -20, 0, 20, 45, 65])
    ax_lat.set_yticklabels(["45°S", "20°S", "0°", "20°N", "45°N", "65°N"], fontsize=5.8)
    ax_lat.tick_params(axis="x", labelsize=5.8)
    ax_lat.set_xlabel("Zonal share (%)", fontsize=6.2)
    ax_lat.set_title("Zonal profile", fontsize=6.4, pad=3.0)
    ax_lat.legend(loc="lower right", fontsize=5.1, handlelength=0.95, labelspacing=0.12, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    gs_cb2 = gs[1].subgridspec(1, 3, width_ratios=[0.10, 0.72, 0.18])
    cax2 = fig.add_subplot(gs_cb2[0, 1])
    p2 = cax2.get_position()
    cax2.set_position([p2.x0, p2.y0 + p2.height * 0.56, p2.width, 0.0095])
    sm2 = plt.cm.ScalarMappable(cmap=cmap_bio, norm=norm_bio)
    sm2.set_array([])
    cb2 = fig.colorbar(sm2, cax=cax2, orientation="horizontal", extend="max")
    cb2.set_ticks([0, 10, 20, 30, 40, 48])
    cb2.ax.tick_params(labelsize=5.9, length=1.8, pad=1.2)
    cb2.outline.set_linewidth(0.45)
    cb2.set_label("Counterfactual biotic deficit share (% of 6-month post-drought deficit, p₁₀ low-canopy baseline)", fontsize=6.0, labelpad=1.5)

    # ---- Row 2: Panels b (Continuous Dual-Tone Aridity Phase Transition) & c (Counterfactual Decomposition) ----
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.22, 0.92], wspace=0.58)

    ax_b = fig.add_subplot(gs_bot[0, 0])
    despine(ax_b)
    ax_b_r = ax_b.twinx()
    ax_b_r.spines["top"].set_visible(False)
    ax_b_r.spines["left"].set_visible(False)
    ax_b_r.spines["right"].set_linewidth(0.60)
    ax_b_r.spines["right"].set_color("#9B2C2C")

    x_ai = cont_ai["ai_center"].to_numpy(dtype=float)
    y_ens = cont_ai["beta_multi_obs_mean"].to_numpy(dtype=float)
    se_ens = cont_ai["se_multi_obs_mean"].to_numpy(dtype=float)

    ax_b.axvspan(0.20, 0.65, color="#EAF2F4", alpha=0.60, lw=0, zorder=0)
    ax_b.axvspan(0.65, 1.98, color="#FBF3EB", alpha=0.58, lw=0, zorder=0)
    ax_b.axvline(0.65, color="#8C6239", linestyle="--", linewidth=0.75, zorder=2)
    ax_b.axvline(1.00, color="#A85D48", linestyle=":", linewidth=0.70, zorder=2)
    ax_b.axhline(0.0, color=PAL["ink"], linewidth=0.65, zorder=2)

    ax_b.fill_between(x_ai, np.minimum(y_ens, 0.0), 0.0, where=(y_ens <= 0.01), interpolate=True, color="#4A89A8", alpha=0.46, lw=0, zorder=2, label="Moisture-limited (<0)")
    ax_b.fill_between(x_ai, 0.0, np.maximum(y_ens, 0.0), where=(y_ens >= -0.01), interpolate=True, color="#D97A54", alpha=0.46, lw=0, zorder=2, label="Energy-competing (>0)")
    ax_b.fill_between(x_ai, y_ens - se_ens, y_ens + se_ens, color=PAL["twsa"], alpha=0.15, lw=0, zorder=3)
    ax_b.plot(x_ai, y_ens, color="#1D3557", linewidth=1.60, zorder=4, label="Sliding multi-source β")

    for fp, flbl, mk, col_p in [
        ("GLEAM_Transpiration_Partition_Delta_Et_P", "GLEAM Δ(Et/P)", "o", PAL["twsa"]),
        ("PMLv2_Transpiration_Partition_Delta_Ec_P", "PML-v2 Δ(Ec/P)", "s", PAL["hotspot"]),
        ("GOSIF_RemoteSensing_Delta_GPP_P", "GOSIF Δ(GPP/P)", "^", PAL["canopy"]),
    ]:
        s7 = df_p7[(df_p7["focal_predictor"] == fp) & (df_p7["blue_observable"].isin(["Caravan_Qobs", "GRACE_CSR_TWSA", "GRACE_JPL_TWSA"]))]
        g7 = s7.groupby("bin_order", as_index=False).agg(ai=("ai_median", "mean"), b=("beta_std", "mean"))
        ax_b.scatter(g7["ai"], g7["b"], s=20, marker=mk, color=col_p, edgecolors="white", linewidths=0.5, label=flbl, zorder=6)

    area_y = cont_ai["nat_area_density_Mkm2_per_AI"].to_numpy(dtype=float)
    pct_65 = 64.2
    ax_b_r.plot(x_ai, area_y, color="#A61C1C", linewidth=1.40, linestyle="-", zorder=5)
    ax_b_r.set_ylim(0.0, max(float(area_y.max()) * 1.24, 52.0))
    ax_b_r.tick_params(axis="y", colors="#9B2C2C", labelsize=5.7, length=2.0, pad=1.5)
    ax_b_r.set_ylabel("Natural area (10⁶ km² / AI)", color="#9B2C2C", fontsize=6.1, labelpad=2.5)

    ax_b.text(0.42, 0.34, "Moisture-limited", fontsize=5.15, fontweight="bold", color="#2B5B78", ha="center")
    ax_b.text(
        2.11, -0.225,
        f"{pct_65:.1f}% area ≥0.65 | 0.47–0.56 mm/mm*\nFine soil 2.3× (+0.31*** vs +0.13*)",
        fontsize=4.75, fontweight="bold", color="#7C181B", ha="right", va="bottom",
        bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.93, "lw": 0.38},
        zorder=7,
    )
    ax_b.set_xlim(0.18, 2.15)
    ax_b.set_ylim(-0.25, 0.41)
    ax_b.set_xlabel("Climate aridity gradient, AI = P / PET")
    ax_b.set_ylabel("6-mo deficit slope β (±1 s.e.)")
    ax_b.legend(loc="upper right", ncol=2, fontsize=4.55, handlelength=0.85, handletextpad=0.20, columnspacing=0.38, labelspacing=0.10, frameon=True, facecolor="white", framealpha=0.91, edgecolor="none")
    add_panel_label(ax_b, "b", x=-0.16, y=1.08)

    # Panel c: Counterfactual Lag & Deficit Decomposition Bars (100%)
    ax_c = fig.add_subplot(gs_bot[0, 1])
    despine(ax_c)
    tri_p = df_tri[df_tri["counterfactual_baseline"] == "Primary_Dormant_p10_Physical"]
    tri_rows = [
        ("Caravan_Qobs", "Delta_T_BG_mo", "Global_All_Evaluated_Events", "Global river\nlag (n=10,441)"),
        ("Caravan_Qbase_Eck80", "Delta_T_BG_mo", "Global_All_Evaluated_Events", "Global baseflow\nlag (n=10,349)"),
        ("Caravan_Qobs", "Delta_T_BG_mo", "Natural_Subhumid_0.65_1.0", "Subhumid natural\nlag (AI 0.65–1.0)"),
        ("Caravan_Qobs", "Delta_T_BG_mo", "Regulated_All", "Regulated river\nlag (n=2,213)"),
        ("Caravan_Qbase_Eck80", "Deficit_blue_6m_SDmo", "Regulated_Arid_Semiarid_0.2_0.65", "Regulated dryland\n6-mo baseflow def."),
    ]
    for yi, (obs_t, met_t, dom_t, rlbl) in enumerate(tri_rows):
        r = tri_p[(tri_p["blue_observable"] == obs_t) & (tri_p["outcome_metric"] == met_t) & (tri_p["stratum"] == dom_t)].iloc[0]
        sp_h = max(0.0, float(r["passive_share_pct"]))
        sb_t = max(0.0, float(r["active_biotic_share_pct"]))
        sa_r = max(0.0, float(r["anthropogenic_share_pct"]))
        tot_s = max(sp_h + sb_t + sa_r, 1e-6)
        sp_h, sb_t, sa_r = 100.0 * sp_h / tot_s, 100.0 * sb_t / tot_s, 100.0 * sa_r / tot_s

        x0 = 0.0
        for w_s, col_s in [(sp_h, PAL["baseflow"]), (sb_t, PAL["canopy"]), (sa_r, PAL["hotspot"])]:
            if w_s > 0.35:
                ax_c.add_patch(FancyBboxPatch((x0, yi - 0.25), w_s, 0.50, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor=col_s, alpha=0.90, edgecolor="white", lw=0.5))
                if w_s >= 13.0:
                    ax_c.text(x0 + 0.5 * w_s, yi, f"{w_s:.1f}%", ha="center", va="center", fontsize=5.1, fontweight="bold", color="white")
                elif w_s >= 6.5:
                    ax_c.text(x0 + 0.5 * w_s, yi, f"{w_s:.1f}%", ha="center", va="center", fontsize=4.7, fontweight="bold", color="white")
                x0 += w_s

    ax_c.scatter([], [], s=24, marker="s", color=PAL["baseflow"], label="Residual hydrogeol.")
    ax_c.scatter([], [], s=24, marker="s", color=PAL["canopy"], label="Biotic (p₁₀)")
    ax_c.scatter([], [], s=24, marker="s", color=PAL["hotspot"], label="Human reg.")
    ax_c.set_yticks(range(len(tri_rows)))
    ax_c.set_yticklabels([r[3] for r in tri_rows], fontsize=5.5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 101.5)
    ax_c.set_ylim(len(tri_rows) - 0.35, -0.78)
    ax_c.set_xlabel("Counterfactual decomposition (%)")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, 1.04), ncol=3, fontsize=4.8, handletextpad=0.18, columnspacing=0.45, frameon=False)
    add_panel_label(ax_c, "c", x=-0.30, y=1.08)

    save_publication_figure(fig, FIG_MAIN_DIR / "Fig2_Interception_Phase_Transition", dpi=600, logger=logger)


# =============================================================================
# MAIN FIGURE 3 (Panels a-c, 180 x 165 mm):
#   a: Top Row (50% height) High-Res 3-Continent 40-Yr Baseflow Efficiency Shift Map Matrix (n = 2,618)
#   b: Bottom-Left (~9.4 cm) Continuous 1985-2024 Annual Dual-Axis Q_base/P vs Et + Embedded Dual-Filter Bar
#   c: Bottom-Right (~8.0 cm) Epoch-Local River Stationarity vs 3-Source Canopy Overshoot Butterfly
# =============================================================================
def plot_fig3(logger) -> None:
    f3_sp = pd.read_csv(PHASE6_DIR / "fig3_spatial_40yr_baseflow_shift_2618.csv").iloc[:2618].copy()
    ann = pd.read_csv(PHASE6_DIR / "fig3_annual_40yr_continuous.csv")
    df_1c = pd.read_csv(PHASE2_DIR / "test1c_h3a_40yr_baseflow_erosion.csv")
    df_3 = pd.read_csv(TABLES_DIR / "fig3_h3a_natural_greening_decomposition.csv")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.50))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.16, 0.11, 1.08], hspace=0.30)

    # ---- Row 1: Panel a (Large 3-Domain 40-Yr Baseflow Efficiency Shift Map Matrix, n = 2,618) ----
    gs_maps = gs[0].subgridspec(1, 3, width_ratios=[1.36, 0.94, 0.80], wspace=0.10)
    cmap_bf = cmap_rdbu_hydro()  # Crimson = baseflow erosion (<0), Blue = increase (>0)
    norm_bf = TwoSlopeNorm(vmin=-0.065, vcenter=0.0, vmax=0.065)

    reg_specs = [
        ("North America", [-141.5, -52.5, 24.5, 68.5], (f3_sp["lon"] < -30) & (f3_sp["lat"] > 12)),
        ("Europe", [-10.8, 22.0, 44.8, 60.2], (f3_sp["lon"] >= -25) & (f3_sp["lon"] <= 50) & (f3_sp["lat"] >= 34)),
        ("South America", [-75.8, -34.0, -54.5, 2.5], (f3_sp["lon"] < -30) & (f3_sp["lat"] <= 12)),
    ]
    for idx_m, (rtitle, ext, m_reg) in enumerate(reg_specs):
        ax_m = fig.add_subplot(gs_maps[0, idx_m], projection=ccrs.PlateCarree())
        style_seamless_map(ax_m, extent=ext, global_map=False, add_states=(idx_m == 0), hi_res=True)
        sub_r = f3_sp[m_reg].copy()
        sub_ord = sub_r.reindex(sub_r["d_Qbase_P_eck_clim_adj"].abs().sort_values().index)
        ax_m.scatter(
            sub_ord["lon"], sub_ord["lat"], c=sub_ord["d_Qbase_P_eck_clim_adj"],
            cmap=cmap_bf, norm=norm_bf, s=11.0, marker="o", alpha=0.90,
            edgecolors="white", linewidths=0.22, transform=ccrs.PlateCarree(), zorder=9,
        )
        ax_m.set_title(f"{rtitle} (n = {len(sub_r):,})", fontsize=6.4, pad=3.0)
        if idx_m == 0:
            add_panel_label(ax_m, "a", x=-0.07, y=1.08)

    gs_cb3 = gs[1].subgridspec(1, 3, width_ratios=[0.10, 0.80, 0.10])
    cax3 = fig.add_subplot(gs_cb3[0, 1])
    p3 = cax3.get_position()
    cax3.set_position([p3.x0, p3.y0 + p3.height * 0.56, p3.width, 0.0095])
    sm3 = plt.cm.ScalarMappable(cmap=cmap_bf, norm=norm_bf)
    sm3.set_array([])
    cb3 = fig.colorbar(sm3, cax=cax3, orientation="horizontal", extend="both")
    cb3.set_ticks([-0.05, -0.025, 0.0, 0.025, 0.05])
    cb3.ax.tick_params(labelsize=5.9, length=1.8, pad=1.2)
    cb3.outline.set_linewidth(0.45)
    cb3.set_label("40-year climate-adjusted perennial baseflow efficiency shift, $\\Delta(Q_{\\mathrm{base}} / P)$ (1985–2004 to 2005–2024; n = 2,618)", fontsize=5.95, labelpad=1.5)

    # ---- Row 2: Panels b (Continuous 40-Yr Annual Evolution + Dual-Filter Bar) & c (Overshoot Butterfly) ----
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.18, 0.94], wspace=0.58)

    ax_b = fig.add_subplot(gs_bot[0, 0])
    despine(ax_b)
    ax_b_r = ax_b.twinx()
    ax_b_r.spines["top"].set_visible(False)
    ax_b_r.spines["left"].set_visible(False)
    ax_b_r.spines["right"].set_linewidth(0.60)
    ax_b_r.spines["right"].set_color(PAL["canopy"])

    s_q4 = ann[ann["cohort"] == "TopQ4_StrongGreening"].sort_values("year")
    s_q1 = ann[ann["cohort"] == "BotQ1_StableControl"].sort_values("year")
    yrs = s_q4["year"].to_numpy(dtype=float)
    y_hi = s_q4["Qbase_P_level_clim_adj"].to_numpy(dtype=float)
    se_hi = s_q4["d_Qbase_P_se"].to_numpy(dtype=float)
    yrs_lo = s_q1["year"].to_numpy(dtype=float)
    y_lo = s_q1["Qbase_P_level_clim_adj"].to_numpy(dtype=float)
    et_hi = s_q4["Et_level_mm_yr"].to_numpy(dtype=float)

    m_qb = np.isfinite(y_hi)
    m_lo = np.isfinite(y_lo)
    ax_b.fill_between(yrs[m_qb], y_hi[m_qb] - se_hi[m_qb], y_hi[m_qb] + se_hi[m_qb], color=PAL["baseflow"], alpha=0.16, lw=0, zorder=2)
    ax_b.plot(yrs[m_qb], y_hi[m_qb], color=PAL["baseflow"], linewidth=1.25, marker="o", markersize=2.3, markeredgecolor="white", markeredgewidth=0.3, zorder=4, label="Q4 Q_base/P")
    slp_qb, icp_qb = np.polyfit(yrs[m_qb], y_hi[m_qb], 1)
    ax_b.plot(yrs[m_qb], icp_qb + slp_qb * yrs[m_qb], color="#163B68", linestyle="--", linewidth=1.35, zorder=5)
    ax_b.plot(yrs_lo[m_lo], y_lo[m_lo], color="#7A8490", linewidth=0.95, linestyle=":", zorder=3, label="Stable Q1")

    m_et = np.isfinite(et_hi)
    ax_b_r.plot(yrs[m_et], et_hi[m_et], color=PAL["canopy"], linewidth=1.15, alpha=0.90, marker="s", markersize=2.0, markeredgecolor="white", markeredgewidth=0.25, zorder=3, label="Q4 E_t (right)")
    slp_et, icp_et = np.polyfit(yrs[m_et], et_hi[m_et], 1)
    ax_b_r.plot(yrs[m_et], icp_et + slp_et * yrs[m_et], color="#2D6A4F", linestyle="-.", linewidth=1.30, zorder=4)

    sub_eck = df_1c[(df_1c["filter"] == "eck80") & (df_1c["stratum"] == "RefNat_All_AI_ge_0.2") & (df_1c["predictor"] == "Continuous_GLEAM_Et_Delta_z")]
    r_tot = sub_eck[sub_eck["dep_var"] == "Delta_Qtotal_over_P"].iloc[0]
    bf_eck = float(r_tot["baseflow_share_of_total_erosion_pct"])
    sub_lh = df_1c[(df_1c["filter"] == "lh925") & (df_1c["stratum"] == "RefNat_All_AI_ge_0.2") & (df_1c["predictor"] == "Continuous_GLEAM_Et_Delta_z")]
    bf_lh = float(sub_lh[sub_lh["dep_var"] == "Delta_Qtotal_over_P"]["baseflow_share_of_total_erosion_pct"].iloc[0])

    ax_b.text(
        0.03, 0.96,
        f"Q4 trend: {slp_qb*10:+.4f}/dec*** | $E_{{\\mathrm{{t}}}}$: {slp_et*10:+.1f} mm/dec***\nAll n=2,618 Δ(Q/P) slope = {float(r_tot['beta']):.4f} ({fmt_p(float(r_tot['p_cl5']))})",
        transform=ax_b.transAxes, fontsize=4.9, fontweight="bold", color=PAL["ink"], va="top",
        bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": "#D5DCE2", "alpha": 0.92, "lw": 0.35},
    )

    # Embedded compact dual-filter split bar at bottom of Panel b
    ax_in = ax_b.inset_axes([0.04, 0.04, 0.92, 0.25])
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.92)
    ax_in.axis("off")
    ax_in.set_xlim(0, 100)
    ax_in.set_ylim(0, 2.15)
    for y0, sh_v, flt_lbl in [(1.10, bf_eck, "Eckhardt"), (0.12, bf_lh, "Lyne–Hollick")]:
        ax_in.add_patch(FancyBboxPatch((0, y0), sh_v - 0.6, 0.78, boxstyle="round,pad=0.01,rounding_size=0.10", facecolor=PAL["baseflow"], edgecolor="white", lw=0.45))
        ax_in.add_patch(FancyBboxPatch((sh_v + 0.6, y0), 100 - sh_v - 0.6, 0.78, boxstyle="round,pad=0.01,rounding_size=0.10", facecolor=PAL["quickflow"], edgecolor="white", lw=0.45))
        ax_in.text(sh_v * 0.5, y0 + 0.39, f"{flt_lbl}: {sh_v:.1f}% baseflow", color="white", fontsize=4.85, fontweight="bold", ha="center", va="center")
        ax_in.text(sh_v + (100 - sh_v) * 0.5, y0 + 0.39, f"{100-sh_v:.1f}%", color=PAL["ink"], fontsize=4.65, fontweight="bold", ha="center", va="center")

    ax_b.set_xlim(1984.2, 2024.8)
    ax_b.set_xticks([1985, 1995, 2005, 2015, 2024])
    ax_b.set_ylim(0.248, 0.398)
    ax_b_r.set_ylim(255.0, 438.0)
    ax_b.set_xlabel("Year (continuous annual natural cohorts)")
    ax_b.set_ylabel("Climate-adj. baseflow ratio, $Q_{\\mathrm{base}} / P$", color=PAL["baseflow"], fontsize=6.0)
    ax_b_r.set_ylabel("Canopy transpiration, $E_{\\mathrm{t}}$ (mm yr⁻¹)", color="#2D6A4F", fontsize=6.0)
    ax_b.tick_params(axis="y", colors=PAL["baseflow"], labelsize=5.7)
    ax_b_r.tick_params(axis="y", colors="#2D6A4F", labelsize=5.7)
    add_panel_label(ax_b, "b", x=-0.17, y=1.08)

    # Panel c: Epoch-Local River Stationarity vs 3-Source Canopy Overshoot Mirrored Butterfly
    ax_c = fig.add_subplot(gs_bot[0, 1])
    despine(ax_c)
    ax_c.axvspan(-5.6, 0.0, color=PAL["streamflow"], alpha=0.06, zorder=0)
    ax_c.axvspan(0.0, 5.9, color=PAL["hotspot"], alpha=0.07, zorder=0)
    ax_c.axvline(0.0, color=PAL["ink"], linestyle="--", linewidth=0.70, zorder=2)

    records_c = [
        ("1985_2004_vs_2005_2024_40yr", "Continuous_gleam_et_mm_Delta_z", "gleam_et_mm", "40-yr GLEAM Et"),
        ("2001_2012_vs_2013_2024_24yr", "Continuous_gpp_Delta_z", "gpp", "24-yr GOSIF GPP"),
        ("2001_2012_vs_2013_2024_24yr", "Continuous_nirv_Delta_z", "nirv", "24-yr MODIS NIRv"),
    ]
    xg_grid = np.linspace(-5.5, 5.8, 280)
    y_centers = [0.0, 1.15, 2.30]
    for yi, (ep, pred, gv, _) in zip(y_centers, records_c):
        sub_s = df_3[(df_3["epoch_pair"] == ep) & (df_3["clock_subset"] == "all_00") & (df_3["stratum"] == "RefNat_All_AI_ge_0.2") & (df_3["predictor"] == pred)]
        rb = sub_s[sub_s["dep_var"] == f"d_Deficit_blue_Q_obs_mm_eploc_6m_paired_{gv}"].iloc[0]
        rg = sub_s[sub_s["dep_var"] == f"d_Deficit_green_{gv}_eploc_6m_pairedBG"].iloc[0]
        xb, seb = float(rb["beta"]), max(float(rb["se_cl5"]), 0.15)
        xg, seg, pg = float(rg["beta"]), max(float(rg["se_cl5"]), 0.15), float(rg["p_cl5"])

        db = np.exp(-0.5 * ((xg_grid - xb) / seb) ** 2)
        db = db / db.max() * 0.30
        dg = np.exp(-0.5 * ((xg_grid - xg) / seg) ** 2)
        dg = dg / dg.max() * 0.30
        mb_m, mg_m = db > 0.015, dg > 0.015
        ax_c.fill_between(xg_grid[mb_m], yi - db[mb_m], yi + db[mb_m], color=PAL["streamflow"], alpha=0.42, edgecolor=PAL["streamflow"], linewidth=0.65, zorder=3)
        ax_c.fill_between(xg_grid[mg_m], yi - dg[mg_m], yi + dg[mg_m], color=PAL["canopy"], alpha=0.46, edgecolor=PAL["canopy"], linewidth=0.65, zorder=3)
        ax_c.scatter([xb], [yi], s=24, color=PAL["streamflow"], edgecolors="white", linewidths=0.65, zorder=5)
        ax_c.scatter([xg], [yi], s=24, color=PAL["canopy"], edgecolors="white", linewidths=0.65, zorder=5)
        ax_c.text(min(xb, -0.45), yi - 0.36, f"Flow: {xb:+.2f} (ns)", ha="right", va="bottom", fontsize=5.1, color=PAL["streamflow"], fontweight="bold")
        ax_c.text(max(xg, 0.55), yi - 0.36, f"Canopy: {xg:+.2f} ({p_stars(pg)})", ha="left", va="bottom", fontsize=5.1, color="#3E6B54", fontweight="bold")

    ax_c.text(-2.95, -0.88, "← Stationary flow deficit", fontsize=5.0, ha="center", color=PAL["streamflow"], fontweight="bold")
    ax_c.text(+3.05, -0.88, "Greenness overshoot →", fontsize=5.0, ha="center", color="#3E6B54", fontweight="bold")
    ax_c.set_yticks(y_centers)
    ax_c.set_yticklabels([r[3] for r in records_c], fontsize=5.7)
    ax_c.invert_yaxis()
    ax_c.set_ylim(2.85, -1.08)
    ax_c.set_xlim(-5.5, 5.85)
    ax_c.set_xlabel("Epoch-local 6-mo deficit shift (SD·mo / SD)")
    add_panel_label(ax_c, "c", x=-0.27, y=1.08)

    save_publication_figure(fig, FIG_MAIN_DIR / "Fig3_Natural_Greening_Decomposition", dpi=600, logger=logger)


# =============================================================================
# MAIN FIGURE 4 (Panels a-c, 180 x 175 mm):
#   a: Top Row Full-Width (~16.8 cm!) Global 22-Yr Epoch-Local GRACE TWSA Lag-Shift Seamless Map
#   b: Bottom-Left (~9.6 cm) CONUS Long-Record USGS Boreholes 24-Yr dh + 241 Delicate ResOpsUS Dams
#   c: Bottom-Right (~7.8 cm) 241 ResOpsUS Dams Trajectories, dS_res Closure & DOR Inset
# =============================================================================
def plot_fig4(logger) -> None:
    wells_md = pd.read_csv(PHASE6_DIR / "fig4_spatial_conus_wells_multidecadal.csv")
    dams_sp = pd.read_csv(PHASE6_DIR / "fig4_spatial_conus_dams241.csv")
    b5_22 = pd.read_csv(PHASE6_DIR / "fig4_spatial_lev05_22yr_twsa_lag_shift.csv")
    df_dam_tr = pd.read_csv(PHASE2_DIR / "mod4_resopsus_trajectories.csv")
    df_dam_lag = pd.read_csv(PHASE2_DIR / "mod4_resopsus_recovery_lags.csv")
    df_res_cl = pd.read_csv(PHASE6_DIR / "phase6_resopsus_mass_balance_closure.csv")

    gdf5_4 = load_lev_gdf(5, simplify_tol=0.06).merge(
        b5_22[["HYBAS_ID", "d_Delta_T_TWSA_ens_eploc_mo"]],
        on="HYBAS_ID", how="inner",
    )

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.96))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.33, 0.12, 1.16], hspace=0.34)

    # ---- Row 1: Panel a (Full-Width ~16.8 cm Global 22-Yr GRACE TWSA Lag-Shift Seamless Map) ----
    ax_ma = fig.add_subplot(gs[0], projection=ccrs.Robinson())
    style_seamless_map(ax_ma, global_map=True)
    cmap_dlag = cmap_rdbu_rev_hydro()
    norm_dlag = TwoSlopeNorm(vmin=-3.5, vcenter=0.0, vmax=4.5)

    gdf5_4.dropna(subset=["d_Delta_T_TWSA_ens_eploc_mo"]).plot(
        column="d_Delta_T_TWSA_ens_eploc_mo", ax=ax_ma, transform=ccrs.PlateCarree(),
        cmap=cmap_dlag, norm=norm_dlag, edgecolor="face", linewidth=0.03, zorder=3,
    )
    ax_ma.text(
        0.50, 0.035,
        "Natural +0.26 ns  |  DOR ≥ 10%: +6.28**  |  IRE ≥ 5%: +4.77* to +6.37*** mo / SD",
        transform=ax_ma.transAxes, fontsize=5.6, fontweight="bold", color="#7C181B", ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.45},
        zorder=10,
    )
    ax_ma.set_title("Global multi-decadal (2002–2012 to 2013–2024) epoch-local GRACE TWSA recovery lag shift", fontsize=7.3, pad=4.0)
    add_panel_label(ax_ma, "a", x=-0.02, y=1.06)

    gs_cb4a = gs[1].subgridspec(1, 3, width_ratios=[0.16, 0.68, 0.16])
    cax4a = fig.add_subplot(gs_cb4a[0, 1])
    p4a = cax4a.get_position()
    cax4a.set_position([p4a.x0, p4a.y0 + p4a.height * 0.82, p4a.width, 0.0092])
    sm4a = plt.cm.ScalarMappable(cmap=cmap_dlag, norm=norm_dlag)
    sm4a.set_array([])
    cb4a = fig.colorbar(sm4a, cax=cax4a, orientation="horizontal", extend="both")
    cb4a.set_ticks([-3, -1.5, 0, 1.5, 3, 4.5])
    cb4a.ax.tick_params(labelsize=6.0, length=1.8, pad=1.2)
    cb4a.outline.set_linewidth(0.45)
    cb4a.set_label("Multi-decadal epoch-local GRACE TWSA recovery lag shift, $\\Delta(\\Delta T_{\\mathrm{TWSA}})$ (months)", fontsize=6.05, labelpad=1.5)

    # ---- Row 2: Panels b (CONUS Boreholes + 241 Delicate ResOpsUS Dams) & c (ResOpsUS Trajectories & Closure) ----
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.22, 1.00], wspace=0.25)

    gs_b = gs_bot[0, 0].subgridspec(2, 1, height_ratios=[1.0, 0.08], hspace=0.08)
    ax_mb = fig.add_subplot(gs_b[0, 0], projection=ccrs.PlateCarree())
    style_seamless_map(ax_mb, extent=[-124.8, -66.6, 24.4, 49.6], global_map=False, add_states=True, hi_res=True)
    cmap_dh = cmap_rdbu_hydro()
    norm_dh = TwoSlopeNorm(vmin=-2.4, vcenter=0.0, vmax=2.4)

    w_sub = wells_md[wells_md["in_strict_paired_861"] == 1].copy()
    w_ord = w_sub.reindex(w_sub["d_wt_level_24yr_m"].abs().sort_values().index)
    ax_mb.scatter(
        w_ord["lon"], w_ord["lat"], c=w_ord["d_wt_level_24yr_m"], cmap=cmap_dh, norm=norm_dh,
        s=11.5, marker="o", alpha=0.92, edgecolors="white", linewidths=0.22,
        transform=ccrs.PlateCarree(), zorder=9,
    )
    # 241 delicate ResOpsUS dams: 55% smaller triangle area so underlying red/blue boreholes remain unobstructed!
    d_sz = np.clip(6.0 + 0.036 * dams_sp["dor_emp_pct"].to_numpy(dtype=float), 6.5, 15.0)
    ax_mb.scatter(
        dams_sp["LONG"], dams_sp["LAT"], s=d_sz, marker="^", facecolor="#F4C430", edgecolor="#1F242B",
        linewidths=0.35, alpha=0.90, transform=ccrs.PlateCarree(), zorder=10,
    )
    ax_mb.text(
        0.02, 0.03,
        "861 boreholes: −1.11 m/SD** (P=0.0066)\n△ 241 ResOpsUS dams",
        transform=ax_mb.transAxes, fontsize=5.25, fontweight="bold", color="#7C181B", ha="left", va="bottom",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.42},
        zorder=12,
    )
    ax_mb.set_title("CONUS 24-yr borehole Δh (m) & 241 ResOpsUS dams", fontsize=6.65, pad=3.5)
    add_panel_label(ax_mb, "b", x=-0.05, y=1.08)

    cax4b = fig.add_subplot(gs_b[1, 0])
    p4b = cax4b.get_position()
    cax4b.set_position([p4b.x0 + 0.01, p4b.y0 + p4b.height * 0.35, p4b.width - 0.02, 0.0082])
    sm4b = plt.cm.ScalarMappable(cmap=cmap_dh, norm=norm_dh)
    sm4b.set_array([])
    cb4b = fig.colorbar(sm4b, cax=cax4b, orientation="horizontal", extend="both")
    cb4b.set_ticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    cb4b.ax.tick_params(labelsize=5.5, length=1.5, pad=1.0)
    cb4b.outline.set_linewidth(0.42)
    cb4b.set_label("24-yr borehole water-table shift Δh (m; △ ResOpsUS dam)", fontsize=5.6, labelpad=1.2)

    # Panel c: 241 ResOpsUS Dams Trajectories, dS_res Closure & DOR Inset
    ax_c = fig.add_subplot(gs_bot[0, 1])
    despine(ax_c)
    ax_c.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    ax_c.axvline(0.0, color="#9BA3AE", linestyle=":", linewidth=0.65)

    s_in = df_dam_tr[(df_dam_tr["variable"] == "inflow") & (df_dam_tr["tau_mo"] >= -4) & (df_dam_tr["tau_mo"] <= 16)].sort_values("tau_mo")
    s_out = df_dam_tr[(df_dam_tr["variable"] == "outflow") & (df_dam_tr["tau_mo"] >= -4) & (df_dam_tr["tau_mo"] <= 16)].sort_values("tau_mo")
    s_sto = df_dam_tr[(df_dam_tr["variable"] == "storage") & (df_dam_tr["tau_mo"] >= -4) & (df_dam_tr["tau_mo"] <= 16)].sort_values("tau_mo")
    s_gp = df_dam_tr[(df_dam_tr["variable"] == "gpp") & (df_dam_tr["tau_mo"] >= -4) & (df_dam_tr["tau_mo"] <= 16)].sort_values("tau_mo")

    tx_d = s_in["tau_mo"].to_numpy(dtype=float)
    m_imp = (tx_d >= 0) & (tx_d <= 8)
    ax_c.fill_between(tx_d[m_imp], s_out["mean_z_SD"].to_numpy()[m_imp], s_in["mean_z_SD"].to_numpy()[m_imp], color=PAL["hotspot"], alpha=0.24, lw=0, zorder=2)

    for s_df, col_v, ls_v, lw_v, lbl_v in [
        (s_gp, PAL["canopy"], "-", 1.30, "Canopy GPP"),
        (s_in, PAL["quickflow"], "-", 1.40, "Inflow (4.35 mo)"),
        (s_out, PAL["hotspot"], "-", 1.45, "Outflow (5.08 mo)"),
        (s_sto, PAL["twsa"], "--", 1.38, "Storage (5.51 mo)"),
    ]:
        ax_c.plot(s_df["tau_mo"], s_df["mean_z_SD"], color=col_v, linestyle=ls_v, linewidth=lw_v, label=lbl_v, zorder=4)

    ax_inc = ax_c.inset_axes([0.50, 0.11, 0.47, 0.35])
    ax_inc.set_facecolor("white")
    ax_inc.patch.set_alpha(0.95)
    despine(ax_inc)
    sub_dl = df_dam_lag[df_dam_lag["spec"] == "all_00"]
    dor_tiers = [("LowMod_DOR_lt_50pct", "<50%"), ("High_DOR_50_to_150pct", "50–150%"), ("VeryHigh_MultiYr_DOR_ge_150pct", "≥150%")]
    xd = np.arange(3, dtype=float)
    yd = np.asarray([float(sub_dl[sub_dl["stratum"] == k]["diff_Outflow_minus_Inflow_mo"].iloc[0]) for k, _ in dor_tiers])
    ed = np.asarray([float(sub_dl[sub_dl["stratum"] == k]["diff_Outflow_minus_Inflow_se_cl5"].iloc[0]) for k, _ in dor_tiers])
    ax_inc.fill_between(xd, yd - 1.96 * ed, yd + 1.96 * ed, color=PAL["hotspot"], alpha=0.20, lw=0)
    ax_inc.plot(xd, yd, color=PAL["hotspot"], linewidth=1.30, zorder=4)
    ax_inc.scatter(xd, yd, s=20, color=[PAL["neutral"], PAL["ochre"], PAL["hotspot"]], edgecolors="white", linewidths=0.45, zorder=5)
    for xi, yi_v in zip(xd, yd):
        ax_inc.text(xi, yi_v + 0.36, f"+{yi_v:.2f}", ha="center", fontsize=4.8, fontweight="bold", color=PAL["ink"])
    ax_inc.set_xticks(xd)
    ax_inc.set_xticklabels([d[1] for d in dor_tiers], fontsize=4.8)
    ax_inc.tick_params(axis="y", labelsize=4.8, length=1.4)
    ax_inc.set_xlim(-0.35, 2.38)
    ax_inc.set_ylim(-0.25, 3.58)
    ax_inc.set_title("Delay by DOR (mo)", fontsize=4.9, pad=1.5)

    r_cl_all = df_res_cl[df_res_cl["stratum"] == "All_Qualified_Dams"].iloc[0]
    r_cl_mid = df_res_cl[df_res_cl["stratum"] == "DOR_50_150pct"].iloc[0]
    sh_post = float(r_cl_all["agg_storage_share_of_retention_1_6m_pct"])
    sh_mid = float(r_cl_mid["agg_storage_share_of_retention_1_6m_pct"])
    r_mid_v = float(r_cl_mid["pearson_r_vol_event"])
    ax_c.text(
        0.98, 0.97,
        f"15.4% inflow retained***\n$\\Delta S_{{\\mathrm{{res}}}}$ closes {sh_post:.1f}% ({sh_mid:.1f}% mid-DOR, r={r_mid_v:.2f}***)",
        transform=ax_c.transAxes, fontsize=4.65, fontweight="bold", color="#85382E", va="top", ha="right",
        bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": "#E3C5BE", "alpha": 0.94, "lw": 0.40},
    )
    ax_c.set_xlim(-4, 16)
    ax_c.set_ylim(-1.08, 0.64)
    ax_c.set_xlabel("Months from drought termination")
    ax_c.set_ylabel("Dam anomaly (SD)")
    ax_c.set_title("241 ResOpsUS dams impoundment & closure", fontsize=6.65, pad=3.5)
    ax_c.legend(loc="lower left", fontsize=4.7, handlelength=0.95, handletextpad=0.22, labelspacing=0.12, borderpad=0.10, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    add_panel_label(ax_c, "c", x=-0.18, y=1.08)

    save_publication_figure(fig, FIG_MAIN_DIR / "Fig4_Anthropogenic_Impoundment_and_Storage_Delay", dpi=600, logger=logger)


# =============================================================================
# MAIN FIGURE 5 (Panels a-c, 180 x 155 mm):
#   a: Top Row (58% height) Giant Global 4,734-Basin Annualized Storage-Deficit Burden Seamless Map
#      + Flush Latitudinal Pop (4.57B) & Irrig (205.4 Mha) Profile, Highlighting b & c Polygons
#   b: Bottom-Left (~8.6 cm) Brazil Jaguaribe-Barra Nova (Natural Baseflow Drought Archetype)
#   c: Bottom-Right (~8.6 cm) China Haihe Plain (Irrigated & Regulated Aquifer Drought Archetype)
# =============================================================================
def plot_fig5(logger) -> None:
    f5_sp = pd.read_csv(PHASE6_DIR / "fig5_spatial_global_4734_deficit_burden.csv")
    ts = pd.read_csv(PHASE2_DIR / "mod8_iconic_cases_monthly_timeseries.csv")
    cards = pd.read_csv(PHASE2_DIR / "mod8_iconic_cases_summary_cards.csv").set_index("case_id")
    gdf5 = load_lev_gdf(5, simplify_tol=0.06).merge(
        f5_sp[["HYBAS_ID", "ann_deficit_mm_yr", "is_eval_2183"]],
        on="HYBAS_ID", how="left",
    )

    c3 = cards.loc["Case3_SouthAmerica_Jaguaribe_Transition_2013"]
    c4 = cards.loc["Case4_Asia_Haihe_NorthChinaPlain_2019"]

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.18))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 0.13, 1.00], hspace=0.36)

    # ---- Row 1: Panel a (Giant ~14.8 cm Global Seamless Deficit Burden Map + Flush Exposure Profile) ----
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[4.35, 0.92], wspace=0.10)
    ax_ma = fig.add_subplot(gs_top[0, 0], projection=ccrs.Robinson())
    style_seamless_map(ax_ma, global_map=True)

    cmap_b = cmap_ylorrd_hydro()
    norm_b = Normalize(vmin=0.0, vmax=14.0)
    g_ev = gdf5[gdf5["is_eval_2183"] == True]
    g_ev.plot(
        column="ann_deficit_mm_yr", ax=ax_ma, transform=ccrs.PlateCarree(),
        cmap=cmap_b, norm=norm_b, edgecolor="face", linewidth=0.03, zorder=3,
    )

    case_locs = [
        (int(c3["hybas_lev05_id"]), float(c3["centroid_lon"]), float(c3["centroid_lat"]), "b Jaguaribe (Brazil)", (28, -14), "#184A8C"),
        (int(c4["hybas_lev05_id"]), float(c4["centroid_lon"]), float(c4["centroid_lat"]), "c Haihe Plain (China)", (30, 8), "#7C181B"),
    ]
    for hid, clon, clat, clbl, (dx, dy), ccol in case_locs:
        sub_g = gdf5[gdf5["HYBAS_ID"] == hid]
        if not sub_g.empty:
            sub_g.plot(ax=ax_ma, transform=ccrs.PlateCarree(), facecolor="none", edgecolor="white", linewidth=1.45, zorder=9)
            sub_g.plot(ax=ax_ma, transform=ccrs.PlateCarree(), facecolor="none", edgecolor=ccol, linewidth=0.85, zorder=10)
        ax_ma.plot([clon, clon + dx * 0.72], [clat, clat + dy * 0.72], color="#1F242B", linewidth=0.70, transform=ccrs.PlateCarree(), zorder=10)
        ax_ma.text(
            clon + dx, clat + dy, clbl, transform=ccrs.PlateCarree(), fontsize=5.4, fontweight="bold", color=ccol,
            ha="center", va="center", bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": ccol, "alpha": 0.95, "lw": 0.60}, zorder=11,
        )

    ax_ma.set_title("Global annualized canopy-masked storage-deficit burden (407.2–464.9 km³ yr⁻¹)", fontsize=7.2, pad=4.0)
    add_panel_label(ax_ma, "a", x=-0.03, y=1.07)

    ax_lat5 = fig.add_subplot(gs_top[0, 1])
    despine(ax_lat5)
    exp_sub = f5_sp[f5_sp["is_high_risk_exposed"] == True].copy()
    exp_sub["lband"] = np.floor(exp_sub["rep_lat"] / 5.0) * 5.0 + 2.5
    lp5 = exp_sub.groupby("lband", as_index=False).agg(pop_m=("pop_millions", "sum"), irr_mha=("irrig_Mha", "sum"))
    lp5 = lp5[(lp5["lband"] >= -52.5) & (lp5["lband"] <= 67.5)].sort_values("lband")
    yl = lp5["lband"].to_numpy(dtype=float)
    xp = lp5["pop_m"].to_numpy(dtype=float)
    xi = lp5["irr_mha"].to_numpy(dtype=float) * 2.2

    ax_lat5.fill_betweenx(yl, 0.0, xp, color=PAL["hotspot"], alpha=0.45, lw=0)
    ax_lat5.plot(xp, yl, color="#85382E", linewidth=1.25, label="Pop. (4.57B)")
    ax_lat5.plot(xi, yl, color=PAL["twsa"], linewidth=1.20, linestyle="--", label="Irrig. (205 Mha)")
    ax_lat5.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.55)
    ax_lat5.set_ylim(-55, 68)
    ax_lat5.set_xlim(0, max(float(xp.max()) * 1.15, 650.0))
    ax_lat5.set_yticks([-45, -20, 0, 20, 45, 65])
    ax_lat5.set_yticklabels(["45°S", "20°S", "0°", "20°N", "45°N", "65°N"], fontsize=5.8)
    ax_lat5.tick_params(axis="x", labelsize=5.7)
    ax_lat5.set_xlabel("Exposed pop. (M)", fontsize=6.1)
    ax_lat5.set_title("Zonal exposure", fontsize=6.4, pad=3.0)
    ax_lat5.legend(loc="lower right", fontsize=4.85, handlelength=0.95, labelspacing=0.12, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    gs_cb5 = gs[1].subgridspec(1, 3, width_ratios=[0.14, 0.66, 0.20])
    cax5 = fig.add_subplot(gs_cb5[0, 1])
    p5 = cax5.get_position()
    cax5.set_position([p5.x0, p5.y0 + p5.height * 0.84, p5.width, 0.0092])
    sm5 = plt.cm.ScalarMappable(cmap=cmap_b, norm=norm_b)
    sm5.set_array([])
    cb5 = fig.colorbar(sm5, cax=cax5, orientation="horizontal", extend="max")
    cb5.set_ticks([0, 3, 6, 9, 12, 14])
    cb5.ax.tick_params(labelsize=5.9, length=1.8, pad=1.2)
    cb5.outline.set_linewidth(0.45)
    cb5.set_label("Annualized event-triggered storage-deficit burden intensity (mm yr⁻¹ equivalent water depth)", fontsize=6.0, labelpad=1.5)

    # ---- Row 2: Panels b & c (Two Extreme Contrast Basin Profiles Enlarged Side-by-Side) ----
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.26)
    cmap_canopy_bar = LinearSegmentedColormap.from_list(
        "canopy_barcode",
        [(0.0, "#B05A4B"), (0.35, "#D4A373"), (0.50, "#ECEEE9"), (0.72, "#A3BFA8"), (1.0, "#4B7B63")],
        N=256,
    )
    norm_cbar = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)

    cases_cfg = [
        (
            "Case3_SouthAmerica_Jaguaribe_Transition_2013", gs_bot[0, 0], "b",
            "Natural baseflow: Jaguaribe–Barra Nova, Brazil (2012–14)", "z_GPP_lev05_det",
            ("z_Qquick_det", f"Quickflow ({int(c3['T_Qquick_mo'])} mo)", PAL["quickflow"]),
            ("z_Qbase_det", f"Perennial baseflow ({int(c3['T_Qbase_mo'])} mo)", PAL["baseflow"]),
            ("z_JPL_TWSA_det", f"JPL TWSA ({int(c3['T_JPL_TWSA_mo'])} mo)", PAL["twsa"]),
            f"0% DOR, 1% IRE | {int(c3['T_Qbase_mo'])}-mo baseflow ({c3['window_cum_Deficit_Qbase_mm']:.1f} mm) | {c3['hidden_CSR_TWSA_at_Tgreen_km3']:.2f} km³ TWSA",
        ),
        (
            "Case4_Asia_Haihe_NorthChinaPlain_2019", gs_bot[0, 1], "c",
            "Irrigated aquifer: Haihe / North China Plain (2018–21)", "z_GPP_lev05_det",
            ("z_SMSA_GLDAS_det", f"Soil water ({int(c4['T_SMSA_mo'])} mo)", PAL["ochre"]),
            ("z_CSR_TWSA_det", f"CSR TWSA ({int(c4['T_CSR_TWSA_mo'])} mo)", PAL["hotspot"]),
            ("z_GWSA_ENS4_det", "Residual GWSA (≥24 mo)", PAL["twsa"]),
            f"{c4['ire_pct']:.0f}% irrigated (DOR {c4['dor_pct']:.0f}%) | {c4['hidden_CSR_TWSA_at_Tgreen_km3']:.2f} km³ masked TWSA",
        ),
    ]

    for cid, sub_gs, p_let, title_s, g_col, fast_cfg, mid_cfg, deep_cfg, badge_txt in cases_cfg:
        ax = fig.add_subplot(sub_gs)
        despine(ax)
        sub = ts[(ts["case_id"] == cid) & (ts["tau_mo"] >= -6) & (ts["tau_mo"] <= 24)].sort_values("tau_mo")
        for tx_i, zv_i in zip(sub["tau_mo"].to_numpy(dtype=float), sub[g_col].to_numpy(dtype=float)):
            c_tile = cmap_canopy_bar(norm_cbar(np.clip(zv_i if np.isfinite(zv_i) else 0.0, -2.0, 2.0)))
            ax.add_patch(Rectangle((tx_i - 0.5, 2.46), 1.0, 0.36, facecolor=c_tile, edgecolor="white", linewidth=0.28, zorder=6))
        ax.axhline(2.40, color="#C8D0D8", linewidth=0.55, zorder=5)
        ax.add_patch(Rectangle((-6.5, -2.75), 6.5, 5.15, facecolor=PAL["stone"], alpha=0.38, edgecolor="none", zorder=0))
        ax.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65, zorder=1)
        ax.axvline(0.0, color="#7C8590", linestyle=":", linewidth=0.65, zorder=1)

        for col_v, lbl_v, c_v, alpha_f, ls_v in [
            (fast_cfg[0], fast_cfg[1], fast_cfg[2], 0.0, "-."),
            (mid_cfg[0], mid_cfg[1], mid_cfg[2], 0.16, "-"),
            (deep_cfg[0], deep_cfg[1], deep_cfg[2], 0.24, "-"),
        ]:
            val_s = sub.dropna(subset=[col_v])
            tx_v = val_s["tau_mo"].to_numpy(dtype=float)
            yv_v = np.clip(val_s[col_v].to_numpy(dtype=float), -2.35, 1.80)
            if alpha_f > 0:
                ax.fill_between(tx_v, np.minimum(yv_v, 0.0), 0.0, color=c_v, alpha=alpha_f, lw=0, zorder=2)
            ax.plot(tx_v, yv_v, color=c_v, linestyle=ls_v, linewidth=1.35, label=lbl_v, zorder=4)

        ax.set_title(title_s, fontsize=5.85, loc="left", pad=3.5)
        ax.text(23.8, -2.56, badge_txt, fontsize=4.85, ha="right", va="bottom", fontweight="bold", color="#8F3D32", bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#E3C5BE", "alpha": 0.94, "lw": 0.40}, zorder=8)
        ax.set_xlim(-6.5, 24.5)
        ax.set_ylim(-2.75, 2.92)
        ax.set_yticks([-2, -1, 0, 1])
        ax.set_xticks([-6, 0, 6, 12, 18, 24])
        ax.set_xlabel("Months relative to drought termination")
        if p_let == "b":
            ax.set_ylabel("Blue-water anomaly (SD)")
        ax.legend(loc="upper left", bbox_to_anchor=(0.004, 0.865), ncol=3, fontsize=4.55, handlelength=0.90, handletextpad=0.18, columnspacing=0.36, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
        add_panel_label(ax, p_let, x=-0.14, y=1.09)

    save_publication_figure(fig, FIG_MAIN_DIR / "Fig5_Iconic_Droughts_and_Warning_Matrix", dpi=600, logger=logger)


# =============================================================================
# MAIN FIGURE 6 (Panels a-d, 180 x 145 mm):
#   Pure 2x2 Equal-Sized (~8.7 cm each) Global Seamless Polygon Map Matrix (Zero Cluttered Charts!):
#     a: Modern (2000-2024) CMIP6 MME Storage Recovery Lag Bias (mrso - GRACE TWSA, months)
#     b: 2071-2100 SSP2-4.5 Constrained False-Relief Duration Shift dGRBD (months yr^-1, 0-PET SPI-3)
#     c: 2071-2100 SSP5-8.5 Constrained False-Relief Duration Shift dGRBD (months yr^-1, 0-PET SPI-3)
#     d: 2071-2100 SSP5-8.5 Fixed-Historical Baseline Deficit Burden Increment dBurden (mm yr^-1)
#        with subtle stippling dots (zero dark/navy polygon outlines!) over newly entering hotspots
# =============================================================================
def plot_fig6(logger) -> None:
    f6_sp = pd.read_csv(PHASE6_DIR / "fig6_spatial_cmip6_4maps_4734.csv")
    f5_coords = pd.read_csv(PHASE6_DIR / "fig5_spatial_global_4734_deficit_burden.csv", usecols=["HYBAS_ID", "rep_lon", "rep_lat", "pop_millions"])
    f6_sp = f6_sp.merge(f5_coords, on="HYBAS_ID", how="left")
    gdf5 = load_lev_gdf(5, simplify_tol=0.06).merge(
        f6_sp[[
            "HYBAS_ID", "is_eval_2183", "rep_lon", "rep_lat",
            "modern_bias_dt_spei3_mo", "dgrbd_ssp245_late_spi3_histref",
            "dgrbd_ssp585_late_spi3_histref", "delta_burden_fixhist_ssp585_mm_yr",
            "is_gross_pop_entrant_ssp585",
        ]],
        on="HYBAS_ID", how="left",
    )

    fig = plt.figure(figsize=(NW_WIDTH_IN, 5.71))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 0.10, 1.0, 0.10], hspace=0.22, wspace=0.08)

    # Panel a: Modern CMIP6 MME Storage Lag Bias
    ax_ma = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    style_seamless_map(ax_ma, global_map=True)
    cmap_bias = cmap_rdbu_hydro()
    norm_bias = TwoSlopeNorm(vmin=-3.5, vcenter=0.0, vmax=2.0)

    gdf5.dropna(subset=["modern_bias_dt_spei3_mo"]).plot(
        column="modern_bias_dt_spei3_mo", ax=ax_ma, transform=ccrs.PlateCarree(),
        cmap=cmap_bias, norm=norm_bias, edgecolor="face", linewidth=0.03, zorder=3,
    )
    ax_ma.text(
        0.50, 0.04,
        "Nat −1.19 | Snow-free −1.52 | DOR −1.48 | IRE −1.70 mo",
        transform=ax_ma.transAxes, fontsize=4.85, fontweight="bold", color="#7C181B", ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.42},
        zorder=10,
    )
    ax_ma.set_title("Modern CMIP6 storage lag bias (mrso − TWSA)", fontsize=6.8, pad=3.5)
    add_panel_label(ax_ma, "a", x=-0.03, y=1.08)

    # Panel b: 2071-2100 SSP2-4.5 Constrained dGRBD
    cmap_dg = cmap_rdbu_rev_hydro()
    norm_dg = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=2.2)
    ax_mb = fig.add_subplot(gs[0, 1], projection=ccrs.Robinson())
    style_seamless_map(ax_mb, global_map=True)
    gdf5.dropna(subset=["dgrbd_ssp245_late_spi3_histref"]).plot(
        column="dgrbd_ssp245_late_spi3_histref", ax=ax_mb, transform=ccrs.PlateCarree(),
        cmap=cmap_dg, norm=norm_dg, edgecolor="face", linewidth=0.03, zorder=3,
    )
    ax_mb.text(
        0.50, 0.04,
        "Transient burden: 503.0–505.1 km³ yr⁻¹ (+15%)",
        transform=ax_mb.transAxes, fontsize=4.9, fontweight="bold", color="#184A8C", ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#C6D4E4", "alpha": 0.94, "lw": 0.42},
        zorder=10,
    )
    ax_mb.set_title("Constrained ΔGRBD (2071–2100, SSP2-4.5)", fontsize=6.8, pad=3.5)
    add_panel_label(ax_mb, "b", x=-0.03, y=1.08)

    # Row 1 colorbars (left under a, right under b)
    cax6a = fig.add_subplot(gs[1, 0])
    p6a = cax6a.get_position()
    cax6a.set_position([p6a.x0 + 0.02, p6a.y0 + p6a.height * 0.56, p6a.width - 0.04, 0.0092])
    sm6a = plt.cm.ScalarMappable(cmap=cmap_bias, norm=norm_bias)
    sm6a.set_array([])
    cb6a = fig.colorbar(sm6a, cax=cax6a, orientation="horizontal", extend="both")
    cb6a.set_ticks([-3, -2, -1, 0, 1, 2])
    cb6a.ax.tick_params(labelsize=5.6, length=1.6, pad=1.0)
    cb6a.outline.set_linewidth(0.42)
    cb6a.set_label("Modern lag bias, CMIP6 mrso − GRACE TWSA (months)", fontsize=5.7, labelpad=1.2)

    cax6b = fig.add_subplot(gs[1, 1])
    p6b = cax6b.get_position()
    cax6b.set_position([p6b.x0 + 0.02, p6b.y0 + p6b.height * 0.56, p6b.width - 0.04, 0.0092])
    sm6b = plt.cm.ScalarMappable(cmap=cmap_dg, norm=norm_dg)
    sm6b.set_array([])
    cb6b = fig.colorbar(sm6b, cax=cax6b, orientation="horizontal", extend="both")
    cb6b.set_ticks([-1.0, -0.5, 0.0, 0.7, 1.4, 2.2])
    cb6b.ax.tick_params(labelsize=5.6, length=1.6, pad=1.0)
    cb6b.outline.set_linewidth(0.42)
    cb6b.set_label("Constrained false-relief shift ΔGRBD (mo yr⁻¹, b & c)", fontsize=5.7, labelpad=1.2)

    # Panel c: 2071-2100 SSP5-8.5 Constrained dGRBD
    ax_mc = fig.add_subplot(gs[2, 0], projection=ccrs.Robinson())
    style_seamless_map(ax_mc, global_map=True)
    gdf5.dropna(subset=["dgrbd_ssp585_late_spi3_histref"]).plot(
        column="dgrbd_ssp585_late_spi3_histref", ax=ax_mc, transform=ccrs.PlateCarree(),
        cmap=cmap_dg, norm=norm_dg, edgecolor="face", linewidth=0.03, zorder=3,
    )
    ax_mc.text(
        0.50, 0.04,
        "Transient burden: 503.9–527.0 km³ yr⁻¹ (+16%–21%)",
        transform=ax_mc.transAxes, fontsize=4.85, fontweight="bold", color="#7C181B", ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.42},
        zorder=10,
    )
    ax_mc.set_title("Constrained ΔGRBD (2071–2100, SSP5-8.5)", fontsize=6.8, pad=3.5)
    add_panel_label(ax_mc, "c", x=-0.03, y=1.08)

    # Panel d: 2071-2100 SSP5-8.5 Fixed-Historical Baseline Deficit Burden Increment dBurden
    ax_md = fig.add_subplot(gs[2, 1], projection=ccrs.Robinson())
    style_seamless_map(ax_md, global_map=True)
    cmap_db = cmap_rdbu_rev_hydro()
    norm_db = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=14.0)
    g_d_ev = gdf5[gdf5["is_eval_2183"] == True]
    g_d_ev.plot(
        column="delta_burden_fixhist_ssp585_mm_yr", ax=ax_md, transform=ccrs.PlateCarree(),
        cmap=cmap_db, norm=norm_db, edgecolor="face", linewidth=0.03, zorder=3,
    )
    # Subtle fine stippling dots (ZERO dark/navy polygon borders!) over newly entering high-risk population hotspots
    ent_pts = f6_sp[(f6_sp["is_gross_pop_entrant_ssp585"] == 1) & (f6_sp["pop_millions"] >= 0.8)]
    ax_md.scatter(
        ent_pts["rep_lon"], ent_pts["rep_lat"], s=1.6, marker="o",
        facecolor="#1D2733", edgecolor="white", linewidths=0.12, alpha=0.72,
        transform=ccrs.PlateCarree(), zorder=6,
    )
    ax_md.text(
        0.50, 0.04,
        "Net pop.: 4.57B → 5.35–5.43B (+1.48B entrants, stippled)",
        transform=ax_md.transAxes, fontsize=4.8, fontweight="bold", color="#7C181B", ha="center", va="bottom",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.42},
        zorder=10,
    )
    ax_md.set_title("Fixed-baseline ΔBurden (+505.4 km³ yr⁻¹, SSP5-8.5)", fontsize=6.5, pad=3.5)
    add_panel_label(ax_md, "d", x=-0.05, y=1.10)

    # Bottom row colorbars: left repeats/reminds dGRBD scale cleanly OR leave left clean & center dBurden under d
    ax_sp_c = fig.add_subplot(gs[3, 0])
    ax_sp_c.axis("off")
    ax_sp_c.text(
        0.50, 0.50,
        "Zero-PET SPI-3 constrained ensemble (10 ESMs / 9 families; 7-ESM core verified)",
        transform=ax_sp_c.transAxes, fontsize=5.35, color="#4A525D", ha="center", va="center", style="italic",
    )

    cax6d = fig.add_subplot(gs[3, 1])
    p6d = cax6d.get_position()
    cax6d.set_position([p6d.x0 + 0.02, p6d.y0 + p6d.height * 0.56, p6d.width - 0.04, 0.0092])
    sm6d = plt.cm.ScalarMappable(cmap=cmap_db, norm=norm_db)
    sm6d.set_array([])
    cb6d = fig.colorbar(sm6d, cax=cax6d, orientation="horizontal", extend="both")
    cb6d.set_ticks([-3, 0, 3, 6, 10, 14])
    cb6d.ax.tick_params(labelsize=5.6, length=1.6, pad=1.0)
    cb6d.outline.set_linewidth(0.42)
    cb6d.set_label("2071–2100 fixed-historical (1985–2014) ΔBurden (mm yr⁻¹, d)", fontsize=5.7, labelpad=1.2)

    save_publication_figure(fig, FIG_MAIN_DIR / "Fig6_CMIP6_Premature_Recovery_and_Projections", dpi=600, logger=logger)


def main() -> None:
    t0 = time.time()
    logger = setup_logger("plot_6_main", "prod_03_plot_6_main_figures.log")
    configure_nature_water_rc()
    logger.info("=== Phase 6.3 Flagship De-Crowding & Luminous Seamless Map Overhaul: Rendering Figs 1-6 ===")
    plot_fig1(logger)
    plot_fig2(logger)
    plot_fig3(logger)
    plot_fig4(logger)
    plot_fig5(logger)
    plot_fig6(logger)
    logger.info("=== Completed all 6 Main Figures in %.1f s ===", time.time() - t0)


if __name__ == "__main__":
    main()
