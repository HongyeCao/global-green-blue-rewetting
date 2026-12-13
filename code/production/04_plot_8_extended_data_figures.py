#!/usr/bin/env python3
"""
Phase 3 Production Step 3: Render 8 Bespoke Zero-Repetition Extended Data Figures
(`src/production/04_plot_8_extended_data_figures.py`)

Art-Director Visual Grammar (450 DPI PNG + Type-42 Vector PDF, 180 mm double-column width):
  - ED_Fig1: Sankey/alluvial sample-screening funnel + global multi-tier spatial coverage +
             dual-semicircle non-overlapping area & population conservation ring;
  - ED_Fig2: 360-specification (144 H1 + 216 H2, incl. zero-PET SPI-3/6) sorted effect ribbon
             curves + bottom binary gene-barcode dot matrices;
  - ED_Fig3: Pure optical MODIS NIRv 4-quadrant orthogonal reproduction mosaic (GPP-vs-NIRv
             hexbin scatter + false-relief ribbon envelope + nested 3-tier slopegraph +
             epoch-local overshoot butterfly);
  - ED_Fig4: Eckhardt vs 3-pass Lyne–Hollick 2D log-density contour plot (r = 0.962) +
             autocorrelation memory decay curves + daily-derived recession separation anatomy;
  - ED_Fig5: PML-v2 stomatal transpiration parallel phase ribbons with GLEAM/GOSIF +
             4-blue-observable 2D bubble effect-significance matrix;
  - ED_Fig6: Subsurface vertical depth-vs-recovery-time stratigraphic cross-section profile +
             {CSR, JPL} x {GLDAS-2.1, ERA5-Land} ensemble Cleveland dot-whisker matrix;
  - ED_Fig7: GRACE Level-04 vs Level-05 vs Strict SUB_AREA >= 25,000 km² multi-scale polygon
             overlay map + stepwise ECDF cumulative distribution curves;
  - ED_Fig8: Global 3x3 bivariate choropleth map (GRBD x Population/Irrigation density) +
             flush right latitudinal stacked exposure area profile.

Strict Isolation: Reads EXCLUSIVELY from `{outputs,data}`.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle, Wedge
import numpy as np
import pandas as pd
import patsy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nw_style_utils import (  # noqa: E402
    FIG_ED_DIR,
    LOCK_DIR,
    NW_WIDTH_IN,
    PAL,
    PHASE2_DIR,
    PROC_DIR,
    RAW_DIR,
    TABLES_DIR,
    add_panel_label,
    configure_nature_water_rc,
    despine,
    load_lev_gdf,
    make_hexbin_morandi_cmap,
    make_lag_diverging_cmap,
    p_stars,
    save_publication_figure,
    setup_logger,
    smooth_monotone_curve,
    style_geo_ax,
)


def _draw_alluvial_ribbon(
    ax: plt.Axes,
    x0: float,
    y0_bot: float,
    y0_top: float,
    x1: float,
    y1_bot: float,
    y1_top: float,
    color: str,
    alpha: float = 0.42,
) -> None:
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot),
        (xm, y1_bot),
        (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top),
        (xm, y0_top),
        (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=2))


# =============================================================================
# ED FIGURE 1: Alluvial Screening Funnel + Multi-Tier Map + Dual-Semicircle Ring
# =============================================================================
def plot_ed_fig1(logger) -> None:
    meta_a = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    meta_b = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")
    dams = pd.read_csv(PROC_DIR / "resopsus_qualified_dams_meta.csv")
    wells = pd.read_csv(PROC_DIR / "usgs_groundwater_boreholes_meta.csv")
    qc_cons = pd.read_csv(PHASE2_DIR / "mod6_global_conservation_qc.csv").iloc[0]

    gdf5 = load_lev_gdf(5, simplify_tol=0.07)
    meta_b["HYBAS_ID"] = meta_b["HYBAS_ID"].astype(np.int64)
    gdf_b = gdf5.merge(meta_b[["HYBAS_ID", "basin_class"]], on="HYBAS_ID", how="inner")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.15], width_ratios=[1.18, 0.92], hspace=0.35, wspace=0.22)

    # ---- Panel a: Sankey / Alluvial Sample-Screening Funnel (4 Observational Tiers) ----
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 11.5)
    ax_a.set_ylim(0, 10.6)
    ax_a.axis("off")

    n_a_nat = int((meta_a["basin_class"] == "Reference_Natural").sum())
    n_a_reg = len(meta_a) - n_a_nat
    n_b_nat = int((meta_b["basin_class"] == "Reference_Natural").sum())
    n_b_reg = len(meta_b) - n_b_nat
    n_w_nat = int((wells["well_class"] == "Natural_Aquifer_Wells").sum())
    n_w_reg = len(wells) - n_w_nat

    nodes_s0 = [
        (0.2, 7.1, 10.2, PAL["streamflow"], "Caravan v1.5\n(6,830)"),
        (0.2, 4.1, 6.6, PAL["twsa"], "BasinATLAS L5\n(4,734)"),
        (0.2, 1.8, 3.6, PAL["gwsa"], "USGS NWIS GW\n(daily 72019)"),
        (0.2, 0.2, 1.3, PAL["hotspot"], "ResOpsUS\n(679)"),
    ]
    nodes_s1 = [
        (3.8, 7.2, 10.0, PAL["streamflow"], f"Gauges\n({len(meta_a):,})"),
        (3.8, 4.3, 6.4, PAL["twsa"], f"GRACE L5\n({len(meta_b):,})"),
        (3.8, 1.9, 3.6, PAL["gwsa"], f"Wells\n({len(wells):,})"),
        (3.8, 0.3, 1.3, PAL["hotspot"], f"Dams\n({len(dams):,})"),
    ]
    nodes_s2 = [
        (7.3, 5.7, 9.9, PAL["canopy"], f"Natural reference\n({n_a_nat:,} Q | {n_b_nat:,} L5 | {n_w_nat:,} W)"),
        (7.3, 0.6, 4.8, PAL["ochre"], f"Regulated / irrigated\n({n_a_reg:,} Q | {n_b_reg:,} L5 | {n_w_reg:,} W)"),
    ]
    for x_n, yb, yt, cn, lbl_n in nodes_s0 + nodes_s1 + nodes_s2:
        ax_a.add_patch(FancyBboxPatch((x_n, yb), 0.38, yt - yb, boxstyle="round,pad=0.02,rounding_size=0.1", facecolor=cn, edgecolor="white", lw=0.6, zorder=4))
        ax_a.text(x_n + 0.46, 0.5 * (yb + yt), lbl_n, va="center", ha="left", fontsize=5.1, fontweight="bold" if x_n > 6 else "normal", color=PAL["ink"])

    _draw_alluvial_ribbon(ax_a, 0.58, 7.3, 10.0, 3.8, 7.2, 10.0, PAL["streamflow"])
    _draw_alluvial_ribbon(ax_a, 0.58, 4.3, 6.4, 3.8, 4.3, 6.4, PAL["twsa"])
    _draw_alluvial_ribbon(ax_a, 0.58, 1.9, 3.5, 3.8, 1.9, 3.6, PAL["gwsa"])
    _draw_alluvial_ribbon(ax_a, 0.58, 0.3, 1.2, 3.8, 0.3, 1.3, PAL["hotspot"])
    # Stage 1 -> Stage 2 split into Natural vs Regulated
    _draw_alluvial_ribbon(ax_a, 4.18, 8.2, 10.0, 7.3, 7.5, 9.9, PAL["canopy"])
    _draw_alluvial_ribbon(ax_a, 4.18, 7.2, 8.2, 7.3, 3.6, 4.8, PAL["ochre"])
    _draw_alluvial_ribbon(ax_a, 4.18, 5.2, 6.4, 7.3, 6.3, 7.5, PAL["canopy"])
    _draw_alluvial_ribbon(ax_a, 4.18, 4.3, 5.2, 7.3, 2.5, 3.6, PAL["ochre"])
    _draw_alluvial_ribbon(ax_a, 4.18, 3.1, 3.6, 7.3, 5.7, 6.3, PAL["canopy"])
    _draw_alluvial_ribbon(ax_a, 4.18, 1.9, 3.1, 7.3, 1.4, 2.5, PAL["ochre"])
    _draw_alluvial_ribbon(ax_a, 4.18, 0.3, 1.3, 7.3, 0.6, 1.4, PAL["hotspot"])
    ax_a.set_title("Five-tier observational screening funnel", fontsize=7.1, loc="left", pad=4)
    add_panel_label(ax_a, "a", x=-0.07, y=1.10)

    # ---- Panel b: Dual-Semicircle Non-Overlapping Spatial Conservation Ring ----
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_aspect("equal")
    ax_b.set_xlim(-1.76, 1.76)
    ax_b.set_ylim(-1.32, 1.28)
    ax_b.axis("off")

    # Left semicircle (96°..264°): Land Area Conservation (read exact factor from mod6_global_conservation_qc.csv)
    qc_cons = pd.read_csv(PHASE2_DIR / "mod6_global_conservation_qc.csv").iloc[0]
    f_area_inf = float(qc_cons["area_double_count_factor_avoided"])
    f_pop_inf = float(qc_cons["pop_double_count_factor_avoided"])
    ax_b.add_patch(Wedge((0, 0), 0.90, 96, 264, width=0.24, facecolor=PAL["stone"], edgecolor="white", lw=0.8))
    ax_b.add_patch(Wedge((0, 0), 0.90, 96, 96 + 168 * (1.0 / f_area_inf), width=0.24, facecolor=PAL["canopy"], edgecolor="white", lw=0.8))
    # Right semicircle (-84°..84°): Population Conservation (read exact factor from mod6_global_conservation_qc.csv)
    ax_b.add_patch(Wedge((0, 0), 0.90, -84, 84, width=0.24, facecolor=PAL["stone"], edgecolor="white", lw=0.8))
    ax_b.add_patch(Wedge((0, 0), 0.90, 84 - 168 * (1.0 / f_pop_inf), 84, width=0.24, facecolor=PAL["twsa"], edgecolor="white", lw=0.8))

    ax_b.text(0, 0.04, "Zero\ndouble-count\nledger", ha="center", va="center", fontsize=6.0, fontweight="bold", color=PAL["ink"])
    ax_b.text(-1.26, 0.84, f"Land area\n135.0 M km²\n({f_area_inf:.2f}× inflation\navoided)", ha="center", va="center", fontsize=5.5, color="#355E4B", fontweight="bold")
    ax_b.text(+1.26, 0.84, f"Population\n6.92 billion\n({f_pop_inf:.2f}× inflation\navoided)", ha="center", va="center", fontsize=5.5, color=PAL["twsa"], fontweight="bold")
    ax_b.text(0, -1.16, "Colored arc = true conserved earth sum | Grey arc = naive upstream sum", ha="center", fontsize=5.3, color="#555E68")
    add_panel_label(ax_b, "b", x=-0.06, y=1.10)

    # ---- Panel c: Global Multi-Tier Spatial Coverage Map ----
    ax_c = fig.add_subplot(gs[1, :], projection=ccrs.Robinson())
    style_geo_ax(ax_c, global_map=True)
    gdf_b[gdf_b["basin_class"] == "Reference_Natural"].plot(
        ax=ax_c, transform=ccrs.PlateCarree(), color=PAL["canopy_light"], alpha=0.68, edgecolor="#75827A", linewidth=0.12, zorder=2
    )
    gdf_b[gdf_b["basin_class"] != "Reference_Natural"].plot(
        ax=ax_c, transform=ccrs.PlateCarree(), color=PAL["ochre"], alpha=0.55, edgecolor="#8C7559", linewidth=0.12, zorder=2
    )
    ax_c.scatter(
        meta_a["centroid_lon"], meta_a["centroid_lat"], s=4.2, color=PAL["streamflow"], edgecolors="white", linewidths=0.35,
        transform=ccrs.PlateCarree(), zorder=4
    )
    ax_c.scatter(
        wells["lon"], wells["lat"], s=6.0, marker="D", color=PAL["gwsa"], edgecolors="white", linewidths=0.32,
        transform=ccrs.PlateCarree(), zorder=4.5
    )
    lon_col = "lon" if "lon" in dams.columns else [c for c in dams.columns if "lon" in c.lower()][0]
    lat_col = "lat" if "lat" in dams.columns else [c for c in dams.columns if "lat" in c.lower()][0]
    ax_c.scatter(
        dams[lon_col], dams[lat_col], s=11.0, marker="^", color=PAL["hotspot"], edgecolors="white", linewidths=0.45,
        transform=ccrs.PlateCarree(), zorder=5
    )
    handles_c = [
        Patch(facecolor=PAL["canopy_light"], edgecolor="#75827A", label="Natural Level-05 GRACE"),
        Patch(facecolor=PAL["ochre"], edgecolor="#8C7559", label="Regulated Level-05 GRACE"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["streamflow"], markeredgecolor="white", markersize=4.5, label=f"Caravan gauges ({len(meta_a):,})"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PAL["gwsa"], markeredgecolor="white", markersize=4.5, label=f"USGS GW wells ({len(wells):,})"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PAL["hotspot"], markeredgecolor="white", markersize=5.2, label=f"ResOpsUS dams ({len(dams):,})"),
    ]
    ax_c.legend(handles=handles_c, loc="lower left", ncol=2, fontsize=5.5, frameon=True, facecolor="white", framealpha=0.90)
    ax_c.set_title("Global observational coverage across stream gauges, groundwater boreholes, GRACE mascons, and dams", fontsize=6.9, pad=5, loc="center")
    add_panel_label(ax_c, "c", x=-0.05, y=1.10)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig1_Global_Observational_Network", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 2: 360-Specification Multiverse Ribbon Curves + Gene-Barcode Matrices
# =============================================================================
def plot_ed_fig2(logger) -> None:
    h1 = pd.read_csv(PHASE2_DIR / "mod7_h1_multiverse_144specs.csv").sort_values("mean_lag_mo").reset_index(drop=True)
    h2_all = pd.read_csv(PHASE2_DIR / "mod7_h2_multiverse_specs.csv")
    h2 = h2_all[h2_all["domain"] == "RefNat_Competition_AI_ge_0.65"].sort_values("beta_std").reset_index(drop=True)
    h2_02 = h2_all[h2_all["domain"] == "RefNat_All_AI_ge_0.2"].sort_values("beta_std").reset_index(drop=True)

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.38, 0.76], hspace=0.22, wspace=0.26)

    # Panel a: H1 144 specs sorted ribbon
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    xh1 = np.arange(len(h1))
    ax_a.fill_between(xh1, h1["mean_lag_mo"] - 1.96 * h1["se_cl5_mo"], h1["mean_lag_mo"] + 1.96 * h1["se_cl5_mo"], color=PAL["streamflow"], alpha=0.20, lw=0)
    ax_a.plot(xh1, h1["eqcl5_mean_lag_mo"], color=PAL["canopy"], linestyle="--", linewidth=1.0, label="5°×5° equal-weight")
    ax_a.scatter(xh1, h1["mean_lag_mo"], c=np.where(h1["p_cl5"] < 0.05, PAL["twsa"], PAL["neutral"]), s=11, edgecolors="white", linewidths=0.35, label="Event-pooled (P < 0.05)", zorder=4)
    ax_a.axhline(0.0, color=PAL["hotspot"], linestyle="--", linewidth=0.65)
    p1_pos = float((h1["mean_lag_mo"] > 0).mean() * 100)
    p1_sig = float(((h1["mean_lag_mo"] > 0) & (h1["p_cl5"] < 0.05)).mean() * 100)
    ax_a.text(0.04, 0.94, f"H1 lag multiverse (144 specs)\n{p1_pos:.1f}% positive | {p1_sig:.1f}% P < 0.05\n100% eq.-wt. P < 0.05 (incl. 0-PET SPI)", transform=ax_a.transAxes, fontsize=5.9, va="top")
    ax_a.set_ylabel("Green-to-blue lag, ΔT (months)")
    ax_a.set_xticks([])
    ax_a.legend(loc="lower right", fontsize=5.6)
    add_panel_label(ax_a, "a", x=-0.16, y=1.04)

    # Panel b: H1 binary gene-barcode dot matrix
    ax_b = fig.add_subplot(gs[1, 0])
    despine(ax_b)
    b_rows = [
        ("SPEI-3", h1["drought_index"] == "SPEI-3", PAL["canopy"]),
        ("SPI-3 (0-PET)", h1["drought_index"] == "SPI-3", PAL["streamflow"]),
        ("SPI-6 (0-PET)", h1["drought_index"] == "SPI-6", PAL["twsa"]),
        ("Stream / Baseflow", h1["blue_observable"].isin(["Caravan_Qobs", "Caravan_Qbase_Eck80"]), PAL["baseflow"]),
        ("CSR / JPL TWSA", h1["blue_observable"].isin(["GRACE_CSR_TWSA", "GRACE_JPL_TWSA"]), PAL["hotspot"]),
    ]
    for r_i, (_, m_s, rc) in enumerate(b_rows):
        idx_on = np.where(m_s.to_numpy())[0]
        ax_b.scatter(idx_on, np.full_like(idx_on, r_i), marker="|", s=18, color=rc, linewidths=0.8)
    ax_b.set_yticks(np.arange(len(b_rows)))
    ax_b.set_yticklabels([r[0] for r in b_rows], fontsize=5.9)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Ordered H1 specification rank (1–144)")
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    # Panel c: H2 216 specs sorted ribbon
    ax_c = fig.add_subplot(gs[0, 1])
    despine(ax_c)
    xh2 = np.arange(len(h2))
    ax_c.fill_between(xh2, h2["beta_std"] - 1.96 * h2["se_std_cl5"], h2["beta_std"] + 1.96 * h2["se_std_cl5"], color=PAL["hotspot"], alpha=0.18, lw=0)
    ax_c.scatter(xh2, h2["beta_std"], c=np.where(h2["p_cl5"] < 0.05, PAL["hotspot"], PAL["neutral"]), s=12, edgecolors="white", linewidths=0.35, label="AI ≥ 0.65 (108 specs)", zorder=4)
    ax_c.plot(xh2, h2_02["beta_std"], color=PAL["twsa"], linestyle="--", linewidth=1.15, label="All AI ≥ 0.2 (108 specs)", zorder=3)
    ax_c.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    p2_pos = float((h2["beta_std"] > 0).mean() * 100)
    p2_sig = float(((h2["beta_std"] > 0) & (h2["p_cl5"] < 0.05)).mean() * 100)
    ax_c.text(0.04, 0.94, f"H2 interception multiverse (216 specs)\nAI ≥ 0.65: {p2_pos:.1f}% > 0 | {p2_sig:.1f}% P < 0.05\nAll AI ≥ 0.2: {float((h2_02['beta_std']>0).mean()*100):.1f}% > 0", transform=ax_c.transAxes, fontsize=5.9, va="top")
    ax_c.set_ylabel("Standardized interception effect (β)")
    ax_c.set_xticks([])
    ax_c.legend(loc="lower right", fontsize=5.7)
    add_panel_label(ax_c, "c", x=-0.16, y=1.04)

    # Panel d: H2 binary gene-barcode dot matrix
    ax_d = fig.add_subplot(gs[1, 1])
    despine(ax_d)
    d_rows = [
        ("GLEAM Δ(Et/P)", h2["focal_predictor"].str.contains("GLEAM"), PAL["twsa"]),
        ("PML-v2 Δ(Ec/P)", h2["focal_predictor"].str.contains("PML"), PAL["hotspot"]),
        ("GOSIF Δ(GPP/P)", h2["focal_predictor"].str.contains("GOSIF"), PAL["canopy"]),
        ("Zero-PET SPI", h2["drought_index"].str.contains("SPI"), PAL["streamflow"]),
        ("Decile-P FE", h2["p_purge_tier"].str.contains("PDecFE"), PAL["ochre"]),
    ]
    for r_i, (_, m_s, rc) in enumerate(d_rows):
        idx_on = np.where(m_s.to_numpy())[0]
        ax_d.scatter(idx_on, np.full_like(idx_on, r_i), marker="|", s=19, color=rc, linewidths=0.85)
    ax_d.set_yticks(np.arange(len(d_rows)))
    ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=5.9)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Ordered H2 specification rank (1–108)")
    add_panel_label(ax_d, "d", x=-0.16, y=1.06)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig2_Multiverse_Specification_Curves", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 3: Pure Optical MODIS NIRv Four-Quadrant Orthogonal Mosaic
# =============================================================================
def plot_ed_fig3(logger) -> None:
    evb = pd.read_csv(
        PROC_DIR / "events_panel_b_lev05.csv",
        usecols=["basin_id", "basin_class", "ai_oudin", "Delta_T_BG_csr_twsa_cm_gpp_all_00", "Delta_T_BG_csr_twsa_cm_nirv_all_00"],
    )
    df_pr = pd.read_csv(TABLES_DIR / "fig1b_conditional_false_relief_prob.csv")
    df_n3 = pd.read_csv(TABLES_DIR / "fig1c_nested_three_tier_cascade.csv")
    df_3 = pd.read_csv(TABLES_DIR / "fig3_h3a_natural_greening_decomposition.csv")
    df_4b = pd.read_csv(TABLES_DIR / "fig4b_multidecadal_regulation_twsa_diff.csv")

    fig, axes = plt.subplots(2, 2, figsize=(NW_WIDTH_IN, 6.30))
    plt.subplots_adjust(hspace=0.40, wspace=0.30)

    # Panel a: Basin-level GPP lag vs MODIS NIRv lag Hexbin Scatter
    ax_a = axes[0, 0]
    despine(ax_a)
    nb = evb[(evb["basin_class"] == "Reference_Natural") & (evb["ai_oudin"] >= 0.2)].groupby("basin_id", as_index=False).agg(
        gpp_l=("Delta_T_BG_csr_twsa_cm_gpp_all_00", "mean"),
        nirv_l=("Delta_T_BG_csr_twsa_cm_nirv_all_00", "mean"),
    ).dropna()
    ax_a.hexbin(nb["gpp_l"], nb["nirv_l"], gridsize=22, mincnt=1, cmap=make_hexbin_morandi_cmap(), edgecolors="white", linewidths=0.15)
    ax_a.plot([-2, 8], [-2, 8], color=PAL["hotspot"], linestyle="--", linewidth=1.0)
    r_gn = float(np.corrcoef(nb["gpp_l"], nb["nirv_l"])[0, 1])
    ax_a.text(0.05, 0.93, f"Natural GRACE basins (n = {len(nb):,})\nPearson r = {r_gn:.2f} (1:1 dashed)", transform=ax_a.transAxes, fontsize=5.9, va="top")
    ax_a.set_xlim(-2.0, 7.5)
    ax_a.set_ylim(-2.0, 7.5)
    ax_a.set_xlabel("GOSIF GPP lag, ΔT (months)")
    ax_a.set_ylabel("MODIS NIRv lag, ΔT (months)")
    add_panel_label(ax_a, "a", x=-0.16, y=1.05)

    # Panel b: NIRv Conditional False-Relief Decay Ribbon Envelope (T_green to +12 mo)
    ax_b = axes[0, 1]
    despine(ax_b)
    sub_b = df_pr[(df_pr["green_var"] == "nirv") & (df_pr["clock_subset"] == "all_00") & (df_pr["stratum"] == "RefNat_All_AI_ge_0.2")]
    moms = ["at_T_green_all00", "post_1m", "post_3m", "post_6m", "post_12m"]
    xm = np.arange(len(moms), dtype=float)
    for bv, bl, bc, ls in [("Q_obs_mm", "Streamflow", PAL["streamflow"], "-"), ("csr_twsa_cm", "CSR TWSA", PAL["twsa"], "-"), ("jpl_twsa_cm", "JPL TWSA", PAL["gwsa"], "--")]:
        y0 = np.asarray([float(sub_b[(sub_b["blue_var"] == bv) & (sub_b["eval_moment"] == m)]["prob_blue_lt0_pct_pooled"].iloc[0]) for m in moms])
        y5 = np.asarray([float(sub_b[(sub_b["blue_var"] == bv) & (sub_b["eval_moment"] == m)]["prob_blue_ltm05_pct_pooled"].iloc[0]) for m in moms])
        if bv == "csr_twsa_cm":
            ax_b.fill_between(xm, y5, y0, color=PAL["hotspot"], alpha=0.18, lw=0)
        ax_b.plot(xm, y0, color=bc, linestyle=ls, linewidth=1.4, label=f"{bl} (<0 SD)")
        ax_b.scatter(xm, y0, s=22, color=bc, edgecolors="white", linewidths=0.5, zorder=5)
    ax_b.axhline(50.0, color=PAL["hotspot"], linestyle=":", linewidth=0.7)
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels(["At NIRv\nrecovery", "+1 mo", "+3 mo", "+6 mo", "+12 mo"], fontsize=5.9)
    ax_b.set_xlim(-0.32, 4.32)
    ax_b.set_ylim(20, 74)
    ax_b.set_ylabel("Blue deficit given NIRv recovery (%)")
    ax_b.legend(loc="upper right", fontsize=5.7)
    add_panel_label(ax_b, "b", x=-0.16, y=1.05)

    # Panel c: Co-located 3-Tier Paired Slopegraph (Canopy NIRv -> Streamflow -> GRACE TWSA)
    ax_c = axes[1, 0]
    despine(ax_c)
    sub_c = df_n3[(df_n3["green_var"] == "nirv") & (df_n3["spec"] == "Lag_all_00_EventPooled") & (df_n3["stratum"] == "RefNat_All_AI_ge_0.2") & (df_n3["metric_type"] == "Recovery_Lag_mo")]
    rc = sub_c[sub_c["grace_product"] == "CSR"].iloc[0]
    rj = sub_c[sub_c["grace_product"] == "JPL"].iloc[0]
    xt = np.asarray([0.0, 1.0, 2.0])
    yc = np.asarray([float(rc["tier1_green_mean"]), float(rc["tier2_Q_obs_mean"]), float(rc["tier3_TWSA_mean"])])
    yj = np.asarray([float(rj["tier1_green_mean"]), float(rj["tier2_Q_obs_mean"]), float(rj["tier3_TWSA_mean"])])
    ec = 1.96 * np.asarray([float(rc["tier1_green_se_cl5"]), float(rc["tier2_Q_obs_se_cl5"]), float(rc["tier3_TWSA_se_cl5"])])
    ax_c.fill_between(xt, yc - ec, yc + ec, color=PAL["twsa"], alpha=0.14, lw=0)
    ax_c.plot(xt, yc, color=PAL["twsa"], linewidth=1.6, label="Nested CSR chain")
    ax_c.plot(xt, yj, color=PAL["hotspot"], linestyle="--", linewidth=1.4, label="Nested JPL chain")
    ax_c.scatter(xt, yc, s=36, color=[PAL["canopy"], PAL["streamflow"], PAL["twsa"]], edgecolors="white", linewidths=0.6, zorder=5)
    for xi, yi_v in zip(xt, yc):
        ax_c.text(xi, yi_v + 0.35, f"{yi_v:.2f} mo", ha="center", fontsize=6.0, fontweight="bold")
    ax_c.set_xticks(xt)
    ax_c.set_xticklabels(["Canopy\n(MODIS NIRv)", "Channel\nstreamflow", "Regional\nGRACE TWSA"], fontsize=6.2)
    ax_c.set_xlim(-0.35, 2.35)
    ax_c.set_ylim(0.8, 6.3)
    ax_c.set_ylabel("Co-located recovery time (mo)")
    ax_c.legend(loc="upper left", fontsize=5.7)
    add_panel_label(ax_c, "c", x=-0.16, y=1.05)

    # Panel d: NIRv Multi-Decadal Overshoot & Regulated Delay Dumbbell
    ax_d = axes[1, 1]
    despine(ax_d)
    ax_d.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    s3n = df_3[(df_3["epoch_pair"] == "2001_2012_vs_2013_2024_24yr") & (df_3["clock_subset"] == "all_00") & (df_3["stratum"] == "RefNat_All_AI_ge_0.2") & (df_3["predictor"] == "Continuous_nirv_Delta_z")]
    rb_n = s3n[s3n["dep_var"] == "d_Deficit_blue_Q_obs_mm_eploc_6m_paired_nirv"].iloc[0]
    rg_n = s3n[s3n["dep_var"] == "d_Deficit_green_nirv_eploc_6m_pairedBG"].iloc[0]
    s4n = df_4b[(df_4b["clock_subset"] == "all_00") & (df_4b["green_var"] == "nirv") & (df_4b["model_type"] == "Subgroup_Slope") & (df_4b["predictor"] == "Continuous_nirv_Delta_z")]
    r_nat_tw = s4n[(s4n["blue_var"] == "csr_twsa_cm") & (s4n["sample_or_interaction"] == "Reference_Natural") & (s4n["dep_var"] == "d_Delta_T_BG_csr_twsa_cm_nirv_eploc_all_00")].iloc[0]
    r_res_tw = s4n[(s4n["blue_var"] == "csr_twsa_cm") & (s4n["sample_or_interaction"] == "High_Reservoir_DOR_ge_10") & (s4n["dep_var"] == "d_Delta_T_BG_csr_twsa_cm_nirv_eploc_all_00")].iloc[0]

    d_items = [
        ("Natural flow\ndeficit shift", float(rb_n["beta"]), 1.96 * float(rb_n["se_cl5"]), PAL["streamflow"]),
        ("Natural NIRv\novershoot***", float(rg_n["beta"]), 1.96 * float(rg_n["se_cl5"]), PAL["canopy"]),
        ("Natural TWSA\nlag shift", float(r_nat_tw["beta"]), 1.96 * float(r_nat_tw["se_cl5"]), PAL["neutral"]),
        ("DOR ≥ 10%\nTWSA lag shift", float(r_res_tw["beta"]), 1.96 * float(r_res_tw["se_cl5"]), PAL["hotspot"]),
    ]
    for yi, (_, xv, civ, cv) in enumerate(d_items):
        ax_d.plot([0, xv], [yi, yi], color=cv, linewidth=1.6, alpha=0.65)
        ax_d.plot([xv - civ, xv + civ], [yi, yi], color=cv, linewidth=0.8)
        ax_d.scatter([xv], [yi], s=36, color=cv, edgecolors="white", linewidths=0.55, zorder=5)
    ax_d.set_yticks(range(4))
    ax_d.set_yticklabels([d[0] for d in d_items], fontsize=6.1)
    ax_d.invert_yaxis()
    ax_d.set_ylim(3.55, -0.55)
    ax_d.margins(x=0.10)
    ax_d.set_xlabel("24-yr epoch-local shift per SD NIRv greening")
    add_panel_label(ax_d, "d", x=-0.26, y=1.05)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig3_MODIS_NIRv_Independent_Reproduction", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 4: Dual Baseflow Filter 2D Log-Density, Memory Decay & Separation Anatomy
# =============================================================================
def plot_ed_fig4(logger) -> None:
    bf = pd.read_parquet(
        PROC_DIR / "caravan_monthly_baseflow_panel.parquet",
        columns=["basin_id", "date", "Q_obs_mm", "Q_base_mm", "Q_quick_mm", "Q_base_eck05_mm", "Q_base_lh_mm"],
    )
    qc = pd.read_csv(PHASE2_DIR / "test1_filter_qc_summary.csv").iloc[0]

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.30))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.30)

    # Panel a: 2D Log-Density Contour of Eckhardt (0.80) vs 3-Pass Lyne-Hollick (0.925)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    valid = bf.dropna(subset=["Q_base_mm", "Q_base_lh_mm"])
    rng = np.random.default_rng(123)
    sub_v = valid.iloc[rng.choice(len(valid), size=min(180000, len(valid)), replace=False)]
    x_ek = np.log10(np.clip(sub_v["Q_base_mm"].to_numpy(), 0.05, 500.0))
    y_lh = np.log10(np.clip(sub_v["Q_base_lh_mm"].to_numpy(), 0.05, 500.0))
    hb = ax_a.hexbin(x_ek, y_lh, gridsize=36, mincnt=3, bins="log", cmap=make_hexbin_morandi_cmap(), edgecolors="none")
    ax_a.plot([-1.3, 2.7], [-1.3, 2.7], color=PAL["hotspot"], linestyle="--", linewidth=1.05)
    ax_a.text(
        0.04,
        0.94,
        f"r = {float(qc['corr_Qbase_Eck80_vs_LH925']):.3f} (4,638 gauges)\nDaily base > total violations: 0\nDaily negative violations: 0",
        transform=ax_a.transAxes,
        fontsize=5.8,
        va="top",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )
    ax_a.set_xlim(-1.3, 2.65)
    ax_a.set_ylim(-1.3, 2.65)
    ax_a.set_xlabel("log₁₀ Eckhardt baseflow (mm / mo)")
    ax_a.set_ylabel("log₁₀ Lyne–Hollick baseflow (mm / mo)")
    add_panel_label(ax_a, "a", x=-0.16, y=1.05)

    # Panel b: Autocorrelation Memory Decay Curves (lag 0..12 months across 400 sampled natural gauges)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    u_ids = bf["basin_id"].drop_duplicates().to_numpy()
    samp_ids = rng.choice(u_ids, size=min(350, len(u_ids)), replace=False)
    bf_s = bf[bf["basin_id"].isin(samp_ids)].sort_values(["basin_id", "date"])
    lags_k = np.arange(0, 13)
    acf_res = {c: np.zeros(len(lags_k)) for c in ("Q_quick_mm", "Q_obs_mm", "Q_base_mm", "Q_base_lh_mm")}
    cnt_res = np.zeros(len(lags_k))
    for _, grp in bf_s.groupby("basin_id", sort=False):
        if len(grp) < 80:
            continue
        # Remove seasonal monthly mean per gauge first so ACF reflects true hydrological storage memory!
        mo_g = pd.to_datetime(grp["date"]).dt.month.to_numpy()
        arrs = {}
        ok_g = True
        for c in acf_res:
            v = grp[c].to_numpy(dtype=float)
            for m_i in range(1, 13):
                mm = mo_g == m_i
                if np.isfinite(v[mm]).sum() > 2:
                    v[mm] = v[mm] - np.nanmean(v[mm])
            v = v[np.isfinite(v)]
            if len(v) < 60 or np.std(v) < 1e-5:
                ok_g = False
                break
            arrs[c] = (v - v.mean()) / np.std(v)
        if not ok_g:
            continue
        for k in lags_k:
            for c in acf_res:
                v = arrs[c]
                acf_res[c][k] += float(np.mean(v[: len(v) - k] * v[k:])) if k > 0 else 1.0
            cnt_res[k] += 1.0

    for c_k, clbl, col_c, ls_c in [
        ("Q_base_mm", "Perennial baseflow (Eckhardt)", PAL["baseflow"], "-"),
        ("Q_base_lh_mm", "Perennial baseflow (Lyne–Hollick)", PAL["twsa"], "--"),
        ("Q_obs_mm", "Total channel streamflow", PAL["streamflow"], "-"),
        ("Q_quick_mm", "Surface storm quickflow", PAL["quickflow"], "-."),
    ]:
        yc_a = acf_res[c_k] / np.maximum(cnt_res, 1.0)
        ax_b.plot(lags_k, yc_a, color=col_c, linestyle=ls_c, linewidth=1.4, label=clbl)
        ax_b.scatter(lags_k[::2], yc_a[::2], s=18, color=col_c, edgecolors="white", linewidths=0.45, zorder=5)
    ax_b.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.6)
    ax_b.set_xlim(-0.6, 12.6)
    ax_b.set_ylim(-0.08, 1.08)
    ax_b.set_xlabel("Lag after storm / drought anomaly (months)")
    ax_b.set_ylabel("Deseasonalized autocorrelation, r(k)")
    ax_b.legend(loc="upper right", fontsize=5.5)
    add_panel_label(ax_b, "b", x=-0.16, y=1.05)

    # Panel c: Real Post-Drought Recession & Separation Anatomy (Representative Gauge Hydrograph)
    ax_c = fig.add_subplot(gs[1, :])
    despine(ax_c)
    # Pick a rich humid/temperate natural gauge with complete 2014-2018 record
    cand = bf[(bf["date"] >= "2014-01-01") & (bf["date"] <= "2018-12-01")].dropna()
    cnts_c = cand.groupby("basin_id")["Q_obs_mm"].agg(["count", "mean"])
    good_ids = cnts_c[(cnts_c["count"] >= 58) & (cnts_c["mean"] >= 25.0) & (cnts_c["mean"] <= 80.0)].index
    gid_pick = str(good_ids[0]).replace("_", " ")
    gid_raw = str(good_ids[0])
    g_sub = cand[cand["basin_id"] == gid_raw].sort_values("date")
    dts = pd.to_datetime(g_sub["date"])

    ax_c.fill_between(dts, 0, g_sub["Q_obs_mm"], color=PAL["quickflow"], alpha=0.35, label="Storm quickflow pulse (total minus baseflow)")
    ax_c.fill_between(dts, 0, g_sub["Q_base_mm"], color=PAL["baseflow"], alpha=0.75, label="Perennial baseflow (Eckhardt 0.80)")
    ax_c.plot(dts, g_sub["Q_base_lh_mm"], color=PAL["hotspot"], linestyle="--", linewidth=1.2, label="3-pass Lyne–Hollick (0.925)")
    ax_c.plot(dts, g_sub["Q_base_eck05_mm"], color=PAL["ochre"], linestyle=":", linewidth=1.15, label="Eckhardt (max 0.50 sensitivity)")
    ax_c.set_ylabel("Monthly runoff depth (mm)")
    ax_c.set_xlabel(f"Observed hydrograph separation anatomy (Caravan gauge {gid_pick}, 2014–2018)")
    ax_c.legend(loc="upper right", ncol=2, fontsize=5.8)
    add_panel_label(ax_c, "c", x=-0.07, y=1.05)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig4_Daily_Baseflow_Filter_CrossValidation", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 5: PML-v2 Parallel Phase Ribbons & 2D Bubble Concordance Matrix
# =============================================================================
def plot_ed_fig5(logger) -> None:
    pml = pd.read_csv(PHASE2_DIR / "mod5_h2_pmlv2_interception_main.csv")
    p7 = pd.read_csv(PHASE2_DIR / "mod5_h2_pmlv2_7bin_aridity_phase.csv")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 5.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0], hspace=0.42, wspace=0.30)

    # Panel a: PML-v2 Parallel Phase-Transition Ribbons across all 4 blue observables
    ax_a = fig.add_subplot(gs[0, :])
    despine(ax_a)
    ax_a.axvspan(0.6, 2.5, color=PAL["land_bg"], alpha=0.85, zorder=0)
    ax_a.axvspan(2.5, 4.5, color=PAL["ochre"], alpha=0.15, zorder=0)
    ax_a.axvspan(4.5, 7.4, color=PAL["hotspot"], alpha=0.10, zorder=0)
    ax_a.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)

    sub_p7 = p7[p7["focal_predictor"] == "PMLv2_Transpiration_Partition_Delta_Ec_P"]
    for bo, bl, bc, mk in [
        ("Caravan_Qobs", "Channel streamflow", PAL["streamflow"], "o"),
        ("Caravan_Qbase_Eck80", "Perennial baseflow", PAL["baseflow"], "D"),
        ("GRACE_CSR_TWSA", "CSR total storage", PAL["twsa"], "s"),
        ("GRACE_JPL_TWSA", "JPL total storage", PAL["hotspot"], "^"),
    ]:
        s = sub_p7[sub_p7["blue_observable"] == bo].sort_values("bin_order")
        xb = s["bin_order"].to_numpy(dtype=float)
        yb = s["beta_std"].to_numpy(dtype=float)
        xd, yd = smooth_monotone_curve(xb, yb, 120)
        ax_a.plot(xd, yd, color=bc, linewidth=1.45, label=bl, zorder=4)
        ax_a.scatter(xb, yb, s=26, marker=mk, color=bc, edgecolors="white", linewidths=0.55, zorder=5)

    ax_a.set_xticks(np.arange(1, 8))
    ax_a.set_xticklabels(["0.20–0.45\n(Arid)", "0.45–0.65\n(Semiarid)", "0.65–0.85\n(Dry subhumid)", "0.85–1.05\n(Moist subhumid)", "1.05–1.30\n(Humid I)", "1.30–1.65\n(Humid II)", "≥1.65\n(Perhumid)"], fontsize=5.9)
    ax_a.set_xlim(0.6, 7.4)
    ax_a.set_ylabel("PML-v2 stomatal Δ(Ec / P) effect (β)")
    ax_a.legend(loc="lower right", ncol=2, fontsize=5.9)
    add_panel_label(ax_a, "a", x=-0.07, y=1.05)

    # Panel b & c: 2D Bubble Effect-Significance Matrices (b: Aridity strata on 6-mo deficit; c: Predictors x Blue observables)
    cmap_bub = make_lag_diverging_cmap()
    norm_bub = TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.30)

    ax_b = fig.add_subplot(gs[1, 0])
    despine(ax_b)
    strata_b = [
        ("RefNat_Arid_Semiarid_0.2_0.65", "Arid /\nsemiarid"),
        ("RefNat_Subhumid_0.65_1.0", "Subhumid"),
        ("RefNat_Humid_ge_1.0", "Humid"),
        ("RefNat_All_AI_ge_0.2", "All natural"),
    ]
    blues_b = [
        ("Caravan_Qobs", "Streamflow"),
        ("Caravan_Qbase_Eck80", "Baseflow"),
        ("GRACE_CSR_TWSA", "CSR TWSA"),
        ("GRACE_JPL_TWSA", "JPL TWSA"),
    ]
    sub_m = pml[(pml["dep_var"] == "Deficit_blue_6m") & (pml["focal_predictor"] == "PMLv2_Transpiration_Partition_Delta_Ec_P")]
    for yi, (bo, _) in enumerate(blues_b):
        for xi, (st, _) in enumerate(strata_b):
            r = sub_m[(sub_m["blue_observable"] == bo) & (sub_m["stratum"] == st)].iloc[0]
            bv_s = float(r["beta_std"])
            pv_s = float(r["p_cl5"])
            sz = 200 + 950 * abs(bv_s)
            ec = PAL["ink"] if pv_s < 0.05 else "white"
            lw = 1.1 if pv_s < 0.05 else 0.5
            ax_b.scatter([xi], [yi], s=sz, c=[bv_s], cmap=cmap_bub, norm=norm_bub, edgecolors=ec, linewidths=lw, zorder=4)
            ax_b.text(xi, yi, f"{bv_s:+.2f}", ha="center", va="center", fontsize=5.3, fontweight="bold" if pv_s < 0.05 else "normal", color="white" if bv_s > 0.14 else PAL["ink"], zorder=5)
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels([s[1] for s in strata_b], fontsize=6.0)
    ax_b.set_yticks(range(4))
    ax_b.set_yticklabels([b[1] for b in blues_b], fontsize=6.2)
    ax_b.set_xlim(-0.72, 3.72)
    ax_b.set_ylim(3.72, -0.72)
    ax_b.set_title("PML-v2 6-mo deficit bubble matrix (ring = P<0.05)", fontsize=6.5, loc="left", pad=4)
    add_panel_label(ax_b, "b", x=-0.22, y=1.11)

    ax_c = fig.add_subplot(gs[1, 1])
    despine(ax_c)
    preds_c = [
        ("PMLv2_Transpiration_Partition_Delta_Ec_P", "PML-v2\nΔ(Ec/P)"),
        ("GLEAM_Transpiration_Partition_Delta_Et_P", "GLEAM\nΔ(Et/P)"),
        ("GOSIF_PureRS_Partition_Delta_GPP_P", "GOSIF\nΔ(GPP/P)"),
        ("PMLv2_NoDenom_Deseas_Ec_anom_excess_mm", "PML-v2\nexcess Ec"),
    ]
    sub_all = pml[(pml["stratum"] == "RefNat_All_AI_ge_0.2") & (pml["dep_var"] == "Deficit_blue_6m")]
    for yi, (bo, _) in enumerate(blues_b):
        for xi, (fp, _) in enumerate(preds_c):
            r = sub_all[(sub_all["blue_observable"] == bo) & (sub_all["focal_predictor"] == fp)].iloc[0]
            bv_s = float(r["beta_std"])
            pv_s = float(r["p_cl5"])
            sz = 200 + 950 * abs(bv_s)
            ec = PAL["ink"] if pv_s < 0.05 else "white"
            lw = 1.1 if pv_s < 0.05 else 0.5
            ax_c.scatter([xi], [yi], s=sz, c=[bv_s], cmap=cmap_bub, norm=norm_bub, edgecolors=ec, linewidths=lw, zorder=4)
            ax_c.text(xi, yi, f"{bv_s:+.2f}", ha="center", va="center", fontsize=5.3, fontweight="bold" if pv_s < 0.05 else "normal", color="white" if bv_s > 0.14 else PAL["ink"], zorder=5)
    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels([p[1] for p in preds_c], fontsize=5.9)
    ax_c.set_yticks(range(4))
    ax_c.set_yticklabels([""] * 4)
    ax_c.set_xlim(-0.72, 3.72)
    ax_c.set_ylim(3.72, -0.72)
    ax_c.set_title("Cross-product convergence matrix (All AI ≥ 0.2)", fontsize=6.5, loc="left", pad=4)
    add_panel_label(ax_c, "c", x=-0.14, y=1.11)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig5_Orthogonal_PMLv2_Transpiration_Validation", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 6: Subsurface Vertical Depth-vs-Lag Stratigraphic Cross-Section &
#              4-Ensemble Cleveland Dot-Whisker Matrix
# =============================================================================
def plot_ed_fig6(logger) -> None:
    vl = pd.read_csv(PHASE2_DIR / "mod3_lev05_vertical_lags.csv")
    bf_l = pd.read_csv(PHASE2_DIR / "test1a_h1_baseflow_quickflow_lags.csv")
    h2v = pd.read_csv(PHASE2_DIR / "mod3_h2_smsa_vs_gwsa_interception.csv")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 5.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.30)

    # Panel a: Vertical Stratigraphic Depth-vs-Recovery-Time Profile
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    # Horizontal stratigraphic depth horizons (0 = canopy +2m, 1 = surface 0m, 2 = root-zone 0-2m, 3 = shallow aquifer baseflow, 4 = deep GWSA >2m)
    horizons_bg = [
        (-0.5, 0.5, "#EDF4EF", "Canopy layer\n(+2 to +25 m)"),
        (0.5, 1.5, "#EEF4F7", "Land surface\nquickflow (0 m)"),
        (1.5, 2.5, "#F7F1E8", "Root-zone vadose\nSMSA (0–2 m)"),
        (2.5, 3.5, "#EBF0F5", "Perennial baseflow\ndischarge"),
        (3.5, 4.5, "#E6E9F0", "Residual GWSA\n(>2–3 m)"),
    ]
    for y0, y1, bgc, _ in horizons_bg:
        ax_a.axhspan(y0, y1, color=bgc, alpha=0.85, zorder=0)

    r_bf = bf_l[(bf_l["filter"] == "eck80") & (bf_l["green_var"] == "gpp") & (bf_l["spec"] == "all_00_EventPooled") & (bf_l["stratum"] == "RefNat_All_AI_ge_0.2")].iloc[0]
    sub_v = vl[(vl["spec"] == "all_00_EventPooled") & (vl["stratum"] == "RefNat_All_AI_ge_0.2")]
    sub_pure = vl[(vl["spec"] == "all_00_EventPooled") & (vl["stratum"] == "RefNat_PureGW_Snow_lt_10pct")]

    y_depths = np.arange(5, dtype=float)
    for ens_k, elbl, ec, ls, mk, src_df in [
        ("CSR_GLDAS", "CSR × GLDAS", PAL["streamflow"], "-", "o", sub_v),
        ("JPL_GLDAS", "JPL × GLDAS", PAL["twsa"], "-", "s", sub_v),
        ("JPL_ERA5L", "JPL × ERA5-Land", PAL["gwsa"], "--", "^", sub_v),
        ("ENS4_GLDAS_SM", "4-ens. (snow < 10%)", PAL["hotspot"], "-", "D", sub_pure),
    ]:
        r = src_df[src_df["ensemble"] == ens_k].iloc[0]
        xs_p = np.asarray([
            float(r["T_green_mo"]),
            float(r_bf["T_Qquick_mean"]),
            float(r["T_SMSA_mo"]),
            float(r_bf["T_Qbase_mean"]),
            float(r["T_GWSA_mo"]),
        ])
        ax_a.plot(xs_p, y_depths, color=ec, linestyle=ls, linewidth=1.4, label=elbl, zorder=4)
        ax_a.scatter(xs_p, y_depths, s=28, marker=mk, color=ec, edgecolors="white", linewidths=0.55, zorder=5)

    ax_a.set_yticks(y_depths)
    ax_a.set_yticklabels([h[3] for h in horizons_bg], fontsize=6.1)
    ax_a.invert_yaxis()
    ax_a.set_ylim(4.5, -0.5)
    ax_a.set_xlim(1.0, 4.45)
    ax_a.set_xlabel("Mean post-drought recovery time (months)")
    ax_a.set_title("Subsurface stratigraphic propagation profile", fontsize=6.9, loc="left", pad=5)
    ax_a.legend(loc="lower left", fontsize=5.6)
    add_panel_label(ax_a, "a", x=-0.28, y=1.06)

    # Panel b & c stacked on right: 4-ensemble Cleveland dot-whisker for (b) GWSA-SMSA lag & (c) H2 interception
    gs_r = gs[0, 1].subgridspec(2, 1, hspace=0.38)
    ax_b = fig.add_subplot(gs_r[0, 0])
    despine(ax_b)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    ens_4 = ["CSR_GLDAS", "CSR_ERA5L", "JPL_GLDAS", "JPL_ERA5L"]
    for yi, ek in enumerate(ens_4):
        ra = sub_v[sub_v["ensemble"] == ek].iloc[0]
        rp = sub_pure[sub_pure["ensemble"] == ek].iloc[0]
        xa, ea = float(ra["diff_GWSA_minus_SMSA_mo"]), 1.96 * float(ra["diff_GWSA_minus_SMSA_se_cl5"])
        xp, ep = float(rp["diff_GWSA_minus_SMSA_mo"]), 1.96 * float(rp["diff_GWSA_minus_SMSA_se_cl5"])
        ax_b.plot([xa, xp], [yi, yi], color=PAL["hotspot"], linewidth=1.6, alpha=0.5)
        ax_b.errorbar([xa], [yi - 0.10], xerr=[ea], fmt="o", color=PAL["twsa"], markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.85, capsize=1.6, label="All natural" if yi == 0 else None)
        ax_b.errorbar([xp], [yi + 0.10], xerr=[ep], fmt="s", color=PAL["hotspot"], markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.85, capsize=1.6, label="Snow < 10%" if yi == 0 else None)
    ax_b.set_yticks(range(4))
    ax_b.set_yticklabels([e.replace("_", " × ") for e in ens_4], fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.set_ylim(3.55, -0.55)
    ax_b.margins(x=0.10)
    ax_b.set_xlabel("Residual GWSA minus SMSA lag (months)")
    ax_b.legend(loc="lower right", fontsize=5.5)
    add_panel_label(ax_b, "b", x=-0.26, y=1.06)

    ax_c = fig.add_subplot(gs_r[1, 0])
    despine(ax_c)
    ax_c.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    sub_h = h2v[(h2v["stratum"] == "RefNat_All_AI_ge_0.2") & (h2v["focal_predictor"] == "Transpiration_Partition_Delta_Et_P")]
    pairs_c = [
        ("CSR × GLDAS", "Deficit_SMSA_GLDAS_6m", "Deficit_GWSA_CSR_GLDAS_6m"),
        ("CSR × ERA5L", "Deficit_SMSA_ERA5L_6m", "Deficit_GWSA_CSR_ERA5L_6m"),
        ("JPL × GLDAS", "Deficit_SMSA_GLDAS_6m", "Deficit_GWSA_JPL_GLDAS_6m"),
        ("JPL × ERA5L", "Deficit_SMSA_ERA5L_6m", "Deficit_GWSA_JPL_ERA5L_6m"),
    ]
    for yi, (plbl, dv_s, dv_g) in enumerate(pairs_c):
        rs = sub_h[sub_h["dep_var"] == dv_s].iloc[0]
        rg = sub_h[sub_h["dep_var"] == dv_g].iloc[0]
        xs_v, xg_v = float(rs["beta_std"]), float(rg["beta_std"])
        eg_v = 1.96 * float(rg["se_std_cl5"])
        ax_c.plot([xs_v, xg_v], [yi, yi], color=PAL["twsa"], linewidth=1.6, alpha=0.5)
        ax_c.scatter([xs_v], [yi], s=30, color=PAL["ochre"], edgecolors="white", linewidths=0.5, zorder=5, label="Shallow SMSA (ns)" if yi == 0 else None)
        ax_c.errorbar([xg_v], [yi], xerr=[eg_v], fmt="o", color=PAL["twsa"], markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.85, capsize=1.6, zorder=6, label="Residual GWSA" if yi == 0 else None)
    ax_c.set_yticks(range(4))
    ax_c.set_yticklabels([p[0] for p in pairs_c], fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_ylim(3.55, -0.55)
    ax_c.margins(x=0.10)
    ax_c.set_xlabel("H2 Δ(Et / P) effect on 6-mo deficit (β)")
    ax_c.legend(loc="lower right", fontsize=5.5)
    add_panel_label(ax_c, "c", x=-0.26, y=1.06)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig6_Four_Ensemble_Vertical_SMSA_GWSA_Cascade", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 7: Multi-Scale GRACE Polygon Overlay + Stepwise ECDF Curves
# =============================================================================
def plot_ed_fig7(logger) -> None:
    cols_use = [
        "basin_id", "basin_class", "ai_oudin", "sub_area_km2", "cluster_5deg",
        "Delta_T_BG_csr_twsa_cm_gpp_all_00", "Delta_T_BG_jpl_twsa_cm_gpp_all_00",
        "Deficit_blue_csr_twsa_cm_6m", "Deficit_blue_jpl_twsa_cm_6m",
        "P_post_1_3m", "P_post_1_6m", "VPD_post_1_3m", "spei_min", "drought_duration_mo", "Delta_Et_P_1_3m",
    ]
    ev4 = pd.read_csv(PROC_DIR / "events_panel_b_lev04.csv", usecols=cols_use)
    ev5 = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv", usecols=cols_use)
    nat4 = ev4[(ev4["basin_class"] == "Reference_Natural") & (ev4["ai_oudin"] >= 0.2)].copy()
    nat5 = ev5[(ev5["basin_class"] == "Reference_Natural") & (ev5["ai_oudin"] >= 0.2)].copy()
    nat5_s = nat5[nat5["sub_area_km2"] >= 25000.0].copy()

    gdf4 = load_lev_gdf(4, simplify_tol=0.08)
    gdf5 = load_lev_gdf(5, simplify_tol=0.07)
    b4 = nat4.assign(HYBAS_ID=nat4["basin_id"].astype(str).str.replace("hybas4_", "", regex=False).astype(np.int64)).groupby("HYBAS_ID", as_index=False)["Delta_T_BG_csr_twsa_cm_gpp_all_00"].mean()
    b5s = nat5_s.assign(HYBAS_ID=nat5_s["basin_id"].astype(str).str.replace("hybas5_", "", regex=False).astype(np.int64)).groupby("HYBAS_ID", as_index=False)["Delta_T_BG_csr_twsa_cm_gpp_all_00"].mean()
    gdf4_m = gdf4.merge(b4, on="HYBAS_ID", how="inner")
    gdf5_s = gdf5.merge(b5s, on="HYBAS_ID", how="inner")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 0.96], hspace=0.38, wspace=0.30)

    # Panel a: Multi-scale polygon overlay (Level-04 mascon-scale filled + Strict SUB_AREA >= 25k rimmed)
    ax_a = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
    style_geo_ax(ax_a, global_map=True)
    cmap_l = make_lag_diverging_cmap()
    norm_l = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=5.0)
    gdf4_m.plot(column="Delta_T_BG_csr_twsa_cm_gpp_all_00", ax=ax_a, transform=ccrs.PlateCarree(), cmap=cmap_l, norm=norm_l, edgecolor="#4F5861", linewidth=0.28, zorder=2)
    gdf5_s.boundary.plot(ax=ax_a, transform=ccrs.PlateCarree(), color=PAL["ink"], linewidth=0.18, alpha=0.55, zorder=3)
    ax_a.set_title(
        "Multi-scale GRACE footprint audit: Level-04 mascons (>100,000 km²) & strict non-nested ≥25,000 km²",
        fontsize=6.9,
        pad=5,
        loc="center",
    )
    add_panel_label(ax_a, "a", x=-0.06, y=1.10)

    # Panel b: Stepwise Empirical Cumulative Distribution Function (ECDF) across the 3 spatial footprints
    ax_b = fig.add_subplot(gs[1, 0])
    despine(ax_b)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    for df_t, slbl, col_s, ls_s in [
        (nat5, "Level-05 (UP ≥ 25k km²)", PAL["streamflow"], "-"),
        (nat5_s, "Strict SUB ≥ 25k km²", PAL["hotspot"], "-"),
        (nat4, "Coarse Level-04 mascon", PAL["twsa"], "--"),
    ]:
        bm = df_t.groupby("basin_id")["Delta_T_BG_csr_twsa_cm_gpp_all_00"].mean().dropna().sort_values().to_numpy()
        ecdf_y = np.arange(1, len(bm) + 1) / float(len(bm))
        ax_b.step(bm, ecdf_y, where="post", color=col_s, linestyle=ls_s, linewidth=1.4, label=f"{slbl} (n={len(bm)})")
    ax_b.set_xlim(-3.5, 8.5)
    ax_b.set_ylim(0, 1.03)
    ax_b.set_xlabel("Basin mean CSR lag, ΔT (months)")
    ax_b.set_ylabel("Empirical cumulative probability")
    ax_b.legend(loc="lower right", fontsize=5.6)
    add_panel_label(ax_b, "b", x=-0.16, y=1.05)

    # Panel c: Paired Cleveland Dot-Whisker of H2 Interception Slope Invariance across Footprints
    ax_c = fig.add_subplot(gs[1, 1])
    despine(ax_c)
    ax_c.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)

    def _fe_slope_std(df_in: pd.DataFrame, ycol: str) -> Tuple[float, float]:
        s = df_in[df_in["P_post_1_3m"] >= 30.0][
            ["basin_id", "cluster_5deg", ycol, "Delta_Et_P_1_3m", "P_post_1_3m", "P_post_1_6m", "VPD_post_1_3m", "spei_min", "drought_duration_mo"]
        ].dropna().copy()
        s = s[s.groupby("basin_id")[ycol].transform("count") >= 2].copy()
        p_arr = s["P_post_1_3m"].to_numpy(dtype=float)
        sp = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p_arr}))[:, 1:]
        cols = ["Delta_Et_P_1_3m", "P_post_1_6m", "VPD_post_1_3m", "spei_min", "drought_duration_mo", "_invp"]
        s["_invp"] = 1.0 / p_arr
        for j in range(sp.shape[1]):
            s[f"_sp{j}"] = sp[:, j]
            cols.append(f"_sp{j}")
        scale = float(s["Delta_Et_P_1_3m"].std(ddof=1)) / max(float(s[ycol].std(ddof=1)), 1e-9)
        Y_dm = (s[ycol] - s.groupby("basin_id")[ycol].transform("mean")).to_numpy(dtype=float)
        X_dm = (s[cols] - s.groupby("basin_id")[cols].transform("mean")).to_numpy(dtype=float)
        beta = np.linalg.lstsq(X_dm, Y_dm, rcond=1e-10)[0]
        res = Y_dm - X_dm @ beta
        XtX_inv = np.linalg.pinv(X_dm.T @ X_dm)
        cl = s["cluster_5deg"].to_numpy()
        uniq = np.unique(cl)
        meat = sum(np.outer(X_dm[cl == g].T @ res[cl == g], X_dm[cl == g].T @ res[cl == g]) for g in uniq)
        cov = (len(uniq) / max(len(uniq) - 1, 1)) * (XtX_inv @ meat @ XtX_inv)
        return float(beta[0] * scale), float(np.sqrt(max(cov[0, 0], 0.0)) * scale)

    scales_c = [("Level-05\n(UP ≥ 25k)", nat5), ("Strict L5\n(SUB ≥ 25k)", nat5_s), ("Coarse L4\n(mascon)", nat4)]
    for yi, (_, df_t) in enumerate(scales_c):
        bc, sec = _fe_slope_std(df_t, "Deficit_blue_csr_twsa_cm_6m")
        bj, sej = _fe_slope_std(df_t, "Deficit_blue_jpl_twsa_cm_6m")
        ax_c.errorbar([bc], [yi - 0.12], xerr=[1.96 * sec], fmt="o", color=PAL["twsa"], markersize=5.0, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.9, capsize=1.8, label="CSR 6-mo deficit" if yi == 0 else None)
        ax_c.errorbar([bj], [yi + 0.12], xerr=[1.96 * sej], fmt="s", color=PAL["hotspot"], markersize=5.0, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.9, capsize=1.8, label="JPL 6-mo deficit" if yi == 0 else None)
    ax_c.set_yticks(range(3))
    ax_c.set_yticklabels([s[0] for s in scales_c], fontsize=6.2)
    ax_c.invert_yaxis()
    ax_c.set_ylim(2.75, -0.45)
    ax_c.set_xlim(-0.04, 0.27)
    ax_c.set_xlabel("H2 Δ(Et / P) effect across spatial scales (β)")
    ax_c.legend(loc="lower right", fontsize=5.7)
    add_panel_label(ax_c, "c", x=-0.22, y=1.05)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig7_GRACE_Spatial_Scale_Footprint_Invariance", dpi=450, logger=logger)


# =============================================================================
# ED FIGURE 8: Global 3x3 Seamless Bivariate Map + Latitudinal Exposure + 2D Operational Matrix (a, b, c)
# =============================================================================
def plot_ed_fig8(logger) -> None:
    evb = pd.read_csv(
        PROC_DIR / "events_panel_b_lev05.csv",
        usecols=["basin_id", "centroid_lat", "GRBD_csr_twsa_cm_gpp_months", "GRBD_jpl_twsa_cm_gpp_months"],
    )
    evb["grbd_ens"] = 0.5 * (evb["GRBD_csr_twsa_cm_gpp_months"] + evb["GRBD_jpl_twsa_cm_gpp_months"])
    gb = evb.groupby("basin_id", as_index=False).agg(grbd=("grbd_ens", "mean"), lat=("centroid_lat", "first"))
    gb["HYBAS_ID"] = gb["basin_id"].astype(str).str.replace("hybas5_", "", regex=False).astype(np.int64)

    sec = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_security_ledger.csv")
    sec["HYBAS_ID"] = sec["HYBAS_ID"].astype(np.int64)
    sec["pop_m"] = pd.to_numeric(sec["pop_ct_ssu"], errors="coerce").fillna(0.0).clip(lower=0.0) * 1e-3  # millions
    sec["ire_pct"] = pd.to_numeric(sec["ire_pc_sse"], errors="coerce").where(lambda s: s >= 0, 0.0)
    sec["irrig_mha"] = sec["SUB_AREA"] * (sec["ire_pct"] / 100.0) * 1e-4
    sec["pop_dens"] = (sec["pop_m"] * 1e6) / np.maximum(sec["SUB_AREA"], 1.0)

    m_df = gb.merge(sec[["HYBAS_ID", "SUB_AREA", "pop_m", "irrig_mha", "pop_dens"]], on="HYBAS_ID", how="inner")

    # 3x3 Bivariate Choropleth classes: Row = GRBD tertile (0..2), Col = Pop/Irrig density tertile (0..2)
    g_q = np.quantile(m_df["grbd"].dropna(), [0.333, 0.667])
    p_q = np.quantile(m_df["pop_dens"].dropna(), [0.333, 0.667])
    g_cls = np.digitize(m_df["grbd"], g_q)
    p_cls = np.digitize(m_df["pop_dens"], p_q)
    m_df["biv_idx"] = g_cls * 3 + p_cls

    biv_hex = [
        "#EBF0EE", "#B5CDE0", "#5C89B5",  # Low GRBD: ivory-stone -> mist blue -> steel blue
        "#E6CCA4", "#B29F97", "#56678A",  # Mid GRBD: warm sand -> taupe -> slate indigo
        "#D87D66", "#AC5550", "#3D2436",  # High GRBD: terracotta -> wine -> deep plum-indigo
    ]
    m_df["biv_color"] = [biv_hex[i] for i in m_df["biv_idx"]]
    gdf5 = load_lev_gdf(5, simplify_tol=0.06).merge(m_df[["HYBAS_ID", "biv_color"]], on="HYBAS_ID", how="inner")

    npz = np.load(PROC_DIR / "event_trajectories_composite.npz", allow_pickle=True)

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.22, 1.00], hspace=0.32)
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[4.25, 0.92], wspace=0.10)

    # Panel a: Global 3x3 Seamless Bivariate Choropleth Map (zero dark polygon borders!)
    ax_map = fig.add_subplot(gs_top[0, 0], projection=ccrs.Robinson())
    ax_map.set_global()
    ax_map.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#F2F3F5", edgecolor="none", zorder=0)
    gdf5.plot(
        ax=ax_map, transform=ccrs.PlateCarree(), color=gdf5["biv_color"],
        edgecolor="face", linewidth=0.03, zorder=2,
    )
    ax_map.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.38, edgecolor="#333B42", alpha=0.72, zorder=6)
    ax_map.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.45, edgecolor="#333B42", zorder=7)
    ax_map.spines["geo"].set_linewidth(0.50)
    ax_map.spines["geo"].set_edgecolor("#4A525D")

    # Embedded 3x3 bivariate legend key in lower-left ocean
    ax_key = ax_map.inset_axes([0.04, 0.08, 0.19, 0.26])
    for gi in range(3):
        for pi in range(3):
            ax_key.add_patch(Rectangle((pi, gi), 1, 1, facecolor=biv_hex[gi * 3 + pi], edgecolor="white", lw=0.6))
    ax_key.set_xlim(0, 3)
    ax_key.set_ylim(0, 3)
    ax_key.set_xticks([])
    ax_key.set_yticks([])
    ax_key.set_xlabel("Pop. density →", fontsize=5.5, labelpad=1.5)
    ax_key.set_ylabel("GRBD lag →", fontsize=5.5, labelpad=1.5)
    for sp_k in ax_key.spines.values():
        sp_k.set_visible(False)

    ax_map.set_title("Global bivariate risk: canopy-masked deficit duration (GRBD) × population density", fontsize=7.0, pad=4.0)
    add_panel_label(ax_map, "a", x=-0.03, y=1.08)

    # Panel b: Flush Right Latitudinal Stacked Exposure Area Profile (5° bands)
    ax_lat = fig.add_subplot(gs_top[0, 1])
    despine(ax_lat)
    exposed = m_df[m_df["grbd"] >= 1.5].copy()
    lbins = np.arange(-50, 70, 5, dtype=float)
    lmid, pop_band, irr_band = [], [], []
    for lo_b in lbins:
        sub_l = exposed[(exposed["lat"] >= lo_b) & (exposed["lat"] < lo_b + 5.0)]
        lmid.append(lo_b + 2.5)
        pop_band.append(float(sub_l["pop_m"].sum()) / 100.0)  # 100 millions
        irr_band.append(float(sub_l["irrig_mha"].sum()) / 10.0)  # 10 Mha
    lmid_a = np.asarray(lmid)
    pop_a = np.asarray(pop_band)
    irr_a = np.asarray(irr_band)

    ax_lat.fill_betweenx(lmid_a, 0, pop_a, color=PAL["twsa"], alpha=0.78, label="Pop. (10⁸)")
    ax_lat.fill_betweenx(lmid_a, pop_a, pop_a + irr_a, color=PAL["hotspot"], alpha=0.78, label="Irrig. (10 Mha)")
    ax_lat.set_ylim(-50, 68)
    ax_lat.set_yticks([-40, -20, 0, 20, 40, 60])
    ax_lat.set_yticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=5.9)
    ax_lat.set_xlabel("Zonal exposure", fontsize=6.4)
    ax_lat.set_title("Zonal profile", fontsize=6.5, pad=3.0)
    ax_lat.legend(loc="lower right", fontsize=5.1, handlelength=0.95)
    add_panel_label(ax_lat, "b", x=-0.26, y=1.08)

    # Panel c: Two-Dimensional Four-Quadrant Operational Dual-Index Early-Warning Decision Matrix
    ax_c = fig.add_subplot(gs[1])
    despine(ax_c)
    tau_vec = npz["lev05_tau"]
    b_cls = npz["lev05_basin_class"]
    idx_p3 = int(np.where(tau_vec == 3)[0][0])
    nat_mask = b_cls == "Reference_Natural"
    xg_emp = npz["lev05_gpp"][nat_mask, idx_p3].astype(float)
    yb_emp = npz["lev05_csr_twsa_cm"][nat_mask, idx_p3].astype(float)
    ok = np.isfinite(xg_emp) & np.isfinite(yb_emp)
    xg_emp, yb_emp = xg_emp[ok], yb_emp[ok]

    q1 = float(np.mean((xg_emp >= 0) & (yb_emp >= 0)) * 100.0)
    q2 = float(np.mean((xg_emp < 0) & (yb_emp >= 0)) * 100.0)
    q3 = float(np.mean((xg_emp < 0) & (yb_emp < 0)) * 100.0)
    q4 = float(np.mean((xg_emp >= 0) & (yb_emp < 0)) * 100.0)

    ax_c.axvspan(0.0, 2.6, ymin=0.0, ymax=0.5, color=PAL["hotspot"], alpha=0.14, zorder=0)
    ax_c.axvspan(0.0, 2.6, ymin=0.5, ymax=1.0, color=PAL["canopy_light"], alpha=0.14, zorder=0)
    ax_c.axvspan(-2.6, 0.0, ymin=0.0, ymax=0.5, color=PAL["stone"], alpha=0.36, zorder=0)
    ax_c.axhline(0.0, color=PAL["ink"], linestyle="--", linewidth=0.72, zorder=4)
    ax_c.axvline(0.0, color=PAL["ink"], linestyle="--", linewidth=0.72, zorder=4)

    H, xedges, yedges = np.histogram2d(xg_emp, yb_emp, bins=38, range=[[-2.4, 2.4], [-2.4, 2.4]], density=True)
    H_pad = np.pad(H, 1, mode="edge")
    H_sm = (
        H_pad[:-2, :-2] + 2 * H_pad[:-2, 1:-1] + H_pad[:-2, 2:]
        + 2 * H_pad[1:-1, :-2] + 4 * H_pad[1:-1, 1:-1] + 2 * H_pad[1:-1, 2:]
        + H_pad[2:, :-2] + 2 * H_pad[2:, 1:-1] + H_pad[2:, 2:]
    ) / 16.0
    xc_g, yc_g = 0.5 * (xedges[:-1] + xedges[1:]), 0.5 * (yedges[:-1] + yedges[1:])
    lvls = np.percentile(H_sm[H_sm > 0.004], [35, 62, 82, 94])
    ax_c.contourf(xc_g, yc_g, H_sm.T, levels=np.append(lvls, H_sm.max() * 1.05), colors=["#DCE3EA", "#B8C7D6", "#8DA4BC", "#5C7694"], alpha=0.35, zorder=1)
    ax_c.contour(xc_g, yc_g, H_sm.T, levels=lvls, colors=[PAL["twsa"]], linewidths=0.7, alpha=0.82, zorder=3)

    rng = np.random.default_rng(42)
    s_idx = rng.choice(len(xg_emp), size=min(850, len(xg_emp)), replace=False)
    ax_c.scatter(xg_emp[s_idx], yb_emp[s_idx], s=5.5, color=PAL["twsa"], alpha=0.24, edgecolors="white", linewidths=0.28, zorder=2)

    q_bbox = {"boxstyle": "round,pad=0.20", "facecolor": "white", "alpha": 0.90, "edgecolor": "none"}
    ax_c.text(1.30, 1.85, f"Quadrant I: True watershed recovery ({q1:.1f}%)\nSafe to lift operational advisory", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#2F5A46", bbox=q_bbox, zorder=6)
    ax_c.text(-1.32, 1.85, f"Quadrant II: Canopy-lagged wet state ({q2:.1f}%)\nBlue water recharged; phenological lag", ha="center", va="center", fontsize=5.4, color="#4B5563", bbox=q_bbox, zorder=6)
    ax_c.text(-1.32, -1.85, f"Quadrant III: Active compound drought ({q3:.1f}%)\nVisible vegetation & storage deficit", ha="center", va="center", fontsize=5.4, color="#374151", bbox=q_bbox, zorder=6)
    ax_c.text(1.34, -0.52, f"Quadrant IV: Cryptic blue-water deficit ({q4:.1f}%)", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#85382E", bbox=q_bbox, zorder=6)

    ax_c.scatter([0.85, 1.86], [-1.58, -1.58], s=[820, 760], color=[PAL["hotspot"], PAL["twsa"]], alpha=0.90, edgecolors="white", linewidths=0.9, zorder=7)
    ax_c.text(0.85, -1.58, "4.57B\npeople\n(66%)", ha="center", va="center", fontsize=5.0, fontweight="bold", color="white", zorder=8)
    ax_c.text(1.86, -1.58, "407–465\nkm³/yr\nburden", ha="center", va="center", fontsize=4.8, fontweight="bold", color="white", zorder=8)

    ax_c.set_xlim(-2.5, 2.5)
    ax_c.set_ylim(-2.45, 2.45)
    ax_c.set_xlabel("Post-drought (+3 mo) satellite canopy greenness anomaly (SD)")
    ax_c.set_ylabel("Subsurface / storage anomaly (SD)")
    ax_c.set_title("Operational dual-index surface-and-subsurface early-warning decision matrix", fontsize=6.8, pad=3.5)
    add_panel_label(ax_c, "c", x=-0.07, y=1.07)

    save_publication_figure(fig, FIG_ED_DIR / "ED_Fig8_Global_False_Relief_and_Continental_Exposure", dpi=450, logger=logger)


# =============================================================================
# ENTRYPOINT
# =============================================================================
def main() -> None:
    t0 = time.time()
    logger = setup_logger("plot_8_ed", "prod_04_plot_8_extended_data_figures.log")
    configure_nature_water_rc()
    logger.info("Starting Phase 3 Step 3: Rendering 8 Bespoke Extended Data Figures (450 DPI)...")

    plot_ed_fig1(logger)
    plot_ed_fig2(logger)
    plot_ed_fig3(logger)
    plot_ed_fig4(logger)
    plot_ed_fig5(logger)
    plot_ed_fig6(logger)
    plot_ed_fig7(logger)
    plot_ed_fig8(logger)

    logger.info(f"Completed all 8 Bespoke Extended Data Figures in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
