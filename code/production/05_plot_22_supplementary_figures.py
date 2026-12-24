#!/usr/bin/env python3
"""
Phase 5.3 Production: Render All 22 Bespoke Zero-Repetition Supplementary Figures
(`src/production/05_plot_22_supplementary_figures.py`)

Extends the locked 18 Supplementary Figures (`Supp_Fig01`..`Supp_Fig18`) with 4 new Phase 5
Supplementary Figures (`Supp_Fig19`..`Supp_Fig22`), all adhering to identical Nature Portfolio
art-director visual grammar (180 mm double-column width, Type-42 vector PDF + 450 DPI PNG,
Morandi palette, 0.6 pt despined axes, 0.5 pt white scatter rims, zero raw code variable names,
and automated BBox collision verification):
  - Supp_Fig19 (a, b, c): 1,824 USGS in-situ daily groundwater boreholes — (a) physical depth-sign
    calibration & conditional false-relief deficit depth (meters); (b) multi-threshold GRACE vs
    borehole polygon cross-calibration parity (7.55 vs 7.55 mo); (c) natural vs irrigated multi-decadal
    water-table shift per SD greening (+0.72 m** vs -0.63 m, interaction -1.11 m/SD**).
  - Supp_Fig20 (a, b): 25-year official U.S. Drought Monitor (USDM) premature drought-lifting
    operational blind spot (3,109 CONUS counties) — (a) multi-tier standardized recovery trajectories
    (-6 to +12 mo around official USDM severe-drought lifting); (b) remaining post-lifting recovery
    lag across severe (D2-D4 < 5%) & moderate (D1-D4 < 10%) criteria and management regimes.
  - Supp_Fig21 (a, b): 10-ESM / 9-Family CMIP6 model-by-model diagnosis — (a) individual model
    modern (2000-2024) green-to-blue storage lag bias matrix across Natural, High-Reservoir, and
    High-Irrigation basins; (b) individual model H2 transpiration interception slopes across aridity
    regimes vs observational benchmarks.
  - Supp_Fig22 (a, b): 21st-century CMIP6 projection diagnostics & LOMO robustness — (a) HistRef
    SPEI-3 thermal-PET non-termination saturation vs zero-PET SPI-3 & EpochLocal catalogs;
    (b) six-continent observationally constrained (OC) hidden storage deficit flux (km^3/yr) and
    leave-one-model-out (LOMO) uncertainty intervals for 2041-2070 and 2071-2100.

Strict Isolation: Reads EXCLUSIVELY from `{outputs,data}`.
"""

from __future__ import annotations

import glob
import importlib
import os
import sys
import time
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nw_style_utils import (  # noqa: E402
    FIG_SUPP_DIR,
    NW_WIDTH_IN,
    PAL,
    PHASE2_DIR,
    PROC_DIR,
    PROJECT_ROOT,
    TABLES_DIR,
    add_panel_label,
    configure_nature_water_rc,
    despine,
    load_lev_gdf,
    make_lag_diverging_cmap,
    p_stars,
    save_publication_figure,
    setup_logger,
)

s18 = importlib.import_module("05_plot_18_supplementary_figures")
PHASE5_DIR = PROJECT_ROOT / "outputs" / "phase5"
PHASE6_DIR = PROJECT_ROOT / "outputs" / "phase6"


# =============================================================================
# SUPP FIG 19: 1,824 USGS In-Situ Daily Groundwater Borehole Validation (a, b, c)
# =============================================================================
def plot_supp_fig19(logger) -> None:
    cf = pd.read_csv(PHASE5_DIR / "mod1_well_conditional_false_relief.csv")
    cc = pd.read_csv(PHASE5_DIR / "mod1_well_vs_grace_crosscalib.csv")
    md = pd.read_csv(PHASE5_DIR / "mod1_well_multidecadal_epoch_local.csv")
    qc = pd.read_csv(PHASE5_DIR / "mod1_well_sign_and_sample_qc.csv").iloc[0]

    fig = plt.figure(figsize=(NW_WIDTH_IN, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.98, 1.05], wspace=0.38)

    # Panel a: Conditional False-Relief Decay & Physical Water-Table Deficit Depth (meters)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    moments = [
        ("at_T_green", "At canopy\nrecovery"),
        ("post_1m_given_green_ge0", "+1 mo"),
        ("post_3m_given_green_ge0", "+3 mo"),
        ("post_6m_given_green_ge0", "+6 mo"),
    ]
    xm = np.arange(len(moments), dtype=float)
    for st_k, slbl, col_s, mk in [
        ("Natural_Aquifer_Wells", "Natural wells (n = 430)", PAL["canopy"], "o"),
        ("Irrigated_Regulated_Wells", "Irrig./reg. wells (n = 1,394)", PAL["twsa"], "s"),
        ("High_Irrigation_IRE_ge_5", "High irrig. IRE ≥ 5% (n = 344)", PAL["hotspot"], "^"),
    ]:
        sub_s = cf[cf["stratum"] == st_k]
        ys = [float(sub_s[sub_s["moment"] == m]["mean_Delta_h_m_among_deficit_wells"].iloc[0]) for m, _ in moments]
        ax_a.plot(xm, ys, color=col_s, linewidth=1.35, marker=mk, markersize=4.2, markeredgecolor="white", markeredgewidth=0.5, label=slbl)
    ax_a.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    ax_a.text(
        0.04,
        0.95,
        f"Sign QC (wt = −depth):\nr(z, 0-PET SPI-3) = +{float(qc['sign_check_mean_r_zwell_vs_SPI3']):.2f}\n({float(qc['sign_check_pct_positive_r_SPI3']):.1f}% positive)",
        transform=ax_a.transAxes,
        fontsize=5.2,
        va="top",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "#D6DCE2", "alpha": 0.92, "lw": 0.4},
    )
    ax_a.set_xticks(xm)
    ax_a.set_xticklabels([m[1] for m in moments], fontsize=5.6)
    ax_a.set_xlim(-0.32, 3.32)
    ax_a.set_ylim(-1.35, 0.25)
    ax_a.set_ylabel("Deficit water-table depth, Δh (m)")
    ax_a.legend(loc="lower left", fontsize=4.95, handlelength=1.1, labelspacing=0.14)
    add_panel_label(ax_a, "a", x=-0.24, y=1.07)

    # Panel b: Multi-Well Level-05 Polygon Borehole vs GRACE Recovery-Time & Time-Series Calibration
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    ax_b.plot([3.6, 10.8], [3.6, 10.8], color=PAL["hotspot"], linestyle="--", linewidth=0.95, label="1:1 parity")
    prod_styles = [
        ("CSR_TWSA", "CSR TWSA", PAL["twsa"], "o"),
        ("JPL_TWSA", "JPL TWSA", PAL["hotspot"], "s"),
        ("GWSA_CSR_GLDAS", "CSR×GLDAS GW", PAL["gwsa"], "^"),
        ("GWSA_JPL_GLDAS", "JPL×GLDAS GW", PAL["ochre"], "D"),
    ]
    sub_cc3 = cc[cc["min_wells_threshold"] == ">=3_wells"]
    for gp, glbl, gc, gmk in prod_styles:
        if gp in set(sub_cc3["grace_product"]):
            r = sub_cc3[sub_cc3["grace_product"] == gp].iloc[0]
            xw, yg = float(r["mean_T_well_poly_mo"]), float(r["mean_T_grace_mo"])
            eg = float(r["se_diff_lag_cl5"])
            ax_b.errorbar([xw], [yg], yerr=[eg], fmt=gmk, color=gc, markersize=5.2, markeredgecolor="white", markeredgewidth=0.55, linewidth=0.85, capsize=1.6, label=f"{glbl} (r={float(r['mean_ts_pearson_r']):.2f})")
    ax_b.set_xlim(3.8, 10.6)
    ax_b.set_ylim(3.8, 10.6)
    ax_b.set_xlabel("Polygon borehole recovery (mo)")
    ax_b.set_ylabel("GRACE storage recovery (mo)")
    ax_b.legend(loc="upper left", fontsize=4.9, handletextpad=0.25, labelspacing=0.14)
    add_panel_label(ax_b, "b", x=-0.24, y=1.07)

    # Panel c: Multi-Decadal Water-Table Shift per SD Canopy Greening (Natural Recharge vs Irrigated Overdraft)
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    ax_c.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    sub_wt = md[md["dep_var"] == "d_wt_level_m"]
    rows_c = [
        ("Delta_GPP", "Natural_Aquifer_Wells", "Natural (GPP)", PAL["canopy"]),
        ("Delta_GPP", "Irrigated_Regulated_Wells", "Irrig./reg. (GPP)", PAL["hotspot"]),
        ("Delta_GPP", "Interact_IrrReg_x_Greening", "GPP interaction**", "#85382E"),
        ("Delta_NIRv", "Natural_Aquifer_Wells", "Natural (NIRv)", PAL["canopy_light"]),
        ("Delta_NIRv", "Irrigated_Regulated_Wells", "Irrig./reg. (NIRv)", PAL["ochre"]),
        ("Delta_NIRv", "Interact_IrrReg_x_Greening", "NIRv interaction*", PAL["twsa"]),
    ]
    for yi, (gd, st_m, rlbl, rc) in enumerate(rows_c):
        r = sub_wt[(sub_wt["green_driver"] == gd) & (sub_wt["stratum"] == st_m)].iloc[0]
        bv, sev = float(r["beta_per_sd_green"]), 1.96 * float(r["se_cl5"])
        ax_c.plot([0, bv], [yi, yi], color=rc, linewidth=1.6, alpha=0.65)
        ax_c.errorbar([bv], [yi], xerr=[sev], fmt="o", color=rc, markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.85, capsize=1.5)
    ax_c.set_yticks(range(len(rows_c)))
    ax_c.set_yticklabels([r[2] for r in rows_c], fontsize=5.6)
    ax_c.invert_yaxis()
    ax_c.set_ylim(len(rows_c) - 0.35, -0.65)
    ax_c.margins(x=0.12)
    ax_c.set_xlabel("24-yr water-table shift (m / SD)")
    add_panel_label(ax_c, "c", x=-0.30, y=1.07)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig19_USGS_Borehole_SignCalibration_CrossCalib_and_Overdraft", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 20: 25-Year Official U.S. Drought Monitor (USDM) Blind Spot (a, b)
# =============================================================================
def plot_supp_fig20(logger) -> None:
    tr = pd.read_csv(PHASE5_DIR / "mod3_usdm_trajectories_around_lift.csv")
    sm = pd.read_csv(PHASE5_DIR / "mod3_usdm_lifting_blindspot_summary.csv")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 3.80))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.34)

    # Panel a: Standardized Multi-Tier Trajectories (-6 to +12 mo around official USDM severe-drought lifting)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    ax_a.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    ax_a.axvline(0.0, color=PAL["hotspot"], linestyle=":", linewidth=0.8)
    ax_a.axvspan(0.0, 6.0, color=PAL["hotspot"], alpha=0.10, zorder=0)

    sev_tr = tr[(tr["usdm_lift_criterion"] == "Severe_Lifted_D2D4_lt5") & (tr["tau_from_usdm_lift_mo"] >= -6) & (tr["tau_from_usdm_lift_mo"] <= 12)]
    curves_u = [
        ("1_CONUS_Caravan_Gauges", "GPP", "Canopy GPP (+0.13 SD)", PAL["canopy"], "-"),
        ("1_CONUS_Caravan_Gauges", "Perennial_Baseflow_Qbase", "Perennial baseflow (62.5% <0)", PAL["baseflow"], "-"),
        ("2_CONUS_USGS_Groundwater_Boreholes", "USGS_Borehole_WaterLevel_h", "USGS wells (−0.39 m, 67.2% <0)", PAL["gwsa"], "-"),
        ("3_CONUS_ResOpsUS_Reservoirs", "Dam_Downstream_Outflow", "Dam outflow (68.3% <0)", PAL["hotspot"], "--"),
        ("3_CONUS_ResOpsUS_Reservoirs", "Reservoir_Storage", "Reservoir storage", PAL["ochre"], "-."),
    ]
    for tier_k, var_k, clbl, col_u, ls_u in curves_u:
        s = sev_tr[(sev_tr["observational_tier"] == tier_k) & (sev_tr["variable"] == var_k)].sort_values("tau_from_usdm_lift_mo")
        if len(s) > 0:
            ax_a.plot(s["tau_from_usdm_lift_mo"], s["mean"], color=col_u, linestyle=ls_u, linewidth=1.35, label=clbl)
            sel = s["tau_from_usdm_lift_mo"].isin([-6, -3, 0, 3, 6, 9, 12])
            ax_a.scatter(s.loc[sel, "tau_from_usdm_lift_mo"], s.loc[sel, "mean"], s=16, color=col_u, edgecolors="white", linewidths=0.45, zorder=5)

    ax_a.text(0.22, 0.295, "USDM severe-drought\ncoverage retreat", fontsize=5.05, fontweight="bold", color="#85382E", bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax_a.set_xlim(-6.3, 12.4)
    ax_a.set_ylim(-0.78, 0.41)
    ax_a.set_xlabel("Months relative to USDM severe-drought coverage retreat")
    ax_a.set_ylabel("Standardized anomaly (SD)")
    ax_a.legend(loc="lower right", fontsize=4.9, handlelength=1.2, labelspacing=0.14, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    add_panel_label(ax_a, "a", x=-0.18, y=1.06)

    # Panel b: Remaining Post-Retreat Blue-Water Recovery Lag across Severe (D2-D4<5%) & Full (D1-D4<10%) Criteria
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    obs_rows = [
        ("Perennial_Baseflow_Qbase", "All_CONUS", "Perennial baseflow\n(2,468 gauges)", PAL["baseflow"]),
        ("Total_Streamflow_Qobs", "All_CONUS", "Channel streamflow\n(2,468 gauges)", PAL["streamflow"]),
        ("USGS_Borehole_WaterLevel_h", "Natural_Aquifer_Wells", "Natural boreholes\n(430 wells)", PAL["canopy"]),
        ("USGS_Borehole_WaterLevel_h", "Irrigated_Regulated_Wells", "Irrigated boreholes\n(1,394 wells)", PAL["gwsa"]),
        ("Dam_Downstream_Outflow", "All_CONUS", "Dam outflow\n(241 dams)", PAL["hotspot"]),
    ]
    for yi, (bo, rst, rlbl, rc) in enumerate(obs_rows):
        r_sev = sm[(sm["usdm_lift_criterion"] == "Severe_Lifted_D2D4_lt5") & (sm["blue_observable"] == bo) & (sm["regime_stratum"] == rst)].iloc[0]
        r_ful = sm[(sm["usdm_lift_criterion"] == "Full_Lifted_D1D4_lt10") & (sm["blue_observable"] == bo) & (sm["regime_stratum"] == rst)].iloc[0]
        xs_v, es_v = float(r_sev["rem_lag_all_lifts_mean_mo"]), 1.96 * float(r_sev["rem_lag_all_lifts_se_cl5"])
        xf_v, ef_v = float(r_ful["rem_lag_all_lifts_mean_mo"]), 1.96 * float(r_ful["rem_lag_all_lifts_se_cl5"])
        ax_b.errorbar([xs_v], [yi - 0.12], xerr=[es_v], fmt="o", color=rc, markersize=4.6, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.85, capsize=1.5, label="D2–D4 < 5% retreat" if yi == 0 else None)
        ax_b.errorbar([xf_v], [yi + 0.12], xerr=[ef_v], fmt="s", color=PAL["ochre"], markersize=4.2, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.80, capsize=1.5, label="D1–D4 < 10% retreat" if yi == 0 else None)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    ax_b.set_yticks(range(len(obs_rows)))
    ax_b.set_yticklabels([r[2] for r in obs_rows], fontsize=5.6)
    ax_b.invert_yaxis()
    ax_b.set_ylim(len(obs_rows) - 0.35, -0.60)
    ax_b.margins(x=0.12)
    ax_b.set_xlabel("Remaining recovery lag after coverage retreat (mo)")
    ax_b.legend(loc="lower right", fontsize=5.1)
    add_panel_label(ax_b, "b", x=-0.28, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig20_USDM_Official_Drought_Lifting_Blindspot_Trajectories", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 21: 10-ESM / 9-Family CMIP6 Model-by-Model Structural Audit (a, b)
# =============================================================================
def plot_supp_fig21(logger) -> None:
    st = pd.read_csv(PHASE5_DIR / "exp5a_storage_lag_false_relief_bias.csv")
    h2 = pd.read_csv(PHASE5_DIR / "exp5a_h2_interception_fidelity.csv")

    sub_st = st[(st["drought_index"] == "SPEI-3") & (~st["model"].str.contains("MME"))]
    models = sorted(sub_st["model"].unique().tolist())

    fig = plt.figure(figsize=(NW_WIDTH_IN, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.02], wspace=0.34)

    # Panel a: 10-ESM x 3 Regime Premature Recovery Bias Heatmap Matrix (months)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a, keep_bottom=False, keep_left=False)
    reg_cols = [
        ("Reference_Natural", "Natural\nref."),
        ("High_Reservoir_DOR_ge_10", "High res.\nDOR≥10%"),
        ("High_Irrigation_IRE_ge_5", "High irrig.\nIRE≥5%"),
    ]
    mat = np.zeros((len(models), len(reg_cols)))
    pmat = np.ones((len(models), len(reg_cols)))
    for i, m_name in enumerate(models):
        for j, (rk, _) in enumerate(reg_cols):
            r = sub_st[(sub_st["model"] == m_name) & (sub_st["stratum"] == rk)].iloc[0]
            mat[i, j] = float(r["bias_DT_mo"])
            pmat[i, j] = float(r["bias_DT_p_cl5"])

    cmap_b = make_lag_diverging_cmap()
    norm_b = TwoSlopeNorm(vmin=-3.6, vcenter=0.0, vmax=1.2)
    ax_a.imshow(mat, cmap=cmap_b, norm=norm_b, aspect="auto")
    for i in range(len(models)):
        for j in range(len(reg_cols)):
            tc = "white" if mat[i, j] < -2.35 else PAL["ink"]
            ax_a.text(j, i, f"{mat[i, j]:+.2f}{p_stars(pmat[i, j]) if pmat[i, j] < 0.05 else ''}", ha="center", va="center", fontsize=5.2, fontweight="bold", color=tc)
    ax_a.set_xticks(range(len(reg_cols)))
    ax_a.set_xticklabels([r[1] for r in reg_cols], fontsize=5.9)
    ax_a.set_yticks(range(len(models)))
    ax_a.set_yticklabels(models, fontsize=5.6)
    ax_a.set_title("Per-ESM storage lag bias ΔT (CMIP6 − GRACE, mo)", fontsize=6.4, loc="left", pad=4)
    add_panel_label(ax_a, "a", x=-0.30, y=1.08)

    # Panel b: Individual ESM H2 Interception Slopes across Aridity Zones vs Observed
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    ax_b.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    strata_h2 = [
        ("Arid_Semiarid_0.2_0.65", "Arid &\nsemiarid"),
        ("Subhumid_0.65_1.0", "Subhumid\ntransition"),
        ("Humid_ge_1.0", "Humid\nenergy-lim."),
    ]
    xh = np.arange(len(strata_h2), dtype=float)
    cm_h2 = h2[(h2["source_type"] == "CMIP6") & (h2["drought_index"] == "SPEI-3") & (h2["predictor"].isin(["CMIP6_Delta_tran_P_1_3m", "CMIP6_Delta_evspsbl_P_1_3m"])) & (h2["outcome"] == "CMIP6_mrso") & (h2["aridity_stratum"].isin([s[0] for s in strata_h2]))]
    for m_name in models:
        sm_m = cm_h2[cm_h2["model"] == m_name]
        if "CMIP6_Delta_tran_P_1_3m" in set(sm_m["predictor"]):
            sm_m = sm_m[sm_m["predictor"] == "CMIP6_Delta_tran_P_1_3m"]
        if len(sm_m) == 3:
            ys_m = [float(sm_m[sm_m["aridity_stratum"] == sk]["beta_std"].iloc[0]) for sk, _ in strata_h2]
            ax_b.plot(xh, ys_m, color=PAL["ochre"], alpha=0.45, linewidth=0.9)
            ax_b.scatter(xh, ys_m, s=16, color=PAL["ochre"], alpha=0.75, edgecolors="white", linewidths=0.35, zorder=3)

    cm_tran = h2[(h2["source_type"] == "CMIP6") & (h2["drought_index"] == "SPEI-3") & (h2["predictor"] == "CMIP6_Delta_tran_P_1_3m") & (h2["outcome"] == "CMIP6_mrso")]
    mme_y = [float(cm_tran[cm_tran["aridity_stratum"] == sk]["beta_std"].median()) for sk, _ in strata_h2]
    ax_b.plot(xh, mme_y, color=PAL["hotspot"], linewidth=1.6, marker="s", markersize=4.6, markeredgecolor="white", markeredgewidth=0.55, label="CMIP6 MME median (tran/P)", zorder=5)

    ob_h2 = h2[(h2["source_type"] == "Observation") & (h2["drought_index"] == "SPEI-3") & (h2["outcome"] == "Obs_GRACE_CSR_TWSA")]
    ob_y = [float(ob_h2[ob_h2["aridity_stratum"] == sk]["beta_std"].iloc[0]) for sk, _ in strata_h2]
    ax_b.plot(xh, ob_y, color=PAL["twsa"], linewidth=1.6, marker="^", markersize=4.8, markeredgecolor="white", markeredgewidth=0.55, label="Observed GRACE TWSA", zorder=6)

    ax_b.set_xticks(xh)
    ax_b.set_xticklabels([s[1] for s in strata_h2], fontsize=6.0)
    ax_b.set_xlim(-0.35, 2.35)
    ax_b.set_ylim(-0.14, 0.38)
    ax_b.set_ylabel("H2 interception slope β (SD / SD)")
    ax_b.set_title("Per-ESM vs. observed aridity phase transition", fontsize=6.4, loc="left", pad=4)
    ax_b.legend(loc="upper left", fontsize=5.2)
    add_panel_label(ax_b, "b", x=-0.20, y=1.08)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig21_CMIP6_10ESM_PerModel_Bias_and_H2_Interception_Audit", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 22: CMIP6 21st-Century Catalog De-Artifacting & 6-Continent LOMO (a, b)
# =============================================================================
def plot_supp_fig22(logger) -> None:
    fl = pd.read_csv(PHASE5_DIR / "exp5b_oc_hidden_deficit_projections.csv")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 3.90))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.12], wspace=0.36)

    # Panel a: HistRef SPEI-3 Thermal Non-Termination Saturation vs Zero-PET SPI-3 & EpochLocal (Global 2071-2100)
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    gl_late = fl[(fl["region"] == "Global") & (fl["epoch"] == "Late_2071_2100") & (fl["scenario"] == "ssp585")]
    cats = [
        ("HistRef", "SPEI-3", "oc_ratio_eploc", "HistRef SPEI-3\n(non-termination)", PAL["neutral"]),
        ("EpochLocal", "SPEI-3", "oc_ratio_eploc", "EpochLocal SPEI-3\n(transient z)", PAL["canopy"]),
        ("EpochLocal", "SPI-3", "oc_ratio_eploc", "EpochLocal SPI-3\n(0-PET transient)", PAL["streamflow"]),
        ("HistRef", "SPI-3", "oc_ratio_eploc", "HistRef SPI-3\n(0-PET fixed)", PAL["baseflow"]),
        ("EpochLocal", "SPEI-3", "oc_ratio_fixhist", "SPEI-3 physical\n(fixed-hist. baseline)", PAL["ochre"]),
        ("EpochLocal", "SPI-3", "oc_ratio_fixhist", "0-PET SPI-3 physical\n(fixed-hist. baseline)", PAL["hotspot"]),
    ]
    ax_a.axvline(436.03, color=PAL["twsa"], linestyle="--", linewidth=0.75, label="2002–2024 GRACE (436 km³/yr)")
    for yi, (cm_k, di_k, pref_k, clbl, col_c) in enumerate(cats):
        r = gl_late[(gl_late["catalog_mode"] == cm_k) & (gl_late["drought_index"] == di_k)].iloc[0]
        med = float(r[f"{pref_k}_mme_median"])
        lo = float(r[f"{pref_k}_q25"])
        hi = float(r[f"{pref_k}_q75"])
        ax_a.plot([lo, hi], [yi, yi], color=col_c, linewidth=2.2, alpha=0.55)
        ax_a.scatter([med], [yi], s=36, color=col_c, edgecolors="white", linewidths=0.55, zorder=5)
        ax_a.text(hi + 16, yi, f"{med:.0f}", va="center", fontsize=5.3, fontweight="bold", color=col_c)

    ax_a.set_yticks(range(len(cats)))
    ax_a.set_yticklabels([c[3] for c in cats], fontsize=5.45)
    ax_a.invert_yaxis()
    ax_a.set_xlim(180, 1340)
    ax_a.set_ylim(len(cats) - 0.35, -0.60)
    ax_a.set_xlabel("2071–2100 SSP5-8.5 OC flux (km³ / yr)")
    ax_a.legend(loc="lower right", fontsize=4.95)
    add_panel_label(ax_a, "a", x=-0.30, y=1.06)

    # Panel b: Six-Continent OC Hidden Storage Deficit Flux & LOMO Min-Max Intervals (2071-2100 SSP5-8.5 Zero-PET SPI-3)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    conts = ["Asia", "South America", "Africa", "North America", "Europe", "Australia/Oceania"]
    short_c = ["Asia", "S. America", "Africa", "N. America", "Europe", "Oceania"]
    sub_c = fl[(fl["epoch"] == "Late_2071_2100") & (fl["scenario"] == "ssp585") & (fl["catalog_mode"] == "EpochLocal") & (fl["drought_index"] == "SPI-3")]

    yc = np.arange(len(conts), dtype=float)
    for yi, cname in enumerate(conts):
        r = sub_c[sub_c["region"] == cname].iloc[0]
        obs_v = float(r["obs_2002_2024_mean_km3_yr"])
        tr_v = float(r["oc_ratio_eploc_mme_median"])
        lomo_lo, lomo_hi = float(r["oc_ratio_eploc_lomo_min"]), float(r["oc_ratio_eploc_lomo_max"])
        fx_v = float(r["oc_ratio_fixhist_mme_median"])

        ax_b.scatter([obs_v], [yi - 0.14], s=26, marker="o", color=PAL["twsa"], edgecolors="white", linewidths=0.5, zorder=5, label="Observed (2002–24)" if yi == 0 else None)
        ax_b.plot([lomo_lo, lomo_hi], [yi, yi], color=PAL["streamflow"], linewidth=2.2, alpha=0.65)
        ax_b.scatter([tr_v], [yi], s=30, marker="s", color=PAL["baseflow"], edgecolors="white", linewidths=0.5, zorder=6, label="2071–2100 transient (LOMO)" if yi == 0 else None)
        ax_b.scatter([fx_v], [yi + 0.14], s=30, marker="D", color=PAL["hotspot"], edgecolors="white", linewidths=0.5, zorder=6, label="2071–2100 fixed-hist." if yi == 0 else None)

    ax_b.set_yticks(yc)
    ax_b.set_yticklabels(short_c, fontsize=5.8)
    ax_b.invert_yaxis()
    ax_b.set_ylim(len(conts) - 0.35, -0.60)
    ax_b.margins(x=0.10)
    ax_b.set_xlabel("Continental OC hidden deficit flux (km³ / yr)")
    ax_b.legend(loc="lower right", fontsize=4.95)
    add_panel_label(ax_b, "b", x=-0.22, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig22_CMIP6_Catalog_DeArtifacting_and_Continental_LOMO", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 23: Global Conditional False-Relief Hotspot Map & Dual 4-Tier Cascades (a-c)
# =============================================================================
def plot_supp_fig23(logger) -> None:
    g_sp = pd.read_csv(PHASE6_DIR / "fig1_spatial_gauges_4733.csv")
    b5_sp = pd.read_csv(PHASE6_DIR / "fig1_spatial_lev05_false_relief.csv")
    gdf5 = load_lev_gdf(5, simplify_tol=0.06).merge(
        b5_sp[["HYBAS_ID", "p_false_twsa_pct", "basin_class"]], on="HYBAS_ID", how="inner",
    )

    cmap_prob = LinearSegmentedColormap.from_list(
        "nw_prob",
        [(0.00, "#F8F6EE"), (0.20, "#F7E094"), (0.42, "#F1AD50"), (0.66, "#E06838"), (0.86, "#B32B23"), (1.00, "#5B0F14")],
        N=256,
    )
    norm_prob = Normalize(vmin=20.0, vmax=90.0)

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.08))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.22, 0.13, 1.00], hspace=0.36)

    # Panel a: Seamless Global Conditional False-Relief Hotspot Map + Flush Boxplots
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[4.30, 0.90], wspace=0.10)
    ax_ma = fig.add_subplot(gs_top[0, 0], projection=ccrs.Robinson())
    ax_ma.set_global()
    ax_ma.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#F2F3F5", edgecolor="none", zorder=0)
    gdf5.dropna(subset=["p_false_twsa_pct"]).plot(
        column="p_false_twsa_pct", ax=ax_ma, transform=ccrs.PlateCarree(),
        cmap=cmap_prob, norm=norm_prob, edgecolor="face", linewidth=0.03, zorder=2,
    )
    gp = g_sp.dropna(subset=["p_false_qbase_pct"]).sort_values("p_false_qbase_pct")
    ax_ma.scatter(
        gp["lon"], gp["lat"], c=gp["p_false_qbase_pct"], cmap=cmap_prob, norm=norm_prob,
        s=4.5, marker="o", alpha=0.88, edgecolors="white", linewidths=0.14,
        transform=ccrs.PlateCarree(), zorder=6,
    )
    ax_ma.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.38, edgecolor="#333B42", alpha=0.72, zorder=7)
    ax_ma.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.45, edgecolor="#333B42", zorder=8)
    ax_ma.spines["geo"].set_linewidth(0.50)
    ax_ma.spines["geo"].set_edgecolor("#4A525D")
    ax_ma.set_title("Global conditional false-relief probability $P(z_{\\mathrm{blue}} < 0 \\mid t = T_{\\mathrm{green}})$ (%)", fontsize=7.0, pad=4.0)
    add_panel_label(ax_ma, "a", x=-0.03, y=1.08)

    ax_box = fig.add_subplot(gs_top[0, 1])
    despine(ax_box)
    ax_box.axhline(50.0, color=PAL["hotspot"], linestyle=":", linewidth=0.65)
    g_nat = g_sp[g_sp["basin_class"] == "Reference_Natural"]
    b_nat = b5_sp[b5_sp["basin_class"] == "Reference_Natural"]
    arrs_p = [
        g_nat["p_false_qobs_pct"].dropna().to_numpy(dtype=float),
        g_nat["p_false_qbase_pct"].dropna().to_numpy(dtype=float),
        b_nat["p_false_twsa_pct"].dropna().to_numpy(dtype=float),
    ]
    cols_p = [PAL["streamflow"], PAL["baseflow"], PAL["twsa"]]
    for i, (arr, col) in enumerate(zip(arrs_p, cols_p)):
        p10, q25, med, q75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
        ax_box.plot([i, i], [p10, p90], color=col, linewidth=0.9)
        ax_box.add_patch(FancyBboxPatch((i - 0.22, q25), 0.44, max(q75 - q25, 1.0), boxstyle="round,pad=0.01,rounding_size=0.05", facecolor=col, alpha=0.36, edgecolor=col, lw=0.8))
        ax_box.plot([i - 0.22, i + 0.22], [med, med], color=col, linewidth=1.35)
        ax_box.scatter([i], [float(np.mean(arr))], s=15, facecolor="white", edgecolor=col, linewidths=0.85, zorder=5)
    ax_box.set_xticks([0, 1, 2])
    ax_box.set_xticklabels(["Flow", "Base", "TWSA"], fontsize=5.6)
    ax_box.set_xlim(-0.58, 2.58)
    ax_box.set_ylim(0, 104)
    ax_box.set_title("At $T_{\\mathrm{green}}$ (%)", fontsize=6.1, pad=3.0)

    gs_cb = gs[1].subgridspec(1, 3, width_ratios=[0.14, 0.66, 0.20])
    cax = fig.add_subplot(gs_cb[0, 1])
    pc = cax.get_position()
    cax.set_position([pc.x0, pc.y0 + pc.height * 0.84, pc.width, 0.0092])
    sm = plt.cm.ScalarMappable(cmap=cmap_prob, norm=norm_prob)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([25, 40, 50, 60, 75, 90])
    cb.ax.tick_params(labelsize=5.7, length=1.6, pad=1.0)
    cb.outline.set_linewidth(0.42)
    cb.set_label("Conditional hydrological deficit probability at canopy recovery, $P(z_{\\mathrm{blue}} < 0 \\mid t = T_{\\mathrm{green}})$ (%)", fontsize=5.8, labelpad=1.2)

    # Panels b & c: Dual Strictly Paired Same-Event Four-Tier Recovery Cascades
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.28)

    def _draw_waterfall(ax_w: plt.Axes, tiers: list, title_w: str, badge_w: str, p_let: str) -> None:
        despine(ax_w)
        bw = 0.50
        for idx, (lbl, val, col_w, star_s) in enumerate(tiers):
            prev = 0.0 if idx == 0 else tiers[idx - 1][1]
            if idx > 0:
                ax_w.add_patch(Rectangle((idx - bw / 2, 0.0), bw, prev, facecolor="#E6EAEF", edgecolor="none", zorder=2))
                ax_w.plot([idx - 1 + bw / 2, idx - bw / 2], [prev, prev], color="#8E99A6", linestyle="--", linewidth=0.65, zorder=3)
            ax_w.add_patch(FancyBboxPatch((idx - bw / 2, prev), bw, max(val - prev, 0.04), boxstyle="round,pad=0.01,rounding_size=0.06", facecolor=col_w, edgecolor="white", lw=0.5, zorder=4))
            ax_w.text(idx, val + 0.10, f"{val:.2f}{star_s}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=col_w)
        ax_w.text(0.03, 0.95, badge_w, transform=ax_w.transAxes, fontsize=5.0, fontweight="bold", color=PAL["ink"], va="top", bbox={"boxstyle": "round,pad=0.13", "facecolor": "#F8F9FA", "edgecolor": "#D5DCE2", "lw": 0.4})
        ax_w.set_xticks(range(len(tiers)))
        ax_w.set_xticklabels([t[0] for t in tiers], fontsize=5.6)
        ax_w.set_xlim(-0.55, len(tiers) - 0.45)
        ax_w.set_ylim(0.0, 4.55)
        ax_w.set_title(title_w, fontsize=6.3, loc="left", pad=3.5)
        add_panel_label(ax_w, p_let, x=-0.16, y=1.08)

    ax_b = fig.add_subplot(gs_bot[0, 0])
    _draw_waterfall(
        ax_b,
        [
            ("Canopy\nGPP", 1.64, PAL["canopy"], ""),
            ("Storm\nquickflow", 1.89, PAL["quickflow"], ""),
            ("Channel\nstreamflow", 2.59, PAL["streamflow"], ""),
            ("Perennial\nbaseflow", 2.98, PAL["baseflow"], "***"),
        ],
        "In-situ river cascade (paired n = 8,128)",
        "Nested TWSA − Flow: +2.37 to +2.50 mo***",
        "b",
    )
    ax_b.set_ylabel("Mean recovery time (months)")

    ax_c = fig.add_subplot(gs_bot[0, 1])
    _draw_waterfall(
        ax_c,
        [
            ("Canopy\nGPP", 1.44, PAL["canopy"], ""),
            ("Root-zone\nSMSA", 2.30, PAL["ochre"], "***"),
            ("Total\nTWSA", 3.22, PAL["twsa"], "***"),
            ("Residual\nGWSA", 3.54, PAL["gwsa"], "*"),
        ],
        "Snow-free storage cascade (paired n = 1,272)",
        "64-basin USGS wells vs. CSR: 7.55 vs. 7.55 mo",
        "c",
    )

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig23_Global_FalseRelief_Hotspot_Map_and_Dual_Cascades", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 24: Static 5x5-deg Spatial-FE Regulation & Multi-Decadal TWSA Lag Fan (a, b)
# =============================================================================
def plot_supp_fig24(logger) -> None:
    df_4a = pd.read_csv(TABLES_DIR / "fig4a_static_regulation_net_effect.csv")
    df_4b = pd.read_csv(TABLES_DIR / "fig4b_multidecadal_regulation_twsa_diff.csv")

    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.85))
    plt.subplots_adjust(wspace=0.34)

    # Panel a: Static 5x5-deg Spatial-FE Contrast relative to Natural Reference Basins
    ax_a = axes[0]
    despine(ax_a)
    ax_a.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    sub_4a_p = df_4a[(df_4a["spec"] == "Primary_Spatial5degFE_FullControls") & (df_4a["gs_terminated_only"] == 0)]
    reg_groups = [
        ("High_Reservoir_DOR10_vs_RefNatural", "High reservoir\n(DOR ≥ 10%)"),
        ("Regulated_vs_RefNatural", "All regulated\nbasins"),
        ("High_Irrigation_IRE5_vs_RefNatural", "High irrigation\n(IRE ≥ 5%)"),
    ]
    for yi, (g_key, _) in enumerate(reg_groups):
        sub_g = sub_4a_p[sub_4a_p["contrast"] == g_key]
        for p_nm, dv_nm, dy, col_m, mk_m, lbl_m in [
            ("PanelA_Caravan", "Delta_T_BG_Q_obs_mm_gpp_all_00", -0.18, PAL["hotspot"], "o", "Streamflow lag (mo)"),
            ("PanelA_Caravan", "Deficit_blue_Q_obs_mm_6m", -0.06, PAL["ochre"], "D", "Streamflow 6-mo def."),
            ("PanelB_Lev05_CSR", "Delta_T_BG_csr_twsa_cm_gpp_all_00", +0.07, PAL["twsa"], "s", "CSR TWSA lag (mo)"),
            ("PanelB_Lev05_JPL", "Delta_T_BG_jpl_twsa_cm_gpp_all_00", +0.19, PAL["gwsa"], "^", "JPL TWSA lag (mo)"),
        ]:
            r = sub_g[(sub_g["panel"] == p_nm) & (sub_g["dep_var"] == dv_nm)].iloc[0]
            b, ci, pv = float(r["beta_treat"]), 1.96 * float(r["se_cl5"]), float(r["p_cl5"])
            ax_a.plot([b - ci, b + ci], [yi + dy, yi + dy], color=col_m, linewidth=0.85, zorder=3)
            ax_a.scatter([b], [yi + dy], s=22, marker=mk_m, color=col_m, edgecolors="white", linewidths=0.45, zorder=5, label=lbl_m if yi == 0 else None)
            if pv < 0.05:
                ax_a.text(b + ci + 0.03, yi + dy, p_stars(pv), va="center", ha="left", fontsize=5.3, fontweight="bold", color=col_m)
    ax_a.set_yticks(range(3))
    ax_a.set_yticklabels([g[1] for g in reg_groups], fontsize=5.8)
    ax_a.invert_yaxis()
    ax_a.set_ylim(2.65, -0.55)
    ax_a.set_xlim(-0.98, 1.05)
    ax_a.set_xlabel("Static net effect vs. natural basins (5°×5° FE)")
    ax_a.set_title("Static cross-sectional channel delay vs. TWSA conservation", fontsize=6.3, loc="left", pad=4)
    ax_a.legend(loc="lower left", fontsize=4.85, handletextpad=0.20, labelspacing=0.12)
    add_panel_label(ax_a, "a", x=-0.26, y=1.08)

    # Panel b: Multi-Decadal (2002-2012 to 2013-2024) Epoch-Local GRACE TWSA Lag-Shift Interaction Fan
    ax_b = axes[1]
    despine(ax_b)
    ax_b.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    ax_b.axvline(0.0, color="#C8D0D8", linestyle=":", linewidth=0.60)
    sub_4b = df_4b[(df_4b["clock_subset"] == "all_00") & (df_4b["model_type"] == "Subgroup_Slope")]

    def _r4b(bv: str, smp: str, gv: str):
        r = sub_4b[(sub_4b["blue_var"] == bv) & (sub_4b["sample_or_interaction"] == smp) & (sub_4b["predictor"] == f"Continuous_{gv}_Delta_z") & (sub_4b["dep_var"] == f"d_Delta_T_BG_{bv}_{gv}_eploc_all_00")].iloc[0]
        return float(r["beta"]), float(r["se_cl5"])

    b_nat, se_nat = _r4b("csr_twsa_cm", "Reference_Natural", "gpp")
    b_res, se_res = _r4b("csr_twsa_cm", "High_Reservoir_DOR_ge_10", "gpp")
    b_irc, se_irc = _r4b("csr_twsa_cm", "High_Irrigation_IRE_ge_5", "gleam_et_mm")
    b_irj, se_irj = _r4b("jpl_twsa_cm", "High_Irrigation_IRE_ge_5", "gleam_et_mm")

    xg_fan = np.linspace(-0.42, 1.12, 90)
    for slp_f, se_f, col_f, ls_f, lbl_f in [
        (b_nat, se_nat, PAL["canopy"], "-", f"Natural reference (+{b_nat:.2f}, ns)"),
        (b_irc, se_irc, PAL["ochre"], "-.", f"IRE ≥ 5% CSR (+{b_irc:.2f}*)"),
        (b_res, se_res, PAL["twsa"], "-", f"DOR ≥ 10% CSR (+{b_res:.2f}**)"),
        (b_irj, se_irj, PAL["hotspot"], "--", f"IRE ≥ 5% JPL (+{b_irj:.2f}***)"),
    ]:
        yf = slp_f * xg_fan
        ax_b.fill_between(xg_fan, yf - se_f * np.abs(xg_fan), yf + se_f * np.abs(xg_fan), color=col_f, alpha=0.14, lw=0, zorder=2)
        ax_b.plot(xg_fan, yf, color=col_f, linestyle=ls_f, linewidth=1.40, label=lbl_f, zorder=4)

    ax_b.text(
        0.97, 0.04,
        "861 USGS boreholes Δh:\n−1.11 m / SD** (P = 0.0066)",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.0, fontweight="bold", color="#7C181B",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#E2B9B2", "alpha": 0.94, "lw": 0.40},
    )
    ax_b.set_xlim(-0.46, 1.16)
    ax_b.set_ylim(-3.6, 11.2)
    ax_b.set_xlabel("Multi-decadal greening / ET shift (SD)")
    ax_b.set_ylabel("Epoch-local TWSA lag shift (mo / SD)")
    ax_b.set_title("Multi-decadal consumptive greening TWSA delay fan", fontsize=6.3, loc="left", pad=4)
    ax_b.legend(loc="upper left", fontsize=4.85, handlelength=1.1, labelspacing=0.12, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    add_panel_label(ax_b, "b", x=-0.18, y=1.08)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig24_Static_SpatialFE_and_MultiDecadal_TWSA_Lag_Divergence", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 25: CMIP6 10-ESM vs 7-ESM Core Bias, Phase Blunting, Separated Trajectories & Exposure Closure (a-d)
# =============================================================================
def plot_supp_fig25(logger) -> None:
    core_7 = {"BCC-CSM2-MR", "IPSL-CM6A-LR", "CNRM-CM6-1", "CNRM-ESM2-1", "CanESM5", "UKESM1-0-LL", "CESM2-WACCM"}
    df_5a_st = pd.read_csv(PHASE5_DIR / "exp5a_storage_lag_false_relief_bias.csv")
    df_5a_st = df_5a_st[~df_5a_st["model"].astype(str).str.contains("MME|Family", case=False, na=False)].copy()
    df_5a_h2 = pd.read_csv(PHASE5_DIR / "exp5a_h2_interception_fidelity.csv")
    df_5b_er = pd.read_csv(PHASE5_DIR / "exp5b_greening_baseflow_erosion.csv")
    df_5b_fl = pd.read_csv(PHASE5_DIR / "exp5b_oc_hidden_deficit_projections.csv")
    df_exp_cl = pd.read_csv(PHASE6_DIR / "phase6_exposure_accounting_closure.csv")

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.44)
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.02, 1.05], wspace=0.32)
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[0.95, 0.95, 1.05], wspace=0.38)

    # Panel a: 10-ESM Ensemble vs 7-ESM Homogeneous Core Storage Lag Bias across Regimes
    ax_a = fig.add_subplot(gs_top[0, 0])
    despine(ax_a)
    ax_a.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    sub_st = df_5a_st[df_5a_st["drought_index"] == "SPEI-3"]
    reg_a = [
        ("Reference_Natural", "Natural ref."),
        ("SnowFree_RefNat_Snow_lt_10pct", "Snow-free (<10%)"),
        ("High_Reservoir_DOR_ge_10", "High res. (DOR≥10%)"),
        ("High_Irrigation_IRE_ge_5", "High irrig. (IRE≥5%)"),
    ]
    rng = np.random.default_rng(52)
    for yi, (rk, _) in enumerate(reg_a):
        gr = sub_st[sub_st["stratum"] == rk]
        b_all = gr["bias_DT_mo"].to_numpy(dtype=float)
        b_c7 = gr[gr["model"].isin(core_7)]["bias_DT_mo"].to_numpy(dtype=float)
        q25, med10, q75 = np.percentile(b_all, [25, 50, 75])
        med7 = float(np.median(b_c7))
        ax_a.scatter(b_all, yi + rng.uniform(-0.10, 0.10, len(b_all)), s=14, color="#D8A48F", alpha=0.75, edgecolors="white", linewidths=0.3, zorder=2)
        ax_a.plot([q25, q75], [yi - 0.11, yi - 0.11], color="#B03026", linewidth=1.6, zorder=4)
        ax_a.scatter([med10], [yi - 0.11], s=28, marker="D", facecolor="#D96B43", edgecolor="white", linewidths=0.5, zorder=5, label="10-ESM median (IQR)" if yi == 0 else None)
        ax_a.scatter([med7], [yi + 0.15], s=26, marker="v", facecolor="white", edgecolor="#7C181B", linewidths=0.9, zorder=6, label="7-ESM homogeneous core" if yi == 0 else None)
        ax_a.text(med10, yi - 0.25, f"{med10:.2f} ({med7:.2f})", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color="#7C181B")
    ax_a.set_yticks(range(4))
    ax_a.set_yticklabels([r[1] for r in reg_a], fontsize=5.6)
    ax_a.invert_yaxis()
    ax_a.set_ylim(3.65, -0.68)
    ax_a.set_xlim(-4.35, 0.95)
    ax_a.set_xlabel("Modern lag bias, CMIP6 mrso − GRACE TWSA (mo)")
    ax_a.set_title("10-ESM ensemble vs. 7-ESM homogeneous core", fontsize=6.3, loc="left", pad=4)
    ax_a.legend(loc="lower left", fontsize=4.8, handletextpad=0.2)
    add_panel_label(ax_a, "a", x=-0.28, y=1.08)

    # Panel b: CMIP6 vs Observed Aridity Phase Blunting & 60.9% Subsurface Erosion
    ax_b = fig.add_subplot(gs_top[0, 1])
    despine(ax_b)
    strata_b = [("Arid_Semiarid_0.2_0.65", "Arid / semiarid"), ("Subhumid_0.65_1.0", "Subhumid"), ("Humid_ge_1.0", "Humid")]
    xb = np.arange(3, dtype=float)
    ax_b.axvspan(-0.35, 0.5, color=PAL["stone"], alpha=0.30, zorder=0)
    ax_b.axvspan(0.5, 2.35, color="#F4E7E2", alpha=0.30, zorder=0)
    ax_b.axhline(0.0, color=PAL["neutral"], lw=0.65, ls="--", zorder=1)

    h2_sp = df_5a_h2[df_5a_h2["drought_index"] == "SPEI-3"]
    obs_qb_y, obs_qb_se, obs_tw_y, obs_tw_se, cm_tr_med, cm_tr_lo, cm_tr_hi, cm_so_med = [], [], [], [], [], [], [], []
    for sk, _ in strata_b:
        rq = h2_sp[(h2_sp["source_type"] == "Observation") & (h2_sp["outcome"] == "Obs_Caravan_Qbase") & (h2_sp["aridity_stratum"] == sk)].iloc[0]
        rt = h2_sp[(h2_sp["source_type"] == "Observation") & (h2_sp["outcome"] == "Obs_GRACE_CSR_TWSA") & (h2_sp["aridity_stratum"] == sk)].iloc[0]
        obs_qb_y.append(float(rq["beta_std"]))
        obs_qb_se.append(float(rq["se_cl5"]))
        obs_tw_y.append(float(rt["beta_std"]))
        obs_tw_se.append(float(rt["se_cl5"]))
        ct_rob = h2_sp[(h2_sp["predictor"] == "CMIP6_Delta_tran_P_1_3m") & (h2_sp["outcome"] == "CMIP6_mrrob") & (h2_sp["aridity_stratum"] == sk)]["beta_std"].to_numpy()
        cm_tr_med.append(float(np.median(ct_rob)))
        q1_c, q3_c = np.percentile(ct_rob, [25, 75])
        cm_tr_lo.append(float(q1_c))
        cm_tr_hi.append(float(q3_c))
        ct_so = h2_sp[(h2_sp["predictor"] == "CMIP6_Delta_tran_P_1_3m") & (h2_sp["outcome"] == "CMIP6_mrso") & (h2_sp["aridity_stratum"] == sk)]["beta_std"].to_numpy()
        cm_so_med.append(float(np.median(ct_so)))

    ax_b.fill_between(xb - 0.05, cm_tr_lo, cm_tr_hi, color=PAL["ochre"], alpha=0.24, zorder=2)
    ax_b.plot(xb - 0.05, cm_tr_med, color="#9C5E37", lw=1.35, marker="D", markersize=3.8, markeredgecolor="white", markeredgewidth=0.45, label="CMIP6 subsurf. proxy", zorder=4)
    ax_b.plot(xb + 0.05, cm_so_med, color=PAL["hotspot"], lw=1.25, ls="--", marker="s", markersize=3.6, markeredgecolor="white", markeredgewidth=0.45, label="CMIP6 mrso", zorder=4)
    ax_b.errorbar(xb - 0.08, obs_qb_y, yerr=obs_qb_se, color=PAL["baseflow"], lw=1.35, fmt="-o", markersize=4.0, markeredgecolor="white", markeredgewidth=0.45, capsize=1.6, label="Obs. Caravan baseflow", zorder=5)
    ax_b.errorbar(xb + 0.08, obs_tw_y, yerr=obs_tw_se, color=PAL["twsa"], lw=1.35, fmt="-^", markersize=4.0, markeredgecolor="white", markeredgewidth=0.45, capsize=1.6, label="Obs. GRACE TWSA", zorder=5)

    er_585 = df_5b_er[(df_5b_er["epoch"] == "Late_2071_2100") & (df_5b_er["domain"] == "Eval2183_Reference_Natural") & (df_5b_er["scenario"] == "ssp585") & (df_5b_er["has_mrrob"] == True)]
    sh_585 = float(np.nanmedian(er_585["subsurface_share_of_ET_erosion_pct"].to_numpy(dtype=float)))
    ax_b.text(0.97, 0.04, f"2071–2100 runoff erosion:\n{sh_585:.1f}% subsurface share", transform=ax_b.transAxes, ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["baseflow"], bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "#CFD6DD", "alpha": 0.92, "lw": 0.35})
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([s[1] for s in strata_b], fontsize=5.6)
    ax_b.set_xlim(-0.38, 2.38)
    ax_b.set_ylim(-0.18, 0.44)
    ax_b.set_ylabel("H2 partitioning slope β (SD / SD)")
    ax_b.set_title("Aridity phase blunting & subsurface erosion", fontsize=6.3, loc="left", pad=4)
    ax_b.legend(loc="upper left", fontsize=4.7, handlelength=0.95, labelspacing=0.10)
    add_panel_label(ax_b, "b", x=-0.18, y=1.08)

    # Panel c (Left & Middle): Separated Transient vs Fixed-Historical Baseline Burden Trajectories + Top External Legend
    fl_el = df_5b_fl[(df_5b_fl["region"] == "Global") & (df_5b_fl["catalog_mode"] == "EpochLocal")]
    obs_base_flux = 436.03
    xe = np.array([0.0, 1.0, 2.0])
    scen_lines = [
        ("ssp585", "SPI-3", PAL["hotspot"], "-", "o", "SSP5-8.5 SPI-3"),
        ("ssp585", "SPEI-3", PAL["ochre"], "--", "D", "SSP5-8.5 SPEI-3"),
        ("ssp245", "SPI-3", PAL["baseflow"], "-", "s", "SSP2-4.5 SPI-3"),
        ("ssp245", "SPEI-3", PAL["canopy"], ":", "^", "SSP2-4.5 SPEI-3"),
    ]

    ax_c1 = fig.add_subplot(gs_bot[0, 0])
    despine(ax_c1)
    ax_c1.axhline(obs_base_flux, color=PAL["neutral"], lw=0.6, ls=":")
    ax_c1.plot([0.0, 0.0], [407.16, 464.90], color=PAL["twsa"], lw=2.3, zorder=4)
    ax_c1.scatter([0.0], [obs_base_flux], s=24, facecolor=PAL["twsa"], edgecolor="white", linewidth=0.5, zorder=6)
    for sc_k, di_k, col_k, ls_k, mk_k, lbl_k in scen_lines:
        r_mid = fl_el[(fl_el["scenario"] == sc_k) & (fl_el["drought_index"] == di_k) & (fl_el["epoch"] == "Mid_2041_2070")].iloc[0]
        r_lat = fl_el[(fl_el["scenario"] == sc_k) & (fl_el["drought_index"] == di_k) & (fl_el["epoch"] == "Late_2071_2100")].iloc[0]
        ym = [obs_base_flux, float(r_mid["oc_ratio_eploc_mme_median"]), float(r_lat["oc_ratio_eploc_mme_median"])]
        if di_k == "SPI-3":
            ax_c1.fill_between(xe, [407.16, float(r_mid["oc_ratio_eploc_q25"]), float(r_lat["oc_ratio_eploc_q25"])], [464.90, float(r_mid["oc_ratio_eploc_q75"]), float(r_lat["oc_ratio_eploc_q75"])], color=col_k, alpha=0.14, zorder=2)
        ax_c1.plot(xe, ym, color=col_k, lw=1.3, ls=ls_k, marker=mk_k, markersize=3.5, markeredgecolor="white", markeredgewidth=0.45, label=lbl_k, zorder=5)
    ax_c1.text(1.98, 534.0, "527.0", fontsize=4.8, fontweight="bold", color=PAL["hotspot"], ha="right", va="bottom")
    ax_c1.text(1.98, 496.0, "503.0", fontsize=4.8, fontweight="bold", color=PAL["baseflow"], ha="right", va="top")
    ax_c1.set_xticks(xe)
    ax_c1.set_xticklabels(["2002–24", "2041–70", "2071–00"], fontsize=5.3)
    ax_c1.set_xlim(-0.24, 2.24)
    ax_c1.set_ylim(385.0, 585.0)
    ax_c1.set_ylabel("Deficit burden (km³ yr⁻¹)")
    ax_c1.set_title("Transient (+15%–21%)", fontsize=5.8, loc="left", pad=3)
    add_panel_label(ax_c1, "c", x=-0.28, y=1.08)

    ax_c2 = fig.add_subplot(gs_bot[0, 1])
    despine(ax_c2)
    ax_c2.axhline(obs_base_flux, color=PAL["neutral"], lw=0.6, ls=":")
    ax_c2.plot([0.0, 0.0], [407.16, 464.90], color=PAL["twsa"], lw=2.3, zorder=4)
    ax_c2.scatter([0.0], [obs_base_flux], s=24, facecolor=PAL["twsa"], edgecolor="white", linewidth=0.5, zorder=6)
    for sc_k, di_k, col_k, ls_k, mk_k, _ in scen_lines:
        r_mid = fl_el[(fl_el["scenario"] == sc_k) & (fl_el["drought_index"] == di_k) & (fl_el["epoch"] == "Mid_2041_2070")].iloc[0]
        r_lat = fl_el[(fl_el["scenario"] == sc_k) & (fl_el["drought_index"] == di_k) & (fl_el["epoch"] == "Late_2071_2100")].iloc[0]
        ym = [obs_base_flux, float(r_mid["oc_ratio_fixhist_mme_median"]), float(r_lat["oc_ratio_fixhist_mme_median"])]
        if di_k == "SPI-3":
            ax_c2.fill_between(xe, [407.16, float(r_mid["oc_ratio_fixhist_q25"]), float(r_lat["oc_ratio_fixhist_q25"])], [464.90, float(r_mid["oc_ratio_fixhist_q75"]), float(r_lat["oc_ratio_fixhist_q75"])], color=col_k, alpha=0.13, zorder=2)
        ax_c2.plot(xe, ym, color=col_k, lw=1.3, ls=ls_k, marker=mk_k, markersize=3.5, markeredgecolor="white", markeredgewidth=0.45, zorder=5)
    ax_c2.text(1.98, 958.0, "941.4", fontsize=4.8, fontweight="bold", color=PAL["hotspot"], ha="right", va="bottom")
    ax_c2.text(1.98, 775.0, "827.8", fontsize=4.8, fontweight="bold", color=PAL["baseflow"], ha="right", va="top")
    ax_c2.set_xticks(xe)
    ax_c2.set_xticklabels(["2002–24", "2041–70", "2071–00"], fontsize=5.3)
    ax_c2.set_xlim(-0.24, 2.24)
    ax_c2.set_ylim(360.0, 1260.0)
    ax_c2.set_title("Fixed-hist. (+90%–116%)", fontsize=5.8, loc="left", pad=3)

    handles_c, labels_c = ax_c1.get_legend_handles_labels()
    ax_c1.legend(
        handles_c, labels_c, loc="lower left", bbox_to_anchor=(0.02, 1.14), ncol=2,
        fontsize=4.5, handlelength=1.0, handletextpad=0.22, columnspacing=0.65, labelspacing=0.10,
        frameon=True, facecolor="#F8F9FA", framealpha=0.95, edgecolor="#D5DCE2", borderpad=0.16,
    )

    # Panel d: Exact Four-Term Population Exposure Accounting Waterfall
    ax_d = fig.add_subplot(gs_bot[0, 2])
    despine(ax_d)
    r_ex585 = df_exp_cl[(df_exp_cl["ensemble"] == "Full_10ESM") & (df_exp_cl["scenario"] == "ssp585") & (df_exp_cl["epoch"] == "Late_2071_2100") & (df_exp_cl["catalog_mode"] == "EpochLocal") & (df_exp_cl["drought_index"] == "SPI-3") & (df_exp_cl["risk_definition"] == "All4734_LandPolygons_FrequencyScaled_OC")].iloc[0]
    r_ex245 = df_exp_cl[(df_exp_cl["ensemble"] == "Full_10ESM") & (df_exp_cl["scenario"] == "ssp245") & (df_exp_cl["epoch"] == "Late_2071_2100") & (df_exp_cl["catalog_mode"] == "EpochLocal") & (df_exp_cl["drought_index"] == "SPI-3") & (df_exp_cl["risk_definition"] == "All4734_LandPolygons_FrequencyScaled_OC")].iloc[0]

    b_p = float(r_ex585["baseline_pop_B"])
    en_p = float(r_ex585["gross_entrants_pop_B_median"])
    ex_p = float(r_ex585["gross_exits_pop_B_closed_at_median"])
    fu_p = float(r_ex585["future_pop_B_mme_median"])
    fu_245 = float(r_ex245["future_pop_B_mme_median"])

    wf_bars = [
        (0, 0.0, b_p, PAL["twsa"], f"{b_p:.2f}"),
        (1, b_p, en_p, PAL["hotspot"], f"+{en_p:.2f}"),
        (2, b_p + en_p - ex_p, ex_p, PAL["quickflow"], f"−{ex_p:.2f}"),
        (3, 0.0, fu_p, "#7B3F36", f"{fu_p:.2f}"),
    ]
    bw_e = 0.54
    for xi, y0_b, h_b, col_b, txt_b in wf_bars:
        ax_d.add_patch(FancyBboxPatch((xi - bw_e / 2, y0_b), bw_e, h_b, boxstyle="round,pad=0.01,rounding_size=0.08", facecolor=col_b, alpha=0.88, edgecolor="white", lw=0.45, zorder=4))
        ax_d.text(xi, y0_b + h_b + 0.14, txt_b, ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=col_b)
    ax_d.plot([0 + bw_e / 2, 1 - bw_e / 2], [b_p, b_p], color="#8C96A2", ls="--", lw=0.55)
    ax_d.plot([1 + bw_e / 2, 2 - bw_e / 2], [b_p + en_p, b_p + en_p], color="#8C96A2", ls="--", lw=0.55)
    ax_d.plot([2 + bw_e / 2, 3 - bw_e / 2], [fu_p, fu_p], color="#8C96A2", ls="--", lw=0.55)
    ax_d.scatter([3], [fu_245], s=20, marker="D", facecolor=PAL["baseflow"], edgecolor="white", linewidth=0.5, zorder=6)
    ax_d.text(1.5, 0.35, f"SSP2-4.5 net:\n{fu_245:.2f}B", ha="center", va="bottom", fontsize=4.7, fontweight="bold", color=PAL["ink"], bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "#CFD6DD", "alpha": 0.92, "lw": 0.35}, zorder=7)
    ax_d.set_xticks([0, 1, 2, 3])
    ax_d.set_xticklabels(["Base", "+In", "−Out", "Net"], fontsize=5.3)
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_ylim(0.0, 6.95)
    ax_d.set_ylabel("Exposed people (billion)")
    ax_d.set_title("Demographic exposure closure", fontsize=5.8, loc="left", pad=3)
    add_panel_label(ax_d, "d", x=-0.26, y=1.08)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig25_CMIP6_HomogeneousCore_PhaseBlunting_Trajectories_and_ExposureClosure", dpi=450, logger=logger)


def main() -> None:
    t0 = time.time()
    logger = setup_logger("plot_22_supp", "prod_05_plot_22_supplementary_figures.log")
    configure_nature_water_rc()

    for old_f in glob.glob(str(FIG_SUPP_DIR / "Supp_Fig*")):
        try:
            os.remove(old_f)
        except OSError:
            pass

    logger.info("Starting Phase 6.3: Batch-rendering all 25 Bespoke Supplementary Figures (450 DPI)...")
    for fn in [
        s18.plot_supp_fig01,
        s18.plot_supp_fig02,
        s18.plot_supp_fig03,
        s18.plot_supp_fig04,
        s18.plot_supp_fig05,
        s18.plot_supp_fig06,
        s18.plot_supp_fig07,
        s18.plot_supp_fig08,
        s18.plot_supp_fig09,
        s18.plot_supp_fig10,
        s18.plot_supp_fig11,
        s18.plot_supp_fig12,
        s18.plot_supp_fig13,
        s18.plot_supp_fig14,
        s18.plot_supp_fig15,
        s18.plot_supp_fig16,
        s18.plot_supp_fig17,
        s18.plot_supp_fig18,
        plot_supp_fig19,
        plot_supp_fig20,
        plot_supp_fig21,
        plot_supp_fig22,
        plot_supp_fig23,
        plot_supp_fig24,
        plot_supp_fig25,
    ]:
        fn(logger)

    logger.info(f"Completed all 25 Bespoke Supplementary Figures in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
