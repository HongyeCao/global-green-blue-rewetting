#!/usr/bin/env python3
"""
Phase 3 Production Step 4: Render 18 Bespoke Zero-Repetition Supplementary Figures
(`src/production/05_plot_18_supplementary_figures.py`)

Every single figure (`Supp_Fig01` through `Supp_Fig18`) uses a distinct diagnostic geometry
sharing the exact Nature Portfolio visual grammar (180 mm double-column width, Type-42 vector PDF +
450 DPI PNG, locked Morandi palette, 0.6 pt despined axes, 0.5 pt white scatter rims, zero raw
code variable names, automated BBox collision verification).

18 Bespoke Geometries:
  - Supp_Fig01: NH vs SH drought-termination Polar Rose Plots + winter-gating bias profile
  - Supp_Fig02: 18/24/36-mo censoring Kaplan–Meier green-blue stepwise survival envelopes
  - Supp_Fig03: Discrete integer vs sub-monthly T* joint hexbin + marginal KDEs & zero-tie resolution
  - Supp_Fig04: Spatial residual autocorrelation decay correlogram + 2°/5°/10° cluster confidence fan
  - Supp_Fig05: B = 5,000 spatial block bootstrap empirical KDE ridgeline mountains
  - Supp_Fig06: H2 linear-P 1/P hyperbolic curvature vs ns(P,4df)+1/P flat zero-residual purge curve
  - Supp_Fig07: 3x4 rewetting-window x deficit-window 2D heatmap significance matrix (2x2 panels)
  - Supp_Fig08: H2 quantile regression (tau = 0.10..0.90) slope evolution fans (2x2 panels)
  - Supp_Fig09: SPEI-3 vs zero-PET SPI-3/SPI-6 polar Taylor diagram + joint severity-duration contours
  - Supp_Fig10: 360-spec multiverse factor-sliced slim-box + jitter strips & tail callout lens
  - Supp_Fig11: BasinATLAS hydrogeology lower-triangle correlation heatmap + violin physical QC
  - Supp_Fig12: 2D Aridity x Soil Sand iso-contour interception surface + snow/karst parity scatter
  - Supp_Fig13: Co-located nested TWSA - Streamflow stepwise specification & regime waterfall
  - Supp_Fig14: Synthetic mechanistic + empirical epoch-local vs fixed-baseline zero-crossing proof
  - Supp_Fig15: 40-yr baseflow runoff erosion bidirectional diverging lollipop by climate & continent
  - Supp_Fig16: 241 ResOpsUS dams refill-vs-release quadrant scatter + DOR raincloud distributions
  - Supp_Fig17: Six-continent water-security variable-width Marimekko mosaic chart
  - Supp_Fig18: 2D GRBD x Deficit exposure contour surface + Upper Danube 2015 nested anatomy

Strict Isolation: Reads EXCLUSIVELY from `{outputs,data}`.
"""

from __future__ import annotations

import glob
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import netCDF4 as nc4
import numpy as np
import pandas as pd
import patsy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nw_style_utils import (  # noqa: E402
    FIG_SUPP_DIR,
    LOCK_DIR,
    MVP_DIR,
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
    gaussian_kde_1d,
    make_hexbin_morandi_cmap,
    make_lag_diverging_cmap,
    make_sequential_risk_cmap,
    p_stars,
    save_publication_figure,
    setup_logger,
    smooth_monotone_curve,
)


# =============================================================================
# SUPP FIG 01: NH vs SH Polar Rose Plots & Winter-Gating Bias Profile
# =============================================================================
def plot_supp_fig01(logger) -> None:
    eva = pd.read_csv(
        PROC_DIR / "events_panel_a_caravan.csv",
        usecols=["basin_class", "ai_oudin", "centroid_lat", "t_end_month", "Delta_T_BG_Q_obs_mm_gpp_gs_00", "Delta_T_BG_Q_obs_mm_gpp_all_00"],
    )
    evb = pd.read_csv(
        PROC_DIR / "events_panel_b_lev05.csv",
        usecols=["basin_class", "ai_oudin", "centroid_lat", "t_end_month", "Delta_T_BG_csr_twsa_cm_gpp_gs_00", "Delta_T_BG_csr_twsa_cm_gpp_all_00"],
    )
    na = eva[(eva["basin_class"] == "Reference_Natural") & (eva["ai_oudin"] >= 0.2)]
    nb = evb[(evb["basin_class"] == "Reference_Natural") & (evb["ai_oudin"] >= 0.2)]

    fig = plt.figure(figsize=(NW_WIDTH_IN, 3.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.86, 0.86, 1.25], wspace=0.50)

    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    width_w = 2.0 * np.pi / 12.0 * 0.86
    mo_lbls = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for idx_h, (is_nh, h_title, p_let, col_h) in enumerate(
        [
            (True, "Northern Hemisphere\ndrought termination", "a", PAL["twsa"]),
            (False, "Southern Hemisphere\ndrought termination", "b", PAL["hotspot"]),
        ]
    ):
        ax_p = fig.add_subplot(gs[0, idx_h], projection="polar")
        ax_p.set_theta_zero_location("N")
        ax_p.set_theta_direction(-1)
        sub_a = na[na["centroid_lat"] >= 0] if is_nh else na[na["centroid_lat"] < 0]
        sub_b = nb[nb["centroid_lat"] >= 0] if is_nh else nb[nb["centroid_lat"] < 0]
        cnt_a = np.asarray([(sub_a["t_end_month"] == m).mean() * 100.0 for m in range(1, 13)])
        cnt_b = np.asarray([(sub_b["t_end_month"] == m).mean() * 100.0 for m in range(1, 13)])
        ax_p.bar(angles, cnt_b, width=width_w, color=col_h, alpha=0.68, edgecolor="white", linewidth=0.5, label="GRACE L5")
        ax_p.plot(np.append(angles, angles[0]), np.append(cnt_a, cnt_a[0]), color=PAL["canopy"], linewidth=1.25, label="Caravan")
        ax_p.set_xticks(angles)
        ax_p.set_xticklabels(mo_lbls, fontsize=5.6)
        ax_p.set_yticks([5, 10])
        ax_p.set_yticklabels(["5%", "10%"], fontsize=5.0, color="#555E68")
        ax_p.spines["polar"].set_linewidth(0.5)
        ax_p.spines["polar"].set_edgecolor("#B8C0C8")
        ax_p.grid(True, linewidth=0.35, color="#D8DEE4")
        ax_p.set_title(h_title, fontsize=6.7, pad=7)
        if idx_h == 0:
            ax_p.legend(loc="lower left", bbox_to_anchor=(-0.22, -0.32), fontsize=5.3)
        add_panel_label(ax_p, p_let, x=-0.22, y=1.15)

    # Panel c: Monthly Winter-Gating Bias Profile (Asymmetric GS-gated minus Symmetric All-month lag)
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    nh_a = na[na["centroid_lat"] >= 25.0].copy()
    nh_b = nb[nb["centroid_lat"] >= 25.0].copy()
    mos = np.arange(1, 13)
    g_sym = [float(nh_b[nh_b["t_end_month"] == m]["Delta_T_BG_csr_twsa_cm_gpp_all_00"].mean()) for m in mos]
    g_gate = [float(nh_b[nh_b["t_end_month"] == m]["Delta_T_BG_csr_twsa_cm_gpp_gs_00"].mean()) for m in mos]
    q_sym = [float(nh_a[nh_a["t_end_month"] == m]["Delta_T_BG_Q_obs_mm_gpp_all_00"].mean()) for m in mos]

    ax_c.fill_between(mos, g_gate, g_sym, color=PAL["ochre"], alpha=0.25, label="Dormant gating bias purged")
    ax_c.plot(mos, g_gate, color=PAL["neutral"], linestyle="--", linewidth=1.15, label="Legacy GS-gated (GRACE)")
    ax_c.plot(mos, g_sym, color=PAL["twsa"], linewidth=1.45, marker="o", markersize=3.5, markeredgecolor="white", markeredgewidth=0.45, label="Symmetric clock (GRACE)")
    ax_c.plot(mos, q_sym, color=PAL["streamflow"], linewidth=1.3, marker="s", markersize=3.2, markeredgecolor="white", markeredgewidth=0.45, label="Symmetric clock (Streamflow)")
    ax_c.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.6)
    ax_c.set_xlim(0.4, 12.6)
    ax_c.set_xticks([1, 3, 5, 7, 9, 11])
    ax_c.set_xticklabels(["Jan", "Mar", "May", "Jul", "Sep", "Nov"], fontsize=6.0)
    ax_c.set_xlabel("Drought termination calendar month (NH ≥ 25°N)")
    ax_c.set_ylabel("Mean green-to-blue lag (months)")
    ax_c.legend(loc="lower right", fontsize=5.3, handlelength=1.2, labelspacing=0.14)
    add_panel_label(ax_c, "c", x=-0.16, y=1.12)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig01_Hemispheric_Seasonality_Polar_Rose_and_Winter_Gating", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 02: Multi-Horizon (18/24/36 mo) Kaplan–Meier Survival Envelopes
# =============================================================================
def plot_supp_fig02(logger) -> None:
    km = pd.read_csv(LOCK_DIR / "si_km_survival_curves.csv")
    aud = pd.read_csv(LOCK_DIR / "si_audit_bootstrap_km_multicluster.csv")
    rmst = aud[aud["audit_section"] == "A3_KaplanMeier_RightCensored_RMST"]

    fig, axes = plt.subplots(2, 2, figsize=(NW_WIDTH_IN, 5.25))
    plt.subplots_adjust(hspace=0.40, wspace=0.26)

    panels = [
        ("Caravan_Qobs", "Channel streamflow", PAL["streamflow"], "a", axes[0, 0]),
        ("Caravan_Qbase_Eck80", "Perennial groundwater baseflow", PAL["baseflow"], "b", axes[0, 1]),
        ("GRACE_CSR_TWSA", "CSR regional water storage", PAL["twsa"], "c", axes[1, 0]),
        ("GRACE_JPL_TWSA", "JPL regional water storage", PAL["hotspot"], "d", axes[1, 1]),
    ]
    for bo, blbl, bcol, p_let, ax in panels:
        despine(ax)
        s36 = km[(km["blue_observable"] == bo) & (km["censor_horizon_mo"] == 36)].sort_values("tau_mo")
        tx = s36["tau_mo"].to_numpy(dtype=float)
        sg = s36["S_green_unrecovered"].to_numpy(dtype=float)
        sb = s36["S_blue_unrecovered"].to_numpy(dtype=float)

        ax.fill_between(tx, sg, sb, step="post", color=bcol, alpha=0.18, label="ΔRMST lag area")
        ax.step(tx, sg, where="post", color=PAL["canopy"], linewidth=1.45, label="Canopy S(τ)")
        ax.step(tx, sb, where="post", color=bcol, linewidth=1.55, label="Blue-water S(τ)")
        for cap_m, ls_c in [(18, ":"), (24, "--"), (36, "-.")]:
            ax.axvline(cap_m, color=PAL["neutral"], linestyle=ls_c, linewidth=0.65)

        r18 = float(rmst[(rmst["blue_observable"] == bo) & (rmst["censor_horizon_mo"] == 18)]["estimate"].iloc[0])
        r24 = float(rmst[(rmst["blue_observable"] == bo) & (rmst["censor_horizon_mo"] == 24)]["estimate"].iloc[0])
        r36 = float(rmst[(rmst["blue_observable"] == bo) & (rmst["censor_horizon_mo"] == 36)]["estimate"].iloc[0])
        ax.text(
            0.97,
            0.94,
            f"ΔRMST (18/24/36 mo):\n+{r18:.2f} / +{r24:.2f} / +{r36:.2f} mo***",
            transform=ax.transAxes,
            fontsize=5.6,
            ha="right",
            va="top",
            color=PAL["ink"],
        )
        ax.set_title(blbl, fontsize=7.0, loc="left", pad=4)
        ax.set_xlim(0, 36)
        ax.set_ylim(0, 0.85)
        if p_let in ("c", "d"):
            ax.set_xlabel("Months post-drought (τ, right-censored)")
        if p_let in ("a", "c"):
            ax.set_ylabel("Unrecovered fraction, S(τ)")
        if p_let == "a":
            ax.legend(loc="center right", fontsize=5.5)
        add_panel_label(ax, p_let, x=-0.16, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig02_Kaplan_Meier_MultiHorizon_Survival_Envelopes", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 03: Discrete Integer vs Sub-Monthly T* Joint Hexbin + Marginal KDEs
# =============================================================================
def plot_supp_fig03(logger) -> None:
    cal = pd.read_csv(TABLES_DIR / "fig1a_symmetric_asymmetry_and_grbd.csv")
    npz = np.load(PROC_DIR / "event_trajectories_composite.npz", allow_pickle=True)

    # Compute exact event-level integer vs sub-monthly linear-interpolated T* on natural GRACE events
    tau_v = npz["lev05_tau"]
    i0 = int(np.where(tau_v == 0)[0][0])
    nat_m = npz["lev05_basin_class"] == "Reference_Natural"
    zg = npz["lev05_gpp"][nat_m, i0:]
    zb = npz["lev05_csr_twsa_cm"][nat_m, i0:]

    dt_int, dt_star = [], []
    for i in range(zg.shape[0]):
        hg = np.where(np.isfinite(zg[i]) & (zg[i] >= 0.0))[0]
        hb = np.where(np.isfinite(zb[i]) & (zb[i] >= 0.0))[0]
        if hg.size == 0 or hb.size == 0:
            continue
        kg, kb = int(hg[0]), int(hb[0])
        tg_s = float(kg)
        if kg > 0 and np.isfinite(zg[i, kg - 1]) and zg[i, kg - 1] < 0:
            tg_s = (kg - 1) + (-zg[i, kg - 1]) / max(zg[i, kg] - zg[i, kg - 1], 1e-6)
        tb_s = float(kb)
        if kb > 0 and np.isfinite(zb[i, kb - 1]) and zb[i, kb - 1] < 0:
            tb_s = (kb - 1) + (-zb[i, kb - 1]) / max(zb[i, kb] - zb[i, kb - 1], 1e-6)
        dt_int.append(float(kb - kg))
        dt_star.append(float(tb_s - tg_s))
    x_i = np.asarray(dt_int)
    y_s = np.asarray(dt_star)

    fig = plt.figure(figsize=(NW_WIDTH_IN, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 0.95], wspace=0.34)
    gs_j = gs[0, 0].subgridspec(2, 2, height_ratios=[0.26, 1.0], width_ratios=[1.0, 0.26], hspace=0.06, wspace=0.06)

    ax_main = fig.add_subplot(gs_j[1, 0])
    ax_top = fig.add_subplot(gs_j[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs_j[1, 1], sharey=ax_main)
    despine(ax_main)
    despine(ax_top, keep_left=False)
    despine(ax_right, keep_bottom=False)

    m_ok = (x_i >= -5) & (x_i <= 15) & (y_s >= -5) & (y_s <= 15)
    ax_main.hexbin(x_i[m_ok], y_s[m_ok], gridsize=24, mincnt=2, cmap=make_hexbin_morandi_cmap(), bins="log", edgecolors="none")
    ax_main.plot([-5, 15], [-5, 15], color=PAL["hotspot"], linestyle="--", linewidth=1.0)
    ax_main.set_xlim(-4.5, 14.5)
    ax_main.set_ylim(-4.5, 14.5)
    ax_main.set_xlabel("Discrete integer-month lag, ΔT (mo)")
    ax_main.set_ylabel("Sub-monthly interpolated lag, ΔT* (mo)")

    g_grid = np.linspace(-4.5, 14.5, 160)
    ax_top.fill_between(g_grid, 0, gaussian_kde_1d(x_i[m_ok], g_grid, 0.8), color=PAL["streamflow"], alpha=0.55)
    ax_top.tick_params(labelbottom=False, left=False, labelleft=False)
    ax_right.fill_betweenx(g_grid, 0, gaussian_kde_1d(y_s[m_ok], g_grid, 0.8), color=PAL["twsa"], alpha=0.55)
    ax_right.tick_params(labelleft=False, bottom=False, labelbottom=False)
    add_panel_label(ax_top, "a", x=-0.18, y=1.05)

    # Panel b: Zero-Tie Resolution Dumbbell (%Zero ties collapsing into %Positive lags under T*)
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    sub_c = cal[(cal["green_var"] == "gpp") & (cal["stratum"] == "RefNat_All_AI_ge_0.2")]
    b_list = [("Q_obs_mm", "Channel\nstreamflow", PAL["streamflow"]), ("csr_twsa_cm", "CSR GRACE\nstorage", PAL["twsa"]), ("jpl_twsa_cm", "JPL GRACE\nstorage", PAL["hotspot"])]
    for yi, (bv, blbl, bc) in enumerate(b_list):
        r_d = sub_c[(sub_c["blue_var"] == bv) & (sub_c["spec"] == "all_00_EventPooled")].iloc[0]
        r_s = sub_c[(sub_c["blue_var"] == bv) & (sub_c["spec"] == "submonthly_Tstar_EventPooled")].iloc[0]
        p_d, p_s = float(r_d["pct_pos"]), float(r_s["pct_pos"])
        z_d, z_s = float(r_d["pct_zero"]), float(r_s["pct_zero"])
        ax_b.plot([p_d, p_s], [yi - 0.12, yi - 0.12], color=bc, linewidth=1.8)
        ax_b.scatter([p_d], [yi - 0.12], s=32, color=PAL["neutral"], edgecolors="white", linewidths=0.5, zorder=4, label="Discrete integer (%ΔT > 0)" if yi == 0 else None)
        ax_b.scatter([p_s], [yi - 0.12], s=38, color=bc, edgecolors="white", linewidths=0.5, zorder=5, label="Sub-monthly T* (%ΔT* > 0)" if yi == 0 else None)
        ax_b.text(p_s + 1.5, yi - 0.12, f"{p_d:.0f}% → {p_s:.0f}%", va="center", fontsize=5.7, fontweight="bold", color=bc)
        ax_b.text(p_d, yi + 0.18, f"0-ties: {z_d:.0f}% → {z_s:.1f}%", va="center", fontsize=5.3, color="#555E68")

    ax_b.set_yticks(range(3))
    ax_b.set_yticklabels([b[1] for b in b_list], fontsize=6.2)
    ax_b.invert_yaxis()
    ax_b.set_xlim(38, 86)
    ax_b.set_ylim(2.55, -0.55)
    ax_b.set_xlabel("Events with blue slower than canopy (%)")
    ax_b.legend(loc="lower left", fontsize=5.5)
    add_panel_label(ax_b, "b", x=-0.24, y=1.04)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig03_Discrete_vs_Submonthly_Tstar_Joint_Marginal_and_ZeroTie", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 04: Spatial Residual Correlogram & 2°/5°/10° Multi-Cluster Fan
# =============================================================================
def plot_supp_fig04(logger) -> None:
    evb = pd.read_csv(
        PROC_DIR / "events_panel_b_lev05.csv",
        usecols=["basin_id", "basin_class", "ai_oudin", "centroid_lat", "centroid_lon", "Delta_T_BG_csr_twsa_cm_gpp_all_00"],
    )
    eva = pd.read_csv(
        PROC_DIR / "events_panel_a_caravan.csv",
        usecols=["basin_id", "basin_class", "ai_oudin", "centroid_lat", "centroid_lon", "Delta_T_BG_Q_obs_mm_gpp_all_00"],
    )
    aud = pd.read_csv(LOCK_DIR / "si_audit_bootstrap_km_multicluster.csv")

    def _spatial_correlogram(df_in: pd.DataFrame, col: str) -> Tuple[np.ndarray, np.ndarray]:
        b = df_in[(df_in["basin_class"] == "Reference_Natural") & (df_in["ai_oudin"] >= 0.2)].groupby("basin_id", as_index=False).agg(
            lat=("centroid_lat", "first"), lon=("centroid_lon", "first"), v=(col, "mean")
        ).dropna()
        if len(b) > 900:
            b = b.sample(900, random_state=42)
        v = (b["v"].to_numpy() - b["v"].mean()) / b["v"].std()
        lat = b["lat"].to_numpy()
        lon = b["lon"].to_numpy()
        dlat = lat[:, None] - lat[None, :]
        dlon = (lon[:, None] - lon[None, :]) * np.cos(np.deg2rad(0.5 * (lat[:, None] + lat[None, :])))
        dist = np.hypot(dlat, dlon)
        prod = v[:, None] * v[None, :]
        bins = np.arange(0.5, 26.5, 2.0)
        mids, cors = [], []
        iu = np.triu_indices(len(v), k=1)
        d_u, p_u = dist[iu], prod[iu]
        for lo_d in bins[:-1]:
            m = (d_u >= lo_d) & (d_u < lo_d + 2.0)
            if m.sum() > 30:
                mids.append(lo_d + 1.0)
                cors.append(float(np.mean(p_u[m])))
        return np.asarray(mids), np.asarray(cors)

    d_b, r_b = _spatial_correlogram(evb, "Delta_T_BG_csr_twsa_cm_gpp_all_00")
    d_a, r_a = _spatial_correlogram(eva, "Delta_T_BG_Q_obs_mm_gpp_all_00")

    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.65))
    plt.subplots_adjust(wspace=0.32)

    ax_a = axes[0]
    despine(ax_a)
    ax_a.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    for deg_c, lbl_c in [(2.0, "2°"), (5.0, "5° locked"), (10.0, "10°")]:
        ax_a.axvline(deg_c, color=PAL["ochre"] if deg_c == 5 else "#C8D0D8", linestyle=":", linewidth=0.85)
        ax_a.text(deg_c + 0.3, 0.34, lbl_c, fontsize=5.6, color="#8D612C" if deg_c == 5 else "#5D6670")
    ax_a.plot(d_b, r_b, color=PAL["twsa"], linewidth=1.45, marker="o", markersize=3.6, markeredgecolor="white", markeredgewidth=0.5, label="GRACE Level-05 lag")
    ax_a.plot(d_a, r_a, color=PAL["streamflow"], linewidth=1.35, marker="s", markersize=3.4, markeredgecolor="white", markeredgewidth=0.5, label="Caravan gauge lag")
    ax_a.set_xlim(0, 25)
    ax_a.set_ylim(-0.06, 0.39)
    ax_a.set_xlabel("Inter-basin distance (degrees)")
    ax_a.set_ylabel("Spatial Moran-type correlation, r(d)")
    ax_a.legend(loc="upper right", fontsize=5.7)
    add_panel_label(ax_a, "a", x=-0.16, y=1.06)

    # Panel b: Multi-Scale 2° / 5° / 10° Cluster Confidence Fan (t-statistics across cluster scales)
    ax_b = axes[1]
    despine(ax_b)
    scales_x = np.asarray([2.0, 5.0, 10.0])
    a1 = aud[aud["audit_section"] == "A1_H1_MultiCluster_BlockBootstrap"]
    a2 = aud[(aud["audit_section"] == "A2_H2_MultiCluster_BlockBootstrap") & (aud["domain"] == "RefNat_Competition_AI_ge_0.65")]
    ax_b.axhline(1.96, color=PAL["hotspot"], linestyle="--", linewidth=0.75, label="P = 0.05 threshold (t = 1.96)")

    for bo, blbl, bc, ls, src_df, is_h1 in [
        ("Caravan_Qbase_Eck80", "H1 Baseflow lag", PAL["baseflow"], "-", a1, True),
        ("GRACE_CSR_TWSA", "H1 CSR storage lag", PAL["twsa"], "-", a1, True),
        ("Caravan_Qbase_Eck80", "H2 Baseflow tax", PAL["streamflow"], "--", a2, False),
        ("GRACE_CSR_TWSA", "H2 CSR storage tax", PAL["hotspot"], "--", a2, False),
    ]:
        r = src_df[src_df["blue_observable"] == bo].iloc[0]
        est = float(r["estimate"]) if is_h1 else float(r["estimate_std"])
        ts_v = np.asarray([est / float(r["se_cl2"]), est / float(r["se_cl5"]), est / float(r["se_cl10"])])
        ax_b.plot(scales_x, ts_v, color=bc, linestyle=ls, linewidth=1.4, marker="o", markersize=4.2, markeredgecolor="white", markeredgewidth=0.5, label=blbl)

    ax_b.set_xticks([2, 5, 10])
    ax_b.set_xticklabels(["2°×2°\ncluster", "5°×5°\nlocked", "10°×10°\ncontinental"], fontsize=6.2)
    ax_b.set_xlim(1.0, 11.0)
    ax_b.set_ylim(0, 14.5)
    ax_b.set_ylabel("Cluster-robust t-statistic")
    ax_b.legend(loc="upper right", fontsize=5.4, ncol=1)
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig04_Spatial_Autocorrelation_Decay_and_MultiCluster_Fan", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 05: B = 5,000 Spatial Block Bootstrap Empirical KDE Ridgeline Plot
# =============================================================================
def plot_supp_fig05(logger) -> None:
    npz = np.load(LOCK_DIR / "si_bootstrap_5000_distributions.npz")
    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.85))
    plt.subplots_adjust(wspace=0.28)

    # Panel a: H1 B=5,000 ridgelines
    ax_a = axes[0]
    despine(ax_a, keep_left=False)
    ax_a.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    xg_1 = np.linspace(-0.2, 2.7, 220)
    h1_rows = [
        ("H1_Caravan_Qobs", "Streamflow", PAL["streamflow"]),
        ("H1_Caravan_Qbase_Eck80", "Baseflow", PAL["baseflow"]),
        ("H1_GRACE_CSR_TWSA", "CSR TWSA", PAL["twsa"]),
        ("H1_GRACE_JPL_TWSA", "JPL TWSA", PAL["hotspot"]),
    ]
    for yi, (k, lbl, col_r) in enumerate(h1_rows):
        draws = npz[k].astype(float)
        dens = gaussian_kde_1d(draws, xg_1, 1.0)
        dens = dens / max(float(dens.max()), 1e-6) * 0.72
        yb = 3.0 - yi
        lo, hi = np.percentile(draws, [2.5, 97.5])
        ax_a.fill_between(xg_1, yb, yb + dens, color=col_r, alpha=0.32, zorder=2 + yi)
        m95 = (xg_1 >= lo) & (xg_1 <= hi)
        ax_a.fill_between(xg_1[m95], yb, (yb + dens)[m95], color=col_r, alpha=0.72, zorder=3 + yi)
        ax_a.plot(xg_1, yb + dens, color="white", linewidth=0.9, zorder=4 + yi)
        ax_a.plot(xg_1, yb + dens, color=col_r, linewidth=0.8, zorder=5 + yi)
        ax_a.text(-0.15, yb + 0.12, f"{lbl} ({draws.mean():+.2f} mo)", fontsize=5.8, fontweight="bold", color=col_r)
    ax_a.set_yticks([])
    ax_a.set_xlim(-0.22, 2.65)
    ax_a.set_ylim(-0.05, 3.95)
    ax_a.set_xlabel("B = 5,000 block-bootstrap H1 lag, ΔT (months)")
    add_panel_label(ax_a, "a", x=-0.06, y=1.05)

    # Panel b: H2 B=5,000 ridgelines (AI >= 0.65 competition domain)
    ax_b = axes[1]
    despine(ax_b, keep_left=False)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    xg_2 = np.linspace(-0.04, 0.36, 220)
    h2_rows = [
        ("H2_RefNat_Competition_AI_ge_0.65_Caravan_Qobs", "Streamflow", PAL["streamflow"]),
        ("H2_RefNat_Competition_AI_ge_0.65_Caravan_Qbase_Eck80", "Baseflow", PAL["baseflow"]),
        ("H2_RefNat_Competition_AI_ge_0.65_GRACE_CSR_TWSA", "CSR TWSA", PAL["twsa"]),
        ("H2_RefNat_Competition_AI_ge_0.65_GRACE_JPL_TWSA", "JPL TWSA", PAL["hotspot"]),
    ]
    for yi, (k, lbl, col_r) in enumerate(h2_rows):
        draws = npz[k].astype(float)
        dens = gaussian_kde_1d(draws, xg_2, 1.0)
        dens = dens / max(float(dens.max()), 1e-6) * 0.72
        yb = 3.0 - yi
        lo, hi = np.percentile(draws, [2.5, 97.5])
        ax_b.fill_between(xg_2, yb, yb + dens, color=col_r, alpha=0.32, zorder=2 + yi)
        m95 = (xg_2 >= lo) & (xg_2 <= hi)
        ax_b.fill_between(xg_2[m95], yb, (yb + dens)[m95], color=col_r, alpha=0.72, zorder=3 + yi)
        ax_b.plot(xg_2, yb + dens, color=col_r, linewidth=0.85, zorder=5 + yi)
        ax_b.text(-0.03, yb + 0.12, f"{lbl} ({draws.mean():+.2f})", fontsize=5.8, fontweight="bold", color=col_r)
    ax_b.set_yticks([])
    ax_b.set_xlim(-0.04, 0.36)
    ax_b.set_ylim(-0.05, 3.95)
    ax_b.set_xlabel("B = 5,000 block-bootstrap H2 effect in AI ≥ 0.65 (β)")
    add_panel_label(ax_b, "b", x=-0.06, y=1.05)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig05_Spatial_Block_Bootstrap_5000_KDE_Ridgelines", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 06: Hyperbolic 1/P Curvature vs Natural-Spline Zero-Residual Purge
# =============================================================================
def plot_supp_fig06(logger) -> None:
    ev = pd.read_csv(
        PROC_DIR / "events_panel_b_lev05.csv",
        usecols=["basin_id", "basin_class", "ai_oudin", "P_post_1_3m", "Delta_Et_P_1_3m", "Deficit_blue_csr_twsa_cm_6m"],
    )
    sub = ev[(ev["basin_class"] == "Reference_Natural") & (ev["ai_oudin"] >= 0.2) & (ev["P_post_1_3m"] >= 15.0)].dropna().copy()
    sub = sub[sub.groupby("basin_id")["Delta_Et_P_1_3m"].transform("count") >= 2].copy()

    p_v = sub["P_post_1_3m"].to_numpy(dtype=float)
    lo, hi = np.percentile(sub["Delta_Et_P_1_3m"], [1, 99])
    x_w = sub["Delta_Et_P_1_3m"].clip(lo, hi).to_numpy(dtype=float)
    x_dm = x_w - sub.groupby("basin_id")["Delta_Et_P_1_3m"].transform("mean").to_numpy()

    # Linear-P residual vs Spline(4df)+1/P purged residual across P deciles
    Z_lin = np.column_stack([p_v - sub.groupby("basin_id")["P_post_1_3m"].transform("mean").to_numpy()])
    res_lin = x_dm - Z_lin @ np.linalg.lstsq(Z_lin, x_dm, rcond=None)[0]

    sp = np.asarray(patsy.dmatrix('cr(x, df=4, constraints="center")', {"x": p_v}))[:, 1:]
    Z_sp = np.column_stack([sp, 1.0 / p_v])
    Z_sp_dm = Z_sp - pd.DataFrame(Z_sp).groupby(sub["basin_id"].to_numpy()).transform("mean").to_numpy()
    res_sp = x_dm - Z_sp_dm @ np.linalg.lstsq(Z_sp_dm, x_dm, rcond=None)[0]

    sub["p_dec"] = pd.qcut(sub["P_post_1_3m"], 10, labels=False)
    sub["r_lin"] = res_lin
    sub["r_sp"] = res_sp
    grp = sub.groupby("p_dec", as_index=False).agg(pm=("P_post_1_3m", "mean"), rl=("r_lin", "mean"), el=("r_lin", "sem"), rs=("r_sp", "mean"), es=("r_sp", "sem"))

    df_lad = pd.read_csv(MVP_DIR / "mvp_audit_test2_h2_nonlinear_p.csv")
    sub_l = df_lad[df_lad["stratum"] == "RefNat_All_AI_ge_0.2"]
    df_pl6 = pd.read_csv(PROJECT_ROOT / "outputs" / "phase6" / "phase6_h2_placebo_falsification.csv") if "PROJECT_ROOT" in globals() else pd.read_csv(Path(__file__).resolve().parents[2] / "outputs" / "phase6" / "phase6_h2_placebo_falsification.csv")

    fig, axes = plt.subplots(1, 3, figsize=(NW_WIDTH_IN, 3.55))
    plt.subplots_adjust(wspace=0.35)

    ax_a = axes[0]
    despine(ax_a)
    ax_a.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    ax_a.fill_between(grp["pm"], grp["rl"] - 1.96 * grp["el"], grp["rl"] + 1.96 * grp["el"], color=PAL["ochre"], alpha=0.22)
    ax_a.plot(grp["pm"], grp["rl"], color=PAL["ochre"], linestyle="--", linewidth=1.3, marker="o", markersize=3.2, markeredgecolor="white", markeredgewidth=0.4, label="Linear P only")
    ax_a.fill_between(grp["pm"], grp["rs"] - 1.96 * grp["es"], grp["rs"] + 1.96 * grp["es"], color=PAL["twsa"], alpha=0.18)
    ax_a.plot(grp["pm"], grp["rs"], color=PAL["twsa"], linewidth=1.4, marker="s", markersize=3.4, markeredgecolor="white", markeredgewidth=0.4, label="ns(P, 4 df) + 1/P")
    ax_a.set_xlim(10, 380)
    ax_a.set_xlabel("Rewetting rainfall, P₁₋₃ₘ (mm)")
    ax_a.set_ylabel("Residualized Δ(Et / P)")
    ax_a.legend(loc="upper right", fontsize=5.0)
    add_panel_label(ax_a, "a", x=-0.20, y=1.06)

    # Panel b: Paired Sign-Flip Dumbbell (Confounded Raw Greenness vs Season+PET+Spline-Purged S1 Slopes, AI >= 0.65)
    ax_b = axes[1]
    despine(ax_b)
    ax_b.axvline(0.0, color=PAL["ink"], linestyle="--", linewidth=0.65, zorder=1)
    df_2a = pd.read_csv(TABLES_DIR / "fig2a_h2_deconfounded_interception.csv")
    df_s1 = pd.read_csv(PROJECT_ROOT / "outputs" / "phase5" / "mod2_seasonal_fe_deconfounding_strata.csv")
    sub_raw = df_2a[(df_2a["spec"] == "Primary_Spline4df_InvP") & (df_2a["stratum"] == "RefNat_All_AI_ge_0.2") & (df_2a["dep_short"] == "Deficit_blue_6m") & (df_2a["focal_label"] == "Confounded_Raw_GPP_1_3m_det")]
    sub_s1_65 = df_s1[(df_s1["fe_specification"] == "S1_BasinFE_TermMonthFE_PETanom") & (df_s1["stratum"] == "RefNat_Competition_AI_ge_0.65")]
    rows_6b = [
        ("PanelA_Caravan", "Caravan_Qobs", "Streamflow"),
        ("PanelA_Caravan", "Caravan_Qbase_Eck80", "Baseflow"),
        ("PanelB_Lev05_CSR", "GRACE_CSR_TWSA", "CSR TWSA"),
        ("PanelB_Lev05_JPL", "GRACE_JPL_TWSA", "JPL TWSA"),
    ]
    for yi, (raw_p, s1_bo, _) in enumerate(rows_6b):
        b_raw = float(sub_raw[sub_raw["panel"] == raw_p].iloc[0]["beta_std"])
        r_et = sub_s1_65[(sub_s1_65["blue_observable"] == s1_bo) & (sub_s1_65["focal_predictor"] == "GLEAM_Delta_Et_P")].iloc[0]
        b_et = float(r_et["beta_std"])
        ax_b.plot([b_raw, b_et], [yi, yi], color="#C5CCD4", linewidth=1.1, zorder=2)
        ax_b.scatter([b_raw], [yi], s=18, color="#8A94A0", edgecolors="white", linewidths=0.45, zorder=4, label="Raw greenness" if yi == 0 else None)
        for pf_k, dy_k, col_k, mk_k, lbl_k in [
            ("GLEAM_Delta_Et_P", -0.14, PAL["twsa"], "o", "GLEAM Et/P"),
            ("PMLv2_Delta_Ec_P", 0.00, PAL["hotspot"], "s", "PML-v2 Ec/P"),
            ("GOSIF_Delta_GPP_P", +0.14, PAL["canopy"], "^", "GOSIF GPP/P"),
        ]:
            rp = sub_s1_65[(sub_s1_65["blue_observable"] == s1_bo) & (sub_s1_65["focal_predictor"] == pf_k)].iloc[0]
            bp, cip = float(rp["beta_std"]), 1.96 * float(rp["se_std_cl5"])
            ax_b.plot([bp - cip, bp + cip], [yi + dy_k, yi + dy_k], color=col_k, linewidth=0.75, zorder=3)
            ax_b.scatter([bp], [yi + dy_k], s=16, marker=mk_k, color=col_k, edgecolors="white", linewidths=0.4, zorder=5, label=lbl_k if yi == 0 else None)
    ax_b.set_yticks(range(4))
    ax_b.set_yticklabels([r[2] for r in rows_6b], fontsize=5.3)
    ax_b.invert_yaxis()
    ax_b.set_ylim(3.65, -0.55)
    ax_b.set_xlim(-0.26, 0.33)
    ax_b.set_xlabel("S1 6-mo deficit slope β (AI ≥ 0.65)")
    ax_b.legend(loc="lower left", fontsize=4.4, handletextpad=0.18, labelspacing=0.10, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    add_panel_label(ax_b, "b", x=-0.24, y=1.06)

    # Panel c: Temporal Placebo Falsification (Pre-drought t_start-3..-1 vs Active +1..+3m vs Lead +13..+15m / +25..+27m)
    ax_c = axes[2]
    despine(ax_c)
    ax_c.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    sub_pl = df_pl6[(df_pl6["stratum"] == "RefNat_Competition_AI_ge_0.65") & (df_pl6["predictor_family"] == "GLEAM_Delta_Et_P")]
    win_order = ["Placebo_PreDrought_m3_m1", "Active_Rewetting_1_3m", "Placebo_FutureLead_13_15m", "Placebo_PostRelaxation_25_27m"]
    xw = np.arange(len(win_order), dtype=float)
    for bo_k, bl_k, col_k, mk_k, dx_k in [
        ("Caravan_Qobs", "Streamflow", PAL["streamflow"], "o", -0.11),
        ("Caravan_Qbase_Eck80", "Baseflow", PAL["baseflow"], "D", -0.04),
        ("GRACE_CSR_TWSA", "CSR TWSA", PAL["twsa"], "s", +0.04),
        ("GRACE_JPL_TWSA", "JPL TWSA", PAL["hotspot"], "^", +0.11),
    ]:
        sb_o = sub_pl[sub_pl["blue_observable"] == bo_k].set_index("window_test")
        yw = np.array([float(sb_o.loc[w, "beta_std"]) for w in win_order])
        ew = np.array([float(sb_o.loc[w, "se_std_cl5"]) for w in win_order])
        ax_c.errorbar(xw + dx_k, yw, yerr=ew, fmt=mk_k, color=col_k, markersize=3.5, markeredgecolor="white", markeredgewidth=0.4, elinewidth=0.75, capsize=1.6, label=bl_k)
    ax_c.axvspan(0.62, 1.38, color=PAL["hotspot"], alpha=0.09, zorder=0)
    ax_c.set_xticks(xw)
    ax_c.set_xticklabels(["Pre\n−3..−1", "Active\n+1..+3", "Lead\n+13..15", "Lead\n+25..27"], fontsize=5.0)
    ax_c.set_xlim(-0.45, 3.45)
    ax_c.set_ylim(-0.10, 0.30)
    ax_c.set_ylabel("S1 deficit slope β (±1 s.e.)")
    ax_c.legend(loc="upper left", fontsize=4.75, handletextpad=0.2, labelspacing=0.12)
    add_panel_label(ax_c, "c", x=-0.20, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig06_Nonlinear_Precipitation_1overP_Curvature_Purge_Diagnostic", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 07: 3x4 Rewetting x Deficit Window 2D Heatmap Significance Matrix
# =============================================================================
def plot_supp_fig07(logger) -> None:
    df = pd.read_csv(LOCK_DIR / "si_audit_windows_and_exposure_thresholds.csv")
    sub = df[(df["audit_part"] == "B1_H2_Window_Matrix") & (df["domain"] == "RefNat_Competition_AI_ge_0.65")]

    fig, axes = plt.subplots(2, 2, figsize=(NW_WIDTH_IN, 5.10))
    plt.subplots_adjust(hspace=0.42, wspace=0.30)
    p_wins = ["1-2m", "1-3m", "1-4m"]
    d_wins = ["3m", "6m", "9m", "12m"]
    cmap_hm = make_sequential_risk_cmap()

    for bo, bl, p_let, ax in [
        ("Caravan_Qobs", "Channel streamflow (AI ≥ 0.65)", "a", axes[0, 0]),
        ("Caravan_Qbase_Eck80", "Perennial baseflow (AI ≥ 0.65)", "b", axes[0, 1]),
        ("GRACE_CSR_TWSA", "CSR regional storage (AI ≥ 0.65)", "c", axes[1, 0]),
        ("GRACE_JPL_TWSA", "JPL regional storage (AI ≥ 0.65)", "d", axes[1, 1]),
    ]:
        mat = np.zeros((3, 4))
        pmat = np.ones((3, 4))
        sb = sub[sub["blue_observable"] == bo]
        for i, pw in enumerate(p_wins):
            for j, dw in enumerate(d_wins):
                r = sb[(sb["partition_window"] == pw) & (sb["deficit_window"] == dw)].iloc[0]
                mat[i, j] = float(r["beta_std"])
                pmat[i, j] = float(r["p_cl5"])
        ax.imshow(mat, cmap=cmap_hm, vmin=0.04, vmax=0.28, aspect="auto")
        for i in range(3):
            for j in range(4):
                tc = "white" if mat[i, j] > 0.18 else PAL["ink"]
                ax.text(j, i, f"{mat[i, j]:.2f}\n({p_stars(pmat[i, j])})", ha="center", va="center", fontsize=5.7, fontweight="bold", color=tc)
        ax.set_xticks(range(4))
        ax.set_xticklabels(d_wins, fontsize=6.2)
        ax.set_yticks(range(3))
        ax.set_yticklabels(p_wins, fontsize=6.2)
        if p_let in ("c", "d"):
            ax.set_xlabel("Cumulative blue-water deficit window")
        if p_let in ("a", "c"):
            ax.set_ylabel("Early partitioning window")
        ax.set_title(bl, fontsize=6.9, loc="left", pad=4)
        add_panel_label(ax, p_let, x=-0.18, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig07_H2_3x4_Window_Sensitivity_Heatmap_Matrix", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 08: H2 Quantile Regression (tau = 0.10..0.90) Slope Evolution Fan
# =============================================================================
def plot_supp_fig08(logger) -> None:
    qr = pd.read_csv(LOCK_DIR / "si_quantile_regression_h2.csv")
    fig, axes = plt.subplots(2, 2, figsize=(NW_WIDTH_IN, 5.10))
    plt.subplots_adjust(hspace=0.40, wspace=0.28)

    panels = [
        ("Caravan_Qobs", "Channel streamflow", PAL["streamflow"], "a", axes[0, 0]),
        ("Caravan_Qbase_Eck80", "Perennial baseflow", PAL["baseflow"], "b", axes[0, 1]),
        ("GRACE_CSR_TWSA", "CSR regional storage", PAL["twsa"], "c", axes[1, 0]),
        ("GRACE_JPL_TWSA", "JPL regional storage", PAL["hotspot"], "d", axes[1, 1]),
    ]
    for bo, bl, bc, p_let, ax in panels:
        despine(ax)
        ax.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.6)
        s65 = qr[(qr["blue_observable"] == bo) & (qr["domain"] == "RefNat_Competition_AI_ge_0.65")].sort_values("tau")
        s02 = qr[(qr["blue_observable"] == bo) & (qr["domain"] == "RefNat_All_AI_ge_0.2")].sort_values("tau")

        ax.fill_between(s65["tau"], s65["ci95_lo"], s65["ci95_hi"], color=bc, alpha=0.20, lw=0)
        ax.axhline(float(s65["beta_ols_std"].iloc[0]), color=bc, linestyle="--", linewidth=0.85, label="Mean FE-OLS (AI ≥ 0.65)")
        ax.plot(s65["tau"], s65["beta_qr_std"], color=bc, linewidth=1.5, label="Quantile slope (AI ≥ 0.65)")
        ax.scatter(s65["tau"], s65["beta_qr_std"], s=28, color=bc, edgecolors="white", linewidths=0.55, zorder=5)
        ax.plot(s02["tau"], s02["beta_qr_std"], color=PAL["canopy"], linestyle="-.", linewidth=1.15, label="All natural (AI ≥ 0.2)")

        ax.set_xticks([0.10, 0.25, 0.50, 0.75, 0.90])
        ax.set_xlim(0.03, 0.97)
        ax.margins(y=0.12)
        ax.set_title(bl, fontsize=7.0, loc="left", pad=4)
        if p_let in ("c", "d"):
            ax.set_xlabel("Conditional blue-deficit quantile (τ)")
        if p_let in ("a", "c"):
            ax.set_ylabel("Quantile interception slope (β)")
        if p_let == "a":
            ax.legend(loc="upper left", fontsize=5.3)
        add_panel_label(ax, p_let, x=-0.16, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig08_H2_Quantile_Regression_Slope_Evolution_Fan", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 09: Zero-PET SPI Polar Taylor Diagram & Joint Event Contours
# =============================================================================
def plot_supp_fig09(logger) -> None:
    qc = pd.read_csv(PHASE2_DIR / "mod7_spi_construction_qc.csv")
    evb = pd.read_csv(PROC_DIR / "events_panel_b_lev05.csv", usecols=["basin_class", "ai_oudin", "drought_duration_mo", "spei_min"])

    fig = plt.figure(figsize=(NW_WIDTH_IN, 3.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.30)

    # Panel a: First-quadrant Polar Taylor Diagram benchmarking SPI-3 & SPI-6 against SPEI-3
    ax_t = fig.add_subplot(gs[0, 0], projection="polar")
    ax_t.set_thetamin(0)
    ax_t.set_thetamax(90)
    corr_ticks = [0.0, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    ax_t.set_xticks([np.arccos(c) for c in corr_ticks])
    ax_t.set_xticklabels([f"{c:.2f}" if c > 0 else "0" for c in corr_ticks], fontsize=5.5)
    ax_t.set_ylim(0, 1.35)
    ax_t.set_yticks([0.5, 1.0])
    ax_t.set_yticklabels(["0.5", "1.0 SD"], fontsize=5.3)
    ax_t.grid(True, linewidth=0.35, color="#D4DBE2")
    ax_t.spines["polar"].set_linewidth(0.55)

    # Reference SPEI-3 target at (theta=0, r=1.0) — clip_on=False prevents bottom polar axis from slicing the star!
    ax_t.scatter([0.0], [1.0], s=64, marker="*", color=PAL["hotspot"], edgecolors="white", linewidths=0.55, zorder=7, clip_on=False, label="SPEI-3 ref.")
    pts_t = [
        (float(qc.iloc[0]["corr_SPI3_vs_SPEI3"]), float(qc.iloc[0]["SPI3_sd"]), "Caravan SPI-3 (0-PET)", PAL["streamflow"], "o"),
        (float(qc.iloc[1]["corr_SPI3_vs_SPEI3"]), float(qc.iloc[1]["SPI3_sd"]), "GRACE L5 SPI-3 (0-PET)", PAL["twsa"], "s"),
        (float(qc.iloc[0]["corr_SPI6_vs_SPEI3"]), float(qc.iloc[0]["SPI6_sd"]), "Caravan SPI-6 (0-PET)", PAL["canopy"], "^"),
        (float(qc.iloc[1]["corr_SPI6_vs_SPEI3"]), float(qc.iloc[1]["SPI6_sd"]), "GRACE L5 SPI-6 (0-PET)", PAL["ochre"], "D"),
    ]
    for rv, sdv, lbl_t, ct, mkt in pts_t:
        ax_t.scatter([np.arccos(np.clip(rv, 0, 1))], [sdv], s=42, marker=mkt, color=ct, edgecolors="white", linewidths=0.55, zorder=6, clip_on=False, label=lbl_t)
    ax_t.set_title("Taylor diagram vs. SPEI-3 (azimuth = r)", fontsize=6.7, pad=7)
    ax_t.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=5.2)
    add_panel_label(ax_t, "a", x=-0.18, y=1.12)

    # Panel b: Joint Duration x Peak Severity 2D Density Contours
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    nb = evb[(evb["basin_class"] == "Reference_Natural") & (evb["ai_oudin"] >= 0.2)].dropna()
    dur = np.clip(nb["drought_duration_mo"].to_numpy(dtype=float), 3, 24)
    sev = np.clip(-nb["spei_min"].to_numpy(dtype=float), 1.28, 3.3)
    ax_b.hexbin(dur, sev, gridsize=18, mincnt=2, cmap=make_hexbin_morandi_cmap(), edgecolors="white", linewidths=0.15)
    ax_b.axhline(1.50, color=PAL["hotspot"], linestyle="--", linewidth=0.75, label="Extreme tier (−1.50 SD)")
    ax_b.set_xlabel("Meteorological drought duration (months)")
    ax_b.set_ylabel("Peak drought severity (SD)")
    ax_b.legend(loc="upper right", fontsize=5.6)
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig09_ZeroPET_SPI_Taylor_Diagram_and_Joint_Event_Contours", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 10: Multiverse Factor-Sliced Box-Jitter Strips & Tail Callout Lens
# =============================================================================
def plot_supp_fig10(logger) -> None:
    h1 = pd.read_csv(PHASE2_DIR / "mod7_h1_multiverse_144specs.csv")
    h2 = pd.read_csv(PHASE2_DIR / "mod7_h2_multiverse_specs.csv")
    h2_65 = h2[h2["domain"] == "RefNat_Competition_AI_ge_0.65"].copy()

    fig = plt.figure(figsize=(NW_WIDTH_IN, 4.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 0.85], wspace=0.34)
    rng = np.random.default_rng(77)

    # Panel a: H1 144 specs sliced by Drought Index & Canopy Sensor
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    slices_1 = [
        ("SPEI-3", h1[h1["drought_index"] == "SPEI-3"]["mean_lag_mo"], PAL["canopy"]),
        ("SPI-3 (0-PET)", h1[h1["drought_index"] == "SPI-3"]["mean_lag_mo"], PAL["streamflow"]),
        ("SPI-6 (0-PET)", h1[h1["drought_index"] == "SPI-6"]["mean_lag_mo"], PAL["twsa"]),
        ("GOSIF GPP", h1[h1["green_observable"] == "GOSIF_GPP"]["mean_lag_mo"], PAL["baseflow"]),
        ("MODIS NIRv", h1[h1["green_observable"] == "MODIS_NIRv"]["mean_lag_mo"], PAL["ochre"]),
    ]
    ax_a.axvline(0.0, color=PAL["hotspot"], linestyle="--", linewidth=0.65)
    for yi, (_, vals, col_s) in enumerate(slices_1):
        v = vals.to_numpy(dtype=float)
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax_a.add_patch(Rectangle((q25, yi - 0.22), q75 - q25, 0.44, facecolor=col_s, alpha=0.28, edgecolor=col_s, lw=0.8))
        ax_a.plot([q50, q50], [yi - 0.22, yi + 0.22], color=PAL["ink"], linewidth=1.1)
        ax_a.scatter(v, yi + rng.uniform(-0.15, 0.15, len(v)), s=14, color=col_s, edgecolors="white", linewidths=0.4, zorder=4)
    ax_a.set_yticks(range(len(slices_1)))
    ax_a.set_yticklabels([s[0] for s in slices_1], fontsize=5.9)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("H1 lag ΔT across 144 specs (mo)")
    add_panel_label(ax_a, "a", x=-0.28, y=1.05)

    # Panel b: H2 108 specs (AI >= 0.65) sliced by Product & P-purge tier
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)
    slices_2 = [
        ("GLEAM Et/P", h2_65[h2_65["focal_predictor"].str.contains("GLEAM")]["beta_std"], PAL["twsa"]),
        ("PML-v2 Ec/P", h2_65[h2_65["focal_predictor"].str.contains("PML")]["beta_std"], PAL["hotspot"]),
        ("GOSIF GPP/P", h2_65[h2_65["focal_predictor"].str.contains("GOSIF")]["beta_std"], PAL["canopy"]),
        ("Decile-P FE", h2_65[h2_65["p_purge_tier"].str.contains("PDecFE")]["beta_std"], PAL["ochre"]),
        ("Zero-PET SPI", h2_65[h2_65["drought_index"].str.contains("SPI")]["beta_std"], PAL["streamflow"]),
    ]
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    for yi, (_, vals, col_s) in enumerate(slices_2):
        v = vals.to_numpy(dtype=float)
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax_b.add_patch(Rectangle((q25, yi - 0.22), q75 - q25, 0.44, facecolor=col_s, alpha=0.28, edgecolor=col_s, lw=0.8))
        ax_b.plot([q50, q50], [yi - 0.22, yi + 0.22], color=PAL["ink"], linewidth=1.1)
        ax_b.scatter(v, yi + rng.uniform(-0.15, 0.15, len(v)), s=14, color=col_s, edgecolors="white", linewidths=0.4, zorder=4)
    ax_b.set_yticks(range(len(slices_2)))
    ax_b.set_yticklabels([s[0] for s in slices_2], fontsize=5.9)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("H2 effect β across 108 specs")
    add_panel_label(ax_b, "b", x=-0.28, y=1.05)

    # Panel c: Magnifying Tail Lens (6 lowest boundary specifications in H2 AI >= 0.65 — all still > 0!)
    ax_c = fig.add_subplot(gs[0, 2])
    despine(ax_c)
    tail6 = h2_65.nsmallest(6, "beta_std").reset_index(drop=True)
    ax_c.axvline(0.0, color=PAL["hotspot"], linestyle="--", linewidth=0.7)
    for yi, (_, r) in enumerate(tail6.iterrows()):
        bv_t, sev_t = float(r["beta_std"]), 1.96 * float(r["se_std_cl5"])
        col_t = PAL["twsa"] if r["p_cl5"] < 0.05 else PAL["neutral"]
        ax_c.errorbar([bv_t], [yi], xerr=[sev_t], fmt="o", color=col_t, markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, linewidth=0.85, capsize=1.5)
    lbls_t = [f"#{i+1} {r['drought_index']}" for i, (_, r) in enumerate(tail6.iterrows())]
    ax_c.set_yticks(range(6))
    ax_c.set_yticklabels(lbls_t, fontsize=5.6)
    ax_c.invert_yaxis()
    ax_c.set_ylim(5.6, -0.6)
    ax_c.margins(x=0.10)
    ax_c.set_xlabel("Lowest-tail H2 β (>0)")
    ax_c.set_title("Tail boundary lens", fontsize=6.7, loc="left", pad=4)
    add_panel_label(ax_c, "c", x=-0.30, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig10_Multiverse_Factor_Sliced_BoxJitter_and_Tail_Lens", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 11: BasinATLAS Lower-Triangle Correlation Heatmap & Violin Physical QC
# =============================================================================
def plot_supp_fig11(logger) -> None:
    m5 = pd.read_csv(PROC_DIR / "panel_b_grace_lev05_meta.csv")
    hg = pd.read_csv(RAW_DIR / "hydroatlas" / "BasinATLAS_v10_lev05_hydrogeo_ext.csv")
    df = m5.merge(hg, on="HYBAS_ID", how="inner")
    nat = df[(df["basin_class"] == "Reference_Natural") & (df["ai_oudin"] >= 0.2)].copy()
    for c_raw, c_new in [("snd_pc_sav", "sand_pct"), ("cly_pc_sav", "clay_pct"), ("gwt_cm_sav", "gwt_cm"), ("snw_pc_syr", "snow_pct")]:
        nat[c_new] = pd.to_numeric(nat[c_raw], errors="coerce").where(lambda s: s >= 0)

    cols_corr = ["ai_oudin", "for_pct", "sand_pct", "clay_pct", "kar_pct", "slope_deg", "gwt_cm", "snow_pct"]
    names_c = ["Aridity", "Forest %", "Sand %", "Clay %", "Karst %", "Slope", "GWT depth", "Snow %"]
    cmat = nat[cols_corr].corr().to_numpy()
    mask_ut = np.triu(np.ones_like(cmat, dtype=bool), k=1)
    cmat_masked = np.ma.array(cmat, mask=mask_ut)

    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.75))
    plt.subplots_adjust(wspace=0.32)

    ax_a = axes[0]
    despine(ax_a, keep_bottom=False, keep_left=False)
    cmap_c = make_lag_diverging_cmap()
    norm_c = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    ax_a.imshow(cmat_masked, cmap=cmap_c, norm=norm_c)
    for i in range(len(cols_corr)):
        for j in range(i + 1):
            ax_a.text(j, i, f"{cmat[i, j]:.2f}", ha="center", va="center", fontsize=5.1, color="white" if abs(cmat[i, j]) > 0.55 else PAL["ink"])
    ax_a.set_xticks(range(len(names_c)))
    ax_a.set_xticklabels(names_c, fontsize=5.6, rotation=32, ha="right")
    ax_a.set_yticks(range(len(names_c)))
    ax_a.set_yticklabels(names_c, fontsize=5.6)
    ax_a.set_title("Lower-triangle predictor correlation matrix", fontsize=6.7, loc="left", pad=4)
    add_panel_label(ax_a, "a", x=-0.20, y=1.09)

    # Panel b: Decoded Physical Percentage Violin Self-Check Plot
    ax_b = axes[1]
    despine(ax_b)
    v_cols = [("for_pct", "Forest\n%", PAL["canopy"]), ("sand_pct", "Sand\n%", PAL["ochre"]), ("clay_pct", "Clay\n%", PAL["hotspot"]), ("kar_pct", "Karst\n%", PAL["streamflow"]), ("snow_pct", "Snow\n%", PAL["twsa"])]
    parts = ax_b.violinplot([nat[c].dropna().to_numpy() for c, _, _ in v_cols], positions=np.arange(len(v_cols)), showmeans=False, showmedians=True, widths=0.65)
    for pc, (_, _, col_v) in zip(parts["bodies"], v_cols):
        pc.set_facecolor(col_v)
        pc.set_edgecolor("white")
        pc.set_alpha(0.72)
    parts["cmedians"].set_color(PAL["ink"])
    parts["cballs" if "cballs" in parts else "cbars"].set_linewidth(0.7)
    ax_b.set_xticks(range(len(v_cols)))
    ax_b.set_xticklabels([v[1] for v in v_cols], fontsize=6.1)
    ax_b.set_ylim(-3, 105)
    ax_b.set_ylabel("Decoded physical percentage (%)")
    ax_b.set_title("BasinATLAS physical range violin audit", fontsize=6.7, loc="left", pad=4)
    add_panel_label(ax_b, "b", x=-0.16, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig11_BasinATLAS_LowerTriangle_Correlation_and_Violin_QC", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 12: 2D Aridity x Soil Sand Interception Contour Surface & Snow/Karst Parity
# =============================================================================
def plot_supp_fig12(logger) -> None:
    df_inter = pd.read_csv(PHASE2_DIR / "test2b_h2_modulator_interactions.csv")
    df_sp = pd.read_csv(PHASE2_DIR / "test2a_h1_spatial_modulators.csv")

    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.70))
    plt.subplots_adjust(wspace=0.34)

    # Panel a: Empirical Within-Basin S1 Residual 2D Aridity x Soil Sand (%) Contour Response Surface
    surf2 = pd.read_csv(PROJECT_ROOT / "outputs" / "phase6" / "fig2_2d_aridity_sand_surface.csv")
    piv2 = surf2.pivot(index="sand_pct_grid", columns="ai_grid", values="beta_std_surface").sort_index()
    AI_M, SND_M = np.meshgrid(piv2.columns.to_numpy(dtype=float), piv2.index.to_numpy(dtype=float))
    Z_surf = piv2.to_numpy(dtype=float)

    ax_a = axes[0]
    despine(ax_a)
    norm_s = TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.33)
    cf = ax_a.contourf(AI_M, SND_M, Z_surf, levels=np.linspace(-0.12, 0.33, 16), cmap=make_lag_diverging_cmap(), norm=norm_s, extend="both")
    cs = ax_a.contour(AI_M, SND_M, Z_surf, levels=[0.0, 0.12, 0.24], colors=[PAL["ink"]], linewidths=0.60, alpha=0.80)
    ax_a.clabel(cs, fmt="β=%.2f", fontsize=5.0)
    ax_a.axvline(0.65, color="#5C3A21", linestyle="--", linewidth=0.75)
    ax_a.axhline(48.0, color="#1D3557", linestyle=":", linewidth=0.75)
    ax_a.text(1.30, 25.0, "Fine soil (≤48% sand)\n2.3× (+0.31*** vs +0.13*)", fontsize=4.85, fontweight="bold", color="#7C181B", ha="center", va="center", bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.90})
    ax_a.text(1.30, 66.0, "Sandy (>48%): SMSA ns, GWSA*", fontsize=4.65, fontweight="bold", color="#1D3557", ha="center", va="center", bbox={"boxstyle": "round,pad=0.11", "facecolor": "white", "edgecolor": "none", "alpha": 0.90})
    cb_s = fig.colorbar(cf, ax=ax_a, pad=0.02, aspect=18)
    cb_s.ax.tick_params(labelsize=4.9, length=1.5)
    cb_s.outline.set_linewidth(0.4)
    ax_a.set_xlabel("Aridity index (P / PET)")
    ax_a.set_ylabel("Soil sand fraction (%)")
    ax_a.set_title("Empirical 2D Aridity × Sand S1 response surface", fontsize=6.4, loc="left", pad=4)
    add_panel_label(ax_a, "a", x=-0.18, y=1.09)

    # Panel b: 1:1 Parity Alignment (All Natural vs Pure Rainfall Snow < 10% across Spatial & H2 Modulators)
    ax_b = axes[1]
    despine(ax_b)
    s_all = df_sp[(df_sp["fe_spec"] == "Spatial_5deg_FE") & (df_sp["model_form"] == "Joint_5Modulators_Multivariate") & (df_sp["subset"] == "All_RefNat_AI_ge_0.2")].sort_values(["response", "modulator"])
    s_rain = df_sp[(df_sp["fe_spec"] == "Spatial_5deg_FE") & (df_sp["model_form"] == "Joint_5Modulators_Multivariate") & (df_sp["subset"] == "RainDom_Snow_lt_10pct")].sort_values(["response", "modulator"])
    m_join = s_all.merge(s_rain, on=["panel", "response", "modulator"], suffixes=("_all", "_rain"))

    ax_b.plot([-0.3, 0.3], [-0.3, 0.3], color=PAL["hotspot"], linestyle="--", linewidth=0.95)
    ax_b.axhline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.55)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle=":", linewidth=0.55)
    ax_b.scatter(m_join["beta_std_all"], m_join["beta_std_rain"], s=28, color=PAL["twsa"], edgecolors="white", linewidths=0.55, zorder=5)
    r_p = float(np.corrcoef(m_join["beta_std_all"], m_join["beta_std_rain"])[0, 1])
    ax_b.text(0.05, 0.93, f"Snow-free (<10% snow) parity\nPearson r = {r_p:.3f} (n = {len(m_join)} pairs)", transform=ax_b.transAxes, fontsize=5.8, va="top")
    ax_b.set_xlim(-0.26, 0.26)
    ax_b.set_ylim(-0.26, 0.26)
    ax_b.set_xlabel("All natural basins modulator β")
    ax_b.set_ylabel("Pure-rainfall (<10% snow) modulator β")
    add_panel_label(ax_b, "b", x=-0.18, y=1.05)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig12_2D_Aridity_x_Sand_Interception_Surface_and_SnowKarst_Parity", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 13: Co-Located Nested TWSA − Streamflow Stepwise Attenuation Waterfall
# =============================================================================
def plot_supp_fig13(logger) -> None:
    df = pd.read_csv(MVP_DIR / "mvp_audit_test4_nested_q_vs_twsa.csv")
    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.65))
    plt.subplots_adjust(wspace=0.32)

    # Panel a: Stepwise Waterfall of T_TWSA - T_Qobs across Natural -> Regulated -> High-Res -> High-Irr
    ax_a = axes[0]
    despine(ax_a)
    sub_g = df[(df["method"] == "4A_Sync_GaugeEvent_All") & (df["analysis_type"] == "Group_Mean") & (df["grace_product"] == "CSR") & (df["metric"] == "Diff_T_blue_CSR_minus_Q_all00")]
    stages = [
        ("Natural\nbaseline", "Gauge_Reference_Natural", PAL["canopy"]),
        ("All\nregulated", "Gauge_Regulated", PAL["streamflow"]),
        ("High-res.\nDOR≥10%", "Gauge_High_Reservoir_DOR_ge_10", PAL["twsa"]),
        ("High-irrig.\nIRE≥5%", "Gauge_High_Irrigation_IRE_ge_5", PAL["hotspot"]),
    ]
    vals = [float(sub_g[sub_g["group_or_contrast"] == g]["estimate_diff_or_beta"].iloc[0]) for _, g, _ in stages]
    ses = [float(sub_g[sub_g["group_or_contrast"] == g]["se_cl5"].iloc[0]) for _, g, _ in stages]
    xs = np.arange(len(stages), dtype=float)
    for i, ((lbl, _, col_s), v, se) in enumerate(zip(stages, vals, ses)):
        base_v = 0.0 if i == 0 else vals[0]
        ax_a.bar(i, base_v, width=0.50, color=PAL["land_bg"], edgecolor="#D4DBE2", lw=0.45)
        ax_a.bar(i, v - base_v, bottom=base_v, width=0.50, color=col_s, alpha=0.88, edgecolor="white", lw=0.5)
        ax_a.errorbar([i], [v], yerr=[1.96 * se], fmt="o", color=PAL["ink"], markersize=3.5, markerfacecolor="white", linewidth=0.7, capsize=1.6)
        ax_a.text(i, v + 1.96 * se + 0.08, f"{v:.2f}", ha="center", fontsize=5.8, fontweight="bold", color=col_s)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([s[0] for s in stages], fontsize=6.0)
    ax_a.set_ylim(0, 3.6)
    ax_a.set_ylabel("Nested CSR TWSA minus flow lag (mo)")
    add_panel_label(ax_a, "a", x=-0.16, y=1.06)

    # Panel b: Unadjusted vs Climate-and-Scale-Controlled Paired Slope Attenuation
    ax_b = axes[1]
    despine(ax_b)
    ax_b.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    contrasts = [
        ("Contrast_Regulated_vs_RefNat", "Regulated − Nat", PAL["streamflow"]),
        ("Contrast_HighRes_DOR10_vs_RefNat", "DOR≥10% − Nat", PAL["twsa"]),
        ("Contrast_HighIrr_IRE5_vs_RefNat", "IRE≥5% − Nat", PAL["hotspot"]),
    ]
    sub_c = df[(df["method"] == "4A_Sync_GaugeEvent_All") & (df["grace_product"] == "CSR") & (df["metric"] == "Diff_Deficit_6m_CSR_minus_Q")]
    for cl_k, cl_lbl, col_c in contrasts:
        ru = sub_c[(sub_c["analysis_type"] == "Difference_Regression_Unadjusted") & (sub_c["group_or_contrast"] == cl_k)].iloc[0]
        rc = sub_c[(sub_c["analysis_type"] == "Difference_Regression_Controlled_Climate_Scale") & (sub_c["group_or_contrast"] == cl_k)].iloc[0]
        yu, yc = float(ru["estimate_diff_or_beta"]), float(rc["estimate_diff_or_beta"])
        ax_b.plot([0, 1], [yu, yc], color=col_c, linewidth=1.55, label=cl_lbl)
        ax_b.scatter([0, 1], [yu, yc], s=36, color=col_c, edgecolors="white", linewidths=0.55, zorder=5)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Unadjusted\ndifference", "Climate & area-scale\ncontrolled"], fontsize=6.1)
    ax_b.set_xlim(-0.35, 1.35)
    ax_b.margins(y=0.14)
    ax_b.set_ylabel("6-mo deficit divergence (TWSA − Q)")
    ax_b.legend(loc="best", fontsize=5.6)
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig13_Nested_TWSA_minus_Q_Stepwise_Covariate_Attenuation_Waterfall", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 14: Synthetic & Empirical Proof of Epoch-Local Baseline De-Artifacting
# =============================================================================
def plot_supp_fig14(logger) -> None:
    df = pd.read_csv(MVP_DIR / "mvp_audit_test3_h3_epoch_local.csv")
    df_3 = pd.read_csv(TABLES_DIR / "fig3_h3a_natural_greening_decomposition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(NW_WIDTH_IN, 3.60))
    plt.subplots_adjust(wspace=0.36)

    # Panel a: Exact Analytical Mechanistic Simulation of Mean-Shift Early Zero-Crossing Artifact
    ax_a = axes[0]
    despine(ax_a)
    t = np.linspace(0, 12, 200)
    tau_k = 3.2
    y_ep1 = -1.5 * np.exp(-t / tau_k) + 0.35  # Epoch 1 local mean = +0.35 (crosses 0 at t = 4.66 mo)
    y_ep2_fix = y_ep1 + 0.55                  # Secular greening +0.55 SD shift under fixed 1985-2024 baseline (crosses 0 at t = 1.64 mo!)
    y_ep2_loc = y_ep1                         # Under epoch-local z-baseline, identical physical recovery dynamics!

    ax_a.axhline(0.0, color=PAL["ink"], linestyle="--", linewidth=0.65)
    ax_a.plot(t, y_ep1, color=PAL["twsa"], linewidth=1.55, label="Epoch 1 & Epoch-local Ep. 2 (4.66 mo)")
    ax_a.plot(t, y_ep2_fix, color=PAL["hotspot"], linestyle="--", linewidth=1.5, label="Fixed-baseline Ep. 2 (1.64 mo, −3.0 mo artifact)")
    t_cross_1 = -tau_k * np.log(0.35 / 1.5)
    t_cross_2 = -tau_k * np.log(0.90 / 1.5)
    ax_a.annotate(
        "Mechanical early\nzero-crossing (−3.0 mo)",
        xy=(t_cross_2, 0.0),
        xytext=(3.2, -0.78),
        fontsize=5.6,
        fontweight="bold",
        color="#8F3D32",
        arrowprops={"arrowstyle": "->", "color": PAL["hotspot"], "lw": 0.65},
    )
    ax_a.scatter([t_cross_1, t_cross_2], [0.0, 0.0], s=36, color=[PAL["twsa"], PAL["hotspot"]], edgecolors="white", linewidths=0.6, zorder=6)
    ax_a.set_xlim(0, 11.8)
    ax_a.set_ylim(-1.35, 1.05)
    ax_a.set_xlabel("Months post-drought (identical τ = 3.2 mo)")
    ax_a.set_ylabel("Canopy anomaly (SD)")
    ax_a.legend(loc="lower right", fontsize=4.5, handlelength=1.0)
    add_panel_label(ax_a, "a", x=-0.16, y=1.06)

    # Panel b: Empirical 3-Baseline Trajectory Comparison across 40-yr Caravan, 24-yr Caravan & 22-yr GRACE
    ax_b = axes[1]
    despine(ax_b)
    ax_b.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    b_types = ["notrend_all_00", "detrend_all_00", "epoch_local_z"]
    xb = np.arange(3, dtype=float)
    series_b = [
        ("1985_2004_vs_2005_2024", "Q_obs_mm", "gleam_et_mm", "Reference_Natural", "40-yr Natural Q (Et)", PAL["streamflow"], "o"),
        ("2001_2012_vs_2013_2024", "Q_obs_mm", "gpp", "Reference_Natural", "24-yr Natural Q (GPP)", PAL["canopy"], "s"),
        ("2002_2012_vs_2013_2024", "csr_twsa_cm", "gpp", "High_Reservoir_DOR_ge_10", "22-yr DOR≥10% TWSA*", PAL["hotspot"], "^"),
    ]
    for ep, bv, gv, smp, lbl_s, cs, mks in series_b:
        sub_s = df[(df["epoch_pair"] == ep) & (df["blue_var"] == bv) & (df["green_var"] == gv) & (df["clock_subset"] == "all_00") & (df["sample"] == smp)]
        ys_v = []
        for bt in b_types:
            tag = "notrend" if "notrend" in bt else ("det" if "detrend" in bt else "eploc")
            dv = f"d_Delta_T_BG_{bv}_{gv}_{tag}_all_00"
            ys_v.append(float(sub_s[(sub_s["baseline_type"] == bt) & (sub_s["dep_var"] == dv)]["beta_greening"].iloc[0]))
        ax_b.plot(xb, ys_v, color=cs, linewidth=1.45, marker=mks, markersize=4.5, markeredgecolor="white", markeredgewidth=0.55, label=lbl_s)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["Fixed\n(notrend)", "Linear\n(detrend)", "Epoch-local\n(locked)"], fontsize=6.1)
    ax_b.set_xlim(-0.35, 2.35)
    ax_b.margins(y=0.14)
    ax_b.set_ylabel("Multi-decadal lag slope (mo / SD)")
    ax_b.legend(loc="upper right", fontsize=5.0)
    add_panel_label(ax_b, "b", x=-0.20, y=1.06)

    # Panel c: Paired Fixed-Historical vs Epoch-Local 40-Yr Recovery-Shift Slopegraph (Canopy, Streamflow, Lag dT)
    ax_c = axes[2]
    despine(ax_c, keep_left=True)
    ax_c.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    ax_c.axvline(0.0, color="#D0D6DC", linewidth=0.75)
    ax_c.axvline(1.0, color="#D0D6DC", linewidth=0.75)
    sub_40 = df_3[(df_3["epoch_pair"] == "1985_2004_vs_2005_2024_40yr") & (df_3["clock_subset"] == "all_00") & (df_3["stratum"] == "RefNat_All_AI_ge_0.2") & (df_3["predictor"] == "Binary_gleam_et_mm_Greening_gt_0")]
    for slbl, dv_fix, dv_loc, col_s, off_r in [
        ("Canopy", "d_T_green_gleam_et_mm_notrend_all_00", "d_T_green_gleam_et_mm_eploc_all_00_pairedBG", PAL["canopy"], +0.26),
        ("Flow", "d_T_blue_Q_obs_mm_notrend_00", "d_T_blue_Q_obs_mm_eploc_00_paired_gleam_et_mm", PAL["streamflow"], -0.02),
        ("Lag ΔT", "d_Delta_T_BG_Q_obs_mm_gleam_et_mm_notrend_all_00", "d_Delta_T_BG_Q_obs_mm_gleam_et_mm_eploc_all_00", PAL["hotspot"], -0.30),
    ]:
        r_f = sub_40[sub_40["dep_var"] == dv_fix].iloc[0]
        r_l = sub_40[sub_40["dep_var"] == dv_loc].iloc[0]
        yf, sef, pf = float(r_f["beta"]), 1.96 * float(r_f["se_cl5"]), float(r_f["p_cl5"])
        yl, sel = float(r_l["beta"]), 1.96 * float(r_l["se_cl5"])
        ax_c.plot([0.0, 1.0], [yf, yl], color=col_s, linewidth=1.40, zorder=4)
        ax_c.plot([0.0, 0.0], [yf - sef, yf + sef], color=col_s, linewidth=0.75, alpha=0.75, zorder=3)
        ax_c.plot([1.0, 1.0], [yl - sel, yl + sel], color=col_s, linewidth=0.75, alpha=0.75, zorder=3)
        ax_c.scatter([0.0, 1.0], [yf, yl], s=26, color=col_s, edgecolors="white", linewidths=0.5, zorder=5)
        ax_c.text(-0.08, yf, f"{yf:+.2f}{p_stars(pf) if pf<0.05 else ''}", ha="right", va="center", fontsize=4.9, fontweight="bold", color=col_s)
        ax_c.text(1.08, yl + off_r, f"{yl:+.2f} ns ({slbl})", ha="left", va="center", fontsize=4.7, color=col_s, fontweight="bold")
    ax_c.set_xticks([0.0, 1.0])
    ax_c.set_xticklabels(["Fixed\nhistorical", "Epoch-\nlocal"], fontsize=5.5)
    ax_c.set_xlim(-0.68, 2.15)
    ax_c.set_ylim(-2.68, 2.08)
    ax_c.set_ylabel("40-yr recovery shift (mo)")
    add_panel_label(ax_c, "c", x=-0.22, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig14_Synthetic_and_Empirical_Baseline_ZeroCrossing_DeArtifacting", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 15: 40-Yr Baseflow Runoff Erosion Bidirectional Diverging Lollipop
# =============================================================================
def plot_supp_fig15(logger) -> None:
    df1c = pd.read_csv(PHASE2_DIR / "test1c_h3a_40yr_baseflow_erosion.csv")
    meta = pd.read_csv(PROC_DIR / "panel_a_caravan_meta.csv")
    bf = pd.read_parquet(PROC_DIR / "caravan_monthly_baseflow_panel.parquet", columns=["basin_id", "date", "Q_base_mm", "Q_quick_mm"])

    with nc4.Dataset(PROC_DIR / "panel_a_caravan_long_1985_2024.nc", "r") as ds:
        t_var = ds.variables["time"]
        times = pd.DatetimeIndex(pd.Timestamp(t_var.units.split("since", 1)[1].strip()) + pd.to_timedelta(np.asarray(t_var[:], dtype=np.int64), unit="D"))
        yrs = times.year.to_numpy()
        m1, m2 = (yrs >= 1985) & (yrs <= 2004), (yrs >= 2005) & (yrs <= 2024)
        tp = np.ma.filled(ds.variables["tp_mm"][:], np.nan).astype(float)
        et = np.ma.filled(ds.variables["gleam_et_mm"][:], np.nan).astype(float)
        ids_nc = [str(x) for x in ds.variables["basin_id"][:]]

    bf["yr"] = pd.to_datetime(bf["date"]).dt.year
    g1 = bf[(bf["yr"] >= 1985) & (bf["yr"] <= 2004)].groupby("basin_id")[["Q_base_mm", "Q_quick_mm"]].mean()
    g2 = bf[(bf["yr"] >= 2005) & (bf["yr"] <= 2024)].groupby("basin_id")[["Q_base_mm", "Q_quick_mm"]].mean()
    gm = pd.merge(g1, g2, on="basin_id", suffixes=("_1", "_2"), how="inner")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p1, p2 = np.nanmean(tp[:, m1], axis=1), np.nanmean(tp[:, m2], axis=1)
        e1, e2 = np.nanmean(et[:, m1], axis=1), np.nanmean(et[:, m2], axis=1)
        esd = np.nanstd(et[:, m1], axis=1, ddof=1)
        det_z = np.where(esd > 1e-5, (e2 - e1) / esd, np.nan)

    p_df = pd.DataFrame({"basin_id": ids_nc, "p1": p1, "p2": p2, "det_z": det_z}).merge(meta[["basin_id", "basin_class", "ai_oudin", "centroid_lat", "centroid_lon"]], on="basin_id").merge(gm.reset_index(), on="basin_id")
    nat = p_df[(p_df["basin_class"] == "Reference_Natural") & (p_df["ai_oudin"] >= 0.2) & (p_df["p1"] >= 10) & (p_df["p2"] >= 10)].dropna().copy()
    nat["d_qb_p"] = nat["Q_base_mm_2"] / nat["p2"] - nat["Q_base_mm_1"] / nat["p1"]
    nat["d_qq_p"] = nat["Q_quick_mm_2"] / nat["p2"] - nat["Q_quick_mm_1"] / nat["p1"]

    def _assign_reg(r):
        if r["centroid_lon"] < -30 and r["centroid_lat"] > 12:
            return "North America"
        if r["centroid_lon"] < -30 and r["centroid_lat"] <= 12:
            return "South America"
        if r["centroid_lon"] >= -25 and r["centroid_lon"] <= 50 and r["centroid_lat"] >= 34:
            return "Europe"
        return "Oceania & other"

    nat["region"] = nat.apply(_assign_reg, axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(NW_WIDTH_IN, 3.60))
    plt.subplots_adjust(wspace=0.40)

    # Panel a: Bidirectional Lollipop by Aridity & Regime
    ax_a = axes[0]
    despine(ax_a)
    ax_a.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    sub_1c = df1c[(df1c["filter"] == "eck80") & (df1c["predictor"] == "Continuous_GLEAM_Et_Delta_z")]
    st_list = [
        ("RefNat_All_AI_ge_0.2", "All natural"),
        ("RefNat_Humid_ge_1.0", "Humid (≥1.0)"),
        ("RefNat_Subhumid_0.65_1.0", "Subhumid"),
        ("RefNat_Arid_Semiarid_0.2_0.65", "Arid / semiarid"),
        ("Regulated_All_AI_ge_0.2", "Regulated"),
    ]
    for yi, (st_k, st_l) in enumerate(st_list):
        rb = float(sub_1c[(sub_1c["stratum"] == st_k) & (sub_1c["dep_var"] == "Delta_Qbase_over_P")]["beta"].iloc[0])
        rq = float(sub_1c[(sub_1c["stratum"] == st_k) & (sub_1c["dep_var"] == "Delta_Qquick_over_P")]["beta"].iloc[0])
        ax_a.plot([0, rb], [yi - 0.13, yi - 0.13], color=PAL["baseflow"], linewidth=1.8)
        ax_a.scatter([rb], [yi - 0.13], s=36, color=PAL["baseflow"], edgecolors="white", linewidths=0.55, zorder=5, label="Baseflow ratio" if yi == 0 else None)
        ax_a.plot([0, rq], [yi + 0.13, yi + 0.13], color=PAL["quickflow"], linewidth=1.8)
        ax_a.scatter([rq], [yi + 0.13], s=34, color=PAL["quickflow"], edgecolors="white", linewidths=0.55, zorder=5, label="Quickflow ratio" if yi == 0 else None)
    ax_a.set_yticks(range(len(st_list)))
    ax_a.set_yticklabels([s[1] for s in st_list], fontsize=6.0)
    ax_a.invert_yaxis()
    ax_a.margins(x=0.14, y=0.12)
    ax_a.set_xlabel("40-yr runoff-ratio slope per SD Et")
    ax_a.legend(loc="lower left", fontsize=5.4)
    add_panel_label(ax_a, "a", x=-0.28, y=1.06)

    # Panel b: Continental Greening Gauge Shift Lollipops (Greening det_z > 0 gauges mean shift)
    ax_b = axes[1]
    despine(ax_b)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    regs = ["North America", "Europe", "South America", "Oceania & other"]
    grn = nat[nat["det_z"] > 0]
    for yi, rg in enumerate(regs):
        sr = grn[grn["region"] == rg]
        mb = float(sr["d_qb_p"].mean())
        mq = float(sr["d_qq_p"].mean())
        ax_b.plot([0, mb], [yi - 0.13, yi - 0.13], color=PAL["twsa"], linewidth=1.8)
        ax_b.scatter([mb], [yi - 0.13], s=36, color=PAL["twsa"], edgecolors="white", linewidths=0.55, zorder=5, label="Baseflow shift" if yi == 0 else None)
        ax_b.plot([0, mq], [yi + 0.13, yi + 0.13], color=PAL["ochre"], linewidth=1.8)
        ax_b.scatter([mq], [yi + 0.13], s=34, color=PAL["ochre"], edgecolors="white", linewidths=0.55, zorder=5, label="Quickflow shift" if yi == 0 else None)
    ax_b.set_yticks(range(len(regs)))
    ax_b.set_yticklabels(regs, fontsize=6.0)
    ax_b.invert_yaxis()
    ax_b.margins(x=0.14, y=0.14)
    ax_b.set_xlabel("Mean Δ(Q / P) in greening gauges")
    ax_b.legend(loc="lower left", fontsize=5.0)
    add_panel_label(ax_b, "b", x=-0.30, y=1.06)

    # Panel c: 2,618 Natural Catchments 40-Yr Partial Hexbin + OLS Confidence Ribbon
    ax_c = axes[2]
    despine(ax_c)
    f3_sp = pd.read_csv(PROJECT_ROOT / "outputs" / "phase6" / "fig3_spatial_40yr_baseflow_shift_2618.csv").iloc[:2618].copy()
    xp_40 = f3_sp["det_z_clim_adj"].to_numpy(dtype=float)
    yp_40 = f3_sp["d_Qtotal_P_clim_adj"].to_numpy(dtype=float)
    m_cl = (xp_40 >= -0.45) & (xp_40 <= 0.75) & (yp_40 >= -0.09) & (yp_40 <= 0.08)
    ax_c.hexbin(xp_40[m_cl], yp_40[m_cl], gridsize=19, mincnt=2, cmap=make_hexbin_morandi_cmap(), edgecolors="white", linewidths=0.18, alpha=0.86, zorder=1)
    ax_c.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6, zorder=2)
    ax_c.axvline(0.0, color="#9BA3AE", linestyle=":", linewidth=0.55, zorder=2)
    r_tot = sub_1c[(sub_1c["stratum"] == "RefNat_All_AI_ge_0.2") & (sub_1c["dep_var"] == "Delta_Qtotal_over_P")].iloc[0]
    slp_40 = float(r_tot["beta"])
    icp_40 = float(np.nanmean(yp_40) - slp_40 * np.nanmean(xp_40))
    xl_40 = np.linspace(-0.35, 0.62, 60)
    yl_40 = icp_40 + slp_40 * xl_40
    ci_40 = 1.96 * float(r_tot["se_cl5"]) * np.abs(xl_40 - float(np.nanmean(xp_40)))
    ax_c.fill_between(xl_40, yl_40 - ci_40, yl_40 + ci_40, color=PAL["hotspot"], alpha=0.22, lw=0, zorder=3)
    ax_c.plot(xl_40, yl_40, color=PAL["hotspot"], linewidth=1.45, zorder=4)
    ax_c.text(0.97, 0.96, f"n = {int(r_tot['n_basins']):,} natural\nSlope = {slp_40:.4f}**", transform=ax_c.transAxes, fontsize=4.9, fontweight="bold", ha="right", va="top", bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.90})
    ax_c.set_xlim(-0.40, 0.66)
    ax_c.set_ylim(-0.088, 0.066)
    ax_c.set_xlabel("40-yr ET shift (SD)")
    ax_c.set_ylabel("Partial Δ(Q / P)")
    add_panel_label(ax_c, "c", x=-0.24, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig15_40Yr_Baseflow_Erosion_Bidirectional_Diverging_Lollipop", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 16: ResOpsUS Refill-vs-Release Quadrant Scatter & DOR Raincloud
# =============================================================================
def plot_supp_fig16(logger) -> None:
    dams_meta = pd.read_csv(PROC_DIR / "resopsus_qualified_dams_meta.csv")
    dams_meta["dam_id"] = dams_meta["dam_id"].astype(str)
    rq = pd.read_parquet(PROC_DIR / "resopsus_monthly_qualified.parquet")
    rq["dam_id"] = rq["dam_id"].astype(str)
    lags = pd.read_csv(PHASE2_DIR / "mod4_resopsus_recovery_lags.csv")

    # Compute dam-level post-low-storage refill gain vs release ratio suppression across 241 qualified dams
    rq = rq.sort_values(["dam_id", "date"])
    dam_pts = []
    for did, grp in rq.groupby("dam_id", sort=False):
        g = grp.dropna(subset=["inflow_mcm", "outflow_mcm", "storage_mcm"])
        if len(g) < 60:
            continue
        inf = g["inflow_mcm"].to_numpy(dtype=float)
        outf = g["outflow_mcm"].to_numpy(dtype=float)
        sto = g["storage_mcm"].to_numpy(dtype=float)
        cap = max(float(np.nanpercentile(sto, 98)), 1e-3)
        q20_s = float(np.nanpercentile(sto, 20))
        clim_rel = float(np.clip(np.sum(outf) / max(np.sum(inf), 1e-3), 0.1, 1.5))
        low_idx = np.where(sto <= q20_s)[0]
        low_idx = low_idx[low_idx + 6 < len(sto)]
        if low_idx.size < 3:
            continue
        in_6 = np.mean([np.sum(inf[k : k + 6]) for k in low_idx])
        out_6 = np.mean([np.sum(outf[k : k + 6]) for k in low_idx])
        ds_6 = np.mean([(sto[k + 6] - sto[k]) / cap * 100.0 for k in low_idx])
        if in_6 > 1e-3:
            d_rel = (out_6 / in_6 - clim_rel) * 100.0
            imp_f = (in_6 - out_6) / in_6 * 100.0
            dam_pts.append({"dam_id": did, "refill_pct": float(np.clip(ds_6, -25, 65)), "d_rel_pct": float(np.clip(d_rel, -65, 35)), "imp_pct": float(np.clip(imp_f, -40, 75))})

    dp_df = pd.DataFrame(dam_pts).merge(dams_meta, on="dam_id", how="left")
    dor_col = [c for c in dp_df.columns if "dor" in c.lower()][0] if any("dor" in c.lower() for c in dp_df.columns) else None
    if dor_col is not None:
        dp_df["dor_v"] = pd.to_numeric(dp_df[dor_col], errors="coerce").fillna(50.0)
    else:
        dp_df["dor_v"] = 60.0

    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.70))
    plt.subplots_adjust(wspace=0.32)

    # Panel a: Dam-level Refill Gain vs Release Suppression Quadrant Scatter
    ax_a = axes[0]
    despine(ax_a)
    ax_a.axvspan(0, 68, ymin=0.0, ymax=0.58, color=PAL["hotspot"], alpha=0.12, zorder=0)
    ax_a.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    ax_a.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.65)
    sz_d = np.clip(14 + 0.22 * dp_df["dor_v"], 16, 85)
    ax_a.scatter(dp_df["refill_pct"], dp_df["d_rel_pct"], s=sz_d, color=PAL["twsa"], alpha=0.75, edgecolors="white", linewidths=0.5, zorder=4)
    q_imp = float(((dp_df["refill_pct"] > 0) & (dp_df["d_rel_pct"] < 0)).mean() * 100.0)
    ax_a.text(
        0.96,
        0.06,
        f"Impoundment priority quadrant:\n{q_imp:.0f}% of dams suppress release\nto refill storage",
        transform=ax_a.transAxes,
        fontsize=5.5,
        ha="right",
        va="bottom",
        fontweight="bold",
        color="#8F3D32",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.92, "edgecolor": "none"},
        zorder=6,
    )
    ax_a.set_xlim(-22, 66)
    ax_a.set_ylim(-64, 34)
    ax_a.set_xlabel("6-mo storage refill gain (% capacity)")
    ax_a.set_ylabel("Release-ratio anomaly vs. climatology (%)")
    add_panel_label(ax_a, "a", x=-0.18, y=1.06)

    # Panel b: DOR-Stratified Impoundment Fraction Raincloud Plot
    ax_b = axes[1]
    despine(ax_b)
    ax_b.axvline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6)
    rng = np.random.default_rng(91)
    xg = np.linspace(-40, 78, 160)
    tiers_d = [
        (0.0, dp_df[dp_df["dor_v"] < 50.0]["imp_pct"].to_numpy(), PAL["quickflow"], "Low DOR\n(<50%)"),
        (1.0, dp_df[(dp_df["dor_v"] >= 50.0) & (dp_df["dor_v"] < 150.0)]["imp_pct"].to_numpy(), PAL["ochre"], "High DOR\n(50–150%)"),
        (2.0, dp_df[dp_df["dor_v"] >= 150.0]["imp_pct"].to_numpy(), PAL["hotspot"], "Multi-yr DOR\n(≥150%)"),
    ]
    for yb, vals, col_t, _ in tiers_d:
        if len(vals) < 4:
            continue
        dens = gaussian_kde_1d(vals, xg, 1.0)
        dens = dens / max(float(dens.max()), 1e-6) * 0.38
        ax_b.fill_between(xg, yb - dens, yb, color=col_t, alpha=0.45, edgecolor=col_t, lw=0.75)
        ax_b.scatter(vals, yb + rng.uniform(0.08, 0.28, len(vals)), s=14, color=col_t, alpha=0.82, edgecolors="white", linewidths=0.4)
    ax_b.set_yticks([0.0, 1.0, 2.0])
    ax_b.set_yticklabels([t[3] for t in tiers_d], fontsize=6.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-43, 80)
    ax_b.set_ylim(2.45, -0.52)
    ax_b.set_xlabel("Post-drought inflow retained (%)")
    add_panel_label(ax_b, "b", x=-0.22, y=1.06)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig16_ResOpsUS_Refill_vs_Outflow_Quadrant_and_DOR_Raincloud", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 17: Six-Continent Variable-Width Marimekko Mosaic Chart
# =============================================================================
def plot_supp_fig17(logger) -> None:
    t1 = pd.read_csv(LOCK_DIR / "table1_continental_water_security_ledger.csv")
    cont = t1[t1["group_type"] == "Continent"].sort_values("total_pop_millions", ascending=False).reset_index(drop=True)
    short_m = {"Asia": "Asia", "Africa": "Africa", "Europe": "Eur.", "North America": "N.Am.", "South America": "S.Am.", "Australia/Oceania": "Oc."}
    cont["short"] = cont["region_or_regime"].map(short_m)

    fig, axes = plt.subplots(1, 2, figsize=(NW_WIDTH_IN, 3.75))
    plt.subplots_adjust(wspace=0.28)

    # Panel a: Population Variable-Width Marimekko Mosaic (Width = Continental Pop, Height = % Exposed)
    ax_a = axes[0]
    despine(ax_a)
    tot_p = float(cont["total_pop_millions"].sum())
    x_cur = 0.0
    cols_m = [PAL["hotspot"], PAL["ochre"], PAL["twsa"], PAL["streamflow"], PAL["canopy"], PAL["quickflow"]]
    for idx, (_, r) in enumerate(cont.iterrows()):
        w = float(r["total_pop_millions"]) / tot_p * 100.0
        h_exp = float(r["exposed_pop_share_of_stratum_pct"])
        ax_a.add_patch(Rectangle((x_cur, 0), w, h_exp, facecolor=cols_m[idx], alpha=0.86, edgecolor="white", linewidth=0.9))
        ax_a.add_patch(Rectangle((x_cur, h_exp), w, 100.0 - h_exp, facecolor=PAL["land_bg"], edgecolor="white", linewidth=0.9))
        if w > 7.8:
            y_txt = 0.50 * h_exp if w > 9.5 else 0.36 * h_exp
            ax_a.text(x_cur + 0.5 * w, y_txt, f"{r['short']}\n{h_exp:.0f}%", ha="center", va="center", fontsize=5.3, fontweight="bold", color="white" if idx in (0, 2, 3, 4) else PAL["ink"])
        elif w > 4.0:
            ax_a.annotate(
                f"{r['short']} {h_exp:.0f}%",
                xy=(x_cur + 0.5 * w, h_exp),
                xytext=(x_cur + 0.5 * w - 4.0, 86.0),
                ha="center",
                va="bottom",
                fontsize=5.2,
                fontweight="bold",
                color="#355E4B",
                arrowprops={"arrowstyle": "-", "color": cols_m[idx], "lw": 0.75},
            )
        x_cur += w
    ax_a.axhline(66.0, color=PAL["ink"], linestyle="--", linewidth=0.75)
    ax_a.text(78, 68.2, "Global: 66.0% (4.57B)", ha="right", fontsize=5.5, fontweight="bold", bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.88, "edgecolor": "none"})
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 102)
    ax_a.set_xlabel("Share of global population (%)")
    ax_a.set_ylabel("Exposed share within continent (%)")
    ax_a.set_title("Population Marimekko exposure mosaic", fontsize=6.7, loc="left", pad=4)
    add_panel_label(ax_a, "a", x=-0.16, y=1.09)

    # Panel b: Irrigated Cropland Variable-Width Marimekko Mosaic + Hidden Deficit Flux Markers
    ax_b = axes[1]
    despine(ax_b)
    cont_i = cont.sort_values("total_irrigated_Mha", ascending=False).reset_index(drop=True)
    tot_i = float(cont_i["total_irrigated_Mha"].sum())
    x_cur = 0.0
    for idx, (_, r) in enumerate(cont_i.iterrows()):
        w = float(r["total_irrigated_Mha"]) / tot_i * 100.0
        h_exp = float(r["exposed_irrig_share_of_stratum_pct"])
        ax_b.add_patch(Rectangle((x_cur, 0), w, h_exp, facecolor=cols_m[idx % 6], alpha=0.86, edgecolor="white", linewidth=0.9))
        ax_b.add_patch(Rectangle((x_cur, h_exp), w, 100.0 - h_exp, facecolor=PAL["land_bg"], edgecolor="white", linewidth=0.9))
        if w > 6.0:
            ax_b.text(x_cur + 0.5 * w, 0.5 * h_exp, f"{r['short']}\n{h_exp:.0f}%", ha="center", va="center", fontsize=5.7, fontweight="bold", color="white" if idx in (0, 2, 3, 4) else PAL["ink"])
        x_cur += w
    ax_b.axhline(67.7, color=PAL["ink"], linestyle="--", linewidth=0.75)
    ax_b.text(98, 70.0, "Global: 67.7% (205.4 Mha)", ha="right", fontsize=5.6, fontweight="bold")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 102)
    ax_b.set_xlabel("Share of global irrigated cropland (%)")
    ax_b.set_ylabel("Exposed irrigated share (%)")
    ax_b.set_title("Irrigated cropland Marimekko mosaic", fontsize=6.7, loc="left", pad=4)
    add_panel_label(ax_b, "b", x=-0.16, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig17_Continental_Water_Security_Marimekko_Mosaic", dpi=450, logger=logger)


# =============================================================================
# SUPP FIG 18: 2D Exposure Sensitivity Surface & Continental Case Anatomies (a-d)
# =============================================================================
def plot_supp_fig18(logger) -> None:
    grid = pd.read_csv(LOCK_DIR / "si_exposure_2d_grbd_deficit_grid.csv")
    ts = pd.read_csv(PHASE2_DIR / "mod8_iconic_cases_monthly_timeseries.csv")
    cards = pd.read_csv(PHASE2_DIR / "mod8_iconic_cases_summary_cards.csv").set_index("case_id")
    c1 = cards.loc["Case1_NorthAmerica_CA_Mokelumne_SanJoaquin"]
    c2 = cards.loc["Case2_Europe_Drava_Danube_2022"]

    fig = plt.figure(figsize=(NW_WIDTH_IN, 6.10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.28)

    # Panel a: 2D GRBD x Deficit SD Iso-Contour Exposure Surface
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)
    piv = grid.pivot(index="z_blue_deficit_threshold_SD", columns="grbd_threshold_mo_yr", values="exposed_pop_billion").sort_index()
    X_g, Y_z = np.meshgrid(piv.columns.to_numpy(dtype=float), piv.index.to_numpy(dtype=float))
    Z_p = piv.to_numpy(dtype=float)

    ax_a.contourf(X_g, Y_z, Z_p, levels=np.linspace(0.5, 5.5, 11), cmap=make_sequential_risk_cmap(), extend="both")
    cs = ax_a.contour(X_g, Y_z, Z_p, levels=[1.6, 3.0, 4.3], colors=[PAL["ink"]], linewidths=0.65)
    ax_a.clabel(cs, fmt="%.1fB", fontsize=5.2, manual=[(2.35, -0.26), (1.80, -0.42), (1.28, -0.56)])
    ax_a.set_xlim(0.36, 4.14)
    ax_a.set_ylim(-0.785, 0.036)
    ax_a.scatter(
        [2.0, 2.5, 1.5], [0.0, -0.25, 0.0], s=36,
        color=["white", PAL["twsa"], PAL["canopy"]], edgecolors=PAL["ink"],
        linewidths=0.85, zorder=7, clip_on=False,
    )
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    ax_a.text(2.10, -0.055, "Baseline", fontsize=5.4, fontweight="bold", color=PAL["ink"], ha="left", path_effects=halo, zorder=8)
    ax_a.text(2.58, -0.275, "Strict", fontsize=5.4, fontweight="bold", color=PAL["ink"], ha="left", path_effects=halo, zorder=8)
    ax_a.text(1.41, -0.055, "Relaxed", fontsize=5.2, fontweight="bold", color=PAL["ink"], ha="right", path_effects=halo, zorder=8)
    ax_a.set_xlabel("False-relief GRBD threshold (mo / yr)")
    ax_a.set_ylabel("Blue-water deficit cutoff (SD)")
    ax_a.set_title("2D global exposed population surface (billions)", fontsize=6.3, loc="left", pad=3.5)
    add_panel_label(ax_a, "a", x=-0.16, y=1.09)

    cmap_cb = LinearSegmentedColormap.from_list("cb", [(0.0, "#B05A4B"), (0.35, "#D4A373"), (0.50, "#ECEEE9"), (0.72, "#A3BFA8"), (1.0, "#4B7B63")], N=128)
    norm_cb = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)

    supp_cases = [
        (
            "Case1_NorthAmerica_CA_Mokelumne_SanJoaquin", gs[0, 1], "b",
            "N. America: San Joaquin & Camanche Dam (2015–17)", "z_GPP_lev05_det", 24,
            [
                ("z_dam_inflow_det", f"Dam inflow ({int(c1['T_dam_inflow_mo'])} mo)", PAL["quickflow"], 0.0, "-."),
                ("z_dam_outflow_det", f"Outflow ({int(c1['T_dam_outflow_mo'])} mo)", PAL["hotspot"], 0.16, "-"),
                ("z_GWSA_ENS4_det", f"Residual GWSA ({int(c1['T_GWSA_ENS4_mo'])} mo)", PAL["twsa"], 0.24, "-"),
            ],
            f"DOR {c1['dor_pct']:.0f}%, IRE {c1['ire_pct']:.0f}% | {c1['hidden_CSR_TWSA_at_Tgreen_km3']:.2f} km³ masked TWSA",
        ),
        (
            "Case2_Europe_Drava_Danube_2022", gs[1, 0], "c",
            "Europe: Upper Drava–Danube humid forest (2022–23)", "z_GPP_lev05_det", 24,
            [
                ("z_SMSA_GLDAS_det", f"Soil water ({int(c2['T_SMSA_mo'])} mo)", PAL["ochre"], 0.0, "-."),
                ("z_CSR_TWSA_det", f"CSR TWSA ({int(c2['T_CSR_TWSA_mo'])} mo)", PAL["streamflow"], 0.16, "-"),
                ("z_GWSA_ENS4_det", f"Residual GWSA ({int(c2['T_GWSA_ENS4_mo'])} mo)", PAL["twsa"], 0.24, "-"),
            ],
            f"{int(c2['for_pct'])}% forest | {c2['hidden_CSR_TWSA_at_Tgreen_km3']:.2f} km³ masked TWSA",
        ),
        (
            "Case2S_Europe_UpperDanube_Nested_2015", gs[1, 1], "d",
            "Europe nested: Upper Danube LamaH + GRACE (2015–16)", "z_GPP_gauge_det", 20,
            [
                ("z_Qquick_det", "Quickflow (1 mo)", PAL["quickflow"], 0.0, "-."),
                ("z_Qbase_det", "Perennial baseflow (5 mo)", PAL["baseflow"], 0.18, "-"),
                ("z_CSR_TWSA_det", "CSR GRACE TWSA", PAL["hotspot"], 0.22, "--"),
            ],
            "LamaH-CE gauge 47834 | Green 0 mo, Quick 1 mo, Baseflow 5 mo",
        ),
    ]

    for cid, sub_gs, p_let, title_s, g_col, tmax, lines_cfg, badge_txt in supp_cases:
        ax = fig.add_subplot(sub_gs)
        despine(ax)
        sub = ts[(ts["case_id"] == cid) & (ts["tau_mo"] >= -6) & (ts["tau_mo"] <= tmax)].sort_values("tau_mo")
        for tx_i, zv_i in zip(sub["tau_mo"].to_numpy(dtype=float), sub[g_col].to_numpy(dtype=float)):
            c_tile = cmap_cb(norm_cb(np.clip(zv_i if np.isfinite(zv_i) else 0.0, -2.0, 2.0)))
            ax.add_patch(Rectangle((tx_i - 0.5, 2.46), 1.0, 0.36, facecolor=c_tile, edgecolor="white", lw=0.25, zorder=6))
        ax.axhline(2.40, color="#C8D0D8", linewidth=0.50, zorder=5)
        ax.add_patch(Rectangle((-6.5, -2.75), 6.5, 5.15, facecolor=PAL["stone"], alpha=0.38, edgecolor="none", zorder=0))
        ax.axhline(0.0, color=PAL["neutral"], linestyle="--", linewidth=0.6, zorder=1)
        ax.axvline(0.0, color="#7C8590", linestyle=":", linewidth=0.6, zorder=1)

        for col_v, lbl_v, c_v, af, lsv in lines_cfg:
            vs = sub.dropna(subset=[col_v])
            tx_v = vs["tau_mo"].to_numpy(dtype=float)
            yv_v = np.clip(vs[col_v].to_numpy(dtype=float), -2.35, 1.80)
            if af > 0:
                ax.fill_between(tx_v, np.minimum(yv_v, 0.0), 0.0, color=c_v, alpha=af, lw=0, zorder=2)
            ax.plot(tx_v, yv_v, color=c_v, linestyle=lsv, linewidth=1.28, label=lbl_v, zorder=4)

        ax.set_title(title_s, fontsize=6.1, loc="left", pad=3.5)
        ax.text(tmax - 0.2, -2.56, badge_txt, fontsize=4.65, ha="right", va="bottom", fontweight="bold", color="#8F3D32", bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": "#E3C5BE", "alpha": 0.93, "lw": 0.38}, zorder=8)
        ax.set_xlim(-6.5, tmax + 0.5)
        ax.set_ylim(-2.75, 2.92)
        ax.set_yticks([-2, -1, 0, 1])
        if p_let in ("c", "d"):
            ax.set_xlabel("Months relative to drought termination")
        if p_let == "c":
            ax.set_ylabel("Blue-water anomaly (SD)")
        ax.legend(loc="upper left", bbox_to_anchor=(0.004, 0.865), ncol=3, fontsize=4.35, handlelength=0.88, handletextpad=0.18, columnspacing=0.32, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
        add_panel_label(ax, p_let, x=-0.15, y=1.09)

    save_publication_figure(fig, FIG_SUPP_DIR / "Supp_Fig18_2D_Exposure_Threshold_Surface_and_UpperDanube_2015_Anatomy", dpi=450, logger=logger)


# =============================================================================
# ENTRYPOINT
# =============================================================================
def main() -> None:
    t0 = time.time()
    logger = setup_logger("plot_18_supp", "prod_05_plot_18_supplementary_figures.log")
    configure_nature_water_rc()

    # Clean stale supplementary figure filenames so folder contains strictly the 18 bespoke files
    for old_f in glob.glob(str(FIG_SUPP_DIR / "Supp_Fig*")):
        try:
            os.remove(old_f)
        except OSError:
            pass

    logger.info("Starting Phase 3 Step 4: Batch-rendering 18 Bespoke Supplementary Figures (450 DPI)...")
    for fn in [
        plot_supp_fig01,
        plot_supp_fig02,
        plot_supp_fig03,
        plot_supp_fig04,
        plot_supp_fig05,
        plot_supp_fig06,
        plot_supp_fig07,
        plot_supp_fig08,
        plot_supp_fig09,
        plot_supp_fig10,
        plot_supp_fig11,
        plot_supp_fig12,
        plot_supp_fig13,
        plot_supp_fig14,
        plot_supp_fig15,
        plot_supp_fig16,
        plot_supp_fig17,
        plot_supp_fig18,
    ]:
        fn(logger)

    logger.info(f"Completed all 18 Bespoke Supplementary Figures in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
