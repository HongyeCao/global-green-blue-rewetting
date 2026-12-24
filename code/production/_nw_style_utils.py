#!/usr/bin/env python3
"""
Shared Nature Portfolio Editorial Style, Morandi Hydrological Palette, Cartopy Map Helpers,
and Phase 3.1 Microscope Figure-Wide Collision & Marker-Clipping Auditor.

Strictly isolated within `.`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.geoaxes import GeoAxes
import geopandas as gpd
import matplotlib as mpl
from matplotlib.collections import PathCollection
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
import numpy as np

mpl.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
PHASE2_DIR = PROJECT_ROOT / "outputs" / "phase2"
MVP_DIR = PROJECT_ROOT / "outputs" / "mvp"
LOCK_DIR = PROJECT_ROOT / "outputs" / "manuscript_lock"

FIG_MAIN_DIR = PROJECT_ROOT / "outputs" / "figures" / "main"
FIG_ED_DIR = PROJECT_ROOT / "outputs" / "figures" / "extended_data"
FIG_SUPP_DIR = PROJECT_ROOT / "outputs" / "figures" / "supplementary"

# Exact Nature Portfolio double-column width: 180 mm = 7.086614 inches
NW_WIDTH_IN = 180.0 / 25.4

# Locked Low-Saturation Morandi Hydrological Design Palette
PAL: Dict[str, str] = {
    "canopy": "#5B8A72",       # Canopy green water primary (GOSIF GPP)
    "canopy_light": "#A3BFA8", # Canopy green water secondary (MODIS NIRv / light fill)
    "quickflow": "#7FA6B8",    # Surface storm quickflow
    "streamflow": "#4A749C",   # Channel streamflow
    "baseflow": "#2E5275",     # Groundwater baseflow
    "twsa": "#23334F",         # Terrestrial total water storage (CSR GRACE)
    "gwsa": "#5C6784",         # Deep groundwater / JPL GRACE storage
    "twsa_sub": "#5C6784",     # Alias for deep groundwater / secondary GRACE
    "hotspot": "#C46D5E",      # False-relief window / interception hotspot / delay
    "ochre": "#D4A373",        # Warm sand ochre (transition / irrigation / SMSA)
    "neutral": "#8D99AE",      # Neutral reference line
    "stone": "#E3E6E1",        # Soft stone divider / shaded drought background
    "land_bg": "#F2F3F0",      # Ultra-light warm grey continental base
    "coast": "#B8C0C8",        # Subtle coastline / border stroke (0.35 pt)
    "ink": "#1F242B",          # Crisp charcoal typography
    "spine": "#39404A",        # Subtle 0.6 pt axis spine
}

_GDF_CACHE: Dict[str, gpd.GeoDataFrame] = {}


def setup_logger(name: str, log_filename: str) -> logging.Logger:
    log_path = PROJECT_ROOT / "outputs" / "logs" / log_filename
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for d in (FIG_MAIN_DIR, FIG_ED_DIR, FIG_SUPP_DIR):
        d.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def configure_nature_water_rc() -> None:
    """Enforce exact Nature Portfolio typography & 0.6 pt vector stroke grammar across all 31 figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.0,
            "axes.labelweight": "normal",
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "legend.title_fontsize": 7.0,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.edgecolor": PAL["spine"],
            "axes.labelcolor": PAL["ink"],
            "xtick.color": PAL["ink"],
            "ytick.color": PAL["ink"],
            "text.color": PAL["ink"],
            "axes.grid": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def despine(ax: plt.Axes, keep_bottom: bool = True, keep_left: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(keep_bottom)
    ax.spines["left"].set_visible(keep_left)
    if keep_bottom:
        ax.spines["bottom"].set_linewidth(0.6)
    if keep_left:
        ax.spines["left"].set_linewidth(0.6)
    ax.grid(False)


def add_panel_label(
    ax: plt.Axes,
    letter: str,
    x: float = -0.13,
    y: float = 1.08,
    fontsize: float = 10.0,
) -> Text:
    """Bold lowercase panel label (10 pt) placed safely outside top-left above title baseline."""
    t = ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PAL["ink"],
        clip_on=False,
    )
    t._is_panel_label = True  # type: ignore[attr-defined]
    return t


def p_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "P = n/a"
    if p < 1e-4:
        return "P < 0.0001"
    if p < 0.001:
        return f"P = {p:.4f}"
    if p < 0.01:
        return f"P = {p:.3f}"
    return f"P = {p:.2f}"


def make_lag_diverging_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_lag_div",
        [
            (0.00, "#4F7F6E"),
            (0.20, "#A3BFA8"),
            (0.2857, "#F5F5F2"),
            (0.50, "#DFC29B"),
            (0.76, "#C46D5E"),
            (1.00, "#85382E"),
        ],
        N=256,
    )


def make_sequential_risk_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_risk_seq",
        [
            (0.00, "#F2F3F0"),
            (0.24, "#BDD0C4"),
            (0.50, "#D4A373"),
            (0.76, "#C46D5E"),
            (1.00, "#6E2B23"),
        ],
        N=256,
    )


def make_hexbin_morandi_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_hex_seq",
        [
            (0.00, "#F4F6F7"),
            (0.25, "#C7D6DF"),
            (0.55, "#7FA6B8"),
            (0.80, "#4A749C"),
            (1.00, "#23334F"),
        ],
        N=256,
    )


def load_lev_gdf(level: int = 5, simplify_tol: float = 0.06) -> gpd.GeoDataFrame:
    key = f"lev0{level}_{simplify_tol}"
    if key not in _GDF_CACHE:
        gpkg = RAW_DIR / "hydroatlas" / f"BasinATLAS_v10_lev0{level}.gpkg"
        gdf = gpd.read_file(gpkg, columns=["HYBAS_ID", "UP_AREA", "SUB_AREA", "geometry"])
        gdf["HYBAS_ID"] = gdf["HYBAS_ID"].astype(np.int64)
        gdf["geometry"] = gdf["geometry"].simplify(simplify_tol, preserve_topology=True)
        _GDF_CACHE[key] = gdf
    return _GDF_CACHE[key]


def style_geo_ax(ax: plt.Axes, extent: Optional[List[float]] = None, global_map: bool = True) -> None:
    if global_map:
        ax.set_global()
    elif extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor=PAL["land_bg"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("110m"), linewidth=0.25, edgecolor="#D0D6DC", zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), linewidth=0.35, edgecolor=PAL["coast"], zorder=4)
    ax.spines["geo"].set_linewidth(0.5)
    ax.spines["geo"].set_edgecolor("#AEB6BF")


def gaussian_kde_1d(vals: np.ndarray, grid: np.ndarray, bw_scale: float = 1.0) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return np.zeros_like(grid)
    sd = max(float(np.std(v, ddof=1)), 1e-6)
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    sigma = min(sd, iqr / 1.349) if iqr > 1e-6 else sd
    bw = max(0.9 * sigma * (v.size ** (-0.2)) * bw_scale, 1e-4)
    z = (grid[:, None] - v[None, :]) / bw
    return np.exp(-0.5 * z * z).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))


def smooth_monotone_curve(x: np.ndarray, y: np.ndarray, n_pts: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.interpolate import PchipInterpolator

    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    x_dense = np.linspace(float(xs.min()), float(xs.max()), n_pts)
    return x_dense, PchipInterpolator(xs, ys)(x_dense)


def audit_bbox_overlaps(fig: plt.Figure) -> Tuple[int, List[str]]:
    """
    Phase 3.1 Microscope Auditor:
      1. Figure-wide cross-subplot & intra-subplot collision check across:
         - All `ax.texts` (including bold panel labels `a-f` and direct curve labels)
         - Subplot titles (`ax.title`, `_left_title`, `_right_title`) -> catches Panel-Label-vs-Title!
         - Axis titles (`ax.xaxis.label`, `ax.yaxis.label`)
         - Tick labels adjacent to direct curve labels across neighboring subplots
         - Legend boxes (`ax.get_legend()`)
      2. Marker-Clipping audit on scatter `PathCollection` artists: flags focal point markers
         (`n <= 30` points) sitting within 1.5% of axis limits while `clip_on=True`.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues: List[str] = []
    fig_items: List[Tuple[int, str, str, mpl.transforms.Bbox]] = []

    def _shrink(bb: mpl.transforms.Bbox, pad: float = 0.35) -> mpl.transforms.Bbox:
        return mpl.transforms.Bbox.from_bounds(
            bb.x0 + pad, bb.y0 + pad, max(0.4, bb.width - 2 * pad), max(0.4, bb.height - 2 * pad)
        )

    for ax_idx, ax in enumerate(fig.axes):
        # 1. Explicit text annotations & panel labels
        for txt in ax.texts:
            if not txt.get_visible():
                continue
            s = txt.get_text().strip()
            if not s:
                continue
            bb = txt.get_window_extent(renderer=renderer)
            if bb.width < 1.5 or bb.height < 1.5:
                continue
            kind = "PanelLabel" if getattr(txt, "_is_panel_label", False) else "Text"
            fig_items.append((ax_idx, kind, s.replace("\n", " ")[:28], _shrink(bb, 0.35)))

        # 2. Titles (center, left, right) -> catches PanelLabel-vs-Title collisions!
        for t_attr in ("title", "_left_title", "_right_title"):
            t_obj = getattr(ax, t_attr, None)
            if t_obj is not None and t_obj.get_visible():
                st = t_obj.get_text().strip()
                if st:
                    bb_t = t_obj.get_window_extent(renderer=renderer)
                    if bb_t.width > 1.5 and bb_t.height > 1.5:
                        fig_items.append((ax_idx, "Title", st.replace("\n", " ")[:28], _shrink(bb_t, 1.0)))

        # 3. Axis labels & Y-tick labels (skip Cartopy GeoAxes and ax.axis('off') where axes are hidden)
        if ax.axison and not isinstance(ax, GeoAxes):
            for ax_lbl, axis_obj, lkind in (
                (ax.xaxis.label, ax.xaxis, "XLabel"),
                (ax.yaxis.label, ax.yaxis, "YLabel"),
            ):
                if axis_obj.get_visible() and ax_lbl is not None and ax_lbl.get_visible():
                    sl = ax_lbl.get_text().strip()
                    if sl:
                        bb_l = ax_lbl.get_window_extent(renderer=renderer)
                        if bb_l.width > 1.5 and bb_l.height > 1.5:
                            fig_items.append((ax_idx, lkind, sl.replace("\n", " ")[:24], _shrink(bb_l, 1.0)))

            # 4. In-bounds Y-tick labels (catches cross-subplot collision like Panel b labels hitting Panel c y-ticks)
            if ax.yaxis.get_visible():
                y_lo_t, y_hi_t = min(ax.get_ylim()), max(ax.get_ylim())
                for yt in ax.get_yticklabels():
                    if yt.get_visible():
                        yp_t = yt.get_position()[1]
                        if not (y_lo_t - 1e-6 <= yp_t <= y_hi_t + 1e-6):
                            continue
                        sy = yt.get_text().strip()
                        if sy:
                            bb_y = yt.get_window_extent(renderer=renderer)
                            if bb_y.width > 1.5 and bb_y.height > 1.5:
                                fig_items.append((ax_idx, "YTick", sy.replace("\n", " ")[:22], _shrink(bb_y, 1.1)))

        # 5. Legend bounding box
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            bb_leg = leg.get_window_extent(renderer=renderer)
            if bb_leg.width > 2.0 and bb_leg.height > 2.0:
                fig_items.append((ax_idx, "Legend", "LegendBox", _shrink(bb_leg, 1.3)))

        # 6. Marker-Clipping Check for focal scatter nodes (<= 30 points)
        if not isinstance(ax, GeoAxes):
            is_polar = ax.name == "polar"
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            x_lo, x_hi = min(xlim), max(xlim)
            y_lo, y_hi = min(ylim), max(ylim)
            xr = max(x_hi - x_lo, 1e-9)
            yr = max(y_hi - y_lo, 1e-9)
            for coll in ax.collections:
                if isinstance(coll, PathCollection) and coll.get_visible() and coll.get_clip_on():
                    offs = coll.get_offsets()
                    if 1 <= len(offs) <= 30:
                        pts = np.asarray(offs, dtype=float)
                        if is_polar:
                            # On polar plots, theta=0 or theta=thetamin/thetamax with clip_on=True clips half the marker!
                            tmin = np.deg2rad(ax.get_thetamin())
                            tmax = np.deg2rad(ax.get_thetamax())
                            near_theta = (np.abs(pts[:, 0] - tmin) < 0.015) | (np.abs(pts[:, 0] - tmax) < 0.015)
                            near_r = (pts[:, 1] > y_hi - 0.015 * yr)
                            if np.any(near_theta | near_r):
                                issues.append(f"ax[{ax_idx}] MarkerClip(polar): focal marker on boundary with clip_on=True")
                        else:
                            near_x = (pts[:, 0] < x_lo + 0.012 * xr) | (pts[:, 0] > x_hi - 0.012 * xr)
                            near_y = (pts[:, 1] < y_lo + 0.012 * yr) | (pts[:, 1] > y_hi - 0.012 * yr)
                            if np.any(near_x | near_y):
                                issues.append(f"ax[{ax_idx}] MarkerClip: focal marker on axis edge with clip_on=True")

    n_it = len(fig_items)
    for i in range(n_it):
        ai, ki, si, bbi = fig_items[i]
        for j in range(i + 1, n_it):
            aj, kj, sj, bbj = fig_items[j]
            # Skip YTick-vs-YTick or YTick-vs-YLabel inside same axes unless PanelLabel/Text hits them
            if ai == aj and ki in ("YTick", "YLabel", "XLabel") and kj in ("YTick", "YLabel", "XLabel"):
                continue
            if bbi.overlaps(bbj):
                issues.append(f"ax[{ai}]{ki}('{si}') <-> ax[{aj}]{kj}('{sj}')")

    return len(issues), issues


def save_publication_figure(
    fig: plt.Figure,
    out_stem: Path,
    dpi: int = 600,
    logger: Optional[logging.Logger] = None,
) -> int:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    n_ov, details = audit_bbox_overlaps(fig)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    if logger is not None:
        if n_ov == 0:
            logger.info(f"Saved {out_stem.name}.{{pdf,png}} (dpi={dpi}) | Microscope audit: 0 collisions / 0 clipped markers")
        else:
            logger.warning(
                f"Saved {out_stem.name}.{{pdf,png}} (dpi={dpi}) | Microscope warnings ({n_ov}): {details[:6]}"
            )
    plt.close(fig)
    return n_ov
