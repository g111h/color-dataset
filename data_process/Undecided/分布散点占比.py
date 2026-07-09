# -*- coding: utf-8 -*-
"""Dataset gamut coverage in CIELAB, CIE 1931 xy, and CIELCH hue space."""

from __future__ import annotations

from pathlib import Path

import colour
import colour.plotting as cplt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
from colour.models import RGB_Colourspace

from paper_figure_layout import (
    add_half_width_colorbar,
    HALF_FIG_H,
    HALF_FIG_W,
    HALF_MARGIN_BOTTOM,
    HALF_MARGIN_LEFT,
    HALF_MARGIN_RIGHT,
    HALF_MARGIN_TOP,
    adaptive_scatter_size,
    apply_axis_typography,
    apply_colorbar_typography,
    apply_legend_typography,
    finalize_half_width_axis,
    make_half_width_figure,
    save_svg_png,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_AB_SVG = DATA_IMAGE_DIR / "ab分布散点图.svg"
OUTPUT_AB_PNG = DATA_IMAGE_DIR / "ab分布散点图.png"
OUTPUT_CIE_SVG = DATA_IMAGE_DIR / "CIE 1931色度图.svg"
OUTPUT_CIE_PNG = DATA_IMAGE_DIR / "CIE 1931色度图.png"
OUTPUT_WHEEL_SVG = DATA_IMAGE_DIR / "色轮分布图.svg"
OUTPUT_WHEEL_PNG = DATA_IMAGE_DIR / "色轮分布图.png"

SAMPLE_INTERVAL = 5


def read_table(directory: Path, stem_hint: str) -> pd.DataFrame:
    for suffix in (".csv", ".xlsx", ".xls"):
        candidates = sorted(directory.glob(f"*{stem_hint}*{suffix}"))
        if not candidates:
            continue
        path = candidates[0]
        print(f"Reading: {path}")
        if suffix == ".csv":
            for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
                try:
                    return pd.read_csv(path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
        return pd.read_excel(path)
    raise FileNotFoundError(f"No table matching {stem_hint!r} in {directory}")


def build_bruce_rgb() -> RGB_Colourspace:
    xr, yr = 0.6400, 0.3300
    xg, yg = 0.2800, 0.6500
    xb, yb = 0.1500, 0.0600
    whitepoint = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]
    xw, yw = whitepoint
    primaries = np.array([
        [xr / yr, xg / yg, xb / yb],
        [1.0, 1.0, 1.0],
        [(1 - xr - yr) / yr, (1 - xg - yg) / yg, (1 - xb - yb) / yb],
    ])
    white_xyz = np.array([xw / yw, 1.0, (1 - xw - yw) / yw])
    matrix_to_xyz = primaries * np.linalg.solve(primaries, white_xyz)
    colourspace = RGB_Colourspace(
        "Bruce RGB",
        np.array([[xr, yr], [xg, yg], [xb, yb]]),
        whitepoint,
    )
    colourspace.matrix_RGB_to_XYZ = matrix_to_xyz
    colourspace.matrix_XYZ_to_RGB = np.linalg.inv(matrix_to_xyz)
    colourspace.cctf_decoding = lambda value: np.where(value >= 0, value**2.2, -((-value) ** 2.2))
    colourspace.cctf_encoding = lambda value: np.where(value >= 0, value ** (1 / 2.2), -((-value) ** (1 / 2.2)))
    return colourspace


BRUCE_RGB = build_bruce_rgb()


def get_colourspace(name: str):
    spaces = colour.RGB_COLOURSPACES
    normalized = str(name).lower()
    if "srgb" in normalized:
        return spaces["sRGB"]
    if "adobe" in normalized:
        return spaces["Adobe RGB (1998)"]
    if "apple" in normalized:
        return spaces["Apple RGB"]
    if "bruce" in normalized:
        return BRUCE_RGB
    if "pal" in normalized or "secam" in normalized:
        return spaces["Pal/Secam"]
    if "smpte" in normalized:
        return spaces["SMPTE C"]
    print(f"Unknown color space {name!r}; falling back to sRGB")
    return spaces["sRGB"]


def reconstruct_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["WorkingSpace"] = df["WorkingSpace"].astype(str).str.strip()
    df[["R_norm", "G_norm", "B_norm"]] = df[["R(Red)", "G(Green)", "B(Blue)"]] / 255.0
    df[["L_recon", "a_recon", "b_recon", "x_recon", "y_recon"]] = 0.0
    for name in sorted(df["WorkingSpace"].unique()):
        mask = df["WorkingSpace"] == name
        colourspace = get_colourspace(name)
        linear_rgb = colourspace.cctf_decoding(df.loc[mask, ["R_norm", "G_norm", "B_norm"]].to_numpy())
        xyz = linear_rgb @ colourspace.matrix_RGB_to_XYZ.T
        df.loc[mask, ["L_recon", "a_recon", "b_recon"]] = colour.XYZ_to_Lab(
            xyz, illuminant=colourspace.whitepoint,
        )
        df.loc[mask, ["x_recon", "y_recon"]] = colour.XYZ_to_xy(xyz)
    return df


def sample_rgb_gamut(n: int = 40) -> np.ndarray:
    values = np.linspace(0, 1, n)
    u, v = np.meshgrid(values, values)
    u, v = u.ravel(), v.ravel()
    faces = [
        np.c_[np.zeros_like(u), u, v], np.c_[np.ones_like(u), u, v],
        np.c_[u, np.zeros_like(u), v], np.c_[u, np.ones_like(u), v],
        np.c_[u, v, np.zeros_like(u)], np.c_[u, v, np.ones_like(u)],
    ]
    return np.vstack(faces)


def compute_geometry(df: pd.DataFrame) -> dict:
    ab = df[["a_recon", "b_recon"]].to_numpy(dtype=float)
    xy = df[["x_recon", "y_recon"]].to_numpy(dtype=float)
    dataset_hull_ab = ConvexHull(ab)
    dataset_hull_xy = ConvexHull(xy)

    srgb = colour.RGB_COLOURSPACES["sRGB"]
    rgb_surface = sample_rgb_gamut()
    xyz_surface = colour.RGB_to_XYZ(
        rgb_surface, srgb.whitepoint, srgb.whitepoint, srgb.matrix_RGB_to_XYZ,
    )
    lab_surface = colour.XYZ_to_Lab(xyz_surface, illuminant=srgb.whitepoint)
    xy_surface = colour.XYZ_to_xy(xyz_surface)
    srgb_hull_ab = ConvexHull(lab_surface[:, 1:])
    srgb_hull_xy = ConvexHull(xy_surface)
    return {
        "ab": ab,
        "xy": xy,
        "dataset_boundary_ab": ab[dataset_hull_ab.vertices],
        "dataset_boundary_xy": xy[dataset_hull_xy.vertices],
        "srgb_boundary_ab": lab_surface[:, 1:][srgb_hull_ab.vertices],
        "coverage_ab": dataset_hull_ab.volume / srgb_hull_ab.volume * 100,
        "coverage_xy": dataset_hull_xy.volume / srgb_hull_xy.volume * 100,
        "srgb": srgb,
    }


def plot_ab_distribution(df: pd.DataFrame, geometry: dict) -> None:
    fig, ax = make_half_width_figure()
    ab = geometry["ab"]
    sampled = np.arange(0, len(df), SAMPLE_INTERVAL)
    colors = np.clip(df[["R(Red)", "G(Green)", "B(Blue)"]].to_numpy() / 255.0, 0, 1)
    point_size = adaptive_scatter_size(fig, ax, len(sampled))

    ax.add_patch(Polygon(
        geometry["srgb_boundary_ab"], fill=False, edgecolor="gray", linewidth=1.5,
        linestyle="--", alpha=0.65, label="sRGB gamut",
    ))
    ax.add_patch(Polygon(
        geometry["dataset_boundary_ab"], fill=True, facecolor="#8EC5E8", alpha=0.14,
        edgecolor="#397BA8", linewidth=1.2, label="Dataset boundary",
    ))
    density = ax.hexbin(
        ab[:, 0], ab[:, 1], gridsize=35, cmap="YlOrRd", alpha=0.38,
        edgecolors="none", mincnt=1, zorder=3,
    )
    ax.scatter(
        ab[sampled, 0], ab[sampled, 1], c=colors[sampled], s=point_size,
        alpha=0.76, edgecolors="white", linewidths=0.25, zorder=4,
        label=f"Pigment samples (n={len(sampled)})",
    )

    corner_rgb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    corner_lab = colour.XYZ_to_Lab(
        colour.RGB_to_XYZ(corner_rgb, geometry["srgb"].whitepoint, geometry["srgb"].whitepoint,
                          geometry["srgb"].matrix_RGB_to_XYZ),
        illuminant=geometry["srgb"].whitepoint,
    )
    for lab, label, color in zip(
        corner_lab,
        ["Red", "Green", "Blue", "Yellow", "Magenta", "Cyan"],
        ["red", "green", "blue", "gold", "magenta", "cyan"],
    ):
        ax.plot(lab[1], lab[2], "o", color=color, markersize=6, markeredgecolor="white", zorder=6)
        # Keep labels for right-edge gamut corners inside the fixed half-width canvas.
        is_right_edge = lab[1] > 90
        ax.annotate(
            label, (lab[1], lab[2]),
            xytext=(-4 if is_right_edge else 4, 0), textcoords="offset points",
            ha="right" if is_right_edge else "left", va="center", color=color,
        )

    cbar = add_half_width_colorbar(fig, ax, density)
    cbar.set_label("Sample density")
    apply_colorbar_typography(cbar)
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_title("CIELAB Gamut Coverage")
    ax.grid(True, alpha=0.25, linestyle=":", linewidth=0.8)
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.4)
    ax.axvline(0, color="gray", linewidth=0.8, alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right", framealpha=0.92)
    finalize_half_width_axis(fig, ax)
    apply_legend_typography(ax)
    save_svg_png(fig, OUTPUT_AB_SVG, OUTPUT_AB_PNG)
    plt.close(fig)


def plot_cie1931(df: pd.DataFrame, geometry: dict) -> None:
    fig, ax = cplt.plot_RGB_colourspaces_in_chromaticity_diagram_CIE1931(
        ["Adobe RGB (1998)"], show_whitepoints=True, title="", standalone=False,
        figsize=(HALF_FIG_W, HALF_FIG_H),
    )
    fig.set_size_inches(HALF_FIG_W, HALF_FIG_H, forward=True)
    ax.set_position([
        HALF_MARGIN_LEFT, HALF_MARGIN_BOTTOM,
        HALF_MARGIN_RIGHT - HALF_MARGIN_LEFT,
        HALF_MARGIN_TOP - HALF_MARGIN_BOTTOM,
    ])
    sampled = np.arange(0, len(df), SAMPLE_INTERVAL)
    colors = np.clip(df[["R(Red)", "G(Green)", "B(Blue)"]].to_numpy() / 255.0, 0, 1)
    size = adaptive_scatter_size(fig, ax, len(sampled))
    ax.add_patch(Polygon(
        geometry["dataset_boundary_xy"], fill=True, facecolor="#8EC5E8", alpha=0.14,
        edgecolor="#397BA8", linewidth=1.2, label="Dataset boundary", zorder=2,
    ))
    ax.scatter(
        geometry["xy"][sampled, 0], geometry["xy"][sampled, 1], c=colors[sampled],
        s=size, alpha=0.76, edgecolors="white", linewidths=0.25, zorder=4,
        label=f"Pigment samples (n={len(sampled)})",
    )
    ax.set_title("CIE 1931 Chromaticity Distribution")
    ax.set_xlabel("CIE x")
    ax.set_ylabel("CIE y")
    ax.legend(loc="upper right", framealpha=0.92)
    finalize_half_width_axis(fig, ax)
    apply_legend_typography(ax)
    save_svg_png(fig, OUTPUT_CIE_SVG, OUTPUT_CIE_PNG)
    plt.close(fig)


def plot_hue_wheel(df: pd.DataFrame) -> None:
    fig, ax = make_half_width_figure(projection="polar")
    sampled = np.arange(0, len(df), SAMPLE_INTERVAL)
    colors = np.clip(df[["R(Red)", "G(Green)", "B(Blue)"]].to_numpy() / 255.0, 0, 1)
    hue = np.deg2rad(df["H(ab)"].to_numpy(dtype=float))
    chroma = df["C(ab)"].to_numpy(dtype=float)
    size = adaptive_scatter_size(fig, ax, len(sampled))
    ax.scatter(
        hue[sampled], chroma[sampled], c=colors[sampled], s=size,
        edgecolors="white", linewidths=0.35, alpha=0.82, zorder=10,
    )
    ax.set_title("CIELCH Hue Distribution", pad=18)
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"])
    # A normal polar ylabel occupies the same slot as the 180-degree tick.
    # Use a fixed canvas-level label so both remain readable.
    ax.set_ylabel("")
    fig.text(0.055, 0.50, "Chroma C*", rotation=90, va="center", ha="center")
    ax.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    apply_axis_typography(ax)
    save_svg_png(fig, OUTPUT_WHEEL_SVG, OUTPUT_WHEEL_PNG)
    plt.close(fig)


def main() -> None:
    df = read_table(DATA_ANALYSIS_DIR, "训练集_集成总表")
    df = reconstruct_coordinates(df)
    geometry = compute_geometry(df)
    print(f"Rows: {len(df):,}")
    print(f"CIELAB coverage: {geometry['coverage_ab']:.2f}%")
    print(f"CIE xy coverage: {geometry['coverage_xy']:.2f}%")

    plot_ab_distribution(df, geometry)
    plot_cie1931(df, geometry)
    plot_hue_wheel(df)
    print(f"Saved: {OUTPUT_AB_SVG}, {OUTPUT_AB_PNG}")
    print(f"Saved: {OUTPUT_CIE_SVG}, {OUTPUT_CIE_PNG}")
    print(f"Saved: {OUTPUT_WHEEL_SVG}, {OUTPUT_WHEEL_PNG}")


if __name__ == "__main__":
    main()
