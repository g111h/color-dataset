# -*- coding: utf-8 -*-
"""Paper figure: sRGB occupancy, hue coverage, and class-wise chroma."""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

from paper_figure_layout import (
    FONT_SIZE_ANNOTATION,
    FONT_SIZE_COLORBAR_LABEL,
    FONT_SIZE_COLORBAR_TICK,
    FONT_SIZE_TICK,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_square_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"
LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
OUTPUT_SVG = DATA_DESIGN_DIR / "findings_srgb_hue_chroma_distribution.svg"
OUTPUT_PDF = DATA_IMAGE_DIR / "findings_srgb_hue_chroma_distribution.pdf"

CLASS_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#FACF1E",
    "C5": "#23A782", "C6": "#1D4FE2", "C7": "#FFEFE1", "C8": "#CB3A56",
    "C9": "#2F5582", "C10": "#211815", "C11": "#9662A2", "C12": "#A2CE92",
}
GROUP_PATTERN = re.compile(r"^(C\d+)-\d+$", re.IGNORECASE)
RNG = np.random.default_rng(20260706)


def read_lab_table() -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            df = pd.read_csv(LAB_TABLE, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise RuntimeError(f"Unable to read {LAB_TABLE}")
    required = {"Label", "L", "a", "b"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df.dropna(subset=["Label", "L", "a", "b"]).copy()


def add_color_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    lab = df[["L", "a", "b"]].to_numpy(dtype=float)
    rgb = np.clip(colour.XYZ_to_sRGB(colour.Lab_to_XYZ(lab)), 0.0, 1.0)
    df[["R", "G", "B"]] = rgb
    df["Chroma"] = np.hypot(df["a"], df["b"])
    df["Hue"] = np.mod(np.degrees(np.arctan2(df["b"], df["a"])), 360.0)
    return df


def extract_all_membership(label: str) -> list[str]:
    groups: list[str] = []
    for part in str(label).split("+"):
        match = GROUP_PATTERN.match(part.strip())
        if match:
            group = match.group(1).upper()
            if group not in groups:
                groups.append(group)
    return groups


def draw_lab_gamut(ax, df: pd.DataFrame) -> None:
    rgb = df[["R", "G", "B"]].to_numpy(dtype=float)
    ab = df[["a", "b"]].to_numpy(dtype=float)
    hull = ConvexHull(ab)
    ax.add_patch(Polygon(ab[hull.vertices], closed=True, facecolor="#8EC5E8",
                         edgecolor="#397BA8", linewidth=1.0, alpha=0.14, zorder=1))

    corner_rgb = np.array([
        [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 1, 1], [0, 0, 1], [1, 0, 1],
    ], dtype=float)
    corner_lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(corner_rgb))
    gamut_ab = corner_lab[:, 1:3]
    ax.add_patch(Polygon(gamut_ab, closed=True, fill=False, edgecolor="#999999",
                         linestyle="--", linewidth=1.0, alpha=0.85, zorder=2))
    density = ax.hexbin(ab[:, 0], ab[:, 1], gridsize=28, cmap="YlOrRd", mincnt=1,
                        alpha=0.36, edgecolors="none", zorder=3)
    ax.scatter(ab[:, 0], ab[:, 1], c=rgb, s=12, alpha=0.72,
               edgecolors="white", linewidths=0.18, zorder=4)
    for point, label, color in zip(
        corner_lab,
        ["Red", "Yellow", "Green", "Cyan", "Blue", "Magenta"],
        ["red", "gold", "green", "cyan", "blue", "magenta"],
    ):
        x, y = point[1], point[2]
        right = x > 90
        ax.scatter(x, y, s=30, color=color, edgecolors="white", linewidths=0.5, zorder=5)
        ax.annotate(label, (x, y), xytext=(-4 if right else 4, 0), textcoords="offset points",
                    ha="right" if right else "left", va="center", color=color,
                    fontsize=FONT_SIZE_ANNOTATION)
    # Keep the density scale entirely inside the unused lower-left panel area.
    cax = ax.inset_axes([0.075, 0.075, 0.38, 0.028])
    cbar = ax.figure.colorbar(density, cax=cax, orientation="horizontal")
    cbar.set_label("Density", fontsize=FONT_SIZE_COLORBAR_LABEL, labelpad=2)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(axis="x", labelsize=FONT_SIZE_COLORBAR_TICK, pad=1)
    ax.set_xlim(-110, 115); ax.set_ylim(-115, 105)
    ax.set_xlabel("a* (green ↔ red)"); ax.set_ylabel("b* (blue ↔ yellow)")
    ax.set_title("(a) CIELAB Gamut Occupancy", pad=12)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.30)
    ax.set_aspect("equal", adjustable="box")


def hue_coverage(hue: np.ndarray, bin_width: float = 5.0) -> tuple[float, float]:
    counts, _ = np.histogram(hue, bins=np.arange(0.0, 360.0 + bin_width, bin_width))
    # Robust coverage: ignore isolated hues representing <0.4% of all samples.
    threshold = max(2, int(np.ceil(len(hue) * 0.004)))
    covered = float(np.count_nonzero(counts >= threshold) * bin_width)
    return covered, 100.0 * covered / 360.0


def draw_hue_histogram(ax, df: pd.DataFrame) -> None:
    hue = df["Hue"].to_numpy(dtype=float)
    edges = np.arange(0.0, 360.0 + 2.0, 2.0)
    counts, _ = np.histogram(hue, bins=edges)
    occupied = (counts > 0).astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    vivid_colors = plt.cm.hsv(centers / 360.0)[:, :3]
    paper_tone = np.array([0.93, 0.91, 0.86])
    muted_colors = 0.60 * vivid_colors + 0.40 * paper_tone
    ax.bar(edges[:-1], occupied, width=2.0, align="edge",
           color=muted_colors, edgecolor="none", alpha=0.96)
    covered = int(np.count_nonzero(occupied) * 2)
    ax.set_xlim(0, 360); ax.set_xticks(np.arange(0, 361, 60))
    ax.set_ylim(0, 1); ax.set_yticks([0, 1])
    ax.set_xlabel("Hue angle (°)"); ax.set_ylabel("Occupancy")
    ax.set_title("(b) Hue Distribution", pad=12)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    ax.text(0.98, 0.95, f"Hue coverage: {covered}° / 360° ({covered / 3.6:.1f}%)",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE_ANNOTATION,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0})


def class_chroma(df: pd.DataFrame) -> dict[str, np.ndarray]:
    values = {group: [] for group in CLASS_COLORS}
    for row in df.itertuples(index=False):
        for group in extract_all_membership(row.Label):
            if group in values:
                values[group].append(float(row.Chroma))
    return {group: np.asarray(items) for group, items in values.items()}


def draw_chroma_distribution(ax, df: pd.DataFrame) -> None:
    grouped = class_chroma(df); groups = list(CLASS_COLORS)
    data = [grouped[group] for group in groups]; positions = np.arange(1, 13)
    violins = ax.violinplot(data, positions=positions, widths=0.78, showextrema=False)
    for body, group in zip(violins["bodies"], groups):
        body.set_facecolor(CLASS_COLORS[group]); body.set_edgecolor(CLASS_COLORS[group]); body.set_alpha(0.25)
    boxes = ax.boxplot(data, positions=positions, widths=0.25, patch_artist=True,
                       showfliers=False, medianprops={"color": "black", "linewidth": 1.2},
                       whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8})
    for patch, group in zip(boxes["boxes"], groups):
        patch.set_facecolor(CLASS_COLORS[group]); patch.set_alpha(0.72)
    for position, group, values in zip(positions, groups, data):
        ax.scatter(position + RNG.uniform(-0.18, 0.18, len(values)), values, s=7,
                   color=CLASS_COLORS[group], alpha=0.32, edgecolors="none", rasterized=True)
    global_min = min(values.min() for values in data)
    global_max = max(values.max() for values in data)
    ax.axhline(global_max, color="#8F3B32", linestyle="--", linewidth=1.25, zorder=6)
    ax.axhline(global_min, color="#3F6078", linestyle="--", linewidth=1.25, zorder=6)
    ax.set_xticks(positions, groups); ax.set_xlim(0.35, 12.65)
    ax.set_xlabel("Pigment group"); ax.set_ylabel("Chroma C*")
    ax.set_ylim(-5, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_title("(c) Class-Wise Chroma", pad=12)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    ax.text(0.98, 0.95, f"Max: {global_max:.1f}\nMin: {global_min:.1f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE_ANNOTATION,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0})


def main() -> None:
    DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    df = add_color_coordinates(read_lab_table())
    fig, axes = make_full_width_three_panel_figure()
    draw_lab_gamut(axes[0], df); draw_hue_histogram(axes[1], df); draw_chroma_distribution(axes[2], df)
    for ax in axes:
        apply_axis_typography(ax); apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax); apply_square_panel_box(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF); plt.close(fig)
    print(f"Rows: {len(df):,}"); print(f"Saved: {OUTPUT_SVG}"); print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
