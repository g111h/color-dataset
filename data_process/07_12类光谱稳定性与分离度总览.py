# -*- coding: utf-8 -*-
"""Twelve-class spectral, intra-class, and inter-class overview.

Class definition
----------------
Ci contains four prepared variants and six distinct-level same-class mixtures.
Self mixtures such as Ci-1+Ci-1 are excluded because they duplicate a prepared
endpoint, so each class has n=10.  Cross-class mixtures are also excluded
because they have no unique class label.
"""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from paper_figure_layout import (
    FIG_W,
    LAB_COMBINED_MARGIN_BOTTOM,
    LAB_COMBINED_MARGIN_TOP,
    LAB_COMBINED_PANEL_WSPACE,
    PANEL_CBAR_WIDTH_RATIOS,
    PANEL_CBAR_WSPACE,
    add_axes_legend,
    apply_axis_typography,
    apply_colorbar_typography,
    apply_fixed_y_label_position,
    apply_flexible_panel_box,
    apply_square_panel_box,
    dense_grid_annotation_size,
    lab_combined_fig_height,
    lab_visible_x_bounds,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "Lab训练总表.csv"
ANALYSIS_DIR = ROOT / "data_analysis"
IMAGE_DIR = ROOT / "data_image"
DESIGN_DIR = ROOT / "data_design"
OUTPUT_SVG = DESIGN_DIR / "dataset_class_spectral_stability_separation_overview.svg"
OUTPUT_PDF = IMAGE_DIR / "dataset_class_spectral_stability_separation_overview.pdf"
OUTPUT_MEMBERS = ANALYSIS_DIR / "dataset_class_stability_members.csv"
OUTPUT_CENTROIDS = ANALYSIS_DIR / "dataset_class_centroid_delta_e_matrix.csv"
OUTPUT_MEAN_SPECTRA = ANALYSIS_DIR / "dataset_class_mean_reflectance_spectra.csv"

GROUPS = tuple(f"C{i}" for i in range(1, 13))
DELTA_E00_COLUMN = "ΔE₀₀_to_class_centroid"
GROUP_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#D6AD00",
    "C5": "#23866F", "C6": "#2855B8", "C7": "#C9B9AC", "C8": "#CB3A56",
    "C9": "#2F5582", "C10": "#211815", "C11": "#9662A2", "C12": "#76A96E",
}
COMPONENT_RE = re.compile(r"^(C(?:[1-9]|1[0-2]))-[1-4]$", re.IGNORECASE)
WL_MIN, WL_MAX = 380, 700
JITTER_WIDTH = 0.18
CLASS_TICK_SPACING = 1.18
CLASS_X_LEFT_PAD = 0.48
CLASS_X_RIGHT_PAD = 0.12
CLASS_TICK_LABEL_PAD = 6
LOCAL_PANEL_WIDTH_RATIOS = [1.12, 0.82, 1.20]
LOCAL_PANEL_WSPACE = 0.28
LOCAL_Y_LABEL_X = -0.115
LOCAL_HEATMAP_Y_LABEL_X = -0.150
LOCAL_HEATMAP_CBAR_WIDTH_RATIOS = [1.00, 0.060, 0.060, 0.055]
LOCAL_HEATMAP_CBAR_WSPACE = 0.095


def set_class_xticks(ax, positions: np.ndarray) -> None:
    ax.set_xticks(positions, GROUPS, rotation=45, ha="center")
    ax.tick_params(axis="x", which="major", pad=CLASS_TICK_LABEL_PAD)
    for label in ax.get_xticklabels():
        label.set_rotation_mode("anchor")


def parse_exclusive_class(sample_id: object) -> str | None:
    """Return Ci only when every component belongs to the same valid class."""
    if pd.isna(sample_id):
        return None
    parts = [part.strip().upper() for part in str(sample_id).split("+")]
    if len(parts) not in (1, 2) or any(COMPONENT_RE.fullmatch(part) is None for part in parts):
        return None
    groups = [part.split("-", 1)[0] for part in parts]
    if len(set(groups)) != 1:
        return None
    if len(parts) == 2 and parts[0] == parts[1]:
        return None
    return groups[0]


def load_class_data() -> tuple[pd.DataFrame, list[str]]:
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Measured Lab table not found: {DATA_CSV}")
    source = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
    required = {"Label", "L", "a", "b"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    spectral_columns = [f"{wavelength}nm_reflectance" for wavelength in range(WL_MIN, WL_MAX + 1)]
    missing_spectra = [column for column in spectral_columns if column not in source.columns]
    if missing_spectra:
        raise ValueError(f"Missing reflectance columns, e.g. {missing_spectra[:3]}")

    data = source[["Label", "L", "a", "b", *spectral_columns]].copy()
    data["Sample_ID"] = data["Label"].astype(str).str.replace(r"\s+", "", regex=True)
    data["Group"] = data["Sample_ID"].map(parse_exclusive_class)
    data = data[data["Group"].isin(GROUPS)].copy()
    for column in ("L", "a", "b", *spectral_columns):
        data[column] = pd.to_numeric(data[column], errors="raise")
    counts = data.groupby("Group").size().reindex(GROUPS, fill_value=0)
    invalid = counts[counts != 10]
    if not invalid.empty:
        raise ValueError(f"Expected n=10 for every class; got {invalid.to_dict()}")
    return data.reset_index(drop=True), spectral_columns


def compute_class_statistics(
    data: pd.DataFrame, spectral_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    members = data.copy()
    centroids: dict[str, np.ndarray] = {}
    spectral_summary: dict[str, np.ndarray] = {}
    for group in GROUPS:
        part = members[members["Group"] == group]
        labs = part[["L", "a", "b"]].to_numpy(float)
        centroid = labs.mean(axis=0)
        centroids[group] = centroid
        class_spectra = part[spectral_columns].to_numpy(float)
        spectral_summary[group] = class_spectra.mean(axis=0)
        spectral_summary[f"{group}_P25"] = np.percentile(class_spectra, 25, axis=0)
        spectral_summary[f"{group}_P75"] = np.percentile(class_spectra, 75, axis=0)
        members.loc[part.index, DELTA_E00_COLUMN] = [
            float(colour.delta_E(lab, centroid, method="CIE 2000")) for lab in labs
        ]

    matrix = np.zeros((len(GROUPS), len(GROUPS)), dtype=float)
    for row, group_a in enumerate(GROUPS):
        for column, group_b in enumerate(GROUPS):
            matrix[row, column] = float(
                colour.delta_E(centroids[group_a], centroids[group_b], method="CIE 2000")
            )
    centroid_frame = pd.DataFrame(matrix, index=GROUPS, columns=GROUPS)
    spectra_frame = pd.DataFrame(
        {"Wavelength_nm": np.arange(WL_MIN, WL_MAX + 1), **spectral_summary}
    )
    return members, centroid_frame, spectra_frame


def draw_mean_spectra(ax, spectra: pd.DataFrame) -> None:
    wavelengths = spectra["Wavelength_nm"].to_numpy(float)
    for group in GROUPS:
        ax.fill_between(
            wavelengths,
            spectra[f"{group}_P25"],
            spectra[f"{group}_P75"],
            color=GROUP_COLORS[group],
            alpha=0.13,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            wavelengths, spectra[group], color=GROUP_COLORS[group],
            linewidth=1.55, alpha=0.95, label=group, zorder=2,
        )
    ax.set_xlim(WL_MIN, WL_MAX)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Mean reflectance (%)")
    ax.set_title("(a) Mean Reflectance Spectra", pad=8)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.24)
    legend_labels = list(GROUPS)
    handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markersize=6.2,
            markerfacecolor=GROUP_COLORS[group],
            markeredgecolor=GROUP_COLORS[group],
            label=group,
        )
        for group in legend_labels
    ]
    labels = legend_labels
    handles.append(Patch(facecolor="#8FA3B8", edgecolor="none", alpha=0.25))
    labels.append("P25–P75 range")
    ax._class_spectra_legend_handles = handles
    ax._class_spectra_legend_labels = labels


def draw_intra_class_distribution(ax, members: pd.DataFrame) -> None:
    values = [
        members.loc[members["Group"] == group, DELTA_E00_COLUMN].to_numpy(float)
        for group in GROUPS
    ]
    positions = 1.0 + np.arange(len(GROUPS)) * CLASS_TICK_SPACING
    box = ax.boxplot(
        values, positions=positions, widths=0.54, patch_artist=True,
        showfliers=False,
        medianprops={"color": "#17212B", "linewidth": 1.25},
        whiskerprops={"color": "#52606D", "linewidth": 0.9},
        capprops={"color": "#52606D", "linewidth": 0.9},
    )
    for patch, group in zip(box["boxes"], GROUPS):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_edgecolor(GROUP_COLORS[group])
        patch.set_alpha(0.55)
    for position, group, group_values in zip(positions, GROUPS, values):
        jitter = np.linspace(-JITTER_WIDTH, JITTER_WIDTH, len(group_values))
        order = np.argsort(group_values, kind="stable")
        ax.scatter(
            position + jitter,
            group_values[order],
            s=13,
            color=GROUP_COLORS[group],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.88,
            zorder=3,
        )
    set_class_xticks(ax, positions)
    ax.set_xlim(positions[0] - CLASS_X_LEFT_PAD, positions[-1] + CLASS_X_RIGHT_PAD)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Class")
    ax.set_ylabel(r"$\Delta E_{00}$ to class centroid")
    ax.set_title("(b) Intra-Class Stability", pad=8)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.28)


def scientific_blue_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "scientific_blue",
        ["#F7FBFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6",
         "#4292C6", "#2171B5", "#08519C", "#08306B"],
        N=256,
    )


def draw_centroid_heatmap(ax, cbar_ax, centroid_matrix: pd.DataFrame) -> None:
    matrix = centroid_matrix.to_numpy(float)
    x_positions = np.arange(len(GROUPS)) * CLASS_TICK_SPACING
    x_edges = np.empty(len(GROUPS) + 1, dtype=float)
    x_edges[1:-1] = (x_positions[:-1] + x_positions[1:]) / 2
    x_edges[0] = x_positions[0] - CLASS_TICK_SPACING / 2
    x_edges[-1] = x_positions[-1] + CLASS_TICK_SPACING / 2
    y_edges = np.arange(len(GROUPS) + 1, dtype=float) - 0.5
    off_diagonal = matrix[~np.eye(len(GROUPS), dtype=bool)]
    vmax = float(np.percentile(off_diagonal, 95))
    norm = PowerNorm(gamma=0.72, vmin=0, vmax=vmax)
    image = ax.pcolormesh(
        x_edges, y_edges, matrix, cmap=scientific_blue_cmap(), norm=norm,
        shading="flat",
    )
    set_class_xticks(ax, x_positions)
    ax.set_yticks(np.arange(len(GROUPS)), GROUPS)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(len(GROUPS) - 0.5, -0.5)
    ax.set_xlabel("Class centroid (column)")
    ax.set_ylabel("Class centroid (row)")
    ax.set_title("(c) Inter-Class Separation", pad=8)
    annotation_size = dense_grid_annotation_size(len(GROUPS))
    for row in range(len(GROUPS)):
        for column in range(len(GROUPS)):
            value = float(matrix[row, column])
            level = float(norm(min(value, vmax))) if value > 0 else 0.0
            ax.text(
                x_positions[column], row, f"{value:.1f}", ha="center", va="center",
                fontsize=annotation_size,
                color="white" if level > 0.62 else "black",
            )
    cbar = ax.figure.colorbar(image, cax=cbar_ax)
    cbar.set_label(r"Centroid $\Delta E_{00}$ (P95 cap)")
    apply_colorbar_typography(cbar)
    cbar.ax.yaxis.labelpad = 0
    cbar.ax.tick_params(axis="y", pad=5)


def center_heatmap_colorbar_label(fig, ax_heatmap, cbar_ax) -> None:
    """Center the colorbar label visually between heatmap and colorbar."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    heatmap_bbox = ax_heatmap.get_window_extent(renderer)
    cbar_bbox = cbar_ax.get_window_extent(renderer)
    label = cbar_ax.yaxis.label
    if not label.get_text():
        return

    target_center_x = (heatmap_bbox.x1 + cbar_bbox.x0) / 2
    x_axes = (target_center_x - cbar_bbox.x0) / cbar_bbox.width
    cbar_ax.yaxis.set_label_coords(x_axes, 0.5)

    # Refine using the rendered label bbox, so the visible text—not just the
    # label anchor—is centered in the inter-slot gap.
    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_bbox = label.get_window_extent(renderer)
        label_center_x = (label_bbox.x0 + label_bbox.x1) / 2
        x_axes += (target_center_x - label_center_x) / cbar_bbox.width
        cbar_ax.yaxis.set_label_coords(x_axes, 0.5)


def align_xaxis_labels(fig, axes, *, figure_y: float = 0.175) -> None:
    """Force x-axis label anchors onto the same horizontal figure line."""
    for ax in axes:
        label = ax.xaxis.label
        if not label.get_text():
            continue
        ax_box = ax.get_position()
        axes_y = (figure_y - ax_box.y0) / ax_box.height
        ax.xaxis.set_label_coords(0.5, axes_y)
        label.set_horizontalalignment("center")
        label.set_verticalalignment("center")


def make_local_three_panel_layout(fig):
    """Allocate extra width to the heatmap bundle by narrowing panel (b).

    This is deliberately local to this figure.  The heatmap bundle receives
    1.18 column units; after its label/colorbar/tick slots, the heatmap itself
    has approximately the same physical width as panel (a).
    """
    visible_left, visible_right = lab_visible_x_bounds()
    local_bottom = 0.26
    outer = GridSpec(
        1, 3, figure=fig,
        width_ratios=LOCAL_PANEL_WIDTH_RATIOS,
        wspace=LOCAL_PANEL_WSPACE,
        left=visible_left, right=visible_right,
        top=LAB_COMBINED_MARGIN_TOP, bottom=local_bottom,
    )
    ax_spectra = fig.add_subplot(outer[0, 0])
    ax_distribution = fig.add_subplot(outer[0, 1])
    heatmap_bundle = outer[0, 2].subgridspec(
        1, 4,
        width_ratios=LOCAL_HEATMAP_CBAR_WIDTH_RATIOS,
        wspace=LOCAL_HEATMAP_CBAR_WSPACE,
    )
    ax_heatmap = fig.add_subplot(heatmap_bundle[0, 0])
    cbar_ax = fig.add_subplot(heatmap_bundle[0, 2])
    panels = [(ax_spectra, None), (ax_distribution, None), (ax_heatmap, cbar_ax)]
    return panels


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    data, spectral_columns = load_class_data()
    members, centroid_matrix, mean_spectra = compute_class_statistics(data, spectral_columns)
    members[["Sample_ID", "Group", "L", "a", "b", DELTA_E00_COLUMN]].to_csv(
        OUTPUT_MEMBERS, index=False, encoding="utf-8-sig"
    )
    centroid_matrix.to_csv(OUTPUT_CENTROIDS, encoding="utf-8-sig")
    mean_spectra.to_csv(OUTPUT_MEAN_SPECTRA, index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(FIG_W, lab_combined_fig_height()), facecolor="white")
    panels = make_local_three_panel_layout(fig)
    ax_spectra, ax_distribution, ax_heatmap = (panel[0] for panel in panels)
    cbar_ax = panels[2][1]
    assert cbar_ax is not None
    draw_mean_spectra(ax_spectra, mean_spectra)
    draw_intra_class_distribution(ax_distribution, members)
    draw_centroid_heatmap(ax_heatmap, cbar_ax, centroid_matrix)

    for ax in (ax_spectra, ax_distribution):
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax, x=LOCAL_Y_LABEL_X)
        apply_flexible_panel_box(ax)
    apply_axis_typography(ax_heatmap)
    apply_fixed_y_label_position(ax_heatmap, x=LOCAL_HEATMAP_Y_LABEL_X)
    apply_square_panel_box(ax_heatmap)
    ax_heatmap.set_anchor("E")
    center_heatmap_colorbar_label(fig, ax_heatmap, cbar_ax)
    thin_overlapping_ticks(fig, ax_spectra)
    fig.canvas.draw()
    legend_handles = ax_spectra._class_spectra_legend_handles
    legend_labels = ax_spectra._class_spectra_legend_labels
    class_legend = ax_spectra.legend(
        handles=legend_handles[:-1],
        labels=legend_labels[:-1],
        loc="upper left",
        bbox_to_anchor=(0.00, 1.00),
        ncol=4,
        frameon=False,
        fancybox=False,
        fontsize=14,
        handlelength=0.7,
        handletextpad=0.25,
        columnspacing=0.48,
        labelspacing=0.18,
        borderpad=0.15,
    )
    ax_spectra.add_artist(class_legend)
    ax_spectra.legend(
        handles=legend_handles[-1:],
        labels=legend_labels[-1:],
        loc="upper left",
        bbox_to_anchor=(0.56, 1.00),
        ncol=1,
        frameon=False,
        fancybox=False,
        fontsize=14,
        handlelength=0.7,
        handletextpad=0.25,
        columnspacing=0.5,
        labelspacing=0.18,
        borderpad=0.15,
    )
    align_xaxis_labels(fig, (ax_spectra, ax_distribution, ax_heatmap))
    validate_panel_geometry(fig, panels[:2])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    plt.close(fig)

    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_MEMBERS}")
    print(f"Saved: {OUTPUT_CENTROIDS}")
    print(f"Saved: {OUTPUT_MEAN_SPECTRA}")
    for group in GROUPS:
        print(f"{group}: n={int((members['Group'] == group).sum())}")


if __name__ == "__main__":
    main()
