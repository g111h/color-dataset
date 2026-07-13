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
OUTPUT_PNG = IMAGE_DIR / "dataset_class_spectral_stability_separation_overview.png"
OUTPUT_MEMBERS = ANALYSIS_DIR / "dataset_class_stability_members.csv"
OUTPUT_CENTROIDS = ANALYSIS_DIR / "dataset_class_centroid_delta_e_matrix.csv"
OUTPUT_MEAN_SPECTRA = ANALYSIS_DIR / "dataset_class_mean_reflectance_spectra.csv"

GROUPS = tuple(f"C{i}" for i in range(1, 13))
GROUP_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#D6AD00",
    "C5": "#23866F", "C6": "#2855B8", "C7": "#C9B9AC", "C8": "#CB3A56",
    "C9": "#2F5582", "C10": "#211815", "C11": "#9662A2", "C12": "#76A96E",
}
COMPONENT_RE = re.compile(r"^(C(?:[1-9]|1[0-2]))-[1-4]$", re.IGNORECASE)
WL_MIN, WL_MAX = 380, 700
JITTER_WIDTH = 0.18
LOCAL_PANEL_WIDTH_RATIOS = [1.00, 0.82, 1.18]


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
        members.loc[part.index, "Delta_E00_to_class_centroid"] = [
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
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#8FA3B8", edgecolor="none", alpha=0.25))
    labels.append("P25–P75 class range")
    add_axes_legend(ax, handles=handles, labels=labels, ncol=2, loc="best")


def draw_intra_class_distribution(ax, members: pd.DataFrame) -> None:
    values = [
        members.loc[members["Group"] == group, "Delta_E00_to_class_centroid"].to_numpy(float)
        for group in GROUPS
    ]
    positions = np.arange(1, len(GROUPS) + 1)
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
    ax.set_xticks(positions, GROUPS, rotation=45, ha="right")
    ax.set_xlim(0.4, len(GROUPS) + 0.6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Class")
    ax.set_ylabel("ΔE00 to class centroid")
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
    off_diagonal = matrix[~np.eye(len(GROUPS), dtype=bool)]
    vmax = float(np.percentile(off_diagonal, 95))
    norm = PowerNorm(gamma=0.72, vmin=0, vmax=vmax)
    image = ax.imshow(matrix, cmap=scientific_blue_cmap(), norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(GROUPS)), GROUPS, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(GROUPS)), GROUPS)
    ax.set_xlabel("Class centroid (column)")
    ax.set_ylabel("Class centroid (row)")
    ax.set_title("(c) Inter-Class Separation", pad=8)
    annotation_size = dense_grid_annotation_size(len(GROUPS))
    for row in range(len(GROUPS)):
        for column in range(len(GROUPS)):
            value = float(matrix[row, column])
            level = float(norm(min(value, vmax))) if value > 0 else 0.0
            ax.text(
                column, row, f"{value:.1f}", ha="center", va="center",
                fontsize=annotation_size,
                color="white" if level > 0.62 else "black",
            )
    cbar = ax.figure.colorbar(image, cax=cbar_ax)
    cbar.set_label("Centroid ΔE00 (P95 cap)")
    apply_colorbar_typography(cbar)


def make_local_three_panel_layout(fig):
    """Allocate extra width to the heatmap bundle by narrowing panel (b).

    This is deliberately local to this figure.  The heatmap bundle receives
    1.18 column units; after its label/colorbar/tick slots, the heatmap itself
    has approximately the same physical width as panel (a).
    """
    visible_left, visible_right = lab_visible_x_bounds()
    outer = GridSpec(
        1, 3, figure=fig,
        width_ratios=LOCAL_PANEL_WIDTH_RATIOS,
        wspace=LAB_COMBINED_PANEL_WSPACE,
        left=visible_left, right=visible_right,
        top=LAB_COMBINED_MARGIN_TOP, bottom=LAB_COMBINED_MARGIN_BOTTOM,
    )
    ax_spectra = fig.add_subplot(outer[0, 0])
    ax_distribution = fig.add_subplot(outer[0, 1])
    heatmap_bundle = outer[0, 2].subgridspec(
        1, 4,
        width_ratios=PANEL_CBAR_WIDTH_RATIOS,
        wspace=PANEL_CBAR_WSPACE,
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
    members[["Sample_ID", "Group", "L", "a", "b", "Delta_E00_to_class_centroid"]].to_csv(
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
        apply_fixed_y_label_position(ax)
        apply_flexible_panel_box(ax)
    apply_axis_typography(ax_heatmap)
    apply_fixed_y_label_position(ax_heatmap)
    apply_square_panel_box(ax_heatmap)
    ax_heatmap.set_anchor("W")
    thin_overlapping_ticks(fig, ax_spectra)
    validate_panel_geometry(fig, panels[:2])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    plt.close(fig)

    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_MEMBERS}")
    print(f"Saved: {OUTPUT_CENTROIDS}")
    print(f"Saved: {OUTPUT_MEAN_SPECTRA}")
    for group in GROUPS:
        print(f"{group}: n={int((members['Group'] == group).sum())}")


if __name__ == "__main__":
    main()
