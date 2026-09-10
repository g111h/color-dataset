# -*- coding: utf-8 -*-
"""Combined CIELAB trajectory and perceptual response overview for C1-C12.

Output:
  - data_design/analysis_cielab_trajectory_response_overview.svg
  - data_image/analysis_cielab_trajectory_response_overview.pdf
"""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from paper_figure_layout import (
    FIG_W,
    FONT_SIZE_ANNOTATION,
    PANEL_HSPACE,
    PANEL_WSPACE,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_shared_xy_axis_scale,
    atlas_visible_x_bounds,
    canonical_full_panel_width_inches,
    FONT_SIZE_LEGEND,
    add_axes_legend,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
    validate_shared_xy_axis_scale,
)


ROOT = Path(__file__).resolve().parents[1]
LAB_FILE = ROOT / "data" / "Lab训练总表.csv"
IMAGE_DIR = ROOT / "data_image"
DESIGN_DIR = ROOT / "data_design"
OUTPUT_SVG = DESIGN_DIR / "analysis_cielab_trajectory_response_overview.svg"
OUTPUT_PDF = IMAGE_DIR / "analysis_cielab_trajectory_response_overview.pdf"

CLASS_NAMES = {
    "C1": "Ochre", "C2": "Cinnabar", "C3": "Realgar", "C4": "Orpiment",
    "C5": "Malachite", "C6": "Azurite", "C7": "Shell White",
    "C8": "Madder", "C9": "Indigo", "C10": "Carbon Black Ink",
    "C11": "Wisteria Purple", "C12": "Grass Green",
}
CLASS_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#D9AE00",
    "C5": "#238B6B", "C6": "#2759B8", "C7": "#B8A99A",
    "C8": "#CB3A56", "C9": "#2F5582", "C10": "#211815",
    "C11": "#9662A2", "C12": "#79A85B",
}
PANEL_SPECS = [
    {
        "groups": [f"C{i}" for i in range(1, 8)],
        "path_title": "(a) Particle-size trajectories",
        "bar_title": "(d) Particle-size response",
        "direction": "G1 \u2192 G4",
    },
    {
        "groups": ["C8", "C9", "C10"],
        "path_title": "(b) Dilution trajectories",
        "bar_title": "(e) Dilution response",
        "direction": "8.33% \u2192 1.96%",
    },
    {
        "groups": ["C11", "C12"],
        "path_title": "(c) Formulation-ratio trajectories",
        "bar_title": "(f) Formulation-ratio response",
        "direction": "20% \u2192 80%",
    },
]
LABEL_PATTERN = re.compile(r"^(C(?:[1-9]|1[0-2]))-([1-4])$")
TRAJECTORY_PANEL_BOX_ASPECT = 0.78
TRAJECTORY_SHARED_PAD_FRACTION = 0.06
TRAJECTORY_X_LABEL_PAD = 3
RESPONSE_PANEL_HEIGHT_RATIO = 0.50


def read_lab_samples() -> pd.DataFrame:
    """Read the 12 classes × 4 prepared gradient samples."""
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            source = pd.read_csv(LAB_FILE, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise RuntimeError(f"Unable to read {LAB_FILE}")

    df = source[source["Label"].astype(str).str.match(LABEL_PATTERN)].copy()
    df[["Group", "Gradient"]] = df["Label"].str.extract(LABEL_PATTERN)
    df["Gradient"] = df["Gradient"].astype(int)
    df["Hue_deg"] = np.mod(np.degrees(np.arctan2(df["b"], df["a"])), 360.0)
    df = df.sort_values(["Group", "Gradient"]).reset_index(drop=True)
    if len(df) != 48:
        raise ValueError(f"Expected 48 samples (12 classes × 4 gradients), found {len(df)}")
    return df


def delta_e00(row_a: pd.Series, row_b: pd.Series) -> float:
    lab_a = row_a[["L", "a", "b"]].to_numpy(dtype=float)
    lab_b = row_b[["L", "a", "b"]].to_numpy(dtype=float)
    return float(colour.delta_E(lab_a, lab_b, method="CIE 2000"))


def summarize_response(df: pd.DataFrame) -> pd.DataFrame:
    """Compute total perceptual response as Σ adjacent ΔE₀₀ for every class."""
    rows = []
    for number in range(1, 13):
        group = f"C{number}"
        part = df[df["Group"] == group].sort_values("Gradient").reset_index(drop=True)
        adjacent = [delta_e00(part.iloc[i], part.iloc[i + 1]) for i in range(3)]
        unwrapped_hue = np.degrees(np.unwrap(np.radians(part["Hue_deg"].to_numpy(float))))
        net_hue_rotation = float(unwrapped_hue[-1] - unwrapped_hue[0])
        if number <= 7:
            family = "Mineral pigment"
        elif number <= 10:
            family = "Organic colorant" if number <= 9 else "Ink"
        else:
            family = "Composite organic colorant"
        rows.append({
            "Group": group,
            "Pigment": CLASS_NAMES[group],
            "Family": family,
            "Response_intensity": float(sum(adjacent)),
            "Adjacent_ΔE₀₀_G1_G2": adjacent[0],
            "Adjacent_ΔE₀₀_G2_G3": adjacent[1],
            "Adjacent_ΔE₀₀_G3_G4": adjacent[2],
            "Net_hue_rotation_deg": net_hue_rotation,
            "Absolute_hue_rotation_deg": abs(net_hue_rotation),
        })
    return pd.DataFrame(rows)


def common_response_y_scale(summary: pd.DataFrame) -> tuple[float, np.ndarray]:
    max_response = float(summary["Response_intensity"].max())
    y_upper = float(np.ceil(max_response * 1.15 / 5.0) * 5.0)
    y_upper = max(5.0, y_upper)
    tick_step = max(5.0, float(np.ceil((y_upper / 3.0) / 5.0) * 5.0))
    y_ticks = np.arange(0, y_upper + tick_step * 0.5, tick_step)
    if y_ticks[-1] < y_upper:
        y_ticks = np.append(y_ticks, y_upper)
    return y_upper, y_ticks


def apply_trajectory_panel_box(ax: plt.Axes) -> None:
    ax.set_aspect("auto", adjustable="box")
    ax.set_box_aspect(TRAJECTORY_PANEL_BOX_ASPECT)


def make_combined_figure() -> tuple[plt.Figure, tuple[plt.Axes, ...], tuple[plt.Axes, ...]]:
    """Create a compressed 2×3 layout with matched trajectory panel boxes."""
    visible_left, visible_right = atlas_visible_x_bounds()
    top_panel_width_in = canonical_full_panel_width_inches()
    top = 0.80
    bottom = 0.08
    usable_height_fraction = top - bottom
    fig_h = top_panel_width_in * (
        TRAJECTORY_PANEL_BOX_ASPECT + RESPONSE_PANEL_HEIGHT_RATIO + PANEL_HSPACE
    ) / usable_height_fraction
    fig = plt.figure(figsize=(FIG_W, fig_h), facecolor="white")
    local_wspace = 0.24
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[TRAJECTORY_PANEL_BOX_ASPECT, RESPONSE_PANEL_HEIGHT_RATIO],
        width_ratios=[1, 1, 1],
        hspace=PANEL_HSPACE,
        wspace=local_wspace,
        left=visible_left,
        right=visible_right,
        top=top,
        bottom=bottom,
    )
    path_axes = tuple(fig.add_subplot(gs[0, col]) for col in range(3))
    response_axes = tuple(fig.add_subplot(gs[1, col]) for col in range(3))
    return fig, path_axes, response_axes


def draw_trajectory_panel(ax: plt.Axes, df: pd.DataFrame, groups: list[str], title: str, direction: str) -> None:
    panel = df[df["Group"].isin(groups)]
    for group in groups:
        part = panel[panel["Group"] == group].sort_values("Gradient")
        a = part["a"].to_numpy(float)
        b = part["b"].to_numpy(float)
        color = CLASS_COLORS[group]
        ax.plot(
            a, b,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=4.5,
        )
        ax.scatter(a[0], b[0], color=color, marker="o", s=34,
                   edgecolors="white", linewidths=0.5, zorder=4)
        ax.scatter(a[-1], b[-1], color=color, marker="D", s=38,
                   edgecolors="white", linewidths=0.5, zorder=4)

    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_title(title, pad=10)
    ax.text(
        0.03, 0.97, direction,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FONT_SIZE_ANNOTATION,
        color="#444444",
    )
    ax.grid(True, alpha=0.28)
    apply_axis_typography(ax)
    ax.xaxis.labelpad = TRAJECTORY_X_LABEL_PAD
    apply_fixed_y_label_position(ax)
    apply_trajectory_panel_box(ax)
    handles = [
        Line2D(
            [0], [0],
            color=CLASS_COLORS[group],
            marker="o",
            linewidth=1.7,
            markersize=5,
            label=group,
        )
        for group in groups
    ]
    legend = add_axes_legend(
        ax,
        handles=handles,
        ncol=1,
        loc="upper right",
    )
    legend.set_frame_on(False)


def draw_response_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    groups: list[str],
    title: str,
    *,
    y_upper: float,
    y_ticks: np.ndarray,
    annotate_hue: bool = False,
) -> None:
    part = summary.set_index("Group").loc[groups].reset_index()
    x = np.arange(len(part))
    values = part["Response_intensity"].to_numpy(float)
    bars = ax.bar(
        x,
        values,
        color=[CLASS_COLORS[group] for group in groups],
        edgecolor="#444444",
        linewidth=0.7,
        alpha=0.88,
    )
    ax.set_xticks(x, groups)
    ax.set_ylabel(r"$\Sigma$ adjacent $\Delta E_{00}$")
    ax.set_title(title)
    ax.set_ylim(0, y_upper)
    ax.set_yticks(y_ticks)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)

    for bar, value, (_, row) in zip(bars, values, part.iterrows()):
        label = f"{value:.2f}"
        if annotate_hue:
            label += f"\nΔh={row['Net_hue_rotation_deg']:+.1f}°"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + y_upper * 0.025,
            label,
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE_ANNOTATION,
        )

    apply_axis_typography(ax)
    apply_fixed_y_label_position(ax, x=-0.09)
    thin_overlapping_ticks(ax.figure, ax)


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    df = read_lab_samples()
    summary = summarize_response(df)
    y_upper, y_ticks = common_response_y_scale(summary)

    fig, path_axes, response_axes = make_combined_figure()

    for ax, spec in zip(path_axes, PANEL_SPECS):
        draw_trajectory_panel(ax, df, spec["groups"], spec["path_title"], spec["direction"])

    apply_shared_xy_axis_scale(
        path_axes,
        df["a"].to_numpy(float),
        df["b"].to_numpy(float),
        pad_fraction=TRAJECTORY_SHARED_PAD_FRACTION,
        target_tick_count=6,
    )
    for ax in path_axes:
        thin_overlapping_ticks(fig, ax)
    validate_shared_xy_axis_scale(path_axes)

    for ax, spec in zip(response_axes, PANEL_SPECS):
        draw_response_panel(
            ax,
            summary,
            spec["groups"],
            spec["bar_title"],
            y_upper=y_upper,
            y_ticks=y_ticks,
            annotate_hue=(spec["groups"] == ["C11", "C12"]),
        )

    validate_panel_geometry(fig, [(ax, None) for ax in path_axes])
    validate_panel_geometry(fig, [(ax, None) for ax in response_axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    plt.close(fig)

    print(f"Samples: {len(df)} (12 classes × 4 gradients)")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
