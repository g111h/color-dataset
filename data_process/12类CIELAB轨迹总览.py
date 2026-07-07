# -*- coding: utf-8 -*-
"""Three-panel 3D CIELAB trajectory overview for pigment classes C1-C12."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figure_layout import (
    FONT_SIZE_TICK,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_legend_typography,
    apply_square_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
LAB_FILE = ROOT / "data" / "Lab训练总表.csv"
IMAGE_DIR = ROOT / "data_image"
OUTPUT_SVG = IMAGE_DIR / "12类CIELAB轨迹总览.svg"
OUTPUT_PNG = IMAGE_DIR / "12类CIELAB轨迹总览.png"

CLASS_NAMES = {
    "C1": "Ochre", "C2": "Cinnabar", "C3": "Realgar", "C4": "Orpiment",
    "C5": "Malachite", "C6": "Azurite", "C7": "Clam White",
    "C8": "Madder", "C9": "Indigo", "C10": "Carbon Black",
    "C11": "Wisteria Purple", "C12": "Sap Green",
}
CLASS_COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#D9AE00",
    "C5": "#238B6B", "C6": "#2759B8", "C7": "#B8A99A",
    "C8": "#CB3A56", "C9": "#2F5582", "C10": "#211815",
    "C11": "#9662A2", "C12": "#79A85B",
}
PANELS = [
    ([f"C{i}" for i in range(1, 8)], "(a) Mineral: Gradient Trajectories", "G1 → G4"),
    (["C8", "C9", "C10"], "(b) Plant: Dilution Trajectories", "8.33% → 1.96%"),
    (["C11", "C12"], "(c) Composite Plant: Formulation Trajectories", "20% → 80%"),
]
LABEL_PATTERN = re.compile(r"^(C(?:[1-9]|1[0-2]))-([1-4])$")


def read_lab_samples() -> pd.DataFrame:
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
    df = df.sort_values(["Group", "Gradient"]).reset_index(drop=True)
    if len(df) != 48:
        raise ValueError(f"Expected 48 samples (12 × 4), found {len(df)}")
    return df


def padded_limits(values: np.ndarray, fraction: float = 0.10) -> tuple[float, float]:
    low, high = float(np.min(values)), float(np.max(values))
    span = max(high - low, 1.0)
    return low - span * fraction, high + span * fraction


def draw_panel(ax, df: pd.DataFrame, groups: list[str], title: str, direction: str) -> None:
    panel = df[df["Group"].isin(groups)]
    for group in groups:
        part = panel[panel["Group"] == group].sort_values("Gradient")
        a = part["a"].to_numpy(float)
        b = part["b"].to_numpy(float)
        color = CLASS_COLORS[group]
        ax.plot(a, b, color=color, linewidth=2.0, marker="o", markersize=4.5,
                label=f"{group} {CLASS_NAMES[group]}")
        ax.scatter(a[0], b[0], color=color, marker="o", s=34,
                   edgecolors="white", linewidths=0.5, zorder=4)
        ax.scatter(a[-1], b[-1], color=color, marker="D", s=38,
                   edgecolors="white", linewidths=0.5, zorder=4)
        ax.annotate("1", (a[0], b[0]), xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.annotate("4", (a[-1], b[-1]), xytext=(3, 3), textcoords="offset points", fontsize=8)

    ax.set_xlim(*padded_limits(panel["a"].to_numpy(float)))
    ax.set_ylim(*padded_limits(panel["b"].to_numpy(float)))
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_title(f"{title}\n{direction}", pad=10)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="best", framealpha=0.86)
    apply_axis_typography(ax)
    apply_fixed_y_label_position(ax)
    thin_overlapping_ticks(ax.figure, ax)
    apply_square_panel_box(ax)
    apply_legend_typography(ax)


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    df = read_lab_samples()
    fig, axes = make_full_width_three_panel_figure()
    for ax, (groups, title, direction) in zip(axes, PANELS):
        draw_panel(ax, df, groups, title, direction)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    plt.close(fig)
    print(f"Samples: {len(df)} (12 classes × 4 gradients)")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
