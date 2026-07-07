# -*- coding: utf-8 -*-
"""Normalized dilution-response curves for C9, C10, and C8 plant pigments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figure_layout import (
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
ANALYSIS_DIR = ROOT / "data_analysis"
IMAGE_DIR = ROOT / "data_image"
INPUT_STATS = ANALYSIS_DIR / "植物稀释梯度_统计指标.csv"
OUTPUT_STATS = ANALYSIS_DIR / "3组植物颜料稀释响应_归一化指标.csv"
OUTPUT_SVG = IMAGE_DIR / "3组植物颜料稀释响应.svg"
OUTPUT_PNG = IMAGE_DIR / "3组植物颜料稀释响应.png"

PANEL_SPECS = [
    ("C8", "Madder", "(a) C8 Madder\nNon-Monotonic Response"),
    ("C9", "Indigo", "(b) C9 Indigo\nLightness ↑, Chroma ↓, ΔE00 ↑"),
    ("C10", "Carbon Black", "(c) C10 Carbon Black\nLightness-Dominated Response"),
]
METRICS = [
    ("L", "L*", "#D19A24", "o"),
    ("Chroma", "C*", "#27866B", "s"),
    ("Delta_E00_from_initial", "ΔE00", "#B8403A", "D"),
]


def minmax(values: pd.Series) -> pd.Series:
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - low) / (high - low)


def load_and_normalize() -> pd.DataFrame:
    if not INPUT_STATS.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_STATS}; run 展示工艺梯度规律（植物）.py first."
        )
    df = pd.read_csv(INPUT_STATS, encoding="utf-8-sig")
    required = {"Group", "Gradient", "Pigment_fraction_pct", "L", "Chroma", "Delta_E00_from_initial"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    selected = df[df["Group"].isin(["C8", "C9", "C10"])].copy()
    for group in selected["Group"].unique():
        mask = selected["Group"] == group
        for column, _, _, _ in METRICS:
            selected.loc[mask, f"{column}_normalized"] = minmax(selected.loc[mask, column])
    selected = selected.sort_values(["Group", "Gradient"]).reset_index(drop=True)
    return selected


def draw_panel(ax, df: pd.DataFrame, group: str, title: str) -> None:
    part = df[df["Group"] == group].sort_values("Gradient")
    x = part["Gradient"].to_numpy(int)
    for column, label, color, marker in METRICS:
        ax.plot(
            x, part[f"{column}_normalized"], color=color, marker=marker,
            linewidth=2.1, markersize=5.5, label=label,
        )
    fraction_labels = [f"{value:.2f}" for value in part["Pigment_fraction_pct"]]
    ax.set_xticks(x, fraction_labels)
    ax.set_xlabel("Pigment fraction (%)")
    ax.set_ylabel("Normalized response")
    ax.set_ylim(-0.06, 1.08)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_title(title, pad=9)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.35)
    ax.legend(loc="best", framealpha=0.88)


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_normalize()
    df.to_csv(OUTPUT_STATS, index=False, encoding="utf-8-sig")

    fig, axes = make_full_width_three_panel_figure()
    for ax, (group, _name, title) in zip(axes, PANEL_SPECS):
        draw_panel(ax, df, group, title)
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax)
        apply_legend_typography(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    plt.close(fig)
    print(f"Saved: {OUTPUT_STATS}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
