# -*- coding: utf-8 -*-
"""Perceptual process-response intensity overview for pigment classes C1-C12."""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figure_layout import (
    FONT_SIZE_ANNOTATION,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_square_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
LAB_FILE = ROOT / "data" / "Lab训练总表.csv"
ANALYSIS_DIR = ROOT / "data_analysis"
IMAGE_DIR = ROOT / "data_image"
OUTPUT_CSV = ANALYSIS_DIR / "12类工艺响应强度.csv"
OUTPUT_SVG = IMAGE_DIR / "12类工艺响应强度.svg"
OUTPUT_PNG = IMAGE_DIR / "12类工艺响应强度.png"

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
LABEL_PATTERN = re.compile(r"^(C(?:[1-9]|1[0-2]))-([1-4])$")


def read_samples() -> pd.DataFrame:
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
        raise ValueError(f"Expected 48 samples, found {len(df)}")
    return df


def delta_e00(row_a: pd.Series, row_b: pd.Series) -> float:
    lab_a = row_a[["L", "a", "b"]].to_numpy(dtype=float)
    lab_b = row_b[["L", "a", "b"]].to_numpy(dtype=float)
    return float(colour.delta_E(lab_a, lab_b, method="CIE 2000"))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for number in range(1, 13):
        group = f"C{number}"
        part = df[df["Group"] == group].sort_values("Gradient").reset_index(drop=True)
        adjacent = [delta_e00(part.iloc[i], part.iloc[i + 1]) for i in range(3)]
        endpoint = delta_e00(part.iloc[0], part.iloc[-1])
        unwrapped_hue = np.degrees(np.unwrap(np.radians(part["Hue_deg"].to_numpy(float))))
        net_hue_rotation = float(unwrapped_hue[-1] - unwrapped_hue[0])
        if number <= 7:
            family = "Mineral"
            metric = "Total adjacent ΔE00"
            response = float(sum(adjacent))
        elif number <= 10:
            family = "Plant"
            metric = "Endpoint ΔE00 (highest vs lowest fraction)"
            response = endpoint
        else:
            family = "Composite plant"
            metric = "Total ΔE00 trajectory length"
            response = float(sum(adjacent))
        rows.append({
            "Group": group,
            "Pigment": CLASS_NAMES[group],
            "Family": family,
            "Response_metric": metric,
            "Response_intensity": response,
            "Adjacent_DE00_G1_G2": adjacent[0],
            "Adjacent_DE00_G2_G3": adjacent[1],
            "Adjacent_DE00_G3_G4": adjacent[2],
            "Endpoint_DE00_G1_G4": endpoint,
            "Net_hue_rotation_deg": net_hue_rotation,
            "Absolute_hue_rotation_deg": abs(net_hue_rotation),
        })
    return pd.DataFrame(rows)


def draw_bars(ax, summary: pd.DataFrame, groups: list[str], title: str, ylabel: str,
              annotate_hue: bool = False) -> None:
    part = summary.set_index("Group").loc[groups].reset_index()
    x = np.arange(len(part))
    values = part["Response_intensity"].to_numpy(float)
    bars = ax.bar(x, values, color=[CLASS_COLORS[g] for g in groups],
                  edgecolor="#444444", linewidth=0.7, alpha=0.88)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(values) * (1.27 if annotate_hue else 1.18))
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.35)
    for bar, value, (_, row) in zip(bars, values, part.iterrows()):
        label = f"{value:.2f}"
        if annotate_hue:
            label += f"\nHue Δ={row['Net_hue_rotation_deg']:+.1f}°"
        ax.text(bar.get_x() + bar.get_width() / 2, value + ax.get_ylim()[1] * 0.018,
                label, ha="center", va="bottom", fontsize=FONT_SIZE_ANNOTATION)


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize(read_samples())
    summary.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    fig, axes = make_full_width_three_panel_figure()
    draw_bars(axes[0], summary, [f"C{i}" for i in range(1, 8)],
              "(a) Mineral Process Response", "Total adjacent ΔE00")
    draw_bars(axes[1], summary, ["C8", "C9", "C10"],
              "(b) Plant Dilution Response", "Endpoint ΔE00")
    draw_bars(axes[2], summary, ["C11", "C12"],
              "(c) Composite Formula Response", "Total trajectory ΔE00", annotate_hue=True)

    for ax in axes:
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    plt.close(fig)
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
