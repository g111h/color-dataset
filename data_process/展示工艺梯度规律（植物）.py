# -*- coding: utf-8 -*-
"""Dilution-gradient analysis for plant pigments C8-C10."""

from __future__ import annotations

import re
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figure_layout import (
    apply_axis_typography, apply_fixed_y_label_position, apply_legend_typography,
    apply_square_panel_box, make_full_width_three_panel_figure, save_svg_png,
    thin_overlapping_ticks, validate_panel_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"; ANALYSIS = ROOT / "data_analysis"; IMAGES = ROOT / "data_image"
LAB_FILE = DATA / "Lab训练总表.csv"; RULE_FILE = DATA / "编号规则.csv"
STATS_FILE = ANALYSIS / "植物稀释梯度_统计指标.csv"
TREND_STEM = IMAGES / "植物稀释梯度_色度与偏离趋势"
SPECTRA_STEM = IMAGES / "植物稀释梯度_反射率曲线"
WAVELENGTHS = np.arange(380, 781)
GROUPS = ["C8", "C9", "C10"]
NAMES = {"C8": "Madder", "C9": "Indigo", "C10": "Carbon Black"}
COLORS = {"C8": "#CB3A56", "C9": "#2F5582", "C10": "#211815"}
GRADIENT_COLORS = ["#242424", "#666666", "#A0A0A0", "#D0D0D0"]
PATTERN = re.compile(r"^(C(?:8|9|10))-([1-4])$")


def read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try: return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError: pass
    raise RuntimeError(f"Unable to read {path}")


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    lab = read_csv(LAB_FILE); rules = read_csv(RULE_FILE)
    df = lab[lab["Label"].astype(str).str.match(PATTERN)].copy()
    df[["Group", "Gradient"]] = df["Label"].str.extract(PATTERN); df["Gradient"] = df["Gradient"].astype(int)
    dilution_col = next(c for c in rules.columns if "稀释度" in c)
    df = df.merge(rules[["编号", dilution_col]], left_on="Label", right_on="编号", how="left")
    df["Pigment_fraction"] = pd.to_numeric(df[dilution_col], errors="coerce")
    df["Pigment_fraction_pct"] = df["Pigment_fraction"] * 100
    df["Pigment"] = df["Group"].map(NAMES)
    df["Chroma"] = np.hypot(df["a"], df["b"])
    df["Hue_deg"] = np.mod(np.degrees(np.arctan2(df["b"], df["a"])), 360)
    df = df.sort_values(["Group", "Gradient"]).reset_index(drop=True)
    raw = {str(row["Label"]): row for _, row in lab[lab["Label"].astype(str).str.match(PATTERN)].iterrows()}
    spectra = []
    for label in df["Label"]:
        row = raw[label]
        refl = np.array([row[f"{w}nm_reflectance"] for w in WAVELENGTHS], float)
        base = np.array([row[f"{w}nm_baseline"] for w in WAVELENGTHS], float)
        spectra.append(np.divide(refl, base, out=np.full_like(refl, np.nan), where=base != 0) * 100)
    spectra = np.asarray(spectra)
    df["Mean_reflectance"] = np.nanmean(spectra, axis=1)
    df["Visible_AUC"] = np.trapezoid(spectra, WAVELENGTHS, axis=1)
    df["Delta_E00_from_initial"] = 0.0
    df["Shape_zRMSE_from_initial"] = 0.0
    for group in GROUPS:
        idx = df.index[df["Group"] == group].tolist(); lab0 = df.loc[idx[0], ["L", "a", "b"]].to_numpy(float)
        s0 = spectra[idx[0]]; z0 = (s0 - s0.mean()) / max(s0.std(), 1e-12)
        for i in idx:
            labi = df.loc[i, ["L", "a", "b"]].to_numpy(float)
            zi = (spectra[i] - spectra[i].mean()) / max(spectra[i].std(), 1e-12)
            df.loc[i, "Delta_E00_from_initial"] = float(colour.delta_E(lab0, labi, method="CIE 2000"))
            df.loc[i, "Shape_zRMSE_from_initial"] = float(np.sqrt(np.mean((zi - z0) ** 2)))
    if len(df) != 12: raise ValueError(f"Expected 12 samples, found {len(df)}")
    return df, spectra


def finish(fig, axes) -> None:
    for ax in axes:
        apply_axis_typography(ax); apply_fixed_y_label_position(ax); thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax); apply_legend_typography(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])


def plot_trends(df: pd.DataFrame) -> None:
    fig, axes = make_full_width_three_panel_figure()
    specs = [("L", "L*", "(a) Lightness with Dilution"),
             ("Chroma", "Chroma C*", "(b) Chroma with Dilution"),
             ("Delta_E00_from_initial", "ΔE00 from G1", "(c) Departure from Initial Concentration")]
    for ax, (column, ylabel, title) in zip(axes, specs):
        for group in GROUPS:
            part = df[df["Group"] == group]
            ax.plot(part["Gradient"], part[column], color=COLORS[group], marker="o", linewidth=2,
                    label=f"{group} {NAMES[group]}")
        ax.set_xticks([1,2,3,4], ["8.33", "6.12", "4.00", "1.96"])
        ax.set_xlabel("Pigment fraction (%)"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=.35)
    axes[0].legend(loc="best", framealpha=.88)
    finish(fig, axes); save_svg_png(fig, TREND_STEM.with_suffix(".svg"), TREND_STEM.with_suffix(".png")); plt.close(fig)


def plot_spectra(df: pd.DataFrame, spectra: np.ndarray) -> None:
    fig, axes = make_full_width_three_panel_figure()
    for ax, group in zip(axes, GROUPS):
        part = df[df["Group"] == group]
        for (_, row), spectrum, color in zip(part.iterrows(), spectra[part.index], GRADIENT_COLORS):
            ax.plot(WAVELENGTHS, spectrum, color=color, linewidth=2,
                    label=f"G{int(row['Gradient'])}: {row['Pigment_fraction_pct']:.2f}%")
        ax.set_xlim(380,780); ax.set_ylim(bottom=0); ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance (%)"); ax.set_title(f"{group} {NAMES[group]}")
        ax.grid(True, linestyle=":", alpha=.3); ax.legend(loc="best", framealpha=.88)
    finish(fig, axes); save_svg_png(fig, SPECTRA_STEM.with_suffix(".svg"), SPECTRA_STEM.with_suffix(".png")); plt.close(fig)


def main() -> None:
    ANALYSIS.mkdir(exist_ok=True); IMAGES.mkdir(exist_ok=True)
    df, spectra = load_data()
    cols = ["Label","Group","Pigment","Gradient","Pigment_fraction","Pigment_fraction_pct",
            "L","a","b","Chroma","Hue_deg","Delta_E00_from_initial","Mean_reflectance",
            "Visible_AUC","Shape_zRMSE_from_initial"]
    df[cols].to_csv(STATS_FILE,index=False,encoding="utf-8-sig")
    plot_trends(df); plot_spectra(df,spectra)
    print(f"Saved {len(df)} samples: {STATS_FILE}")


if __name__ == "__main__": main()
