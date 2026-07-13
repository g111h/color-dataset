# -*- coding: utf-8 -*-
"""Representative reflectance evidence for C6, C9, and C12 process responses."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figure_layout import (
    FONT_SIZE_ANNOTATION,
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
DATA_DIR = ROOT / "data"
ANALYSIS_DIR = ROOT / "data_analysis"
IMAGE_DIR = ROOT / "data_image"
DESIGN_DIR = ROOT / "data_design"
LAB_FILE = DATA_DIR / "Lab训练总表.csv"
RULE_FILE = DATA_DIR / "编号规则.csv"
OUTPUT_CSV = ANALYSIS_DIR / "analysis_representative_reflectance_evidence_stats.csv"
OUTPUT_SVG = DESIGN_DIR / "analysis_representative_reflectance_evidence.svg"
OUTPUT_PNG = IMAGE_DIR / "analysis_representative_reflectance_evidence.png"

WAVELENGTHS = np.arange(380, 781)
GROUPS = ["C6", "C9", "C12"]
LABEL_PATTERN = re.compile(r"^(C(?:6|9|12))-([1-4])$")
PANEL_TITLES = {
    "C6": "(a) C6 Azurite\nMineral Peak Enhancement",
    "C9": "(b) C9 Indigo\nReflectance Lift after Dilution",
    "C12": "(c) C12 Sap Green\nFormula-Driven Spectral-Shape Change",
}
LINE_COLORS = {
    "C6": ["#BFD4ED", "#86ACD5", "#4E7FB7", "#244F87"],
    "C9": ["#243A5A", "#49698E", "#7F9DBA", "#B8CAD9"],
    "C12": ["#D8E4CD", "#AFC99B", "#7FA862", "#4F7438"],
}


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Unable to read {path}")


def parse_last_number(value: object) -> float:
    numbers = re.findall(r"\d+(?:\.\d+)?", str(value))
    return float(numbers[-1]) if numbers else np.nan


def parse_first_percent(value: object) -> float:
    numbers = re.findall(r"(\d+(?:\.\d+)?)%", str(value))
    return float(numbers[0]) if numbers else np.nan


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    lab = read_csv(LAB_FILE)
    rules = read_csv(RULE_FILE)
    df = lab[lab["Label"].astype(str).str.match(LABEL_PATTERN)].copy()
    df[["Group", "Gradient"]] = df["Label"].str.extract(LABEL_PATTERN)
    df["Gradient"] = df["Gradient"].astype(int)
    dilution_col = next(c for c in rules.columns if "稀释度" in c)
    formula_col = next(c for c in rules.columns if "配方" in c)
    rule_cols = ["编号", "目数（#）", "调胶比（颜料：胶）", dilution_col, formula_col]
    df = df.merge(rules[rule_cols], left_on="Label", right_on="编号", how="left")
    df["Mesh"] = pd.to_numeric(df["目数（#）"], errors="coerce")
    df["Glue_ratio"] = df["调胶比（颜料：胶）"].map(parse_last_number)
    df["Pigment_fraction_pct"] = pd.to_numeric(df[dilution_col], errors="coerce") * 100
    df["First_component_pct"] = df[formula_col].map(parse_first_percent)
    df = df.sort_values(["Group", "Gradient"]).reset_index(drop=True)

    raw = {str(row["Label"]): row for _, row in lab[lab["Label"].astype(str).str.match(LABEL_PATTERN)].iterrows()}
    spectra = []
    for label in df["Label"]:
        row = raw[label]
        reflectance = np.array([row[f"{wl}nm_reflectance"] for wl in WAVELENGTHS], dtype=float)
        baseline = np.array([row[f"{wl}nm_baseline"] for wl in WAVELENGTHS], dtype=float)
        spectra.append(np.divide(reflectance, baseline, out=np.full_like(reflectance, np.nan), where=baseline != 0) * 100)
    spectra = np.asarray(spectra)
    if len(df) != 12:
        raise ValueError(f"Expected 12 samples, found {len(df)}")
    return df, spectra


def legend_label(row: pd.Series) -> str:
    gradient = int(row["Gradient"])
    if row["Group"] == "C6":
        return f"G{gradient}: {int(row['Mesh'])}#, glue {row['Glue_ratio']:.1f}"
    if row["Group"] == "C9":
        return f"G{gradient}: {row['Pigment_fraction_pct']:.2f}%"
    return f"G{gradient}: {row['First_component_pct']:.0f}% first component"


def evidence_text(group: str, spectra: np.ndarray) -> tuple[str, dict]:
    first, last = spectra[0], spectra[-1]
    if group == "C6":
        mask = (WAVELENGTHS >= 420) & (WAVELENGTHS <= 560)
        first_peak, last_peak = float(np.max(first[mask])), float(np.max(last[mask]))
        return f"Peak R: {first_peak:.1f}% → {last_peak:.1f}%", {
            "Metric": "Peak reflectance (420–560 nm)", "G1": first_peak, "G4": last_peak,
            "Change": last_peak - first_peak,
        }
    if group == "C9":
        first_mean, last_mean = float(np.mean(first)), float(np.mean(last))
        return f"Mean R: {first_mean:.1f}% → {last_mean:.1f}%", {
            "Metric": "Mean visible reflectance", "G1": first_mean, "G4": last_mean,
            "Change": last_mean - first_mean,
        }
    z1 = (first - first.mean()) / max(first.std(), 1e-12)
    z4 = (last - last.mean()) / max(last.std(), 1e-12)
    shape_rmse = float(np.sqrt(np.mean((z4 - z1) ** 2)))
    return f"G1–G4 shape RMSE: {shape_rmse:.2f}", {
        "Metric": "Normalized spectral-shape RMSE", "G1": 0.0, "G4": shape_rmse,
        "Change": shape_rmse,
    }


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    df, spectra = load_data()
    fig, axes = make_full_width_three_panel_figure()
    evidence_rows = []

    for ax, group in zip(axes, GROUPS):
        part = df[df["Group"] == group]
        group_spectra = spectra[part.index]
        for (_, row), spectrum, color in zip(part.iterrows(), group_spectra, LINE_COLORS[group]):
            ax.plot(WAVELENGTHS, spectrum, color=color, linewidth=2.1, label=legend_label(row))
        annotation, evidence = evidence_text(group, group_spectra)
        evidence_rows.append({"Group": group, **evidence})
        ax.text(
            0.97, 0.05, annotation, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FONT_SIZE_ANNOTATION,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2.0},
        )
        ax.set_xlim(380, 780)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance (%)")
        ax.set_title(PANEL_TITLES[group], pad=9)
        ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.32)
        ax.legend(loc="best", framealpha=0.88)
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax)
        apply_legend_typography(ax)

    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    pd.DataFrame(evidence_rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    plt.close(fig)
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
