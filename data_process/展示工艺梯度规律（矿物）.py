# -*- coding: utf-8 -*-
"""Joint particle-size / glue-ratio gradient analysis for mineral pigments C1-C7."""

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
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_legend_typography,
    apply_square_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
IMAGE_DIR = PROJECT_ROOT / "data_image"
LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
RULE_TABLE = DATA_DIR / "编号规则.csv"

SAMPLE_STATS = ANALYSIS_DIR / "矿物工艺梯度_样本指标.csv"
ADJACENT_STATS = ANALYSIS_DIR / "矿物工艺梯度_相邻梯度指标.csv"
TREND_STEM = IMAGE_DIR / "矿物工艺梯度_色度趋势"
CHANGE_STEM = IMAGE_DIR / "矿物工艺梯度_综合色差与光谱形态"
SPECTRA_STEM = IMAGE_DIR / "矿物工艺梯度_反射率曲线"

WAVELENGTHS = np.arange(380, 781)
GROUPS = [f"C{i}" for i in range(1, 8)]
PIGMENT_NAMES = {
    "C1": "Ochre", "C2": "Cinnabar", "C3": "Realgar", "C4": "Orpiment",
    "C5": "Malachite", "C6": "Azurite", "C7": "Clam White",
}
COLORS = {
    "C1": "#845A33", "C2": "#BD1E15", "C3": "#F36B1D", "C4": "#D9AE00",
    "C5": "#238B6B", "C6": "#2759B8", "C7": "#B8A99A",
}
MARKERS = ["o", "s", "^", "D"]
GRADIENT_COLORS = ["#D9D9D9", "#A9A9A9", "#6F6F6F", "#202020"]
LABEL_PATTERN = re.compile(r"^(C[1-7])-([1-4])$")


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Unable to read {path}")


def parse_second_ratio(value: object) -> float:
    numbers = re.findall(r"\d+(?:\.\d+)?", str(value))
    return float(numbers[-1]) if numbers else np.nan


def load_samples() -> tuple[pd.DataFrame, np.ndarray]:
    lab_df = read_csv(LAB_TABLE)
    rules = read_csv(RULE_TABLE)
    selected = lab_df[lab_df["Label"].astype(str).str.match(LABEL_PATTERN)].copy()
    if len(selected) != 28:
        raise ValueError(f"Expected 28 mineral gradient samples, found {len(selected)}")
    selected[["Group", "Gradient"]] = selected["Label"].str.extract(LABEL_PATTERN)
    selected["Gradient"] = selected["Gradient"].astype(int)

    rule_cols = ["编号", "目数（#）", "调胶比（颜料：胶）"]
    selected = selected.merge(rules[rule_cols], left_on="Label", right_on="编号", how="left")
    selected["Mesh"] = pd.to_numeric(selected["目数（#）"], errors="coerce")
    selected["Glue_ratio"] = selected["调胶比（颜料：胶）"].map(parse_second_ratio)
    selected["Pigment"] = selected["Group"].map(PIGMENT_NAMES)
    selected["Chroma"] = np.hypot(selected["a"], selected["b"])
    selected["Hue_deg"] = np.mod(np.degrees(np.arctan2(selected["b"], selected["a"])), 360.0)

    spectra = []
    for _, row in selected.iterrows():
        reflectance = np.array([row[f"{wl}nm_reflectance"] for wl in WAVELENGTHS], dtype=float)
        baseline = np.array([row[f"{wl}nm_baseline"] for wl in WAVELENGTHS], dtype=float)
        spectra.append(np.divide(reflectance, baseline, out=np.full_like(reflectance, np.nan), where=baseline != 0) * 100)
    spectra_array = np.asarray(spectra)
    selected["Mean_reflectance"] = np.nanmean(spectra_array, axis=1)
    selected["Visible_AUC"] = np.trapezoid(spectra_array, WAVELENGTHS, axis=1)
    selected = selected.sort_values(["Group", "Gradient"]).reset_index(drop=True)

    # Reorder spectra to match the sorted table.
    # Rebuild safely by label after sorting the metadata table.
    raw_selected = lab_df[lab_df["Label"].astype(str).str.match(LABEL_PATTERN)].copy()
    raw_spectra = {}
    for _, row in raw_selected.iterrows():
        refl = np.array([row[f"{wl}nm_reflectance"] for wl in WAVELENGTHS], dtype=float)
        base = np.array([row[f"{wl}nm_baseline"] for wl in WAVELENGTHS], dtype=float)
        raw_spectra[str(row["Label"])] = np.divide(refl, base, out=np.full_like(refl, np.nan), where=base != 0) * 100
    spectra_array = np.vstack([raw_spectra[label] for label in selected["Label"]])
    return selected, spectra_array


def signed_hue_difference(h2: float, h1: float) -> float:
    return float((h2 - h1 + 180.0) % 360.0 - 180.0)


def calculate_adjacent_metrics(samples: pd.DataFrame, spectra: np.ndarray) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        indices = samples.index[samples["Group"] == group].tolist()
        for left, right in zip(indices[:-1], indices[1:]):
            r1, r2 = samples.loc[left], samples.loc[right]
            s1, s2 = spectra[left], spectra[right]
            z1 = (s1 - np.mean(s1)) / max(np.std(s1), 1e-12)
            z2 = (s2 - np.mean(s2)) / max(np.std(s2), 1e-12)
            cosine = np.clip(np.dot(s1, s2) / (np.linalg.norm(s1) * np.linalg.norm(s2)), -1, 1)
            delta_e = float(colour.delta_E(
                np.array([r1["L"], r1["a"], r1["b"]]),
                np.array([r2["L"], r2["a"], r2["b"]]), method="CIE 2000",
            ))
            rows.append({
                "Group": group, "Pigment": PIGMENT_NAMES[group],
                "Transition": f"{int(r1['Gradient'])}→{int(r2['Gradient'])}",
                "From_gradient": int(r1["Gradient"]), "To_gradient": int(r2["Gradient"]),
                "Delta_L": float(r2["L"] - r1["L"]),
                "Delta_C": float(r2["Chroma"] - r1["Chroma"]),
                "Hue_shift_deg": signed_hue_difference(r2["Hue_deg"], r1["Hue_deg"]),
                "Delta_E00": delta_e,
                "Mean_reflectance_change": float(np.mean(s2) - np.mean(s1)),
                "Shape_zRMSE": float(np.sqrt(np.mean((z2 - z1) ** 2))),
                "Spectral_angle_deg": float(np.degrees(np.arccos(cosine))),
                "Spectral_correlation": float(np.corrcoef(s1, s2)[0, 1]),
                "Lightness_fraction_of_DE00": float(abs(r2["L"] - r1["L"]) / max(delta_e, 1e-12)),
            })
    return pd.DataFrame(rows)


def style_three_panel(fig, axes) -> None:
    for ax in axes:
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax)
        apply_legend_typography(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])


def plot_colorimetric_trends(samples: pd.DataFrame) -> None:
    fig, axes = make_full_width_three_panel_figure()
    metrics = [("L", "L*", "(a) Lightness Trend"),
               ("Chroma", "Chroma C*", "(b) Chroma Trend"),
               ("Hue_deg", "Hue angle (°)", "(c) Hue Trend")]
    for ax, (column, ylabel, title) in zip(axes, metrics):
        for group in GROUPS:
            part = samples[samples["Group"] == group]
            ax.plot(part["Gradient"], part[column], color=COLORS[group], marker="o",
                    linewidth=1.8, markersize=5, label=f"{group} {PIGMENT_NAMES[group]}")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Joint process gradient")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.35)
    axes[0].legend(loc="best", ncol=2, framealpha=0.88)
    style_three_panel(fig, axes)
    save_svg_png(fig, TREND_STEM.with_suffix(".svg"), TREND_STEM.with_suffix(".png"))
    plt.close(fig)


def plot_change_summary(samples: pd.DataFrame, adjacent: pd.DataFrame) -> None:
    fig, axes = make_full_width_three_panel_figure()
    ax_ab, ax_de, ax_shape = axes
    for group in GROUPS:
        part = samples[samples["Group"] == group]
        ax_ab.plot(part["a"], part["b"], color=COLORS[group], marker="o", linewidth=1.8,
                   label=f"{group} {PIGMENT_NAMES[group]}")
        for _, row in part.iterrows():
            ax_ab.annotate(str(int(row["Gradient"])), (row["a"], row["b"]),
                           xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax_ab.set_xlabel("a*"); ax_ab.set_ylabel("b*")
    ax_ab.set_title("(a) a*b* Gradient Trajectories"); ax_ab.grid(True, linestyle=":", alpha=0.35)
    ax_ab.legend(loc="best", ncol=2, framealpha=0.88)

    transitions = ["1→2", "2→3", "3→4"]
    x = np.arange(3)
    for group in GROUPS:
        part = adjacent[adjacent["Group"] == group].set_index("Transition").loc[transitions]
        ax_de.plot(x, part["Delta_E00"], color=COLORS[group], marker="o", linewidth=1.8)
        ax_shape.plot(x, part["Shape_zRMSE"], color=COLORS[group], marker="o", linewidth=1.8)
    for ax in (ax_de, ax_shape):
        ax.set_xticks(x, transitions); ax.set_xlabel("Adjacent gradient transition")
        ax.grid(True, linestyle=":", alpha=0.35)
    ax_de.axhline(1.0, color="#777777", linestyle="--", linewidth=1.0)
    ax_de.set_ylabel("ΔE00"); ax_de.set_title("(b) Adjacent Perceptual Difference")
    ax_shape.set_ylabel("Normalized shape RMSE")
    ax_shape.set_title("(c) Spectral-Shape Change")
    style_three_panel(fig, axes)
    save_svg_png(fig, CHANGE_STEM.with_suffix(".svg"), CHANGE_STEM.with_suffix(".png"))
    plt.close(fig)


def plot_spectra(samples: pd.DataFrame, spectra: np.ndarray) -> None:
    fig = plt.figure(figsize=(FIG_W, 8.6), facecolor="white")
    gs = GridSpec(2, 4, figure=fig, left=0.07, right=0.98, bottom=0.10, top=0.91,
                  wspace=0.30, hspace=0.42)
    axes = []
    for index, group in enumerate(GROUPS):
        ax = fig.add_subplot(gs[index // 4, index % 4]); axes.append(ax)
        part = samples[samples["Group"] == group]
        for (_, row), spectrum, color, marker in zip(
            part.iterrows(), spectra[part.index], GRADIENT_COLORS, MARKERS
        ):
            ax.plot(WAVELENGTHS, spectrum, color=color, linewidth=1.7,
                    label=f"G{int(row['Gradient'])}: {int(row['Mesh'])}#, glue {row['Glue_ratio']:.1f}")
        ax.set_xlim(380, 780); ax.set_ylim(bottom=0)
        ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance (%)")
        ax.set_title(f"{group} {PIGMENT_NAMES[group]}")
        ax.grid(True, linestyle=":", alpha=0.30)
        apply_axis_typography(ax); apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax); apply_legend_typography(ax)
        ax.legend(loc="best", framealpha=0.85)
    ax_key = fig.add_subplot(gs[1, 3]); ax_key.axis("off")
    handles = [Line2D([0], [0], color=color, marker=marker, linewidth=1.7, label=f"Gradient {i + 1}")
               for i, (color, marker) in enumerate(zip(GRADIENT_COLORS, MARKERS))]
    ax_key.legend(handles=handles, loc="center", frameon=False)
    ax_key.set_title("Joint Process Gradient")
    save_svg_png(fig, SPECTRA_STEM.with_suffix(".svg"), SPECTRA_STEM.with_suffix(".png"))
    plt.close(fig)


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True); IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    samples, spectra = load_samples()
    adjacent = calculate_adjacent_metrics(samples, spectra)
    export_cols = ["Label", "Group", "Pigment", "Gradient", "Mesh", "Glue_ratio",
                   "L", "a", "b", "Chroma", "Hue_deg", "Mean_reflectance", "Visible_AUC"]
    samples[export_cols].to_csv(SAMPLE_STATS, index=False, encoding="utf-8-sig")
    adjacent.to_csv(ADJACENT_STATS, index=False, encoding="utf-8-sig")
    plot_colorimetric_trends(samples)
    plot_change_summary(samples, adjacent)
    plot_spectra(samples, spectra)
    print(f"Samples: {len(samples)} (7 pigments × 4 gradients)")
    print(f"Saved: {SAMPLE_STATS}")
    print(f"Saved: {ADJACENT_STATS}")
    print(f"Saved figures: {TREND_STEM.name}, {CHANGE_STEM.name}, {SPECTRA_STEM.name}")


if __name__ == "__main__":
    main()
