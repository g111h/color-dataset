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
    place_legend_avoiding_content,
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
OUTPUT_PDF = IMAGE_DIR / "analysis_representative_reflectance_evidence.pdf"

WAVELENGTHS = np.arange(380, 781)
GROUPS = ["C6", "C9", "C12"]
LABEL_PATTERN = re.compile(r"^(C(?:6|9|12))-([1-4])$")
PANEL_TITLES = {
    "C6": "(a) C6 Azurite Peak",
    "C9": "(b) C9 Indigo Lift",
    "C12": "(c) C12 Grass Green Response",
}
LINE_COLORS = {
    "C6": ["#BFD4ED", "#86ACD5", "#4E7FB7", "#244F87"],
    "C9": ["#243A5A", "#49698E", "#7F9DBA", "#B8CAD9"],
    "C12": ["#D8E4CD", "#AFC99B", "#7FA862", "#4F7438"],
}
RESPONSE_ARROW_COLOR = "#111111"
RESPONSE_ARROW_LENGTH_PT = 32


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
    return f"G{int(row['Gradient'])}"


def evidence_text(group: str, spectra: np.ndarray) -> tuple[str, dict]:
    first, last = spectra[0], spectra[-1]
    if group == "C6":
        mask = (WAVELENGTHS >= 420) & (WAVELENGTHS <= 560)
        first_peak, last_peak = float(np.max(first[mask])), float(np.max(last[mask]))
        return f"Peak reflectance:\n{first_peak:.1f}% → {last_peak:.1f}%", {
            "Metric": "Peak reflectance (420–560 nm)", "G1": first_peak, "G4": last_peak,
            "Change": last_peak - first_peak,
        }
    if group == "C9":
        first_mean, last_mean = float(np.mean(first)), float(np.mean(last))
        return f"Mean reflectance:\n{first_mean:.1f}% → {last_mean:.1f}%", {
            "Metric": "Mean visible reflectance", "G1": first_mean, "G4": last_mean,
            "Change": last_mean - first_mean,
        }
    z1 = (first - first.mean()) / max(first.std(), 1e-12)
    z4 = (last - last.mean()) / max(last.std(), 1e-12)
    shape_rmse = float(np.sqrt(np.mean((z4 - z1) ** 2)))
    return f"Spectral-shape change:\nG1 → G4 RMSE = {shape_rmse:.2f}", {
        "Metric": "Normalized spectral-shape RMSE", "G1": 0.0, "G4": shape_rmse,
        "Change": shape_rmse,
    }


def _bbox_overlap_area(a, b) -> float:
    overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0)
    overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(0.0, overlap_x) * max(0.0, overlap_y)


def _curve_overlap_score(ax: plt.Axes, bbox) -> float:
    score = 0.0
    for line in ax.lines:
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        if x.size < 2 or y.size < 2:
            continue
        points = ax.transData.transform(np.column_stack([x, y]))
        x0 = np.minimum(points[:-1, 0], points[1:, 0])
        x1 = np.maximum(points[:-1, 0], points[1:, 0])
        y0 = np.minimum(points[:-1, 1], points[1:, 1])
        y1 = np.maximum(points[:-1, 1], points[1:, 1])
        expanded_line_boxes = [
            type(bbox).from_extents(left - 3, bottom - 3, right + 3, top + 3)
            for left, bottom, right, top in zip(x0, y0, x1, y1)
        ]
        score += sum(_bbox_overlap_area(bbox, line_box) for line_box in expanded_line_boxes)
    return score


def _legend_anchor_name(legend) -> str:
    if legend is None:
        return ""
    return str(getattr(legend, "_loc", ""))


def add_evidence_note(ax: plt.Axes, text: str, legend=None, *, color: str = "#222222"):
    """Place evidence note last, avoiding both reflectance curves and legend."""
    # Prefer the lower area because the reflectance curves and legends usually
    # occupy the upper half. Try both sides and center before allowing upper slots.
    candidates = [
        (0.03, 0.05, "left", "bottom"),
        (0.97, 0.05, "right", "bottom"),
        (0.50, 0.05, "center", "bottom"),
        (0.03, 0.34, "left", "bottom"),
        (0.97, 0.34, "right", "bottom"),
        (0.03, 0.95, "left", "top"),
        (0.97, 0.95, "right", "top"),
    ]
    # If the legend is deliberately placed in the lower right, avoid that corner
    # until other candidates fail.
    if legend is not None and _legend_anchor_name(legend) in {"4", "lower right"}:
        candidates = [c for c in candidates if c[:2] != (0.97, 0.05)] + [(0.97, 0.05, "right", "bottom")]

    best_note = None
    best_score = float("inf")
    for x, y, ha, va in candidates:
        note = ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=FONT_SIZE_ANNOTATION,
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.0},
            zorder=30,
        )
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        note_bbox = note.get_window_extent(renderer).expanded(1.08, 1.16)
        curve_score = _curve_overlap_score(ax, note_bbox) * 20
        legend_score = 0.0
        if legend is not None:
            legend_bbox = legend.get_window_extent(renderer).expanded(1.10, 1.15)
            legend_score = _bbox_overlap_area(note_bbox, legend_bbox) * 100
        # Penalize very low labels if they cover dense bottom ticks/axis area.
        axis_bbox = ax.get_window_extent(renderer)
        border_penalty = 0.0
        if note_bbox.y0 < axis_bbox.y0 + 8:
            border_penalty += 3000
        score = curve_score + legend_score
        score += border_penalty
        if score < best_score:
            if best_note is not None:
                best_note.remove()
            best_note = note
            best_score = score
        else:
            note.remove()
        if score == 0:
            break
    return best_note


def reflectance_at(spectra: np.ndarray, wavelength: float) -> tuple[float, float]:
    """Return G1/G4 reflectance at the nearest wavelength."""
    index = int(np.argmin(np.abs(WAVELENGTHS - wavelength)))
    return float(spectra[0, index]), float(spectra[-1, index])


def draw_vertical_arrow(
    ax: plt.Axes,
    x: float,
    y_center: float,
    *,
    color: str,
    direction: str = "up",
    length_pt: float = RESPONSE_ARROW_LENGTH_PT,
):
    fig = ax.figure
    fig.canvas.draw()
    half_length_pt = length_pt / 2
    base_display = ax.transData.transform((x, y_center))
    half_length_px = half_length_pt * fig.dpi / 72
    y_plus = ax.transData.inverted().transform((base_display[0], base_display[1] + half_length_px))[1]
    half_length_data = abs(y_plus - y_center)

    y_min, y_max = ax.get_ylim()
    margin = 0.8
    y_center = min(max(y_center, y_min + half_length_data + margin), y_max - half_length_data - margin)
    y_tail = y_center - half_length_data
    y_head = y_center + half_length_data
    if direction == "down":
        y_tail, y_head = y_head, y_tail

    arrow = ax.annotate(
        "",
        xy=(x, y_head),
        xycoords="data",
        xytext=(x, y_tail),
        textcoords="data",
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "linewidth": 1.7,
            "mutation_scale": 14,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=25,
    )
    return arrow


def add_process_response_arrows(ax: plt.Axes, group: str, spectra: np.ndarray) -> list:
    """Add compact visual arrows showing the dominant spectral-response pattern."""
    color = RESPONSE_ARROW_COLOR
    arrows = []
    if group == "C6":
        # Azurite: one upward arrow at the strengthened blue-green reflection peak.
        mask = (WAVELENGTHS >= 420) & (WAVELENGTHS <= 560)
        peak_index = int(np.argmax(spectra[-1, mask]))
        peak_wavelength = float(WAVELENGTHS[mask][peak_index])
        g1_peak = float(spectra[0, mask][peak_index])
        g4_peak = float(spectra[-1, mask][peak_index])
        arrows.append(draw_vertical_arrow(
            ax,
            peak_wavelength,
            (g1_peak + g4_peak) / 2,
            color=color,
            direction="up",
        ))
    elif group == "C9":
        # Indigo: two same-direction upward arrows to summarize broad reflectance lift.
        for wavelength in (455, 665):
            g1, g4 = reflectance_at(spectra, wavelength)
            arrows.append(draw_vertical_arrow(
                ax,
                wavelength,
                (g1 + g4) / 2,
                color=color,
                direction="up",
            ))
    elif group == "C12":
        # Grass Green: opposite arrows highlight low-band decrease and high-band increase.
        left_g1, left_g4 = reflectance_at(spectra, 455)
        arrows.append(draw_vertical_arrow(
            ax,
            455,
            (left_g1 + left_g4) / 2,
            color=color,
            direction="down",
        ))
        right_g1, right_g4 = reflectance_at(spectra, 680)
        arrows.append(draw_vertical_arrow(
            ax,
            680,
            (right_g1 + right_g4) / 2,
            color=color,
            direction="up",
        ))
    return arrows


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
        ax.set_xlim(380, 780)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Reflectance (%)")
        ax.set_title(PANEL_TITLES[group], pad=9)
        ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.32)
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_square_panel_box(ax)
        arrows = add_process_response_arrows(ax, group, group_spectra)
        if group == "C12":
            legend = ax.legend(loc="lower right", frameon=False, ncol=1)
        else:
            legend = place_legend_avoiding_content(ax, avoid_artists=arrows, framealpha=0.88)
        apply_legend_typography(ax, loc=None)
        add_evidence_note(ax, annotation, legend=legend, color=LINE_COLORS[group][-1])

    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    pd.DataFrame(evidence_rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    plt.close(fig)
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
