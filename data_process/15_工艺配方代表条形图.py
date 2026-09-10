# -*- coding: utf-8 -*-
"""Appendix figure: nine diverse low-ΔE₀₀ formulation-pair cases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import colour
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from paper_figure_layout import (
    FIG_W,
    FONT_FAMILY,
    FONT_SIZE_ANNOTATION,
    FONT_SIZE_PANEL_TITLE,
    FONT_WEIGHT_AXIS_LABEL,
    save_svg_png,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAIR_TABLE = (
    PROJECT_ROOT / "data_analysis" /
    "analysis_generated_pairs_all_ids_distinct_delta_e_lt2.csv"
)
GENERATED_TABLE = (
    PROJECT_ROOT / "outputs" / "aaa_final" /
    "generated_interpolated_mix_table.csv"
)
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"

OUTPUT_STEM = "appendix_representative_formulation_cases"
OUTPUT_MANIFEST = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_manifest.csv"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PNG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.png"

RANDOM_SEED = 20260715
CASE_COUNT = 9
DELTA_E00_COLUMN = "ΔE₀₀"
DELTA_E76_COLUMN = "ΔE₇₆"
FIG_H = 18.6

CASE_TITLE_SIZE = FONT_SIZE_PANEL_TITLE
RECIPE_TITLE_SIZE = FONT_SIZE_ANNOTATION
COMPONENT_TITLE_SIZE = FONT_SIZE_ANNOTATION
COMPONENT_TEXT_SIZE = FONT_SIZE_ANNOTATION
BLOCK_EDGE_COLOR = "#555555"
CONNECTOR_COLOR = "#333333"

PIGMENT_NAMES = {
    "C1": "Ochre",
    "C2": "Cinnabar",
    "C3": "Realgar",
    "C4": "Orpiment",
    "C5": "Malachite",
    "C6": "Azurite",
    "C7": "Shell White",
    "C8": "Madder",
    "C9": "Indigo",
    "C10": "Carbon Black Ink",
    "C11": "Wisteria Purple",
    "C12": "Grass Green",
}

FORMULA_TOKEN_NAMES = {
    "胭脂": "Carmine",
    "花青": "Indigo",
    "藤黄": "Gamboge",
    "赭石": "Ochre",
    "朱砂": "Cinnabar",
    "雄黄": "Realgar",
    "雌黄": "Orpiment",
    "石绿": "Malachite",
    "石青": "Azurite",
    "蛤白": "Shell White",
    "茜草": "Madder",
    "炭黑": "Carbon Black Ink",
}


@dataclass(frozen=True)
class Component:
    pigment_id: str
    name: str
    process: str
    formula: str
    lab: np.ndarray


@dataclass(frozen=True)
class Recipe:
    row_index: int
    lab: np.ndarray
    component_a: Component
    component_b: Component


@dataclass(frozen=True)
class Case:
    case_number: int
    pair_index: int
    delta_e00: float
    delta_e76: float
    reference_lab: np.ndarray
    color_name: str
    recipe_1: Recipe
    recipe_2: Recipe


def read_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not PAIR_TABLE.exists():
        raise FileNotFoundError(f"Pair table not found: {PAIR_TABLE}")
    if not GENERATED_TABLE.exists():
        raise FileNotFoundError(f"Generated table not found: {GENERATED_TABLE}")
    pairs = pd.read_csv(PAIR_TABLE, encoding="utf-8-sig")
    generated = pd.read_csv(GENERATED_TABLE, encoding="utf-8-sig")
    required_pair = {
        "left_row", "right_row", "left_mixed_L", "left_mixed_a", "left_mixed_b",
        "right_mixed_L", "right_mixed_a", "right_mixed_b", DELTA_E00_COLUMN,
    }
    missing = required_pair - set(pairs.columns)
    if missing:
        raise ValueError(f"Pair table is missing columns: {sorted(missing)}")
    return pairs, generated


def midpoint_labs(pairs: pd.DataFrame) -> np.ndarray:
    left = pairs[["left_mixed_L", "left_mixed_a", "left_mixed_b"]].to_numpy(float)
    right = pairs[["right_mixed_L", "right_mixed_a", "right_mixed_b"]].to_numpy(float)
    return (left + right) / 2.0


def select_diverse_pairs(pairs: pd.DataFrame, count: int = CASE_COUNT) -> np.ndarray:
    """Fixed random start followed by farthest-point sampling in midpoint Lab."""
    if len(pairs) < count:
        raise ValueError(f"Need at least {count} pairs; found {len(pairs)}.")
    labs = midpoint_labs(pairs)
    rng = np.random.default_rng(RANDOM_SEED)
    selected = [int(rng.integers(0, len(pairs)))]
    min_squared_distance = np.full(len(pairs), np.inf)
    for _ in range(1, count):
        latest = labs[selected[-1]]
        squared = np.einsum("ij,ij->i", labs - latest, labs - latest)
        min_squared_distance = np.minimum(min_squared_distance, squared)
        min_squared_distance[selected] = -np.inf
        selected.append(int(np.argmax(min_squared_distance)))
    return np.asarray(selected, dtype=int)


def translate_formula(value: object) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    if not text:
        return ""
    translated = text
    for chinese, english in FORMULA_TOKEN_NAMES.items():
        translated = translated.replace(chinese, english)
    translated = translated.replace("％", "%")
    return translated


def format_number(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:g}"


def component_from_row(row: pd.Series, prefix: str) -> Component:
    pigment_id = str(row[f"{prefix}_id"])
    axis = str(row[f"{prefix}_interpolation_axis"])
    parameter = float(row[f"{prefix}_parameter_value"])
    formula = translate_formula(row[f"{prefix}_formula"])
    if axis == "mesh":
        process = f"{format_number(parameter)}-mesh\nparticles"
    elif axis == "dilution":
        process = f"Dilution\n{parameter * 100:g}%"
    elif axis == "ratio":
        process = formula.replace("+", "+\n", 1)
    else:
        process = f"{axis.title()}: {parameter:g}"
    return Component(
        pigment_id=pigment_id,
        name=PIGMENT_NAMES.get(pigment_id, pigment_id),
        process=process,
        formula=formula,
        lab=row[[f"{prefix}_L", f"{prefix}_a", f"{prefix}_b"]].to_numpy(float),
    )


def recipe_from_generated(generated: pd.DataFrame, row_index: int) -> Recipe:
    if row_index < 0 or row_index >= len(generated):
        raise IndexError(f"Generated-table row is out of bounds: {row_index}")
    row = generated.iloc[row_index]
    return Recipe(
        row_index=row_index,
        lab=row[["mixed_L", "mixed_a", "mixed_b"]].to_numpy(float),
        component_a=component_from_row(row, "color_a"),
        component_b=component_from_row(row, "color_b"),
    )


def generic_color_name(lab: np.ndarray) -> str:
    lightness, a_value, b_value = map(float, lab)
    chroma = float(np.hypot(a_value, b_value))
    if chroma < 6:
        base = "Gray"
    else:
        hue = float(np.degrees(np.arctan2(b_value, a_value)) % 360.0)
        hue_bins = [
            (15, "Red"), (40, "Orange"), (70, "Golden"), (100, "Yellow"),
            (145, "Yellow Green"), (190, "Green"), (225, "Turquoise"),
            (260, "Blue"), (290, "Violet"), (325, "Purple"),
            (345, "Magenta"), (360, "Red"),
        ]
        base = next(name for upper, name in hue_bins if hue < upper)

    if lightness < 30:
        lightness_word = "Deep"
    elif lightness < 48:
        lightness_word = "Dark"
    elif lightness > 82:
        lightness_word = "Pale"
    elif lightness > 68:
        lightness_word = "Light"
    else:
        lightness_word = ""

    if chroma < 6:
        chroma_word = "Neutral"
    elif chroma < 18:
        chroma_word = "Muted"
    elif chroma > 48:
        chroma_word = "Vivid"
    else:
        chroma_word = ""
    return " ".join(word for word in (lightness_word, chroma_word, base) if word)


def build_cases(
    pairs: pd.DataFrame, generated: pd.DataFrame, selected: np.ndarray,
) -> list[Case]:
    cases: list[Case] = []
    for case_number, pair_index in enumerate(selected, start=1):
        pair = pairs.iloc[int(pair_index)]
        recipe_1 = recipe_from_generated(generated, int(pair["left_row"]))
        recipe_2 = recipe_from_generated(generated, int(pair["right_row"]))
        reference_lab = (recipe_1.lab + recipe_2.lab) / 2.0
        recorded_left = pair[["left_mixed_L", "left_mixed_a", "left_mixed_b"]].to_numpy(float)
        recorded_right = pair[["right_mixed_L", "right_mixed_a", "right_mixed_b"]].to_numpy(float)
        if not np.allclose(recipe_1.lab, recorded_left, atol=1e-6):
            raise ValueError(f"Left-row Lab mismatch at pair row {pair_index}.")
        if not np.allclose(recipe_2.lab, recorded_right, atol=1e-6):
            raise ValueError(f"Right-row Lab mismatch at pair row {pair_index}.")
        cases.append(Case(
            case_number=case_number,
            pair_index=int(pair_index),
            delta_e00=float(pair[DELTA_E00_COLUMN]),
            delta_e76=float(pair[DELTA_E76_COLUMN]) if DELTA_E76_COLUMN in pair else np.nan,
            reference_lab=reference_lab,
            color_name=generic_color_name(reference_lab),
            recipe_1=recipe_1,
            recipe_2=recipe_2,
        ))
    return cases


def lab_to_rgb(lab: np.ndarray) -> tuple[np.ndarray, bool]:
    raw = colour.XYZ_to_sRGB(colour.Lab_to_XYZ(np.asarray(lab, dtype=float)))
    clipped = bool(np.any((raw < 0.0) | (raw > 1.0)))
    return np.clip(raw, 0.0, 1.0), clipped


def contrast_color(rgb: np.ndarray) -> str:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = float(np.dot(linear, [0.2126, 0.7152, 0.0722]))
    return "white" if luminance < 0.32 else "black"


def add_rectangle(ax: plt.Axes, xy: tuple[float, float], width: float, height: float,
                  lab: np.ndarray, *, linewidth: float = 0.8) -> tuple[np.ndarray, bool]:
    rgb, clipped = lab_to_rgb(lab)
    ax.add_patch(Rectangle(xy, width, height, facecolor=rgb, edgecolor=BLOCK_EDGE_COLOR,
                           linewidth=linewidth, zorder=3))
    return rgb, clipped


def draw_component(ax: plt.Axes, component: Component, *, side: str,
                   y: float, label: str) -> bool:
    # Six-line vertical capacity: heading (2), name (up to 2), process (up to 2).
    # The color block deliberately uses the same height as the complete text block.
    box_w, box_h = 0.105, 0.245
    if side == "left":
        box_x, text_x, ha = 0.055, 0.178, "left"
    else:
        box_x, text_x, ha = 0.840, 0.822, "right"
    _, clipped = add_rectangle(ax, (box_x, y), box_w, box_h, component.lab, linewidth=0.65)
    name = f"{component.pigment_id}\n{component.name}"
    display_label = label.replace(" ", "\n", 1)
    ax.text(text_x, y + box_h * 0.82, display_label, ha=ha, va="center",
            fontsize=COMPONENT_TITLE_SIZE, fontweight=FONT_WEIGHT_AXIS_LABEL,
            linespacing=1.02)
    details = f"{name}\n{component.process}"
    ax.text(text_x, y + box_h * 0.33, details, ha=ha, va="center",
            fontsize=COMPONENT_TEXT_SIZE, linespacing=1.12)
    return clipped


def draw_case(ax: plt.Axes, case: Case) -> int:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, f"Case {case.case_number}: {case.color_name}",
            ha="center", va="top", fontsize=CASE_TITLE_SIZE,
            fontweight=FONT_WEIGHT_AXIS_LABEL)

    side_y, side_h, side_w = 0.585, 0.205, 0.205
    left_x, right_x = 0.055, 0.740
    center_x, center_y, center_w, center_h = 0.335, 0.535, 0.330, 0.305
    connector_y = side_y + side_h / 2.0
    ax.add_line(Line2D([left_x + side_w, center_x], [connector_y, connector_y],
                       color=CONNECTOR_COLOR, linewidth=1.25, zorder=1))
    ax.add_line(Line2D([center_x + center_w, right_x], [connector_y, connector_y],
                       color=CONNECTOR_COLOR, linewidth=1.25, zorder=1))
    ax.add_line(Line2D([left_x + side_w / 2, left_x + side_w / 2],
                       [side_y, 0.485], color=CONNECTOR_COLOR, linewidth=1.0, zorder=1))
    ax.add_line(Line2D([right_x + side_w / 2, right_x + side_w / 2],
                       [side_y, 0.485], color=CONNECTOR_COLOR, linewidth=1.0, zorder=1))

    ax.text(left_x, side_y + side_h + 0.022, "Recipe 1", ha="left", va="bottom",
            fontsize=RECIPE_TITLE_SIZE, fontweight="normal")
    ax.text(right_x + side_w, side_y + side_h + 0.022, "Recipe 2", ha="right", va="bottom",
            fontsize=RECIPE_TITLE_SIZE, fontweight="normal")
    _, clip_1 = add_rectangle(ax, (left_x, side_y), side_w, side_h, case.recipe_1.lab)
    _, clip_ref = add_rectangle(ax, (center_x, center_y), center_w, center_h,
                                case.reference_lab, linewidth=1.0)
    _, clip_2 = add_rectangle(ax, (right_x, side_y), side_w, side_h, case.recipe_2.lab)

    ref_rgb, _ = lab_to_rgb(case.reference_lab)
    ax.text(0.5, center_y + center_h * 0.50,
            rf"$\Delta E_{{00}}$" + f"\n{case.delta_e00:.3f}",
            ha="center", va="center", fontsize=FONT_SIZE_ANNOTATION,
            fontweight=FONT_WEIGHT_AXIS_LABEL, linespacing=1.20,
            color=contrast_color(ref_rgb))

    clipped = int(clip_1) + int(clip_ref) + int(clip_2)
    clipped += int(draw_component(ax, case.recipe_1.component_a, side="left", y=0.295,
                                  label="Component A"))
    clipped += int(draw_component(ax, case.recipe_1.component_b, side="left", y=0.015,
                                  label="Component B"))
    clipped += int(draw_component(ax, case.recipe_2.component_a, side="right", y=0.295,
                                  label="Component A"))
    clipped += int(draw_component(ax, case.recipe_2.component_b, side="right", y=0.015,
                                  label="Component B"))
    return clipped


def manifest_row(case: Case) -> dict[str, object]:
    row: dict[str, object] = {
        "case_number": case.case_number,
        "selection_seed": RANDOM_SEED,
        "source_pair_row": case.pair_index,
        DELTA_E00_COLUMN: case.delta_e00,
        DELTA_E76_COLUMN: case.delta_e76,
        "generic_color_name": case.color_name,
        "reference_L": case.reference_lab[0],
        "reference_a": case.reference_lab[1],
        "reference_b": case.reference_lab[2],
    }
    for recipe_label, recipe in (("recipe_1", case.recipe_1), ("recipe_2", case.recipe_2)):
        row[f"{recipe_label}_generated_row"] = recipe.row_index
        row[f"{recipe_label}_L"] = recipe.lab[0]
        row[f"{recipe_label}_a"] = recipe.lab[1]
        row[f"{recipe_label}_b"] = recipe.lab[2]
        for component_label, component in (("component_a", recipe.component_a),
                                           ("component_b", recipe.component_b)):
            prefix = f"{recipe_label}_{component_label}"
            row[f"{prefix}_id"] = component.pigment_id
            row[f"{prefix}_name"] = component.name
            row[f"{prefix}_process"] = component.process
            row[f"{prefix}_formula"] = component.formula
            row[f"{prefix}_L"] = component.lab[0]
            row[f"{prefix}_a"] = component.lab[1]
            row[f"{prefix}_b"] = component.lab[2]
    return row


def make_figure(cases: list[Case]) -> int:
    fig, axes = plt.subplots(3, 3, figsize=(FIG_W, FIG_H), facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.985, bottom=0.025,
                        wspace=0.075, hspace=0.10)
    clipped_blocks = 0
    for ax, case in zip(axes.flat, cases):
        clipped_blocks += draw_case(ax, case)
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    plt.close(fig)
    return clipped_blocks


def main() -> None:
    for directory in (DATA_ANALYSIS_DIR, DATA_IMAGE_DIR, DATA_DESIGN_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    pairs, generated = read_tables()
    selected = select_diverse_pairs(pairs)
    cases = build_cases(pairs, generated, selected)
    pd.DataFrame([manifest_row(case) for case in cases]).to_csv(
        OUTPUT_MANIFEST, index=False, encoding="utf-8-sig"
    )
    clipped_blocks = make_figure(cases)

    print(f"Source pairs: {len(pairs):,}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Selected pair rows: {selected.tolist()}")
    print(f"Display-gamut-clipped blocks: {clipped_blocks}")
    print(f"Saved: {OUTPUT_MANIFEST}")
    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
