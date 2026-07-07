# -*- coding: utf-8 -*-
"""RGB t-SNE overview and representative spectra for 12 pigment classes.

Each pigment class is represented by 14 measured spectra:
four single variants plus the ten within-class combinations with replacement.
Panels (a) and (b) share the RGB t-SNE embedding used by 散布图.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from paper_figure_layout import (
    adaptive_scatter_size,
    apply_axis_typography,
    apply_fixed_y_label_position,
    apply_square_panel_box,
    apply_legend_typography,
    make_full_width_three_panel_figure,
    save_svg_png,
    thin_overlapping_ticks,
    validate_panel_geometry,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

LAB_TABLE = DATA_DIR / "Lab训练总表.csv"
OVERVIEW_TABLE = DATA_ANALYSIS_DIR / "训练集_集成总表.csv"
OUTPUT_STEM = "12类光谱代表曲线与tSNE总览"
OUTPUT_SVG = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PNG = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.png"
OUTPUT_STATS = DATA_ANALYSIS_DIR / "12类代表光谱统计.csv"

WL_MIN = 380
WL_MAX = 700
WAVELENGTHS = np.arange(WL_MIN, WL_MAX + 1)
SPECTRUM_COLUMNS = [f"{wavelength}nm_reflectance" for wavelength in WAVELENGTHS]
CODE_PATTERN = re.compile(r"^C(?P<group>\d+)-(?P<variant>[1-4])$", re.IGNORECASE)
RANDOM_STATE = 42
TSNE_PERPLEXITY = 30
EXPECTED_ROWS = 944
EXPECTED_OVERVIEW_ROWS = 16992
EXPECTED_CLASS_MEMBERS = 14

CLASS_NAMES = {
    1: "Ochre",
    2: "Cinnabar",
    3: "Realgar",
    4: "Orpiment",
    5: "Malachite",
    6: "Azurite",
    7: "Clam White",
    8: "Madder",
    9: "Indigo",
    10: "Carbon Black",
    11: "Wisteria Purple",
    12: "Sap Green",
}

CLASS_COLORS = {
    1: "#845A33", 2: "#BD1E15", 3: "#F36B1D", 4: "#FACF1E",
    5: "#23A782", 6: "#1D4FE2", 7: "#FFEFE1", 8: "#CB3A56",
    9: "#2F5582", 10: "#211815", 11: "#9662A2", 12: "#A2CE92",
}

def read_csv_with_encoding(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Unable to read CSV: {path}")


def load_training_table() -> pd.DataFrame:
    if not LAB_TABLE.exists():
        raise FileNotFoundError(f"Training table not found: {LAB_TABLE}")
    df = read_csv_with_encoding(LAB_TABLE)
    required = {"Label", "L", "a", "b", *SPECTRUM_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Training table is missing columns: {sorted(missing)[:8]}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, found {len(df)}")

    numeric = ["L", "a", "b", *SPECTRUM_COLUMNS]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    if df[numeric].isna().any().any():
        bad_rows = int(df[numeric].isna().any(axis=1).sum())
        raise ValueError(f"Found {bad_rows} rows with invalid Lab or reflectance values")
    df["Label"] = df["Label"].astype(str).str.strip()
    return df


def load_overview_table() -> pd.DataFrame:
    if not OVERVIEW_TABLE.exists():
        raise FileNotFoundError(f"Overview table not found: {OVERVIEW_TABLE}")
    df = read_csv_with_encoding(OVERVIEW_TABLE)
    rgb_cols = ["R(Red)", "G(Green)", "B(Blue)"]
    required = {"Label", *rgb_cols}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Overview table is missing columns: {sorted(missing)}")
    df[rgb_cols] = df[rgb_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=rgb_cols).copy().reset_index(drop=True)
    df["Label"] = df["Label"].astype(str).str.strip()
    if len(df) != EXPECTED_OVERVIEW_ROWS:
        raise ValueError(f"Expected {EXPECTED_OVERVIEW_ROWS} overview rows, found {len(df)}")
    return df


def parse_code(code: str) -> tuple[int, int] | None:
    match = CODE_PATTERN.fullmatch(str(code).strip())
    if not match:
        return None
    return int(match.group("group")), int(match.group("variant"))


def within_class_group(label: str) -> int | None:
    parts = [part.strip() for part in str(label).split("+")]
    parsed = [parse_code(part) for part in parts]
    if any(item is None for item in parsed) or len(parts) not in (1, 2):
        return None
    groups = {item[0] for item in parsed if item is not None}
    return next(iter(groups)) if len(groups) == 1 else None


def build_class_members(df: pd.DataFrame) -> dict[int, pd.DataFrame]:
    groups = df["Label"].map(within_class_group)
    members: dict[int, pd.DataFrame] = {}
    errors: list[str] = []
    for group in range(1, 13):
        subset = df.loc[groups == group].copy()
        if len(subset) != EXPECTED_CLASS_MEMBERS:
            errors.append(f"C{group}: {len(subset)} rows")
        members[group] = subset
    if errors:
        raise ValueError(
            "Each class must contain four singles plus ten within-class mixtures; "
            + ", ".join(errors)
        )
    return members


def fit_rgb_tsne(rgb_values: np.ndarray) -> np.ndarray:
    """Match the t-SNE definition used by data_process/散布图.py."""
    return TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE,
        verbose=1,
    ).fit_transform(rgb_values)


def export_representative_stats(members: dict[int, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict] = []
    for group, subset in members.items():
        spectra = subset[SPECTRUM_COLUMNS].to_numpy(dtype=float)
        mean = spectra.mean(axis=0)
        std = spectra.std(axis=0, ddof=1)
        for wavelength, mean_value, std_value in zip(WAVELENGTHS, mean, std):
            records.append({
                "Class_Code": f"C{group}",
                "Class_Name": CLASS_NAMES[group],
                "N_Spectra": len(subset),
                "Wavelength_nm": int(wavelength),
                "Mean_Reflectance": float(mean_value),
                "Std_Reflectance": float(std_value),
            })
    stats = pd.DataFrame(records)
    stats.to_csv(OUTPUT_STATS, index=False, encoding="utf-8-sig")
    return stats


def draw_overall_tsne(ax: plt.Axes, embedding: np.ndarray, rgb: np.ndarray) -> None:
    effective_count = int(np.unique(rgb, axis=0).shape[0])
    size = adaptive_scatter_size(ax.figure, ax, effective_count)
    ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=rgb,
        s=size,
        alpha=0.78,
        edgecolors="none",
    )
    ax.set_title("(a) Overall t-SNE Distribution")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")


def draw_class_tsne(
    ax: plt.Axes,
    overview: pd.DataFrame,
    embedding: np.ndarray,
) -> None:
    rgb_cols = ["R(Red)", "G(Green)", "B(Blue)"]
    effective_count = int(overview[rgb_cols].drop_duplicates().shape[0])
    base_size = adaptive_scatter_size(ax.figure, ax, effective_count)
    ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c="#D8D8D8",
        s=base_size * 0.55,
        alpha=0.42,
        edgecolors="none",
        zorder=1,
    )
    class_groups = overview["Label"].map(within_class_group)
    for group in range(1, 13):
        indices = np.flatnonzero(class_groups.to_numpy() == group)
        ax.scatter(
            embedding[indices, 0],
            embedding[indices, 1],
            c=CLASS_COLORS[group],
            s=base_size * 1.35,
            alpha=0.92,
            edgecolors="#666666" if group == 7 else "white",
            linewidths=0.35,
            label=CLASS_NAMES[group],
            zorder=3,
        )
    ax.set_title("(b) Twelve Pigment Classes")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="best", ncol=2, framealpha=0.90)


def draw_representative_spectra(
    ax: plt.Axes,
    members: dict[int, pd.DataFrame],
) -> None:
    all_values: list[np.ndarray] = []
    for group, subset in members.items():
        spectra = subset[SPECTRUM_COLUMNS].to_numpy(dtype=float)
        mean = spectra.mean(axis=0)
        std = spectra.std(axis=0, ddof=1)
        color = CLASS_COLORS[group]
        all_values.extend([mean - std, mean + std])
        ax.fill_between(
            WAVELENGTHS,
            mean - std,
            mean + std,
            color=color,
            alpha=0.08,
            linewidth=0,
        )
        ax.plot(
            WAVELENGTHS,
            mean,
            color=color,
            linewidth=1.8,
            label=CLASS_NAMES[group],
        )

    bounds = np.concatenate(all_values)
    span = float(bounds.max() - bounds.min())
    pad = max(span * 0.06, 1.0)
    ax.set_xlim(WL_MIN, WL_MAX)
    ax.set_ylim(float(bounds.min()) - pad, float(bounds.max()) + pad)
    ax.set_title("(c) Representative Reflectance Spectra")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (%)")
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.30)
    ax.legend(loc="best", ncol=2, framealpha=0.90)


def make_figure(
    overview: pd.DataFrame,
    members: dict[int, pd.DataFrame],
    embedding: np.ndarray,
) -> plt.Figure:
    fig, axes = make_full_width_three_panel_figure()
    ax_overall, ax_classes, ax_spectra = axes
    rgb_cols = ["R(Red)", "G(Green)", "B(Blue)"]
    rgb = np.clip(overview[rgb_cols].to_numpy(dtype=float) / 255.0, 0.0, 1.0)

    draw_overall_tsne(ax_overall, embedding, rgb)
    draw_class_tsne(ax_classes, overview, embedding)
    draw_representative_spectra(ax_spectra, members)

    for ax in axes:
        apply_square_panel_box(ax, data_aspect_equal=False)
        apply_axis_typography(ax)
        apply_fixed_y_label_position(ax)
        thin_overlapping_ticks(fig, ax)
        apply_legend_typography(ax)

    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    return fig


def main() -> None:
    print(f"Reading: {LAB_TABLE}")
    df = load_training_table()
    members = build_class_members(df)
    print("Validated 12 classes × 14 spectra = 168 within-class samples")

    print(f"Reading: {OVERVIEW_TABLE}")
    overview = load_overview_table()
    rgb_cols = ["R(Red)", "G(Green)", "B(Blue)"]
    print("Fitting the RGB t-SNE embedding used by 散布图.py...")
    embedding = fit_rgb_tsne(overview[rgb_cols].to_numpy(dtype=float))

    export_representative_stats(members)
    fig = make_figure(overview, members, embedding)
    save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    plt.close(fig)

    print(f"Saved: {OUTPUT_SVG}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_STATS}")


if __name__ == "__main__":
    main()
