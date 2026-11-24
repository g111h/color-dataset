# -*- coding: utf-8 -*-
"""Compact six-method comparison of verified point estimates.

No training, inference, color-difference recalculation, or checkpoint selection.
Typography/export are delegated to paper_figure_layout. Its layout factories
cover one/three-column figures, so the missing 2x2 factory is supplied here,
using its physical sizing, margins, typography, and clearance constants.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Rectangle

import paper_figure_layout as layout

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT
RESULT_DIR = PROJECT_ROOT / "reports/baselines_seeds_17_31_42_54_94_20261121"
DATA_ANALYSIS_DIR = PROJECT_ROOT / "data_analysis"
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"
OUTPUT_STEM = "cspnet_baseline_test_performance"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_PNG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.png"
OUTPUT_TABLE = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_metrics.csv"
OUTPUT_AUDIT = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_provenance.json"
OUTPUT_CAPTION = DATA_ANALYSIS_DIR / f"{OUTPUT_STEM}_caption.md"

MODEL_ORDER = ("cielab_arithmetic_mean", "reflectance_mean", "simplified_km",
               "optical_only_symmetric_mlp", "non_symmetric_concat_mlp", "cspnet")
MODEL_NAMES = ("CIELAB mean", "Reflectance mean", "Simplified single-constant K–M",
               "Optical-only symmetric MLP", "Asymmetric-concatenation MLP", "CSP-Net")
LEARNED_MODELS = {"optical_only_symmetric_mlp", "non_symmetric_concat_mlp", "cspnet"}
METRIC_ORDER = ("CIE76", "CIEDE2000")
# Reuse exact colors from script 08's scientific_blue_cmap and its k-NN panel.
# Light-blue bars use a darker blue from that same palette for legible numbers.
METRIC_COLORS = {"CIE76": "#08519C", "CIEDE2000": "#6BAED6"}
METRIC_TEXT_COLORS = {"CIE76": "#08519C", "CIEDE2000": "#2171B5"}
CSPNET_COLORS = {"CIE76": "#4D4D4D", "CIEDE2000": "#B0B0B0"}
CSPNET_TEXT_COLORS = {"CIE76": "#4D4D4D", "CIEDE2000": "#737373"}
# Vertical coordinates are physical points, derived from the shared typography.
# Paired bars touch. Values share the model heading row in two aligned columns.
BAR_HEIGHT = layout.FONT_SIZE_ANNOTATION * 0.5
PAIR_PITCH = BAR_HEIGHT
LABEL_BAR_GAP_PT = 3
LABEL_TO_BAR = layout.FONT_SIZE_TICK + LABEL_BAR_GAP_PT + BAR_HEIGHT / 2
GROUP_GAP = 2 * layout.PANEL_TEXT_CLEARANCE_PT
ROW_GAP_PT = layout.FONT_SIZE_PANEL_TITLE + 6 * layout.PANEL_TEXT_CLEARANCE_PT
GROUP_PITCH = LABEL_TO_BAR + PAIR_PITCH + BAR_HEIGHT / 2 + GROUP_GAP
PANEL_EDGE_PAD = layout.PANEL_TEXT_CLEARANCE_PT / 2
PANEL_HEIGHT_PT = (2 * PANEL_EDGE_PAD + (len(MODEL_ORDER)-1) * GROUP_PITCH
                   + LABEL_TO_BAR + PAIR_PITCH + BAR_HEIGHT / 2)
TRACK_COLOR = "#F2F2F2"
# Each panel has a zero-based linear scale, also documented in the caption.
PANEL_LIMITS = {"mean": 20.0, "median": 20.0, "p95": 40.0, "lt5_percent": 100.0}
METRIC_LABELS = {"CIE76": r"CIE 1976 $\Delta E_{ab}^{*}$", "CIEDE2000": r"CIEDE2000 $\Delta E_{00}$"}
STATISTICS = ("mean", "median", "p95", "lt5_percent")
PANEL_TITLES = ("(a) Mean", "(b) Median", "(c) P95", "(d) Below 5 (%)")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_verified_results() -> tuple[pd.DataFrame, dict, list[Path]]:
    """Read the current five-seed report and verify its published hashes."""
    manifest = RESULT_DIR / "audit/report_file_hashes.json"
    required = [manifest]
    for name, expected in read_json(manifest).items():
        path = RESULT_DIR / name
        if sha256(path) != expected:
            raise ValueError(f"Report hash mismatch: {path}")
        required.append(path)
    if not read_json(RESULT_DIR / "audit/independent_verification.json")["passed"]:
        raise ValueError("Independent verification failed")
    table = pd.read_csv(RESULT_DIR / "tables/baseline_comparison.csv", float_precision="round_trip")
    if len(table) != 6 or set(table.model) != set(MODEL_ORDER) or not table.n_test.eq(134).all():
        raise ValueError("Expected six models with 134 test samples")
    rows = []
    for model, display in zip(MODEL_ORDER, MODEL_NAMES):
        item = table.loc[table.model.eq(model)].iloc[0]
        learned = model in LEARNED_MODELS
        if item.n_seeds != (5 if learned else 0):
            raise ValueError(f"Incorrect seed count: {model}")
        for metric, prefix in zip(METRIC_ORDER, ("de76", "de00")):
            values = {key: float(item[f"{prefix}_{key}"]) for key in STATISTICS}
            sd = {f"{key}_sd": float(item[f"{prefix}_{key}_sd"]) for key in STATISTICS}
            if not np.isfinite(list(values.values())).all() or (learned and not np.isfinite(list(sd.values())).all()):
                raise ValueError(f"Invalid metrics: {model}")
            rows.append(dict(model=model, model_display=display, metric=metric, count=134,
                             **values, **sd, n_seeds=int(item.n_seeds), deterministic=not learned,
                             source_file=str((RESULT_DIR / "tables/baseline_comparison.csv").relative_to(PROJECT_ROOT))))
    audit = dict(training_seeds=[17, 31, 42, 54, 94], test_count=134,
                 result_directory=str(RESULT_DIR.relative_to(PROJECT_ROOT)),
                 report_hashes_verified=True, training_performed=False,
                 color_differences_recomputed=False, checkpoint_selection_performed=False)
    return pd.DataFrame(rows), audit, required


def make_two_by_two_figure():
    """Reference layout with label-above-pair groups and template-sized text."""
    row_height = PANEL_HEIGHT_PT / 72
    row_gap = ROW_GAP_PT / 72
    top = (layout.FONT_SIZE_PANEL_TITLE + 2 * layout.PANEL_TEXT_CLEARANCE_PT) / 72
    legend_height = (2 * layout.FONT_SIZE_LEGEND + 2 * layout.PANEL_TEXT_CLEARANCE_PT) / 72
    bottom = legend_height + layout.PANEL_TEXT_CLEARANCE_PT / 72
    height = 2 * row_height + row_gap + top + bottom
    fig = plt.figure(figsize=(layout.FIG_W, height), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, left=layout.MARGIN_LEFT, right=layout.MARGIN_RIGHT,
                  top=1-top/height, bottom=bottom/height,
                  hspace=row_gap/row_height, wspace=layout.PANEL_WSPACE)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]
    for ax in axes:
        layout.apply_axis_typography(ax)
        layout.apply_flexible_panel_box(ax)
    return fig, gs, axes


def add_shared_legend(fig):
    """One compact circular-key legend below the four plotting panels."""
    legend_height = (2 * layout.FONT_SIZE_LEGEND + 2 * layout.PANEL_TEXT_CLEARANCE_PT) / 72
    legend_axes = fig.add_axes([layout.MARGIN_LEFT, layout.EXPORT_CONTENT_PAD_IN/fig.get_figheight(),
                                layout.MARGIN_RIGHT-layout.MARGIN_LEFT,
                                legend_height/fig.get_figheight()])
    legend_axes.set_axis_off()
    handles = [tuple(Line2D([], [], linestyle="None", marker="o", color=palette[m],
                            markeredgecolor="none", markersize=layout.FONT_SIZE_LEGEND)
                     for palette in (METRIC_COLORS, CSPNET_COLORS)) for m in METRIC_ORDER]
    # Explicit user-requested compact key spacing overrides only this legend;
    # creation, fonts and frame styling still come from the shared template.
    legend = layout.add_axes_legend(legend_axes, handles=handles,
                                    labels=[METRIC_LABELS[m] for m in METRIC_ORDER],
                                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)},
                                    loc="center", ncol=2, handlelength=2.2, handletextpad=0.35)
    legend.handlelength = 2.2
    legend.handletextpad = 0.35
    return legend



def add_bar(ax, value, yy, height, color, *, track=False):
    """Draw a rectangular bar in the panel's data coordinates."""
    bar = Rectangle((0, yy-height/2), value, height,
                    facecolor=color, edgecolor="none", linewidth=0,
                    clip_on=False, zorder=1 if track else 3)
    bar.set_gid("reference-track" if track else "comparison-bar")
    ax.add_patch(bar)


def draw_statistic(fig, ax, frame: pd.DataFrame, statistic: str) -> list:
    """Touching metric bars with saved point estimates on the heading row."""
    ax.set_ylim(PANEL_HEIGHT_PT, 0)
    ax.set_xlim(0, PANEL_LIMITS[statistic])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.patch.set_visible(False)
    # Finalize transforms before checking bar and label geometry.
    fig.canvas.draw()
    annotations = []
    saved = frame.set_index(["model", "metric"])
    for index, (model, display) in enumerate(zip(MODEL_ORDER, MODEL_NAMES)):
        label_y = PANEL_EDGE_PAD + index * GROUP_PITCH
        weight = layout.FONT_WEIGHT_AXIS_LABEL if model == "cspnet" else "normal"
        label = ax.text(0, label_y, display, ha="left", va="top",
                        fontsize=layout.FONT_SIZE_TICK, fontfamily=layout.FONT_FAMILY,
                        fontweight=weight, color="#222222" if model == "cspnet" else "#555555")
        label.set_gid("model-label")
        annotations.append(label)
        colors = CSPNET_COLORS if model == "cspnet" else METRIC_COLORS
        text_colors = CSPNET_TEXT_COLORS if model == "cspnet" else METRIC_TEXT_COLORS
        for metric_index, metric in enumerate(METRIC_ORDER):
            yy = label_y + LABEL_TO_BAR + metric_index * PAIR_PITCH
            value = float(saved.loc[(model, metric), statistic])
            if value > PANEL_LIMITS[statistic]:
                raise ValueError(f"Panel scale is too short for {display}/{statistic}.")
            add_bar(ax, PANEL_LIMITS[statistic], yy, BAR_HEIGHT, TRACK_COLOR, track=True)
            add_bar(ax, value, yy, BAR_HEIGHT, colors[metric])
            annotation = ax.text((0.84, 0.995)[metric_index], label_y, f"{value:.2f}",
                                 transform=ax.get_yaxis_transform(), ha="right", va="top",
                                 fontfamily=layout.FONT_FAMILY,
                                 color=text_colors[metric], fontweight=weight)
            layout.apply_annotation_typography(annotation)
            annotation.set_gid("statistic-value")
            annotations.append(annotation)
    return annotations


def validate_annotation_layout(fig, axes, annotations, titles, legend) -> None:
    """Verify grouping, physical text sizes, clearances and template geometry."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bounds = legend.get_window_extent(renderer)
    clearance_px = layout.PANEL_TEXT_CLEARANCE_PT * fig.dpi / 72
    for ax, labels in zip(axes, annotations):
        bounds = ax.get_window_extent(renderer)
        bars = [p for p in ax.patches if p.get_gid() == "comparison-bar"]
        tracks = [p for p in ax.patches if p.get_gid() == "reference-track"]
        assert len(bars) == len(tracks) == len(MODEL_ORDER) * len(METRIC_ORDER)
        # Bar groups use the same geometry across all panels and metrics.
        spans = [ax.transData.inverted().transform(p.get_window_extent(renderer).get_points())
                 for p in bars]
        centers = [float(span[:, 1].mean()) for span in spans]
        np.testing.assert_allclose(np.diff(np.array(centers).reshape(len(MODEL_ORDER), 2), axis=1),
                                   PAIR_PITCH, atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.diff(np.array(centers).reshape(len(MODEL_ORDER), 2)[:, 0]),
                                   GROUP_PITCH, atol=1e-10, rtol=0)
        if legend_bounds.overlaps(bounds):
            raise ValueError("The shared legend overlaps a plotting panel.")
        boxes = [label.get_window_extent(renderer) for label in labels]
        for index, (label, box) in enumerate(zip(labels, boxes)):
            expected_size = layout.FONT_SIZE_TICK if label.get_gid() == "model-label" else layout.FONT_SIZE_ANNOTATION
            if label.get_fontsize() != expected_size:
                raise ValueError("Text size differs from paper_figure_layout.")
            if not (bounds.x0 <= box.x0 and box.x1 <= bounds.x1 and bounds.y0 <= box.y0 and box.y1 <= bounds.y1):
                raise ValueError(f"Text exceeds its panel: {label.get_text()}")
            for other_label, other in zip(labels[index+1:], boxes[index+1:]):
                if box.overlaps(other):
                    raise ValueError(f"Labels overlap: {label.get_text()} / {other_label.get_text()}")
            if box.overlaps(legend_bounds):
                raise ValueError("The legend overlaps a panel label.")
    for row in (axes[:2], axes[2:]):
        layout.validate_panel_geometry(fig, [(ax, None) for ax in row])
    if min(ax.get_window_extent(renderer).y0 for ax in axes[2:]) - legend_bounds.y1 < clearance_px:
        raise ValueError("The shared legend needs more clearance below the lower row.")
    for title in titles:
        if title.get_fontsize() != layout.FONT_SIZE_PANEL_TITLE:
            raise ValueError("Panel-title size differs from paper_figure_layout.")
    for upper, lower_title in zip(axes[:2], titles[2:]):
        if upper.get_window_extent(renderer).y0 - lower_title.get_window_extent(renderer).y1 < clearance_px:
            raise ValueError("Rows need more vertical clearance.")
    if any(t.get_fontsize() != layout.FONT_SIZE_LEGEND for t in legend.get_texts()):
        raise ValueError("Legend size differs from paper_figure_layout.")
    layout.validate_english_figure(fig)
    layout.validate_text_within_canvas(fig)


def main() -> None:
    frame, audit, inputs = load_verified_results()
    existing = [Path(layout.__file__), *inputs]
    existing += [p for folder in (DATA_IMAGE_DIR, DATA_DESIGN_DIR) if folder.exists() for p in folder.iterdir()
                 if p.is_file() and not p.name.startswith(OUTPUT_STEM)]
    original_hashes = {p: sha256(p) for p in existing}
    for folder in (DATA_ANALYSIS_DIR, DATA_IMAGE_DIR, DATA_DESIGN_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    fig, gs, axes = make_two_by_two_figure()
    legend = add_shared_legend(fig)
    annotations = []
    titles = []
    for index, (ax, statistic, title) in enumerate(zip(axes, STATISTICS, PANEL_TITLES)):
        annotations.append(draw_statistic(fig, ax, frame, statistic))
        titles.append(layout.add_bundle_title(fig, gs, index, title,
                                               fontweight=layout.FONT_WEIGHT_AXIS_LABEL))
    validate_annotation_layout(fig, axes, annotations, titles, legend)
    layout.save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
    audit["layout"] = {
        "template": str(Path(layout.__file__).relative_to(PROJECT_ROOT)),
        "template_sha256": original_hashes[Path(layout.__file__)],
        "font_family": layout.FONT_FAMILY,
        "model_label_font_pt": layout.FONT_SIZE_TICK,
        "legend_font_pt": layout.FONT_SIZE_LEGEND,
        "annotation_font_pt": layout.FONT_SIZE_ANNOTATION,
        "panel_title_font_pt": layout.FONT_SIZE_PANEL_TITLE,
        "panel_titles": PANEL_TITLES,
        "panel_title_fontweight": layout.FONT_WEIGHT_AXIS_LABEL,
        "source_canvas_inches": list(fig.get_size_inches()), "dpi": layout.PAPER_SAVE_DPI,
        "arrangement": "2x2; model names above paired rectangular bars; white background",
        "model_labels": MODEL_NAMES,
        "panel_linear_scales": {key: [0, value] for key, value in PANEL_LIMITS.items()},
        "visible_spines": [], "visible_ticks": [], "grid_lines": False,
        "background_tracks": {"color": TRACK_COLOR, "extent": "full panel scale", "rounded": False},
        "panel_background": "white", "numeric_decimals": 2,
        "error_bars": False,
        "numeric_labels": "point estimates in two aligned columns on each model heading row",
        "sample_sd": "retained in the source and exported metrics CSV",
        "group_spacing_points": {"group_pitch": GROUP_PITCH, "bar_height": BAR_HEIGHT,
                                 "pair_center_pitch": PAIR_PITCH, "within_pair_gap": PAIR_PITCH-BAR_HEIGHT,
                                 "gap_from_second_bar_body_to_next_model_label": GROUP_GAP,
                                 "label_to_first_bar_center": LABEL_TO_BAR,
                                 "label_to_bar_gap": LABEL_BAR_GAP_PT,
                                 "subplot_row_gap": ROW_GAP_PT},
        "cspnet_emphasis": {"text": "bold model label and values",
                            "bar_thickness_and_opacity": "same as baselines", "shadow": False,
                            "colors": CSPNET_COLORS, "outline_width_pt": 0},
        "legend": {"keys": "paired blue and gray circles for each color metric",
                   "placement": "shared below all four panels", "columns": 2,
                   "circle_diameter_pt": layout.FONT_SIZE_LEGEND, "handlelength": 2.2, "handletextpad": 0.35},
        "metric_colors": METRIC_COLORS, "metric_text_colors": METRIC_TEXT_COLORS,
        "palette_source": "script 08 scientific_blue_cmap and k-NN colors",
        "text_overlap_checks_passed": True, "template_font_size_checks_passed": True,
    }
    plt.close(fig)
    frame.to_csv(OUTPUT_TABLE, index=False, encoding="utf-8-sig", float_format="%.17g", na_rep="N/A")
    audit["source_files_sha256"] = {p.relative_to(WORKSPACE_ROOT).as_posix(): original_hashes[p] for p in inputs}
    changed = [str(p) for p, value in original_hashes.items() if sha256(p) != value]
    if changed:
        raise RuntimeError(f"Protected source/template/existing figure changed: {changed}")
    audit["protected_files_unchanged"] = len(original_hashes)
    OUTPUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTPUT_CAPTION.write_text(
        "Model comparison on 134 shared held-out pigment combinations. Panels show (a) mean, "
        "(b) median and (c) 95th-percentile color difference, and (d) the percentage of predictions "
        "with color difference below 5. Dark-blue and dark-gray bars indicate CIE 1976 $\\Delta E_{ab}^{*}$; "
        "light-blue and light-gray bars indicate CIEDE2000 $\\Delta E_{00}$. All panels use zero-based linear "
        "scales: (a) 0-20, (b) 0-20, (c) 0-40 color-difference units, and (d) 0-100%. "
        "The pale-gray tracks span the full scale of their respective panel. Bar lengths may "
        "be compared within each panel; panels with different scales should not be compared "
        "by absolute bar length. Lower values are better in (a-c); higher percentages are "
        "better in (d). Learned-model bars show the arithmetic mean of each statistic over "
        "five training seeds (17, 31, 42, 54, 94). Deterministic methods show one evaluation. "
        "Heading-row values give the two point estimates in metric order, rounded to two decimal places. "
        "Bars within each model group touch, with additional spacing between model groups. "
        "Gray bars and bold model names and values identify CSP-Net. Sample SDs are retained in the accompanying metrics CSV. The two color-difference "
        "metrics are complementary and their values are not perceptually equivalent; an "
        "equal numerical threshold does not imply equal perceptual tolerance. All six methods "
        "use the verified frozen 134-combination test set and saved results from "
        "baselines_seeds_17_31_42_54_94_20261121. Variability is conditional on this fixed partition. "
        "Simplified single-constant K–M uses measured reflectance proxies and fixed equal weights. "
        "Reflectance mean directly averages the measured component reflectances.\n",
        encoding="utf-8")
    print(frame[["model_display", "metric", *STATISTICS]].to_string(index=False))
    for p in (OUTPUT_SVG, OUTPUT_PDF, OUTPUT_PNG, OUTPUT_TABLE, OUTPUT_AUDIT, OUTPUT_CAPTION):
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
