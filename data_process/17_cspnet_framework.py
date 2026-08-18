# -*- coding: utf-8 -*-
"""CSP-Net scientific framework figure for the manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import paper_figure_layout as figure_layout
from paper_figure_layout import (
    apply_flexible_panel_box,
    make_full_width_three_panel_figure,
    save_svg_png,
    validate_panel_geometry,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_IMAGE_DIR = PROJECT_ROOT / "data_image"
DATA_DESIGN_DIR = PROJECT_ROOT / "data_design"

OUTPUT_STEM = "cspnet_framework"
OUTPUT_PDF = DATA_IMAGE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_SVG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.svg"
OUTPUT_PNG = DATA_DESIGN_DIR / f"{OUTPUT_STEM}.png"
OUTPUT_PREVIEW = DATA_DESIGN_DIR / f"{OUTPUT_STEM}_manuscript_width_preview.png"

FIG_HEIGHT_SCALE = 1.34
OUTPUT_PAD_IN = 0.035

TEXT = "#1F2A35"
MUTED = "#5F6F80"
LINE = "#32465A"
HAIRLINE = "#D7E4F0"

NODE_FILL = "#EDF3F8"
DATA = LINE
DATA_FILL = NODE_FILL
OPERATION = LINE
OPERATION_FILL = NODE_FILL
RESULT = LINE
RESULT_FILL = NODE_FILL
GRAY = "#9AA8B6"
GRAY_FILL = NODE_FILL

SIZE_PANEL = 20.0
SIZE_TITLE = 20.0
SIZE_MAIN = 16.0
SIZE_SMALL = 16.0
SIZE_TINY = 14.0

PANEL_X0 = 0.080
PANEL_X1 = 1.000
PANEL_TITLE_X = 0.105
PANEL_TITLE_CENTER_X = 0.500
PANEL_HEADER_Y = 0.985
PANEL_RULE_Y = 0.922
CENTER = 0.500
BOX_PAD_X = 0.034
BOX_PAD_Y = 0.012
BOX_TEXT_GAP = 0.008
INLINE_DIM_GAP = 0.012
MODULE_EDGE = "none"
MODULE_LW = 0.0
FLOW_LW = 1.25
SECONDARY_LW = 0.95
ARROW_SCALE = 9.5
MIN_VERTICAL_GAP = 0.020
FLOW_TOP_EDGE = 0.910
FLOW_BOTTOM_EDGE = 0.040


def setup_axis(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_facecolor("white")


def txt(
    ax: plt.Axes,
    x: float,
    y: float,
    value: str,
    *,
    size: float = SIZE_MAIN,
    weight: str = "normal",
    color: str = TEXT,
    ha: str = "center",
    va: str = "center",
    linespacing: float = 1.05,
) -> None:
    ax.text(
        x,
        y,
        value,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=size,
        fontweight=weight,
        color=color,
        linespacing=linespacing,
    )


def line(
    ax: plt.Axes,
    xs: list[float],
    ys: list[float],
    *,
    lw: float = FLOW_LW,
    color: str = LINE,
    ls: str = "-",
) -> None:
    ax.add_line(
        Line2D(
            xs,
            ys,
            transform=ax.transAxes,
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            clip_on=False,
        )
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = LINE,
    lw: float = FLOW_LW,
    scale: float = ARROW_SCALE,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            connectionstyle="arc3,rad=0",
            clip_on=False,
        )
    )


def panel_header(ax: plt.Axes, label: str, title: str) -> None:
    txt(ax, 0.000, PANEL_HEADER_Y, f"({label})", size=SIZE_PANEL, weight="bold", ha="left", va="top")
    title_size = SIZE_TITLE
    max_title_w = 0.900
    title_w, _ = text_extent_axes(ax, title, size=title_size, weight="bold")
    if title_w > max_title_w:
        title_size *= max_title_w / title_w
    txt(ax, PANEL_TITLE_CENTER_X, PANEL_HEADER_Y, title, size=title_size, weight="bold", ha="center", va="top")


def text_extent_axes(
    ax: plt.Axes,
    value: str,
    *,
    size: float,
    weight: str = "normal",
    linespacing: float = 1.05,
) -> tuple[float, float]:
    """Measure rendered text in axes-coordinate units."""
    artist = ax.text(
        0.0,
        0.0,
        value,
        transform=ax.transAxes,
        fontsize=size,
        fontweight=weight,
        linespacing=linespacing,
        alpha=0.0,
        ha="center",
        va="center",
    )
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    text_box = artist.get_window_extent(renderer=renderer)
    axes_box = ax.get_window_extent(renderer=renderer)
    artist.remove()
    return text_box.width / axes_box.width, text_box.height / axes_box.height


def y_extent(bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    _, y, _, h = bounds
    return y + h, y


def centered_y_extent(cy: float, h: float) -> tuple[float, float]:
    return cy + h / 2, cy - h / 2


def stack_centers(
    heights: list[float],
    *,
    top_edge: float = FLOW_TOP_EDGE,
    bottom_edge: float = FLOW_BOTTOM_EDGE,
) -> list[float]:
    """Distribute stacked modules with equal edge-to-edge gaps."""
    if not heights:
        return []
    if len(heights) == 1:
        return [(top_edge + bottom_edge) / 2]

    free_space = top_edge - bottom_edge - sum(heights)
    gap = free_space / (len(heights) - 1)
    if gap < MIN_VERTICAL_GAP:
        raise ValueError(f"stack gap is {gap:.3f}; expected at least {MIN_VERTICAL_GAP:.3f}")

    centers: list[float] = []
    cursor = top_edge
    for height in heights:
        centers.append(cursor - height / 2)
        cursor -= height + gap
    return centers


def text_y_extent(
    ax: plt.Axes,
    y: float,
    value: str,
    *,
    size: float,
    weight: str = "normal",
) -> tuple[float, float]:
    _, h = text_extent_axes(ax, value, size=size, weight=weight)
    return y + h / 2, y - h / 2


def inline_dim_y_extent(
    ax: plt.Axes,
    cy: float,
    title: str,
    dim: str,
    *,
    title_size: float = SIZE_MAIN,
    dim_size: float = SIZE_TINY,
    weight: str = "bold",
) -> tuple[float, float]:
    _, h, _, _, _ = inline_dim_size_for_text(
        ax,
        title,
        dim,
        title_size=title_size,
        dim_size=dim_size,
        weight=weight,
    )
    return centered_y_extent(cy, h)


def text_group_y_extent(ax: plt.Axes, rows: list[tuple[float, str, float, str]]) -> tuple[float, float]:
    extents = [
        text_y_extent(ax, y, value, size=size, weight=weight)
        for y, value, size, weight in rows
    ]
    return max(top for top, _ in extents), min(bottom for _, bottom in extents)


def validate_vertical_gaps(
    panel_name: str,
    blocks: list[tuple[str, tuple[float, float]]],
    *,
    min_gap: float = MIN_VERTICAL_GAP,
) -> None:
    for (upper_name, (_, upper_bottom)), (lower_name, (lower_top, _)) in zip(blocks, blocks[1:]):
        gap = upper_bottom - lower_top
        if gap < min_gap:
            raise ValueError(
                f"{panel_name}: vertical gap between {upper_name} and {lower_name} "
                f"is {gap:.3f}; expected at least {min_gap:.3f}"
            )


def box_size_for_text(
    ax: plt.Axes,
    title: str,
    *,
    subtitle: str | None = None,
    title_size: float = SIZE_MAIN,
    subtitle_size: float = SIZE_TINY,
    weight: str = "bold",
    min_w: float = 0.0,
    min_h: float = 0.0,
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[float, float, float, float]:
    """Return box width, height, and title/subtitle y offsets."""
    title_w, title_h = text_extent_axes(ax, title, size=title_size, weight=weight)
    if subtitle:
        sub_w, sub_h = text_extent_axes(ax, subtitle, size=subtitle_size, weight="normal")
        text_w = max(title_w, sub_w)
        text_h = title_h + sub_h + BOX_TEXT_GAP
        title_offset = (sub_h + BOX_TEXT_GAP) / 2
        subtitle_offset = -(title_h + BOX_TEXT_GAP) / 2
    else:
        text_w = title_w
        text_h = title_h
        title_offset = 0.0
        subtitle_offset = 0.0
    return (
        max(min_w, text_w + 2 * pad_x),
        max(min_h, text_h + 2 * pad_y),
        title_offset,
        subtitle_offset,
    )


def box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    *,
    subtitle: str | None = None,
    edge: str = GRAY,
    fill: str = "white",
    title_size: float = SIZE_MAIN,
    subtitle_size: float = SIZE_TINY,
    weight: str = "bold",
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[float, float, float, float]:
    w, h, title_offset, subtitle_offset = box_size_for_text(
        ax,
        title,
        subtitle=subtitle,
        title_size=title_size,
        subtitle_size=subtitle_size,
        weight=weight,
        min_w=w,
        min_h=h,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    x = cx - w / 2
    y = cy - h / 2
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.006",
        transform=ax.transAxes,
        facecolor=fill,
        edgecolor=MODULE_EDGE,
        linewidth=MODULE_LW,
    )
    ax.add_patch(patch)
    if subtitle:
        txt(ax, cx, cy + title_offset, title, size=title_size, weight=weight)
        txt(ax, cx, cy + subtitle_offset, subtitle, size=subtitle_size, color=MUTED)
    else:
        txt(ax, cx, cy, title, size=title_size, weight=weight)
    return x, y, w, h


def inline_dim_size_for_text(
    ax: plt.Axes,
    title: str,
    dim: str,
    *,
    title_size: float = SIZE_MAIN,
    dim_size: float = SIZE_TINY,
    weight: str = "bold",
    min_w: float = 0.0,
    min_h: float = 0.0,
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[float, float, float, float, float]:
    title_w, title_h = text_extent_axes(ax, title, size=title_size, weight=weight)
    dim_w, dim_h = text_extent_axes(ax, dim, size=dim_size, weight="normal")
    text_w = title_w + INLINE_DIM_GAP + dim_w
    text_h = max(title_h, dim_h)
    return max(min_w, text_w + 2 * pad_x), max(min_h, text_h + 2 * pad_y), title_w, dim_w, text_w


def inline_dim_text(
    ax: plt.Axes,
    cx: float,
    cy: float,
    title: str,
    dim: str,
    *,
    title_size: float = SIZE_MAIN,
    dim_size: float = SIZE_TINY,
    weight: str = "bold",
) -> None:
    _, _, title_w, dim_w, text_w = inline_dim_size_for_text(
        ax,
        title,
        dim,
        title_size=title_size,
        dim_size=dim_size,
        weight=weight,
    )
    left = cx - text_w / 2
    txt(ax, left + title_w / 2, cy, title, size=title_size, weight=weight)
    txt(ax, left + title_w + INLINE_DIM_GAP + dim_w / 2, cy, dim, size=dim_size, color=MUTED)


def inline_dim_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    dim: str,
    *,
    edge: str = GRAY,
    fill: str = "white",
    title_size: float = SIZE_MAIN,
    dim_size: float = SIZE_TINY,
    weight: str = "bold",
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[float, float, float, float]:
    w, h, _, _, _ = inline_dim_size_for_text(
        ax,
        title,
        dim,
        title_size=title_size,
        dim_size=dim_size,
        weight=weight,
        min_w=w,
        min_h=h,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    x = cx - w / 2
    y = cy - h / 2
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.006",
        transform=ax.transAxes,
        facecolor=fill,
        edgecolor=MODULE_EDGE,
        linewidth=MODULE_LW,
    )
    ax.add_patch(patch)
    inline_dim_text(ax, cx, cy, title, dim, title_size=title_size, dim_size=dim_size, weight=weight)
    return x, y, w, h


def title_inline_dim_size_for_text(
    ax: plt.Axes,
    title: str,
    dim_title: str,
    dim: str,
    *,
    title_size: float = SIZE_MAIN,
    dim_title_size: float = SIZE_MAIN,
    dim_size: float = SIZE_TINY,
    weight: str = "bold",
    min_w: float = 0.0,
    min_h: float = 0.0,
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[float, float, float, float]:
    title_w, title_h = text_extent_axes(ax, title, size=title_size, weight=weight)
    _, inline_h, _, _, inline_w = inline_dim_size_for_text(
        ax,
        dim_title,
        dim,
        title_size=dim_title_size,
        dim_size=dim_size,
        weight=weight,
        pad_x=0.0,
        pad_y=0.0,
    )
    text_w = max(title_w, inline_w)
    text_h = title_h + inline_h + BOX_TEXT_GAP
    title_offset = (inline_h + BOX_TEXT_GAP) / 2
    inline_offset = -(title_h + BOX_TEXT_GAP) / 2
    return max(min_w, text_w + 2 * pad_x), max(min_h, text_h + 2 * pad_y), title_offset, inline_offset


def title_inline_dim_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    dim_title: str,
    dim: str,
    *,
    edge: str = GRAY,
    fill: str = "white",
    title_size: float = SIZE_MAIN,
    dim_title_size: float = SIZE_MAIN,
    dim_size: float = SIZE_TINY,
    weight: str = "bold",
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[float, float, float, float]:
    w, h, title_offset, inline_offset = title_inline_dim_size_for_text(
        ax,
        title,
        dim_title,
        dim,
        title_size=title_size,
        dim_title_size=dim_title_size,
        dim_size=dim_size,
        weight=weight,
        min_w=w,
        min_h=h,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    x = cx - w / 2
    y = cy - h / 2
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.006",
        transform=ax.transAxes,
        facecolor=fill,
        edgecolor=MODULE_EDGE,
        linewidth=MODULE_LW,
    )
    ax.add_patch(patch)
    txt(ax, cx, cy + title_offset, title, size=title_size, weight=weight)
    inline_dim_text(
        ax,
        cx,
        cy + inline_offset,
        dim_title,
        dim,
        title_size=dim_title_size,
        dim_size=dim_size,
        weight=weight,
    )
    return x, y, w, h


def group_centers(
    ax: plt.Axes,
    cx: float,
    items: list[dict[str, object]],
    *,
    min_w: float,
    min_h: float,
    gap: float,
    title_size: float = SIZE_MAIN,
    subtitle_size: float = SIZE_TINY,
    weight: str = "bold",
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[list[float], float, float]:
    """Compute equal-width centers for same-level horizontal modules."""
    required_w = min_w
    required_h = min_h
    for item in items:
        title = str(item["title"])
        subtitle = item.get("subtitle")
        item_title_size = float(item.get("title_size", title_size))
        item_subtitle_size = float(item.get("subtitle_size", subtitle_size))
        item_weight = str(item.get("weight", weight))
        if item.get("dim") is not None:
            w, h, _, _, _ = inline_dim_size_for_text(
                ax,
                title,
                str(item["dim"]),
                title_size=item_title_size,
                dim_size=item_subtitle_size,
                weight=item_weight,
                min_w=min_w,
                min_h=min_h,
                pad_x=pad_x,
                pad_y=pad_y,
            )
        else:
            w, h, _, _ = box_size_for_text(
                ax,
                title,
                subtitle=str(subtitle) if subtitle is not None else None,
                title_size=item_title_size,
                subtitle_size=item_subtitle_size,
                weight=item_weight,
                min_w=min_w,
                min_h=min_h,
                pad_x=pad_x,
                pad_y=pad_y,
            )
        required_w = max(required_w, w)
        required_h = max(required_h, h)
    count = len(items)
    total_w = count * required_w + (count - 1) * gap
    start = cx - total_w / 2 + required_w / 2
    return [start + index * (required_w + gap) for index in range(count)], required_w, required_h


def h_group(
    ax: plt.Axes,
    cx: float,
    cy: float,
    items: list[dict[str, object]],
    *,
    min_w: float,
    min_h: float,
    gap: float,
    title_size: float = SIZE_MAIN,
    subtitle_size: float = SIZE_TINY,
    weight: str = "bold",
    pad_x: float = BOX_PAD_X,
    pad_y: float = BOX_PAD_Y,
) -> tuple[list[float], float, float]:
    """Draw a same-level horizontal group with equal box sizes and gaps."""
    centers, w, h = group_centers(
        ax,
        cx,
        items,
        min_w=min_w,
        min_h=min_h,
        gap=gap,
        title_size=title_size,
        subtitle_size=subtitle_size,
        weight=weight,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    for item, item_cx in zip(items, centers):
        if item.get("dim") is not None:
            inline_dim_box(
                ax,
                item_cx,
                cy,
                w,
                h,
                str(item["title"]),
                str(item["dim"]),
                edge=str(item.get("edge", GRAY)),
                fill=str(item.get("fill", "white")),
                title_size=float(item.get("title_size", title_size)),
                dim_size=float(item.get("subtitle_size", subtitle_size)),
                weight=str(item.get("weight", weight)),
                pad_x=pad_x,
                pad_y=pad_y,
            )
        else:
            box(
                ax,
                item_cx,
                cy,
                w,
                h,
                str(item["title"]),
                subtitle=str(item["subtitle"]) if item.get("subtitle") is not None else None,
                edge=str(item.get("edge", GRAY)),
                fill=str(item.get("fill", "white")),
                title_size=float(item.get("title_size", title_size)),
                subtitle_size=float(item.get("subtitle_size", subtitle_size)),
                weight=str(item.get("weight", weight)),
                pad_x=pad_x,
                pad_y=pad_y,
            )
    return centers, w, h


def v_arrow_between(ax: plt.Axes, y0: float, y1: float, *, x: float = CENTER, color: str = LINE) -> None:
    arrow(ax, (x, y0), (x, y1), color=color, scale=ARROW_SCALE)


def state_pair_modules(ax: plt.Axes, cx: float, cy: float, incoming_y: float) -> tuple[float, float]:
    items = [
        {"title": "State 1", "subtitle": "[107]", "fill": DATA_FILL},
        {"title": "State 2", "subtitle": "[107]", "fill": DATA_FILL},
    ]
    centers, _, h = h_group(
        ax,
        cx,
        cy,
        items,
        min_w=0.250,
        min_h=0.076,
        gap=0.110,
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
    )
    top = cy + h / 2
    bottom = cy - h / 2
    branch_y = top + 0.024
    arrow(ax, (cx, incoming_y), (cx, branch_y))
    line(ax, [centers[0], centers[-1]], [branch_y, branch_y])
    arrow(ax, (centers[0], branch_y), (centers[0], top))
    arrow(ax, (centers[1], branch_y), (centers[1], top))
    return branch_y, bottom


def draw_panel_a(ax: plt.Axes) -> None:
    setup_axis(ax)
    panel_header(ax, "a", "Prediction task")

    _, pigment_h, _, _ = box_size_for_text(
        ax,
        "48 pigment states",
        subtitle="12 categories × 4 states",
        min_w=0.560,
        min_h=0.082,
    )
    _, pair_h, _, _ = box_size_for_text(ax, "1,176 pairwise combinations", min_w=0.700, min_h=0.060)
    _, screening_h, _, _ = box_size_for_text(ax, "Quality screening", min_w=0.500, min_h=0.060)
    _, retained_h, _, _ = box_size_for_text(ax, "896 retained combinations", min_w=0.660, min_h=0.060)
    _, sample_h, _, _ = box_size_for_text(ax, "Each retained combination", min_w=0.560, min_h=0.060)
    state_items = [
        {"title": "State 1", "subtitle": "[107]", "fill": DATA_FILL},
        {"title": "State 2", "subtitle": "[107]", "fill": DATA_FILL},
    ]
    _, _, state_h = group_centers(
        ax,
        CENTER,
        state_items,
        min_w=0.250,
        min_h=0.076,
        gap=0.110,
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
    )
    descriptor_text = "3 Lab + 3 process + 12 ID + 89 spectrum"
    _, descriptor_h = text_extent_axes(ax, descriptor_text, size=SIZE_TINY, weight="normal")
    _, measured_h, _, _, _ = inline_dim_size_for_text(
        ax,
        "Measured resultant CIELAB",
        "[3]",
        min_w=0.650,
        min_h=0.060,
    )
    (
        pigment_y,
        pair_y,
        screening_y,
        retained_y,
        sample_y,
        state_y,
        descriptor_y,
        measured_y,
    ) = stack_centers([pigment_h, pair_h, screening_h, retained_h, sample_h, state_h, descriptor_h, measured_h])

    pigment_box = box(
        ax,
        CENTER,
        pigment_y,
        0.560,
        0.082,
        "48 pigment states",
        subtitle="12 categories × 4 states",
        edge=DATA,
        fill=DATA_FILL,
    )
    pair_box = box(ax, CENTER, pair_y, 0.700, 0.060, "1,176 pairwise combinations", edge=DATA, fill=DATA_FILL)
    v_arrow_between(ax, y_extent(pigment_box)[1], y_extent(pair_box)[0], color=DATA)
    screening_box = box(ax, CENTER, screening_y, 0.500, 0.060, "Quality screening", edge=OPERATION, fill=OPERATION_FILL)
    v_arrow_between(ax, y_extent(pair_box)[1], y_extent(screening_box)[0], color=DATA)
    retained_box = box(ax, CENTER, retained_y, 0.660, 0.060, "896 retained combinations", edge=DATA, fill=DATA_FILL)
    v_arrow_between(ax, y_extent(screening_box)[1], y_extent(retained_box)[0], color=OPERATION)
    sample_box = box(
        ax,
        CENTER,
        sample_y,
        0.560,
        0.060,
        "Each retained combination",
        fill=DATA_FILL,
    )
    v_arrow_between(ax, y_extent(retained_box)[1], y_extent(sample_box)[0])
    state_top, state_bottom = state_pair_modules(ax, CENTER, state_y, incoming_y=y_extent(sample_box)[1])
    txt(ax, CENTER, descriptor_y, descriptor_text, size=SIZE_TINY, color=MUTED)
    descriptor_extent = text_y_extent(ax, descriptor_y, descriptor_text, size=SIZE_TINY)
    line(ax, [CENTER, CENTER], [state_bottom, descriptor_extent[0] + 0.006])
    measured_box = inline_dim_box(
        ax,
        CENTER,
        measured_y,
        0.650,
        0.060,
        "Measured resultant CIELAB",
        "[3]",
        fill=RESULT_FILL,
    )
    arrow(ax, (CENTER, descriptor_extent[1] - 0.006), (CENTER, y_extent(measured_box)[0]))
    validate_vertical_gaps(
        "panel a",
        [
            ("48 pigment states", y_extent(pigment_box)),
            ("pairwise combinations", y_extent(pair_box)),
            ("quality screening", y_extent(screening_box)),
            ("retained combinations", y_extent(retained_box)),
            ("each retained combination", y_extent(sample_box)),
            ("state vectors", (state_top, state_bottom)),
            ("state descriptor", descriptor_extent),
            ("measured resultant", y_extent(measured_box)),
        ],
    )


def fusion_ops(ax: plt.Axes, cx: float, cy: float) -> dict[str, float]:
    fusion_box = box(
        ax,
        cx,
        cy,
        0.760,
        0.086,
        "Symmetric fusion",
        subtitle=r"$(h_1+h_2)/2\quad |h_1-h_2|\quad h_1 \odot h_2$",
        edge=OPERATION,
        fill=OPERATION_FILL,
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
    )
    top, bottom = y_extent(fusion_box)
    return {
        "top": top,
        "bottom": bottom,
    }


def draw_panel_b(ax: plt.Axes) -> None:
    setup_axis(ax)
    panel_header(ax, "b", "CSP-Net architecture")

    inputs = [
        {"title": r"$\mathbf{x}_{1}$", "dim": "[107]", "edge": DATA, "fill": DATA_FILL},
        {"title": r"$\mathbf{x}_{2}$", "dim": "[107]", "edge": DATA, "fill": DATA_FILL},
    ]
    _, input_w, input_h = group_centers(ax, CENTER, inputs, min_w=0.250, min_h=0.058, gap=0.180)
    encoder_w, encoder_h, _, _ = box_size_for_text(
        ax,
        "Shared residual encoder",
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
        min_w=0.760,
        min_h=0.060,
        pad_x=0.018,
    )
    hidden_h = inline_dim_size_for_text(ax, r"$\mathbf{h}_{1}$", "[64]", min_w=0.150, min_h=0.050)[1]
    _, fusion_h, _, _ = box_size_for_text(
        ax,
        "Symmetric fusion",
        subtitle=r"$(h_1+h_2)/2\quad |h_1-h_2|\quad h_1 \odot h_2$",
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
        min_w=0.760,
        min_h=0.086,
    )
    _, concat_h, _, _, _ = inline_dim_size_for_text(ax, "Concatenate", "[192]", min_w=0.440, min_h=0.056)
    _, regression_h, _, _ = box_size_for_text(
        ax,
        "Residual regression head",
        subtitle=r"$192 \rightarrow 128 \rightarrow 64 \rightarrow 3$",
        min_w=0.760,
        min_h=0.080,
    )
    _, predicted_h, _, _, _ = inline_dim_size_for_text(
        ax,
        "Predicted CIELAB",
        "[3]",
        min_w=0.760,
        min_h=0.058,
    )
    (
        input_y,
        encoder_y,
        hidden_y,
        fusion_y,
        concat_y,
        regression_y,
        predicted_y,
    ) = stack_centers([input_h, encoder_h, hidden_h, fusion_h, concat_h, regression_h, predicted_h])

    left_x, right_x = CENTER - 0.235, CENTER + 0.235
    inline_dim_box(ax, left_x, input_y, input_w, input_h, r"$\mathbf{x}_{1}$", "[107]", fill=DATA_FILL)
    inline_dim_box(ax, right_x, input_y, input_w, input_h, r"$\mathbf{x}_{2}$", "[107]", fill=DATA_FILL)
    input_top, input_bottom = centered_y_extent(input_y, input_h)
    encoder_box = box(
        ax,
        CENTER,
        encoder_y,
        encoder_w,
        encoder_h,
        "Shared residual encoder",
        fill=OPERATION_FILL,
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
        pad_x=0.018,
    )
    encoder_top, encoder_bottom = y_extent(encoder_box)
    v_arrow_between(ax, input_bottom, encoder_top, x=left_x)
    v_arrow_between(ax, input_bottom, encoder_top, x=right_x)

    hidden_top, hidden_bottom = centered_y_extent(hidden_y, hidden_h)
    v_arrow_between(ax, encoder_bottom, hidden_top + 0.006, x=left_x)
    v_arrow_between(ax, encoder_bottom, hidden_top + 0.006, x=right_x)
    inline_dim_box(ax, left_x, hidden_y, 0.150, 0.050, r"$\mathbf{h}_{1}$", "[64]", edge=DATA, fill=DATA_FILL)
    inline_dim_box(ax, right_x, hidden_y, 0.150, 0.050, r"$\mathbf{h}_{2}$", "[64]", edge=DATA, fill=DATA_FILL)

    fusion = fusion_ops(ax, CENTER, fusion_y)
    branch_y = fusion["top"] + 0.020
    line(ax, [left_x, left_x, CENTER], [hidden_bottom - 0.006, branch_y, branch_y], lw=FLOW_LW, color=LINE)
    line(ax, [right_x, right_x, CENTER], [hidden_bottom - 0.006, branch_y, branch_y], lw=FLOW_LW, color=LINE)
    arrow(ax, (CENTER, branch_y), (CENTER, fusion["top"]))

    concat_box = inline_dim_box(
        ax,
        CENTER,
        concat_y,
        0.440,
        0.056,
        "Concatenate",
        "[192]",
        edge=OPERATION,
        fill=OPERATION_FILL,
    )
    arrow(ax, (CENTER, fusion["bottom"]), (CENTER, y_extent(concat_box)[0]), color=LINE)
    regression_box = box(
        ax,
        CENTER,
        regression_y,
        0.760,
        0.080,
        "Residual regression head",
        subtitle=r"$192 \rightarrow 128 \rightarrow 64 \rightarrow 3$",
        edge=OPERATION,
        fill=OPERATION_FILL,
    )
    v_arrow_between(ax, y_extent(concat_box)[1], y_extent(regression_box)[0], color=OPERATION)
    predicted_box = inline_dim_box(
        ax,
        CENTER,
        predicted_y,
        0.760,
        0.058,
        "Predicted CIELAB",
        "[3]",
        edge=RESULT,
        fill=RESULT_FILL,
    )
    v_arrow_between(ax, y_extent(regression_box)[1], y_extent(predicted_box)[0], color=RESULT)
    validate_vertical_gaps(
        "panel b",
        [
            ("input vectors", (input_top, input_bottom)),
            ("shared encoder", (encoder_top, encoder_bottom)),
            ("hidden vectors", (hidden_top, hidden_bottom)),
            ("symmetric fusion", (fusion["top"], fusion["bottom"])),
            ("concatenate", y_extent(concat_box)),
            ("regression head", y_extent(regression_box)),
            ("prediction", y_extent(predicted_box)),
        ],
    )


def draw_panel_c(ax: plt.Axes) -> None:
    setup_axis(ax)
    panel_header(ax, "c", "Training and evaluation")

    _, random_h, _, _ = box_size_for_text(
        ax,
        "Random split",
        min_w=0.430,
        min_h=0.066,
    )
    split_items = [
        {"title": "Training", "subtitle": "70%", "edge": DATA, "fill": DATA_FILL},
        {"title": "Validation", "subtitle": "15%", "edge": DATA, "fill": DATA_FILL},
        {"title": "Test", "subtitle": "15%", "edge": DATA, "fill": DATA_FILL},
    ]
    _, _, split_h = group_centers(
        ax,
        CENTER,
        split_items,
        min_w=0.225,
        min_h=0.068,
        gap=0.030,
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
        pad_x=0.006,
    )
    _, standardization_h, _, _ = box_size_for_text(
        ax,
        "Standardization",
        subtitle="fit on training data · applied to all subsets",
        min_w=0.760,
        min_h=0.074,
    )
    _, model_h, _, _ = box_size_for_text(ax, "Model fitting and selection", min_w=0.560, min_h=0.070)
    _, checkpoint_h, _, _ = box_size_for_text(ax, "Best checkpoint", min_w=0.450, min_h=0.074)
    _, evaluation_h, _, _ = box_size_for_text(
        ax,
        "Held-out evaluation",
        min_w=0.580,
        min_h=0.074,
    )
    (
        random_y,
        split_y,
        standardization_y,
        model_y,
        checkpoint_y,
        evaluation_y,
    ) = stack_centers([random_h, split_h, standardization_h, model_h, checkpoint_h, evaluation_h])

    random_box = box(
        ax,
        CENTER,
        random_y,
        0.430,
        0.066,
        "Random split",
        edge=OPERATION,
        fill=OPERATION_FILL,
    )
    (train_x, val_x, test_x), _, split_h = h_group(
        ax,
        CENTER,
        split_y,
        split_items,
        min_w=0.225,
        min_h=0.068,
        gap=0.030,
        title_size=SIZE_SMALL,
        subtitle_size=SIZE_TINY,
        pad_x=0.006,
    )
    split_top = split_y + split_h / 2
    split_bottom = split_y - split_h / 2
    branch_y = split_top + 0.032
    line(ax, [CENTER, CENTER], [y_extent(random_box)[1], branch_y], lw=FLOW_LW, color=OPERATION)
    line(ax, [train_x, test_x], [branch_y, branch_y], lw=FLOW_LW, color=OPERATION)
    arrow(ax, (train_x, branch_y), (train_x, split_top), color=OPERATION)
    arrow(ax, (val_x, branch_y), (val_x, split_top), color=OPERATION)
    arrow(ax, (test_x, branch_y), (test_x, split_top), color=OPERATION)

    standardization_box = box(
        ax,
        CENTER,
        standardization_y,
        0.760,
        0.074,
        "Standardization",
        subtitle="fit on training data · applied to all subsets",
        edge=OPERATION,
        fill=OPERATION_FILL,
    )
    standardization_extent = y_extent(standardization_box)

    model_x = (train_x + val_x) / 2
    model_box = box(
        ax,
        model_x,
        model_y,
        0.560,
        0.070,
        "Model fitting and selection",
        edge=OPERATION,
        fill=OPERATION_FILL,
    )
    checkpoint_box = box(ax, model_x, checkpoint_y, 0.450, 0.074, "Best checkpoint", edge=RESULT, fill=RESULT_FILL)
    evaluation_box = box(
        ax,
        CENTER,
        evaluation_y,
        0.580,
        0.074,
        "Held-out evaluation",
        edge=OPERATION,
        fill=OPERATION_FILL,
    )

    v_arrow_between(ax, split_bottom, standardization_extent[0], x=train_x, color=DATA)
    v_arrow_between(ax, split_bottom, standardization_extent[0], x=val_x, color=DATA)
    v_arrow_between(ax, split_bottom, standardization_extent[0], x=test_x, color=DATA)

    development_merge_y = y_extent(model_box)[0] + 0.044
    line(ax, [train_x, train_x], [standardization_extent[1], development_merge_y])
    line(ax, [val_x, val_x], [standardization_extent[1], development_merge_y])
    line(ax, [train_x, val_x], [development_merge_y, development_merge_y])
    arrow(ax, (model_x, development_merge_y), (model_x, y_extent(model_box)[0]))

    v_arrow_between(ax, y_extent(model_box)[1], y_extent(checkpoint_box)[0], x=model_x, color=OPERATION)

    held_merge_y = y_extent(evaluation_box)[0] + 0.056
    line(ax, [test_x, test_x], [standardization_extent[1], held_merge_y], lw=FLOW_LW, color=DATA)
    line(ax, [model_x, model_x], [y_extent(checkpoint_box)[1], held_merge_y], lw=FLOW_LW, color=RESULT)
    line(ax, [model_x, test_x], [held_merge_y, held_merge_y], lw=FLOW_LW, color=OPERATION)
    arrow(ax, (CENTER, held_merge_y), (CENTER, y_extent(evaluation_box)[0]), color=OPERATION)
    validate_vertical_gaps(
        "panel c",
        [
            ("random split", y_extent(random_box)),
            ("split branches", (split_top, split_bottom)),
            ("standardization note", standardization_extent),
            ("model fitting", y_extent(model_box)),
            ("best checkpoint", y_extent(checkpoint_box)),
            ("held-out evaluation", y_extent(evaluation_box)),
        ],
    )


def build_figure() -> plt.Figure:
    fig, axes = make_full_width_three_panel_figure()
    fig.set_size_inches(fig.get_figwidth(), fig.get_figheight() * FIG_HEIGHT_SCALE, forward=True)
    draw_panel_a(axes[0])
    draw_panel_b(axes[1])
    draw_panel_c(axes[2])
    for ax in axes:
        apply_flexible_panel_box(ax)
    validate_panel_geometry(fig, [(ax, None) for ax in axes])
    return fig


def main() -> None:
    DATA_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    saved_pdf = True
    previous_pad = figure_layout.EXPORT_CONTENT_PAD_IN
    try:
        figure_layout.EXPORT_CONTENT_PAD_IN = OUTPUT_PAD_IN
        try:
            save_svg_png(fig, OUTPUT_SVG, OUTPUT_PDF)
        except PermissionError as exc:
            if Path(str(exc.filename)).resolve() != OUTPUT_PDF.resolve():
                raise
            saved_pdf = False
            save_svg_png(fig, OUTPUT_SVG, OUTPUT_PNG)
    finally:
        figure_layout.EXPORT_CONTENT_PAD_IN = previous_pad
    fig.savefig(
        OUTPUT_PREVIEW,
        format="png",
        dpi=140,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)
    print(f"Saved: {OUTPUT_SVG}")
    if saved_pdf:
        print(f"Saved: {OUTPUT_PDF}")
    else:
        print(f"Skipped locked PDF: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved preview: {OUTPUT_PREVIEW}")


if __name__ == "__main__":
    main()
