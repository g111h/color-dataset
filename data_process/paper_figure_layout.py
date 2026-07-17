# -*- coding: utf-8 -*-
"""论文配图统一布局。

布局约定
--------
1. 外层 panel bundle 等宽、等间距；标题相对于 bundle 居中。
2. 色条属于 bundle 内部。有色条时仅压缩该 bundle 的主图宽度。
3. 组合图主图保持等高，不使用正方形 ``box_aspect`` 强制宽高联动。
4. Atlas 等确实需要正方形面板的图，显式使用 ``apply_square_panel_box``。
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FixedLocator
from matplotlib.transforms import Bbox

FIGURE_LANGUAGE = "en"
_CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
FIG_W = 16.0                           # 双栏整宽图画布宽度（inch）

# Paper typography: all values are final exported point sizes.
FONT_FAMILY = "Arial"                 # 全局英文字体名称
FONT_SIZE_AXIS_LABEL = 20             # 坐标轴标签字号（如 Wavelength、Reflectance）
FONT_WEIGHT_AXIS_LABEL = "bold"       # 坐标轴标签字重：normal 常规，bold 粗体
FONT_SIZE_TICK = 18                   # 主坐标轴刻度文字字号
FONT_SIZE_PANEL_TITLE = 20            # 子图/面板标题字号（如 (a)、Mineral × Plant）
FONT_WEIGHT_PANEL_TITLE = "normal"    # 子图/面板标题字重
FONT_SIZE_SUPTITLE = 24               # 整张组合图总标题字号
FONT_WEIGHT_SUPTITLE = "bold"         # 整张组合图总标题字重
FONT_SIZE_LEGEND = 18                 # 图例文字字号
LEGEND_AXES_LOCATION = "best"        # 图例保持轴内，并自动选择遮挡最少的位置
LEGEND_FRAME_ALPHA = 0.88             # 轴内图例白色背景透明度
LEGEND_FRAME_EDGE_COLOR = "#C8C8C8"  # 轴内图例浅灰边框颜色
LEGEND_FRAME_LINEWIDTH = 0.7          # 轴内图例边框线宽
LEGEND_HANDLE_LENGTH = 1.7            # 图例线段长度
LEGEND_HANDLE_TEXT_PAD = 0.55         # 图例符号与文字间距
LEGEND_COLUMN_SPACING = 1.25          # 多列图例列间距
LEGEND_LABEL_SPACING = 0.35           # 图例各行间距
LEGEND_BORDER_PAD = 0.50              # 轴内图例边框与内容间距
FONT_SIZE_COLORBAR_TICK = 18          # 色条刻度数字字号
FONT_SIZE_COLORBAR_LABEL = 18         # 色条标签字号
FONT_SIZE_FIGURE_SUBTITLE = 18        # 整图副标题或顶部补充说明字号
FONT_SIZE_FOOTNOTE = 14               # 图片底部脚注或技术说明字号
FONT_SIZE_ANNOTATION = 18             # 主图内部注释文字字号
AXIS_LABEL_PAD_X = 9                  # X 轴标签与刻度的垂直距离（pt）
PANEL_TEXT_CLEARANCE_PT = 8           # 相邻子图与对方轴标签之间的最小安全距离（pt）

# 半栏单图：[width=0.5\linewidth]。源画布宽度严格等于双栏图的一半，
# 从而与 [width=1.0\linewidth] 双栏图拥有完全相同的 LaTeX 缩放倍率。
HALF_LAYOUT_BASE_W = 3.4              # 旧半栏布局基准宽度（inch，仅用于保持长宽比）
HALF_LAYOUT_SCALE = (FIG_W / 2) / HALF_LAYOUT_BASE_W  # 半栏画布同比放大倍率
HALF_FIG_W = FIG_W / 2                # 半栏图画布宽度：8 inch，与双栏图保持 1:2
HALF_FIG_H = 3.2 * HALF_LAYOUT_SCALE  # 半栏单图高度，同比保持原长宽比
HALF_STACK_FIG_H = 6.4 * HALF_LAYOUT_SCALE  # 半栏纵向双面板高度，同比保持原长宽比
HALF_MARGIN_LEFT = 0.16               # 半栏普通图主图左边界；可见文字外边界约为画布 5%
HALF_MARGIN_RIGHT = 0.95              # 半栏普通图主图右边界；与左侧可见内容留白平衡
HALF_MARGIN_TOP = 0.88                # 半栏图主图顶部，预留 16 pt 面板标题
HALF_MARGIN_BOTTOM = 0.13             # 半栏图主图底部，保留标签安全区并减少空白
HALF_Y_AXIS_LABEL_X = -0.14           # 半栏图 Y 标签固定槽（axes 坐标；适配 20/18 pt 字体）
HALF_CBAR_AXES_RIGHT = 0.82           # 带色条半栏图的主图右边界
HALF_CBAR_LEFT = 0.85                 # 半栏色条固定槽左边界
HALF_CBAR_WIDTH = 0.025               # 半栏色条固定宽度
HALF_SCATTER_SIZE = 8                 # 半栏密集散点的默认点面积（pt²）
SCATTER_TARGET_COVERAGE = 0.30        # 散点名义面积占主图面积的目标比例
SCATTER_SIZE_MIN = 12.0               # 自适应散点最小面积（pt²）
SCATTER_SIZE_MAX = 80.0               # 自适应散点最大面积（pt²）
HALF_STACK_MARGIN_TOP = 0.90          # 半栏双面板顶部边界，预留两行面板标题
HALF_STACK_MARGIN_BOTTOM = 0.06       # 半栏双面板底部边界
HALF_STACK_HSPACE = 0.36              # 半栏多排图统一紧凑行距，仍保留标题/轴标签安全区
MAX_LEGEND_HEIGHT_FRACTION = 0.36     # 图例高度最多占主图高度的比例
LEGEND_HEIGHT_GROWTH = 1.15           # 图例过大时每轮增加的画布高度倍率
LEGEND_HEIGHT_MAX_PASSES = 6          # 自动拉高画布的最大迭代次数
LEGEND_DATA_PAD_FRACTION = 0.06       # 图例与数据最高点之间的最小纵向留白比例
PAPER_SAVE_DPI = 600                  # 论文位图兼容输出分辨率（PDF/SVG 不依赖该值）
EXPORT_CONTENT_PAD_IN = 0.06          # 可见内容四周统一保留 0.06 inch 安全留白

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, "DejaVu Sans"],
    "axes.unicode_minus": False,
})

PANEL_COL_RATIOS = [1, 1, 1]
PANEL_WSPACE = 0.18
PANEL_HSPACE = 0.24                   # 整栏多排图统一紧凑行距，避免浪费纵向版面
MARGIN_LEFT = 0.06
MARGIN_RIGHT = 0.98
ATLAS_MARGIN_TOP = 0.90
ATLAS_MARGIN_BOTTOM = 0.11


def canonical_full_panel_width_inches() -> float:
    """整栏三列布局中每个标准列槽的物理宽度。"""
    horizontal_units = 3 + 2 * PANEL_WSPACE
    return FIG_W * (MARGIN_RIGHT - MARGIN_LEFT) / horizontal_units


# 正方形面板不再在列槽内缩小：两行图通过增加总高度容纳第二行。
ATLAS_FIG_H = canonical_full_panel_width_inches() * (2 + PANEL_HSPACE) / (
    ATLAS_MARGIN_TOP - ATLAS_MARGIN_BOTTOM
)

# 坐标轴标签使用 axes 坐标固定占位，不依赖刻度文字的实际宽度。
# 例如 0–90 的两位数刻度与 0–100 的三位数刻度不会再推移 Y 轴标签。
Y_AXIS_LABEL_X = -0.09                # 整栏三列默认 Y 标签槽；避免侵入相邻 panel
Y_AXIS_LABEL_Y = 0.50

# Lab 综合图：外层 3 个 bundle 等宽；色条只占用所属 bundle 的内部空间。
# 因此 bundle 间距始终一致，而有色条面板的主图宽度可以灵活压缩。
PANEL_CBAR_WIDTH_RATIOS = [1, 0.045, 0.065, 0.065]
PANEL_CBAR_WSPACE = 0.08

# Lab 三面板含两侧色条及纵向标签，需要比无色条 Atlas 更宽的 bundle 间安全槽。
LAB_COMBINED_PANEL_WSPACE = PANEL_WSPACE
# 仅为面板标题和坐标轴标签保留边界；整图说明放入论文 caption。
LAB_COMBINED_MARGIN_TOP = 0.85
LAB_COMBINED_MARGIN_BOTTOM = 0.18

# 双栏整宽、单行三面板（无色条）布局。
FULL_THREE_PANEL_MARGIN_TOP = 0.90     # 面板顶部边界
FULL_THREE_PANEL_MARGIN_BOTTOM = 0.20  # 面板底部边界，预留 16 pt X 标签
FULL_THREE_PANEL_FIG_H = canonical_full_panel_width_inches() / (
    FULL_THREE_PANEL_MARGIN_TOP - FULL_THREE_PANEL_MARGIN_BOTTOM
)


def atlas_row_axes_height_frac() -> float:
    """Atlas 单行 axes 高度占 fig 高度比例（height_ratios=[1,1], hspace=PANEL_HSPACE）。"""
    usable = ATLAS_MARGIN_TOP - ATLAS_MARGIN_BOTTOM
    return usable / (2 + PANEL_HSPACE)


def atlas_visible_x_bounds() -> tuple[float, float]:
    """计算 Atlas 正方形主图在画布中的最终左右可见边界。

    Atlas 的 GridSpec 列槽比正方形 axes 更宽；``set_box_aspect(1)`` 会把
    axes 居中缩入列槽。这里计算缩入后的真实边界，供其他整栏图对齐，
    而不是错误地复用 GridSpec 的名义 ``left/right``。
    """
    return MARGIN_LEFT, MARGIN_RIGHT


def lab_visible_x_bounds() -> tuple[float, float]:
    """Lab bundle 的外边界与 Atlas 正方形主图的实际边界保持一致。"""
    return atlas_visible_x_bounds()


def make_half_width_figure(*, projection: str | None = None) -> tuple[Figure, Axes]:
    """Create one fixed-size half-column figure with a dedicated main-axes slot."""
    fig = plt.figure(figsize=(HALF_FIG_W, HALF_FIG_H), facecolor="white")
    ax = fig.add_axes(
        [
            HALF_MARGIN_LEFT,
            HALF_MARGIN_BOTTOM,
            HALF_MARGIN_RIGHT - HALF_MARGIN_LEFT,
            HALF_MARGIN_TOP - HALF_MARGIN_BOTTOM,
        ],
        projection=projection,
    )
    return fig, ax


def add_half_width_colorbar(fig: Figure, ax: Axes, mappable, **kwargs):
    """Add a colorbar in a fixed half-column slot without automatic axes squeezing."""
    ax.set_position([
        HALF_MARGIN_LEFT,
        HALF_MARGIN_BOTTOM,
        HALF_CBAR_AXES_RIGHT - HALF_MARGIN_LEFT,
        HALF_MARGIN_TOP - HALF_MARGIN_BOTTOM,
    ])
    cax = fig.add_axes([
        HALF_CBAR_LEFT,
        HALF_MARGIN_BOTTOM,
        HALF_CBAR_WIDTH,
        HALF_MARGIN_TOP - HALF_MARGIN_BOTTOM,
    ])
    return fig.colorbar(mappable, cax=cax, **kwargs)


def make_half_width_stacked_figure() -> tuple[Figure, tuple[Axes, Axes]]:
    """Create a half-column figure containing two vertically stacked panels."""
    fig = plt.figure(figsize=(HALF_FIG_W, HALF_STACK_FIG_H), facecolor="white")
    gs = GridSpec(
        2,
        1,
        figure=fig,
        left=HALF_MARGIN_LEFT,
        right=HALF_MARGIN_RIGHT,
        top=HALF_STACK_MARGIN_TOP,
        bottom=HALF_STACK_MARGIN_BOTTOM,
        hspace=HALF_STACK_HSPACE,
    )
    return fig, (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]))


def finalize_half_width_axis(fig: Figure, ax: Axes) -> None:
    """Apply half-column typography, fixed label slot, and adaptive tick thinning."""
    apply_axis_typography(ax)
    apply_fixed_y_label_position(ax, x=HALF_Y_AXIS_LABEL_X)
    thin_overlapping_ticks(fig, ax)


def adaptive_scatter_size(
    fig: Figure,
    ax: Axes,
    effective_count: int,
    *,
    coverage: float = SCATTER_TARGET_COVERAGE,
    min_size: float = SCATTER_SIZE_MIN,
    max_size: float = SCATTER_SIZE_MAX,
) -> float:
    """Calculate marker area from physical axes area and effective point count.

    ``effective_count`` should describe visually distinct observations rather
    than duplicated table rows. The returned Matplotlib ``s`` value is in pt².
    """
    if effective_count <= 0:
        raise ValueError("effective_count must be positive")
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    width_pt = bbox.width / fig.dpi * 72.0
    height_pt = bbox.height / fig.dpi * 72.0
    axes_area_pt2 = width_pt * height_pt
    size = coverage * axes_area_pt2 / effective_count
    return float(np.clip(size, min_size, max_size))


def enforce_legend_clearance(
    fig: Figure,
    axes: tuple[Axes, ...] | list[Axes],
    *,
    max_height_fraction: float = MAX_LEGEND_HEIGHT_FRACTION,
    growth: float = LEGEND_HEIGHT_GROWTH,
    max_passes: int = LEGEND_HEIGHT_MAX_PASSES,
) -> float:
    """Increase figure height until no in-axes legend dominates its panel.

    The figure width is never changed, so a half-column figure remains exactly
    ``0.5\linewidth``. The returned value is the final figure height in inches.
    """
    # First create data-coordinate headroom for legends placed in the upper half
    # of an axes. This prevents a smaller legend from still covering extrema.
    for _ in range(max_passes + 1):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        changed = False
        for ax in axes:
            legend = ax.get_legend()
            if legend is None or not legend.get_visible():
                continue
            axes_box = ax.get_window_extent(renderer)
            legend_box = legend.get_window_extent(renderer)
            if legend_box.y0 <= axes_box.y0 + axes_box.height / 2:
                continue
            data_ymax = float(ax.dataLim.y1)
            y_low, y_high = ax.get_ylim()
            data_span = max(abs(y_high - y_low), 1e-12)
            legend_bottom_data = float(
                ax.transData.inverted().transform((axes_box.x0, legend_box.y0))[1]
            )
            required_bottom = data_ymax + data_span * LEGEND_DATA_PAD_FRACTION
            if legend_bottom_data < required_bottom:
                ax.set_ylim(y_low, y_low + data_span * growth)
                changed = True
        if not changed:
            break

    # Then enlarge only the affected row when its legend still dominates the
    # panel. Other stacked rows keep their physical height; width is unchanged.
    for _ in range(max_passes + 1):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ratios: list[tuple[float, int]] = []
        for index, ax in enumerate(axes):
            legend = ax.get_legend()
            if legend is None or not legend.get_visible():
                continue
            axes_height = ax.get_window_extent(renderer).height
            legend_height = legend.get_window_extent(renderer).height
            if axes_height > 0:
                ratios.append((legend_height / axes_height, index))
        if not ratios:
            return float(fig.get_figheight())
        largest_ratio, target_index = max(ratios)
        if largest_ratio <= max_height_fraction:
            return float(fig.get_figheight())
        _grow_stacked_axis_height(fig, axes, target_index, growth)
    raise ValueError(
        "Legend remains too tall after automatic figure-height expansion; "
        "shorten its labels or move it outside the axes."
    )


def _grow_stacked_axis_height(
    fig: Figure,
    axes: tuple[Axes, ...] | list[Axes],
    target_index: int,
    growth: float,
) -> None:
    """Grow one stacked row in physical inches while preserving all other rows.

    Axes must be passed in visual top-to-bottom order. Rows above the target are
    shifted upward by exactly the added height, so inter-row gaps and outer
    margins retain their original physical size.
    """
    old_height = float(fig.get_figheight())
    boxes = [ax.get_position().frozen() for ax in axes]
    target_height_in = boxes[target_index].height * old_height
    added_height_in = target_height_in * (growth - 1.0)
    new_height = old_height + added_height_in

    fig.set_size_inches(fig.get_figwidth(), new_height, forward=True)
    target_y0 = boxes[target_index].y0
    for index, (ax, box) in enumerate(zip(axes, boxes)):
        y0_in = box.y0 * old_height
        height_in = box.height * old_height
        if index == target_index:
            height_in += added_height_in
        elif box.y0 > target_y0:
            y0_in += added_height_in
        ax.set_position([
            box.x0,
            y0_in / new_height,
            box.width,
            height_in / new_height,
        ])


def lab_combined_fig_height() -> float:
    """Lab 综合图高度：单行 panel 外框与 Atlas 上排单元等高（配合 set_box_aspect(1)）。"""
    row_in = ATLAS_FIG_H * atlas_row_axes_height_frac()
    usable_frac = LAB_COMBINED_MARGIN_TOP - LAB_COMBINED_MARGIN_BOTTOM
    return row_in / usable_frac


def apply_square_panel_box(ax: Axes, *, data_aspect_equal: bool = False) -> None:
    """固定为正方形主图；只用于 Atlas、方形矩阵等需要正方形外框的图。"""
    if data_aspect_equal:
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.set_aspect("auto", adjustable="box")
    ax.set_box_aspect(1)


def apply_flexible_panel_box(ax: Axes, *, data_aspect_equal: bool = False) -> None:
    """保持 GridSpec 分配的等高空间，允许主图宽度随内部色条灵活变化。

    组合图中不要再调用 ``set_box_aspect(1)``，否则有色条的窄主图会同时
    变矮，导致各面板顶边和底边无法对齐。
    """
    ax.set_box_aspect(None)
    if data_aspect_equal:
        # 数据单位保持 1:1，但 axes 外框仍服从 GridSpec 的固定高度。
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.set_aspect("auto", adjustable="box")


def _nice_axis_limits_and_ticks(
    values,
    *,
    pad_fraction: float = 0.08,
    target_tick_count: int = 6,
) -> tuple[tuple[float, float], np.ndarray]:
    """Return padded, rounded axis limits and tick positions for shared axes."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("Cannot compute shared axis scale from empty/non-finite values.")
    low = float(np.min(arr))
    high = float(np.max(arr))
    span = max(high - low, 1.0)
    padded_low = low - span * pad_fraction
    padded_high = high + span * pad_fraction
    padded_span = max(padded_high - padded_low, 1.0)
    raw_step = padded_span / max(target_tick_count - 1, 1)
    exponent = np.floor(np.log10(raw_step))
    base = 10.0 ** exponent
    fraction = raw_step / base
    if fraction <= 1.0:
        nice_fraction = 1.0
    elif fraction <= 2.0:
        nice_fraction = 2.0
    elif fraction <= 5.0:
        nice_fraction = 5.0
    else:
        nice_fraction = 10.0
    step = nice_fraction * base
    limit_low = float(np.floor(padded_low / step) * step)
    limit_high = float(np.ceil(padded_high / step) * step)
    ticks = np.arange(limit_low, limit_high + step * 0.5, step)
    return (limit_low, limit_high), ticks


def validate_shared_xy_axis_scale(
    axes: list[Axes] | tuple[Axes, ...],
    *,
    tolerance: float = 1e-9,
) -> None:
    """Ensure side-by-side panels use identical x/y limits and major ticks."""
    if len(axes) < 2:
        return
    first = axes[0]
    expected_xlim = np.asarray(first.get_xlim(), dtype=float)
    expected_ylim = np.asarray(first.get_ylim(), dtype=float)
    expected_xticks = np.asarray(first.get_xticks(), dtype=float)
    expected_yticks = np.asarray(first.get_yticks(), dtype=float)
    for index, ax in enumerate(axes[1:], start=2):
        if not np.allclose(np.asarray(ax.get_xlim(), dtype=float), expected_xlim, atol=tolerance):
            raise ValueError(f"Panel {index} x-axis limits are not aligned with panel 1.")
        if not np.allclose(np.asarray(ax.get_ylim(), dtype=float), expected_ylim, atol=tolerance):
            raise ValueError(f"Panel {index} y-axis limits are not aligned with panel 1.")
        if not np.array_equal(np.asarray(ax.get_xticks(), dtype=float), expected_xticks):
            raise ValueError(f"Panel {index} x-axis ticks are not aligned with panel 1.")
        if not np.array_equal(np.asarray(ax.get_yticks(), dtype=float), expected_yticks):
            raise ValueError(f"Panel {index} y-axis ticks are not aligned with panel 1.")


def apply_shared_xy_axis_scale(
    axes: list[Axes] | tuple[Axes, ...],
    x_values,
    y_values,
    *,
    pad_fraction: float = 0.08,
    target_tick_count: int = 6,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Apply one shared XY scale to panels drawn in the same coordinate space.

    Use this only when side-by-side panels encode the same x/y dimensions
    (for example, CIELAB a* versus b* in multiple pigment-family panels).
    """
    x_limits, x_ticks = _nice_axis_limits_and_ticks(
        x_values,
        pad_fraction=pad_fraction,
        target_tick_count=target_tick_count,
    )
    y_limits, y_ticks = _nice_axis_limits_and_ticks(
        y_values,
        pad_fraction=pad_fraction,
        target_tick_count=target_tick_count,
    )
    for ax in axes:
        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in x_ticks]))
        ax.yaxis.set_major_locator(FixedLocator(y_ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{tick:g}" for tick in y_ticks]))
    validate_shared_xy_axis_scale(axes)
    return x_limits, y_limits


def apply_fixed_y_label_position(
    ax: Axes,
    *,
    x: float = Y_AXIS_LABEL_X,
    y: float = Y_AXIS_LABEL_Y,
) -> None:
    """将 Y 轴标签固定到统一槽位，不受刻度字符位数和宽度影响。

    ``x``、``y`` 使用 axes 坐标：主图左边界为 ``x=0``，垂直中心为
    ``y=0.5``。同一列上下主图尺寸一致时，调用本函数即可严格对齐标签。
    """
    ax.yaxis.set_label_coords(x, y)


def apply_axis_typography(ax: Axes) -> None:
    """Apply the shared paper font sizes and weights to one main axes."""
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_fontsize(FONT_SIZE_AXIS_LABEL)
        label.set_fontweight(FONT_WEIGHT_AXIS_LABEL)
    ax.title.set_fontsize(FONT_SIZE_PANEL_TITLE)
    ax.title.set_fontweight(FONT_WEIGHT_PANEL_TITLE)
    apply_panel_title_style(ax)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TICK)
    ax.xaxis.labelpad = AXIS_LABEL_PAD_X


PANEL_TITLE_LABEL_GAP = "  "
PANEL_TITLE_HANGING_INDENT = "      "


def format_panel_title(text: str) -> str:
    """Bold panel labels and add hanging indent for wrapped panel titles.

    Example:
        (a)  First line
             second line
    """
    text = str(text)
    match = re.match(r"^\(([a-f])\)\s*(.*)$", text, flags=re.DOTALL)
    if not match:
        return text

    label, title_body = match.groups()
    lines = title_body.splitlines()
    if not lines:
        return rf"$\bf{{({label})}}$"
    first_line = lines[0]
    continuation = [
        f"{PANEL_TITLE_HANGING_INDENT}{line}" if line.strip() else line
        for line in lines[1:]
    ]
    return "\n".join([rf"$\bf{{({label})}}${PANEL_TITLE_LABEL_GAP}{first_line}", *continuation])


def apply_panel_title_style(ax: Axes) -> None:
    """Left-align panel titles and emphasize the leading (a)/(b)/... label."""
    current = ax.get_title()
    if current:
        ax.set_title("", loc="center")
        ax.set_title(
            format_panel_title(current),
            loc="left",
            fontsize=FONT_SIZE_PANEL_TITLE,
            fontweight=FONT_WEIGHT_PANEL_TITLE,
        )


def _style_legend_artist(legend, *, framed: bool) -> None:
    """Apply the shared typography, spacing, and frame style to a legend."""
    if legend is None:
        return
    legend.set_frame_on(False)
    legend.handlelength = LEGEND_HANDLE_LENGTH
    legend.handletextpad = LEGEND_HANDLE_TEXT_PAD
    legend.columnspacing = LEGEND_COLUMN_SPACING
    legend.labelspacing = LEGEND_LABEL_SPACING
    legend.borderpad = LEGEND_BORDER_PAD
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor(LEGEND_FRAME_EDGE_COLOR)
    frame.set_linewidth(LEGEND_FRAME_LINEWIDTH)
    frame.set_alpha(0.0)
    for text_artist in legend.get_texts():
        text_artist.set_fontfamily(FONT_FAMILY)
        text_artist.set_fontsize(FONT_SIZE_LEGEND)
        text_artist.set_fontweight("normal")


def apply_legend_typography(
    ax: Axes, *, loc: str | None = LEGEND_AXES_LOCATION,
) -> None:
    """Style an axes legend and keep it inside the least-obstructive slot.

    Pass ``loc=None`` only when a specific plot has a documented reason to retain
    a nonstandard location.
    """
    legend = ax.get_legend()
    if legend is None:
        return
    if loc is not None:
        legend.set_loc(loc)
    _style_legend_artist(legend, framed=False)


def add_axes_legend(ax: Axes, *, handles=None, labels=None, ncol: int = 1, **kwargs):
    """Create a standard framed legend automatically placed inside the axes."""
    defaults = {
        "loc": LEGEND_AXES_LOCATION,
        "ncol": ncol,
        "frameon": False,
        "framealpha": 0.0,
        "fancybox": False,
        "fontsize": FONT_SIZE_LEGEND,
        "handlelength": LEGEND_HANDLE_LENGTH,
        "handletextpad": LEGEND_HANDLE_TEXT_PAD,
        "columnspacing": LEGEND_COLUMN_SPACING,
        "labelspacing": LEGEND_LABEL_SPACING,
        "borderpad": LEGEND_BORDER_PAD,
    }
    defaults.update(kwargs)
    if handles is None:
        legend = ax.legend(**defaults)
    elif labels is None:
        legend = ax.legend(handles=handles, **defaults)
    else:
        legend = ax.legend(handles=handles, labels=labels, **defaults)
    _style_legend_artist(legend, framed=False)
    return legend


def _artist_display_bbox(artist, renderer):
    """Return a finite display-coordinate bbox for overlap checks, if possible."""
    if artist is None or not getattr(artist, "get_visible", lambda: True)():
        return None
    try:
        bbox = artist.get_window_extent(renderer)
    except Exception:
        return None
    if bbox is None:
        return None
    points = np.asarray(bbox.get_points(), dtype=float)
    if not np.isfinite(points).all():
        return None
    if bbox.width <= 0 or bbox.height <= 0:
        return None
    return bbox


def _legend_overlap_score(legend, targets, renderer) -> float:
    legend_box = _artist_display_bbox(legend, renderer)
    if legend_box is None:
        return 0.0
    score = 0.0
    for target in targets:
        target_box = _artist_display_bbox(target, renderer)
        if target_box is None:
            continue
        overlap = Bbox.intersection(legend_box, target_box)
        if overlap is not None:
            score += float(overlap.width * overlap.height)
    return score


def place_legend_avoiding_content(
    ax: Axes,
    *,
    handles=None,
    labels=None,
    avoid_artists=None,
    locs: tuple[str, ...] = (
        "upper right", "upper left", "lower left", "lower right",
        "center right", "center left",
    ),
    split_if_needed: bool = False,
    ncol: int = 1,
    framealpha: float = LEGEND_FRAME_ALPHA,
):
    """Place an in-axes legend where it least overlaps data/annotations.

    If all candidate positions still overlap and ``split_if_needed`` is true,
    the legend is split into two smaller legends placed at the two best
    candidate slots.  Markers/lines remain untouched; only legend artists move.
    """
    if handles is None or labels is None:
        handles, labels = ax.get_legend_handles_labels()
    handles = list(handles)
    labels = list(labels)
    if not handles:
        return None

    targets = list(ax.lines) + list(ax.collections)
    if avoid_artists is not None:
        targets.extend(list(avoid_artists))
    targets = [target for target in targets if target not in handles]

    base_kwargs = {
        "ncol": ncol,
        "frameon": False,
        "framealpha": 0.0,
        "fancybox": False,
        "fontsize": FONT_SIZE_LEGEND,
        "handlelength": LEGEND_HANDLE_LENGTH,
        "handletextpad": LEGEND_HANDLE_TEXT_PAD,
        "columnspacing": LEGEND_COLUMN_SPACING,
        "labelspacing": LEGEND_LABEL_SPACING,
        "borderpad": LEGEND_BORDER_PAD,
    }

    scored: list[tuple[float, str]] = []
    best_loc = locs[0]
    best_score = float("inf")
    for loc in locs:
        legend = ax.legend(handles=handles, labels=labels, loc=loc, **base_kwargs)
        _style_legend_artist(legend, framed=False)
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        score = _legend_overlap_score(legend, targets, renderer)
        scored.append((score, loc))
        if score < best_score:
            best_score = score
            best_loc = loc
        if score == 0:
            return legend
        legend.remove()

    if not split_if_needed or len(handles) < 3:
        legend = ax.legend(handles=handles, labels=labels, loc=best_loc, **base_kwargs)
        _style_legend_artist(legend, framed=False)
        return legend

    scored.sort(key=lambda item: item[0])
    loc_a = scored[0][1]
    loc_b = next((loc for _, loc in scored if loc != loc_a), scored[1][1])
    split_at = int(np.ceil(len(handles) / 2))
    legend_a = ax.legend(
        handles=handles[:split_at],
        labels=labels[:split_at],
        loc=loc_a,
        **base_kwargs,
    )
    _style_legend_artist(legend_a, framed=False)
    ax.add_artist(legend_a)
    legend_b = ax.legend(
        handles=handles[split_at:],
        labels=labels[split_at:],
        loc=loc_b,
        **base_kwargs,
    )
    _style_legend_artist(legend_b, framed=False)
    return legend_b


def apply_colorbar_typography(cbar) -> None:
    """Apply shared vertical-colorbar typography and side assignments.

    The paper convention is fixed: label on the left, tick marks and tick text
    on the right.  Reapply it after every ``set_label`` call so Matplotlib
    defaults cannot move both into the same slot.
    """
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.yaxis.set_ticks_position("right")
    cbar.ax.yaxis.label.set_fontsize(FONT_SIZE_COLORBAR_LABEL)
    cbar.ax.yaxis.label.set_fontweight("normal")
    cbar.ax.tick_params(
        axis="y",
        labelsize=FONT_SIZE_COLORBAR_TICK,
        labelleft=False,
        labelright=True,
    )


def add_figure_suptitle(fig: Figure, text: str, *, y: float = 0.98, **kwargs) -> Text:
    """Add a consistently styled figure-level title."""
    defaults = {
        "fontsize": FONT_SIZE_SUPTITLE,
        "fontweight": FONT_WEIGHT_SUPTITLE,
        "y": y,
    }
    defaults.update(kwargs)
    return fig.suptitle(text, **defaults)


def add_figure_text(
    fig: Figure,
    x: float,
    y: float,
    text: str,
    *,
    role: str = "footnote",
    **kwargs,
) -> Text:
    """Add styled figure text for subtitles, footnotes, or annotations."""
    sizes = {
        "subtitle": FONT_SIZE_FIGURE_SUBTITLE,
        "footnote": FONT_SIZE_FOOTNOTE,
        "annotation": FONT_SIZE_ANNOTATION,
    }
    if role not in sizes:
        raise ValueError(f"Unknown figure-text role: {role!r}")
    defaults = {"fontsize": sizes[role]}
    defaults.update(kwargs)
    return fig.text(x, y, text, **defaults)


def apply_annotation_typography(text_artist: Text) -> None:
    """Style text drawn inside a panel."""
    text_artist.set_fontsize(FONT_SIZE_ANNOTATION)


def dense_grid_annotation_size(cell_count_per_row: int) -> float:
    """Return a legible annotation size for dense, fixed-width matrix cells."""
    if cell_count_per_row <= 0:
        return float(FONT_SIZE_ANNOTATION)
    # 半栏矩阵达到 10–12 列时，单元格数值必须随密度缩小以避免互相覆盖。
    return float(np.clip(90.0 / cell_count_per_row, 6.0, FONT_SIZE_ANNOTATION))


def _tick_labels_overlap(fig: Figure, labels: list[Text], axis: str, pad_px: float) -> bool:
    renderer = fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for label in labels if label.get_visible() and label.get_text()]
    if len(boxes) < 2:
        return False
    if axis == "x":
        boxes.sort(key=lambda box: box.x0)
        return any(left.x1 + pad_px > right.x0 for left, right in zip(boxes, boxes[1:]))
    boxes.sort(key=lambda box: box.y0)
    return any(lower.y1 + pad_px > upper.y0 for lower, upper in zip(boxes, boxes[1:]))


def thin_overlapping_ticks(
    fig: Figure,
    ax: Axes,
    *,
    axes: tuple[str, ...] = ("x", "y"),
    pad_px: float = 4.0,
) -> None:
    """Thin major ticks only when their rendered labels overlap.

    Every pass keeps alternating ticks and always retains both endpoints. Thus
    ``0, 50, ..., 600`` naturally becomes ``0, 100, ..., 600`` when required.
    Existing categorical labels are preserved together with their locations.
    """
    for axis_name in axes:
        axis_obj = ax.xaxis if axis_name == "x" else ax.yaxis
        fig.canvas.draw()
        locations = list(axis_obj.get_majorticklocs())
        labels = list(axis_obj.get_majorticklabels())
        texts = [label.get_text() for label in labels]
        if len(locations) != len(texts):
            continue

        # AutoLocator may return candidate ticks just outside the displayed limits.
        # Once converted to FixedLocator for thinning, those candidates would become
        # visible and appear beyond the canvas, so discard them first.
        limits = ax.get_xlim() if axis_name == "x" else ax.get_ylim()
        low, high = sorted(limits)
        visible = [index for index, location in enumerate(locations) if low <= location <= high]
        if len(visible) != len(locations):
            locations = [locations[index] for index in visible]
            texts = [texts[index] for index in visible]
            axis_obj.set_major_locator(FixedLocator(locations))
            axis_obj.set_major_formatter(FixedFormatter(texts))
            fig.canvas.draw()
            labels = list(axis_obj.get_majorticklabels())

        while len(locations) > 2 and _tick_labels_overlap(fig, labels, axis_name, pad_px):
            keep = list(range(0, len(locations), 2))
            if keep[-1] != len(locations) - 1:
                keep.append(len(locations) - 1)
            locations = [locations[index] for index in keep]
            texts = [texts[index] for index in keep]
            axis_obj.set_major_locator(FixedLocator(locations))
            axis_obj.set_major_formatter(FixedFormatter(texts))
            fig.canvas.draw()
            labels = list(axis_obj.get_majorticklabels())


# 兼容既有 Atlas 脚本；新组合图应明确调用 apply_flexible_panel_box。
apply_equal_panel_box = apply_square_panel_box


def add_bundle_title(
    fig: Figure,
    gs_outer: GridSpec,
    col: int,
    text: str,
    *,
    y_pad: float = 0.012,
    **kwargs,
) -> Text:
    """在完整 bundle（主图 + 可选色条）上方居中放置面板标题。"""
    bbox = gs_outer[col].get_position(fig)
    defaults = {
        "ha": "left",
        "va": "bottom",
        "clip_on": False,
        "fontsize": FONT_SIZE_PANEL_TITLE,
        "fontweight": FONT_WEIGHT_PANEL_TITLE,
    }
    defaults.update(kwargs)
    return fig.text(bbox.x0, bbox.y1 + y_pad, format_panel_title(text), **defaults)


def validate_panel_geometry(
    fig: Figure,
    panels: list[tuple[Axes, Axes | None]],
    *,
    tolerance: float = 1e-6,
) -> None:
    """检查组合图主图是否等高、上下对齐，并检查相邻 bundle 是否重叠。"""
    fig.canvas.draw()
    boxes = [ax.get_position() for ax, _ in panels]
    y0 = boxes[0].y0
    y1 = boxes[0].y1
    for index, bbox in enumerate(boxes[1:], start=2):
        if abs(bbox.y0 - y0) > tolerance or abs(bbox.y1 - y1) > tolerance:
            raise ValueError(
                f"第 {index} 个主图未与第 1 个主图上下对齐；"
                "组合图请使用 apply_flexible_panel_box，勿使用正方形 box_aspect。"
            )
    for left, right in zip(boxes, boxes[1:]):
        if left.x1 >= right.x0 - tolerance:
            raise ValueError("相邻主图空间发生重叠，请增大 PANEL_WSPACE。")

    # 轴框不重叠并不代表标签安全；右侧面板的 Y 标签也不能侵入左侧面板。
    renderer = fig.canvas.get_renderer()
    clearance_px = PANEL_TEXT_CLEARANCE_PT * fig.dpi / 72.0
    axes_in_display = [ax.get_window_extent(renderer) for ax, _ in panels]
    for index in range(1, len(panels)):
        previous_box = axes_in_display[index - 1]
        ylabel = panels[index][0].yaxis.label
        if not ylabel.get_text() or not ylabel.get_visible():
            continue
        label_box = ylabel.get_window_extent(renderer)
        if label_box.x0 < previous_box.x1 + clearance_px:
            raise ValueError(
                f"Panel {index + 1} Y label enters the preceding panel space; "
                "move the label inward or increase PANEL_WSPACE."
            )


def validate_english_figure(fig: Figure) -> None:
    """Reject a figure containing CJK text so paper graphics remain English-only.

    This checks titles, axis labels, tick labels, legends, annotations, colorbars,
    and figure-level text immediately before export. Greek and mathematical
    symbols such as Δ and λ are allowed.
    """
    violations: list[str] = []
    for artist in fig.findobj(match=Text):
        value = artist.get_text()
        if value and _CJK_PATTERN.search(value):
            violations.append(value.replace("\n", " / "))
    if violations:
        examples = "; ".join(dict.fromkeys(violations))
        raise ValueError(
            f"FIGURE_LANGUAGE={FIGURE_LANGUAGE!r}, but CJK text was found: {examples}"
        )


def validate_text_within_canvas(fig: Figure, *, tolerance_px: float = 1.0) -> None:
    """Reject exports whose visible text is clipped by the fixed canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    clipped: list[str] = []
    for artist in fig.findobj(match=Text):
        value = artist.get_text()
        if not value or not artist.get_visible():
            continue
        bbox = artist.get_window_extent(renderer)
        if (
            bbox.x0 < canvas.x0 - tolerance_px
            or bbox.x1 > canvas.x1 + tolerance_px
            or bbox.y0 < canvas.y0 - tolerance_px
            or bbox.y1 > canvas.y1 + tolerance_px
        ):
            clipped.append(value.replace("\n", " / "))
    if clipped:
        examples = "; ".join(dict.fromkeys(clipped))
        raise ValueError(f"Text exceeds the fixed figure canvas: {examples}")


def save_svg_png(fig: Figure, svg_path, png_path, *, dpi: int = PAPER_SAVE_DPI) -> None:
    """Save SVG and its companion with fixed padding.

    A PDF companion is treated as the formal paper output.  In that case an
    additional same-stem PNG preview is written beside the SVG, so data_image
    remains PDF-only while data_design contains both editable and preview files.
    """
    validate_english_figure(fig)
    validate_text_within_canvas(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    crop_left = max(0.0, float(tight.x0) - EXPORT_CONTENT_PAD_IN)
    crop_right = min(float(fig.get_figwidth()), float(tight.x1) + EXPORT_CONTENT_PAD_IN)
    crop_bottom = max(0.0, float(tight.y0) - EXPORT_CONTENT_PAD_IN)
    crop_top = min(float(fig.get_figheight()), float(tight.y1) + EXPORT_CONTENT_PAD_IN)
    content_bbox = Bbox.from_extents(
        crop_left, crop_bottom, crop_right, crop_top,
    )
    save_kwargs = {
        "facecolor": "white",
        "edgecolor": "none",
        "bbox_inches": content_bbox,
        "pad_inches": 0,
    }
    fig.savefig(svg_path, format="svg", **save_kwargs)

    companion_suffix = str(png_path).lower().rsplit(".", 1)[-1]
    if companion_suffix == "pdf":
        fig.savefig(png_path, format="pdf", **save_kwargs)
        preview_png_path = Path(svg_path).with_suffix(".png")
        fig.savefig(preview_png_path, format="png", dpi=dpi, **save_kwargs)
    elif companion_suffix == "png":
        fig.savefig(png_path, format="png", dpi=dpi, **save_kwargs)
    else:
        raise ValueError(
            "save_svg_png only supports a .pdf or .png companion output; "
            f"got: {png_path}"
        )


def make_lab_combined_gridspec(
    fig: Figure,
    has_cbar: tuple[bool, ...] | None = None,
) -> tuple[GridSpec, list[tuple[Axes, Axes | None]]]:
    """
    外层 3 列 bundle 等宽，大间距 PANEL_WSPACE 只存在于 bundle 之间。
    有色条：bundle 内部为 [灵活压缩的主图 | 色条]。
    无色条：主图占满整个 bundle，不保留空色条槽。

    所有主图共享相同的纵向范围；调用方应使用
    ``apply_flexible_panel_box``，避免用正方形 box_aspect 改变主图高度。
    返回 [(ax_panel, ax_cbar_or_none), ...] × 3。
    """
    n_panels = len(PANEL_COL_RATIOS)
    if has_cbar is None:
        has_cbar = (True, False, True)
    if len(has_cbar) != n_panels:
        raise ValueError(f"has_cbar 长度须为 {n_panels}，当前为 {len(has_cbar)}")

    visible_left, visible_right = lab_visible_x_bounds()
    gs_outer = GridSpec(
        1,
        n_panels,
        figure=fig,
        width_ratios=PANEL_COL_RATIOS,
        wspace=LAB_COMBINED_PANEL_WSPACE,
        left=visible_left,
        right=visible_right,
        top=LAB_COMBINED_MARGIN_TOP,
        bottom=LAB_COMBINED_MARGIN_BOTTOM,
    )

    panels: list[tuple[Axes, Axes | None]] = []
    for col in range(n_panels):
        if has_cbar[col]:
            gs_inner = gs_outer[col].subgridspec(
                1,
                4,
                width_ratios=PANEL_CBAR_WIDTH_RATIOS,
                wspace=PANEL_CBAR_WSPACE,
            )
            ax_panel = fig.add_subplot(gs_inner[0, 0])
            # Slot 1 is reserved for the colorbar label on the left.
            ax_cbar = fig.add_subplot(gs_inner[0, 2])
            # Slot 3 is reserved for colorbar tick labels on the right.
            panels.append((ax_panel, ax_cbar))
        else:
            ax_panel = fig.add_subplot(gs_outer[col])
            panels.append((ax_panel, None))
    return gs_outer, panels


def make_full_width_three_panel_figure(
    *, projections: tuple[str | None, str | None, str | None] = (None, None, None),
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Create a full-width row of three equal panels without colorbars."""
    visible_left, visible_right = atlas_visible_x_bounds()
    fig = plt.figure(figsize=(FIG_W, FULL_THREE_PANEL_FIG_H), facecolor="white")
    gs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=PANEL_COL_RATIOS,
        wspace=PANEL_WSPACE,
        left=visible_left,
        right=visible_right,
        top=FULL_THREE_PANEL_MARGIN_TOP,
        bottom=FULL_THREE_PANEL_MARGIN_BOTTOM,
    )
    axes = tuple(
        fig.add_subplot(gs[0, col], projection=projections[col])
        for col in range(3)
    )
    return fig, axes
