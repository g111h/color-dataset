from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np

REFLECTANCE_COLUMN_RE = re.compile(r"^(?P<wavelength>\d+(?:\.\d+)?)nm_reflectance$")


def _require_colour():
    """延迟导入 colour，避免没有安装时在 import 本模块阶段直接失败。"""
    try:
        import colour  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "反射率转 Lab 需要安装 colour-science：pip install colour-science"
        ) from exc
    return colour


def _as_float_array(values: Iterable[float] | np.ndarray, name: str) -> np.ndarray:
    """把输入统一转成一维 float 数组，并检查空数组/高维数组。"""
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def normalize_reflectance(reflectances: Iterable[float] | np.ndarray) -> np.ndarray:
    """统一反射率单位。

    数据可能是百分数制 0-100，也可能是小数制 0-1。这里沿用
    ``src/spectrum2Lab`` 的判断方式：最大值大于 1.5 时认为是百分数。
    """
    reflectance = _as_float_array(reflectances, "reflectances")
    finite = reflectance[np.isfinite(reflectance)]
    if finite.size == 0:
        raise ValueError("reflectances contains no finite values")
    if np.nanmax(finite) > 1.5:
        reflectance = reflectance / 100.0

    # 反射率物理上不应为负；不裁剪上限，保留校正后略高于 1 的情况。
    return np.clip(reflectance, 0.0, None)


def resample_spectrum_for_lab(
    wavelengths: Iterable[float] | np.ndarray,
    reflectances: Iterable[float] | np.ndarray,
    interval: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a spectrum to a Lab-compatible regular interval for evaluation."""
    wavelength = _as_float_array(wavelengths, "wavelengths")
    reflectance = _as_float_array(reflectances, "reflectances")
    if wavelength.shape != reflectance.shape:
        raise ValueError(
            f"wavelengths and reflectances must have the same length, got {wavelength.size} and {reflectance.size}"
        )
    mask = np.isfinite(wavelength) & np.isfinite(reflectance)
    wavelength = wavelength[mask]
    reflectance = reflectance[mask]
    if wavelength.size < 2:
        raise ValueError("At least two finite spectrum points are required for Lab evaluation")
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    reflectance = reflectance[order]
    grid = np.arange(wavelength[0], wavelength[-1] + 0.5 * interval, interval, dtype=np.float64)
    return grid, np.interp(grid, wavelength, reflectance)


def smooth_reflectance(
    reflectances: Iterable[float] | np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
) -> np.ndarray:
    """使用 Savitzky-Golay 滤波平滑反射率曲线。

    这部分对应 ``spectrum2Lab`` 参考文件中的平滑逻辑，用于降低高频噪声。
    默认训练/转换不强制平滑，只有调用方显式传 ``smooth=True`` 时才使用。
    """
    reflectance = _as_float_array(reflectances, "reflectances")
    if reflectance.size <= window_length:
        return reflectance
    if window_length % 2 == 0:
        window_length += 1
    if window_length <= polyorder:
        raise ValueError("window_length must be greater than polyorder")

    try:
        from scipy.signal import savgol_filter
    except ImportError as exc:
        raise ImportError("smooth_reflectance requires scipy: pip install scipy") from exc

    smoothed = savgol_filter(reflectance, window_length=window_length, polyorder=polyorder)
    return np.clip(smoothed, 0.0, None)


def reflectance_to_xyz(
    wavelengths: Iterable[float] | np.ndarray,
    reflectances: Iterable[float] | np.ndarray,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
    smooth: bool = False,
    smooth_window_length: int = 7,
    smooth_polyorder: int = 2,
) -> np.ndarray:
    """把反射率光谱转换为 CIE XYZ。

    逻辑参考 ``src/spectrum2Lab/01_光谱数据转化RGB_可视化_平滑增强版.py``：
    先构造 ``colour.SpectralDistribution``，再使用 CIE 1931 2° 标准观察者
    和指定光源计算 XYZ。返回值使用 colour-science 的 0-100 XYZ 标尺。
    """
    colour = _require_colour()
    wavelength = _as_float_array(wavelengths, "wavelengths")
    reflectance = normalize_reflectance(reflectances)
    if wavelength.shape != reflectance.shape:
        raise ValueError(
            f"wavelengths and reflectances must have the same length, got {wavelength.size} and {reflectance.size}"
        )

    # 清理 NaN/inf，并按波长升序排列，避免输入表顺序影响结果。
    mask = np.isfinite(wavelength) & np.isfinite(reflectance)
    wavelength = wavelength[mask]
    reflectance = reflectance[mask]
    if wavelength.size == 0:
        raise ValueError("spectrum contains no finite wavelength/reflectance pairs")

    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    reflectance = reflectance[order]
    if smooth:
        reflectance = smooth_reflectance(
            reflectance,
            window_length=smooth_window_length,
            polyorder=smooth_polyorder,
        )

    # colour 接受 {波长: 反射率} 形式的光谱分布。反射率必须是 0-1 小数。
    spd = colour.SpectralDistribution(dict(zip(wavelength.tolist(), reflectance.tolist())))
    cmfs = colour.MSDS_CMFS[observer]
    illuminant_sd = colour.SDS_ILLUMINANTS[illuminant]
    return np.asarray(colour.sd_to_XYZ(spd, cmfs, illuminant_sd), dtype=np.float64)


def xyz_basis_matrix(
    wavelengths: Iterable[float] | np.ndarray,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
) -> np.ndarray:
    """Build a linear reflectance-to-XYZ basis for differentiable training losses.

    Each row maps one decimal reflectance sample at the corresponding wavelength
    to XYZ on the same 0-100 scale returned by ``reflectance_to_xyz``.
    """
    wavelength = _as_float_array(wavelengths, "wavelengths")
    basis = np.eye(wavelength.size, dtype=np.float64)
    return np.stack(
        [
            reflectance_to_xyz(wavelength, row, illuminant=illuminant, observer=observer)
            for row in basis
        ],
        axis=0,
    )


def lab_whitepoint_xyz(
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
) -> np.ndarray:
    """Return the Lab reference white XYZ with Y=1 for the given illuminant."""
    colour = _require_colour()
    x, y = np.asarray(colour.CCS_ILLUMINANTS[observer][illuminant], dtype=np.float64)
    if y <= 0:
        raise ValueError(f"Invalid whitepoint for illuminant {illuminant!r}: {(x, y)!r}")
    return np.asarray([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def reflectance_to_lab(
    wavelengths: Iterable[float] | np.ndarray,
    reflectances: Iterable[float] | np.ndarray,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
    smooth: bool = False,
    smooth_window_length: int = 7,
    smooth_polyorder: int = 2,
) -> np.ndarray:
    """把反射率光谱转换为 CIE L*a*b*。

    返回 ``np.ndarray([L, a, b])``。这里先算 XYZ，再转换到 Lab；
    ``colour.sd_to_XYZ`` 输出是 0-100 标尺，所以传给 ``XYZ_to_Lab`` 前要除以 100。
    """
    colour = _require_colour()
    xyz = reflectance_to_xyz(
        wavelengths,
        reflectances,
        illuminant=illuminant,
        observer=observer,
        smooth=smooth,
        smooth_window_length=smooth_window_length,
        smooth_polyorder=smooth_polyorder,
    )
    whitepoint = colour.CCS_ILLUMINANTS[observer][illuminant]
    return np.asarray(colour.XYZ_to_Lab(xyz / 100.0, illuminant=whitepoint), dtype=np.float64)


def read_spectrum_table(
    path: str | Path,
    wavelength_column: str | None = None,
    reflectance_column: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """读取 CSV/XLS/XLSX 光谱表。

    如果不指定列名，默认第一列是波长，第二列是反射率，和 ``spectrum2Lab``
    参考脚本保持一致。
    """
    import pandas as pd

    file_path = Path(path)
    if file_path.suffix.lower() == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    wavelength_values = df[wavelength_column] if wavelength_column is not None else df.iloc[:, 0]
    reflectance_values = df[reflectance_column] if reflectance_column is not None else df.iloc[:, 1]

    wavelength = np.asarray(wavelength_values, dtype=np.float64)
    reflectance = np.asarray(reflectance_values, dtype=np.float64)
    mask = np.isfinite(wavelength) & np.isfinite(reflectance)
    return wavelength[mask], reflectance[mask]


def spectrum_file_to_lab(
    path: str | Path,
    wavelength_column: str | None = None,
    reflectance_column: str | None = None,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
    smooth: bool = False,
) -> np.ndarray:
    """从光谱文件读取反射率并转换为 Lab。"""
    wavelengths, reflectances = read_spectrum_table(
        path,
        wavelength_column=wavelength_column,
        reflectance_column=reflectance_column,
    )
    return reflectance_to_lab(
        wavelengths,
        reflectances,
        illuminant=illuminant,
        observer=observer,
        smooth=smooth,
    )


def default_recomputed_lab_output_path(path: str | Path) -> Path:
    """Return the default output path for a Lab table with recomputed Lab columns."""
    input_path = Path(path)
    return input_path.with_name(f"{input_path.stem}_2{input_path.suffix}")


def _read_dataframe(path: str | Path):
    import pandas as pd

    file_path = Path(path)
    if file_path.suffix.lower() == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                return pd.read_csv(file_path, encoding=encoding)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(file_path)
    return pd.read_excel(file_path)


def _find_reflectance_columns(columns: Iterable[object]) -> list[tuple[float, str]]:
    reflectance_columns: list[tuple[float, str]] = []
    for column in columns:
        column_name = str(column).strip()
        match = REFLECTANCE_COLUMN_RE.match(column_name)
        if match:
            reflectance_columns.append((float(match.group("wavelength")), column_name))
    return sorted(reflectance_columns, key=lambda item: item[0])


def _filter_wavelengths(
    wavelengths: np.ndarray,
    reflectances: np.ndarray,
    wavelength_min: float | None = None,
    wavelength_max: float | None = None,
    wavelength_step: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if wavelength_min is not None and wavelength_max is not None and wavelength_min > wavelength_max:
        raise ValueError(f"wavelength_min {wavelength_min} must be <= wavelength_max {wavelength_max}")
    if wavelength_step is not None and wavelength_step <= 0:
        raise ValueError(f"wavelength_step {wavelength_step} must be > 0")

    mask = np.ones(wavelengths.shape, dtype=bool)
    if wavelength_min is not None:
        mask &= wavelengths >= wavelength_min
    if wavelength_max is not None:
        mask &= wavelengths <= wavelength_max
    wavelengths = wavelengths[mask]
    reflectances = reflectances[mask]
    if wavelength_step is None:
        return wavelengths, reflectances

    if wavelengths.size == 0:
        return wavelengths, reflectances
    anchor = wavelength_min if wavelength_min is not None else float(wavelengths[0])
    remainder = np.mod(wavelengths - anchor, wavelength_step)
    tolerance = max(1e-6, abs(wavelength_step) * 1e-6)
    step_mask = (remainder <= tolerance) | (np.abs(remainder - wavelength_step) <= tolerance)
    return wavelengths[step_mask], reflectances[step_mask]


def _row_wide_reflectance(
    row,
    reflectance_columns: list[tuple[float, str]],
    use_baseline: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    wavelengths: list[float] = []
    reflectances: list[float] = []
    for wavelength, reflectance_column in reflectance_columns:
        reflectance = pd.to_numeric(row[reflectance_column], errors="coerce")
        if pd.isna(reflectance):
            continue
        value = float(reflectance)
        if use_baseline:
            baseline_column = reflectance_column.replace("_reflectance", "_baseline")
            if baseline_column not in row.index:
                raise ValueError(f"Missing baseline column {baseline_column!r} for {reflectance_column!r}")
            baseline = pd.to_numeric(row[baseline_column], errors="coerce")
            if pd.isna(baseline) or float(baseline) == 0.0:
                continue
            value = value / float(baseline) * 100.0
        wavelengths.append(wavelength)
        reflectances.append(value)

    if not wavelengths:
        label = row.get("Label", "<unknown>")
        raise ValueError(f"Row {label!r} has no finite reflectance values")
    return np.asarray(wavelengths, dtype=np.float64), np.asarray(reflectances, dtype=np.float64)


def recompute_lab_table_from_spectra(
    input_csv: str | Path,
    output_csv: str | Path | None = None,
    illuminant: str = "D65",
    observer: str = "CIE 1931 2 Degree Standard Observer",
    smooth: bool = False,
    use_baseline: bool = True,
    wavelength_min: float | None = None,
    wavelength_max: float | None = None,
    wavelength_step: float | None = None,
) -> Path:
    """Recompute ``L``, ``a`` and ``b`` in a Lab wide table from spectrum columns.

    The current Lab tables store columns such as ``200nm_reflectance`` and
    ``200nm_baseline``. By default this function uses
    ``reflectance / baseline * 100`` as percent reflectance before converting to
    Lab, matching the model input preprocessing.
    """
    import pandas as pd

    input_path = Path(input_csv)
    output_path = Path(output_csv) if output_csv is not None else default_recomputed_lab_output_path(input_path)
    df = _read_dataframe(input_path)
    reflectance_columns = _find_reflectance_columns(df.columns)
    if not reflectance_columns:
        raise ValueError(f"{input_path} does not contain *_reflectance columns")

    lab_values: list[np.ndarray] = []
    for _, row in df.iterrows():
        wavelengths, reflectances = _row_wide_reflectance(row, reflectance_columns, use_baseline=use_baseline)
        wavelengths, reflectances = _filter_wavelengths(
            wavelengths,
            reflectances,
            wavelength_min=wavelength_min,
            wavelength_max=wavelength_max,
            wavelength_step=wavelength_step,
        )
        if wavelengths.size == 0:
            label = row.get("Label", "<unknown>")
            raise ValueError(f"Row {label!r} has no wavelengths after filtering")
        lab_values.append(
            reflectance_to_lab(
                wavelengths,
                reflectances,
                illuminant=illuminant,
                observer=observer,
                smooth=smooth,
            )
        )

    labs = np.asarray(lab_values, dtype=np.float64)
    for column in ("L", "a", "b"):
        if column not in df.columns:
            df[column] = np.nan
    df.loc[:, ["L", "a", "b"]] = pd.DataFrame(labs, index=df.index, columns=["L", "a", "b"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path

