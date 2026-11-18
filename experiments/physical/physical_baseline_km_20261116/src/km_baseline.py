"""Simplified single-constant K–M baseline on measured reflectances.

Measured inputs are treated as proxies for infinite-thickness reflectance.
Fixed 0.5 weights represent an equal effective-scattering approximation.
"""
from pathlib import Path
import os
import sys
import numpy as np

WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
CACHE = Path(__file__).resolve().parents[1] / 'cache/matplotlib'
CACHE.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(CACHE)
SNAPSHOT = WORK / 'experiments/formal/revision_round_20261116/comparison/source_snapshot/archive_project/src'
sys.path.insert(0, str(SNAPSHOT))
from color_mix.spectrum_lab import reflectance_to_lab
from colour.utilities import domain_range_scale

EPSILON = 1e-8
WAVELENGTHS = np.arange(360.0, 781.0, 1.0)


def validate_reflectance(values):
    reflectance = np.asarray(values, dtype=np.float64)
    if reflectance.size == 0 or not np.isfinite(reflectance).all():
        raise ValueError('Reflectance must be nonempty and finite.')
    if np.any((reflectance < 0) | (reflectance > 1)):
        raise ValueError('Expected explicitly normalized decimal reflectance in [0, 1].')
    return reflectance


def km_transform(reflectance, epsilon=EPSILON):
    if not 0 < epsilon < 1:
        raise ValueError('epsilon must be between zero and one.')
    bounded = np.maximum(validate_reflectance(reflectance), epsilon)
    return np.square(1.0 - bounded) / (2.0 * bounded)


def km_inverse(transformed):
    values = np.asarray(transformed, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('K–M transformed values must be finite and nonnegative.')
    radical = np.hypot(values, np.sqrt(2.0) * np.sqrt(values))
    return 1.0 / (1.0 + values + radical)


def mix_km(reflectance_a, reflectance_b):
    a = validate_reflectance(reflectance_a)
    b = validate_reflectance(reflectance_b)
    if a.shape != b.shape:
        raise ValueError('Input spectra must have identical shapes and wavelength grids.')
    result = km_inverse(0.5 * km_transform(a) + 0.5 * km_transform(b))
    return validate_reflectance(result)


def mix_reflectance_mean(reflectance_a, reflectance_b):
    a = validate_reflectance(reflectance_a)
    b = validate_reflectance(reflectance_b)
    if a.shape != b.shape:
        raise ValueError('Input spectra must have identical shapes.')
    return validate_reflectance(0.5 * a + 0.5 * b)


def spectrum_to_lab(wavelengths, reflectance):
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    values = validate_reflectance(reflectance)
    if wavelengths.shape != values.shape or not np.array_equal(wavelengths, WAVELENGTHS):
        raise ValueError('Expected the complete measured 360–780 nm grid at 1 nm spacing.')
    # Decimal inputs in [0,1] avoid the existing converter's percent-unit heuristic.
    with domain_range_scale('reference'):
        return reflectance_to_lab(wavelengths, values, illuminant='D65',
            observer='CIE 1931 2 Degree Standard Observer', smooth=False)
