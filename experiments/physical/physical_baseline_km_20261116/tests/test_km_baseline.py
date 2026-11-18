import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from km_baseline import EPSILON, WAVELENGTHS, km_transform, km_inverse, mix_km, spectrum_to_lab


class TestSimplifiedKM(unittest.TestCase):
    def test_forward_inverse(self):
        reflectance = np.geomspace(EPSILON, 1.0, 1000)
        np.testing.assert_allclose(km_inverse(km_transform(reflectance)), reflectance, rtol=2e-14)

    def test_self_pair(self):
        reflectance = np.linspace(.01, 1, 421)
        np.testing.assert_allclose(mix_km(reflectance, reflectance), reflectance, rtol=2e-14)

    def test_symmetry(self):
        a, b = np.linspace(.01, .8, 421), np.linspace(.9, .2, 421)
        np.testing.assert_array_equal(mix_km(a, b), mix_km(b, a))

    def test_valid_range_and_finiteness(self):
        a, b = np.geomspace(EPSILON, 1, 421), np.linspace(1, .01, 421)
        mixed = mix_km(a, b)
        self.assertTrue(np.isfinite(mixed).all())
        self.assertTrue(((mixed > 0) & (mixed <= 1)).all())
        np.testing.assert_allclose(km_transform(km_inverse(np.array([0., 1., 1e6, 1e12])), epsilon=1e-14),
                                   [0., 1., 1e6, 1e12], rtol=1e-12)

    def test_zero_floor_is_explicit(self):
        np.testing.assert_allclose(mix_km(np.zeros(4), np.zeros(4)), EPSILON, rtol=1e-14)

    def test_invalid_data_rejected(self):
        for values in [[-.1], [1.01], [float('nan')], [float('inf')], []]:
            with self.assertRaises(ValueError):
                km_transform(values)
        with self.assertRaises(ValueError):
            mix_km([.1], [.1, .2])
        with self.assertRaises(ValueError):
            spectrum_to_lab([360, 361], [.1, .2])

    def test_d65_white_and_black(self):
        np.testing.assert_allclose(spectrum_to_lab(WAVELENGTHS, np.ones(421)), [100., 0., 0.], atol=.02)
        np.testing.assert_allclose(spectrum_to_lab(WAVELENGTHS, np.zeros(421)), [0., 0., 0.], atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
