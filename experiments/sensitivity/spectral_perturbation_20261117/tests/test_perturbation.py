"""Required checks for perturbation units, conversion and split isolation."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run


class TestPerturbation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT / 'inputs/verified_spectra.npz') as stored:
            cls.spectra = stored['reflectance']
            cls.basis = stored['xyz_basis']
            cls.labels = stored['lab_base']

    def test_zero_unchanged(self):
        np.testing.assert_array_equal(run.perturb(self.spectra, np.zeros(896)), self.spectra)

    def test_amplitude_and_clipping(self):
        for p in [1, 3, 5]:
            epsilon = run.coefficients(p, 896, 1, 0)
            self.assertTrue((np.abs(epsilon) <= p/100).all())
            result = run.perturb(self.spectra, epsilon)
            self.assertTrue(((result >= 0) & (result <= 1)).all())
            np.testing.assert_array_equal(result, np.clip(self.spectra*(1+epsilon[:,None]), 0, 1))
        np.testing.assert_array_equal(run.perturb(np.array([[.99,.5]]), np.array([.05])), [[1,.525]])

    def test_colour_conversion(self):
        np.testing.assert_allclose(run.convert_batch(self.spectra,self.basis), self.labels, atol=1e-9, rtol=0)
        audit = run.read_json(ROOT / 'audit/data_audit.json')
        self.assertLess(audit['unperturbed_label_max_de76_difference'], 1e-7)

    def test_rng_isolation_and_reproducibility(self):
        np.random.seed(7)
        expected = np.random.get_state()
        one = run.coefficients(5, 896, 1, 0)
        two = run.coefficients(5, 896, 1, 0)
        np.testing.assert_array_equal(one, two)
        actual = np.random.get_state()
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2:], actual[2:])
        self.assertFalse(np.array_equal(one, run.coefficients(5,896,1,1)))

    def test_validation_test_unchanged(self):
        original = run.get_splits()
        targets = {r.label:r.target_lab+np.array([1,0,0],np.float32) for r in original[0]}
        noisy = run.injected_splits(original,targets)
        self.assertIs(noisy[1], original[1])
        self.assertIs(noisy[2], original[2])
        self.assertEqual([r.label for r in noisy[0]], [r.label for r in original[0]])
        for a,b in zip(original[0],noisy[0]):
            self.assertEqual((a.color_a,a.color_b), (b.color_a,b.color_b))
            np.testing.assert_array_equal(b.target_lab,a.target_lab+np.array([1,0,0],np.float32))
        baseline = run.injected_splits(original,{r.label:r.target_lab for r in original[0]})
        for a,b in zip(original[0],baseline[0]):
            np.testing.assert_array_equal(a.target_lab,b.target_lab)


if __name__ == '__main__':
    unittest.main(verbosity=2)
