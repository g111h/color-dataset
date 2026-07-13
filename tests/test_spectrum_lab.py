import importlib.util

import numpy as np
import pytest

from color_mix import spectrum_lab
from color_mix.features import StandardScaler
from color_mix.spectrum_lab import normalize_reflectance, reflectance_to_lab
from color_mix.train import DifferentiableSpectrumToLab


def test_normalize_reflectance_accepts_percent_values():
    actual = normalize_reflectance(np.asarray([0.0, 50.0, 100.0]))
    assert actual.tolist() == [0.0, 0.5, 1.0]


@pytest.mark.skipif(importlib.util.find_spec("colour") is None, reason="colour-science is not installed")
def test_reflectance_to_lab_returns_three_values_for_flat_white():
    wavelengths = np.arange(380, 781, 10)
    reflectances = np.ones_like(wavelengths, dtype=float)

    lab = reflectance_to_lab(wavelengths, reflectances)

    assert lab.shape == (3,)
    assert lab[0] == pytest.approx(100.0, abs=1.0)
    assert abs(lab[1]) < 1.0
    assert abs(lab[2]) < 1.0


@pytest.mark.skipif(importlib.util.find_spec("colour") is None, reason="colour-science is not installed")
def test_differentiable_spectrum_to_lab_matches_numpy_and_backpropagates():
    torch = pytest.importorskip("torch")
    wavelengths = np.arange(380, 781, 20, dtype=float)
    reflectances = np.full(wavelengths.shape, 50.0, dtype=np.float32)
    spectrum_scaler = StandardScaler(mean=np.zeros_like(reflectances), std=np.ones_like(reflectances))
    target_scaler = StandardScaler(mean=np.zeros(3, dtype=np.float32), std=np.ones(3, dtype=np.float32))
    converter = DifferentiableSpectrumToLab(
        wavelengths.tolist(),
        spectrum_scaler=spectrum_scaler,
        target_scaler=target_scaler,
    )

    spectrum = torch.tensor(reflectances[None, :], requires_grad=True)
    lab = converter(spectrum)
    expected = reflectance_to_lab(wavelengths, reflectances)

    assert lab.detach().numpy()[0] == pytest.approx(expected, abs=1e-3)
    lab.sum().backward()
    assert torch.isfinite(spectrum.grad).all()


def test_recompute_lab_table_from_wide_spectrum_writes_default_output(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    source = tmp_path / "Lab训练总表.csv"
    pd.DataFrame(
        [
            {
                "Label": "C1-1",
                "L": 0.0,
                "a": 0.0,
                "b": 0.0,
                "ColorA": "C1-1",
                "ColorB": "C1-1",
                "400nm_reflectance": 50.0,
                "400nm_baseline": 100.0,
                "410nm_reflectance": 25.0,
                "410nm_baseline": 50.0,
            }
        ]
    ).to_csv(source, index=False)

    def fake_reflectance_to_lab(wavelengths, reflectances, **kwargs):
        assert wavelengths.tolist() == [400.0, 410.0]
        assert reflectances.tolist() == [50.0, 50.0]
        assert kwargs["illuminant"] == "D65"
        return np.asarray([10.0, 20.0, 30.0])

    monkeypatch.setattr(spectrum_lab, "reflectance_to_lab", fake_reflectance_to_lab)

    output = spectrum_lab.recompute_lab_table_from_spectra(source)

    assert output == tmp_path / "Lab训练总表_2.csv"
    written = pd.read_csv(output)
    assert written.loc[0, ["L", "a", "b"]].tolist() == [10.0, 20.0, 30.0]

