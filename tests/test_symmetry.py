import numpy as np
import pandas as pd

from color_mix.data import load_mix_records

from color_mix.features import PigmentFeatureEncoder, reflectance_percent_to_kubelka_munk
from color_mix.model import SymmetricMixNet


def test_pigment_base_id_is_one_hot_and_not_scaled():
    encoder = PigmentFeatureEncoder(
        metadata_by_code={
            "C1-1": {"目数": 4, "稀释度": 1, "颜料类别": "矿物颜料"},
            "C12-2": {"目数": 10, "稀释度": 0.5, "颜料类别": "植物颜料"},
        },
        lab_by_code={
            "C1-1": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            "C12-2": np.asarray([4.0, 5.0, 6.0], dtype=np.float32),
        },
        spectrum_by_code={
            "C1-1": np.asarray([0.1, 0.2], dtype=np.float32),
            "C12-2": np.asarray([0.3, 0.4], dtype=np.float32),
        },
        spectrum_wavelengths=[400.0, 401.0],
        pigment_base_ids=[1, 12],
    )
    encoder.fit_numeric_scaler(["C1-1", "C12-2"])

    names = encoder.feature_names
    assert "pigment_id" not in names
    assert names[6:8] == ["pigment_C1", "pigment_C12"]

    encoded = encoder.encode_one("C12-2")["numeric"]
    assert encoded[names.index("pigment_C1")] == 0.0
    assert encoded[names.index("pigment_C12")] == 1.0


def test_encoder_can_exclude_spectrum_features():
    encoder = PigmentFeatureEncoder(
        metadata_by_code={
            "C1-1": {"目数": 4, "稀释度": 1, "颜料类别": "矿物颜料"},
            "C12-2": {"目数": 10, "稀释度": 0.5, "颜料类别": "植物颜料"},
        },
        lab_by_code={
            "C1-1": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            "C12-2": np.asarray([4.0, 5.0, 6.0], dtype=np.float32),
        },
        spectrum_by_code={},
        spectrum_wavelengths=[],
        pigment_base_ids=[1, 12],
        use_spectrum=False,
    )
    encoder.fit_numeric_scaler(["C1-1", "C12-2"])

    names = encoder.feature_names
    assert not any(name.startswith("reflectance_") for name in names)
    assert encoder.numeric_dim == 8
    assert encoder.encode_one("C12-2")["numeric"].shape == (8,)


def test_encoder_can_exclude_lab_features_for_spectrum_only_mode():
    encoder = PigmentFeatureEncoder(
        metadata_by_code={
            "C1-1": {"目数": 4, "稀释度": 1, "颜料类别": "矿物颜料"},
            "C12-2": {"目数": 10, "稀释度": 0.5, "颜料类别": "植物颜料"},
        },
        lab_by_code={
            "C1-1": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            "C12-2": np.asarray([4.0, 5.0, 6.0], dtype=np.float32),
        },
        spectrum_by_code={
            "C1-1": np.asarray([0.1, 0.2], dtype=np.float32),
            "C12-2": np.asarray([0.3, 0.4], dtype=np.float32),
        },
        spectrum_wavelengths=[400.0, 410.0],
        pigment_base_ids=[1, 12],
        use_lab_features=False,
    )
    encoder.fit_numeric_scaler(["C1-1", "C12-2"])

    names = encoder.feature_names
    assert "L" not in names
    assert "a" not in names
    assert "b" not in names
    assert names[:3] == ["mesh", "dilution", "pigment_property"]
    assert names[3:5] == ["pigment_C1", "pigment_C12"]
    assert encoder.numeric_dim == 7
    assert encoder.encode_one("C12-2")["numeric"].shape == (7,)


def test_encoder_can_use_kubelka_munk_spectrum_features():
    encoder = PigmentFeatureEncoder(
        metadata_by_code={
            "C1-1": {"目数": 4, "稀释度": 1, "颜料类别": "矿物颜料"},
            "C12-2": {"目数": 10, "稀释度": 0.5, "颜料类别": "植物颜料"},
        },
        lab_by_code={
            "C1-1": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            "C12-2": np.asarray([4.0, 5.0, 6.0], dtype=np.float32),
        },
        spectrum_by_code={
            "C1-1": np.asarray([50.0, 25.0], dtype=np.float32),
            "C12-2": np.asarray([80.0, 40.0], dtype=np.float32),
        },
        spectrum_wavelengths=[400.0, 410.0],
        pigment_base_ids=[1, 12],
        spectrum_feature_mode="reflectance-km",
    )

    names = encoder.feature_names
    assert names[-4:] == ["reflectance_400nm", "reflectance_410nm", "km_400nm", "km_410nm"]
    assert encoder.spectrum_feature_dim == 4
    assert encoder.numeric_dim == 12

    raw = encoder.raw_numeric_features("C1-1")
    expected_km = reflectance_percent_to_kubelka_munk(np.asarray([50.0, 25.0], dtype=np.float32))
    np.testing.assert_allclose(raw[-4:], np.asarray([50.0, 25.0, *expected_km], dtype=np.float32))


def test_default_pigment_encoding_uses_original_c_number_one_hot():
    base_names = ["赭石", "朱砂", "雄黄", "雌黄", "石绿", "石青", "蛤白", "茜草", "花青", "炭黑"]
    metadata = {
        f"C{index}-1": {"颜料配方": f"{name}100%"}
        for index, name in enumerate(base_names, start=1)
    }
    metadata.update(
        {
            "C11-1": {"颜料配方": "胭脂20%+花青80%"},
            "C12-1": {"颜料配方": "藤黄20%+花青80%"},
        }
    )
    lab_by_code = {
        code: np.asarray([float(index), 0.0, 0.0], dtype=np.float32)
        for index, code in enumerate(metadata)
    }
    encoder = PigmentFeatureEncoder(
        metadata_by_code=metadata,
        lab_by_code=lab_by_code,
        spectrum_by_code={},
        spectrum_wavelengths=[],
        use_spectrum=False,
    )

    assert encoder.pigment_component_names == []
    assert encoder.pigment_base_ids == list(range(1, 13))
    assert encoder.pigment_feature_names == [f"pigment_C{index}" for index in range(1, 13)]
    c11 = dict(zip(encoder.feature_names, encoder.raw_numeric_features("C11-1")))
    assert c11["pigment_C11"] == np.float32(1.0)
    assert c11["pigment_C12"] == np.float32(0.0)


def test_formula_composition_encoding_still_round_trips_when_explicitly_requested():
    base_names = ["赭石", "朱砂", "雄黄", "雌黄", "石绿", "石青", "蛤白", "茜草", "花青", "炭黑"]
    metadata = {
        f"C{index}-1": {"颜料配方": f"{name}100%"}
        for index, name in enumerate(base_names, start=1)
    }
    metadata.update(
        {
            "C11-1": {"颜料配方": "胭脂20%+花青80%"},
            "C12-1": {"颜料配方": "藤黄20%+花青80%"},
        }
    )
    lab_by_code = {
        code: np.asarray([float(index), 0.0, 0.0], dtype=np.float32)
        for index, code in enumerate(metadata)
    }
    component_names = [
        "赭石", "朱砂", "雄黄", "雌黄", "石绿", "石青",
        "蛤白", "茜草", "炭黑", "藤黄", "胭脂", "花青",
    ]
    encoder = PigmentFeatureEncoder(
        metadata_by_code=metadata,
        lab_by_code=lab_by_code,
        spectrum_by_code={},
        spectrum_wavelengths=[],
        pigment_component_names=component_names,
        use_spectrum=False,
    )

    assert encoder.pigment_component_names == component_names
    assert encoder.pigment_component_names[-2:] == ["胭脂", "花青"]
    assert encoder.pigment_id_dim == 12

    c11 = dict(zip(encoder.feature_names, encoder.raw_numeric_features("C11-1")))
    assert c11["pigment_胭脂"] == np.float32(0.2)
    assert c11["pigment_花青"] == np.float32(0.8)
    assert sum(c11[name] for name in encoder.pigment_feature_names) == np.float32(1.0)

    c12 = dict(zip(encoder.feature_names, encoder.raw_numeric_features("C12-1")))
    assert c12["pigment_藤黄"] == np.float32(0.2)
    assert c12["pigment_花青"] == np.float32(0.8)
    assert sum(c12[name] for name in encoder.pigment_feature_names) == np.float32(1.0)

    encoder.fit_numeric_scaler(list(metadata))
    restored = PigmentFeatureEncoder.from_dict(encoder.to_dict())
    assert restored.pigment_component_names == encoder.pigment_component_names
    np.testing.assert_allclose(
        restored.raw_numeric_features("C11-1"),
        encoder.raw_numeric_features("C11-1"),
    )


def test_old_base_id_one_hot_encoder_round_trips_without_formula_metadata():
    encoder = PigmentFeatureEncoder(
        metadata_by_code={"C1-1": {}, "C12-1": {}},
        lab_by_code={
            "C1-1": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            "C12-1": np.asarray([4.0, 5.0, 6.0], dtype=np.float32),
        },
        spectrum_by_code={},
        spectrum_wavelengths=[],
        pigment_base_ids=[1, 12],
        use_spectrum=False,
    )
    encoder.fit_numeric_scaler(["C1-1", "C12-1"])

    restored = PigmentFeatureEncoder.from_dict(encoder.to_dict())

    assert restored.pigment_component_names == []
    assert restored.pigment_base_ids == [1, 12]
    assert restored.pigment_feature_names == ["pigment_C1", "pigment_C12"]


def test_model_is_symmetric_for_swapped_inputs():
    import torch

    torch.manual_seed(0)
    model = SymmetricMixNet(numeric_dim=100, dropout=0.0)
    model.eval()

    batch = {"numeric": torch.randn(8, 2, 100)}
    swapped = {key: value[:, [1, 0]] for key, value in batch.items()}

    with torch.no_grad():
        pred = model(batch)
        pred_swapped = model(swapped)

    assert torch.allclose(pred, pred_swapped, atol=1e-6)


def test_wide_spectrum_uses_baseline_corrected_reflectance(tmp_path):
    path = tmp_path / "lab.csv"
    df = pd.DataFrame(
        [
            {
                "Label": "C1-1",
                "L": 1.0,
                "a": 2.0,
                "b": 3.0,
                "ColorA": "C1-1",
                "ColorB": "C1-1",
                "340nm_reflectance": 50.0,
                "340nm_baseline": 100.0,
            },
            {
                "Label": "C1-1+C1-1",
                "L": 1.1,
                "a": 2.1,
                "b": 3.1,
                "ColorA": "C1-1",
                "ColorB": "C1-1",
                "340nm_reflectance": 60.0,
                "340nm_baseline": 100.0,
            },
        ]
    )
    df.to_csv(path, index=False)

    _, _, _, spectrum_by_code, wavelengths = load_mix_records(path, spectrum_min=340, spectrum_max=340)

    assert wavelengths == [340.0]
    assert spectrum_by_code["C1-1"].tolist() == [50.0]


def test_spectrum_sampling_step_filters_wavelengths(tmp_path):
    path = tmp_path / "lab.csv"
    rows = []
    for label, lab in [("C1-1", (1.0, 2.0, 3.0)), ("C1-1+C1-1", (1.1, 2.1, 3.1))]:
        row = {
            "Label": label,
            "L": lab[0],
            "a": lab[1],
            "b": lab[2],
            "ColorA": "C1-1",
            "ColorB": "C1-1",
        }
        for wavelength in [340, 341, 342, 343]:
            row[f"{wavelength}nm_reflectance"] = float(wavelength)
            row[f"{wavelength}nm_baseline"] = 100.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

    _, _, _, spectrum_by_code, wavelengths = load_mix_records(
        path, spectrum_min=340, spectrum_max=343, spectrum_step=2
    )

    assert wavelengths == [340.0, 342.0]
    assert spectrum_by_code["C1-1"].tolist() == [340.0, 342.0]

def test_model_can_output_lab_plus_spectrum_with_split_heads_symmetrically():
    import torch

    torch.manual_seed(0)
    model = SymmetricMixNet(
        numeric_dim=100,
        dropout=0.0,
        output_dim=48,
        pigment_encoder_type="conv",
        metadata_dim=55,
        spectrum_dim=45,
    )
    model.eval()

    assert hasattr(model, "lab_head")
    assert hasattr(model, "spectrum_head")
    assert model.spectrum_head is not None
    assert hasattr(model.encoder, "metadata_net")
    assert hasattr(model.encoder, "spectrum_net")

    batch = {"numeric": torch.randn(8, 2, 100)}
    swapped = {key: value[:, [1, 0]] for key, value in batch.items()}

    with torch.no_grad():
        pred = model(batch)
        pred_swapped = model(swapped)

    assert pred.shape == (8, 48)
    assert torch.allclose(pred, pred_swapped, atol=1e-6)


def test_model_can_output_spectrum_only_symmetrically():
    import torch

    torch.manual_seed(0)
    model = SymmetricMixNet(
        numeric_dim=52,
        dropout=0.0,
        output_dim=45,
        head_type="spectrum",
        pigment_encoder_type="conv",
        metadata_dim=7,
        spectrum_dim=45,
    )
    model.eval()

    assert not hasattr(model, "lab_head")
    assert hasattr(model, "spectrum_head")

    batch = {"numeric": torch.randn(8, 2, 52)}
    swapped = {key: value[:, [1, 0]] for key, value in batch.items()}

    with torch.no_grad():
        pred = model(batch)
        pred_swapped = model(swapped)

    assert pred.shape == (8, 45)
    assert torch.allclose(pred, pred_swapped, atol=1e-6)


def test_model_can_use_legacy_single_head():
    import torch

    model = SymmetricMixNet(numeric_dim=100, dropout=0.0, output_dim=48, head_type="single")
    batch = {"numeric": torch.randn(8, 2, 100)}

    with torch.no_grad():
        pred = model(batch)

    assert hasattr(model, "head")
    assert pred.shape == (8, 48)


def test_mix_records_can_include_target_spectrum_step_10(tmp_path):
    path = tmp_path / "lab.csv"
    rows = []
    for label, lab, offset in [("C1-1", (1.0, 2.0, 3.0), 0.0), ("C1-1+C1-1", (1.1, 2.1, 3.1), 10.0)]:
        row = {
            "Label": label,
            "L": lab[0],
            "a": lab[1],
            "b": lab[2],
            "ColorA": "C1-1",
            "ColorB": "C1-1",
        }
        for wavelength in [340, 350, 360]:
            row[f"{wavelength}nm_reflectance"] = float(wavelength) + offset
            row[f"{wavelength}nm_baseline"] = 100.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)

    records, _, _, _, _ = load_mix_records(
        path,
        spectrum_min=340,
        spectrum_max=360,
        spectrum_step=10,
        include_target_spectrum=True,
        target_spectrum_min=340,
        target_spectrum_max=360,
        target_spectrum_step=10,
    )

    assert len(records) == 1
    assert records[0].target_spectrum.tolist() == [350.0, 360.0, 370.0]

def test_conv_pigment_encoder_requires_valid_spectrum_split():
    import pytest

    with pytest.raises(ValueError):
        SymmetricMixNet(numeric_dim=10, pigment_encoder_type="conv", metadata_dim=10, spectrum_dim=0)

