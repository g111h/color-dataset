import torch

from color_mix.model import SymmetricMixNet


def test_model_is_symmetric_for_swapped_inputs():
    torch.manual_seed(0)
    model = SymmetricMixNet(numeric_dim=100, dropout=0.0)
    model.eval()

    batch = {"numeric": torch.randn(8, 2, 100)}
    swapped = {key: value[:, [1, 0]] for key, value in batch.items()}

    with torch.no_grad():
        pred = model(batch)
        pred_swapped = model(swapped)

    assert torch.allclose(pred, pred_swapped, atol=1e-6)
