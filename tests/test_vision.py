import torch
from vision import decode, model, standardize


def test_inputs():
    x, y = decode(bytes([7, 255]) + bytes(3071))
    assert y.item() == 7 and x.sum() == 1
    for name in ("cnn", "mlp"):
        assert model(name)(x).shape == (1, 10)


def test_scaling():
    a, b = standardize(torch.tensor([[[[0.0, 2.0]]]]), torch.tensor([[[[4.0]]]]))
    assert a.mean() == 0 and b.item() == 3
