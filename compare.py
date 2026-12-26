"""Replay the NumPy MLP with the same batches and PyTorch autograd."""

import csv
import sys
import tarfile

import numpy as np
import torch
from scratch import batch, forward, gradients
from torch import nn


def compare(path, dtype, writer):
    with tarfile.open(path) as data:
        x, y = batch(data, "data_batch_1")
        test, truth = batch(data, "test_batch")
    mean, scale = x.mean(), x.std()
    x, test = [((z - mean) / scale).astype(dtype) for z in (x, test)]
    rng = np.random.default_rng(42)

    def init(n, m):
        return (
            (rng.normal(size=(n, m)) * np.sqrt(2 / n)).astype(np.float32).astype(dtype)
        )

    params = [init(3072, 64), np.zeros(64, dtype), init(64, 10), np.zeros(10, dtype)]
    model = nn.Sequential(nn.Linear(3072, 64), nn.ReLU(), nn.Linear(64, 10)).to(
        torch.from_numpy(x).dtype
    )
    with torch.no_grad():
        for weight, p in zip(model.parameters(), params, strict=True):
            weight.copy_(torch.from_numpy(p.T))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(3):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 128):
            ids = order[start : start + 128]
            grads = gradients(x[ids], y[ids], params)
            optimizer.zero_grad()
            loss = loss_fn(
                model(torch.from_numpy(x[ids])), torch.from_numpy(y[ids]).long()
            )
            loss.backward()
            for p, g, w in zip(params, grads, model.parameters(), strict=True):
                if epoch == start == 0:
                    np.testing.assert_allclose(
                        g, w.grad.numpy().T, atol=1e-6 if dtype == np.float32 else 1e-12
                    )
                p -= 0.02 * g
            optimizer.step()
        with torch.no_grad():
            a = forward(test, params)[1]
            b = model(torch.from_numpy(test)).log_softmax(1).numpy()
            idx = np.arange(len(truth)), truth
            writer.writerow(
                [
                    dtype.__name__,
                    epoch + 1,
                    -a[idx].mean(),
                    -b[idx].mean(),
                    (a.argmax(1) == truth).mean(),
                    (b.argmax(1) == truth).mean(),
                    (a.argmax(1) != b.argmax(1)).sum(),
                ]
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with open("results/comparison.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "precision",
                "epoch",
                "numpy_loss",
                "torch_loss",
                "numpy_accuracy",
                "torch_accuracy",
                "disagreements",
            ]
        )
        for dtype in (np.float32, np.float64):
            compare(sys.argv[1], dtype, writer)
