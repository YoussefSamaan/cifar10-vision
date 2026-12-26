"""Compare fully connected and convolutional classifiers on the same CIFAR-10 split."""

import argparse
import tarfile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def decode(raw):
    rows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 3073)
    return rows[:, 1:].reshape(-1, 3, 32, 32).float() / 255, rows[:, 0].long()


def standardize(train, test):
    mean = train.mean((0, 2, 3), keepdim=True)
    scale = train.std((0, 2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
    return (train - mean) / scale, (test - mean) / scale


def model(name):
    if name == "mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(3072, 64), nn.ReLU(), nn.Linear(64, 10)
        )
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(2048, 10),
    )


def run(archive, epochs, seed):
    with tarfile.open(archive) as data:

        def batch(name):
            return decode(data.extractfile(f"cifar-10-batches-bin/{name}.bin").read())

        x, y = batch("data_batch_1")
        xt, yt = batch("test_batch")
    x, xt = standardize(x, xt)
    predictions = {}
    for name in ("mlp", "cnn"):
        torch.manual_seed(seed)
        net = model(name)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        loader = DataLoader(
            TensorDataset(x, y),
            batch_size=128,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        for _ in range(epochs):
            for images, labels in loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(net(images), labels)
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            predicted = torch.cat([net(b).argmax(1) for b in xt.split(128)])
        predictions[name] = predicted.numpy()
        print(
            name,
            "correct",
            int((predicted == yt).sum()),
            "of",
            len(yt),
            "parameters",
            sum(p.numel() for p in net.parameters()),
        )
    return y.numpy(), yt.numpy(), predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.archive, args.epochs, args.seed)
