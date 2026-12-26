"""One hidden layer, explicit derivatives and mini-batch SGD."""

import sys
import tarfile

import numpy as np


def forward(x, params):
    w, b, v, c = params
    h = np.maximum(0, x @ w + b)
    logits = h @ v + c
    # Subtracting a common offset keeps the exponential within range.
    shifted = logits - logits.max(1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    return h, logp


def gradients(x, y, params):
    h, logp = forward(x, params)
    # Softmax with mean cross entropy gives (probabilities - one hot) / batch size.
    delta = np.exp(logp)
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    # Backpropagate through the output weights and mask inactive ReLU units.
    hidden = (delta @ params[2].T) * (h > 0)
    return x.T @ hidden, hidden.sum(0), h.T @ delta, delta.sum(0)


def batch(data, name):
    raw = data.extractfile("cifar-10-batches-bin/" + name + ".bin").read()
    rows = np.frombuffer(raw, np.uint8).reshape(-1, 3073)
    return rows[:, 1:].astype(np.float32) / 255, rows[:, 0]


def run(path):
    with tarfile.open(path) as data:
        x, y = batch(data, "data_batch_1")
        test, truth = batch(data, "test_batch")
    mean = x.mean()
    scale = x.std()
    x = (x - mean) / scale
    test = (test - mean) / scale
    rng = np.random.default_rng(42)

    def init(n, m):
        return (rng.normal(size=(n, m)) * np.sqrt(2 / n)).astype(np.float32)

    params = [
        init(3072, 64),
        np.zeros(64, np.float32),
        init(64, 10),
        np.zeros(10, np.float32),
    ]
    for epoch in range(3):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            ids = order[start : start + 128]
            for p, g in zip(params, gradients(x[ids], y[ids], params), strict=True):
                p -= 0.02 * g
        logp = forward(x, params)[1]
        print("epoch", epoch + 1, "training loss", -logp[np.arange(len(y)), y].mean())
    print("Test accuracy", np.mean(forward(test, params)[1].argmax(1) == truth))


if __name__ == "__main__":
    run(sys.argv[1])
