import numpy as np
from scratch import forward, gradients


def test_backprop():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3, 4))
    y = np.array([0, 1, 1])
    params = [rng.normal(size=s) for s in ((4, 3), 3, (3, 2), 2)]

    def loss():
        return -forward(x, params)[1][np.arange(3), y].mean()

    for p, g in zip(params, gradients(x, y, params), strict=True):
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + 1e-5
            high = loss()
            p[i] = old - 1e-5
            low = loss()
            p[i] = old
            assert np.isclose(g[i], (high - low) / 2e-5, atol=1e-7)
