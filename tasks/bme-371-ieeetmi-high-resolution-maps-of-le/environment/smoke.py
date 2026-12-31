"""Tiny interface check. No accuracy or physical scoring."""

import numpy as np
from mechanics import compute_strains


def sample():
    p = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
    )
    atlas = np.sin(np.arange(20)[:, None, None] * np.pi / 20) ** 2 * p[None, :, :]
    direction = np.broadcast_to(np.eye(3), (20, 4, 3, 3)).copy()
    y = atlas.copy()
    y[:, :, 2] -= np.roll(atlas[:, :, 2], 1, axis=0)
    sigma = np.full_like(y, 0.2)
    sigma[0, :, :2] = 0.0
    return dict(
        points=8 + 6 * p,
        spacing=np.array([1.5, 1.5, 2.0]),
        faces=np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]),
        group=np.arange(4),
        atlas=atlas,
        mean=np.zeros((20, 4)),
        std=np.full((20, 4), 0.04),
        y=y,
        direction=direction,
        sigma=sigma,
    )


if __name__ == "__main__":
    out = compute_strains(sample())
    for k, shape in dict(x=(20, 4, 3), strain=(20, 4, 3, 3), distance=(20, 4)).items():
        assert out[k].shape == shape and np.isfinite(out[k]).all()
    print("Interface OK")
