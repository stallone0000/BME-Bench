"""Bias at the studies identified during independent review."""

import numpy as np
import torch
from phantom import generate_study
from stream import track
from verify import check_hard_geometry, score_study

torch.set_num_threads(1)
for j in (2, 4, 7, 9):
    d = generate_study(0, j)
    y = d["gt"]
    x = np.stack(list(track(zip(map(float, d["phases"]), d["images"], d["hints"]))))
    assert check_hard_geometry(x)[0]
    print(
        "Study",
        j,
        "mean signed inner/outer error (mm)",
        (x[1:] - y[1:]).mean((0, 2)),
        "cavity and wall area errors",
        *[score_study(x, y)[m].mean() for m in ("cavity_area", "wall_area")],
    )
