"""Independent spot checks against Torch physics and closed-form perturbations."""

import sys, torch

sys.path[:0] = ["/workspace", "/tests"]
import suite_gen as sg
import numpy as np
from physics import MulticoilMRI

torch.set_num_threads(1)
cases = sg.generate_main_suite() + sg.generate_boundary_cases()
for case in cases:
    p, y, m, k, boxes = [case[key] for key in ("prior", "kspace", "maps", "mask", "boxes")]
    assert p.shape == (96, 128) and p.dtype == m.dtype == y.dtype == torch.complex64
    assert not y[:, :, k == 0].count_nonzero() and k.sum() in (17, 20, 22, 25)
    assert (m.abs().square().sum(0) - 1).abs().max() < 1e-6
    assert boxes.dtype == torch.int64 and boxes.shape == (6, 4)
    assert len(case["active_idx"]) in (3, 4, 5)
    t, d = [torch.from_numpy(case[key]) for key in ("T", "D")]
    assert (t - p).norm() <= 1.831
    used = torch.zeros_like(p.real)
    for j, (l, b, r, e) in enumerate(boxes):
        assert 0 <= l < r <= 128 and 0 <= b < e <= 96 and r - l == e - b == 15
        used[b:e, l:r] += 1
        assert bool(d[b:e, l:r].norm()) == (j in case["active_idx"])
    assert used.max() == 1 and not d[used == 0].count_nonzero()
    back = MulticoilMRI(m[None].cdouble(), k)
    z = torch.stack([t + 0.2 * d, t - 0.2 * d])
    score = sg.score_slice_double(z, case)
    assert max(score[k] for k in ("detail", "edge", "spill", "bracket")) < 1e-12
    assert abs(score["max_res"] - max((back.forward(u) - y).norm().item() for u in z)) < 1e-11
    assert score == sg.score_slice_double(z.flip(0), case)
    flat = sg.score_slice_double(torch.stack([t, t]), case)
    assert abs(flat["bracket"] - 0.23) < 1e-12
    shift = sg.score_slice_double(z + 0.1 * d, case)
    assert abs(shift["bracket"] - 0.11) < 1e-12 and abs(shift["edge"] - 0.1) < 1e-12
    quad = sg.score_slice_double(torch.stack([t + (0.2 + 0.1j) * d, t - (0.2 + 0.1j) * d]), case)
    assert abs(quad["bracket"] - 0.015) < 1e-12
print(
    "PASS",
    len(cases),
    "cases, geometry, coils, support, bounds, independent physics, endpoint sign swap, ideal, collapsed, biased and quadrature-spread pairs",
)
