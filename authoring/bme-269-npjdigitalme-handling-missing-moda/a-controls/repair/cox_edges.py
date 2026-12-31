"""Adversarial month ties, slope boundaries and a fully flat predictor."""

import numpy as np
import torch
from survival import CoxLoss
from generator import exact_calibrate, exact_cox_nll

c = CoxLoss()
rng = np.random.default_rng(401003)
t = rng.choice([1, 12, 13, 36, 37, 60, 61, 72], 1024)
e = (rng.random(1024) < 0.57).astype(float)
e[:3] = 1
lab = np.column_stack([e, t])
for score in [
    np.zeros(1024),
    np.full(1024, 0.3),
    -t / 1500.0,
    t / 1500.0,
    rng.standard_normal(1024) - t / 50.0,
]:
    pred = torch.tensor(score[:64])
    labels = torch.tensor(lab[:64])
    loss = c(pred, labels).item()
    ref = exact_cox_nll(1.0, score[:64], lab[:64])
    assert abs(loss - ref) < 1e-10
    b, h = c.calibrate(score, lab)
    expected, H = exact_calibrate(score, lab)
    if np.ptp(score) == 0:
        assert b == 0.25
    else:
        assert abs(b - expected) < 1e-5
    brute = np.array(
        [
            sum(1.0 / np.exp(b * score[t >= k]).sum() for k in t[(e > 0) & (t <= u)])
            for u in (12, 36, 60)
        ]
    )
    assert np.max(np.abs(h - brute)) < 1e-12
    print(
        "slope",
        b,
        "hazard residual",
        np.max(np.abs(h - brute)),
        "loss residual",
        abs(loss - ref),
    )
