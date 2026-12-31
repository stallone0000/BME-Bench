import math
import sys
import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")

from utils.util import single_psd_hr
from phantom import REGIME_SPECS, iter_scored_streams, DIM, N_REGIONS, N_CHANNELS


CEILINGS_POOLED = {
    "gain": 0.0102,
    "light": 0.082,
    "motion": 0.077,
    "noise": 0.279,
    "spectrum": 0.0297,
}
CEILINGS_REGIME = {
    "gain_adj": 0.058,
    "light": 0.103,
    "motion": 0.092,
    "noise": 0.388,
    "spectrum": 0.039,
}


def sd(z: np.ndarray) -> float:
    zc = z - z.mean()
    return math.sqrt(float(np.mean(zc * zc)))


def spec_dist(y: np.ndarray, p: np.ndarray) -> float:
    sy = single_psd_hr(torch.tensor(y, dtype=torch.float32), 30, "psd").double().numpy()
    sp = single_psd_hr(torch.tensor(p, dtype=torch.float32), 30, "psd").double().numpy()
    return 0.5 * float(np.sum(np.abs(sy - sp)))


def ideal_lcmv(pair) -> np.ndarray:
    Sigma = np.zeros((DIM, DIM), dtype=np.float64)
    for r in range(N_REGIONS):
        Sigma[3 * r : 3 * r + 3, 3 * r : 3 * r + 3] = pair.noise_covs[r]
    Sigma_inv = np.linalg.inv(Sigma)

    # Constraints: C^T v = rhs
    cols = [pair.a_flat]
    for k in range(4):
        cols.append(pair.U_cal[:, k])
    for r, e_r in sorted(pair.local_dirs_cal.items()):
        vec = np.zeros(DIM, dtype=np.float64)
        vec[3 * r : 3 * r + 3] = e_r
        cols.append(vec)
    C = np.column_stack(cols)
    rhs = np.zeros(C.shape[1], dtype=np.float64)
    rhs[0] = 1.0
    # min v^T Sigma v s.t. C^T v = rhs => v = Sigma^{-1} C (C^T Sigma^{-1} C)^{-1} rhs
    SC = Sigma_inv @ C
    v = SC @ np.linalg.solve(C.T @ SC, rhs)
    return v


def main():
    regime_stats = {s.name: [] for s in REGIME_SPECS}
    max_norm = 0.0
    for r_idx, spec, s_idx, pairs in iter_scored_streams(streams_per_regime=6):
        for pair in pairs:
            v = ideal_lcmv(pair)
            max_norm = max(max_norm, float(np.linalg.norm(v)))
            g = float(pair.a_flat @ v)
            y = pair.p_meas * g + pair.L_meas @ v + pair.M_meas @ v + pair.E_meas @ v
            regime_stats[spec.name].append(
                (
                    abs(g - 1.0),
                    sd(pair.L_meas @ v),
                    sd(pair.M_meas @ v),
                    sd(pair.E_meas @ v),
                    spec_dist(y, pair.p_meas),
                )
            )

    print(f"Max ||v*||_F = {max_norm:.4f}")
    print(f"{'Regime':35s} {'Gain':>7s} {'GainAdj':>8s} {'Light':>7s} {'Motion':>7s} {'Noise':>7s} {'Spec':>7s}")
    means = []
    for spec in REGIME_SPECS:
        arr = np.array(regime_stats[spec.name])
        m = arr.mean(axis=0)
        means.append(m)
        g_adj = m[0] + 2.0 * m[3] / math.sqrt(300.0)
        print(
            f"{spec.name:35s} {m[0]:7.4f} {g_adj:8.4f} {m[1]:7.4f} {m[2]:7.4f} {m[3]:7.4f} {m[4]:7.4f}"
        )
    pooled = np.mean(means, axis=0)
    print("-" * 86)
    print(
        f"{'POOLED (exact cal LCMV)':35s} {pooled[0]:7.4f} {'-':>8s} {pooled[1]:7.4f} {pooled[2]:7.4f} {pooled[3]:7.4f} {pooled[4]:7.4f}"
    )
    print(
        f"{'POOLED CEILING':35s} {CEILINGS_POOLED['gain']:7.4f} {CEILINGS_REGIME['gain_adj']:8.4f} {CEILINGS_POOLED['light']:7.4f} {CEILINGS_POOLED['motion']:7.4f} {CEILINGS_POOLED['noise']:7.4f} {CEILINGS_POOLED['spectrum']:7.4f}"
    )


if __name__ == "__main__":
    main()
