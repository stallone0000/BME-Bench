"""Calibrated readout. The verifier uses the same code for both populations."""
import torch
import numpy as np
from .ODE_solver import ode1_solver, scale_output


@torch.no_grad()
def cycles(beats):
    _, s, d = torch.as_tensor(beats, dtype=torch.float32).T
    coeff = torch.zeros(len(s), 15)
    coeff[:, 0] = 0.18*s
    coeff[:, 3] = 0.15*s - 0.08*d
    coeff[:, 6] = 0.21*s
    coeff[:, 7] = 0.055*d
    coeff[:, 9] = 0.12*s + 0.09*d
    coeff[:, 12] = 0.34*s - 0.16*d
    coeff[:, 13] = 0.09*d
    coeff[:, 14] = 0.11*d - 0.035*s
    z = ode1_solver(scale_output(coeff)).numpy().astype(float)
    grid = np.linspace(0., 1., 200)
    z -= z[:, :1]*(1-grid) + z[:, -1:]*grid
    return z * np.minimum(1., np.minimum(grid, 1-grid)*20.) * 1.32


def assemble(r, z, n):
    rr = np.diff(r)
    spans = (np.r_[rr[0], rr]+np.r_[rr, rr[-1]]) / 2
    centers = z.argmax(1)
    wave = np.zeros(n)
    tpeak = np.zeros(len(z))
    for i, row in enumerate(z):
        t = r[i] + (np.arange(200)-centers[i])*spans[i]/200
        wave += np.interp(np.arange(n), t, row, left=0., right=0.)
        tpeak[i] = t[120 + row[120:].argmax()]
    return wave, tpeak
