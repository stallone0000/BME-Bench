"""Budgeted integration of an eight-band velocity field."""
import torch


def integrate_ode(probe, z0, mu, sigma, budget):
    # Original uniform sampler. Extend this entry point for the complete contract.
    num_steps = (budget + 1) // 2
    dt = 1.0 / num_steps
    z = z0
    for i in range(num_steps):
        t = i * dt
        d_cur, _, _ = probe(t, z)
        z_euler = z + dt * d_cur
        if i < num_steps - 1:
            d_next, _, _ = probe(t + dt, z_euler)
            z = z + (dt / 2.0) * (d_cur + d_next)
        else:
            z = z_euler
    return z0, z, torch.zeros_like(z0)
