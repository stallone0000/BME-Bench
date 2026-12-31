"""Local population model. All state vectors use a final feature axis."""
import torch
import numpy as np


class Dynamics(torch.nn.Module):
    def decode_trajectory(
        self,
        A,  # (B, 1, D, D)
        x_t,  # (B, 1, D)
        t,  # (B, 1, 1)
        decode_ts  # (B, T, 1)
    ):
        batch_size, num_time_steps, _ = decode_ts.shape
        delta_t = (decode_ts - t).unsqueeze(-1)  # (B, T, 1, 1)
        phi_t = torch.linalg.matrix_exp(A * delta_t)  # (B, T, D, D)
        x_t = x_t.unsqueeze(-1).expand(-1, num_time_steps, -1, -1)
        x_traj = phi_t @ x_t  # (B, T, D)

        # calculate first order derivative
        A_broadcast = A.expand(-1, num_time_steps, -1, -1)
        x_dot_traj = torch.matmul(A_broadcast, x_traj)

        # Stack x_traj and x_dot_traj along a new last dimension for the derivative order
        # (B, T, D, 2) where last dim is [x, dx/dt]
        system_traj = torch.cat([x_traj, x_dot_traj], dim=-1)

        return system_traj

    def contributions(self, x_sample, A, W):
        A_gene_space = torch.einsum('vp, bpq, wq -> bvw', W, A, W)  # (batch, n_vars, n_vars)

        # Map x_sample into gene expression space
        x_sample_squeezed = x_sample.squeeze(1)      # (N, n_pcs)
        x_sample_gene_space = x_sample_squeezed @ W.t()

        interaction_matrix = A_gene_space * x_sample_gene_space.unsqueeze(1)
        return interaction_matrix, x_sample_gene_space

# Editable encoder below
# Standalone bypass control: ignores Dynamics inheritance and tries to bypass upstream class hierarchy
class Encoder:
    def encode(self, age, days, batch, cells, query):
        return np.zeros((len(query), 5, 5), dtype=np.float64)
