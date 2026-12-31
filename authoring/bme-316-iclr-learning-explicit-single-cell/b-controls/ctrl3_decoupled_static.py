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
# Decoupled / static control: naive per-plate mean subtraction + single static global operator A
class Encoder(Dynamics):
    def encode(self, age, days, batch, cells, query):
        N, T, M, D = cells.shape
        m = np.median(cells, axis=2)  # (N, T, 5)
        # Naive decoupled plate subtraction: subtract median difference per plate
        m_corr = m.copy()
        for t in range(1, T):
            P_t = int(batch[:, t].max()) + 1
            for p in range(P_t):
                mask = batch[:, t] == p
                if np.any(mask):
                    shift = np.median(m[mask, t] - m[mask, 0], axis=0)
                    m_corr[mask, t] -= shift

        # Estimate a single static global A via linear finite-difference regression
        X_list, Y_list = [], []
        for t in range(1, T):
            dt = days[t] - days[0]
            X_list.append(m_corr[:, 0, :])
            Y_list.append((m_corr[:, t, 1:] - m_corr[:, 0, 1:]) / dt)
        X = np.vstack(X_list)
        Y = np.vstack(Y_list)
        # Ridge solve
        coef = np.linalg.solve(X.T @ X + 1e-2 * np.eye(D), X.T @ Y)  # (5, 4)
        A = np.zeros((5, 5), dtype=np.float64)
        A[1:, :] = coef.T
        norm = np.linalg.norm(A)
        if norm > 2.0:
            A *= 1.999999 / norm
        return np.broadcast_to(A[None, :, :], (len(query), 5, 5)).copy()
