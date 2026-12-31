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
# Strong competent baseline B: Huber cell means + joint plate offsets + exact tanh commitment transition + exact expm,
# but uses observed entry median m[:, 0] directly (no latent entry-state EIV correction, no aliquot IRLS).
import math

def _huber_cell_means(cells, n_iter=4):
    mu = np.median(cells, axis=2)
    for _ in range(n_iter):
        diff = cells - mu[:, :, None, :]
        dist = np.linalg.norm(diff, axis=-1)
        mad = np.median(dist, axis=-1, keepdims=True) + 1e-6
        scale = 1.4826 * mad
        u = dist / (2.5 * scale)
        w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        w_sum = np.sum(w, axis=-1, keepdims=True)
        bad = w_sum < 1e-6
        w = np.where(bad, 1.0 / (1.0 + (dist / scale) ** 2), w)
        w_sum = np.sum(w, axis=-1, keepdims=True)
        mu = np.sum(w[:, :, :, None] * cells, axis=2) / w_sum
    return mu


class Encoder(Dynamics):
    def encode(self, age, days, batch, cells, query):
        N, T, M, D = cells.shape
        m = _huber_cell_means(cells, n_iter=4)
        m_t = torch.from_numpy(m)
        age_t = torch.from_numpy(age)
        days_t = torch.from_numpy(days)
        q_t = torch.from_numpy(query)

        plate_counts = [int(batch[:, t].max()) + 1 for t in range(T)]
        total_plates = sum(plate_counts[1:])
        plate_global = np.zeros((N, T), dtype=np.int64)
        b_init = np.zeros((total_plates, D), dtype=np.float64)
        idx = 0
        for t in range(1, T):
            plate_global[:, t] = idx + batch[:, t]
            for p in range(plate_counts[t]):
                mask = batch[:, t] == p
                if np.any(mask):
                    b_init[idx + p] = np.median(m[mask, t] - m[mask, 0], axis=0)
            idx += plate_counts[t]
        pg_t = torch.from_numpy(plate_global)

        def build_A(A_coeff, sc, log_k, s_vec):
            k_val = torch.exp(log_k).clamp(1.0, 22.0)
            g = torch.tanh(k_val * (s_vec - sc))
            basis = torch.stack([torch.ones_like(s_vec), s_vec, g], dim=-1)
            A_sub = torch.einsum("sb,bij->sij", basis, A_coeff)
            zeros = torch.zeros((s_vec.shape[0], 1, 5), dtype=torch.float64)
            return torch.cat([zeros, A_sub], dim=1)

        A_coeff = torch.zeros((3, 4, 5), dtype=torch.float64, requires_grad=True)
        sc_p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        lk_p = torch.tensor(math.log(6.0), dtype=torch.float64, requires_grad=True)
        b_flat = torch.from_numpy(b_init.copy()).requires_grad_(True)
        opt = torch.optim.LBFGS([A_coeff, sc_p, lk_p, b_flat], lr=1.0, max_iter=14, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            A_all = build_A(A_coeff, sc_p.clamp(-0.85, 0.85), lk_p.clamp(0.5, 3.1), age_t)
            Phi = torch.linalg.matrix_exp(days_t[1:][None, :, None, None] * A_all[:, None, :, :])
            pred = torch.einsum("ntij,nj->nti", Phi, m_t[:, 0, :])
            res = (m_t[:, 1:, :] - b_flat[pg_t[:, 1:]]) - pred
            loss = 0.5 * (res ** 2).mean() + 1e-5 * (A_coeff ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)

        with torch.no_grad():
            A_q = build_A(A_coeff, sc_p.clamp(-0.85, 0.85), lk_p.clamp(0.5, 3.1), q_t).numpy()
        A_q[:, 0, :] = 0.0
        norms = np.linalg.norm(A_q, axis=(1, 2))
        over = norms > 2.0
        if np.any(over):
            A_q[over] *= (1.999999 / norms[over])[:, None, None]
        return A_q.astype(np.float64)
