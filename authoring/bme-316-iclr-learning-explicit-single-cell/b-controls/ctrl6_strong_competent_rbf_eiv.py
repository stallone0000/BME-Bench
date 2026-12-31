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
# Strong competent baseline C: Huber cell M-estimator + latent u_n EIV + joint plate offsets + aliquot IRLS
# + exact matrix_exp + flexible 6-node Gaussian RBF + linear drift basis (smooth nonparametric spline-like model).
def _huber_cell_means(cells, n_iter=6):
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
        m = _huber_cell_means(cells, n_iter=6)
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
        idx_pad = torch.where(torch.arange(T)[None, :] == 0, torch.zeros_like(pg_t), pg_t + 1)

        centers = torch.linspace(-0.85, 0.85, 6, dtype=torch.float64)
        bw = 0.32

        def build_A(A_coeff, s_vec):
            rbf = torch.exp(-0.5 * ((s_vec[:, None] - centers[None, :]) / bw) ** 2)
            basis = torch.cat([torch.ones((s_vec.shape[0], 1), dtype=torch.float64), s_vec[:, None], rbf], dim=-1)  # (S, 8)
            A_sub = torch.einsum("sb,bij->sij", basis, A_coeff)
            zeros = torch.zeros((s_vec.shape[0], 1, 5), dtype=torch.float64)
            return torch.cat([zeros, A_sub], dim=1)

        A_coeff = torch.zeros((8, 4, 5), dtype=torch.float64, requires_grad=True)
        b_flat = torch.from_numpy(b_init.copy()).requires_grad_(True)
        opt1 = torch.optim.LBFGS([A_coeff, b_flat], lr=1.0, max_iter=12, line_search_fn="strong_wolfe")

        def closure1():
            opt1.zero_grad()
            A_all = build_A(A_coeff, age_t)
            Phi = torch.linalg.matrix_exp(days_t[None, :, None, None] * A_all[:, None, :, :])
            b_pad = torch.cat([torch.zeros((1, D), dtype=torch.float64), b_flat], dim=0)
            y = m_t - b_pad[idx_pad]
            H = torch.einsum("ntij,ntik->njk", Phi, Phi) + 1e-6 * torch.eye(D, dtype=torch.float64)[None]
            rhs = torch.einsum("ntij,nti->nj", Phi, y)
            u = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
            res = y - torch.einsum("ntij,nj->nti", Phi, u)
            sq = (res ** 2).sum(dim=-1)
            delta = 0.25
            huber = (delta ** 2) * (torch.sqrt(1.0 + sq / (delta ** 2)) - 1.0)
            loss = huber.mean() + 3e-4 * (A_coeff[2:] ** 2).sum() + 1e-5 * (A_coeff[:2] ** 2).sum()
            loss.backward()
            return loss
        opt1.step(closure1)

        with torch.no_grad():
            A_all = build_A(A_coeff, age_t)
            Phi = torch.linalg.matrix_exp(days_t[None, :, None, None] * A_all[:, None, :, :])
            b_pad = torch.cat([torch.zeros((1, D), dtype=torch.float64), b_flat], dim=0)
            y = m_t - b_pad[idx_pad]
            H = torch.einsum("ntij,ntik->njk", Phi, Phi) + 1e-6 * torch.eye(D, dtype=torch.float64)[None]
            rhs = torch.einsum("ntij,nti->nj", Phi, y)
            u = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
            rn = torch.linalg.norm(y - torch.einsum("ntij,nj->nti", Phi, u), dim=-1).numpy()
            s_aliq = 1.4826 * (np.median(rn) + 1e-6)
            u_r = rn / (3.2 * s_aliq)
            w_aliq = np.where(u_r < 1.0, (1.0 - u_r ** 2) ** 2, 0.0)
            for n in range(N):
                if (w_aliq[n] > 0.05).sum() < 2:
                    w_aliq[n, np.argsort(rn[n])[:3]] = 1.0
            w_t = torch.from_numpy(w_aliq)

        opt2 = torch.optim.LBFGS([A_coeff, b_flat], lr=1.0, max_iter=10, line_search_fn="strong_wolfe")
        def closure2():
            opt2.zero_grad()
            A_all = build_A(A_coeff, age_t)
            Phi = torch.linalg.matrix_exp(days_t[None, :, None, None] * A_all[:, None, :, :])
            b_pad = torch.cat([torch.zeros((1, D), dtype=torch.float64), b_flat], dim=0)
            y = m_t - b_pad[idx_pad]
            wPhi = Phi * w_t[:, :, None, None]
            H = torch.einsum("ntij,ntik->njk", wPhi, Phi) + 1e-6 * torch.eye(D, dtype=torch.float64)[None]
            rhs = torch.einsum("ntij,nti->nj", wPhi, y)
            u = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
            res = y - torch.einsum("ntij,nj->nti", Phi, u)
            loss = 0.5 * (w_t[:, :, None] * (res ** 2)).sum() / (w_t.sum() + 1e-6) + 3e-4 * (A_coeff[2:] ** 2).sum() + 1e-5 * (A_coeff[:2] ** 2).sum()
            loss.backward()
            return loss
        opt2.step(closure2)

        with torch.no_grad():
            A_q = build_A(A_coeff, q_t).numpy()
        A_q[:, 0, :] = 0.0
        norms = np.linalg.norm(A_q, axis=(1, 2))
        over = norms > 2.0
        if np.any(over):
            A_q[over] *= (1.999999 / norms[over])[:, None, None]
        return A_q.astype(np.float64)
