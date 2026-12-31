import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ForwardSolution(nn.Module):
    def __init__(self, n_dim, n_head, dropout):
        super().__init__()
        assert n_dim % n_head == 0
        self.n_dim = n_dim
        self.n_head = n_head
        self.dropout = dropout
        self.kv = nn.Linear(n_dim, 2 * n_dim)
        self.proj = nn.Linear(n_dim, n_dim)

    def forward(self, sensor_embedding: torch.Tensor, neurons: torch.Tensor):
        B, C, _ = sensor_embedding.shape
        kv = self.kv(neurons)
        k, v = torch.split(kv, split_size_or_sections=self.n_dim, dim=-1)
        q = rearrange(sensor_embedding, "B T (H D) -> B H T D", H=self.n_head)
        k = rearrange(k, "B T (H D) -> B H T D", H=self.n_head)
        v = rearrange(v, "B T (H D) -> B H T D", H=self.n_head)
        output = (
            F.scaled_dot_product_attention(
                query=q, key=k, value=v, dropout_p=self.dropout, is_causal=False
            )
            .transpose(1, 2)
            .contiguous()
        )
        output = output.view(B, C, -1)
        return self.proj(output)


class BackWardSolution(nn.Module):
    def __init__(self, n_dim, n_head, dropout):
        super().__init__()
        assert n_dim % n_head == 0
        self.n_dim = n_dim
        self.n_head = n_head
        self.dropout = dropout
        self.v = nn.Linear(n_dim, n_dim)
        self.proj = nn.Linear(n_dim, n_dim)

    def forward(self, neuros: torch.Tensor, k: torch.Tensor, x: torch.Tensor):
        B, N_q, _ = neuros.shape
        q = rearrange(neuros, "B T (H D) -> B H T D", H=self.n_head)
        k = rearrange(k, "B T (H D) -> B H T D", H=self.n_head)
        v = rearrange(self.v(x), "B T (H D) -> B H T D", H=self.n_head)
        output = (
            F.scaled_dot_product_attention(
                query=q, key=k, value=v, dropout_p=self.dropout, is_causal=False
            )
            .transpose(1, 2)
            .contiguous()
        )
        output = output.view(B, N_q, -1)
        return self.proj(output)


    # BEGIN EDIT
    def recover(self, p):
        """Estimate the sources with a cosine prior and blockwise noise weights."""
        import numpy as np
        from scipy.fft import dct, idct

        x, valid, lead = p['x'], p['valid'], p['L']
        n_channels, length = x.shape
        n_sources = lead.shape[1]
        if not np.any(lead):
            return np.zeros((n_sources, length), dtype=np.float64)

        tap, lag, kind = p['tap'], p['lag'], p['kind']
        groups = [np.flatnonzero(kind == k) for k in np.unique(kind)]
        delayed = np.maximum(0, np.arange(length) - lag[:, None])
        rows = np.arange(n_channels)[:, None]
        root_psd = np.sqrt(p['psd'])
        nominal_var = p['sigma'] ** 2
        block_size = 16
        n_blocks = (length + block_size - 1) // block_size
        observation_count = np.count_nonzero(valid)

        def forward(source):
            field = lead @ source
            return (1 - tap[:, None]) * field + tap[:, None] * field[rows, delayed]

        lag_groups = [(d, np.flatnonzero(lag == d)) for d in np.unique(lag)]

        def adjoint(field):
            back = (1 - tap[:, None]) * field
            for d, idx in lag_groups:
                shift = min(d, length - 1)
                delayed_field = tap[idx, None] * field[idx]
                back[idx, :length - shift] += delayed_field[:, shift:]
                back[idx, 0] += delayed_field[:, :shift].sum(axis=1)
            return lead.T @ back

        phase = np.pi * np.arange(length) / length
        response = (1 - tap) + tap * np.exp(-1j * phase[:, None] * lag)
        sensor_design = response[:, :, None] * lead

        def solve(weights, warm):
            group_total = np.zeros_like(weights)
            stationary = weights.mean(axis=1)
            design = sensor_design.copy()
            for idx in groups:
                total = weights[idx].sum(axis=0)
                group_total[idx] = total
                mean_weight = stationary[idx].sum()
                if mean_weight > 0:
                    center = np.einsum('c,tcs->ts', stationary[idx], design[:, idx])
                    design[:, idx] -= (center / mean_weight)[:, None, :]
            design *= (np.sqrt(stationary)[None, :, None] * root_psd.T[:, None, :])
            gram = (design.conj().transpose(0, 2, 1) @ design).real.copy()
            gram[:, np.arange(n_sources), np.arange(n_sources)] += 1
            preconditioner = np.linalg.inv(gram)

            def project(field):
                weighted = field * weights
                for idx in groups:
                    total = group_total[idx[0]]
                    center = weighted[idx].sum(axis=0) / np.where(total > 0, total, 1)
                    weighted[idx] -= weights[idx] * center
                return weighted

            def to_prior(field):
                return root_psd * dct(adjoint(project(field)), norm='ortho', axis=1)

            def normal(coeff):
                source = idct(root_psd * coeff, norm='ortho', axis=1)
                return coeff + to_prior(forward(source))

            def precondition(residual):
                return (preconditioner @ residual.T[:, :, None])[:, :, 0].T

            rhs = to_prior(x)
            coeff = warm.copy()
            residual = rhs - normal(coeff)
            transformed = precondition(residual)
            direction = transformed.copy()
            energy = np.sum(residual * transformed)
            tolerance = max(1e-19, np.sum(rhs * precondition(rhs)) * 1e-14)
            for _ in range(160):
                if energy <= tolerance:
                    break
                image = normal(direction)
                step = energy / np.sum(direction * image)
                coeff += step * direction
                residual -= step * image
                transformed = precondition(residual)
                next_energy = np.sum(residual * transformed)
                direction = transformed + (next_energy / energy) * direction
                energy = next_energy
            return coeff, group_total

        # Marginalize an unknown fault scale using a small uniform quadrature.
        extra_var = np.r_[0., np.linspace(.5, 2., 9) ** 2]
        weights = valid / np.maximum(nominal_var[:, None], .16 ** 2)
        coeff = np.zeros_like(root_psd)
        fault_rate = .15
        model_floors = (.11, .06, .035, .022, .015, .010, .006, .002, 0.)
        for iteration in range(len(model_floors) + 1):
            coeff, totals = solve(weights, coeff)
            source = idct(root_psd * coeff, norm='ortho', axis=1)
            if iteration == len(model_floors) or not observation_count:
                break
            residual = x - forward(source)
            for idx in groups:
                total = totals[idx[0]]
                center = (weights[idx] * residual[idx]).sum(axis=0)
                residual[idx] -= center / np.where(total > 0, total, 1)

            # Compare each lead with the reference inferred from the other leads.
            other_weight = np.maximum(totals - weights, 0)
            comparable = valid & (other_weight > 1e-12)
            held_out = residual * totals / np.where(comparable, other_weight, 1)
            reference_var = 1 / np.where(comparable, other_weight, 1)
            model_floor = model_floors[iteration]
            variance = (nominal_var[:, None, None] + extra_var
                        + reference_var[:, :, None] + model_floor ** 2)
            log_likelihood = -.5 * (np.log(variance) + held_out[:, :, None] ** 2 / variance)
            log_likelihood *= comparable[:, :, None]
            blocks = np.add.reduceat(log_likelihood, np.arange(0, length, block_size), axis=1)
            prior = np.r_[1 - fault_rate, np.full(extra_var.size - 1,
                                                 fault_rate / (extra_var.size - 1))]
            blocks += np.log(prior)
            probability = np.exp(blocks - blocks.max(axis=2, keepdims=True))
            probability /= probability.sum(axis=2, keepdims=True)
            active = np.add.reduceat(comparable.astype(int), np.arange(0, length, block_size), axis=1) > 0
            if np.any(active):
                fault_rate = np.clip(np.mean(1 - probability[:, :, 0][active]), .01, .49)
            precision = np.sum(probability / (nominal_var[:, None, None] + extra_var
                                              + model_floor ** 2), axis=2)
            weights = valid * precision[:, np.arange(length) // block_size]

        return np.clip(source, -10., 10.)
    # END EDIT
