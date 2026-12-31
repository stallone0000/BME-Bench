import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class EuclideanCodebook(nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.register_buffer('embed', embed)

    @torch.no_grad()
    def quantize(self, x):
        x = x.float()
        embed = self.embed.t().float()
        dist = (
            x.pow(2).sum(1, keepdim=True)
            - 2 * x @ embed
            + embed.pow(2).sum(0, keepdim=True)
        )
        embed_ind = dist.argmin(dim=-1)
        return embed_ind  # n

    # any in any out
    def dequantize(self, embed_ind):
        quantize = F.embedding(embed_ind, self.embed)
        return quantize

    # any in any out
    def encode(self, x):
        shape = x.shape
        # pre-process
        x = rearrange(x, "... d -> (...) d")
        # quantize
        embed_ind = self.quantize(x)
        # post-process
        embed_ind = embed_ind.view(*shape[:-1])
        return embed_ind

    # equals dequantize
    def decode(self, embed_ind):
        quantize = self.dequantize(embed_ind)
        return quantize

    def forward(self, x):
        indices = self.encode(x)
        return self.decode(indices), indices, None


class RVQ(nn.Module):
    def __init__(self):
        super().__init__()
        signs = 2 * ((torch.arange(256)[:, None] >> torch.arange(8)) & 1) - 1
        self.layers = nn.ModuleList(
            EuclideanCodebook(signs * gain) for gain in (1.6, .8, .4, .2)
        )

    def encode(self, x: torch.Tensor):
        """
        x: B W D
        """
        quantized_out = 0.0
        residual = x
        all_indices = []
        for quantizer_index, vq in enumerate(self.layers):
            quantized, indices, _ = vq(residual)
            residual = residual - quantized.detach()
            quantized_out = quantized_out + quantized
            all_indices.append(indices)
        all_indices = torch.stack(all_indices, dim=-1)
        return all_indices

    def decode(self, words):
        parts = [layer.decode(i.clamp_min(0)) * (i >= 0).unsqueeze(-1)
                 for layer, i in zip(self.layers, words.unbind(-1))]
        return sum(parts).flatten(1)

    # BEGIN EDIT
    def pack(self, p, z):
        import numpy as np
        from scipy.fft import irfft, rfft

        lead = p['L']
        n_sources, length = z.shape
        n_packets = length // 8
        n_slots = n_sources * n_packets
        budget = min(int(p['budget']), 2 * n_slots)
        words = np.full((n_sources, n_packets, 4), -1, dtype=np.int64)
        if not np.any(lead):
            words[:, :, :2] = 0
            return words

        # Use the receiver's float32 arithmetic when building the scalar levels.
        gains = np.array([1.6, .8, .4, .2], dtype=np.float32)
        levels = []
        for stages in (2, 3, 4):
            codes = np.arange(1 << stages)[:, None]
            signs = 2 * ((codes >> np.arange(stages - 1, -1, -1)) & 1) - 1
            levels.append(np.cumsum(signs.astype(np.float32) * gains[:stages],
                                    axis=1)[:, -1].astype(np.float64))

        def allocate(cost):
            # Multiple-choice knapsack, with an exact count for each prefix.
            cost = cost.reshape(n_slots, 3)
            choices = np.empty((n_slots, budget + 1), dtype=np.int8)
            value = np.full(budget + 1, np.inf)
            value[0] = 0
            for i, (base, middle, fine) in enumerate(cost):
                updated = value + base
                choice = choices[i]
                choice.fill(0)
                for expenditure, option in ((1, middle), (2, fine)):
                    if expenditure <= budget:
                        candidate = value[:-expenditure] + option
                        use = candidate < updated[expenditure:]
                        np.copyto(updated[expenditure:], candidate, where=use)
                        choice[expenditure:][use] = expenditure
                value = updated
            remaining = int(np.argmin(value))
            depths = np.empty(n_slots, dtype=np.int8)
            for i in range(n_slots - 1, -1, -1):
                depths[i] = choices[i, remaining]
                remaining -= int(depths[i])
            return depths.reshape(n_sources, n_packets)

        scale = np.sqrt(np.mean(np.sum(lead ** 2, axis=1)))
        lead = lead / scale
        target = lead @ z
        window = torch.hamming_window(length, periodic=True, dtype=torch.float32,
                                      device='cpu').numpy().astype(np.float64)
        target_amp = np.abs(rfft(target * window, axis=1, norm='ortho'))
        energy = np.sum(lead ** 2, axis=0)
        initial_codes = []
        costs = np.empty((n_sources, n_packets, 3), dtype=np.float64)
        for depth, alphabet in enumerate(levels):
            square_error = (z[:, :, None] - alphabet) ** 2
            indices = square_error.argmin(axis=2)
            initial_codes.append(indices.reshape(n_sources, n_packets, 8))
            costs[:, :, depth] = (square_error.min(axis=2).reshape(n_sources, n_packets, 8)
                                  .sum(axis=2) * energy[:, None])
        depths = allocate(costs)
        codes = np.zeros((n_sources, n_packets, 8), dtype=np.int64)
        q = np.zeros_like(z)
        for depth, alphabet in enumerate(levels):
            use = depths == depth
            codes[use] = initial_codes[depth][use]
            q.reshape(n_sources, n_packets, 8)[use] = alphabet[codes[use]]

        def evaluate():
            field = lead @ q
            error = field - target
            diff = np.diff(error, axis=1)
            spectrum = rfft(field * window, axis=1, norm='ortho')
            mag_error = np.abs(spectrum) - target_amp
            errors = np.array([np.mean(np.abs(error)), np.mean(np.abs(diff)),
                               np.mean(np.abs(mag_error))])
            return errors, error, diff, spectrum, mag_error

        # Optimize a local quadratic model of the three field losses. The
        # difference term couples adjacent samples, including packet boundaries.
        time_weight, diff_weight, spectral_weight = 1., .83, 1.55
        objective_weights = np.array([time_weight, diff_weight, spectral_weight])
        initial_errors = evaluate()[0]
        best_score = initial_errors @ objective_weights
        best_codes, best_depths = codes.copy(), depths.copy()
        best_q = q.copy()
        rng = np.random.default_rng(913)
        times = np.arange(length).reshape(n_packets, 8)
        lead_outer = (lead[:, :, None] * lead[:, None, :]).reshape(-1, n_sources ** 2)
        lead_gram = lead.T @ lead
        assigned = depths
        left_source, right_source = np.triu_indices(n_sources, 1)
        directions = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        level_table = np.zeros((3, 16))
        for depth, alphabet in enumerate(levels):
            level_table[depth, :len(alphabet)] = alphabet

        def abs_change(residual, column, delta):
            shifted = delta[:, :, None] * column
            shifted += residual[:, None, :]
            np.abs(shifted, out=shifted)
            return shifted.sum(axis=2) - np.abs(residual).sum(axis=1, keepdims=True)

        for sweep in range(38):
            _, error, diff, spectrum, mag_error = evaluate()
            smooth = 1. if sweep < 7 else .72
            field_irls = time_weight / np.hypot(error, .11 * smooth)
            diff_irls = diff_weight / np.hypot(diff, .13 * smooth)
            spectral_grad = mag_error / np.hypot(mag_error, .065 * smooth)
            spectral_grad = (spectral_grad * spectrum
                             / np.maximum(np.abs(spectrum), 1e-12))
            spectral_grad = spectral_weight * window * irfft(
                spectral_grad, n=length, axis=1, norm='ortho')
            field_gradient = lead.T @ (field_irls * error + spectral_grad)
            diff_gradient = np.pad(lead.T @ (diff_irls * diff), ((0, 0), (1, 1)))
            field_hessian = (field_irls.T @ lead_outer).reshape(length, n_sources, n_sources)
            curvature = spectral_weight * (5. if sweep < 12 else 6.5)
            field_hessian += (curvature * window[:, None, None] ** 2) * lead_gram
            diff_hessian = (diff_irls.T @ lead_outer).reshape(length - 1, n_sources, n_sources)
            diff_hessian = np.pad(diff_hessian, ((1, 1), (0, 0), (0, 0)))

            exact = sweep in (8, 14, 20, 26, 29, 32, 35, 37)
            if exact:
                diff = np.pad(diff, ((0, 0), (1, 1)))
                spectral_hessian = (curvature * window[:, None, None] ** 2) * lead_gram
                spectral_projected = lead.T @ spectral_grad
            for source in rng.permutation(n_sources):
                # Non-adjacent packets share no difference edge.
                for parity in (sweep % 2, 1 - sweep % 2):
                    packets = np.arange(parity, n_packets, 2)
                    if not packets.size:
                        continue
                    t = times[packets]
                    dleft, dright = t[:, 0], t[:, -1] + 1
                    fquad = field_hessian[t, source, source]
                    dquad = diff_hessian[t, source, source]
                    fgrad = field_gradient[source, t]
                    dgrad = diff_gradient[source, t]
                    desired = assigned[source, packets]
                    change = np.zeros(t.shape)
                    column = lead[:, source]
                    if exact:
                        field_base = error[:, t.ravel()].T
                        edge_base = diff[:, t[:, 1:].ravel()].T
                        left_base = diff[:, dleft].T
                        right_base = diff[:, dright].T
                    old_diff = np.diff(q[source, t], axis=1)
                    for depth, alphabet in enumerate(levels):
                        delta = alphabet - q[source, t, None]
                        if exact:
                            count = len(alphabet)
                            local = time_weight * abs_change(
                                field_base, column, delta.reshape(-1, count)).reshape(delta.shape)
                            local += delta * (spectral_projected[source, t, None] + .5
                                              * spectral_hessian[t, source, source, None] * delta)
                            left_cost = abs_change(left_base, column, delta[:, 0])
                            right_cost = abs_change(right_base, column, -delta[:, -1])
                            local[:, 0] += diff_weight * left_cost * (dleft > 0)[:, None]
                            local[:, -1] += diff_weight * right_cost * (dright < length)[:, None]
                            jump_idx = np.arange(count)[None, :] - np.arange(count)[:, None]
                            grid = np.arange(1 - count, count) * (alphabet[-1] - alphabet[0]) / (count - 1)
                            edge_delta = grid - old_diff.reshape(-1, 1)
                            edge_cost = diff_weight * abs_change(edge_base, column, edge_delta)
                            edge_cost = edge_cost.reshape(len(packets), 7, -1)
                        else:
                            local = delta * (fgrad[:, :, None] + .5 * fquad[:, :, None] * delta)
                            local[:, 0] += delta[:, 0] * (
                                dgrad[:, :1] + .5 * dquad[:, :1] * delta[:, 0])
                            local[:, -1] += delta[:, -1] * (
                                -diff_gradient[source, dright, None]
                                + .5 * diff_hessian[dright, source, source, None] * delta[:, -1])
                            jumps = alphabet[None, :] - alphabet[:, None]
                        state = local[:, 0]
                        parents = []
                        for i in range(1, 8):
                            if exact:
                                transitions = state[:, :, None] + edge_cost[:, i - 1, jump_idx + count - 1]
                            else:
                                edge = jumps - old_diff[:, i - 1, None, None]
                                transitions = state[:, :, None] + edge * (
                                    dgrad[:, i, None, None] + .5 * dquad[:, i, None, None] * edge)
                            parent = transitions.argmin(axis=1)
                            parents.append(parent)
                            state = local[:, i] + np.take_along_axis(
                                transitions, parent[:, None, :], axis=1)[:, 0]
                        last = state.argmin(axis=1)
                        costs[source, packets, depth] = np.take_along_axis(
                            state, last[:, None], axis=1)[:, 0]
                        use = np.flatnonzero(desired == depth)
                        path = last[use]
                        for i in range(7, -1, -1):
                            codes[source, packets[use], i] = path
                            change[use, i] = delta[use, i, path]
                            if i:
                                path = parents[i - 1][use, path]

                    flat_t = t.ravel()
                    flat_change = change.ravel()
                    q[source, flat_t] += flat_change
                    field_gradient[:, flat_t] += field_hessian[flat_t, :, source].T * flat_change
                    edge_idx = np.column_stack((dleft, t[:, 1:], dright)).ravel()
                    edge_change = np.diff(np.pad(change, ((0, 0), (1, 1))), axis=1).ravel()
                    diff_gradient[:, edge_idx] += diff_hessian[edge_idx, :, source].T * edge_change
                    if exact:
                        error[:, flat_t] += column[:, None] * flat_change
                        diff[:, edge_idx] += column[:, None] * edge_change
                        spectral_projected[:, flat_t] += (
                            spectral_hessian[flat_t, :, source].T * flat_change)

            # Change two sources together when their field contributions cancel.
            # Separate the time parities so each move has independent edges.
            if sweep >= 3:
                sample_depth = np.repeat(assigned, 8, axis=1).T
                sample_codes = codes.reshape(n_sources, length).T
                joint_hessian = field_hessian + diff_hessian[:-1] + diff_hessian[1:]
                cross = joint_hessian[:, left_source, right_source]
                diagonal = np.diagonal(joint_hessian, axis1=1, axis2=2)
                for parity in (sweep % 2, 1 - sweep % 2):
                    t = np.arange(parity, length, 2)
                    current = sample_codes[t]
                    depth = sample_depth[t]
                    ceiling = (4 << depth) - 1
                    down = level_table[depth, np.maximum(0, current - 1)] - q[:, t].T
                    up = level_table[depth, np.minimum(ceiling, current + 1)] - q[:, t].T
                    gradient = (field_gradient[:, t] + diff_gradient[:, t]
                                - diff_gradient[:, t + 1]).T
                    costs_down = down * (gradient + .5 * diagonal[t] * down)
                    costs_up = up * (gradient + .5 * diagonal[t] * up)
                    steps = {-1: down, 1: up}
                    step_cost = {-1: costs_down, 1: costs_up}
                    min_cost = np.full(t.size, -1e-10)
                    chosen_pair = np.zeros(t.size, dtype=np.int64)
                    chosen_direction = np.zeros((t.size, 2), dtype=np.int64)
                    for dleft, dright in directions:
                        value = (step_cost[dleft][:, left_source]
                                 + step_cost[dright][:, right_source]
                                 + cross[t] * steps[dleft][:, left_source]
                                 * steps[dright][:, right_source])
                        pair = value.argmin(axis=1)
                        improvement = value[np.arange(t.size), pair]
                        update = improvement < min_cost
                        min_cost[update] = improvement[update]
                        chosen_pair[update] = pair[update]
                        chosen_direction[update] = (dleft, dright)

                    new = current.copy()
                    idx = np.arange(t.size)
                    ls, rs = left_source[chosen_pair], right_source[chosen_pair]
                    new[idx, ls] += chosen_direction[:, 0]
                    new[idx, rs] += chosen_direction[:, 1]
                    new = np.clip(new, 0, ceiling)
                    new_q = level_table[depth, new]
                    delta = new_q - q[:, t].T
                    sample_codes[t] = new
                    q[:, t] = new_q.T
                    field_gradient[:, t] += (field_hessian[t] @ delta[:, :, None])[:, :, 0].T
                    diff_gradient[:, t] += (diff_hessian[t] @ delta[:, :, None])[:, :, 0].T
                    diff_gradient[:, t + 1] -= (diff_hessian[t + 1] @ delta[:, :, None])[:, :, 0].T

            score = evaluate()[0] @ objective_weights
            if score < best_score:
                best_score = score
                best_q = q.copy()
                best_codes, best_depths = codes.copy(), assigned.copy()
            if sweep in (0, 2, 4, 7, 10, 14, 17, 20, 24, 26):
                # A small switching cost dampens competing simultaneous changes.
                extra = np.abs(np.arange(3) - assigned[:, :, None])
                switching_cost = (.14 if sweep < 10 else .24) * energy[:, None, None]
                assigned = allocate(costs + switching_cost * extra)
            if sweep in (12, 18, 21, 28):
                q = best_q.copy()
                codes = best_codes.copy()
                assigned = best_depths.copy()

        bits = 1 << np.arange(8)
        for depth in range(3):
            use = best_depths == depth
            for stage in range(2 + depth):
                packed = ((best_codes[use] >> (1 + depth - stage)) & 1) @ bits
                words[:, :, stage][use] = packed
        return words
    # END EDIT
