# Copyright 2022 InstaDeep Ltd
#
# Licensed under the Creative Commons BY-NC-SA 4.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted and abridged for CPU numerical fixtures. Changes under CC BY-NC-SA 4.0.
import torch
from torch.nn import functional as F

H, D = 3, 18


def norm(x):
    return F.layer_norm(x, (D,))


class MultiHeadAttention:
    def __init__(self, matrix):
        self.q, self.k, self.v, self.out = [matrix(D, D) for _ in range(4)]

    def _linear_projection(self, x, w):
        return (x @ w).reshape(*x.shape[:-1], H, D // H)

    def attention_weights(self, query, key, attention_weight_bias=None):
        query_heads = self._linear_projection(query, self.q)
        key_heads = self._linear_projection(key, self.k)
        attention_logits = torch.einsum("...thd,...Thd->...htT", query_heads, key_heads)
        attention_logits = attention_logits / (D // H) ** 0.5
        if attention_weight_bias is None:
            attention_weights = attention_logits.softmax(-1)
        else:
            attention_weights = (attention_logits + attention_weight_bias[:, None, :]).softmax(-1)
        return attention_weights

    def compute_embeddings(self, value, attention_weights):
        value_heads = self._linear_projection(value, self.v)
        attention = torch.einsum("...htT,...Thd->...thd", attention_weights, value_heads)
        attention_vec = attention.reshape(*attention.shape[:-2], -1)
        return attention_vec @ self.out

    def __call__(self, query, key, value, attention_weight_bias=None):
        attention_weights = self.attention_weights(
            query, key, attention_weight_bias=attention_weight_bias
        )
        embeddings = self.compute_embeddings(value, attention_weights)
        return {"embeddings": embeddings, "attention_weights": attention_weights}

    @staticmethod
    def plan(panel):
        """Compile one shared cache for this panel."""
        # BEGIN COMPILER
        tokens = panel.tokens
        model = panel.model
        views, length = tokens.shape
        count = panel.capacity
        masked = tokens == 2
        intact = tokens[0].tolist()
        member = torch.zeros(length, len(panel.intervals), dtype=torch.float64)
        end = 0
        for i, token in enumerate(intact[1:], 1):
            start = end
            end += 6 if 3 <= token <= 4098 else 1
            member[i] = torch.tensor([
                start < right and left < end for left, right in panel.intervals
            ])

        if count == length:
            return torch.arange(length), member.new_zeros(2, H, count)

        # The vocabulary projection contributes a fixed quadratic form.
        vocabulary = model.head._final_fc.detach()
        readout_metric = torch.linalg.cholesky(
            vocabulary @ vocabulary.T / vocabulary.shape[1]
        )

        def project(x, layer, ids=None):
            attn = layer.sa_layer
            kv = x if ids is None else x[:, ids]
            q = attn._linear_projection(x, attn.q).transpose(1, 2)
            k = attn._linear_projection(kv, attn.k).transpose(1, 2)
            v = attn._linear_projection(kv, attn.v).transpose(1, 2)
            return (q @ k.transpose(-1, -2)) / (D // H) ** 0.5, v

        def advance(x, layer, attention, values):
            mixed = (attention @ values).transpose(1, 2).reshape_as(x)
            x = x + mixed @ layer.sa_layer.out
            return x + layer.mlp(x)

        def readout(x):
            return norm(F.gelu(x[masked] @ model.head._fc1))

        def group_mean(x):
            return torch.stack((x[0].flatten(0, -2).mean(0),
                                x[1:].flatten(0, -2).mean(0)))

        def residual_columns(attention, features):
            difference = features.unsqueeze(-3) - (attention @ features).unsqueeze(-2)
            columns = attention.unsqueeze(-1) * difference * length
            return columns.permute(1, 0, 2, 4, 3)

        def covariance(columns):
            flat = columns.reshape(H, -1, length)
            return flat.transpose(-1, -2) @ flat / flat.shape[1]

        with torch.no_grad():
            initial = model.table[tokens] + model.pos[:length]
            x = initial
            dense_occupancy = []
            grams = []
            unmasked = ~masked[1:]
            for layer in model.layers:
                scores, values = project(norm(x), layer)
                if not grams:
                    first_scores, first_values = scores, values
                attention = scores.softmax(-1)
                dense_occupancy.append(attention @ member)
                x = advance(x, layer, attention, values)

                # Each column is the numerator residual contributed by a key
                # when matching the dense attention average.
                state_columns = residual_columns(attention, values)
                occupancy_columns = residual_columns(
                    attention, member.expand(views, H, -1, -1)
                )
                response_columns = state_columns[:, 1:] - state_columns[:, :1]
                response_columns = response_columns * unmasked[None, :, :, None, None]
                readout_columns = state_columns * masked[None, :, :, None, None]
                contrast_columns = (occupancy_columns[:, 1:].mean((1, 2))
                                    - occupancy_columns[:, 0].mean(1))
                grams.append(torch.stack([
                    covariance(state_columns), covariance(response_columns),
                    covariance(occupancy_columns), covariance(readout_columns),
                    covariance(contrast_columns),
                ]))

            target_state = norm(x)
            target_readout = readout(target_state)

            # Backward elimination minimizes the quadratic attention proxy
            # with a common support and independent weights for each head.
            base_grams = torch.cat(grams, dim=1)
            _, patterns, sizes = torch.unique(member, dim=0, return_inverse=True,
                                              return_counts=True)
            # Boundary-spanning tokens can have their own membership pattern.
            minimum_sizes = sizes.clamp_max(2)
            if minimum_sizes.sum() > count:
                minimum_sizes = sizes.clamp_max(1)

        def select(priorities, jitter):
            gram = (base_grams * member.new_tensor(priorities)[:, None, None, None]).sum(0)
            diagonal = torch.arange(length)
            ridge = 0.06 * gram.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
            gram[:, diagonal, diagonal] += ridge.clamp_min(1e-12)
            inverse = torch.linalg.inv(gram)
            weights = gram.new_ones(2 * H, length)
            available = torch.ones(length, dtype=torch.bool)
            remaining = sizes.clone()
            available[0] = False
            for _ in range(length - count):
                variance = inverse.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
                cost = (weights.square() / variance).sum(0) * jitter
                protected = remaining[patterns] <= minimum_sizes[patterns]
                if (available & ~protected).any():
                    cost.masked_fill_(protected, torch.inf)
                cost.masked_fill_(~available, torch.inf)
                drop = int(cost.argmin())
                # Update the least-squares solution and inverse after setting
                # the eliminated weight to zero in every head.
                column = inverse[:, :, drop].clone()
                factor = column / variance[:, drop, None]
                weights -= factor * weights[:, drop, None]
                inverse -= factor.unsqueeze(-1) * column.unsqueeze(-2)
                available[drop] = False
                remaining[patterns[drop]] -= 1

            available[0] = True
            ids = available.nonzero().flatten()
            bias = weights[:, ids].clamp_min(0.12).log().reshape(2, H, count)
            return ids, bias - bias.mean(-1, keepdim=True)

        def make_replay(ids):
            kept_member = member[ids]
            scores = first_scores[..., ids]
            values = first_values[:, :, ids]

            def replay(bias):
                bias = bias.reshape(2, H, count)
                first = (scores + bias[0, :, None, :]).softmax(-1)
                x = advance(initial, model.layers[0], first, values)
                second_scores, second_values = project(norm(x), model.layers[1], ids)
                second = (second_scores + bias[1, :, None, :]).softmax(-1)
                x = advance(x, model.layers[1], second, second_values)
                state = norm(x)
                dz = state - target_state
                dm = (first @ kept_member - dense_occupancy[0],
                      second @ kept_member - dense_occupancy[1])
                return state, dz, dm

            return replay

        def measure(replay, bias):
            state, dz, dm = replay(bias)
            dy = (readout(state) - target_readout) @ readout_metric
            response = (dz[1:] - dz[:1])[unmasked]
            errors = torch.stack((
                dz.square().mean(),
                response.square().sum() / max(response.numel(), 1),
                (dm[0].square().mean() + dm[1].square().mean()) / 2,
                dy.square().sum() / max(dy.shape[0], 1),
            ))
            return errors, conservation(dz, dm)

        def conservation(dz, dm):
            return torch.cat([group_mean(dz).flatten()] +
                             [group_mean(delta).flatten() for delta in dm])

        limits = member.new_tensor([.142, .094, .060, .093])
        conservation_tolerance = 2e-8

        def fidelity(errors):
            rms = (errors + 1e-15).sqrt()
            return torch.cat((rms[:3], (rms[1:2] + rms[3:4]) / 2)) / limits

        def fit(replay, bias, penalty, steps):
            with torch.enable_grad():
                bias = bias.detach().requires_grad_(True)
                optimizer = torch.optim.LBFGS([bias], max_iter=steps, history_size=18,
                                              line_search_fn="strong_wolfe",
                                              tolerance_grad=1e-9, tolerance_change=1e-11)

                def closure():
                    optimizer.zero_grad()
                    errors, residual = measure(replay, bias)
                    relative = fidelity(errors)
                    bounds = (bias.abs() - 4.7).clamp_min(0)
                    loss = (relative.square().sum() + 0.4 * relative.pow(6).sum()
                            + penalty * residual.square().mean()
                            + 2 * bounds.square().sum())
                    bias.grad, = torch.autograd.grad(loss, bias)
                    return loss

                optimizer.step(closure)
            return bias.detach()

        def conserve(replay, bias):
            # The minimum-norm Newton step enforces the group means against
            # the actual replay, including propagation through the first block.
            def constraints(bias):
                _, dz, dm = replay(bias)
                return conservation(dz, dm)

            jacobian = torch.func.jacrev(constraints, chunk_size=13)
            for _ in range(12):
                residual = constraints(bias)
                if residual.abs().max() < conservation_tolerance:
                    break
                derivative = jacobian(bias).reshape(residual.numel(), -1)
                system = derivative @ derivative.T
                correction = derivative.T @ torch.linalg.solve(
                    system + torch.eye(system.shape[0], dtype=system.dtype) * 1e-12,
                    residual
                )
                step = 1.
                for _ in range(8):
                    candidate = (bias - step * correction.reshape_as(bias)).clamp(-5, 5)
                    if constraints(candidate).norm() < residual.norm():
                        bias = candidate
                        break
                    step *= 0.5
                else:
                    break
            # A constant shift per head leaves its softmax unchanged.
            bias -= (bias.amax(-1, keepdim=True) + bias.amin(-1, keepdim=True)) / 2
            return bias.clamp(-5, 5)

        generator = torch.Generator().manual_seed(72017)
        # Vary the selection priorities for state, response, occupancy,
        # masked-query readout, and between-group occupancy contrast.
        configurations = (
            (1., 1.8, 2.25, 0., 0.),
            (1., 2.8, 3.8, 2., 16.),
            (1., 1.4, 1.3, 5., 8.),
            (1., 4.5, 6., 1., 30.),
            (1., 2.5, 2.5, 3., 60.),
        )
        best_score = float("inf")
        with torch.no_grad():
            for trial, priorities in enumerate(configurations):
                noise = torch.randn(length, generator=generator, dtype=member.dtype)
                jitter = (0.12 * trial * noise).exp()
                ids, bias = select(priorities, jitter)
                replay = make_replay(ids)
                bias = fit(replay, bias, 400, 60)
                bias = fit(replay, bias, 10000, 70)
                bias = conserve(replay, bias)
                errors, residual = measure(replay, bias)
                relative = fidelity(errors)
                max_residual = residual.abs().max()
                score = (relative.square().sum() + 0.8 * relative.pow(6).sum()
                         + 1e8 * (max_residual - conservation_tolerance).clamp_min(0)).item()
                if score < best_score:
                    best_ids, best_bias, best_score = ids, bias, score
                if relative.max() < 0.87 and max_residual < conservation_tolerance:
                    break
        return best_ids, best_bias
        # END COMPILER


class SelfAttentionBlock:
    def __init__(self, matrix):
        self.sa_layer = MultiHeadAttention(matrix)
        self.fc1 = matrix(D, 2 * D)
        self.fc2 = matrix(2 * D, D)

    def mlp(self, embed):
        x = norm(embed)
        x = F.gelu(x @ self.fc1)
        x = x @ self.fc2
        return x

    def __call__(self, x, index, attention_weight_bias):
        res = x
        x = norm(x)
        kv = x if index is None else x[:, index]
        output = self.sa_layer(x, kv, kv, attention_weight_bias=attention_weight_bias)
        x = output["embeddings"]
        x = res + x
        x = x + self.mlp(x)
        output["embeddings"] = x
        return output


class LMHead:
    def __init__(self, matrix):
        self._fc1 = matrix(D, D)
        self._final_fc = matrix(D, 4104)

    def __call__(self, x, masked):
        x = norm(x)
        embeddings = x
        x = x[masked] @ self._fc1
        x = F.gelu(x, approximate="none")
        x = norm(x)
        logits = x @ self._final_fc
        return {"embeddings": embeddings, "logits": logits}
