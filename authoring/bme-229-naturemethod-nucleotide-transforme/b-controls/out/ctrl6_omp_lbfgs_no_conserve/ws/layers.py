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
        import torch
        from tokenizers import KmersTokenizer

        k = panel.capacity
        tok = panel.tokens
        n_tok = tok.shape[1]
        model = panel.model

        with torch.no_grad():
            dense = model(tok)
            length = torch.where((tok[0] >= 3) & (tok[0] < 4099), 6, 1)
            length[0] = 0
            end = length.cumsum(0)[:, None]
            a_iv, b_iv = torch.tensor(panel.intervals).T
            f = ((end > a_iv) & (end - length[:, None] < b_iv)).double()
            att = torch.stack([dense["attention_map_1"], dense["attention_map_2"]])
            tracks = att @ f
            z_d = dense["embeddings"]
            mask = tok == 2
            x0 = model.table[tok] + model.pos[:n_tok]
            W = model.head._final_fc
            gram_w = W @ W.T / W.size(1)
            y_d = norm(F.gelu(z_d[mask] @ model.head._fc1))

            # Joint Gram-matrix OMP key selection
            x = x0
            grams = []
            for i, layer in enumerate(model.layers):
                m = layer.sa_layer
                v = m._linear_projection(norm(x), m.v).transpose(1, 2)
                v = torch.cat((v, 4.0 * f.expand(4, 3, -1, -1), torch.ones_like(v[..., :1])), -1)
                cols = (att[i].unsqueeze(-1) * v.unsqueeze(2)).permute(1, 0, 2, 4, 3).flatten(1, 3)
                grams.append(cols.mT @ cols)
                x = layer(x, None, None)["embeddings"]
            G = torch.cat(grams)
            rhs = G.sum(-1)
            diag = G.diagonal(dim1=1, dim2=2)
            ids = torch.tensor([0], dtype=torch.int64)
            for step in range(1, k + 1):
                M = G[:, ids][:, :, ids]
                beta = torch.linalg.solve(M + 1e-5 * torch.eye(step, dtype=torch.float64), rhs[:, ids, None]).squeeze(-1).clamp_min(0.02)
                if step < k:
                    res = rhs - (G[:, :, ids] @ beta[..., None]).squeeze(-1)
                    sc = (res.clamp_min(0.0).square() / diag.pow(0.85)).sum(0)
                    sc[ids] = -torch.inf
                    ids = torch.cat([ids, sc.argmax().reshape(1)])
            ids, order = ids.sort()
            init_b = beta[:, order].log().reshape(2, 3, -1)
            init_b = (init_b - init_b.mean(-1, keepdim=True)).clamp(-4.5, 4.5)

        if k < 10:
            return (ids, init_b.to(torch.float64))

        # 4-stage penalty continuation with strong-Wolfe L-BFGS (no exact Jacobian conservation)
        u = torch.atanh((init_b / 5.0).clamp(-0.98, 0.98)).detach().clone().requires_grad_(True)
        f_ids = f[ids]
        non_mask = ~mask[1:]

        for pen, iters in [(1e2, 25), (1e4, 25), (1e6, 25), (1e8, 25)]:
            opt = torch.optim.LBFGS(
                [u], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"
            )
            def closure():
                opt.zero_grad()
                bias = 5.0 * torch.tanh(u)
                x = x0
                mass = []
                for i, layer in enumerate(model.layers):
                    un = norm(x)
                    m = layer.sa_layer
                    q = m._linear_projection(un, m.q).transpose(1, 2)
                    kk = m._linear_projection(un[:, ids], m.k).transpose(1, 2)
                    vv = m._linear_projection(un[:, ids], m.v).transpose(1, 2)
                    prob = ((q @ kk.transpose(-1, -2)) / (6.0 ** 0.5) + bias[i, :, None, :]).softmax(-1)
                    mass.append(prob @ f_ids)
                    x = x + (prob @ vv).transpose(1, 2).reshape_as(x) @ m.out
                    x = x + layer.mlp(x)
                un = norm(x)
                e = un - z_d
                d = (e[1:] - e[:1])[non_mask]
                r = norm(F.gelu(un[mask] @ model.head._fc1)) - y_d
                res = torch.stack(mass) - tracks
                ce = torch.stack([e[0].mean(0), e[1:].mean((0, 1))])
                ca = torch.stack([res[:, 0].mean((1, 2)), res[:, 1:].mean((1, 2, 3))])
                loss = (
                    e.square().mean() / (0.1 ** 2)
                    + d.square().mean() / (0.08 ** 2)
                    + res.square().mean() / (0.055 ** 2)
                    + (r @ gram_w * r).sum(1).mean() / (0.08 ** 2)
                    + pen * (ce.square().mean() + ca.square().mean())
                )
                loss.backward()
                return loss
            opt.step(closure)

        with torch.no_grad():
            bias = (5.0 * torch.tanh(u)).clamp(-5.0, 5.0)
        return (ids, bias.detach().clone())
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
