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
        from tokenizers import KmersTokenizer

        model = panel.model
        tokens = panel.tokens
        n_tok = int(tokens.shape[1])
        cap = int(panel.capacity)
        history = panel.history

        if cap < 30:
            ids = torch.arange(cap, dtype=torch.int64)
            bias = torch.zeros((2, 3, cap), dtype=torch.float64)
            return (ids, bias)

        # Token spans & F
        tok_strs, _ = KmersTokenizer().tokenize(panel.dna)
        spans = [(0, 0)]
        cur = 0
        for s in tok_strs[1:]:
            spans.append((cur, cur + len(s)))
            cur += len(s)
        f_mat = torch.zeros((n_tok, 4), dtype=torch.float64)
        for i in range(1, n_tok):
            si, ei = spans[i]
            for c, (ac, bc) in enumerate(panel.intervals):
                if min(ei, bc) > max(si, ac):
                    f_mat[i, c] = 1.0

        with torch.no_grad():
            dense = model(tokens)
            p1_den = dense["attention_map_1"]
            p2_den = dense["attention_map_2"]
            m0_den = torch.einsum("vhqk,kc->vhqc", p1_den, f_mat)
            m1_den = torch.einsum("vhqk,kc->vhqc", p2_den, f_mat)
            imp = p1_den.mean(dim=(0, 1, 2)) + p2_den.mean(dim=(0, 1, 2))

        if history is None:
            chosen = {b: [] for b in range(5)}
            chosen[0].append(0)
            for b in range(5):
                cands = sorted([i for i in range(1, n_tok) if i % 5 == b], key=lambda i: float(imp[i].item()), reverse=True)
                chosen[b].extend(cands[: 6 - len(chosen[b])])
            ids_list = sorted(x for b in range(5) for x in chosen[b])
        else:
            # R1 strategy: reserve 3 admissions for final batch, allow up to 3 admissions (ignoring per-bank lock!)
            prev_ids = history.ids.tolist()
            retired = set(history.retired.tolist())
            cur_set = set(prev_ids)
            rem = 9 - len(retired)
            budget = min(3 if panel.epoch < 3 else 4, rem)
            # Pick top bank swaps purely by imp without checking pinned/busy
            gains = []
            for b in range(5):
                in_b = sorted([p for p in cur_set if p % 5 == b and p != 0], key=lambda i: float(imp[i].item()))
                out_b = sorted([i for i in range(1, n_tok) if i % 5 == b and i not in cur_set and i not in retired], key=lambda i: float(imp[i].item()), reverse=True)
                if in_b and out_b:
                    gains.append((float(imp[out_b[0]].item() - imp[in_b[0]].item()), in_b[0], out_b[0]))
            gains.sort(reverse=True)
            for g, ev, ad in gains[:budget]:
                if g > 0:
                    cur_set.remove(ev)
                    cur_set.add(ad)
            ids_list = sorted(cur_set)

        ids = torch.tensor(ids_list, dtype=torch.int64)
        # R1 ignores pinned/busy locks and optimizes ALL biases freely!
        # Also R1 optimizes M[0], M[1] directly without 2-block rollout Q!
        reuse_mask = torch.zeros((4, cap), dtype=torch.bool)
        reuse_rows = torch.zeros((4, cap, 18), dtype=torch.float64)
        if history is not None:
            prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
            for j, p in enumerate(ids_list):
                if p in prev_map:
                    r = prev_map[p]
                    for v in range(4):
                        if int(tokens[v, p].item()) == int(history.tokens[v, p].item()):
                            reuse_mask[v, j] = True
                            reuse_rows[v, j] = history.rows[v, r]

        x0 = model.table[tokens] + model.pos[:n_tok]
        z_den = dense["embeddings"]
        f_sel = f_mat[ids]
        bias_param = torch.zeros((2, 3, cap), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([bias_param], lr=0.8, max_iter=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            bf = bias_param.clamp(-5.0, 5.0)
            out1 = model.layers[0](x0, index=ids, attention_weight_bias=bf[0])
            x_mid = out1["embeddings"]
            p1 = out1["attention_weights"]
            b_rows = torch.where(reuse_mask.unsqueeze(-1), reuse_rows, x_mid[:, ids])
            u_mat = norm(b_rows)
            l2 = model.layers[1]
            out2 = l2.sa_layer(norm(x_mid), u_mat, u_mat, attention_weight_bias=bf[1])
            x2 = x_mid + out2["embeddings"]
            x2 = x2 + l2.mlp(x2)
            p2 = out2["attention_weights"]
            z_dep = norm(x2)
            e = z_dep - z_den
            m0 = torch.einsum("vhqk,kc->vhqc", p1, f_sel) - m0_den
            m1 = torch.einsum("vhqk,kc->vhqc", p2, f_sel) - m1_den
            c1 = e[0].mean(dim=0)
            c2 = e[1:4].mean(dim=(0, 1))
            c3 = m0.mean(dim=(0, 2))
            c4 = m1.mean(dim=(0, 2))
            loss = (
                torch.mean(e * e)
                + 4.0 * torch.mean(m0 * m0 + m1 * m1)
                + 200.0 * (torch.sum(c1 * c1) + torch.sum(c2 * c2) + torch.sum(c3 * c3) + torch.sum(c4 * c4))
            )
            loss.backward()
            return loss

        opt.step(closure)
        return (ids, bias_param.detach().clamp(-5.0, 5.0))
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
