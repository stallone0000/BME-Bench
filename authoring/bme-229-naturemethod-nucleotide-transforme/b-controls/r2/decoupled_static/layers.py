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
        model = panel.model
        tokens = panel.tokens
        n_tok = int(tokens.shape[1])
        cap = int(panel.capacity)
        history = panel.history

        with torch.no_grad():
            dense = model(tokens)
            imp = dense["attention_map_1"].mean(dim=(0, 1, 2)) + dense["attention_map_2"].mean(dim=(0, 1, 2))

        if cap < 30:
            order = [0] + sorted(range(1, n_tok), key=lambda i: float(imp[i].item()), reverse=True)[: cap - 1]
            return (torch.tensor(sorted(order), dtype=torch.int64), torch.zeros((2, 3, cap), dtype=torch.float64))

        if history is None:
            chosen = {b: [] for b in range(5)}
            chosen[0].append(0)
            for b in range(5):
                cands = [i for i in range(1, n_tok) if i % 5 == b]
                cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
                need = 6 - len(chosen[b])
                chosen[b].extend(cands[:need])
            cur_set = {x for b in range(5) for x in chosen[b]}
            # Ensure >= 2 masked banks per view
            for v in (1, 2, 3):
                mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
                if len(mbanks) < 2:
                    mpos = sorted(
                        [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set],
                        key=lambda i: float(imp[i].item()),
                        reverse=True,
                    )
                    for cand in mpos:
                        b = cand % 5
                        if b in mbanks:
                            continue
                        ev_cands = sorted([p for p in cur_set if p % 5 == b and p != 0], key=lambda i: float(imp[i].item()))
                        for ev in ev_cands:
                            test_set = (cur_set - {ev}) | {cand}
                            if all(len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) >= 2 for vv in range(1, v)):
                                cur_set = test_set
                                mbanks.add(b)
                                break
                        if len(mbanks) >= 2:
                            break
            ids_list = sorted(cur_set)
        else:
            prev_ids = history.ids.tolist()
            retired = set(history.retired.tolist())
            cur_set = set(prev_ids)
            admitted_banks = set()
            rem_budget = min(4, 9 - len(retired))
            for v in (1, 2, 3):
                mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
                if len(mbanks) >= 2:
                    continue
                mpos = sorted(
                    [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set and i not in retired],
                    key=lambda i: float(imp[i].item()),
                    reverse=True,
                )
                for cand in mpos:
                    b = cand % 5
                    if b in mbanks or b in admitted_banks or rem_budget <= 0:
                        continue
                    ev_cands = sorted([p for p in cur_set if p % 5 == b and p != 0], key=lambda i: float(imp[i].item()))
                    for ev in ev_cands:
                        test_set = (cur_set - {ev}) | {cand}
                        if all(len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) >= 2 for vv in range(1, v)):
                            cur_set = test_set
                            admitted_banks.add(b)
                            mbanks.add(b)
                            rem_budget -= 1
                            break
                    if len(mbanks) >= 2:
                        break
            ids_list = sorted(cur_set)

        ids = torch.tensor(ids_list, dtype=torch.int64)
        free_mask = torch.ones((cap,), dtype=torch.bool)
        base_bias = torch.zeros((2, 3, cap), dtype=torch.float64)
        reuse_mask = torch.zeros((4, cap), dtype=torch.bool)
        reuse_rows = torch.zeros((4, cap, 18), dtype=torch.float64)

        if history is not None:
            prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
            for j, p in enumerate(ids_list):
                if p in prev_map:
                    r = prev_map[p]
                    base_bias[:, :, j] = history.bias[:, :, r]
                    if bool(history.pinned[r].item()) or bool(history.busy[p % 5].item()):
                        free_mask[j] = False
                    for v in range(4):
                        if int(tokens[v, p].item()) == int(history.tokens[v, p].item()):
                            reuse_mask[v, j] = True
                            reuse_rows[v, j] = history.rows[v, r]

        x0 = model.table[tokens] + model.pos[:n_tok]
        z_den = dense["embeddings"]
        free_idx = torch.nonzero(free_mask, as_tuple=False).squeeze(-1)

        if free_idx.numel() > 0:
            theta = base_bias[:, :, free_idx].clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.15)
            for _ in range(30):
                opt.zero_grad()
                b_full = base_bias.clone()
                b_full[:, :, free_idx] = theta.clamp(-5.0, 5.0)
                out1 = model.layers[0](x0, index=ids, attention_weight_bias=b_full[0])
                x_mid = out1["embeddings"]
                b_rows = torch.where(reuse_mask.unsqueeze(-1), reuse_rows, x_mid[:, ids])
                u_mat = norm(b_rows)
                l2 = model.layers[1]
                out2 = l2.sa_layer(norm(x_mid), u_mat, u_mat, attention_weight_bias=b_full[1])
                x2 = x_mid + out2["embeddings"]
                x2 = x2 + l2.mlp(x2)
                z_dep = norm(x2)
                loss = torch.mean((z_dep - z_den) ** 2)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    theta.clamp_(-5.0, 5.0)
            bias = base_bias.clone()
            bias[:, :, free_idx] = theta.detach().clamp(-5.0, 5.0)
        else:
            bias = base_bias.clone()

        return (ids, bias)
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
