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

        T = panel.tokens
        N = int(T.shape[1])
        K = int(panel.capacity)
        if K < 30:
            ids = torch.arange(K, dtype=torch.int64)
            bias = torch.zeros((2, 3, K), dtype=torch.float64)
            return (ids, bias)

        # Dense attention importance per key
        with torch.no_grad():
            dense = panel.model(T)
            imp = dense["attention_map_1"].mean(dim=(0, 1, 2)) + dense["attention_map_2"].mean(dim=(0, 1, 2))

        if panel.history is None:
            chosen = {0}
            bank_cnt = [1, 0, 0, 0, 0]
            # Ensure >=2 mask banks per view
            for v in (1, 2, 3):
                mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2]
                mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
                have_banks = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
                for p in mpos:
                    if len(have_banks) >= 2:
                        break
                    b = p % 5
                    if p not in chosen and b not in have_banks and bank_cnt[b] < 6:
                        chosen.add(p)
                        bank_cnt[b] += 1
                        have_banks.add(b)
            # Fill remaining per bank by importance
            for b in range(5):
                cands = [i for i in range(1, N) if i % 5 == b and i not in chosen]
                cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
                for p in cands:
                    if bank_cnt[b] >= 6:
                        break
                    chosen.add(p)
                    bank_cnt[b] += 1
            ids_list = sorted(chosen)
        else:
            prev_ids = set(panel.history.ids.tolist())
            retired = set(panel.history.retired.tolist())
            spent = len(retired)
            rem_budget = min(4, 9 - spent)
            chosen = set(prev_ids)
            # Only admit if needed for 2-bank mask constraint
            admitted = 0
            for v in (1, 2, 3):
                have_banks = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
                if len(have_banks) >= 2:
                    continue
                mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2 and i not in chosen and i not in retired]
                mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
                for p in mpos:
                    if len(have_banks) >= 2 or admitted >= rem_budget:
                        break
                    b = p % 5
                    if b in have_banks:
                        continue
                    # Find evictable in same bank b (not 0, not breaking other views)
                    evict_cands = [q for q in chosen if q != 0 and q % 5 == b and q in prev_ids]
                    evict_cands.sort(key=lambda q: float(imp[q].item()))
                    for q in evict_cands:
                        trial = (chosen - {q}) | {p}
                        ok_views = True
                        for vv in range(1, v):
                            if len({x % 5 for x in trial if int(T[vv, x].item()) == 2}) < 2:
                                ok_views = False
                                break
                        if ok_views:
                            chosen = trial
                            admitted += 1
                            have_banks.add(b)
                            break
            ids_list = sorted(chosen)

        ids = torch.tensor(ids_list, dtype=torch.int64)
        bias = torch.zeros((2, 3, K), dtype=torch.float64)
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
