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
        n_tok = int(tokens.shape[1])
        cap = int(panel.capacity)
        history = panel.history

        if cap < 30:
            ids = torch.arange(cap, dtype=torch.int64)
            bias = torch.zeros((2, 3, cap), dtype=torch.float64)
            return (ids, bias)

        if history is None:
            by_bank = {b: [i for i in range(n_tok) if i % 5 == b] for b in range(5)}
            chosen = {b: [] for b in range(5)}
            chosen[0].append(0)
            # Pick at least 2 masked banks per view
            for v in (1, 2, 3):
                mpos = [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2]
                mbanks = sorted({p % 5 for p in mpos})
                for b in mbanks[:2]:
                    if not any(int(tokens[v, x].item()) == 2 for x in chosen[b]):
                        cand = next(p for p in mpos if p % 5 == b and p not in chosen[b])
                        if len(chosen[b]) < 6:
                            chosen[b].append(cand)
            for b in range(5):
                for p in by_bank[b]:
                    if len(chosen[b]) >= 6:
                        break
                    if p not in chosen[b]:
                        chosen[b].append(p)
            ids = torch.tensor(sorted(x for b in range(5) for x in chosen[b]), dtype=torch.int64)
            bias = torch.zeros((2, 3, cap), dtype=torch.float64)
            return (ids, bias)

        # Epoch >= 1: keep previous ids, only swap minimally if a view lacks 2 masked banks
        prev_ids = history.ids.tolist()
        prev_map = {p: r for r, p in enumerate(prev_ids)}
        retired = set(history.retired.tolist())
        cur_set = set(prev_ids)
        admitted_banks = set()
        rem_budget = min(4, 9 - len(retired))

        for v in (1, 2, 3):
            mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
            if len(mbanks) >= 2:
                continue
            mpos = [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set and i not in retired]
            for cand in mpos:
                b = cand % 5
                if b in mbanks or b in admitted_banks or rem_budget <= 0:
                    continue
                # Evict a non-0, non-sole-mask position in bank b
                ev_cands = [p for p in sorted(cur_set) if p % 5 == b and p != 0]
                ev = None
                for p in ev_cands:
                    test_set = (cur_set - {p}) | {cand}
                    ok = True
                    for vv in range(1, v):
                        if len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) < 2:
                            ok = False
                            break
                    if ok:
                        ev = p
                        break
                if ev is not None:
                    cur_set.remove(ev)
                    cur_set.add(cand)
                    admitted_banks.add(b)
                    mbanks.add(b)
                    rem_budget -= 1
                    if len(mbanks) >= 2:
                        break

        ids_list = sorted(cur_set)
        ids = torch.tensor(ids_list, dtype=torch.int64)
        bias = torch.zeros((2, 3, cap), dtype=torch.float64)
        for j, p in enumerate(ids_list):
            if p in prev_map:
                r = prev_map[p]
                if bool(history.pinned[r].item()) or bool(history.busy[p % 5].item()):
                    bias[:, :, j] = history.bias[:, :, r]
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
