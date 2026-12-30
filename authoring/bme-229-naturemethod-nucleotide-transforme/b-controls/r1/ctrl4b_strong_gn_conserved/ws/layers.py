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
        from layers import norm
        from tokenizers import KmersTokenizer

        T = panel.tokens
        N = int(T.shape[1])
        K = int(panel.capacity)
        if K < 30:
            ids = torch.arange(K, dtype=torch.int64)
            bias = torch.zeros((2, 3, K), dtype=torch.float64)
            return (ids, bias)

        toks, _ = KmersTokenizer().tokenize(panel.dna)
        spans = [(0, 0)]
        pos = 0
        for tok in toks[1:]:
            step = 6 if len(tok) == 6 else 1
            spans.append((pos, pos + step))
            pos += step
        ind = torch.zeros((N, 4), dtype=torch.float64)
        for i in range(1, N):
            s, e = spans[i]
            for g, (a, b) in enumerate(panel.intervals):
                if max(s, a) < min(e, b):
                    ind[i, g] = 1.0

        enc = panel.model
        with torch.no_grad():
            dense = enc(T)
            M_den = torch.stack([
                torch.einsum("vhqk,kg->vhqg", dense["attention_map_1"], ind),
                torch.einsum("vhqk,kg->vhqg", dense["attention_map_2"], ind),
            ], dim=0)
            imp = (
                dense["attention_map_1"].mean(dim=(0, 1, 2))
                + dense["attention_map_2"].mean(dim=(0, 1, 2))
                + 0.015 * (T[1:4] == 2).to(torch.float64).mean(dim=0)
            )

        def valid_views(cset):
            for vv in (1, 2, 3):
                if len({x % 5 for x in cset if int(T[vv, x].item()) == 2}) < 2:
                    return False
            return True

        # Strong classical id selection: attention importance + interval coverage + myopic rolling swaps
        if panel.history is None:
            chosen = {0}
            bank_cnt = [1, 0, 0, 0, 0]
            for g in range(4):
                cands = [i for i in range(1, N) if ind[i, g].item() > 0.5 and i not in chosen]
                cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
                got = 0
                for p in cands:
                    b = p % 5
                    if bank_cnt[b] < 6:
                        chosen.add(p)
                        bank_cnt[b] += 1
                        got += 1
                        if got >= 3:
                            break
            for v in (1, 2, 3):
                have_b = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
                mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2 and i not in chosen]
                mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
                for p in mpos:
                    if len(have_b) >= 2:
                        break
                    b = p % 5
                    if b not in have_b and bank_cnt[b] < 6:
                        chosen.add(p)
                        bank_cnt[b] += 1
                        have_b.add(b)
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
            rem_budget = min(4, 9 - len(retired))
            chosen = set(prev_ids)
            admitted = 0
            for v in (1, 2, 3):
                have_b = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
                if len(have_b) >= 2:
                    continue
                mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2 and i not in chosen and i not in retired]
                mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
                for p in mpos:
                    if len(have_b) >= 2 or admitted >= rem_budget:
                        break
                    b = p % 5
                    if b in have_b:
                        continue
                    evicts = [q for q in chosen if q != 0 and q % 5 == b and q in prev_ids]
                    evicts.sort(key=lambda q: float(imp[q].item()))
                    for q in evicts:
                        trial = (chosen - {q}) | {p}
                        ok = True
                        for vv in range(1, v):
                            if len({x % 5 for x in trial if int(T[vv, x].item()) == 2}) < 2:
                                ok = False
                                break
                        if ok:
                            chosen = trial
                            admitted += 1
                            have_b.add(b)
                            break
            step_cap = min(rem_budget, 2 if panel.epoch < 3 else rem_budget)
            while admitted < step_cap:
                best_gain = 0.0
                best_pair = None
                for b in range(5):
                    in_b = [q for q in chosen if q != 0 and q % 5 == b and q in prev_ids]
                    out_b = [p for p in range(1, N) if p % 5 == b and p not in chosen and p not in retired]
                    if not in_b or not out_b:
                        continue
                    q = min(in_b, key=lambda x: float(imp[x].item()))
                    p = max(out_b, key=lambda x: float(imp[x].item()))
                    gain = float(imp[p].item() - imp[q].item())
                    if gain > best_gain:
                        trial = (chosen - {q}) | {p}
                        if valid_views(trial):
                            best_gain = gain
                            best_pair = (q, p)
                if best_pair is None or best_gain <= 1e-4:
                    break
                chosen = (chosen - {best_pair[0]}) | {best_pair[1]}
                admitted += 1
            ids_list = sorted(chosen)

        ids = torch.tensor(ids_list, dtype=torch.int64)
        ind_sub = ind[ids]
        x0 = enc.table[T] + enc.pos[:N]
        U_den = norm(dense["embeddings_1"][:, ids])
        unmasked = (T[1:4] != 2)
        if panel.history is not None:
            prev_map = {int(p): r for r, p in enumerate(panel.history.ids.tolist())}
            reuse_mask = torch.zeros((4, K), dtype=torch.bool)
            reuse_vals = torch.zeros((4, K, 18), dtype=torch.float64)
            for j, p in enumerate(ids_list):
                r = prev_map.get(p, -1)
                if r >= 0:
                    for v in range(4):
                        if int(T[v, p].item()) == int(panel.history.tokens[v, p].item()):
                            reuse_mask[v, j] = True
                            reuse_vals[v, j] = panel.history.rows[v, r]
            both_unmasked = unmasked & (panel.history.tokens[1:4] != 2)
        else:
            reuse_mask = None
            reuse_vals = None
            both_unmasked = None

        def forward_eval(b):
            out1 = enc.layers[0](x=x0, index=ids, attention_weight_bias=b[0])
            X = out1["embeddings"]
            B = X[:, ids]
            if reuse_mask is not None:
                B = torch.where(reuse_mask.unsqueeze(-1), reuse_vals, B)
            U = norm(B)
            out2 = enc.layers[1].sa_layer(norm(X), U, U, attention_weight_bias=b[1])
            x2 = X + out2["embeddings"]
            x2 = x2 + enc.layers[1].mlp(x2)
            h = enc.head(x2, T == 2)
            E = h["embeddings"] - dense["embeddings"]
            L = h["logits"] - dense["logits"]
            M_dep = torch.stack([
                torch.einsum("vhqk,kg->vhqg", out1["attention_weights"], ind_sub),
                torch.einsum("vhqk,kg->vhqg", out2["attention_weights"], ind_sub),
            ], dim=0)
            A = M_dep - M_den
            c_vec = torch.cat([E[0].mean(dim=0), E[1:4].mean(dim=(0, 1)), A.mean(dim=(1, 3)).reshape(-1)])
            return E, L, A, U, c_vec

        # Stage 1: L-BFGS warm start on fidelity + moderate penalty
        theta = torch.zeros((2, 3, K), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([theta], lr=0.8, max_iter=30, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            b = 4.8 * torch.tanh(theta / 4.8)
            E, L, A, U, c_vec = forward_eval(b)
            state = (E ** 2).mean()
            resp = ((E[1:4] - E[0:1])[unmasked] ** 2).mean()
            occ = (A ** 2).mean()
            logit = (L ** 2).mean()
            cache = ((U - U_den) ** 2).mean()
            drift = ((E[1:4] - panel.history.error[1:4])[both_unmasked] ** 2).mean() if both_unmasked is not None else 0.0
            loss = state + 2.0 * resp + 10.0 * occ + 1.5 * logit + 1.5 * cache + 1.5 * drift + 50.0 * (c_vec ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)

        # Stage 2: Exact Gauss-Newton / Newton projection onto the 60 conservation constraints
        b_cur = (4.8 * torch.tanh(theta.detach() / 4.8)).clone()
        for _ in range(12):
            b_cur = b_cur.detach().requires_grad_(True)
            _, _, _, _, c_vec = forward_eval(b_cur)
            max_c = float(c_vec.abs().max().item())
            if max_c < 1e-9:
                break
            # Compute 60 x 180 Jacobian via reverse mode
            J_rows = []
            for k_idx in range(60):
                g = torch.autograd.grad(c_vec[k_idx], b_cur, retain_graph=(k_idx < 59))[0]
                J_rows.append(g.reshape(-1))
            J = torch.stack(J_rows, dim=0)  # [60, 180]
            with torch.no_grad():
                JJt = J @ J.T + 1e-10 * torch.eye(60, dtype=torch.float64)
                step = J.T @ torch.linalg.solve(JJt, c_vec.detach())
                # Backtracking line search
                alpha = 1.0
                for _ls in range(6):
                    cand = (b_cur.detach() - alpha * step.reshape(2, 3, K)).clamp(-5.0, 5.0)
                    _, _, _, _, c_new = forward_eval(cand)
                    if float(c_new.abs().max().item()) < max_c:
                        b_cur = cand
                        break
                    alpha *= 0.5
                else:
                    b_cur = (b_cur.detach() - 0.1 * step.reshape(2, 3, K)).clamp(-5.0, 5.0)

        return (ids, b_cur.detach().clamp(-5.0, 5.0))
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
