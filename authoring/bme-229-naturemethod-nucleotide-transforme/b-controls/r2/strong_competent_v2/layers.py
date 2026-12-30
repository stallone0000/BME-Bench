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

        p = panel
        tok, m, h = p.tokens, p.model, p.history
        n, k = tok.size(1), p.capacity
        if k < 30:
            return torch.arange(k), torch.zeros(2,3,k,dtype=torch.double)
        length = torch.where((tok[0] >= 3) & (tok[0] < 4099), 6, 1)
        length[0] = 0
        end = length.cumsum(0)[:, None]
        a, b = torch.tensor(p.intervals).T
        f = ((end > a) & (end - length[:,None] < b)).double()
        dense = m(tok)
        att = torch.stack([dense[f'attention_map_{i}'] for i in (1,2)])
        tracks = att @ f
        rollout = att[1] @ ((tracks[0].mean(1)+f)[:,None]*.5)
        frozen = torch.zeros(n,dtype=torch.bool)
        stored = torch.zeros(2,3,n,dtype=torch.double)
        memo = torch.zeros(4,n,4,dtype=torch.double)
        z = dense['embeddings']
        mask = tok == 2
        x0 = m.table[tok] + m.pos[:n]
        x1 = norm(dense['embeddings_1'])
        W = m.head._final_fc
        gram = W @ W.T / W.size(1)
        idx = torch.arange(n)
        bank = idx % 5
        cached = torch.zeros_like(mask)
        stale = torch.zeros_like(x0)
        eligible = idx != 0
        if h is not None:
            cached[:,h.ids] = tok[:,h.ids] == h.tokens[:,h.ids]
            stale[:,h.ids] = norm(h.rows)
            frozen[h.ids] = h.pinned | h.busy[bank[h.ids]]
            stored[:,:,h.ids] = h.bias
            memo[:,h.ids] = h.trace
            eligible[h.retired] = False
            valid = (~mask[1:]) & (h.tokens[1:] != 2)

        def read(z):
            return norm(F.gelu(z[mask] @ m.head._fc1))
        y = read(z)

        # Fit the value and feature numerators and the denominator together.
        cols = []
        rhs = []
        for i, u in enumerate((norm(x0), x1)):
            sa = m.layers[i].sa_layer
            def features(q):
                v = sa._linear_projection(q, sa.v).transpose(1,2)
                return torch.cat((v, 3.5*f.expand(4,3,-1,-1), torch.ones_like(v[...,:1])), -1)
            target = att[i] @ features(u)
            kv = u if i == 0 else torch.where(cached[...,None], stale, u)
            prob = sa.attention_weights(u, kv)
            basis = (prob.unsqueeze(-1) * features(kv).unsqueeze(2)).permute(1,0,2,4,3).flatten(1,3)
            cols.append(basis.mT @ basis)
            rhs.append((basis.mT @ target.transpose(0,1).reshape(3,-1,1)).squeeze(-1))
        G = torch.cat(cols)
        r = torch.cat(rhs)
        G += torch.diag_embed(.025*G.diagonal(dim1=1,dim2=2))
        diag = G.diagonal(dim1=1,dim2=2)

        def solve(ids):
            M = G[:,ids][:,:,ids]
            inv = torch.linalg.inv(M)
            beta = (inv @ r[:,ids,None]).squeeze(-1)
            residual = r - (G[:,:,ids] @ beta[...,None]).squeeze(-1)
            return beta, residual, inv

        # Two bank-disjoint paths to the masked keys of each view.
        hit = (mask[1:].T[:,:,None] & (bank[:,None,None] == torch.arange(5))).long()
        def deficit(counts):
            return (2 - (counts>0).sum(-1)).relu().sum(-1)
        rng = torch.Generator().manual_seed(615)
        def choose(trial):
            jitter = (.22*trial*torch.randn(n, dtype=torch.double, generator=rng)).exp()
            legal = eligible.clone()
            if h is None:
                ids = torch.tensor([0])
                for j in range(1,k):
                    beta, res, _ = solve(ids)
                    score = (res.clamp_min(0).square()/diag.pow(.86)).sum(0)
                    score *= jitter
                    uncovered = (f[ids].sum(0)==0)
                    if uncovered.any():
                        score[(f[:,uncovered].sum(1)==0)] = -torch.inf
                    score[torch.bincount(bank[ids],minlength=5)[bank]>=6] = -torch.inf
                    if not uncovered.any():
                        remaining = deficit(hit[ids].sum(0)+hit)
                        score[remaining > remaining[score.isfinite()].min()] = -torch.inf
                    score[ids] = -torch.inf
                    ids = torch.cat([ids,score.argmax().view(1)])
            else:
                ids = h.ids.clone()
                legal[ids] = False
                # Rank same-bank exchanges by their exact quadratic improvement.
                allowance = min(4,9-len(h.retired))
                # Spread the scan allowance evenly and use any remainder at close.
                preferred = (0,3,3,4)[p.epoch]
                for j in range(allowance):
                    if j>=preferred+trial%2 and deficit(hit[ids].sum(0))==0:
                        break
                    beta, res, inv = solve(ids)
                    var = inv.diagonal(dim1=1,dim2=2)
                    coeff = inv @ G[:,ids]
                    schur = diag - (coeff * G[:,ids]).sum(1)
                    cross = coeff / var[:,:,None]
                    gain = ((res[:,None] + cross*beta[:,:,None]).clamp_min(0).square()
                            / (schur[:,None] + cross*coeff).clamp_min(1e-9)
                            - (beta.square()/var)[:,:,None]).sum(0)
                    gain += (jitter-1)*gain.abs().mean()
                    ok = (bank[ids,None] == bank) & legal & (ids[:,None]!=0)
                    ok &= (f[ids].sum(0) - f[ids,None] + f > 0).all(-1)
                    counts = hit[ids].sum(0)
                    left = deficit(counts - hit[ids,None] + hit)
                    if not ok.any():
                        break
                    gain[(~ok) | (left > left[ok].min())] = -torch.inf
                    if gain.max() <= 0 and deficit(counts)==0:
                        break
                    drop, add = divmod(int(gain.argmax()),n)
                    ids[drop] = add
                    legal[bank==bank[add]] = False
            return ids.sort().values

        def fit(ids):
            initial = solve(ids)[0].clamp_min(.1).log().reshape(2,3,k)
            carry = cached[:,ids,None]
            old = stale[:,ids]
            feature = f[ids]
            old_trace = memo[:,ids]
            fixed = torch.zeros_like(initial, dtype=torch.bool)
            fixed[:] = frozen[ids]
            initial -= initial.mean(-1,keepdim=True)
            initial = torch.where(fixed,stored[:,:,ids],initial)
            first = m.layers[0].sa_layer
            u = norm(x0)
            q = first._linear_projection(u,first.q).transpose(1,2)
            keys = first._linear_projection(u[:,ids],first.k).transpose(1,2)
            values = first._linear_projection(u[:,ids],first.v).transpose(1,2)
            scores = q @ keys.mT / 6**.5

            def energy(bias, pen):
                prob = (scores + bias[0,:,None,:]).softmax(-1)
                x = x0 + (prob @ values).transpose(1,2).reshape_as(x0) @ first.out
                x = x + m.layers[0].mlp(x)
                u = norm(x)
                kv = torch.where(carry, old, u[:,ids])
                sa = m.layers[1].sa_layer
                q = sa._linear_projection(u,sa.q).transpose(1,2)
                keys = sa._linear_projection(kv,sa.k).transpose(1,2)
                v = sa._linear_projection(kv,sa.v).transpose(1,2)
                p2 = (q @ keys.mT / 6**.5 + bias[1,:,None,:]).softmax(-1)
                x = x + (p2 @ v).transpose(1,2).reshape_as(x) @ sa.out
                state = norm(x + m.layers[1].mlp(x))
                e = state - z
                direct = prob @ feature
                trace = torch.where(carry,old_trace,direct.mean(1)[:,ids])
                joint = p2 @ ((feature + trace)[:,None]*.5)
                res = torch.stack([direct - tracks[0],joint - rollout])
                ce = torch.stack([e[0].mean(0), e[1:].mean((0,1))])
                ca = res.mean((1,3))
                c = torch.cat([ce.flatten(),ca.flatten()])
                if pen is None:
                    return c
                d = (e[1:] - e[:1])[~mask[1:]]
                r = read(state)-y
                drift = 0. if h is None else (e[1:]-h.error[1:])[valid].square().mean()
                return (pen*c.square().mean() + e.square().mean() / .14**2
                        + d.square().mean() / .095**2 + (res.square().sum(0)+(p2 @ feature - tracks[1]).square()).mean() / (3*.044**2)
                        + (r @ gram * r).sum(1).mean() / .115**2
                        + (kv-x1[:,ids]).square().mean() / .16**2 + drift/.125**2)

            def refine(bias):
                def fg(x,pen):
                    x = x.detach().requires_grad_()
                    val = energy(x.reshape_as(bias), pen) + 2.*(x.abs()-4.2).relu().square().sum()
                    grad = torch.autograd.grad(val,x)[0]
                    return val.item(),grad.masked_fill_(fixed.flatten(),0.)
                x = bias.flatten()
                Hinv = 1.6*torch.eye(x.numel(),dtype=x.dtype)
                for pen,count in [(5000.,35),(300000.,35),(1e7,32)]:
                    val, g = fg(x,pen)
                    for _ in range(count):
                        d = -(Hinv@g)
                        a = min(1.,1./d.abs().max().item())
                        slope = float(g@d)
                        for trial in range(16):
                            new, grad = fg(x+a*d,pen)
                            if new < val + .0001*a*slope:
                                break
                            a *= max(.1, min(.5, -.5*slope*a/(new-val-a*slope+1.e-30)))
                        else:
                            break
                        s = a*d
                        y = grad-g
                        x, val, g = x+s, new, grad
                        c = s@y
                        if c>1.e-15:
                            z = Hinv@y
                            b = s/c
                            Hinv += torch.outer(b*(c+z@y)-z,b) - torch.outer(b,z)
                return x.reshape_as(bias).clamp(-5,5)

            def conserve(b):
                def err(x):
                    return energy(x,None)
                for refresh in range(4):
                    J = torch.func.jacrev(err)(b).flatten(1)
                    J[:,((b.abs() >= 4.99) | fixed).flatten()] = 0.
                    inv = torch.linalg.pinv(J, rtol=1.e-9)
                    for step in range(8):
                        r = err(b)
                        if r.abs().max() < 1.e-8:
                            return b
                        delta = (inv @ r).view_as(b).masked_fill_(fixed,0.)
                        new = (b-delta).clamp(-5,5)
                        if err(new).norm() >= r.norm():
                            break
                        b = new
                return b
            bias = conserve(refine(initial))
            return bias, energy(bias,None).abs().max().item()

        seen = set()
        best = float("inf")
        answer = None
        for trial in range(6):
            ids = choose(trial)
            key = tuple(ids.tolist())
            if key in seen or deficit(hit[ids].sum(0)) > 0:
                continue
            seen.add(key)
            bias, error = fit(ids)
            if error < best:
                best, answer = error, (ids, bias)
            if best < 1e-7:
                break
        if answer is None:
            raise ValueError("No admissible support")
        return answer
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
