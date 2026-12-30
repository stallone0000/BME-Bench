"""Control 3: Decoupled marginal-only decoder.

Preserves upstream RelationExtractor and computes exact marginal P(x) per field,
picking 16 legal vectors matching marginal Annotation & Fact well, but ignoring
cross-field and cross-batch coupling of (q, h, U, S) (arbitrary row ordering).
"""
import itertools
from collections import Counter, defaultdict
import numpy as np
import torch
from utils import tokenize


class Projection(torch.nn.Module):
    input_dim = 12

    def forward(self, x):
        return torch.tanh(x)


def _softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _sentence_marginals(s):
    groups = s["groups"]
    opt = s["optional"]
    ports = s["ports"]
    roots = s["roots"]
    tok_h = tokenize(s["text"])
    tok_r = tokenize(s["reference"])

    # Gold facts
    g_deps = [[] for _ in range(len(roots))]
    for d in s["gold"]:
        g_deps[d[4]].append((" ".join(tok_r[d[0]:d[1] + 1]).lower(), d[2], d[3]))
    g_cnt = Counter()
    g_w = {}
    for ri, r in enumerate(roots):
        rk = (" ".join(tok_r[r[0]:r[1] + 1]).lower(), r[2])
        dt = tuple(sorted(g_deps[ri]))
        fk = (rk, dt)
        g_w[fk] = 10 if (r[2] == "MEAS" or any(x[1] == "MEAS" for x in dt)) else 1
        g_cnt[fk] += 1
    B = sum(c * g_w[f] for f, c in g_cnt.items())

    domains = [list(range(len(g))) + ([-1] if o else []) for g, o in zip(groups, opt)]
    legal = []
    for vec in itertools.product(*domains):
        used = set()
        ok = True
        for g, c in enumerate(vec):
            if c == -1:
                continue
            k = (ports[g], groups[g][c][4])
            if k in used:
                ok = False
                break
            used.add(k)
        if ok:
            legal.append(vec)

    scores = np.zeros((3, len(legal)), dtype=np.float64)
    masses = []
    for i, vec in enumerate(legal):
        s0 = s1 = s2 = 0.0
        deps = [[] for _ in range(len(roots))]
        for g, c in enumerate(vec):
            if c == -1:
                continue
            a = groups[g][c]
            s0 += a[5][0] + a[6][0]
            s1 += a[5][1] + a[6][1]
            s2 += a[5][2] + a[6][2]
            deps[a[4]].append((" ".join(tok_h[a[0]:a[1] + 1]).lower(), a[2], a[3]))
        scores[0, i] = s0
        scores[1, i] = s1
        scores[2, i] = s2
        hc = Counter()
        for ri, r in enumerate(roots):
            rk = (" ".join(tok_h[r[0]:r[1] + 1]).lower(), r[2])
            fk = (rk, tuple(sorted(deps[ri])))
            hc[fk] += 1
        M = sum(min(c, g_cnt[f]) * g_w[f] for f, c in hc.items() if f in g_cnt)
        masses.append(M)
    probs = _softmax(scores)
    return legal, probs, masses, B


class RelationExtractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._active_namespace = "findings"
        self._relation_feedforwards = torch.nn.ModuleDict({"findings": Projection()})
        head = torch.nn.Linear(12, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([
                [.18, .36, 0, .12, .1, 0, 0, 0, .68, .8, .32, .5],
                [0, .1, .52, .1, 0, 0, .41, 0, .38, .28, .62, .7],
                [.16, .47, 0, 0, 0, .25, 0, 0, .62, .67, .1, .42],
                [0, 0, .1, .39, 0, 0, .26, .18, .42, .2, .59, .48]
            ], dtype=torch.float64))
        self._relation_scorers = torch.nn.ModuleDict({"findings": head})

    @staticmethod
    def _compute_span_pair_embeddings(top_span_embeddings: torch.FloatTensor):
        num_candidates = top_span_embeddings.size(1)
        embeddings_1_expanded = top_span_embeddings.unsqueeze(2)
        embeddings_1_tiled = embeddings_1_expanded.repeat(1, 1, num_candidates, 1)
        embeddings_2_expanded = top_span_embeddings.unsqueeze(1)
        embeddings_2_tiled = embeddings_2_expanded.repeat(1, num_candidates, 1, 1)
        similarity_embeddings = embeddings_1_expanded * embeddings_2_expanded
        return torch.cat([embeddings_1_tiled, embeddings_2_tiled, similarity_embeddings], dim=3)

    def _compute_relation_scores(self, pairwise_embeddings, top_span_mention_scores):
        relation_feedforward = self._relation_feedforwards[self._active_namespace]
        relation_scorer = self._relation_scorers[self._active_namespace]
        batch_size = pairwise_embeddings.size(0)
        max_num_spans = pairwise_embeddings.size(1)
        feature_dim = relation_feedforward.input_dim
        embeddings_flat = pairwise_embeddings.view(-1, feature_dim)
        relation_scores_flat = relation_scorer(relation_feedforward(embeddings_flat))
        relation_scores = relation_scores_flat.view(batch_size, max_num_spans, max_num_spans, -1)
        relation_scores += (top_span_mention_scores.unsqueeze(-1) +
                            top_span_mention_scores.transpose(1, 2).unsqueeze(-1))
        shape = [relation_scores.size(0), relation_scores.size(1), relation_scores.size(2), 1]
        dummy_scores = relation_scores.new_zeros(*shape)
        return torch.cat([dummy_scores, relation_scores], -1)

    @torch.no_grad()
    def score(self, embeddings, mentions):
        pair = self._compute_span_pair_embeddings(torch.tensor(embeddings, dtype=torch.float64))
        return self._compute_relation_scores(pair, torch.tensor(mentions, dtype=torch.float64))

    def decode(self, report):
        # Forward exact marginal mode P(z, q, h)
        q_grid = np.arange(6, dtype=np.float64) / 5.0
        h_grid = np.arange(4, dtype=np.float64) / 3.0
        all_batches = list(report["history"]) + [report]
        post = None
        cur_p_vecs = []

        for b_idx, batch in enumerate(all_batches):
            init = np.asarray(batch["initial"], dtype=np.float64)
            pres = np.asarray(batch["pressure"], dtype=np.float64)
            esc = np.asarray(batch["escalation"], dtype=np.float64)
            bridge = np.asarray(batch["bridge"], dtype=np.float64)
            links = [np.asarray(m, dtype=np.float64) for m in batch["links"]]
            qh_bias = q_grid[:, None, None] * pres[None, None, :] + h_grid[None, :, None] * esc[None, None, :]
            is_cur = (b_idx == len(all_batches) - 1)

            for f_idx, (s, cap) in enumerate(zip(batch["sentences"], batch["service"])):
                legal, probs, masses, B = _sentence_marginals(s)
                if b_idx == 0 and f_idx == 0:
                    pre = np.zeros((3, 6, 4), dtype=np.float64)
                    pre[:, 0, 0] = _softmax(init)
                else:
                    base = (bridge + init[None, :]) if f_idx == 0 else links[f_idx - 1]
                    T = _softmax(base[None, None, :, :] + qh_bias[:, :, None, :])
                    pre = np.einsum("aqh,qhab->bqh", post, T)

                pz = pre.sum(axis=(1, 2))
                if is_cur:
                    px = pz @ probs  # (n_legal,)
                    cur_p_vecs.append((legal, px))

                # Update post(z, q', h')
                post = np.zeros((3, 6, 4), dtype=np.float64)
                mass_cond = defaultdict(lambda: np.zeros(3, dtype=np.float64))
                for idx, m in enumerate(masses):
                    mass_cond[m] += probs[:, idx]
                for M, pm in mass_cond.items():
                    d = B - M
                    w = 2 * (d // 10) + (d % 10)
                    for q in range(6):
                        v = max(0, q - cap) + w
                        e = max(0, v - 5)
                        qn = v - e
                        for h in range(4):
                            hn = 3 if e > 0 else max(0, h - 1)
                            post[:, qn, hn] += pre[:, q, h] * pm

        # Decoupled: quantize P(x) into 16 vectors independently per field via Hamilton apportionment
        rows = [[] for _ in range(16)]
        for legal, px in cur_p_vecs:
            raw = 16.0 * px
            cnt = np.floor(raw).astype(int)
            rem = 16 - int(cnt.sum())
            if rem > 0:
                order = np.argsort(-(raw - cnt))
                for k in order[:rem]:
                    cnt[k] += 1
            chosen_list = []
            for idx, c in enumerate(cnt):
                for _ in range(int(c)):
                    chosen_list.append([int(x) for x in legal[idx]])
            for r in range(16):
                rows[r].append(chosen_list[r])
        return rows
