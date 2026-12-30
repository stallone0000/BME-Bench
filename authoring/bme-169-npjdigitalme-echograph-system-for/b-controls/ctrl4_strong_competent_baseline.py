"""Control 4: Strong Competent Baseline (field-by-field coupled exact-P greedy + local swap).

Represents a genuinely competent, bug-free full implementation of the caliber built
in ~30-50 turns: exact target law P across history + current batch, exact ledger
tracking, sequential per-field 16-row coupled selection jointly minimizing
Annotation + Fact + Flow + Diversion (and at batch end, Prefix + Escalation),
plus pairwise row-swap polishing — WITHOUT joint multi-field trajectory planning
or future-continuation state alignment.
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


def _step_state(q, h, U, S, M, B, cap):
    d = B - M
    w = 2 * (d // 10) + (d % 10)
    v = max(0, q - cap) + w
    e = max(0, v - 5)
    qn = v - e
    hn = 3 if e > 0 else max(0, h - 1)
    return qn, hn, U + e, S + M


def _compile_sent(s):
    groups = s["groups"]
    opt = s["optional"]
    ports = s["ports"]
    roots = s["roots"]
    tok_h = tokenize(s["text"])
    tok_r = tokenize(s["reference"])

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

    n = len(legal)
    scores = np.zeros((3, n), dtype=np.float64)
    v_spans, v_edges, v_facts, v_masses = [], [], [], []
    f_weights = dict(g_w)
    for i, vec in enumerate(legal):
        s0 = s1 = s2 = 0.0
        sp, ed = [], []
        deps = [[] for _ in range(len(roots))]
        for g, c in enumerate(vec):
            if c == -1:
                continue
            a = groups[g][c]
            s0 += a[5][0] + a[6][0]
            s1 += a[5][1] + a[6][1]
            s2 += a[5][2] + a[6][2]
            sp.append((a[0], a[1], a[2]))
            r = roots[a[4]]
            ed.append((a[0], a[1], r[0], r[1], a[3]))
            deps[a[4]].append((" ".join(tok_h[a[0]:a[1] + 1]).lower(), a[2], a[3]))
        scores[0, i], scores[1, i], scores[2, i] = s0, s1, s2
        hc = Counter()
        for ri, r in enumerate(roots):
            rk = (" ".join(tok_h[r[0]:r[1] + 1]).lower(), r[2])
            dt = tuple(sorted(deps[ri]))
            fk = (rk, dt)
            f_weights[fk] = 10 if (r[2] == "MEAS" or any(x[1] == "MEAS" for x in dt)) else 1
            hc[fk] += 1
        M = sum(min(c, g_cnt[f]) * g_w[f] for f, c in hc.items() if f in g_cnt)
        v_spans.append(sp)
        v_edges.append(ed)
        v_facts.append(hc)
        v_masses.append(M)

    probs = _softmax(scores)
    return {
        "G": len(groups),
        "B": B,
        "legal": legal,
        "probs": probs,
        "v_spans": v_spans,
        "v_edges": v_edges,
        "v_facts": v_facts,
        "v_masses": v_masses,
        "f_weights": f_weights,
    }


def _cdf_loss(p, r):
    A = float(np.mean(np.abs(p - r)))
    pc = np.clip(p, 0.0, 1.0)
    F = float(np.mean(np.abs(pc - np.rint(16.0 * pc) / 16.0)))
    return A / (0.00050 + F)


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
        q_grid = np.arange(6, dtype=np.float64) / 5.0
        h_grid = np.arange(4, dtype=np.float64) / 3.0
        all_batches = list(report["history"]) + [report]

        post_U = None
        post_S = None
        cur_U_max = 0
        cur_S_max = 0
        cum_T = 0

        cur_targets = []
        batch_pref_target = None
        batch_esc_target = None

        for b_idx, batch in enumerate(all_batches):
            init = np.asarray(batch["initial"], dtype=np.float64)
            pres = np.asarray(batch["pressure"], dtype=np.float64)
            esc = np.asarray(batch["escalation"], dtype=np.float64)
            bridge = np.asarray(batch["bridge"], dtype=np.float64)
            links = [np.asarray(m, dtype=np.float64) for m in batch["links"]]
            qh_bias = q_grid[:, None, None] * pres[None, None, :] + h_grid[None, :, None] * esc[None, None, :]
            is_cur = (b_idx == len(all_batches) - 1)

            for f_idx, (s, cap) in enumerate(zip(batch["sentences"], batch["service"])):
                cs = _compile_sent(s)
                cum_T += cs["B"]
                if b_idx == 0 and f_idx == 0:
                    pz0 = _softmax(init)
                    pre_U = np.zeros((3, 6, 4, 1), dtype=np.float64)
                    pre_S = np.zeros((3, 6, 4, 1), dtype=np.float64)
                    pre_U[:, 0, 0, 0] = pz0
                    pre_S[:, 0, 0, 0] = pz0
                else:
                    base = (bridge + init[None, :]) if f_idx == 0 else links[f_idx - 1]
                    T_mat = _softmax(base[None, None, :, :] + qh_bias[:, :, None, :])
                    pre_U = np.einsum("aqhu,qhab->bqhu", post_U, T_mat, optimize=True)
                    pre_S = np.einsum("aqhs,qhab->bqhs", post_S, T_mat, optimize=True)

                pz = pre_U.sum(axis=(1, 2, 3))
                pzqh = pre_U.sum(axis=3)

                mass_cond = defaultdict(lambda: np.zeros(3, dtype=np.float64))
                for idx, m in enumerate(cs["v_masses"]):
                    mass_cond[m] += cs["probs"][:, idx]

                max_e = 0
                max_M = max(mass_cond.keys())
                for M in mass_cond:
                    d = cs["B"] - M
                    w = 2 * (d // 10) + (d % 10)
                    max_e = max(max_e, max(0, max(0, 5 - cap) + w - 5))

                next_U_max = cur_U_max + max_e
                next_S_max = cur_S_max + max_M
                post_U = np.zeros((3, 6, 4, next_U_max + 1), dtype=np.float64)
                post_S = np.zeros((3, 6, 4, next_S_max + 1), dtype=np.float64)
                u_len = pre_U.shape[3]
                s_len = pre_S.shape[3]

                p_flow = {}
                for M, pm in mass_cond.items():
                    qh_M = np.tensordot(pm, pzqh, axes=(0, 0))
                    if is_cur:
                        for q in range(6):
                            for h in range(4):
                                if qh_M[q, h] > 0:
                                    p_flow[(q, h, M)] = float(qh_M[q, h])
                    d = cs["B"] - M
                    w = 2 * (d // 10) + (d % 10)
                    for q in range(6):
                        v = max(0, q - cap) + w
                        e = max(0, v - 5)
                        qn = v - e
                        for h in range(4):
                            hn = 3 if e > 0 else max(0, h - 1)
                            post_U[:, qn, hn, e : e + u_len] += pre_U[:, q, h, :] * pm[:, None]
                            post_S[:, qn, hn, M : M + s_len] += pre_S[:, q, h, :] * pm[:, None]

                cur_U_max = next_U_max
                cur_S_max = next_S_max

                if is_cur:
                    px = pz @ cs["probs"]
                    p_span = defaultdict(float)
                    p_edge = defaultdict(float)
                    p_fact = defaultdict(float)
                    for idx in range(len(cs["legal"])):
                        p = float(px[idx])
                        if p == 0.0:
                            continue
                        for sp in cs["v_spans"][idx]:
                            p_span[sp] += p
                        for ed in cs["v_edges"][idx]:
                            p_edge[ed] += p
                        for fk, cnt in cs["v_facts"][idx].items():
                            p_fact[fk] += p * cnt
                    qu = post_U.sum(axis=(0, 2))
                    p_div = {}
                    nz_q, nz_u = np.nonzero(qu > 0)
                    for qi, ui in zip(nz_q.tolist(), nz_u.tolist()):
                        p_div[(qi, ui)] = float(qu[qi, ui])
                    cur_targets.append((cs, cap, px, dict(p_span), dict(p_edge), dict(p_fact), p_flow, p_div))

        p_S_h0 = np.zeros(cum_T + 1, dtype=np.float64)
        p_S_h1 = np.zeros(cum_T + 1, dtype=np.float64)
        s_avail = min(cum_T + 1, post_S.shape[3])
        p_S_h0[:s_avail] = post_S[:, :, 0, :s_avail].sum(axis=(0, 1))
        p_S_h1[:s_avail] = post_S[:, :, 1:, :s_avail].sum(axis=(0, 1, 2))
        batch_pref_target = np.cumsum(p_S_h0 + p_S_h1)[:cum_T]
        batch_esc_target = np.concatenate([np.cumsum(p_S_h0)[: cum_T + 1], np.cumsum(p_S_h1)[: cum_T + 1]])

        # Strong sequential field-by-field coupled assignment + local greedy coordinate descent
        ledger = [list(st) for st in report["ledger"]]
        N = len(cur_targets)
        rows = [[] for _ in range(16)]
        inv16 = 1.0 / 16.0

        for f_idx, (cs, cap, px, p_span, p_edge, p_fact, p_flow, p_div) in enumerate(cur_targets):
            is_last = (f_idx == N - 1)
            # Keep top-K candidates by marginal probability + ensure every distinct M is represented
            order = np.argsort(-px)
            cand_ids = list(order[: min(24, len(order))].tolist())
            seen_m = {cs["v_masses"][i] for i in cand_ids}
            for i in order[24:]:
                m = cs["v_masses"][int(i)]
                if m not in seen_m:
                    cand_ids.append(int(i))
                    seen_m.add(m)

            # Initialize via sequential greedy selection over rows 0..15
            chosen = [cand_ids[0]] * 16
            q_sp = defaultdict(float)
            q_ed = defaultdict(float)
            q_fa = defaultdict(float)
            q_fl = defaultdict(float)
            q_dv = defaultdict(float)

            # Track counts incrementally for greedy init
            for r_idx in range(16):
                q, h, U, S = ledger[r_idx]
                best_c = cand_ids[0]
                best_score = 1e99
                for cid in cand_ids:
                    M = cs["v_masses"][cid]
                    qn, hn, Un, Sn = _step_state(q, h, U, S, M, cs["B"], cap)
                    # Delta L2 on Annotation, Fact, Flow, Diversion
                    ds = 0.0
                    for sp in cs["v_spans"][cid]:
                        old = q_sp[sp] - p_span.get(sp, 0.0)
                        ds += ((old + inv16) ** 2 - old ** 2)
                    for ed in cs["v_edges"][cid]:
                        old = q_ed[ed] - p_edge.get(ed, 0.0)
                        ds += ((old + inv16) ** 2 - old ** 2)
                    ann_d = ds / (2.0 * cs["G"])

                    df = 0.0
                    for fk, cnt in cs["v_facts"][cid].items():
                        old = q_fa[fk] - p_fact.get(fk, 0.0)
                        df += cs["f_weights"][fk] * ((old + inv16 * cnt) ** 2 - old ** 2)
                    fact_d = df / float(cs["B"])

                    fl_k = (q, h, M)
                    old_fl = q_fl[fl_k] - p_flow.get(fl_k, 0.0)
                    flow_d = (old_fl + inv16) ** 2 - old_fl ** 2

                    dv_k = (qn, Un)
                    old_dv = q_dv[dv_k] - p_div.get(dv_k, 0.0)
                    div_d = (old_dv + inv16) ** 2 - old_dv ** 2

                    # Normalize roughly by squared ceilings
                    sc = ann_d / (0.037 ** 2) + fact_d / (0.134 ** 2) + flow_d / (0.115 ** 2) + div_d / (0.137 ** 2)
                    if sc < best_score:
                        best_score = sc
                        best_c = cid

                chosen[r_idx] = best_c
                M = cs["v_masses"][best_c]
                qn, hn, Un, Sn = _step_state(q, h, U, S, M, cs["B"], cap)
                for sp in cs["v_spans"][best_c]:
                    q_sp[sp] += inv16
                for ed in cs["v_edges"][best_c]:
                    q_ed[ed] += inv16
                for fk, cnt in cs["v_facts"][best_c].items():
                    q_fa[fk] += inv16 * cnt
                q_fl[(q, h, M)] += inv16
                q_dv[(qn, Un)] += inv16

            # Local coordinate descent (2 passes) within this field
            def eval_local(cur_chosen):
                sp_d = defaultdict(float)
                ed_d = defaultdict(float)
                fa_d = defaultdict(float)
                fl_d = defaultdict(float)
                dv_d = defaultdict(float)
                end_states = []
                for ri in range(16):
                    q, h, U, S = ledger[ri]
                    cid = cur_chosen[ri]
                    M = cs["v_masses"][cid]
                    qn, hn, Un, Sn = _step_state(q, h, U, S, M, cs["B"], cap)
                    end_states.append((hn, Sn))
                    for sp in cs["v_spans"][cid]:
                        sp_d[sp] += inv16
                    for ed in cs["v_edges"][cid]:
                        ed_d[ed] += inv16
                    for fk, cnt in cs["v_facts"][cid].items():
                        fa_d[fk] += inv16 * cnt
                    fl_d[(q, h, M)] += inv16
                    dv_d[(qn, Un)] += inv16
                ann_e = (
                    sum((sp_d.get(k, 0.0) - p_span.get(k, 0.0)) ** 2 for k in set(sp_d) | set(p_span))
                    + sum((ed_d.get(k, 0.0) - p_edge.get(k, 0.0)) ** 2 for k in set(ed_d) | set(p_edge))
                ) / (2.0 * cs["G"])
                fact_e = sum(
                    cs["f_weights"][k] * (fa_d.get(k, 0.0) - p_fact.get(k, 0.0)) ** 2
                    for k in set(fa_d) | set(p_fact)
                ) / float(cs["B"])
                flow_e = sum((fl_d.get(k, 0.0) - p_flow.get(k, 0.0)) ** 2 for k in set(fl_d) | set(p_flow))
                div_e = sum((dv_d.get(k, 0.0) - p_div.get(k, 0.0)) ** 2 for k in set(dv_d) | set(p_div))
                tot = ann_e / (0.037 ** 2) + fact_e / (0.134 ** 2) + flow_e / (0.115 ** 2) + div_e / (0.137 ** 2)
                if is_last:
                    r0 = np.zeros(cum_T + 1, dtype=np.float64)
                    r1 = np.zeros(cum_T + 1, dtype=np.float64)
                    for hn, Sn in end_states:
                        if hn > 0:
                            r1[Sn] += inv16
                        else:
                            r0[Sn] += inv16
                    r_pref = np.cumsum(r0 + r1)[:cum_T]
                    r_esc = np.concatenate([np.cumsum(r0)[: cum_T + 1], np.cumsum(r1)[: cum_T + 1]])
                    tot += 2.0 * _cdf_loss(batch_pref_target, r_pref) + 2.0 * _cdf_loss(batch_esc_target, r_esc)
                return tot

            cur_val = eval_local(chosen)
            for _ in range(2):
                improved = False
                for ri in range(16):
                    orig = chosen[ri]
                    best_c = orig
                    for cid in cand_ids:
                        if cid == orig:
                            continue
                        chosen[ri] = cid
                        v = eval_local(chosen)
                        if v + 1e-12 < cur_val:
                            cur_val = v
                            best_c = cid
                            improved = True
                    chosen[ri] = best_c
                if not improved:
                    break

            for ri in range(16):
                cid = chosen[ri]
                rows[ri].append([int(x) for x in cs["legal"][cid]])
                q, h, U, S = ledger[ri]
                ledger[ri] = list(_step_state(q, h, U, S, cs["v_masses"][cid], cs["B"], cap))

        return rows
