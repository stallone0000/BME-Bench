"""Round-2 Control 5: Strong Competent Baseline (exact Round-2 DP + per-field coupled greedy + local coordinate descent).

Implements ALL Round-2 mechanics (exact callbacks a,b, C(x), recheck, penalty, quota,
excess, bridge, links, service, Breach, Handoff) cleanly and deterministically, then
commits each field sequentially using coupled 16-row greedy + 2-pass coordinate descent
minimizing Annotation + Fact + Flow + Diversion (and Breach + Handoff on the last field),
WITHOUT multi-field joint batch lookahead or optimal transport trajectory coupling.
"""
import itertools
from collections import Counter, defaultdict
import numpy as np
from scipy import sparse
import torch
from utils import tokenize


class Projection(torch.nn.Module):
    input_dim = 12

    def forward(self, x):
        return torch.tanh(x)


def _step_r2(q, h, U, S, a, b, B, M, C, cap):
    d = B - M
    w = 2 * (d // 10) + (d % 10)
    served = min(q + a, cap)
    v = q + a - served + w
    e = max(0, v - 5)
    qn = v - e
    hn = 3 if e > 0 else max(0, h - 1)
    return qn, hn, U + e, S + M, b, C


def _compile_r2_sent(s, penalty):
    groups = s["groups"]
    opt = s["optional"]
    ports = s["ports"]
    roots = s["roots"]
    tok_h = tokenize(s["text"])
    tok_r = tokenize(s["reference"])

    g_deps = [[], []]
    ref_cb = Counter()
    for d in s["gold"]:
        tok = " ".join(tok_r[d[0] : d[1] + 1]).lower()
        g_deps[d[4]].append((tok, d[2], d[3]))
        if d[2] != "OBS-DP" or d[3] == "Gauge":
            ref_cb[(tok, d[2], d[3], d[4])] += 1

    g_cnt = Counter()
    g_w = {}
    for ri, r in enumerate(roots):
        rk = (" ".join(tok_r[r[0] : r[1] + 1]).lower(), r[2])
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
    pots = np.zeros((3, n), dtype=np.float64)
    v_spans, v_edges, v_facts, v_M, v_C = [], [], [], [], []
    f_weights = dict(g_w)

    for i, vec in enumerate(legal):
        s0 = s1 = s2 = 0.0
        sp, ed = [], []
        deps = [[], []]
        h_cb = Counter()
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
            tok = " ".join(tok_h[a[0] : a[1] + 1]).lower()
            deps[a[4]].append((tok, a[2], a[3]))
            if a[2] != "OBS-DP" or a[3] == "Gauge":
                h_cb[(tok, a[2], a[3], a[4])] += 1
        pots[0, i], pots[1, i], pots[2, i] = s0, s1, s2
        hc = Counter()
        for ri, r in enumerate(roots):
            rk = (" ".join(tok_h[r[0] : r[1] + 1]).lower(), r[2])
            dt = tuple(sorted(deps[ri]))
            fk = (rk, dt)
            f_weights[fk] = 10 if (r[2] == "MEAS" or any(x[1] == "MEAS" for x in dt)) else 1
            hc[fk] += 1
        M = sum(min(c, g_cnt[f]) * g_w[f] for f, c in hc.items() if f in g_cnt)
        C = 1 if any(cnt > ref_cb[k] for k, cnt in h_cb.items()) else 0
        v_spans.append(sp)
        v_edges.append(ed)
        v_facts.append(hc)
        v_M.append(M)
        v_C.append(C)

    c_arr = np.array(v_C, dtype=np.float64)
    probs = np.zeros((3, 2, n), dtype=np.float64)
    cond_mc = {}
    for z in (0, 1, 2):
        for a_val in (0, 1):
            lg = pots[z] - (a_val * float(penalty[z])) * c_arr
            lg -= np.max(lg)
            ex = np.exp(lg)
            pr = ex / np.sum(ex)
            probs[z, a_val] = pr
            mp = defaultdict(float)
            for idx, p in enumerate(pr):
                if p > 0.0:
                    mp[(v_M[idx], v_C[idx])] += float(p)
            cond_mc[(z, a_val)] = list(mp.items())

    return {
        "G": len(groups),
        "B": B,
        "legal": legal,
        "probs": probs,
        "cond_mc": cond_mc,
        "v_spans": v_spans,
        "v_edges": v_edges,
        "v_facts": v_facts,
        "v_M": v_M,
        "v_C": v_C,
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
        all_batches = list(report["history"]) + [report]
        codes = np.array([0], dtype=np.int64)
        state_arr = np.zeros((1, 3, 1), dtype=np.float64)
        state_arr[0, 0, 0] = 1.0
        T = 0
        cur_targets = []
        cur_quota = int(report["quota"])

        for b_idx, batch in enumerate(all_batches):
            is_cur = (b_idx == len(all_batches) - 1)
            initial = np.array(batch["initial"], dtype=np.float64)
            pressure = np.array(batch["pressure"], dtype=np.float64)
            escalation = np.array(batch["escalation"], dtype=np.float64)
            recheck = np.array(batch["recheck"], dtype=np.float64)
            excess = np.array(batch["excess"], dtype=np.float64)
            bridge = np.array(batch["bridge"], dtype=np.float64)
            links = [np.array(m, dtype=np.float64) for m in batch["links"]]
            penalty = batch["penalty"]
            quota = int(batch["quota"])

            for f_idx, (s, cap) in enumerate(zip(batch["sentences"], batch["service"])):
                cs = _compile_r2_sent(s, penalty)
                B = cs["B"]
                T_next = T + B
                K = codes.size

                b_arr = codes & 1
                a_arr = (codes >> 1) & 1
                h_arr = (codes >> 2) & 3
                t3 = codes >> 4
                q_arr = t3 % 6
                U_arr = t3 // 6

                if b_idx == 0 and f_idx == 0:
                    base_mat = np.broadcast_to(initial[None, :], (3, 3))
                elif f_idx == 0:
                    base_mat = initial[None, :] + bridge
                else:
                    base_mat = links[f_idx - 1]

                u_ind = (U_arr >= quota).astype(np.float64)
                add_l = (
                    (q_arr[:, None] / 5.0) * pressure[None, :]
                    + (h_arr[:, None] / 3.0) * escalation[None, :]
                    + a_arr[:, None] * recheck[None, :]
                    + u_ind[:, None] * excess[None, :]
                )
                lg = base_mat[None, :, :] + add_l[:, None, :]
                lg -= np.max(lg, axis=2, keepdims=True)
                ex = np.exp(lg)
                trans = ex / np.sum(ex, axis=2, keepdims=True)

                after_z = np.einsum("kps,kpz->kzs", state_arr, trans, optimize=True)
                mass_kz = np.sum(after_z, axis=2)

                qha_idx = (q_arr * 4 + h_arr) * 2 + a_arr
                qha_z = np.zeros((48, 3), dtype=np.float64)
                for z in (0, 1, 2):
                    qha_z[:, z] = np.bincount(qha_idx, weights=mass_kz[:, z], minlength=48)

                za_marg = np.zeros((3, 2), dtype=np.float64)
                za_marg[:, 0] = np.sum(qha_z[0::2], axis=0)
                za_marg[:, 1] = np.sum(qha_z[1::2], axis=0)

                mc_set = sorted({mc for lst in cs["cond_mc"].values() for (mc, _p) in lst})
                mc_lu = {(z, av, mc[0], mc[1]): p for (z, av), lst in cs["cond_mc"].items() for mc, p in lst}

                n_mc = len(mc_set)
                all_next = np.empty((n_mc, K), dtype=np.int64)
                qa = q_arr + a_arr
                qa_rem = qa - np.minimum(qa, int(cap))
                h_dec = np.maximum(0, h_arr - 1)
                for mi, (M, C) in enumerate(mc_set):
                    d = B - M
                    w_w = 2 * (d // 10) + (d % 10)
                    v = qa_rem + w_w
                    e = np.maximum(0, v - 5)
                    q_n = v - e
                    h_n = np.where(e > 0, 3, h_dec)
                    U_n = U_arr + e
                    all_next[mi] = (((U_n * 6 + q_n) * 4 + h_n) * 2 + b_arr) * 2 + C

                uniq_codes, inv = np.unique(all_next.ravel(), return_inverse=True)
                inv_2d = inv.reshape(n_mc, K)
                K_next = uniq_codes.size
                next_state = np.zeros((K_next, 3, T_next + 1), dtype=np.float64)
                w_s = T + 1
                a_masks = [np.nonzero(a_arr == 0)[0], np.nonzero(a_arr == 1)[0]]

                for mi, (M, C) in enumerate(mc_set):
                    dst_idx = inv_2d[mi]
                    for av in (0, 1):
                        km = a_masks[av]
                        if km.size == 0:
                            continue
                        pv = np.array([mc_lu.get((z, av, M, C), 0.0) for z in (0, 1, 2)], dtype=np.float64)
                        if not np.any(pv > 0.0):
                            continue
                        sc = sparse.csr_matrix(
                            (np.ones(km.size, dtype=np.float64), (dst_idx[km], np.arange(km.size, dtype=np.int64))),
                            shape=(K_next, km.size),
                        )
                        wt = (after_z[km] * pv[None, :, None]).reshape(km.size, 3 * w_s)
                        next_state[:, :, M : M + w_s] += (sc @ wt).reshape(K_next, 3, w_s)

                kmass = np.sum(next_state, axis=(1, 2))
                keep = np.nonzero(kmass > 0.0)[0]
                if keep.size < K_next:
                    uniq_codes = uniq_codes[keep]
                    next_state = next_state[keep]
                    kmass = kmass[keep]

                if is_cur:
                    px = np.tensordot(za_marg, cs["probs"], axes=([0, 1], [0, 1]))
                    p_span, p_edge, p_fact = defaultdict(float), defaultdict(float), defaultdict(float)
                    for idx, pr in enumerate(px):
                        pf = float(pr)
                        if pf <= 0.0:
                            continue
                        for sp in cs["v_spans"][idx]:
                            p_span[sp] += pf
                        for ed in cs["v_edges"][idx]:
                            p_edge[ed] += pf
                        for fk, cnt in cs["v_facts"][idx].items():
                            p_fact[fk] += pf * cnt

                    p_flow = defaultdict(float)
                    for iq in np.nonzero(np.sum(qha_z, axis=1) > 0.0)[0]:
                        qv = int(iq // 8)
                        hv = int((iq % 8) // 2)
                        av = int(iq & 1)
                        for z in (0, 1, 2):
                            w = float(qha_z[iq, z])
                            if w > 0.0:
                                for (M, C), pmc in cs["cond_mc"][(z, av)]:
                                    p_flow[(qv, hv, M, C)] += w * pmc

                    na_n = (uniq_codes >> 1) & 1
                    nt3 = uniq_codes >> 4
                    dc = (nt3 // 6 * 6 + nt3 % 6) * 2 + na_n
                    ud, di = np.unique(dc, return_inverse=True)
                    dm = np.bincount(di, weights=kmass)
                    p_div = {}
                    for dcv, dmv in zip(ud.tolist(), dm.tolist()):
                        t = dcv >> 1
                        p_div[(t % 6, t // 6, dcv & 1)] = dmv

                    cur_targets.append((cs, int(cap), px, dict(p_span), dict(p_edge), dict(p_fact), dict(p_flow), p_div))

                codes = uniq_codes
                state_arr = next_state
                T = T_next

        # Batch-end Breach & Handoff targets
        s_marg = np.sum(state_arr, axis=1)
        na_n = (codes >> 1) & 1
        nh_n = (codes >> 2) & 3
        nU_n = (codes >> 4) // 6
        u_hi = nU_n >= cur_quota
        pb0 = np.sum(s_marg[~u_hi], axis=0) if np.any(~u_hi) else np.zeros(T + 1)
        pb1 = np.sum(s_marg[u_hi], axis=0) if np.any(u_hi) else np.zeros(T + 1)
        cb0, cb1 = np.cumsum(pb0), np.cumsum(pb1)
        p_breach = np.concatenate([cb0 + cb1, cb0, cb1])
        h_hi = nh_n > 0
        p_handoff = np.concatenate([
            np.cumsum(np.sum(s_marg[(h_hi == hf) & (na_n == af)], axis=0) if np.any((h_hi == hf) & (na_n == af)) else np.zeros(T + 1))
            for hf in (False, True) for af in (0, 1)
        ])

        # Sequential field-by-field coupled greedy + 2-pass coordinate descent
        states = [
            (int(l[0]), int(l[1]), int(l[2]), int(l[3]), int(c[0]), int(c[1]))
            for l, c in zip(report["ledger"], report["callbacks"])
        ]
        N = len(cur_targets)
        rows = [[] for _ in range(16)]
        inv16 = 1.0 / 16.0

        for f_idx, (cs, cap, px, p_span, p_edge, p_fact, p_flow, p_div) in enumerate(cur_targets):
            is_last = (f_idx == N - 1)
            order = np.argsort(-px)
            cand_ids = [int(i) for i in order[: min(16, len(order))]]
            seen_mc = {(cs["v_M"][i], cs["v_C"][i]) for i in cand_ids}
            for i in order[16:]:
                mc = (cs["v_M"][int(i)], cs["v_C"][int(i)])
                if mc not in seen_mc:
                    cand_ids.append(int(i))
                    seen_mc.add(mc)

            # Greedy init over rows 0..15
            chosen = [cand_ids[0]] * 16
            q_sp, q_ed, q_fa, q_fl, q_dv = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
            for ri in range(16):
                q, h, U, S, a, b = states[ri]
                best_c, best_sc = cand_ids[0], 1e99
                for cid in cand_ids:
                    M, C = cs["v_M"][cid], cs["v_C"][cid]
                    qn, hn, Un, Sn, an, bn = _step_r2(q, h, U, S, a, b, cs["B"], M, C, cap)
                    ds = sum(((q_sp[sp] - p_span.get(sp, 0.0) + inv16) ** 2 - (q_sp[sp] - p_span.get(sp, 0.0)) ** 2) for sp in cs["v_spans"][cid])
                    ds += sum(((q_ed[ed] - p_edge.get(ed, 0.0) + inv16) ** 2 - (q_ed[ed] - p_edge.get(ed, 0.0)) ** 2) for ed in cs["v_edges"][cid])
                    df = sum(cs["f_weights"][fk] * ((q_fa[fk] - p_fact.get(fk, 0.0) + inv16 * cnt) ** 2 - (q_fa[fk] - p_fact.get(fk, 0.0)) ** 2) for fk, cnt in cs["v_facts"][cid].items())
                    ofl = q_fl[(q, h, M, C)] - p_flow.get((q, h, M, C), 0.0)
                    odv = q_dv[(qn, Un, an)] - p_div.get((qn, Un, an), 0.0)
                    sc = (ds / (2.0 * cs["G"])) / (0.033 ** 2) + (df / float(cs["B"])) / (0.096 ** 2) + ((ofl + inv16) ** 2 - ofl ** 2) / (0.0915 ** 2) + ((odv + inv16) ** 2 - odv ** 2) / (0.116 ** 2)
                    if sc < best_sc:
                        best_sc, best_c = sc, cid
                chosen[ri] = best_c
                M, C = cs["v_M"][best_c], cs["v_C"][best_c]
                qn, hn, Un, Sn, an, bn = _step_r2(q, h, U, S, a, b, cs["B"], M, C, cap)
                for sp in cs["v_spans"][best_c]: q_sp[sp] += inv16
                for ed in cs["v_edges"][best_c]: q_ed[ed] += inv16
                for fk, cnt in cs["v_facts"][best_c].items(): q_fa[fk] += inv16 * cnt
                q_fl[(q, h, M, C)] += inv16
                q_dv[(qn, Un, an)] += inv16

            # 2-pass local coordinate descent
            def eval_loc(cur_ch):
                sp_d, ed_d, fa_d, fl_d, dv_d = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
                ends = []
                for ri in range(16):
                    q, h, U, S, a, b = states[ri]
                    cid = cur_ch[ri]
                    M, C = cs["v_M"][cid], cs["v_C"][cid]
                    qn, hn, Un, Sn, an, bn = _step_r2(q, h, U, S, a, b, cs["B"], M, C, cap)
                    ends.append((hn, Un, Sn, an))
                    for sp in cs["v_spans"][cid]: sp_d[sp] += inv16
                    for ed in cs["v_edges"][cid]: ed_d[ed] += inv16
                    for fk, cnt in cs["v_facts"][cid].items(): fa_d[fk] += inv16 * cnt
                    fl_d[(q, h, M, C)] += inv16
                    dv_d[(qn, Un, an)] += inv16
                ae = (sum((sp_d[k] - p_span.get(k, 0.0)) ** 2 for k in set(sp_d) | set(p_span)) + sum((ed_d[k] - p_edge.get(k, 0.0)) ** 2 for k in set(ed_d) | set(p_edge))) / (2.0 * cs["G"])
                fe = sum(cs["f_weights"][k] * (fa_d[k] - p_fact.get(k, 0.0)) ** 2 for k in set(fa_d) | set(p_fact)) / float(cs["B"])
                fle = sum((fl_d[k] - p_flow.get(k, 0.0)) ** 2 for k in set(fl_d) | set(p_flow))
                dve = sum((dv_d[k] - p_div.get(k, 0.0)) ** 2 for k in set(dv_d) | set(p_div))
                tot = ae / (0.033 ** 2) + fe / (0.096 ** 2) + fle / (0.0915 ** 2) + dve / (0.116 ** 2)
                if is_last:
                    rb = np.zeros((2, T + 1), dtype=np.float64)
                    rh = np.zeros((4, T + 1), dtype=np.float64)
                    for hn, Un, Sn, an in ends:
                        rb[1 if Un >= cur_quota else 0, Sn] += inv16
                        rh[2 * (1 if hn > 0 else 0) + an, Sn] += inv16
                    rc0, rc1 = np.cumsum(rb[0]), np.cumsum(rb[1])
                    r_br = np.concatenate([rc0 + rc1, rc0, rc1])
                    r_ho = np.concatenate([np.cumsum(rh[i]) for i in range(4)])
                    tot += 2.0 * _cdf_loss(p_breach, r_br) + 2.0 * _cdf_loss(p_handoff, r_ho)
                return tot

            cur_v = eval_loc(chosen)
            for _ in range(2):
                imp = False
                for ri in range(16):
                    orig = chosen[ri]
                    best_c = orig
                    for cid in cand_ids:
                        if cid == orig:
                            continue
                        chosen[ri] = cid
                        v = eval_loc(chosen)
                        if v + 1e-12 < cur_v:
                            cur_v, best_c, imp = v, cid, True
                    chosen[ri] = best_c
                if not imp:
                    break

            next_st = []
            for ri in range(16):
                cid = chosen[ri]
                rows[ri].append([int(x) for x in cs["legal"][cid]])
                q, h, U, S, a, b = states[ri]
                next_st.append(_step_r2(q, h, U, S, a, b, cs["B"], cs["v_M"][cid], cs["v_C"][cid], cap))
            states = next_st

        return rows
