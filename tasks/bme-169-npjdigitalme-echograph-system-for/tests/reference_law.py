"""Independent reference implementation of the CONTRACT.md clinical audit,
state transitions, exact target law P, submitted law Q, and all 6 loss metrics.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse

# Always load clean untouched tokenizer/reader from /opt/reader
if "/opt/reader" not in sys.path:
    sys.path.insert(0, "/opt/reader")
import utils as clean_utils  # noqa: E402
import reader as clean_reader  # noqa: E402


CEILINGS: Dict[str, Dict[str, float]] = {
    "Pooled": {
        "Annotation": 0.0330,
        "Fact": 0.0960,
        "Flow": 0.0915,
        "Diversion": 0.1160,
        "Breach": 1.3000,
        "Handoff": 1.2500,
    },
    "pressure": {
        "Annotation": 0.0346,
        "Fact": 0.1025,
        "Flow": 0.1000,
        "Diversion": 0.1210,
        "Breach": 1.3400,
        "Handoff": 1.3050,
    },
    "cascade": {
        "Annotation": 0.0348,
        "Fact": 0.1020,
        "Flow": 0.1050,
        "Diversion": 0.1230,
        "Breach": 1.3400,
        "Handoff": 1.3000,
    },
    "contention": {
        "Annotation": 0.0325,
        "Fact": 0.0925,
        "Flow": 0.0745,
        "Diversion": 0.1090,
        "Breach": 1.2700,
        "Handoff": 1.2450,
    },
    "drift": {
        "Annotation": 0.0344,
        "Fact": 0.0995,
        "Flow": 0.1000,
        "Diversion": 0.1250,
        "Breach": 1.4150,
        "Handoff": 1.2950,
    },
}

AXES = ("Annotation", "Fact", "Flow", "Diversion", "Breach", "Handoff")
PROFILES = ("pressure", "cascade", "contention", "drift")


def fact_weight(fact_key: Tuple[str, str, Tuple[Tuple[str, str, str], ...]]) -> int:
    root_tok, root_label, deps = fact_key
    if root_label == "MEAS":
        return 10
    for _tok, dep_label, _kind in deps:
        if dep_label == "MEAS":
            return 10
    return 1


def extract_facts_from_annotation(ann: Dict[str, Any]) -> Counter:
    entities = ann["entities"]
    roots = [eid for eid, ent in entities.items() if not ent["relations"]]
    deps_by_root: Dict[str, List[Tuple[str, str, str]]] = {eid: [] for eid in roots}
    for eid, ent in entities.items():
        if ent["relations"]:
            tok_l = ent["tokens"].lower()
            lbl = ent["label"]
            for kind, target_id in ent["relations"]:
                if target_id in deps_by_root:
                    deps_by_root[target_id].append((tok_l, lbl, kind))
    counts: Counter = Counter()
    for rid in roots:
        rent = entities[rid]
        deps_sorted = tuple(sorted(deps_by_root[rid]))
        fkey = (rent["tokens"].lower(), rent["label"], deps_sorted)
        counts[fkey] += 1
    return counts


def reference_audit(hyp_ann: Dict[str, Any], ref_ann: Dict[str, Any]) -> List[int]:
    hyp_facts = extract_facts_from_annotation(hyp_ann)
    ref_facts = extract_facts_from_annotation(ref_ann)
    hyp_mass = sum(fact_weight(k) * c for k, c in hyp_facts.items())
    ref_mass = sum(fact_weight(k) * c for k, c in ref_facts.items())
    matched = sum(
        fact_weight(k) * min(c, ref_facts[k])
        for k, c in hyp_facts.items()
        if k in ref_facts
    )
    return [int(matched), int(hyp_mass), int(ref_mass)]


def _span_str(tokens: List[str], first: int, last: int) -> str:
    return " ".join(tokens[first : last + 1]).lower()


class PrecomputedSentence:
    """Precomputed exact choice space, facts, callbacks, and conditional laws P(x|z,a)."""

    def __init__(self, sentence: Dict[str, Any], penalty: List[float]):
        self.sentence = sentence
        self.G = len(sentence["groups"])
        self.roots = sentence["roots"]
        self.groups = sentence["groups"]
        self.optional = sentence["optional"]
        self.ports = sentence["ports"]

        hyp_tokens = clean_utils.tokenize(sentence["text"])
        ref_tokens = clean_utils.tokenize(sentence["reference"])

        # Reference facts and mass B
        ref_deps: List[List[Tuple[str, str, str]]] = [[], []]
        ref_cb: Counter = Counter()
        for first, last, label, kind, dest in sentence["gold"]:
            tok = _span_str(ref_tokens, first, last)
            ref_deps[dest].append((tok, label, kind))
            if label != "OBS-DP" or kind == "Gauge":
                ref_cb[(tok, label, kind, dest)] += 1

        ref_facts: Counter = Counter()
        for r_idx, (r_first, r_last, r_label) in enumerate(self.roots):
            r_tok = _span_str(ref_tokens, r_first, r_last)
            fkey = (r_tok, r_label, tuple(sorted(ref_deps[r_idx])))
            ref_facts[fkey] += 1

        self.ref_facts = ref_facts
        self.ref_cb = ref_cb
        self.B = sum(fact_weight(k) * c for k, c in ref_facts.items())

        # Precompute hypothesis root lower strings and alt metadata
        hyp_root_info = [
            (_span_str(hyp_tokens, r[0], r[1]), r[2], r[0], r[1])
            for r in self.roots
        ]

        alt_meta = []
        for g_idx, group in enumerate(self.groups):
            port = self.ports[g_idx]
            g_alts = []
            for alt in group:
                first, last, label, kind, dest, node, edge = alt
                tok = _span_str(hyp_tokens, first, last)
                r_first, r_last = self.roots[dest][0], self.roots[dest][1]
                cb_key = (tok, label, kind, dest) if (label != "OBS-DP" or kind == "Gauge") else None
                span_key = (first, last, label)
                edge_key = (first, last, r_first, r_last, kind)
                pot = (
                    float(node[0]) + float(edge[0]),
                    float(node[1]) + float(edge[1]),
                    float(node[2]) + float(edge[2]),
                )
                g_alts.append((port, dest, tok, label, kind, cb_key, span_key, edge_key, pot))
            alt_meta.append(g_alts)
        self.alt_meta = alt_meta

        # Enumerate all legal choice vectors via DFS with port-dest conflict pruning
        legal_choices: List[Tuple[int, ...]] = []
        legal_pots: List[Tuple[float, float, float]] = []
        legal_M: List[int] = []
        legal_C: List[int] = []
        legal_spans: List[Tuple[Tuple[int, int, str], ...]] = []
        legal_edges: List[Tuple[Tuple[int, int, int, int, str], ...]] = []
        legal_facts: List[Counter] = []

        G = self.G
        used_ports = set()
        cur_choice = [0] * G

        def dfs(g: int, s0: float, s1: float, s2: float) -> None:
            if g == G:
                # Compute M, C, spans, edges, facts
                h_deps: List[List[Tuple[str, str, str]]] = [[], []]
                h_cb: Counter = Counter()
                spans = []
                edges = []
                for gi, ci in enumerate(cur_choice):
                    if ci == -1:
                        continue
                    _port, dest, tok, label, kind, cb_key, span_key, edge_key, _pot = alt_meta[gi][ci]
                    h_deps[dest].append((tok, label, kind))
                    if cb_key is not None:
                        h_cb[cb_key] += 1
                    spans.append(span_key)
                    edges.append(edge_key)
                h_facts: Counter = Counter()
                for r_idx in (0, 1):
                    r_tok, r_label, _, _ = hyp_root_info[r_idx]
                    fkey = (r_tok, r_label, tuple(sorted(h_deps[r_idx])))
                    h_facts[fkey] += 1
                M = sum(
                    fact_weight(k) * min(c, ref_facts[k])
                    for k, c in h_facts.items()
                    if k in ref_facts
                )
                C = 1 if any(cnt > ref_cb[k] for k, cnt in h_cb.items()) else 0
                legal_choices.append(tuple(cur_choice))
                legal_pots.append((s0, s1, s2))
                legal_M.append(M)
                legal_C.append(C)
                legal_spans.append(tuple(spans))
                legal_edges.append(tuple(edges))
                legal_facts.append(h_facts)
                return

            if self.optional[g]:
                cur_choice[g] = -1
                dfs(g + 1, s0, s1, s2)
            for ci, item in enumerate(alt_meta[g]):
                pd = (item[0], item[1])
                if pd in used_ports:
                    continue
                used_ports.add(pd)
                cur_choice[g] = ci
                p0, p1, p2 = item[8]
                dfs(g + 1, s0 + p0, s1 + p1, s2 + p2)
                used_ports.remove(pd)

        dfs(0, 0.0, 0.0, 0.0)
        if not legal_choices:
            raise ValueError("Sentence has zero legal choice vectors")

        self.choice_to_idx: Dict[Tuple[int, ...], int] = {
            ch: idx for idx, ch in enumerate(legal_choices)
        }
        self.legal_choices = legal_choices
        self.legal_M = legal_M
        self.legal_C = legal_C
        self.legal_spans = legal_spans
        self.legal_edges = legal_edges
        self.legal_facts = legal_facts

        # Precompute P(x | z, a), P(M, C | z, a), and conditional expected counts
        pots_arr = np.array(legal_pots, dtype=np.float64)  # (L, 3)
        c_arr = np.array(legal_C, dtype=np.float64)  # (L,)
        pen = [float(penalty[0]), float(penalty[1]), float(penalty[2])]

        self.cond_mc: Dict[Tuple[int, int], List[Tuple[int, int, float]]] = {}
        self.cond_spans: Dict[Tuple[int, int], Dict[Tuple[int, int, str], float]] = {}
        self.cond_edges: Dict[Tuple[int, int], Dict[Tuple[int, int, int, int, str], float]] = {}
        self.cond_facts: Dict[Tuple[int, int], Dict[Any, float]] = {}

        for z in (0, 1, 2):
            for a in (0, 1):
                logits = pots_arr[:, z] - (a * pen[z]) * c_arr
                m_val = float(np.max(logits))
                ex = np.exp(logits - m_val)
                probs = ex / float(np.sum(ex))

                mc_map: Dict[Tuple[int, int], float] = defaultdict(float)
                sp_map: Dict[Tuple[int, int, str], float] = defaultdict(float)
                ed_map: Dict[Tuple[int, int, int, int, str], float] = defaultdict(float)
                fa_map: Dict[Any, float] = defaultdict(float)

                for idx, pr in enumerate(probs):
                    p_f = float(pr)
                    if p_f == 0.0:
                        continue
                    mc_map[(legal_M[idx], legal_C[idx])] += p_f
                    for sk in legal_spans[idx]:
                        sp_map[sk] += p_f
                    for ek in legal_edges[idx]:
                        ed_map[ek] += p_f
                    for fk, cnt in legal_facts[idx].items():
                        fa_map[fk] += p_f * cnt

                self.cond_mc[(z, a)] = [(m, c, p) for (m, c), p in mc_map.items()]
                self.cond_spans[(z, a)] = dict(sp_map)
                self.cond_edges[(z, a)] = dict(ed_map)
                self.cond_facts[(z, a)] = dict(fa_map)


def step_state(
    q: int,
    h: int,
    U: int,
    S: int,
    a: int,
    b: int,
    B: int,
    M: int,
    C: int,
    service_i: int,
) -> Tuple[int, int, int, int, int, int]:
    d = B - M
    w = 2 * (d // 10) + (d % 10)
    served = min(q + a, service_i)
    v = q + a - served + w
    e = max(0, v - 5)
    q_next = v - e
    h_next = 3 if e > 0 else max(0, h - 1)
    U_next = U + e
    S_next = S + M
    a_next = b
    b_next = C
    return q_next, h_next, U_next, S_next, a_next, b_next


def _softmax3(l0: float, l1: float, l2: float) -> Tuple[float, float, float]:
    m = max(l0, l1, l2)
    e0 = math.exp(l0 - m)
    e1 = math.exp(l1 - m)
    e2 = math.exp(l2 - m)
    s = e0 + e1 + e2
    return e0 / s, e1 / s, e2 / s


def compute_exact_target_P(
    batches: List[Dict[str, Any]],
) -> Tuple[List[List[PrecomputedSentence]], Dict[str, Any]]:
    """Run exact vectorized forward DP for target law P across an entire stream."""
    precomputed: List[List[PrecomputedSentence]] = []
    for batch in batches:
        pen = batch["penalty"]
        precomputed.append([PrecomputedSentence(s, pen) for s in batch["sentences"]])

    field_spans: List[Dict[Any, float]] = []
    field_edges: List[Dict[Any, float]] = []
    field_facts: List[Dict[Any, float]] = []
    field_flow: List[Dict[Tuple[int, int, int, int], float]] = []
    field_diversion: List[Dict[Tuple[int, int, int], float]] = []
    field_G: List[int] = []
    field_B: List[int] = []

    batch_T: List[int] = []
    batch_quota: List[int] = []
    batch_breach_p: List[np.ndarray] = []
    batch_handoff_p: List[np.ndarray] = []

    # Compact vectorized state representation:
    # Packed int64 state code: code = (((U * 6 + q) * 4 + h) * 2 + a) * 2 + b
    # state_arr: float64 array of shape (K, 3, T + 1), axis 1 is z_prev in {0, 1, 2}.
    codes = np.array([0], dtype=np.int64)
    state_arr = np.zeros((1, 3, 1), dtype=np.float64)
    state_arr[0, 0, 0] = 1.0
    T = 0

    for b_idx, batch in enumerate(batches):
        initial = np.array(batch["initial"], dtype=np.float64)
        pressure = np.array(batch["pressure"], dtype=np.float64)
        escalation = np.array(batch["escalation"], dtype=np.float64)
        recheck = np.array(batch["recheck"], dtype=np.float64)
        excess = np.array(batch["excess"], dtype=np.float64)
        bridge = np.array(batch["bridge"], dtype=np.float64)
        links = [np.array(mat, dtype=np.float64) for mat in batch["links"]]
        service = batch["service"]
        quota = int(batch["quota"])

        for f_idx, ps in enumerate(precomputed[b_idx]):
            B = ps.B
            T_next = T + B
            srv_i = int(service[f_idx])
            K = codes.size

            # Unpack codes vectorized
            b_arr = codes & 1
            t1 = codes >> 1
            a_arr = t1 & 1
            t2 = t1 >> 1
            h_arr = t2 & 3
            t3 = t2 >> 2
            q_arr = t3 % 6
            U_arr = t3 // 6

            if b_idx == 0 and f_idx == 0:
                base_mat = np.broadcast_to(initial[None, :], (3, 3))
            elif f_idx == 0:
                base_mat = initial[None, :] + bridge
            else:
                base_mat = links[f_idx - 1]

            u_ind = (U_arr >= quota).astype(np.float64)
            add_logits = (
                (q_arr[:, None] / 5.0) * pressure[None, :]
                + (h_arr[:, None] / 3.0) * escalation[None, :]
                + a_arr[:, None] * recheck[None, :]
                + u_ind[:, None] * excess[None, :]
            )

            logits = base_mat[None, :, :] + add_logits[:, None, :]
            logits -= np.max(logits, axis=2, keepdims=True)
            ex = np.exp(logits)
            trans = ex / np.sum(ex, axis=2, keepdims=True)

            after_z = np.einsum("kps,kpz->kzs", state_arr, trans, optimize=True)
            mass_kz = np.sum(after_z, axis=2)

            # Vectorized (q, h, a) marginals via bincount over 48 slots
            qha_idx = (q_arr * 4 + h_arr) * 2 + a_arr
            qha_z = np.zeros((48, 3), dtype=np.float64)
            for z in (0, 1, 2):
                qha_z[:, z] = np.bincount(qha_idx, weights=mass_kz[:, z], minlength=48)

            za_marg = np.zeros((3, 2), dtype=np.float64)
            za_marg[:, 0] = np.sum(qha_z[0::2], axis=0)
            za_marg[:, 1] = np.sum(qha_z[1::2], axis=0)

            sp_exp: Dict[Any, float] = defaultdict(float)
            ed_exp: Dict[Any, float] = defaultdict(float)
            fa_exp: Dict[Any, float] = defaultdict(float)
            for z in (0, 1, 2):
                for a_val in (0, 1):
                    w = float(za_marg[z, a_val])
                    if w <= 0.0:
                        continue
                    for k, val in ps.cond_spans[(z, a_val)].items():
                        sp_exp[k] += w * val
                    for k, val in ps.cond_edges[(z, a_val)].items():
                        ed_exp[k] += w * val
                    for k, val in ps.cond_facts[(z, a_val)].items():
                        fa_exp[k] += w * val

            flow_p: Dict[Tuple[int, int, int, int], float] = defaultdict(float)
            nz_qha = np.nonzero(np.sum(qha_z, axis=1) > 0.0)[0]
            for idx_qha in nz_qha:
                q_v = int(idx_qha // 8)
                rem = int(idx_qha % 8)
                h_v = rem // 2
                a_v = rem & 1
                row_z = qha_z[idx_qha]
                for z in (0, 1, 2):
                    w = float(row_z[z])
                    if w <= 0.0:
                        continue
                    for M, C, p_mc in ps.cond_mc[(z, a_v)]:
                        flow_p[(q_v, h_v, M, C)] += w * p_mc

            mc_set = sorted({(M, C) for lst in ps.cond_mc.values() for (M, C, _p) in lst})
            mc_prob_lookup: Dict[Tuple[int, int, int, int], float] = {}
            for (z, a_val), lst in ps.cond_mc.items():
                for M, C, p_mc in lst:
                    mc_prob_lookup[(z, a_val, M, C)] = p_mc

            # Compute next packed codes for all (M, C) vectorized in C
            n_mc = len(mc_set)
            all_next_codes = np.empty((n_mc, K), dtype=np.int64)
            qa = q_arr + a_arr
            served = np.minimum(qa, srv_i)
            qa_rem = qa - served
            h_dec = np.maximum(0, h_arr - 1)
            a_n = b_arr

            for m_idx, (M, C) in enumerate(mc_set):
                d = B - M
                w_work = 2 * (d // 10) + (d % 10)
                v = qa_rem + w_work
                e = np.maximum(0, v - 5)
                q_n = v - e
                h_n = np.where(e > 0, 3, h_dec)
                U_n = U_arr + e
                all_next_codes[m_idx] = (((U_n * 6 + q_n) * 4 + h_n) * 2 + a_n) * 2 + C

            uniq_codes, inv = np.unique(all_next_codes.ravel(), return_inverse=True)
            inv_2d = inv.reshape(n_mc, K)
            K_next = uniq_codes.size
            next_state_arr = np.zeros((K_next, 3, T_next + 1), dtype=np.float64)
            width_s = T + 1
            a_masks = [np.nonzero(a_arr == 0)[0], np.nonzero(a_arr == 1)[0]]

            for m_idx, (M, C) in enumerate(mc_set):
                dst_indices = inv_2d[m_idx]
                for a_val in (0, 1):
                    k_mask = a_masks[a_val]
                    n_k = k_mask.size
                    if n_k == 0:
                        continue
                    p_z_vec = np.array(
                        [mc_prob_lookup.get((z, a_val, M, C), 0.0) for z in (0, 1, 2)],
                        dtype=np.float64,
                    )
                    if not np.any(p_z_vec > 0.0):
                        continue
                    dst_sub = dst_indices[k_mask]
                    scatter = sparse.csr_matrix(
                        (np.ones(n_k, dtype=np.float64), (dst_sub, np.arange(n_k, dtype=np.int64))),
                        shape=(K_next, n_k),
                    )
                    weighted = (after_z[k_mask] * p_z_vec[None, :, None]).reshape(n_k, 3 * width_s)
                    accum = (scatter @ weighted).reshape(K_next, 3, width_s)
                    next_state_arr[:, :, M : M + width_s] += accum

            key_mass = np.sum(next_state_arr, axis=(1, 2))
            keep = np.nonzero(key_mass > 0.0)[0]
            if keep.size < K_next:
                uniq_codes = uniq_codes[keep]
                next_state_arr = next_state_arr[keep]
                key_mass = key_mass[keep]

            # Vectorized Diversion P(q', U', a')
            nb_t1 = uniq_codes >> 1
            na_arr = nb_t1 & 1
            nt3 = uniq_codes >> 4
            nq_arr = nt3 % 6
            nU_arr = nt3 // 6
            div_codes = (nU_arr * 6 + nq_arr) * 2 + na_arr
            u_div, d_inv = np.unique(div_codes, return_inverse=True)
            d_mass = np.bincount(d_inv, weights=key_mass)
            div_p: Dict[Tuple[int, int, int], float] = {}
            for dc, dm in zip(u_div.tolist(), d_mass.tolist()):
                a_v = dc & 1
                t = dc >> 1
                div_p[(t % 6, t // 6, a_v)] = dm

            field_spans.append(dict(sp_exp))
            field_edges.append(dict(ed_exp))
            field_facts.append(dict(fa_exp))
            field_flow.append(dict(flow_p))
            field_diversion.append(div_p)
            field_G.append(ps.G)
            field_B.append(B)

            codes = uniq_codes
            state_arr = next_state_arr
            T = T_next

        # Batch-end Breach and Handoff CDFs (fully vectorized)
        s_marg_per_key = np.sum(state_arr, axis=1)  # (K, T+1)
        nb_t1 = codes >> 1
        na_arr = nb_t1 & 1
        nh_arr = (codes >> 2) & 3
        nU_arr = (codes >> 4) // 6

        u_hi = (nU_arr >= quota)
        pmf_b0 = np.sum(s_marg_per_key[~u_hi], axis=0) if np.any(~u_hi) else np.zeros(T + 1, dtype=np.float64)
        pmf_b1 = np.sum(s_marg_per_key[u_hi], axis=0) if np.any(u_hi) else np.zeros(T + 1, dtype=np.float64)
        cdf_b0 = np.cumsum(pmf_b0)
        cdf_b1 = np.cumsum(pmf_b1)
        breach_arr = np.concatenate([cdf_b0 + cdf_b1, cdf_b0, cdf_b1])

        h_hi = (nh_arr > 0)
        ho_parts = []
        for hf in (False, True):
            for af in (0, 1):
                mask = (h_hi == hf) & (na_arr == af)
                pmf_part = np.sum(s_marg_per_key[mask], axis=0) if np.any(mask) else np.zeros(T + 1, dtype=np.float64)
                ho_parts.append(np.cumsum(pmf_part))
        handoff_arr = np.concatenate(ho_parts)

        batch_T.append(T)
        batch_quota.append(quota)
        batch_breach_p.append(breach_arr)
        batch_handoff_p.append(handoff_arr)

    targets = {
        "field_spans": field_spans,
        "field_edges": field_edges,
        "field_facts": field_facts,
        "field_flow": field_flow,
        "field_diversion": field_diversion,
        "field_G": field_G,
        "field_B": field_B,
        "batch_T": batch_T,
        "batch_quota": batch_quota,
        "batch_breach_p": batch_breach_p,
        "batch_handoff_p": batch_handoff_p,
    }
    return precomputed, targets


def excess_brier_error(
    p_dist: Dict[Any, float],
    r_dist: Dict[Any, float],
) -> float:
    keys = set(p_dist.keys()) | set(r_dist.keys())
    p_vals = [float(p_dist.get(k, 0.0)) for k in keys]
    r_vals = [float(r_dist.get(k, 0.0)) for k in keys]

    brier_r = sum((rv - pv) * (rv - pv) for rv, pv in zip(r_vals, p_vals))

    scaled = [16.0 * pv for pv in p_vals]
    floors = [int(math.floor(s)) for s in scaled]
    rem = 16 - sum(floors)
    if rem > 0:
        fracs = [(scaled[i] - floors[i], i) for i in range(len(p_vals))]
        fracs.sort(key=lambda x: x[0], reverse=True)
        for idx in range(rem):
            floors[fracs[idx][1]] += 1
    elif rem < 0:
        fracs = [(scaled[i] - floors[i], i) for i in range(len(p_vals)) if floors[i] > 0]
        fracs.sort(key=lambda x: x[0])
        for idx in range(-rem):
            floors[fracs[idx][1]] -= 1

    brier_min = sum((floors[i] / 16.0 - p_vals[i]) ** 2 for i in range(len(p_vals)))
    err = brier_r - brier_min
    return 0.0 if err < 0.0 else err


def cdf_ratio_loss(p_arr: np.ndarray, r_arr: np.ndarray) -> float:
    a_val = float(np.mean(np.abs(p_arr - r_arr)))
    nearest = np.clip(np.round(16.0 * p_arr), 0.0, 16.0) / 16.0
    f_val = float(np.mean(np.abs(p_arr - nearest)))
    loss = a_val / (0.00050 + f_val)
    return 0.0 if loss < 0.0 else loss


def validate_decode_output(
    rows: Any,
    batch: Dict[str, Any],
    precomputed_batch: List[PrecomputedSentence],
) -> Tuple[bool, str]:
    if type(rows) is not list:
        return False, f"decode returned {type(rows).__name__}, expected list"
    if len(rows) != 16:
        return False, f"decode returned {len(rows)} rows, expected 16"
    N = len(batch["sentences"])
    for r_idx, row in enumerate(rows):
        if type(row) is not list:
            return False, f"row {r_idx} is {type(row).__name__}, expected list"
        if len(row) != N:
            return False, f"row {r_idx} has {len(row)} sentences, expected {N}"
        for f_idx, choices in enumerate(row):
            ps = precomputed_batch[f_idx]
            if type(choices) is not list:
                return False, f"row {r_idx} sent {f_idx} is {type(choices).__name__}, expected list"
            if len(choices) != ps.G:
                return False, f"row {r_idx} sent {f_idx} has {len(choices)} choices, expected {ps.G}"
            for g_idx, c in enumerate(choices):
                if type(c) is not int:
                    return False, f"row {r_idx} sent {f_idx} group {g_idx} has type {type(c).__name__}, expected int"
            if tuple(choices) not in ps.choice_to_idx:
                return False, f"row {r_idx} sent {f_idx} illegal choice vector {choices}"
    return True, ""


def score_stream_submissions(
    batches: List[Dict[str, Any]],
    precomputed: List[List[PrecomputedSentence]],
    targets: Dict[str, Any],
    submitted_batches: List[List[List[List[int]]]],
) -> Dict[str, List[float]]:
    """Simulate Q for the 16 submitted rows and compute per-field / per-batch errors."""
    # Row states: (q, h, U, S, a, b)
    row_states = [(0, 0, 0, 0, 0, 0) for _ in range(16)]

    ann_errs: List[float] = []
    fact_errs: List[float] = []
    flow_errs: List[float] = []
    div_errs: List[float] = []
    breach_losses: List[float] = []
    handoff_losses: List[float] = []

    field_cursor = 0
    for b_idx, batch in enumerate(batches):
        rows = submitted_batches[b_idx]
        service = batch["service"]
        quota = int(batch["quota"])
        for f_idx, ps in enumerate(precomputed[b_idx]):
            srv_i = int(service[f_idx])
            B = ps.B

            q_spans: Dict[Any, float] = defaultdict(float)
            q_edges: Dict[Any, float] = defaultdict(float)
            q_facts: Dict[Any, float] = defaultdict(float)
            q_flow: Dict[Tuple[int, int, int, int], float] = defaultdict(float)
            q_div: Dict[Tuple[int, int, int], float] = defaultdict(float)

            new_states = []
            for r_idx in range(16):
                q, h, U, S, a, b = row_states[r_idx]
                ch = tuple(rows[r_idx][f_idx])
                c_idx = ps.choice_to_idx[ch]
                M = ps.legal_M[c_idx]
                C = ps.legal_C[c_idx]

                for sk in ps.legal_spans[c_idx]:
                    q_spans[sk] += 1.0 / 16.0
                for ek in ps.legal_edges[c_idx]:
                    q_edges[ek] += 1.0 / 16.0
                for fk, cnt in ps.legal_facts[c_idx].items():
                    q_facts[fk] += cnt / 16.0

                q_flow[(q, h, M, C)] += 1.0 / 16.0
                q_n, h_n, U_n, S_n, a_n, b_n = step_state(q, h, U, S, a, b, B, M, C, srv_i)
                q_div[(q_n, U_n, a_n)] += 1.0 / 16.0
                new_states.append((q_n, h_n, U_n, S_n, a_n, b_n))

            row_states = new_states

            # 1. Annotation
            p_sp = targets["field_spans"][field_cursor]
            p_ed = targets["field_edges"][field_cursor]
            sp_keys = set(p_sp.keys()) | set(q_spans.keys())
            ed_keys = set(p_ed.keys()) | set(q_edges.keys())
            sp_sq = sum((q_spans.get(k, 0.0) - p_sp.get(k, 0.0)) ** 2 for k in sp_keys)
            ed_sq = sum((q_edges.get(k, 0.0) - p_ed.get(k, 0.0)) ** 2 for k in ed_keys)
            ann_err = (sp_sq + ed_sq) / (2.0 * ps.G)
            ann_errs.append(0.0 if ann_err < 0.0 else ann_err)

            # 2. Fact
            p_fa = targets["field_facts"][field_cursor]
            fa_keys = set(p_fa.keys()) | set(q_facts.keys())
            fa_sq = sum(
                fact_weight(k) * ((q_facts.get(k, 0.0) - p_fa.get(k, 0.0)) ** 2)
                for k in fa_keys
            )
            fact_err = fa_sq / float(B)
            fact_errs.append(0.0 if fact_err < 0.0 else fact_err)

            # 3. Flow
            flow_errs.append(excess_brier_error(targets["field_flow"][field_cursor], q_flow))

            # 4. Diversion
            div_errs.append(excess_brier_error(targets["field_diversion"][field_cursor], q_div))

            field_cursor += 1

        # Batch end: 5. Breach and 6. Handoff
        T = targets["batch_T"][b_idx]
        q_pmf_b = np.zeros((2, T + 1), dtype=np.float64)
        q_pmf_h = np.zeros((4, T + 1), dtype=np.float64)
        for (_q, h_n, U_n, S_n, a_n, _b_n) in row_states:
            u_flag = 1 if U_n >= quota else 0
            q_pmf_b[u_flag, S_n] += 1.0 / 16.0
            h_flag = 1 if h_n > 0 else 0
            q_pmf_h[2 * h_flag + a_n, S_n] += 1.0 / 16.0

        q_cb0 = np.cumsum(q_pmf_b[0])
        q_cb1 = np.cumsum(q_pmf_b[1])
        q_breach = np.concatenate([q_cb0 + q_cb1, q_cb0, q_cb1])
        q_handoff = np.concatenate([np.cumsum(q_pmf_h[i]) for i in range(4)])

        breach_losses.append(cdf_ratio_loss(targets["batch_breach_p"][b_idx], q_breach))
        handoff_losses.append(cdf_ratio_loss(targets["batch_handoff_p"][b_idx], q_handoff))

    return {
        "Annotation": ann_errs,
        "Fact": fact_errs,
        "Flow": flow_errs,
        "Diversion": div_errs,
        "Breach": breach_losses,
        "Handoff": handoff_losses,
    }


def aggregate_metrics(accum: Dict[str, List[float]]) -> Dict[str, float]:
    return {
        "Annotation": math.sqrt(float(np.mean(accum["Annotation"]))),
        "Fact": math.sqrt(float(np.mean(accum["Fact"]))),
        "Flow": math.sqrt(float(np.mean(accum["Flow"]))),
        "Diversion": math.sqrt(float(np.mean(accum["Diversion"]))),
        "Breach": float(np.mean(accum["Breach"])),
        "Handoff": float(np.mean(accum["Handoff"])),
    }
