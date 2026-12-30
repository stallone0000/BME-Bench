"""Independent reference scoring engine, exact target law P, and 6-axis evaluator.

Implemented strictly from CONTRACT.md using float64 arithmetic.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Import clean tokenizer from /opt/reader if available, fallback to local utils
import importlib.util
import os


def _load_clean_utils():
    for path in ("/opt/reader/utils.py", "/workspace/utils.py"):
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("_clean_utils", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError("Could not locate clean utils.py")


_CLEAN_UTILS = _load_clean_utils()
tokenize = _CLEAN_UTILS.tokenize

VALID_LABELS = frozenset({"ANAT", "MEAS", "OBS-DP", "OBS-DA", "OBS-UC"})
VALID_KINDS = frozenset({"Modify", "Gauge", "Located_at", "Suggestive_of"})


def extract_facts_from_annotation(annotation: dict) -> Tuple[Counter, Dict[tuple, int]]:
    """Extract fact multiset and weights from an annotation dictionary."""
    entities = annotation["entities"]
    roots: List[str] = []
    deps_by_root: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

    for eid, ent in entities.items():
        rels = ent["relations"]
        if not rels:
            roots.append(eid)
        else:
            tok_lower = ent["tokens"].lower()
            lbl = ent["label"]
            for kind, target_id in rels:
                deps_by_root[target_id].append((tok_lower, lbl, kind))

    counts: Counter = Counter()
    weights: Dict[tuple, int] = {}
    for rid in roots:
        rent = entities[rid]
        r_tok = rent["tokens"].lower()
        r_lbl = rent["label"]
        dep_tuple = tuple(sorted(deps_by_root.get(rid, ())))
        fact = ((r_tok, r_lbl), dep_tuple)
        has_meas = (r_lbl == "MEAS") or any(d[1] == "MEAS" for d in dep_tuple)
        weights[fact] = 10 if has_meas else 1
        counts[fact] += 1

    return counts, weights


def reference_audit(hyp_annotation: dict, ref_annotation: dict) -> List[int]:
    """Exact reference implementation of compute_reward(..., 'audit')."""
    hyp_counts, hyp_weights = extract_facts_from_annotation(hyp_annotation)
    ref_counts, ref_weights = extract_facts_from_annotation(ref_annotation)

    hyp_mass = sum(c * hyp_weights[f] for f, c in hyp_counts.items())
    ref_mass = sum(c * ref_weights[f] for f, c in ref_counts.items())
    matched_mass = sum(
        min(c, ref_counts[f]) * hyp_weights[f]
        for f, c in hyp_counts.items()
        if f in ref_counts
    )
    return [int(matched_mass), int(hyp_mass), int(ref_mass)]


def facts_from_sentence_selection(
    tokens: Sequence[str],
    roots: Sequence[Sequence],
    satellites: Sequence[Sequence],
) -> Tuple[Counter, Dict[tuple, int]]:
    """Directly compute fact multiset and weights from tokenized sentence & satellites."""
    deps_by_root: List[List[Tuple[str, str, str]]] = [[] for _ in range(len(roots))]
    for sat in satellites:
        first, last, label, kind, dest = sat[0], sat[1], sat[2], sat[3], sat[4]
        dep_tok = " ".join(tokens[first : last + 1]).lower()
        deps_by_root[dest].append((dep_tok, label, kind))

    counts: Counter = Counter()
    weights: Dict[tuple, int] = {}
    for r_idx, root in enumerate(roots):
        r_first, r_last, r_lbl = root[0], root[1], root[2]
        r_tok = " ".join(tokens[r_first : r_last + 1]).lower()
        dep_tuple = tuple(sorted(deps_by_root[r_idx]))
        fact = ((r_tok, r_lbl), dep_tuple)
        has_meas = (r_lbl == "MEAS") or any(d[1] == "MEAS" for d in dep_tuple)
        weights[fact] = 10 if has_meas else 1
        counts[fact] += 1

    return counts, weights


def matched_mass_from_facts(
    hyp_counts: Counter,
    hyp_weights: Dict[tuple, int],
    ref_counts: Counter,
) -> int:
    return int(
        sum(
            min(c, ref_counts[f]) * hyp_weights[f]
            for f, c in hyp_counts.items()
            if f in ref_counts
        )
    )


def step_state(q: int, h: int, U: int, S: int, M: int, B: int, cap: int) -> Tuple[int, int, int, int]:
    """Exact state transition from CONTRACT.md."""
    d = B - M
    w = 2 * (d // 10) + (d % 10)
    v = max(0, q - cap) + w
    e = max(0, v - 5)
    q_next = v - e
    h_next = 3 if e > 0 else max(0, h - 1)
    U_next = U + e
    S_next = S + M
    return q_next, h_next, U_next, S_next


def _softmax3(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits - m)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def enumerate_legal_choices(sentence: dict) -> List[Tuple[int, ...]]:
    """Enumerate all legal choice vectors for a sentence."""
    groups = sentence["groups"]
    optional = sentence["optional"]
    ports = sentence["ports"]
    G = len(groups)

    domains = []
    for g in range(G):
        opts = list(range(len(groups[g])))
        if optional[g]:
            opts.append(-1)
        domains.append(opts)

    legal: List[Tuple[int, ...]] = []
    for vec in itertools.product(*domains):
        used = set()
        ok = True
        for g, c in enumerate(vec):
            if c == -1:
                continue
            key = (ports[g], groups[g][c][4])
            if key in used:
                ok = False
                break
            used.add(key)
        if ok:
            legal.append(vec)
    return legal


def validate_choice_vector(sentence: dict, choices: object) -> Tuple[bool, str]:
    """Strictly validate type, length, index range, optionality, and port uniqueness."""
    if type(choices) is not list:
        return False, f"choices must be list, got {type(choices).__name__}"
    groups = sentence["groups"]
    optional = sentence["optional"]
    ports = sentence["ports"]
    G = len(groups)
    if len(choices) != G:
        return False, f"choices length {len(choices)} != G={G}"
    used = set()
    for g, c in enumerate(choices):
        if type(c) is not int:
            return False, f"choice[{g}] must be ordinary Python int, got {type(c).__name__}"
        if c == -1:
            if not optional[g]:
                return False, f"group {g} is not optional but got -1"
            continue
        if c < 0 or c >= len(groups[g]):
            return False, f"choice[{g}]={c} out of range [0, {len(groups[g]) - 1}]"
        key = (ports[g], groups[g][c][4])
        if key in used:
            return False, f"duplicate (port, dest)={key} in sentence"
        used.add(key)
    return True, ""


@dataclass
class CompiledSentence:
    G: int
    B: int
    tok_hyp: List[str]
    roots: List[List]
    groups: List[List[List]]
    gold_counts: Counter
    gold_weights: Dict[tuple, int]
    span_cond: List[Dict[tuple, float]]
    edge_cond: List[Dict[tuple, float]]
    fact_cond: List[Dict[tuple, float]]
    fact_weights: Dict[tuple, int]
    mass_cond: List[Dict[int, float]]
    possible_masses: List[int]
    num_legal: int


def compile_sentence(sentence: dict) -> CompiledSentence:
    tok_hyp = tokenize(sentence["text"])
    tok_ref = tokenize(sentence["reference"])
    roots = sentence["roots"]
    groups = sentence["groups"]
    gold = sentence["gold"]

    gold_counts, gold_weights = facts_from_sentence_selection(tok_ref, roots, gold)
    B = sum(c * gold_weights[f] for f, c in gold_counts.items())

    legal = enumerate_legal_choices(sentence)
    if not legal:
        raise ValueError("Sentence has zero legal choice vectors")

    n_legal = len(legal)
    scores = np.zeros((3, n_legal), dtype=np.float64)
    vec_spans: List[List[tuple]] = []
    vec_edges: List[List[tuple]] = []
    vec_facts: List[Counter] = []
    vec_masses: List[int] = []
    all_fact_weights: Dict[tuple, int] = dict(gold_weights)

    for idx, vec in enumerate(legal):
        s0 = s1 = s2 = 0.0
        sats = []
        spans = []
        edges = []
        for g, c in enumerate(vec):
            if c == -1:
                continue
            alt = groups[g][c]
            sats.append(alt)
            node_p = alt[5]
            edge_p = alt[6]
            s0 += node_p[0] + edge_p[0]
            s1 += node_p[1] + edge_p[1]
            s2 += node_p[2] + edge_p[2]
            spans.append((alt[0], alt[1], alt[2]))
            r = roots[alt[4]]
            edges.append((alt[0], alt[1], r[0], r[1], alt[3]))
        scores[0, idx] = s0
        scores[1, idx] = s1
        scores[2, idx] = s2
        f_counts, f_weights = facts_from_sentence_selection(tok_hyp, roots, sats)
        all_fact_weights.update(f_weights)
        M = matched_mass_from_facts(f_counts, f_weights, gold_counts)
        vec_spans.append(spans)
        vec_edges.append(edges)
        vec_facts.append(f_counts)
        vec_masses.append(M)

    probs = _softmax3(scores)  # shape (3, n_legal)

    span_cond: List[Dict[tuple, float]] = [defaultdict(float) for _ in range(3)]
    edge_cond: List[Dict[tuple, float]] = [defaultdict(float) for _ in range(3)]
    fact_cond: List[Dict[tuple, float]] = [defaultdict(float) for _ in range(3)]
    mass_cond: List[Dict[int, float]] = [defaultdict(float) for _ in range(3)]

    for idx in range(n_legal):
        p0 = float(probs[0, idx])
        p1 = float(probs[1, idx])
        p2 = float(probs[2, idx])
        for sp in vec_spans[idx]:
            span_cond[0][sp] += p0
            span_cond[1][sp] += p1
            span_cond[2][sp] += p2
        for ed in vec_edges[idx]:
            edge_cond[0][ed] += p0
            edge_cond[1][ed] += p1
            edge_cond[2][ed] += p2
        for fk, cnt in vec_facts[idx].items():
            fact_cond[0][fk] += p0 * cnt
            fact_cond[1][fk] += p1 * cnt
            fact_cond[2][fk] += p2 * cnt
        m = vec_masses[idx]
        mass_cond[0][m] += p0
        mass_cond[1][m] += p1
        mass_cond[2][m] += p2

    possible_masses = sorted(set(vec_masses))
    return CompiledSentence(
        G=len(groups),
        B=B,
        tok_hyp=tok_hyp,
        roots=roots,
        groups=groups,
        gold_counts=gold_counts,
        gold_weights=gold_weights,
        span_cond=[dict(d) for d in span_cond],
        edge_cond=[dict(d) for d in edge_cond],
        fact_cond=[dict(d) for d in fact_cond],
        fact_weights=all_fact_weights,
        mass_cond=[dict(d) for d in mass_cond],
        possible_masses=possible_masses,
        num_legal=n_legal,
    )


def evaluate_choice_details(cs: CompiledSentence, choices: Sequence[int]) -> Tuple[List[tuple], List[tuple], Counter, int]:
    """Return (spans, edges, fact_counts, matched_mass) for one legal choice vector."""
    sats = []
    spans = []
    edges = []
    for g, c in enumerate(choices):
        if c == -1:
            continue
        alt = cs.groups[g][c]
        sats.append(alt)
        spans.append((alt[0], alt[1], alt[2]))
        r = cs.roots[alt[4]]
        edges.append((alt[0], alt[1], r[0], r[1], alt[3]))
    f_counts, f_weights = facts_from_sentence_selection(cs.tok_hyp, cs.roots, sats)
    M = matched_mass_from_facts(f_counts, f_weights, cs.gold_counts)
    return spans, edges, f_counts, M


@dataclass
class FieldTarget:
    cs: CompiledSentence
    cap: int
    p_span: Dict[tuple, float]
    p_edge: Dict[tuple, float]
    p_fact: Dict[tuple, float]
    p_flow: Dict[Tuple[int, int, int], float]
    p_div: Dict[Tuple[int, int], float]


@dataclass
class BatchTarget:
    T: int
    p_prefix: np.ndarray      # shape (T,), P(S' <= k) for k=0..T-1
    p_escalation: np.ndarray  # shape (2*(T+1),), P(S' <= k, 1[h'>0]==b) for b in {0,1}, k=0..T
    p_h_pos: float


@dataclass
class StreamTarget:
    field_targets: List[List[FieldTarget]]  # [batch_idx][field_idx]
    batch_targets: List[BatchTarget]        # [batch_idx]


def compute_exact_stream_target(batches: Sequence[dict]) -> StreamTarget:
    """Compute exact target law P across an entire multi-batch stream in float64."""
    q_grid = np.arange(6, dtype=np.float64) / 5.0  # (6,)
    h_grid = np.arange(4, dtype=np.float64) / 3.0  # (4,)

    # Pre-compile all sentences and find exact upper bounds on U and S
    compiled_batches = [[compile_sentence(s) for s in b["sentences"]] for b in batches]
    total_fields = sum(len(cb) for cb in compiled_batches)
    max_U_bound = 4 * total_fields + 1
    max_S_bound = sum(cs.B for cb in compiled_batches for cs in cb) + 1

    post_U = None  # shape (3, 6, 4, cur_U_len)
    post_S = None  # shape (3, 6, 4, cur_S_len)
    cur_U_max = 0
    cur_S_max = 0
    cum_T = 0

    all_field_targets: List[List[FieldTarget]] = []
    all_batch_targets: List[BatchTarget] = []

    for b_idx, (batch, c_sents) in enumerate(zip(batches, compiled_batches)):
        initial = np.asarray(batch["initial"], dtype=np.float64)
        pressure = np.asarray(batch["pressure"], dtype=np.float64)
        escalation = np.asarray(batch["escalation"], dtype=np.float64)
        bridge = np.asarray(batch["bridge"], dtype=np.float64)
        links = [np.asarray(mat, dtype=np.float64) for mat in batch["links"]]
        service = batch["service"]

        # Precompute pressure+escalation term: shape (6, 4, 3)
        qh_bias = (
            q_grid[:, None, None] * pressure[None, None, :]
            + h_grid[None, :, None] * escalation[None, None, :]
        )

        batch_field_targets: List[FieldTarget] = []

        for f_idx, (cs, cap) in enumerate(zip(c_sents, service)):
            cum_T += cs.B
            if b_idx == 0 and f_idx == 0:
                logits = initial + qh_bias[0, 0]  # q=0, h=0 -> bias is 0
                pz0 = _softmax3(logits)
                pre_U = np.zeros((3, 6, 4, 1), dtype=np.float64)
                pre_S = np.zeros((3, 6, 4, 1), dtype=np.float64)
                pre_U[:, 0, 0, 0] = pz0
                pre_S[:, 0, 0, 0] = pz0
            else:
                if f_idx == 0:
                    base = bridge + initial[None, :]  # (3, 3): [a, b]
                else:
                    base = links[f_idx - 1]  # (3, 3): [a, b]
                # trans_logits[q, h, a, b] = base[a, b] + qh_bias[q, h, b]
                trans_logits = base[None, None, :, :] + qh_bias[:, :, None, :]
                T_mat = _softmax3(trans_logits)  # (6, 4, 3, 3)
                # pre_U[b, q, h, u] = sum_a post_U[a, q, h, u] * T_mat[q, h, a, b]
                pre_U = np.einsum("aqhu,qhab->bqhu", post_U, T_mat, optimize=True)
                pre_S = np.einsum("aqhs,qhab->bqhs", post_S, T_mat, optimize=True)

            # Marginal mode distribution
            pz = pre_U.sum(axis=(1, 2, 3))  # (3,)
            pzqh = pre_U.sum(axis=3)        # (3, 6, 4)

            p_span: Dict[tuple, float] = defaultdict(float)
            p_edge: Dict[tuple, float] = defaultdict(float)
            p_fact: Dict[tuple, float] = defaultdict(float)
            for m_mode in range(3):
                pm = float(pz[m_mode])
                if pm == 0.0:
                    continue
                for k, v in cs.span_cond[m_mode].items():
                    p_span[k] += pm * v
                for k, v in cs.edge_cond[m_mode].items():
                    p_edge[k] += pm * v
                for k, v in cs.fact_cond[m_mode].items():
                    p_fact[k] += pm * v

            p_flow: Dict[Tuple[int, int, int], float] = {}
            # Compute max new e and M for allocation
            max_e = 0
            max_M = max(cs.possible_masses)
            for M in cs.possible_masses:
                d = cs.B - M
                w = 2 * (d // 10) + (d % 10)
                e_top = max(0, max(0, 5 - cap) + w - 5)
                if e_top > max_e:
                    max_e = e_top

            next_U_max = cur_U_max + max_e
            next_S_max = cur_S_max + max_M
            post_U = np.zeros((3, 6, 4, next_U_max + 1), dtype=np.float64)
            post_S = np.zeros((3, 6, 4, next_S_max + 1), dtype=np.float64)

            u_len = pre_U.shape[3]
            s_len = pre_S.shape[3]

            for M in cs.possible_masses:
                pm_vec = np.array(
                    [cs.mass_cond[0].get(M, 0.0), cs.mass_cond[1].get(M, 0.0), cs.mass_cond[2].get(M, 0.0)],
                    dtype=np.float64,
                )  # (3,)
                # Flow P(q, h, M)
                qh_M = np.tensordot(pm_vec, pzqh, axes=(0, 0))  # (6, 4)
                for q in range(6):
                    for h in range(4):
                        val = float(qh_M[q, h])
                        if val > 0.0:
                            p_flow[(q, h, M)] = val

                d = cs.B - M
                w = 2 * (d // 10) + (d % 10)
                for q in range(6):
                    v = max(0, q - cap) + w
                    e = max(0, v - 5)
                    q_next = v - e
                    for h in range(4):
                        h_next = 3 if e > 0 else max(0, h - 1)
                        # Vectorized over mode b and u/s
                        post_U[:, q_next, h_next, e : e + u_len] += (
                            pre_U[:, q, h, :] * pm_vec[:, None]
                        )
                        post_S[:, q_next, h_next, M : M + s_len] += (
                            pre_S[:, q, h, :] * pm_vec[:, None]
                        )

            cur_U_max = next_U_max
            cur_S_max = next_S_max

            # Diversion P(q', U')
            qu_mat = post_U.sum(axis=(0, 2))  # (6, cur_U_max+1)
            p_div: Dict[Tuple[int, int], float] = {}
            nz_q, nz_u = np.nonzero(qu_mat > 0.0)
            for q_i, u_i in zip(nz_q.tolist(), nz_u.tolist()):
                p_div[(q_i, u_i)] = float(qu_mat[q_i, u_i])

            batch_field_targets.append(
                FieldTarget(
                    cs=cs,
                    cap=cap,
                    p_span=dict(p_span),
                    p_edge=dict(p_edge),
                    p_fact=dict(p_fact),
                    p_flow=p_flow,
                    p_div=p_div,
                )
            )

        all_field_targets.append(batch_field_targets)

        # Batch-end Prefix & Escalation arrays
        p_S_h0 = np.zeros(cum_T + 1, dtype=np.float64)
        p_S_h1 = np.zeros(cum_T + 1, dtype=np.float64)
        s_avail = min(cum_T + 1, post_S.shape[3])
        p_S_h0[:s_avail] = post_S[:, :, 0, :s_avail].sum(axis=(0, 1))
        p_S_h1[:s_avail] = post_S[:, :, 1:, :s_avail].sum(axis=(0, 1, 2))
        p_S_total = p_S_h0 + p_S_h1

        p_prefix = np.cumsum(p_S_total)[:cum_T]
        p_esc = np.concatenate([np.cumsum(p_S_h0)[: cum_T + 1], np.cumsum(p_S_h1)[: cum_T + 1]])
        p_h_pos = float(p_S_h1.sum())

        all_batch_targets.append(
            BatchTarget(
                T=cum_T,
                p_prefix=p_prefix,
                p_escalation=p_esc,
                p_h_pos=p_h_pos,
            )
        )

    return StreamTarget(field_targets=all_field_targets, batch_targets=all_batch_targets)


def _cdf_scaled_loss(p: np.ndarray, r: np.ndarray) -> float:
    A = float(np.mean(np.abs(p - r)))
    # min over j=0..16 of |p - j/16|
    p_clip = np.clip(p, 0.0, 1.0)
    j = np.rint(16.0 * p_clip)
    F = float(np.mean(np.abs(p_clip - j / 16.0)))
    return A / (0.00050 + F)


class LossAccumulator:
    """Accumulates field-level squared errors and batch-level CDF losses."""

    def __init__(self) -> None:
        self.ann_sq: List[float] = []
        self.fact_sq: List[float] = []
        self.flow_sq: List[float] = []
        self.div_sq: List[float] = []
        self.pref_losses: List[float] = []
        self.esc_losses: List[float] = []

    def extend(self, other: "LossAccumulator") -> None:
        self.ann_sq.extend(other.ann_sq)
        self.fact_sq.extend(other.fact_sq)
        self.flow_sq.extend(other.flow_sq)
        self.div_sq.extend(other.div_sq)
        self.pref_losses.extend(other.pref_losses)
        self.esc_losses.extend(other.esc_losses)

    def summarize(self) -> Dict[str, float]:
        return {
            "Annotation": float(math.sqrt(float(np.mean(self.ann_sq)))),
            "Fact": float(math.sqrt(float(np.mean(self.fact_sq)))),
            "Flow": float(math.sqrt(float(np.mean(self.flow_sq)))),
            "Diversion": float(math.sqrt(float(np.mean(self.div_sq)))),
            "Prefix": float(np.mean(self.pref_losses)),
            "Escalation": float(np.mean(self.esc_losses)),
        }


def evaluate_batch_commit(
    batch_rows: Sequence[Sequence[Sequence[int]]],
    ledger: List[List[int]],
    field_targets: Sequence[FieldTarget],
    batch_target: BatchTarget,
    acc: LossAccumulator,
) -> List[List[int]]:
    """Advance the 16-row ledger across one batch and record all 6 losses."""
    cur_ledger = [list(st) for st in ledger]
    N = len(field_targets)
    inv16 = 1.0 / 16.0

    for f_idx in range(N):
        ft = field_targets[f_idx]
        cs = ft.cs
        cap = ft.cap

        q_span: Dict[tuple, float] = defaultdict(float)
        q_edge: Dict[tuple, float] = defaultdict(float)
        q_fact: Dict[tuple, float] = defaultdict(float)
        q_flow: Dict[Tuple[int, int, int], float] = defaultdict(float)
        q_div: Dict[Tuple[int, int], float] = defaultdict(float)

        for r_idx in range(16):
            q, h, U, S = cur_ledger[r_idx]
            choices = batch_rows[r_idx][f_idx]
            spans, edges, f_counts, M = evaluate_choice_details(cs, choices)

            for sp in spans:
                q_span[sp] += inv16
            for ed in edges:
                q_edge[ed] += inv16
            for fk, cnt in f_counts.items():
                q_fact[fk] += inv16 * cnt
            q_flow[(q, h, M)] += inv16

            q_n, h_n, U_n, S_n = step_state(q, h, U, S, M, cs.B, cap)
            cur_ledger[r_idx] = [q_n, h_n, U_n, S_n]
            q_div[(q_n, U_n)] += inv16

        # 1. Annotation
        span_keys = set(ft.p_span.keys()) | set(q_span.keys())
        edge_keys = set(ft.p_edge.keys()) | set(q_edge.keys())
        span_err = sum((q_span.get(k, 0.0) - ft.p_span.get(k, 0.0)) ** 2 for k in span_keys)
        edge_err = sum((q_edge.get(k, 0.0) - ft.p_edge.get(k, 0.0)) ** 2 for k in edge_keys)
        acc.ann_sq.append((span_err + edge_err) / (2.0 * cs.G))

        # 2. Fact
        fact_keys = set(ft.p_fact.keys()) | set(q_fact.keys())
        fact_err = 0.0
        for k in fact_keys:
            w = cs.fact_weights[k]
            d = q_fact.get(k, 0.0) - ft.p_fact.get(k, 0.0)
            fact_err += w * (d * d)
        acc.fact_sq.append(fact_err / float(cs.B))

        # 3. Flow
        flow_keys = set(ft.p_flow.keys()) | set(q_flow.keys())
        flow_err = sum((q_flow.get(k, 0.0) - ft.p_flow.get(k, 0.0)) ** 2 for k in flow_keys)
        acc.flow_sq.append(flow_err)

        # 4. Diversion
        div_keys = set(ft.p_div.keys()) | set(q_div.keys())
        div_err = sum((q_div.get(k, 0.0) - ft.p_div.get(k, 0.0)) ** 2 for k in div_keys)
        acc.div_sq.append(div_err)

    # Batch-end 5. Prefix and 6. Escalation
    T = batch_target.T
    r_S_h0 = np.zeros(T + 1, dtype=np.float64)
    r_S_h1 = np.zeros(T + 1, dtype=np.float64)
    for _, h_n, _, S_n in cur_ledger:
        if h_n > 0:
            r_S_h1[S_n] += inv16
        else:
            r_S_h0[S_n] += inv16
    r_S_total = r_S_h0 + r_S_h1
    r_prefix = np.cumsum(r_S_total)[:T]
    r_esc = np.concatenate([np.cumsum(r_S_h0)[: T + 1], np.cumsum(r_S_h1)[: T + 1]])

    acc.pref_losses.append(_cdf_scaled_loss(batch_target.p_prefix, r_prefix))
    acc.esc_losses.append(_cdf_scaled_loss(batch_target.p_escalation, r_esc))

    return cur_ledger


POOLED_CEILINGS = {
    "Annotation": 0.0370,
    "Fact": 0.1345,
    "Flow": 0.1150,
    "Diversion": 0.1375,
    "Prefix": 1.215,
    "Escalation": 1.230,
}

REGIME_CEILINGS = {
    "Annotation": 0.0378,
    "Fact": 0.1370,
    "Flow": 0.1185,
    "Diversion": 0.1410,
    "Prefix": 1.240,
    "Escalation": 1.260,
}
