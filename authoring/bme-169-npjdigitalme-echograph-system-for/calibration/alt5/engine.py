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


def flagged(tokens, satellites):
    """Review additions by literal span content and destination slot."""
    return Counter((" ".join(tokens[i:j+1]).lower(), lbl, rel, dst)
                   for i,j,lbl,rel,dst,*_ in satellites
                   if lbl != "OBS-DP" or rel == "Gauge")


def step_state(state, M, C, B, cap):
    q,h,U,S,a,b = state
    w = (B-M)%10 + 2*((B-M)//10)
    served = min(q+a, cap)
    v = q+a-served+w
    e = max(0,v-5)
    return [v-e, 3 if e else max(0,h-1), U+e, S+M, b, C]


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
    approved: Counter
    fact_weights: dict
    observations: list
    scores: np.ndarray
    events: np.ndarray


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
    events = []
    approved = flagged(tok_ref, gold)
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
        events.append((M, int(bool(flagged(tok_hyp, sats) - approved))))

    return CompiledSentence(len(groups),B,tok_hyp,roots,groups,gold_counts,gold_weights,
                            approved,all_fact_weights,list(zip(vec_spans,vec_edges,vec_facts)),
                            scores,np.array(events))


def evaluate_choice_details(cs, choices):
    sats = [g[c] for g,c in zip(cs.groups, choices) if c >= 0]
    spans = [tuple(t[:3]) for t in sats]
    edges = [(i,j,*cs.roots[d][:2],kind) for i,j,_,kind,d,*_ in sats]
    facts, wt = facts_from_sentence_selection(cs.tok_hyp, cs.roots, sats)
    M = matched_mass_from_facts(facts, wt, cs.gold_counts)
    C = int(bool(flagged(cs.tok_hyp,sats) - cs.approved))
    return spans, edges, facts, M, C


@dataclass
class FieldTarget:
    cs: CompiledSentence
    cap: int
    p_span: dict
    p_edge: dict
    p_fact: dict
    p_flow: dict
    p_div: dict


@dataclass
class BatchTarget:
    T: int
    quota: int
    breach: np.ndarray
    handoff: np.ndarray


@dataclass
class StreamTarget:
    field_targets: list
    batch_targets: list


def compute_exact_stream_target(batches):
    # Rows index reachable (U,q,h,a,b). Last two dimensions carry mode and S.
    from scipy.sparse import csr_matrix
    states = np.array([0])
    law = np.array([[[1.],[0.],[0.]]])
    fields, checkpoints = [], []
    T = 0
    for batch in batches:
        fs = []
        quota = batch['quota']
        for i, sentence in enumerate(batch['sentences']):
            cs = compile_sentence(sentence)
            cap = batch['service'][i]
            U,q,h,a,b = np.unravel_index(states,(101,6,4,2,2))
            if i:
                base = batch['links'][i-1]
            elif fields:
                base = np.add(batch['initial'], batch['bridge'])
            else:
                base = np.tile(batch['initial'],(3,1))
            bias = (np.outer(q/5,batch['pressure']) + np.outer(h/3,batch['escalation'])
                    + np.outer(a,batch['recheck']) + np.outer(U>=quota,batch['excess']))
            kernel = _softmax3(base + bias[:,None,:])
            routed = kernel.transpose(0,2,1) @ law
            mode = routed.sum(axis=2)
            emission = _softmax3(cs.scores[None,:,:] -
                np.einsum('a,z,x->azx',[0,1],batch['penalty'],cs.events[:,1]))
            joint = np.vstack([mode[a==due].sum(0) for due in range(2)])
            probs = joint.ravel() @ emission.reshape(6,-1)
            spans,edges,facts = defaultdict(float),defaultdict(float),defaultdict(float)
            for (ss,ee,ff),p in zip(cs.observations,probs):
                for k in ss: spans[k]+=p
                for k in ee: edges[k]+=p
                for k,c in ff.items(): facts[k]+=c*p
            flow,div = {},{}
            # Group vectors only after computing the state-specific normalizers.
            events, idx = np.unique(cs.events,axis=0,return_inverse=True)
            idx = idx.ravel()
            jumps, dest = [], []
            for j,(M,C) in enumerate(events):
                cond = emission[:,:,idx==j].sum(2)[a]
                mass = (mode*cond).sum(1)
                hist = np.bincount(q*4+h,weights=mass)
                for k in np.flatnonzero(hist):
                    flow[(k//4,k%4,M,C)] = hist[k]
                d = cs.B-M
                v = np.maximum(q+a-cap,0)+d%10+2*(d//10)
                e = np.maximum(0,v-5)
                hn = np.where(e>0,3,np.maximum(h-1,0))
                dest.append(96*(U+e)+16*(v-e)+4*hn+2*b+C)
                jumps.append((M,cond))
            states, scatter = np.unique(np.stack(dest),return_inverse=True)
            scatter = scatter.reshape(len(jumps),-1)
            T += cs.B
            law = np.zeros((len(states),3,T+1))
            columns = np.arange(len(q)*3)
            for row,(M,cond) in zip(scatter,jumps):
                # Sparse scatter performs a sum when histories coalesce.
                rows = (3*row[:,None]+np.arange(3)).ravel()
                mat = csr_matrix((cond.ravel(),(rows,columns)),shape=(len(states)*3,len(columns)))
                out = mat @ routed.reshape(len(columns),-1)
                law[:,:,M:M+routed.shape[2]] += out.reshape(len(states),3,-1)
            assert abs(law.sum()-1)<1e-10
            u1,q1,h1,a1,b1 = np.unravel_index(states,(101,6,4,2,2))
            hist = np.bincount((6*u1+q1)*2+a1,weights=law.sum((1,2)))
            for k in np.flatnonzero(hist):
                div[((k//2)%6,k//12,k%2)] = hist[k]
            fs.append(FieldTarget(cs,cap,spans,edges,facts,flow,div))
        hist = law.sum(1)
        breach = np.stack([hist.sum(0),hist[u1<quota].sum(0),hist[u1>=quota].sum(0)])
        status = 2*(h1>0)+a1
        handoff = np.stack([hist[status==k].sum(0) for k in range(4)])
        fields.append(fs)
        checkpoints.append(BatchTarget(T,quota,breach.cumsum(1),handoff.cumsum(1)))
    return StreamTarget(fields,checkpoints)


def brier_regret(p, r):
    """Excess squared calibration error over the independent 16-vote simplex."""
    keys = p.keys() | r.keys()
    target = np.array([p.get(k,0.) for k in keys])
    obs = np.array([r.get(k,0.) for k in keys])
    residual = 16*target - np.floor(16*target)
    n = int(np.rint(residual.sum()))
    if n:
        residual[np.argsort(residual)[-n:]] -= 1.
    return max(0., float(np.sum((target-obs)**2) - residual@residual/256))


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
        self.breach_losses: List[float] = []
        self.handoff_losses: List[float] = []

    def extend(self, other: "LossAccumulator") -> None:
        self.ann_sq.extend(other.ann_sq)
        self.fact_sq.extend(other.fact_sq)
        self.flow_sq.extend(other.flow_sq)
        self.div_sq.extend(other.div_sq)
        self.breach_losses.extend(other.breach_losses)
        self.handoff_losses.extend(other.handoff_losses)

    def summarize(self) -> Dict[str, float]:
        return {
            "Annotation": float(math.sqrt(float(np.mean(self.ann_sq)))),
            "Fact": float(math.sqrt(float(np.mean(self.fact_sq)))),
            "Flow": float(np.sqrt(np.mean(self.flow_sq))),
            "Diversion": float(np.sqrt(np.mean(self.div_sq))),
            "Breach": float(np.mean(self.breach_losses)),
            "Handoff": float(np.mean(self.handoff_losses)),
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
        q_flow: Dict[Tuple[int, int, int, int], float] = defaultdict(float)
        q_div: Dict[Tuple[int, int, int], float] = defaultdict(float)

        for r_idx in range(16):
            state = cur_ledger[r_idx]
            q,h = state[:2]
            choices = batch_rows[r_idx][f_idx]
            spans, edges, f_counts, M, C = evaluate_choice_details(cs, choices)

            for sp in spans:
                q_span[sp] += inv16
            for ed in edges:
                q_edge[ed] += inv16
            for fk, cnt in f_counts.items():
                q_fact[fk] += inv16 * cnt
            q_flow[(q, h, M, C)] += inv16

            new = step_state(state,M,C,cs.B,cap)
            cur_ledger[r_idx] = new
            q_div[(new[0],new[2],new[4])] += inv16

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

        acc.flow_sq.append(brier_regret(ft.p_flow,q_flow))
        acc.div_sq.append(brier_regret(ft.p_div,q_div))

    br = np.zeros_like(batch_target.breach)
    ha = np.zeros_like(batch_target.handoff)
    for q,h,U,S,a,b in cur_ledger:
        br[0,S:] += inv16
        br[1+int(U>=batch_target.quota),S:] += inv16
        ha[2*int(h>0)+a,S:] += inv16
    acc.breach_losses.append(_cdf_scaled_loss(batch_target.breach,br))
    acc.handoff_losses.append(_cdf_scaled_loss(batch_target.handoff,ha))
    return cur_ledger


POOLED_CEILINGS = {"Annotation": 0.0334, "Fact": 0.0970, "Flow": 0.0947, "Diversion": 0.1180, "Breach": 1.3100, "Handoff": 1.2600}
REGIME_CEILINGS = {
    "regime_valve_pressure": {"Annotation": 0.0346, "Fact": 0.1025, "Flow": 0.1000, "Diversion": 0.1210, "Breach": 1.3400, "Handoff": 1.3050},
    "regime_escalation_cascade": {"Annotation": 0.0348, "Fact": 0.1020, "Flow": 0.1050, "Diversion": 0.1230, "Breach": 1.3400, "Handoff": 1.3000},
    "regime_port_contention": {"Annotation": 0.0327, "Fact": 0.0935, "Flow": 0.0765, "Diversion": 0.1110, "Breach": 1.2700, "Handoff": 1.2450},
    "regime_nonstationary_drift": {"Annotation": 0.0344, "Fact": 0.0995, "Flow": 0.1000, "Diversion": 0.1250, "Breach": 1.4150, "Handoff": 1.2950},
}
