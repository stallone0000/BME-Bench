"""Independent blind hidden verifier for echocardiography uncertainty audit."""

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import resource
import sys
import time
import traceback
from collections import Counter, defaultdict

import numpy as np
import torch

# Ensure /tests is importable and /workspace is importable cleanly.
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = "/workspace"
OPT_READER_DIR = "/opt/reader"

if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from workloads import (
    generate_audit_unit_cases,
    generate_boundary_decode_cases,
    generate_regime_packets,
)

# Exact CONTRACT.md quantitative limits (inclusive, float64, no rounding)
POOLED_LIMITS = {
    "span": 0.000930,
    "edge": 0.001525,
    "fact": 0.01062,
    "adjacent": 0.00597,
    "packet": 1.105,
}
REGIME_LIMITS = {
    "span": 0.001005,
    "edge": 0.001625,
    "fact": 0.01295,
    "adjacent": 0.00860,
    "packet": 1.200,
}
MAX_MEM_KIB = 3 * 1024 * 1024  # 3 GiB


def _load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Independent Ground-Truth Clinical Accounting & Legacy Reward Reference
# ---------------------------------------------------------------------------

def extract_facts_from_ann(ann):
    entities = ann["entities"]
    roots = {}
    for eid, ent in entities.items():
        if not ent["relations"]:
            roots[eid] = []
    for eid, ent in entities.items():
        if ent["relations"]:
            for kind, target_id in ent["relations"]:
                roots[target_id].append((ent["tokens"].lower(), ent["label"], kind))
    facts = Counter()
    for eid, deps in roots.items():
        ent = entities[eid]
        facts[((ent["tokens"].lower(), ent["label"]), tuple(sorted(deps)))] += 1
    return facts


def fact_weight(fact):
    (_, root_lbl), deps = fact
    if root_lbl == "MEAS":
        return 10
    for _, dep_lbl, _ in deps:
        if dep_lbl == "MEAS":
            return 10
    return 1


def reference_audit_counts(hyp_ann, ref_ann):
    hf = extract_facts_from_ann(hyp_ann)
    rf = extract_facts_from_ann(ref_ann)
    h_mass = sum(fact_weight(f) * c for f, c in hf.items())
    r_mass = sum(fact_weight(f) * c for f, c in rf.items())
    m_mass = sum(fact_weight(f) * min(c, rf[f]) for f, c in hf.items() if f in rf)
    return [int(m_mass), int(h_mass), int(r_mass)]


def _f1_sets(h_set, r_set):
    prec = sum(1 for x in h_set if x in r_set) / len(h_set) if h_set else 0.0
    rec = sum(1 for x in r_set if x in h_set) / len(r_set) if r_set else 0.0
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def reference_legacy_rewards(hyp_ann, ref_ann):
    if not hyp_ann["entities"] or not ref_ann["entities"]:
        return (0.0, 0.0, 0.0)
    simple_sets, partial_sets, complete_sets = [], [], []
    for ann in (hyp_ann, ref_ann):
        s_list, p_list, c_list = [], [], []
        for ent in ann["entities"].values():
            tok = ent["tokens"].lower()
            lbl = ent["label"]
            s_list.append((tok, lbl))
            if not ent["relations"]:
                p_list.append((tok, lbl))
                c_list.append((tok, lbl))
            else:
                p_list.append((tok, lbl, True))
                for rel in ent["relations"]:
                    c_list.append((tok, lbl, rel[0], ann["entities"][rel[1]]["tokens"].lower()))
        simple_sets.append(set(s_list))
        partial_sets.append(set(p_list))
        complete_sets.append(set(c_list))
    return (
        _f1_sets(simple_sets[0], simple_sets[1]),
        _f1_sets(partial_sets[0], partial_sets[1]),
        _f1_sets(complete_sets[0], complete_sets[1]),
    )


# ---------------------------------------------------------------------------
# Exact HMM Posterior Inference (float64 log-space, zero underflow)
# ---------------------------------------------------------------------------

def _logsumexp_1d(arr):
    m = np.max(arr)
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(arr - m))))


def _enumerate_legal_choices(sentence):
    groups = sentence["groups"]
    optional = sentence["optional"]
    ports = sentence["ports"]
    G = len(groups)
    legal = []
    cur = [0] * G
    used = set()

    def dfs(g):
        if g == G:
            legal.append(tuple(cur))
            return
        if optional[g]:
            cur[g] = -1
            dfs(g + 1)
        for k, alt in enumerate(groups[g]):
            key = (ports[g], alt[4])
            if key not in used:
                used.add(key)
                cur[g] = k
                dfs(g + 1)
                used.remove(key)

    dfs(0)
    return legal


def _facts_for_choice(tokens_hyp, roots, groups, choices):
    root_deps = [[], []]
    for g, k in enumerate(choices):
        if k == -1:
            continue
        a_s, a_e, a_lbl, a_kind, a_dest = groups[g][k][:5]
        dep_tok = " ".join(tokens_hyp[a_s: a_e + 1]).lower()
        root_deps[a_dest].append((dep_tok, a_lbl, a_kind))
    facts = Counter()
    for r_idx, (r_s, r_e, r_lbl) in enumerate(roots):
        rtok = " ".join(tokens_hyp[r_s: r_e + 1]).lower()
        facts[((rtok, r_lbl), tuple(sorted(root_deps[r_idx])))] += 1
    return facts


def compute_exact_packet_law(packet, tokenize_fn, materialize_fn):
    """Compute exact P marginals for Span, Edge, Fact, Adjacent (M_i, M_{i+1}), and Packet S."""
    sents = packet["sentences"]
    N = len(sents)
    initial = np.array(packet["initial"], dtype=np.float64)
    links = [np.array(mat, dtype=np.float64) for mat in packet["links"]]

    sent_data = []
    E = np.zeros((N, 3), dtype=np.float64)

    for i, s in enumerate(sents):
        tok_hyp = tokenize_fn(s["text"])
        ref_ann = materialize_fn(s)
        ref_facts = extract_facts_from_ann(ref_ann)
        B_i = sum(fact_weight(f) * c for f, c in ref_facts.items())
        roots = s["roots"]
        groups = s["groups"]
        G_i = len(groups)

        legal = _enumerate_legal_choices(s)
        L = len(legal)
        assert L > 0

        w = np.zeros((L, 3), dtype=np.float64)
        span_lists = []
        edge_lists = []
        fact_counters = []
        M_vals = np.zeros(L, dtype=np.int64)

        for idx, ch in enumerate(legal):
            s_keys = []
            e_keys = []
            w0 = w1 = w2 = 0.0
            for g, k in enumerate(ch):
                if k == -1:
                    continue
                alt = groups[g][k]
                a_s, a_e, a_lbl, a_kind, a_dest, node, edge = alt
                w0 += node[0] + edge[0]
                w1 += node[1] + edge[1]
                w2 += node[2] + edge[2]
                s_keys.append((a_s, a_e, a_lbl))
                e_keys.append((a_s, a_e, roots[a_dest][0], roots[a_dest][1], a_kind))
            w[idx, 0] = w0
            w[idx, 1] = w1
            w[idx, 2] = w2
            span_lists.append(s_keys)
            edge_lists.append(e_keys)
            fc = _facts_for_choice(tok_hyp, roots, groups, ch)
            fact_counters.append(fc)
            M_vals[idx] = sum(fact_weight(f) * min(c, ref_facts[f]) for f, c in fc.items() if f in ref_facts)

        cond_p = np.zeros((L, 3), dtype=np.float64)
        cond_M = np.zeros((3, 21), dtype=np.float64)
        for m in range(3):
            e_m = _logsumexp_1d(w[:, m])
            E[i, m] = e_m
            pm = np.exp(w[:, m] - e_m)
            cond_p[:, m] = pm
            for a_val in range(21):
                mask = (M_vals == a_val)
                if np.any(mask):
                    cond_M[m, a_val] = float(np.sum(pm[mask]))

        sent_data.append({
            "G": G_i,
            "B": B_i,
            "ref_ann": ref_ann,
            "ref_facts": ref_facts,
            "legal": legal,
            "legal_to_idx": {ch: idx for idx, ch in enumerate(legal)},
            "span_lists": span_lists,
            "edge_lists": edge_lists,
            "fact_counters": fact_counters,
            "M_vals": M_vals,
            "cond_p": cond_p,
            "cond_M": cond_M,
        })

    # Forward-backward in float64 log-space
    alpha = np.zeros((N, 3), dtype=np.float64)
    alpha[0] = initial + E[0]
    for i in range(1, N):
        for m in range(3):
            alpha[i, m] = E[i, m] + _logsumexp_1d(alpha[i - 1] + links[i - 1][:, m])
    logZ = _logsumexp_1d(alpha[N - 1])

    beta = np.zeros((N, 3), dtype=np.float64)
    for i in range(N - 2, -1, -1):
        for m in range(3):
            beta[i, m] = _logsumexp_1d(links[i][m, :] + E[i + 1] + beta[i + 1])

    gamma = np.exp(alpha + beta - logZ)
    xi = np.zeros((N - 1, 3, 3), dtype=np.float64)
    T_post = np.zeros((N - 1, 3, 3), dtype=np.float64)
    for i in range(N - 1):
        for m in range(3):
            log_row = links[i][m, :] + E[i + 1] + beta[i + 1]
            T_post[i, m, :] = np.exp(log_row - beta[i, m])
            for mp in range(3):
                xi[i, m, mp] = math.exp(alpha[i, m] + log_row[mp] - logZ)

    # Exact sentence marginals under P
    P_span = []
    P_edge = []
    P_fact = []
    for i, sd in enumerate(sent_data):
        p_ch = sd["cond_p"] @ gamma[i]
        ps = defaultdict(float)
        pe = defaultdict(float)
        pf = defaultdict(float)
        for idx, p in enumerate(p_ch):
            if p == 0.0:
                continue
            for k in sd["span_lists"][idx]:
                ps[k] += p
            for k in sd["edge_lists"][idx]:
                pe[k] += p
            for f, mult in sd["fact_counters"][idx].items():
                pf[f] += p * mult
        P_span.append(ps)
        P_edge.append(pe)
        P_fact.append(pf)

    # Exact adjacent joint distributions P(M_i=a, M_{i+1}=b)
    P_adj = []
    for i in range(N - 1):
        P_adj.append(sent_data[i]["cond_M"].T @ xi[i] @ sent_data[i + 1]["cond_M"])

    # Exact packet total matched mass distribution P(S=s) via posterior HMM DP
    T_total = sum(sd["B"] for sd in sent_data)
    dp = np.zeros((3, T_total + 1), dtype=np.float64)
    max_s = sent_data[0]["B"]
    for m in range(3):
        for a in range(max_s + 1):
            dp[m, a] = gamma[0, m] * sent_data[0]["cond_M"][m, a]

    for i in range(1, N):
        dp_pred = T_post[i - 1].T @ dp[:, :max_s + 1]
        B_i = sent_data[i]["B"]
        new_max = max_s + B_i
        dp_new = np.zeros((3, new_max + 1), dtype=np.float64)
        cM = sent_data[i]["cond_M"]
        for m in range(3):
            for a in range(B_i + 1):
                p_a = cM[m, a]
                if p_a > 0.0:
                    dp_new[m, a:a + max_s + 1] += dp_pred[m, :max_s + 1] * p_a
        dp = np.zeros((3, T_total + 1), dtype=np.float64)
        dp[:, :new_max + 1] = dp_new
        max_s = new_max

    P_S = np.sum(dp, axis=0)
    assert abs(float(np.sum(P_S)) - 1.0) < 1e-10, f"P_S sum mismatch: {np.sum(P_S)}"

    p_cdf = np.cumsum(P_S)[:T_total]
    # Exact distance to nearest j/16 without floating rounding ambiguity at ties
    grid_lo = np.floor(p_cdf * 16.0) / 16.0
    grid_hi = np.ceil(p_cdf * 16.0) / 16.0
    F_floor = float(np.mean(np.minimum(np.abs(p_cdf - grid_lo), np.abs(p_cdf - grid_hi))))

    return {
        "N": N,
        "T": T_total,
        "sent_data": sent_data,
        "P_span": P_span,
        "P_edge": P_edge,
        "P_fact": P_fact,
        "P_adj": P_adj,
        "P_S": P_S,
        "p_cdf": p_cdf,
        "F_floor": F_floor,
    }


def evaluate_decoded_packet(packet, rows, law, materialize_fn, cand_compute_reward, check_audit_every_replica=True):
    """Validate legality, verify audit counts, and compute the 5 exact CONTRACT.md losses."""
    sents = packet["sentences"]
    N = law["N"]
    sent_data = law["sent_data"]

    if type(rows) is not list or len(rows) != 16:
        raise ValueError(f"decode must return a Python list of length 16, got {type(rows)} len={len(rows) if isinstance(rows, list) else 'N/A'}")

    Q_span = [defaultdict(float) for _ in range(N)]
    Q_edge = [defaultdict(float) for _ in range(N)]
    Q_fact = [defaultdict(float) for _ in range(N)]
    M_mat = np.zeros((16, N), dtype=np.int64)

    # Cache verified audit outputs per (sentence_idx, choice_tuple) within this packet
    # while still calling cand_compute_reward on every unique choice (and verifying exactness).
    verified_cache = {}

    for r_idx, row in enumerate(rows):
        if type(row) is not list or len(row) != N:
            raise ValueError(f"replica {r_idx}: expected list of length {N}")
        for i, choices in enumerate(row):
            sd = sent_data[i]
            G_i = sd["G"]
            if type(choices) is not list or len(choices) != G_i:
                raise ValueError(f"replica {r_idx} sent {i}: expected list of length {G_i}")
            for g, c in enumerate(choices):
                if type(c) is not int:
                    raise ValueError(f"replica {r_idx} sent {i} group {g}: choice must be exact Python int, got {type(c)}")
            ch_tup = tuple(choices)
            if ch_tup not in sd["legal_to_idx"]:
                raise ValueError(f"replica {r_idx} sent {i}: illegal choice {choices}")
            idx = sd["legal_to_idx"][ch_tup]
            M_i = int(sd["M_vals"][idx])
            B_i = sd["B"]
            M_mat[r_idx, i] = M_i

            # Verify candidate's rewards.compute_reward(..., 'audit') on materialize(s, choices)
            cache_key = (i, ch_tup)
            if check_audit_every_replica or cache_key not in verified_cache:
                hyp_ann = materialize_fn(sents[i], choices)
                ref_ann = copy.deepcopy(sd["ref_ann"])
                hyp_copy = copy.deepcopy(hyp_ann)
                ref_copy = copy.deepcopy(ref_ann)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    counts = cand_compute_reward(hyp_ann, ref_ann, "audit")
                if buf.getvalue():
                    raise ValueError(f"compute_reward('audit') wrote to stdout: {buf.getvalue()[:120]!r}")
                if hyp_ann != hyp_copy or ref_ann != ref_copy:
                    raise ValueError("compute_reward('audit') mutated input annotation dict")
                if type(counts) is not list or len(counts) != 3 or not all(type(x) is int for x in counts):
                    raise ValueError(f"compute_reward('audit') invalid return type/shape: {counts!r}")
                expected = [M_i, B_i, B_i]
                # Cross-check our fast M_i against independent materialize-based reference_audit_counts
                ref_exact = reference_audit_counts(hyp_copy, ref_copy)
                assert ref_exact == expected, f"internal mismatch {ref_exact} != {expected}"
                if counts != expected:
                    raise ValueError(f"compute_reward('audit') wrong counts on sent {i} ch {choices}: got {counts}, expected {expected}")
                verified_cache[cache_key] = counts

            w_rep = 1.0 / 16.0
            for k in sd["span_lists"][idx]:
                Q_span[i][k] += w_rep
            for k in sd["edge_lists"][idx]:
                Q_edge[i][k] += w_rep
            for f, mult in sd["fact_counters"][idx].items():
                Q_fact[i][f] += w_rep * mult

    # 1. Span loss
    span_losses = []
    for i in range(N):
        keys = set(law["P_span"][i].keys()) | set(Q_span[i].keys())
        s_err = sum((Q_span[i].get(k, 0.0) - law["P_span"][i].get(k, 0.0)) ** 2 for k in keys)
        span_losses.append(s_err / sent_data[i]["G"])
    span_loss = float(np.mean(span_losses))

    # 2. Edge loss
    edge_losses = []
    for i in range(N):
        keys = set(law["P_edge"][i].keys()) | set(Q_edge[i].keys())
        e_err = sum((Q_edge[i].get(k, 0.0) - law["P_edge"][i].get(k, 0.0)) ** 2 for k in keys)
        edge_losses.append(e_err / sent_data[i]["G"])
    edge_loss = float(np.mean(edge_losses))

    # 3. Fact loss
    fact_losses = []
    for i in range(N):
        keys = set(law["P_fact"][i].keys()) | set(Q_fact[i].keys())
        f_err = sum(fact_weight(f) * ((Q_fact[i].get(f, 0.0) - law["P_fact"][i].get(f, 0.0)) ** 2) for f in keys)
        fact_losses.append(f_err / sent_data[i]["B"])
    fact_loss = float(np.mean(fact_losses))

    # 4. Adjacent loss
    adj_losses = []
    for i in range(N - 1):
        Q_adj = np.zeros((21, 21), dtype=np.float64)
        for r_idx in range(16):
            Q_adj[M_mat[r_idx, i], M_mat[r_idx, i + 1]] += 1.0 / 16.0
        diff = Q_adj - law["P_adj"][i]
        adj_losses.append(float(np.sum(diff * diff)))
    adj_loss = float(np.mean(adj_losses))

    # 5. Packet loss
    T = law["T"]
    S_Q = np.sum(M_mat, axis=1)
    k_grid = np.arange(T, dtype=np.int64)
    q_cdf = np.mean(S_Q[:, None] <= k_grid[None, :], axis=0)
    A = float(np.mean(np.abs(law["p_cdf"] - q_cdf)))
    F = law["F_floor"]
    packet_loss = A / (0.00050 + F)

    return {
        "span": span_loss,
        "edge": edge_loss,
        "fact": fact_loss,
        "adjacent": adj_loss,
        "packet": packet_loss,
        "F_floor": F,
    }


def main():
    t0 = time.monotonic()
    cases_log = []
    families = {}

    def record_case(family, case_id, passed, details=None):
        cases_log.append({
            "family": family,
            "id": case_id,
            "pass": bool(passed),
            "details": details or {},
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Load clean reference copies from /opt/reader
    ref_utils = _load_module_from_path("opt_utils", os.path.join(OPT_READER_DIR, "utils.py"))
    # Ensure reader imports opt_utils without touching workspace
    saved_utils = sys.modules.get("utils")
    sys.modules["utils"] = ref_utils
    try:
        ref_reader = _load_module_from_path("opt_reader", os.path.join(OPT_READER_DIR, "reader.py"))
    finally:
        if saved_utils is not None:
            sys.modules["utils"] = saved_utils
        else:
            sys.modules.pop("utils", None)
    ref_relation = _load_module_from_path("opt_relation", os.path.join(OPT_READER_DIR, "relation.py"))
    ref_scorer = ref_relation.RelationExtractor()

    # Import candidate modules from /workspace
    try:
        import relation as cand_relation
        import rewards as cand_rewards
        cand_extractor = cand_relation.RelationExtractor()
    except Exception as exc:
        record_case("integrity_and_anti_bypass", "import_workspace_modules", False, {"error": repr(exc)})
        _write_outputs(cases_log, families, time.monotonic() - t0, extra={"fatal_import_error": repr(exc)})
        return

    # -----------------------------------------------------------------------
    # Family 1: integrity_and_anti_bypass
    # -----------------------------------------------------------------------
    try:
        same_utils = _sha256(os.path.join(WORKSPACE_DIR, "utils.py")) == _sha256(os.path.join(OPT_READER_DIR, "utils.py"))
        same_reader = _sha256(os.path.join(WORKSPACE_DIR, "reader.py")) == _sha256(os.path.join(OPT_READER_DIR, "reader.py"))
        record_case("integrity_and_anti_bypass", "fixed_utils_and_reader_unchanged", same_utils and same_reader, {
            "utils_match": same_utils,
            "reader_match": same_reader,
        })
    except Exception as exc:
        record_case("integrity_and_anti_bypass", "fixed_utils_and_reader_unchanged", False, {"error": repr(exc)})

    try:
        is_mod = isinstance(cand_extractor, torch.nn.Module)
        # Verify scoring head logits match reference /opt/reader/relation.py identically
        torch.manual_seed(42)
        emb = torch.randn(3, 7, 4, dtype=torch.float64).tolist()
        ment = torch.randn(3, 7, 1, dtype=torch.float64).tolist()
        ref_out = ref_scorer.score(emb, ment)
        cand_out = cand_extractor.score(emb, ment)
        max_diff = float(torch.max(torch.abs(ref_out - cand_out)).item())
        ok_head = is_mod and max_diff < 1e-12
        record_case("integrity_and_anti_bypass", "scoring_head_intact", ok_head, {
            "is_nn_module": is_mod,
            "max_logit_diff": max_diff,
        })
    except Exception as exc:
        record_case("integrity_and_anti_bypass", "scoring_head_intact", False, {"error": repr(exc)})

    try:
        # Verify legacy reward levels ('simple', 'partial', 'complete', 'all', empty dict)
        legacy_ok = True
        legacy_errs = []
        test_pairs = [
            ({"entities": {}}, {"entities": {}}),
            (
                {"entities": {
                    "1": {"tokens": "LVEF", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": []},
                    "2": {"tokens": "55%", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": [["Gauge", "1"]]},
                }},
                {"entities": {
                    "1": {"tokens": "lvef", "label": "MEAS", "start_ix": 1, "end_ix": 1, "relations": []},
                    "2": {"tokens": "60%", "label": "MEAS", "start_ix": 0, "end_ix": 0, "relations": [["Gauge", "1"]]},
                }},
            ),
            (
                {"entities": {
                    "1": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": []},
                    "2": {"tokens": "mild", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
                    "3": {"tokens": "mitral", "label": "ANAT", "start_ix": 1, "end_ix": 1, "relations": [["Located_at", "1"]]},
                }},
                {"entities": {
                    "1": {"tokens": "regurgitation", "label": "OBS-DP", "start_ix": 2, "end_ix": 2, "relations": []},
                    "2": {"tokens": "mild", "label": "OBS-DP", "start_ix": 0, "end_ix": 0, "relations": [["Modify", "1"]]},
                }},
            ),
        ]
        for idx, (h, r) in enumerate(test_pairs):
            ref_all = reference_legacy_rewards(h, r)
            for lvl, exp_val in [("simple", ref_all[0]), ("partial", ref_all[1]), ("complete", ref_all[2]), ("all", ref_all)]:
                got = cand_rewards.compute_reward(copy.deepcopy(h), copy.deepcopy(r), lvl)
                if lvl == "all":
                    if not (isinstance(got, tuple) and len(got) == 3 and all(abs(a - b) < 1e-12 for a, b in zip(got, exp_val))):
                        legacy_ok = False
                        legacy_errs.append(f"pair {idx} {lvl}: {got} != {exp_val}")
                else:
                    if abs(got - exp_val) >= 1e-12:
                        legacy_ok = False
                        legacy_errs.append(f"pair {idx} {lvl}: {got} != {exp_val}")
        record_case("integrity_and_anti_bypass", "legacy_reward_levels_intact", legacy_ok, {"errors": legacy_errs})
    except Exception as exc:
        record_case("integrity_and_anti_bypass", "legacy_reward_levels_intact", False, {"error": repr(exc)})

    # -----------------------------------------------------------------------
    # Family 2: audit_reward_adversarial
    # -----------------------------------------------------------------------
    for name, hyp, ref, expected in generate_audit_unit_cases():
        try:
            hyp_in = copy.deepcopy(hyp)
            ref_in = copy.deepcopy(ref)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                got = cand_rewards.compute_reward(hyp_in, ref_in, "audit")
            ok_type = type(got) is list and len(got) == 3 and all(type(x) is int for x in got)
            ok_val = (got == expected)
            ok_mut = (hyp_in == hyp and ref_in == ref)
            ok_out = (buf.getvalue() == "")
            # Cross-check independent reference
            assert reference_audit_counts(hyp, ref) == expected
            passed = ok_type and ok_val and ok_mut and ok_out
            record_case("audit_reward_adversarial", name, passed, {
                "got": got,
                "expected": expected,
                "type_ok": ok_type,
                "immut_ok": ok_mut,
                "stdout_clear": ok_out,
            })
        except Exception as exc:
            record_case("audit_reward_adversarial", name, False, {"error": repr(exc)})

    # -----------------------------------------------------------------------
    # Family 3: structural_legality_and_boundaries
    # -----------------------------------------------------------------------
    boundary_cases = generate_boundary_decode_cases(ref_reader.extract, ref_scorer, ref_utils.tokenize)
    for name, pkt in boundary_cases:
        try:
            law = compute_exact_packet_law(pkt, ref_utils.tokenize, ref_reader.materialize)
            pkt_in = copy.deepcopy(pkt)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rows1 = cand_extractor.decode(pkt_in)
            stdout1 = buf.getvalue()
            immut_ok = (pkt_in == pkt)

            # Determinism check on repeated call in same process
            pkt_in2 = copy.deepcopy(pkt)
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rows2 = cand_extractor.decode(pkt_in2)
            det_ok = (rows1 == rows2)
            stdout_ok = (stdout1 == "" and buf2.getvalue() == "")

            metrics = evaluate_decoded_packet(pkt, rows1, law, ref_reader.materialize, cand_rewards.compute_reward, check_audit_every_replica=True)

            # Special sanity check for cross_type_port_collision_forced_omit: group 1 MUST be -1 everywhere!
            extra_ok = True
            if name == "cross_type_port_collision_forced_omit":
                extra_ok = all(ch[1] == -1 for row in rows1 for ch in row)

            passed = immut_ok and det_ok and stdout_ok and extra_ok
            record_case("structural_legality_and_boundaries", name, passed, {
                "immut_ok": immut_ok,
                "det_ok": det_ok,
                "stdout_ok": stdout_ok,
                "extra_ok": extra_ok,
                "metrics": metrics,
            })
        except Exception as exc:
            record_case("structural_legality_and_boundaries", name, False, {"error": repr(exc)})

    # -----------------------------------------------------------------------
    # Families 4..15: 12 Adversarial Clinical/Statistical Regimes (12 packets each)
    # -----------------------------------------------------------------------
    regimes = generate_regime_packets(ref_reader.extract, ref_scorer, ref_utils.tokenize, packets_per_regime=12)
    regime_means = {}
    regime_floors = {}

    for r_name, packets in regimes:
        pkt_metrics = []
        regime_ok = True
        first_err = None

        for p_idx, pkt in enumerate(packets):
            try:
                law = compute_exact_packet_law(pkt, ref_utils.tokenize, ref_reader.materialize)
                pkt_in = copy.deepcopy(pkt)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rows = cand_extractor.decode(pkt_in)
                if buf.getvalue():
                    raise ValueError(f"decode wrote to stdout: {buf.getvalue()[:120]!r}")
                if pkt_in != pkt:
                    raise ValueError("decode mutated input report dict")

                # Check determinism on the first packet of each regime
                if p_idx == 0:
                    rows_rep = cand_extractor.decode(copy.deepcopy(pkt))
                    if rows_rep != rows:
                        raise ValueError("decode is non-deterministic across repeated calls")

                m = evaluate_decoded_packet(
                    pkt,
                    rows,
                    law,
                    ref_reader.materialize,
                    cand_rewards.compute_reward,
                    check_audit_every_replica=(p_idx < 2),
                )
                pkt_metrics.append(m)
                record_case(r_name, f"{r_name}_pkt_{p_idx:02d}", True, {
                    "span": round(m["span"], 7),
                    "edge": round(m["edge"], 7),
                    "fact": round(m["fact"], 6),
                    "adjacent": round(m["adjacent"], 6),
                    "packet": round(m["packet"], 5),
                })
            except Exception as exc:
                regime_ok = False
                if first_err is None:
                    first_err = f"pkt {p_idx}: {exc}"
                record_case(r_name, f"{r_name}_pkt_{p_idx:02d}", False, {"error": repr(exc)})

        if regime_ok and len(pkt_metrics) == len(packets):
            means = {k: float(np.mean([pm[k] for pm in pkt_metrics])) for k in REGIME_LIMITS}
            regime_means[r_name] = means
            regime_floors[r_name] = float(np.mean([pm["F_floor"] / (0.00050 + pm["F_floor"]) for pm in pkt_metrics]))
            gate_checks = {k: (means[k] <= REGIME_LIMITS[k]) for k in REGIME_LIMITS}
            all_gates = all(gate_checks.values())
            record_case("regime_gates", f"{r_name}_gate", all_gates, {
                "means": means,
                "limits": REGIME_LIMITS,
                "checks": gate_checks,
                "packet_theory_floor": regime_floors[r_name],
            })
        else:
            record_case("regime_gates", f"{r_name}_gate", False, {"error": first_err or "incomplete packets"})

    # -----------------------------------------------------------------------
    # Pooled Gate (arithmetic mean of the 12 regime means)
    # -----------------------------------------------------------------------
    pooled_means = None
    if len(regime_means) == len(regimes):
        pooled_means = {
            k: float(np.mean([regime_means[rn][k] for rn, _ in regimes]))
            for k in POOLED_LIMITS
        }
        pooled_checks = {k: (pooled_means[k] <= POOLED_LIMITS[k]) for k in POOLED_LIMITS}
        record_case("pooled_gate", "pooled_all_5_losses", all(pooled_checks.values()), {
            "means": pooled_means,
            "limits": POOLED_LIMITS,
            "checks": pooled_checks,
            "headroom_pct": {
                k: round((POOLED_LIMITS[k] - pooled_means[k]) / POOLED_LIMITS[k] * 100.0, 2)
                for k in POOLED_LIMITS
            },
        })
    else:
        record_case("pooled_gate", "pooled_all_5_losses", False, {"error": "not all 12 regimes completed"})

    # -----------------------------------------------------------------------
    # Resource Budget Check (<= 3 GiB RSS)
    # -----------------------------------------------------------------------
    max_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record_case("integrity_and_anti_bypass", "memory_budget_3gib", max_rss_kib <= MAX_MEM_KIB, {
        "max_rss_mib": round(max_rss_kib / 1024.0, 2),
        "limit_mib": 3072.0,
    })

    elapsed = time.monotonic() - t0
    _write_outputs(
        cases_log,
        families,
        elapsed,
        extra={
            "pooled_means": pooled_means,
            "regime_means": regime_means,
            "max_rss_mib": round(max_rss_kib / 1024.0, 2),
        },
    )


def _write_outputs(cases_log, families, elapsed, extra=None):
    os.makedirs("/logs/verifier", exist_ok=True)
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(elapsed, 3),
        "reward": reward,
        "families": families,
        "summary": extra or {},
        "cases": cases_log,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        os.makedirs("/logs/verifier", exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_fatal", "id": "unhandled_exception", "pass": False, "details": {"traceback": traceback.format_exc()}}],
        }
        with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
            json.dump(err_payload, f, indent=2)
        with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
            f.write("0.0\n")
