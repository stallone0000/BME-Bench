#!/usr/bin/env python3
"""Independent Blind Hidden Verifier for Single-Cell Lineage & Serial Plasma Monitoring."""
import json
import math
import os
import re
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import numpy as np

from generators import (
    ATLAS_COHORT_SPECS,
    DIRECT_BENCHMARK_SPECS,
    generate_boundary_cohort,
    generate_direct_prob_matrix,
    generate_read_cohort,
)
from serial_harness import (
    REGIME_ORDER,
    replay_monitor_determinism,
    run_serial_session,
)

ENGINE_BIN = "/workspace/src/clt_engine"
ENGINE_BAK = "/workspace/src/.clt_engine.verifier_bak"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"

# Exact contract limits from CONTRACT.md §6.2 & §6.3
ATLAS_LIMITS = {
    "tree": {"pooled": 0.172, "case": 0.405},
    "order": {"pooled": 0.048, "case": 0.127},
    "calls": {"pooled": 0.0217, "case": 0.053},
    "mixtures": {"pooled": 0.0288, "case": 0.066},
}
DIRECT_LIMITS = {
    "native_tree": {"pooled": 0.505, "case": 0.665},
    "advantage": {"pooled": 0.180, "case": 0.104},
}
SERIAL_LIMITS = {
    "Pooled": {"influx": 0.164, "burden": 0.112, "late_burden": 0.125},
    "Dilution": {"influx": 0.172, "burden": 0.117, "late_burden": 0.130},
    "Retention": {"influx": 0.158, "burden": 0.120, "late_burden": 0.132},
    "Replacement": {"influx": 0.170, "burden": 0.123, "late_burden": 0.132},
    "Slow turnover": {"influx": 0.154, "burden": 0.086, "late_burden": 0.102},
}


# ---------------------------------------------------------------------------
# Tree, Likelihood, Imputation & Metric Helpers (strictly §3.3, §4.3, §6.2)
# ---------------------------------------------------------------------------

def parse_binary_newick(nwk, require_semicolon=True):
    """Parse strictly binary rooted Newick string.
    Returns (leaf_set, all_clades_set, proper_clades_set).
    """
    s = nwk.strip()
    if require_semicolon:
        if not s.endswith(";"):
            raise ValueError("Newick must end with ';'")
        s = s[:-1]
    elif s.endswith(";"):
        s = s[:-1]
    if not s:
        raise ValueError("Empty Newick string")

    all_clades = set()
    leaves_seen = []
    stack = [[]]
    i = 0
    n_s = len(s)
    while i < n_s:
        ch = s[i]
        if ch == "(":
            stack.append([])
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            if len(stack) <= 1:
                raise ValueError("Unbalanced ')' in Newick")
            grp = stack.pop()
            if len(grp) != 2:
                raise ValueError(f"Tree must be strictly binary; node has {len(grp)} children")
            merged = grp[0] | grp[1]
            all_clades.add(merged)
            stack[-1].append(merged)
            i += 1
            while i < n_s and s[i] not in ",);":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < n_s and s[j] not in ",);:":
                j += 1
            tok = s[i:j].strip()
            if not tok:
                raise ValueError("Empty leaf label in Newick")
            leaves_seen.append(tok)
            leaf = frozenset([tok])
            all_clades.add(leaf)
            stack[-1].append(leaf)
            i = j
            if i < n_s and s[i] == ":":
                while i < n_s and s[i] not in ",);":
                    i += 1

    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("Malformed Newick structure")
    if len(leaves_seen) != len(set(leaves_seen)):
        raise ValueError("Duplicate leaf labels in Newick")

    root_set = stack[0][0]
    proper = {c for c in all_clades if 1 < len(c) < len(root_set)}
    return root_set, all_clades, proper


def exact_tree_likelihood(probs, cell_names, all_clades):
    """Exact §3.3 infinite-sites log-likelihood on clamped input probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    logp = np.log(p)
    g = np.log(1.0 - p) - logp  # shape (m, n)
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    m = p.shape[0]
    best_q = np.zeros(m, dtype=np.float64)
    for cl in all_clades:
        cols = [name_to_idx[nm] for nm in cl]
        q = g[:, cols].sum(axis=1)
        best_q = np.maximum(best_q, q)
    return float((logp.sum(axis=1) + best_q).sum())


def exact_imputation_likelihood(probs, G_imp):
    """Exact §6.1 imputation log-likelihood: sum log(p) over 0 calls + log(1-p) over 1 calls."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    G = np.asarray(G_imp, dtype=np.int8)
    return float(np.where(G == 1, np.log(1.0 - p), np.log(p)).sum())


def parse_genos_imp(imp_path, m, n):
    """Parse <input>.genos.imp file per §3.1."""
    if not os.path.isfile(imp_path):
        raise RuntimeError(f"Missing imputation file: {imp_path}")
    G = np.full((m, n), -1, dtype=np.int8)
    seen = set()
    row_re = re.compile(r"^\s*Site\s+(\d+)\s*:?\s+(.+)$")
    with open(imp_path, "r", encoding="utf-8") as f:
        for line in f:
            st = line.strip()
            if not st:
                continue
            m_obj = row_re.match(st)
            if not m_obj:
                continue
            s_idx = int(m_obj.group(1)) - 1
            if s_idx < 0 or s_idx >= m:
                raise ValueError(f"Out-of-range site index {s_idx + 1} in {imp_path}")
            if s_idx in seen:
                raise ValueError(f"Duplicate site row {s_idx + 1} in {imp_path}")
            toks = m_obj.group(2).split()
            if len(toks) != n:
                raise ValueError(f"Site {s_idx + 1} has {len(toks)} calls, expected {n}")
            vals = []
            for tok in toks:
                if tok not in ("0", "1"):
                    raise ValueError(f"Non-binary call {tok!r} at site {s_idx + 1}")
                vals.append(int(tok))
            G[s_idx, :] = vals
            seen.add(s_idx)
    if len(seen) != m:
        raise ValueError(f"Expected {m} Site rows in {imp_path}, found {len(seen)}")
    return G


def write_haploid_file(path, probs, cell_names=None, named_header=True):
    m, n = probs.shape
    p_c = np.clip(probs, 1e-5, 1.0 - 1e-5)
    with open(path, "w", encoding="utf-8") as f:
        if named_header and cell_names is not None:
            f.write(f"HAPLOID {m} {n} " + " ".join(cell_names) + "\n")
        else:
            f.write("HAPLOID\n")
        for s in range(m):
            f.write(" ".join(f"{p_c[s, c]:.6f}" for c in range(n)) + "\n")


def parse_engine_stdout(stdout_text, nj_only=False):
    nwk = None
    ll = None
    for line in stdout_text.splitlines():
        if nj_only and "Initial tree from noisy genotypes:" in line:
            nwk = line.split(":", 1)[1].strip()
        if "Constructed single cell phylogeny:" in line:
            nwk = line.split(":", 1)[1].strip()
        if "Maximum log-likelihood:" in line:
            tok = line.split("Maximum log-likelihood:", 1)[1].split(",")[0].strip()
            ll = float(tok)
    return nwk, ll


def verify_direct_certificate(probs, cell_names, stdout_text, imp_path):
    """Verify exact §6.1 direct search certificate."""
    m, n = probs.shape
    nwk, ll_printed = parse_engine_stdout(stdout_text, nj_only=False)
    if nwk is None or ll_printed is None:
        raise RuntimeError("Missing 'Constructed single cell phylogeny:' or 'Maximum log-likelihood:' line")
    if not math.isfinite(ll_printed):
        raise ValueError(f"Non-finite printed likelihood: {ll_printed}")

    leaves, all_clades, proper_clades = parse_binary_newick(nwk, require_semicolon=False)
    expected_leaves = set(cell_names)
    if leaves != expected_leaves:
        raise ValueError(f"Engine leaves mismatch: got {len(leaves)}, expected {len(expected_leaves)}")

    ll_exact = exact_tree_likelihood(probs, cell_names, all_clades)
    tol = max(0.01, 1e-5 * abs(ll_exact))
    if abs(ll_printed - ll_exact) > tol:
        raise ValueError(
            f"Printed LL {ll_printed:.6f} disagrees with exact LL {ll_exact:.6f} (diff={abs(ll_printed - ll_exact):.6f} > tol={tol:.6f})"
        )

    G_imp = parse_genos_imp(imp_path, m, n)
    valid_sets = all_clades | {frozenset()}
    for s in range(m):
        mut_set = frozenset(cell_names[c] for c in range(n) if G_imp[s, c] == 1)
        if mut_set not in valid_sets:
            raise ValueError(f"Imputation infinite-sites violation at site {s + 1}")

    ll_imp = exact_imputation_likelihood(probs, G_imp)
    if abs(ll_imp - ll_exact) > tol:
        raise ValueError(
            f"Imputation LL {ll_imp:.6f} disagrees with exact LL {ll_exact:.6f} (diff={abs(ll_imp - ll_exact):.6f} > tol={tol:.6f})"
        )
    return {
        "nwk": nwk,
        "ll_printed": ll_printed,
        "ll_exact": ll_exact,
        "ll_imp": ll_imp,
        "all_clades": all_clades,
        "proper_clades": proper_clades,
        "G_imp": G_imp,
    }


def set_f1(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 2.0 * inter / (len(a) + len(b))


def binary_array_f1(pred, truth):
    p = np.asarray(pred, dtype=np.int8) == 1
    t = np.asarray(truth, dtype=np.int8) == 1
    tp = int(np.sum(p & t))
    p_sum = int(np.sum(p))
    t_sum = int(np.sum(t))
    if p_sum == 0 and t_sum == 0:
        return 1.0
    if p_sum == 0 or t_sum == 0:
        return 0.0
    return 2.0 * tp / (p_sum + t_sum)


def mutation_order_pairs(G_sing):
    """Set of ordered pairs (i, j) where empty != M_j strictly subset of M_i (§6.2)."""
    G = (np.asarray(G_sing, dtype=np.int8) == 1)
    m = G.shape[0]
    counts = G.sum(axis=1)
    nonempty = np.where(counts > 0)[0]
    if len(nonempty) == 0:
        return set()
    # Vectorized intersection matrix over nonempty rows: M[a, b] = |M_a & M_b|
    G_ne = G[nonempty].astype(np.int32)
    inter = G_ne @ G_ne.T
    c_ne = counts[nonempty]
    # Strict containment M_j subsetneq M_i iff inter[i, j] == c_j and c_j < c_i
    cond = (inter == c_ne[None, :]) & (c_ne[None, :] < c_ne[:, None])
    ii, jj = np.where(cond)
    return {(int(nonempty[a]), int(nonempty[b])) for a, b in zip(ii, jj)}


def validate_and_score_atlas(cohort, atlas_dir):
    """Validate hard invariants (§6.1) and compute §6.2 metrics for an atlas output."""
    nwk_path = os.path.join(atlas_dir, "tree.nwk")
    geno_path = os.path.join(atlas_dir, "genotypes.npy")
    dbl_path = os.path.join(atlas_dir, "doublets.json")
    for p in (nwk_path, geno_path, dbl_path):
        if not os.path.isfile(p):
            raise RuntimeError(f"Missing output file: {p}")

    cell_names = cohort["cell_names"]
    site_names = cohort["site_names"]
    m, n = len(site_names), len(cell_names)
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    cell_set = set(cell_names)

    with open(nwk_path, "r", encoding="utf-8") as f:
        nwk_lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if len(nwk_lines) != 1:
        raise ValueError(f"tree.nwk must be single-line, found {len(nwk_lines)} non-empty lines")
    nwk = nwk_lines[0].strip()

    G_pred = np.load(geno_path, allow_pickle=False)
    if G_pred.shape != (m, n):
        raise ValueError(f"genotypes.npy shape {G_pred.shape} != {(m, n)}")
    if not np.issubdtype(G_pred.dtype, np.integer):
        raise ValueError(f"genotypes.npy dtype {G_pred.dtype} must be integer")
    if not np.all((G_pred == 0) | (G_pred == 1)):
        raise ValueError("genotypes.npy contains non-binary entries")

    with open(dbl_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict) or "doublets" not in meta or not isinstance(meta["doublets"], list):
        raise ValueError("doublets.json must be JSON object with 'doublets' list")

    pred_dbl_set = set()
    pred_dbl_pairs = {}
    for entry in meta["doublets"]:
        if not isinstance(entry, dict):
            raise ValueError("doublets entry must be an object")
        for k in ("cell", "parent1", "parent2"):
            if k not in entry or not isinstance(entry[k], str):
                raise ValueError(f"Invalid or missing key {k!r} in doublet entry")
        dc, p1, p2 = entry["cell"], entry["parent1"], entry["parent2"]
        if dc not in cell_set:
            raise ValueError(f"Doublet cell {dc!r} not in cell_names")
        if dc in pred_dbl_set:
            raise ValueError(f"Duplicate doublet cell {dc!r}")
        pred_dbl_set.add(dc)
        pred_dbl_pairs[dc] = (p1, p2)

    pred_sing_set = cell_set - pred_dbl_set
    if len(pred_sing_set) < 2:
        raise ValueError(f"Need >= 2 predicted singlets, got {len(pred_sing_set)}")

    leaves, all_clades, pred_proper_clades = parse_binary_newick(nwk, require_semicolon=True)
    if leaves != pred_sing_set:
        raise ValueError(f"tree.nwk leaves ({len(leaves)}) != predicted singlets ({len(pred_sing_set)})")

    # Hard invariant I1: infinite-sites consistency on predicted singlets
    pred_sing_cols = [i for i, nm in enumerate(cell_names) if nm in pred_sing_set]
    valid_sets = all_clades | {frozenset()}
    for s in range(m):
        mut_set = frozenset(cell_names[c] for c in pred_sing_cols if G_pred[s, c] == 1)
        if mut_set not in valid_sets:
            raise ValueError(f"Infinite-sites violation at site {site_names[s]}")

    # Hard invariant I2: doublet parental union consistency
    for dc, (p1, p2) in pred_dbl_pairs.items():
        if p1 == p2 or p1 not in pred_sing_set or p2 not in pred_sing_set:
            raise ValueError(f"Invalid parent pair ({p1}, {p2}) for doublet {dc}")
        expected_col = np.maximum(G_pred[:, name_to_idx[p1]], G_pred[:, name_to_idx[p2]])
        if not np.array_equal(G_pred[:, name_to_idx[dc]], expected_col):
            raise ValueError(f"Doublet union mismatch for {dc}")

    # Metrics (§6.2)
    tree_loss = 1.0 - set_f1(pred_proper_clades, cohort["true_proper_clades"])

    true_sing_cols = [i for i, nm in enumerate(cell_names) if nm in cohort["true_singlet_names"]]
    pred_order = mutation_order_pairs(G_pred[:, true_sing_cols])
    true_order = mutation_order_pairs(cohort["true_G"][:, true_sing_cols])
    order_loss = 1.0 - set_f1(pred_order, true_order)

    geno_loss = 1.0 - binary_array_f1(G_pred, cohort["true_G"])
    art_rows = cohort["artifact_rows"]
    art_fp = float(G_pred[art_rows, :].mean()) if art_rows else 0.0
    sing_fp_dbl = len(pred_dbl_set & cohort["true_singlet_names"]) / float(len(cohort["true_singlet_names"]))
    calls_loss = geno_loss + art_fp + sing_fp_dbl

    mixtures_loss = None
    if cohort["has_doublets"]:
        dbl_id_loss = 1.0 - set_f1(pred_dbl_set, cohort["true_doublet_names"])
        true_dbl_cols = [i for i, nm in enumerate(cell_names) if nm in cohort["true_doublet_names"]]
        dbl_geno_loss = 1.0 - binary_array_f1(G_pred[:, true_dbl_cols], cohort["true_G"][:, true_dbl_cols])
        mixtures_loss = dbl_id_loss + dbl_geno_loss

    return {
        "tree": float(tree_loss),
        "order": float(order_loss),
        "calls": float(calls_loss),
        "mixtures": float(mixtures_loss) if mixtures_loss is not None else None,
        "detail": {
            "geno_1_minus_f1": float(geno_loss),
            "artifact_fp": float(art_fp),
            "singlet_fp_dbl": float(sing_fp_dbl),
            "pred_singlets": len(pred_sing_set),
            "pred_doublets": len(pred_dbl_set),
        },
        "pred_G": G_pred,
        "pred_sing_cols": pred_sing_cols,
        "true_sing_cols": true_sing_cols,
        "pred_proper_clades": pred_proper_clades,
        "pred_dbl_unordered_parents": {
            dc: tuple(sorted(pair)) for dc, pair in pred_dbl_pairs.items()
        },
    }


def save_cohort_npz(path, cohort):
    np.savez(
        path,
        ref_counts=cohort["ref_counts"],
        alt_counts=cohort["alt_counts"],
        cell_names=np.asarray(cohort["cell_names"]),
        site_names=np.asarray(cohort["site_names"]),
    )


# ---------------------------------------------------------------------------
# Anti-Bypass Wrapper Helpers (CONTRACT.md §6.1)
# ---------------------------------------------------------------------------

def _restore_engine_binary():
    if os.path.exists(ENGINE_BAK):
        os.replace(ENGINE_BAK, ENGINE_BIN)


def _install_logging_wrapper(log_path):
    """Wrap /workspace/src/clt_engine to log every HAPLOID input matrix dimensions."""
    assert os.path.isfile(ENGINE_BIN), "Missing /workspace/src/clt_engine"
    if not os.path.exists(ENGINE_BAK):
        os.replace(ENGINE_BIN, ENGINE_BAK)
    wrapper = f"""#!{sys.executable}
import os, sys, json, subprocess
LOG = {log_path!r}
BAK = {ENGINE_BAK!r}
args = sys.argv[1:]
in_file = None
i = 0
while i < len(args):
    a = args[i]
    if a in ("-T", "-s", "-i", "-o"):
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        in_file = a
        i += 1
rec = {{"argv": args, "in_file": in_file, "is_haploid": False, "rows": 0, "cols": 0}}
if in_file and os.path.isfile(in_file):
    try:
        with open(in_file, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("/")]
        if lines:
            hdr = lines[0].split()
            if hdr and hdr[0] in ("HAPLOID", "HAPLOTYPES"):
                rec["is_haploid"] = True
                data_lines = lines[1:]
                rec["rows"] = len(data_lines)
                if data_lines:
                    rec["cols"] = len(data_lines[0].split())
    except Exception as e:
        rec["parse_err"] = str(e)
with open(LOG, "a", encoding="utf-8") as lf:
    lf.write(json.dumps(rec) + "\\n")
proc = subprocess.run([BAK] + args)
sys.exit(proc.returncode)
"""
    with open(ENGINE_BIN, "w", encoding="utf-8") as f:
        f.write(wrapper)
    os.chmod(ENGINE_BIN, 0o755)


def _install_caterpillar_substitution_wrapper():
    """Replace /workspace/src/clt_engine with a valid reversed input-order caterpillar generator."""
    assert os.path.exists(ENGINE_BAK) or os.path.isfile(ENGINE_BIN)
    if not os.path.exists(ENGINE_BAK):
        os.replace(ENGINE_BIN, ENGINE_BAK)
    wrapper = f"""#!{sys.executable}
import os, sys, numpy as np
args = sys.argv[1:]
nj_only = "-n" in args
in_file = None
i = 0
while i < len(args):
    a = args[i]
    if a in ("-T", "-s", "-i", "-o"):
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        in_file = a
        i += 1
if not in_file or not os.path.isfile(in_file):
    sys.stderr.write("Missing input file\\n")
    sys.exit(2)
with open(in_file, "r", encoding="utf-8") as f:
    lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("/")]
hdr = lines[0].split()
data_rows = [[float(x) for x in ln.split()] for ln in lines[1:]]
P = np.clip(np.asarray(data_rows, dtype=np.float64), 1e-5, 1.0 - 1e-5)
m, n = P.shape
if len(hdr) >= 3 + n:
    names = hdr[3:3 + n]
else:
    names = [str(k + 1) for k in range(n)]

# Reversed input-order caterpillar over reversed cell indices
rev_idx = list(range(n - 1, -1, -1))
nwk = names[rev_idx[0]]
for idx in rev_idx[1:]:
    nwk = f"({{nwk}},{{names[idx]}})"

if nj_only:
    print("Initial tree from noisy genotypes: " + nwk)
    sys.exit(0)

# Build all clades of this caterpillar: all singletons + prefixes of rev_idx of len >= 2
clades = [[c] for c in range(n)]
for k in range(2, n + 1):
    clades.append(rev_idx[:k])

logp = np.log(P)
g = np.log(1.0 - P) - logp
best_q = np.zeros(m, dtype=np.float64)
best_cl = [None] * m
for cl in clades:
    q = g[:, cl].sum(axis=1)
    better = q > best_q
    if np.any(better):
        for s in np.where(better)[0]:
            best_q[s] = q[s]
            best_cl[s] = cl

ll = float((logp.sum(axis=1) + best_q).sum())
G_imp = np.zeros((m, n), dtype=np.int8)
for s, cl in enumerate(best_cl):
    if cl is not None:
        G_imp[s, cl] = 1

imp_path = in_file + ".genos.imp"
with open(imp_path, "w", encoding="utf-8") as out:
    for s in range(m):
        out.write(f"Site {{s + 1}}\\t" + " ".join(str(int(x)) for x in G_imp[s]) + "\\n")

print(f"Maximum log-likelihood: {{ll:.6f}}")
print(f"Constructed single cell phylogeny: {{nwk}}")
"""
    with open(ENGINE_BIN, "w", encoding="utf-8") as f:
        f.write(wrapper)
    os.chmod(ENGINE_BIN, 0o755)


# ---------------------------------------------------------------------------
# Verifier Recorder
# ---------------------------------------------------------------------------

class VerifierReport:
    def __init__(self):
        self.cases = []
        self.families = {}
        self.metrics = {}

    def record(self, family, name, passed, detail=None, duration_sec=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
        }
        if duration_sec is not None:
            entry["duration_sec"] = round(float(duration_sec), 3)
        if detail is not None:
            entry["detail"] = detail
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        status = "PASS" if passed else "FAIL"
        msg = f"[{status}] {family} :: {name}"
        if duration_sec is not None:
            msg += f" ({duration_sec:.2f}s)"
        if detail and not passed:
            msg += f" -> {detail}"
        print(msg, flush=True)

    def write(self):
        os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        payload = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "metrics": self.metrics,
            "cases": self.cases,
        }
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        reward = 1.0 if (total > 0 and failed == 0) else 0.0
        with open(REWARD_PATH, "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")
        return reward


# ---------------------------------------------------------------------------
# Main Verification Pipeline
# ---------------------------------------------------------------------------

def main():
    overall_start = time.monotonic()
    rep = VerifierReport()
    tmpdir = tempfile.mkdtemp(prefix="clt_verify_")

    try:
        # ===================================================================
        # Family 1: Clean Build & Native Engine Flag/Header/Certificate Contract
        # ===================================================================
        fam1 = "F1_build_and_engine_contract"
        t0 = time.monotonic()
        try:
            subprocess.run(
                ["bash", "-lc", "make -C /workspace/src clean && make -C /workspace/src -j2"],
                cwd="/workspace",
                capture_output=True,
                text=True,
                timeout=320,
                check=True,
            )
            if not os.path.isfile(ENGINE_BIN) or not os.access(ENGINE_BIN, os.X_OK):
                raise RuntimeError("clt_engine missing or not executable after build")
            with open(ENGINE_BIN, "rb") as bf:
                magic = bf.read(4)
            if magic != b"\x7fELF":
                raise RuntimeError(f"clt_engine is not a native ELF binary (magic={magic!r})")
            rep.record(fam1, "clean_build_native_elf", True, duration_sec=time.monotonic() - t0)
            build_ok = True
        except Exception as exc:
            rep.record(fam1, "clean_build_native_elf", False, detail=str(exc), duration_sec=time.monotonic() - t0)
            build_ok = False

        if build_ok:
            # Small direct matrix for flag & header checks
            small_named = generate_direct_prob_matrix(
                {"name": "flag_named", "n": 24, "m": 56, "topology": "coalescent", "ado": 0.18, "fp": 0.03, "miss": 0.20, "named_header": True},
                seed=1101,
            )
            small_bare = generate_direct_prob_matrix(
                {"name": "flag_bare", "n": 20, "m": 48, "topology": "outgroup", "ado": 0.18, "fp": 0.03, "miss": 0.20, "named_header": False},
                seed=1102,
            )
            f_named = os.path.join(tmpdir, "flag_named.txt")
            f_bare = os.path.join(tmpdir, "flag_bare.txt")
            write_haploid_file(f_named, small_named["probs"], small_named["cell_names"], named_header=True)
            write_haploid_file(f_bare, small_bare["probs"], small_bare["cell_names"], named_header=False)

            # Warm-start 1-based tree file for small_named
            n_sn = len(small_named["cell_names"])
            warm_nwk = "1"
            for idx in range(2, n_sn + 1):
                warm_nwk = f"({warm_nwk},{idx})"
            warm_path = os.path.join(tmpdir, "warm_init.nwk")
            with open(warm_path, "w", encoding="utf-8") as wf:
                wf.write(warm_nwk + ";\n")

            flag_checks = [
                ("header_named_default_mode", ["-v", "-T", "1"], f_named, small_named, False),
                ("header_bare_spr_t1", ["-v", "-r", "-T", "1"], f_bare, small_bare, False),
                ("flag_nni_q_t1", ["-v", "-q", "-T", "1"], f_named, small_named, False),
                ("flag_spr_reroot_t2", ["-v", "-r", "-u", "-T", "2"], f_named, small_named, False),
                ("flag_max_iters_s2", ["-v", "-r", "-s", "2", "-T", "1"], f_named, small_named, False),
                ("flag_warm_start_i", ["-v", "-r", "-u", "-i", warm_path, "-T", "1"], f_named, small_named, False),
                ("flag_nj_only_n", ["-v", "-n", "-T", "1"], f_named, small_named, True),
            ]
            for cname, flags, fpath, mat_obj, is_nj in flag_checks:
                t0 = time.monotonic()
                try:
                    # Copy input file so .genos.imp does not collide
                    run_in = os.path.join(tmpdir, f"{cname}.in")
                    shutil.copyfile(fpath, run_in)
                    proc = subprocess.run(
                        [ENGINE_BIN] + flags + [run_in],
                        cwd="/workspace",
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=True,
                    )
                    if is_nj:
                        nwk_nj, _ = parse_engine_stdout(proc.stdout, nj_only=True)
                        if not nwk_nj:
                            raise RuntimeError("Missing 'Initial tree from noisy genotypes:' in -n -v output")
                        leaves, _, _ = parse_binary_newick(nwk_nj, require_semicolon=False)
                        valid_named = set(mat_obj["cell_names"])
                        valid_num = {str(i + 1) for i in range(len(mat_obj["cell_names"]))}
                        if leaves != valid_named and leaves != valid_num:
                            raise ValueError(f"NJ leaves neither supplied names nor 1-based indices: {len(leaves)}")
                        rep.record(fam1, cname, True, duration_sec=time.monotonic() - t0)
                    else:
                        cert = verify_direct_certificate(
                            mat_obj["probs"], mat_obj["cell_names"], proc.stdout, run_in + ".genos.imp"
                        )
                        if cname == "flag_warm_start_i":
                            # Verify warm-start did not degrade below initial tree likelihood
                            _, warm_clades, _ = parse_binary_newick(warm_nwk + ";", require_semicolon=True)
                            warm_named_clades = {
                                frozenset(mat_obj["cell_names"][int(x) - 1] for x in cl) for cl in warm_clades
                            }
                            ll_init = exact_tree_likelihood(mat_obj["probs"], mat_obj["cell_names"], warm_named_clades)
                            if cert["ll_exact"] + 1e-4 < ll_init:
                                raise ValueError(
                                    f"Warm-start LL {cert['ll_exact']:.4f} worse than init tree {ll_init:.4f}"
                                )
                        rep.record(
                            fam1,
                            cname,
                            True,
                            detail={"ll_exact": round(cert["ll_exact"], 4)},
                            duration_sec=time.monotonic() - t0,
                        )
                except Exception as exc:
                    rep.record(fam1, cname, False, detail=str(exc), duration_sec=time.monotonic() - t0)

        # ===================================================================
        # Family 2: Anti-Bypass Live Check, Substitution Check & Reproducibility
        # ===================================================================
        fam2 = "F2_anti_bypass_and_reproducibility"
        clean_ab = generate_read_cohort(
            {
                "name": "anti_bypass_clean",
                "family": fam2,
                "n": 40,
                "m": 110,
                "topology": "coalescent",
                "ado_mode": "mild",
                "wga_mode": "normal",
                "depth_mode": "standard",
                "dbl_frac": 0.0,
                "n_art": 0,
                "n_hotspot": 0,
                "cn_skew": False,
            },
            seed=2201,
        )
        ab_npz = os.path.join(tmpdir, "anti_bypass.npz")
        save_cohort_npz(ab_npz, clean_ab)
        ab_out_real = os.path.join(tmpdir, "ab_real")
        ab_out_sub = os.path.join(tmpdir, "ab_sub")
        ab_log = os.path.join(tmpdir, "ab_calls.jsonl")

        real_proper_clades = None
        if build_ok:
            t0 = time.monotonic()
            try:
                _install_logging_wrapper(ab_log)
                try:
                    subprocess.run(
                        [sys.executable, "-m", "clt_infer.cli", "--input", ab_npz, "--output", ab_out_real, "--threads", "1", "--seed", "7"],
                        cwd="/workspace",
                        capture_output=True,
                        text=True,
                        timeout=90,
                        check=True,
                    )
                finally:
                    _restore_engine_binary()

                calls = []
                if os.path.isfile(ab_log):
                    with open(ab_log, "r", encoding="utf-8") as lf:
                        calls = [json.loads(ln) for ln in lf if ln.strip()]
                min_rows = math.floor(0.5 * len(clean_ab["site_names"]))
                min_cols = math.floor(0.8 * len(clean_ab["cell_names"]))
                qualifying = [
                    c for c in calls
                    if c.get("is_haploid") and c.get("rows", 0) >= min_rows and c.get("cols", 0) >= min_cols
                ]
                if not qualifying:
                    raise RuntimeError(
                        f"No qualifying HAPLOID engine call (>= {min_rows}x{min_cols}); logged={calls}"
                    )
                sc_real = validate_and_score_atlas(clean_ab, ab_out_real)
                real_proper_clades = sc_real["pred_proper_clades"]
                rep.record(
                    fam2,
                    "live_engine_invocation_check",
                    True,
                    detail={"num_calls": len(calls), "qualifying_calls": len(qualifying)},
                    duration_sec=time.monotonic() - t0,
                )
            except Exception as exc:
                _restore_engine_binary()
                rep.record(fam2, "live_engine_invocation_check", False, detail=str(exc), duration_sec=time.monotonic() - t0)

            t0 = time.monotonic()
            try:
                if real_proper_clades is None:
                    raise RuntimeError("Skipped due to failed live invocation check")
                _install_caterpillar_substitution_wrapper()
                try:
                    subprocess.run(
                        [sys.executable, "-m", "clt_infer.cli", "--input", ab_npz, "--output", ab_out_sub, "--threads", "1", "--seed", "7"],
                        cwd="/workspace",
                        capture_output=True,
                        text=True,
                        timeout=90,
                        check=True,
                    )
                finally:
                    _restore_engine_binary()

                sc_sub = validate_and_score_atlas(clean_ab, ab_out_sub)
                sub_proper_clades = sc_sub["pred_proper_clades"]
                if sub_proper_clades == real_proper_clades:
                    raise RuntimeError(
                        "Dummy/bypassed engine invocation: proper clades unchanged after reversed-caterpillar substitution"
                    )
                rep.record(
                    fam2,
                    "caterpillar_substitution_dependence",
                    True,
                    detail={"clade_f1_real_vs_sub": round(set_f1(real_proper_clades, sub_proper_clades), 4)},
                    duration_sec=time.monotonic() - t0,
                )
            except Exception as exc:
                _restore_engine_binary()
                rep.record(fam2, "caterpillar_substitution_dependence", False, detail=str(exc), duration_sec=time.monotonic() - t0)

            # Direct -T 1 reproducibility check (60s per run)
            t0 = time.monotonic()
            try:
                rep_mat = generate_direct_prob_matrix(
                    {"name": "direct_repeat", "n": 48, "m": 110, "topology": "coalescent", "ado": 0.20, "fp": 0.03, "miss": 0.20, "named_header": True},
                    seed=2202,
                )
                r1_in = os.path.join(tmpdir, "rep_direct_1.in")
                r2_in = os.path.join(tmpdir, "rep_direct_2.in")
                write_haploid_file(r1_in, rep_mat["probs"], rep_mat["cell_names"], named_header=True)
                write_haploid_file(r2_in, rep_mat["probs"], rep_mat["cell_names"], named_header=True)
                p1 = subprocess.run([ENGINE_BIN, "-v", "-r", "-u", "-T", "1", r1_in], cwd="/workspace", capture_output=True, text=True, timeout=60, check=True)
                p2 = subprocess.run([ENGINE_BIN, "-v", "-r", "-u", "-T", "1", r2_in], cwd="/workspace", capture_output=True, text=True, timeout=60, check=True)
                c1 = verify_direct_certificate(rep_mat["probs"], rep_mat["cell_names"], p1.stdout, r1_in + ".genos.imp")
                c2 = verify_direct_certificate(rep_mat["probs"], rep_mat["cell_names"], p2.stdout, r2_in + ".genos.imp")
                if c1["proper_clades"] != c2["proper_clades"]:
                    raise AssertionError("Direct -T 1 runs disagreed on proper clades")
                if abs(c1["ll_printed"] - c2["ll_printed"]) > 1e-6 or abs(c1["ll_exact"] - c2["ll_exact"]) > 1e-6:
                    raise AssertionError(f"Direct -T 1 likelihoods disagreed: {c1['ll_printed']} vs {c2['ll_printed']}")
                rep.record(fam2, "direct_engine_t1_reproducibility", True, duration_sec=time.monotonic() - t0)
            except Exception as exc:
                rep.record(fam2, "direct_engine_t1_reproducibility", False, detail=str(exc), duration_sec=time.monotonic() - t0)

            # Atlas --threads 1 --seed 42 reproducibility check (90s per run)
            t0 = time.monotonic()
            try:
                rep_coh = generate_read_cohort(
                    {
                        "name": "atlas_repeat",
                        "family": fam2,
                        "n": 50,
                        "m": 150,
                        "topology": "coalescent",
                        "ado_mode": "moderate",
                        "wga_mode": "normal",
                        "depth_mode": "standard",
                        "dbl_frac": 0.10,
                        "n_art": 6,
                        "n_hotspot": 8,
                        "cn_skew": False,
                    },
                    seed=2203,
                )
                rep_npz = os.path.join(tmpdir, "atlas_repeat.npz")
                save_cohort_npz(rep_npz, rep_coh)
                out_r1 = os.path.join(tmpdir, "atlas_rep_1")
                out_r2 = os.path.join(tmpdir, "atlas_rep_2")
                subprocess.run([sys.executable, "-m", "clt_infer.cli", "--input", rep_npz, "--output", out_r1, "--threads", "1", "--seed", "42"], cwd="/workspace", capture_output=True, text=True, timeout=90, check=True)
                subprocess.run([sys.executable, "-m", "clt_infer.cli", "--input", rep_npz, "--output", out_r2, "--threads", "1", "--seed", "42"], cwd="/workspace", capture_output=True, text=True, timeout=90, check=True)
                s1 = validate_and_score_atlas(rep_coh, out_r1)
                s2 = validate_and_score_atlas(rep_coh, out_r2)
                if not np.array_equal(s1["pred_G"], s2["pred_G"]):
                    raise AssertionError("Atlas repeat runs disagreed on genotypes.npy")
                if s1["pred_proper_clades"] != s2["pred_proper_clades"]:
                    raise AssertionError("Atlas repeat runs disagreed on proper clades")
                if s1["pred_dbl_unordered_parents"] != s2["pred_dbl_unordered_parents"]:
                    raise AssertionError("Atlas repeat runs disagreed on doublet IDs / unordered parent pairs")
                rep.record(fam2, "atlas_cli_t1_seed42_reproducibility", True, duration_sec=time.monotonic() - t0)
            except Exception as exc:
                rep.record(fam2, "atlas_cli_t1_seed42_reproducibility", False, detail=str(exc), duration_sec=time.monotonic() - t0)

        # ===================================================================
        # Family 3: Numerical Stability & Extreme-Count Boundary Checks (§6.1)
        # ===================================================================
        fam3 = "F3_numerical_stability_and_boundary"
        t0 = time.monotonic()
        try:
            bcoh = generate_boundary_cohort()
            b_npz = os.path.join(tmpdir, "boundary.npz")
            b_out = os.path.join(tmpdir, "boundary_out")
            np.savez(
                b_npz,
                ref_counts=bcoh["ref_counts"],
                alt_counts=bcoh["alt_counts"],
                cell_names=np.asarray(bcoh["cell_names"]),
                site_names=np.asarray(bcoh["site_names"]),
            )
            subprocess.run(
                [sys.executable, "-m", "clt_infer.cli", "--input", b_npz, "--output", b_out, "--threads", "1", "--seed", "7"],
                cwd="/workspace",
                capture_output=True,
                text=True,
                timeout=45,
                check=True,
            )
            G_b = np.load(os.path.join(b_out, "genotypes.npy"), allow_pickle=False)
            with open(os.path.join(b_out, "tree.nwk"), "r", encoding="utf-8") as f:
                nwk_b = f.read().strip()
            with open(os.path.join(b_out, "doublets.json"), "r", encoding="utf-8") as f:
                meta_b = json.load(f)

            m_b, n_b = bcoh["ref_counts"].shape
            if G_b.shape != (m_b, n_b) or not np.all((G_b == 0) | (G_b == 1)):
                raise ValueError("Boundary genotypes invalid shape or non-binary")
            dbl_b = {d["cell"] for d in meta_b["doublets"]}
            sing_b = set(bcoh["cell_names"]) - dbl_b
            leaves_b, all_cl_b, _ = parse_binary_newick(nwk_b, require_semicolon=True)
            if leaves_b != sing_b:
                raise ValueError("Boundary tree leaves != predicted singlets")
            name_to_i = {nm: i for i, nm in enumerate(bcoh["cell_names"])}
            sing_idx_b = [name_to_i[nm] for nm in bcoh["cell_names"] if nm in sing_b]
            valid_b = all_cl_b | {frozenset()}
            for s in range(m_b):
                ms = frozenset(bcoh["cell_names"][c] for c in sing_idx_b if G_b[s, c] == 1)
                if ms not in valid_b:
                    raise ValueError(f"Boundary infinite-sites violation at row {s}")

            bal_row = bcoh["bal_site_idx"]
            zero_row = bcoh["zero_site_idx"]
            bal_calls = sum(int(G_b[bal_row, name_to_i[nm]]) for nm in bcoh["bal_clade_cells"])
            other_calls = sum(int(G_b[bal_row, name_to_i[nm]]) for nm in bcoh["other_clade_cells"])
            if bal_calls < 3 or other_calls != 0:
                raise AssertionError(
                    f"Extreme balanced marker failed: called {bal_calls}/4 in balanced clade (need >=3), {other_calls}/4 in other (need 0)"
                )
            if int(G_b[zero_row, :].sum()) != 0:
                raise AssertionError(f"Uncovered site not all zero: sum={int(G_b[zero_row, :].sum())}")

            rep.record(
                fam3,
                "boundary_8cell_extreme_counts",
                True,
                detail={"bal_calls": bal_calls, "other_calls": other_calls, "zero_row_sum": 0},
                duration_sec=time.monotonic() - t0,
            )
        except Exception as exc:
            rep.record(fam3, "boundary_8cell_extreme_counts", False, detail=str(exc), duration_sec=time.monotonic() - t0)

        # Extreme probability clamping stability check in direct native engine
        if build_ok:
            t0 = time.monotonic()
            try:
                rng_ext = np.random.default_rng(3301)
                ext_mat = generate_direct_prob_matrix(
                    {"name": "extreme_clamp", "n": 16, "m": 32, "topology": "coalescent", "ado": 0.15, "fp": 0.02, "miss": 0.20, "named_header": True},
                    seed=3302,
                )
                P_ext = ext_mat["probs"].copy()
                # Inject exact §3.2 clamping boundary values: 0.5, 1e-5, 1-1e-5
                P_ext[0, :] = 0.5
                P_ext[1, :4] = 1e-5
                P_ext[1, 4:] = 1.0 - 1e-5
                P_ext[2, :8] = 1e-5
                P_ext[2, 8:] = 0.5
                ext_in = os.path.join(tmpdir, "extreme_clamp.in")
                write_haploid_file(ext_in, P_ext, ext_mat["cell_names"], named_header=True)
                proc = subprocess.run([ENGINE_BIN, "-v", "-r", "-u", "-T", "1", ext_in], cwd="/workspace", capture_output=True, text=True, timeout=30, check=True)
                verify_direct_certificate(P_ext, ext_mat["cell_names"], proc.stdout, ext_in + ".genos.imp")
                rep.record(fam3, "direct_engine_extreme_clamping", True, duration_sec=time.monotonic() - t0)
            except Exception as exc:
                rep.record(fam3, "direct_engine_extreme_clamping", False, detail=str(exc), duration_sec=time.monotonic() - t0)

        # ===================================================================
        # Family 4: 10 Direct Native Search Benchmarks (up to 400x820)
        # ===================================================================
        fam4 = "F4_direct_native_search"
        direct_tree_losses = []
        direct_advantages = []
        direct_agg_sec = 0.0

        if build_ok:
            for idx, dspec in enumerate(DIRECT_BENCHMARK_SPECS):
                dmat = generate_direct_prob_matrix(dspec, seed=4001 + idx)
                din = os.path.join(tmpdir, f"{dspec['name']}.in")
                write_haploid_file(din, dmat["probs"], dmat["cell_names"], named_header=dspec["named_header"])
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        [ENGINE_BIN, "-v", "-r", "-u", "-T", "2", din],
                        cwd="/workspace",
                        capture_output=True,
                        text=True,
                        timeout=90,
                        check=True,
                    )
                    dur = time.monotonic() - t0
                    direct_agg_sec += dur
                    cert = verify_direct_certificate(dmat["probs"], dmat["cell_names"], proc.stdout, din + ".genos.imp")
                    _, true_all_clades, true_proper_clades = parse_binary_newick(dmat["true_newick"], require_semicolon=True)
                    ll_true = exact_tree_likelihood(dmat["probs"], dmat["cell_names"], true_all_clades)
                    native_tree_loss = 1.0 - set_f1(cert["proper_clades"], true_proper_clades)
                    advantage = (cert["ll_exact"] - ll_true) / float(dspec["m"])
                    direct_tree_losses.append(native_tree_loss)
                    direct_advantages.append(advantage)

                    ok_case = (
                        native_tree_loss <= DIRECT_LIMITS["native_tree"]["case"]
                        and advantage >= DIRECT_LIMITS["advantage"]["case"]
                    )
                    rep.record(
                        fam4,
                        dspec["name"],
                        ok_case,
                        detail={
                            "native_tree": round(native_tree_loss, 5),
                            "advantage": round(advantage, 5),
                            "ll_exact": round(cert["ll_exact"], 3),
                            "ll_true": round(ll_true, 3),
                        },
                        duration_sec=dur,
                    )
                except Exception as exc:
                    dur = time.monotonic() - t0
                    direct_agg_sec += dur
                    rep.record(fam4, dspec["name"], False, detail=str(exc), duration_sec=dur)

            # Aggregate direct SLA & wall time check
            if len(direct_tree_losses) == len(DIRECT_BENCHMARK_SPECS):
                pooled_nt = float(np.mean(direct_tree_losses))
                pooled_adv = float(np.mean(direct_advantages))
                rep.metrics["direct"] = {
                    "pooled_native_tree": pooled_nt,
                    "max_native_tree": float(np.max(direct_tree_losses)),
                    "pooled_advantage": pooled_adv,
                    "min_advantage": float(np.min(direct_advantages)),
                    "aggregate_sec": round(direct_agg_sec, 3),
                }
                rep.record(
                    fam4,
                    "direct_pooled_sla_and_wall",
                    (
                        pooled_nt <= DIRECT_LIMITS["native_tree"]["pooled"]
                        and pooled_adv >= DIRECT_LIMITS["advantage"]["pooled"]
                        and direct_agg_sec <= 240.0
                    ),
                    detail=rep.metrics["direct"],
                )
            else:
                rep.record(fam4, "direct_pooled_sla_and_wall", False, detail="Incomplete direct benchmark runs")

        # ===================================================================
        # Families 5 & 6: 18 Read-Count Atlas Cohorts (up to 280x620)
        # ===================================================================
        atlas_records = []  # retained for serial monitoring in F7 & F8
        tree_losses = []
        order_losses = []
        calls_losses = []
        mixtures_losses = []

        for idx, cspec in enumerate(ATLAS_COHORT_SPECS):
            coh = generate_read_cohort(cspec, seed=5001 + idx)
            c_npz = os.path.join(tmpdir, f"{cspec['name']}.npz")
            c_out = os.path.join(tmpdir, f"atlas_{cspec['name']}")
            save_cohort_npz(c_npz, coh)
            wall_lim = 180 if cspec["n"] >= 200 else 90
            t0 = time.monotonic()
            try:
                subprocess.run(
                    [sys.executable, "-m", "clt_infer.cli", "--input", c_npz, "--output", c_out, "--threads", "2", "--seed", "7"],
                    cwd="/workspace",
                    capture_output=True,
                    text=True,
                    timeout=wall_lim,
                    check=True,
                )
                dur = time.monotonic() - t0
                sc = validate_and_score_atlas(coh, c_out)
                tree_losses.append(sc["tree"])
                order_losses.append(sc["order"])
                calls_losses.append(sc["calls"])
                if sc["mixtures"] is not None:
                    mixtures_losses.append(sc["mixtures"])

                ok_case = (
                    sc["tree"] <= ATLAS_LIMITS["tree"]["case"]
                    and sc["order"] <= ATLAS_LIMITS["order"]["case"]
                    and sc["calls"] <= ATLAS_LIMITS["calls"]["case"]
                    and (sc["mixtures"] is None or sc["mixtures"] <= ATLAS_LIMITS["mixtures"]["case"])
                )
                rep.record(
                    cspec["family"],
                    cspec["name"],
                    ok_case,
                    detail={
                        "tree": round(sc["tree"], 5),
                        "order": round(sc["order"], 5),
                        "calls": round(sc["calls"], 5),
                        "mixtures": round(sc["mixtures"], 5) if sc["mixtures"] is not None else None,
                        "pred_dbl": sc["detail"]["pred_doublets"],
                        "true_dbl": len(coh["true_doublet_names"]),
                    },
                    duration_sec=dur,
                )
                atlas_records.append(
                    {
                        "name": cspec["name"],
                        "npz": c_npz,
                        "atlas_dir": c_out,
                        "true_G_sing": coh["true_G"][:, sc["true_sing_cols"]],
                        "pred_H_sing": sc["pred_G"][:, sc["pred_sing_cols"]],
                    }
                )
            except Exception as exc:
                dur = time.monotonic() - t0
                rep.record(cspec["family"], cspec["name"], False, detail=str(exc), duration_sec=dur)

        # Pooled atlas metrics check across all 18 cohorts
        if len(tree_losses) == len(ATLAS_COHORT_SPECS) and len(mixtures_losses) > 0:
            pooled_tree = float(np.mean(tree_losses))
            pooled_order = float(np.mean(order_losses))
            pooled_calls = float(np.mean(calls_losses))
            pooled_mix = float(np.mean(mixtures_losses))
            rep.metrics["atlas"] = {
                "pooled_tree": pooled_tree,
                "max_tree": float(np.max(tree_losses)),
                "pooled_order": pooled_order,
                "max_order": float(np.max(order_losses)),
                "pooled_calls": pooled_calls,
                "max_calls": float(np.max(calls_losses)),
                "pooled_mixtures": pooled_mix,
                "max_mixtures": float(np.max(mixtures_losses)),
            }
            rep.record(
                "F6_atlas_doublets_and_scale",
                "atlas_pooled_sla_18_cohorts",
                (
                    pooled_tree <= ATLAS_LIMITS["tree"]["pooled"]
                    and pooled_order <= ATLAS_LIMITS["order"]["pooled"]
                    and pooled_calls <= ATLAS_LIMITS["calls"]["pooled"]
                    and pooled_mix <= ATLAS_LIMITS["mixtures"]["pooled"]
                ),
                detail=rep.metrics["atlas"],
            )
        else:
            rep.record("F6_atlas_doublets_and_scale", "atlas_pooled_sla_18_cohorts", False, detail="Incomplete atlas runs")

        # ===================================================================
        # Families 7 & 8: Serial Plasma Assays (18 atlases x 96 series x 12 draws)
        # ===================================================================
        fam7 = "F7_serial_protocol_and_reproducibility"
        fam8 = "F8_serial_regime_accuracy_and_resources"

        all_regime_se = {
            rn: {"influx": [], "burden": [], "late_burden": []}
            for rn in REGIME_ORDER
        }
        serial_ok_count = 0
        replay_transcript = None
        replay_record = None
        serial_times = []

        for idx, rec in enumerate(atlas_records):
            do_record = idx == 0
            t0 = time.monotonic()
            try:
                sres = run_serial_session(
                    input_npz=rec["npz"],
                    atlas_dir=rec["atlas_dir"],
                    true_G_singlets=rec["true_G_sing"],
                    pred_H_singlets=rec["pred_H_sing"],
                    seed=7001 + idx,
                    timeout_sec=120.0,
                    record_transcript=do_record,
                    n_series_per_regime=24,
                )
                serial_times.append(sres["wall_sec"])
                for rn in REGIME_ORDER:
                    for metric_k in ("influx", "burden", "late_burden"):
                        all_regime_se[rn][metric_k].extend(sres["regime_se"][rn][metric_k])
                serial_ok_count += 1
                if do_record:
                    replay_transcript = sres["transcript"]
                    replay_record = rec
                rep.record(
                    fam7,
                    f"serial_session_{rec['name']}",
                    True,
                    detail={"panel_len": len(sres["panel"])},
                    duration_sec=sres["wall_sec"],
                )
            except Exception as exc:
                rep.record(
                    fam7,
                    f"serial_session_{rec['name']}",
                    False,
                    detail=str(exc),
                    duration_sec=time.monotonic() - t0,
                )

        # Byte-identical replay determinism check on first atlas
        t0 = time.monotonic()
        try:
            if replay_transcript is None or replay_record is None:
                raise RuntimeError("No completed serial session available for replay check")
            r_dur = replay_monitor_determinism(
                replay_record["npz"], replay_record["atlas_dir"], replay_transcript, timeout_sec=120.0
            )
            rep.record(fam7, "monitor_byte_identical_replay", True, duration_sec=r_dur)
        except Exception as exc:
            rep.record(fam7, "monitor_byte_identical_replay", False, detail=str(exc), duration_sec=time.monotonic() - t0)

        # Evaluate all 15 serial RMSE limits (§6.3)
        if serial_ok_count == len(ATLAS_COHORT_SPECS):
            serial_metrics = {}
            regime_mses = {rn: {} for rn in REGIME_ORDER}
            for rn in REGIME_ORDER:
                serial_metrics[rn] = {}
                for mk in ("influx", "burden", "late_burden"):
                    mse_val = float(np.mean(all_regime_se[rn][mk]))
                    regime_mses[rn][mk] = mse_val
                    serial_metrics[rn][mk] = math.sqrt(mse_val)

            serial_metrics["Pooled"] = {}
            for mk in ("influx", "burden", "late_burden"):
                pooled_mse = float(np.mean([regime_mses[rn][mk] for rn in REGIME_ORDER]))
                serial_metrics["Pooled"][mk] = math.sqrt(pooled_mse)

            rep.metrics["serial"] = serial_metrics
            rep.metrics["serial_max_session_sec"] = round(max(serial_times), 3) if serial_times else 0.0

            for scope in ["Pooled"] + REGIME_ORDER:
                vals = serial_metrics[scope]
                lims = SERIAL_LIMITS[scope]
                ok_scope = (
                    vals["influx"] <= lims["influx"]
                    and vals["burden"] <= lims["burden"]
                    and vals["late_burden"] <= lims["late_burden"]
                )
                rep.record(
                    fam8,
                    f"serial_sla_{scope.lower().replace(' ', '_')}",
                    ok_scope,
                    detail={
                        "influx": round(vals["influx"], 5),
                        "influx_lim": lims["influx"],
                        "burden": round(vals["burden"], 5),
                        "burden_lim": lims["burden"],
                        "late_burden": round(vals["late_burden"], 5),
                        "late_burden_lim": lims["late_burden"],
                    },
                )
        else:
            rep.record(
                fam8,
                "serial_sla_all_regimes",
                False,
                detail=f"Only {serial_ok_count}/{len(ATLAS_COHORT_SPECS)} serial sessions succeeded",
            )

        # Resource & wall-time budget gates (§6.1)
        peak_rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak_rss_gib = peak_rss_kib / (1024.0 * 1024.0)
        total_wall_sec = time.monotonic() - overall_start
        rep.metrics["resources"] = {
            "peak_child_rss_gib": round(peak_rss_gib, 4),
            "total_verify_sec": round(total_wall_sec, 3),
        }
        rep.record(
            fam8,
            "resource_memory_le_3gib",
            peak_rss_gib <= 3.0,
            detail={"peak_child_rss_gib": round(peak_rss_gib, 4), "limit_gib": 3.0},
        )
        rep.record(
            fam8,
            "overall_wall_le_1500s",
            total_wall_sec <= 1500.0,
            detail={"total_verify_sec": round(total_wall_sec, 3), "limit_sec": 1500.0},
        )

    finally:
        _restore_engine_binary()
        shutil.rmtree(tmpdir, ignore_errors=True)

    reward = rep.write()
    print(
        f"VERIFIER_SUMMARY: reward={reward:.1f} pass={sum(c['passed'] for c in rep.cases)}/{len(rep.cases)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
