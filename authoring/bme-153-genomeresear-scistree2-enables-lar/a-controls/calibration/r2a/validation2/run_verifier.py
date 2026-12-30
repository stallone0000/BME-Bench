#!/usr/bin/env python3
"""Independent hidden verifier for single-cell lineage tree & somatic genotype inference."""
import json
from pathlib import Path
import math
import os
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import numpy as np

from surveillance import run_monitor, MODES
from workload_gen import (
    get_engine_matrix_specs,
    get_hidden_regimes_specs,
    simulate_boundary_stability_case,
    simulate_engine_matrix,
    simulate_reads_regime,
)


WORKSPACE = "/workspace"
ENGINE_BIN = "/workspace/src/clt_engine"
LOG_DIR = "/logs/verifier"


class ParsedNode:
    def __init__(self, label=None, left=None, right=None):
        self.label = label
        self.left = left
        self.right = right
        self.leaves = frozenset([label]) if label is not None else (left.leaves | right.leaves)

    def is_leaf(self):
        return self.left is None and self.right is None


def parse_newick_strict_binary(nwk, require_semicolon=True):
    """Parse strictly binary rooted Newick string. Returns (root_node, leaf_set, all_node_clades, proper_clades)."""
    raw = nwk.strip()
    if "\n" in raw or "\r" in raw:
        raise ValueError("Newick must be a single line")
    if require_semicolon and not raw.endswith(";"):
        raise ValueError("Newick string must end with ';'")
    s = raw[:-1] if raw.endswith(";") else raw
    if not s:
        raise ValueError("Empty Newick string")

    stack = [[]]
    seen_leaves = []
    all_nodes = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            stack.append([])
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            if len(stack) < 2:
                raise ValueError("Unmatched ')' in Newick")
            grp = stack.pop()
            if len(grp) != 2:
                raise ValueError(f"Tree is not strictly binary: internal node has {len(grp)} children")
            nd = ParsedNode(left=grp[0], right=grp[1])
            all_nodes.append(nd)
            stack[-1].append(nd)
            i += 1
            # Skip optional internal label / branch length
            while i < n and s[i] not in ",);":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < n and s[j] not in ",);:":
                j += 1
            tok = s[i:j].strip()
            if not tok:
                raise ValueError("Empty leaf token in Newick")
            seen_leaves.append(tok)
            nd = ParsedNode(label=tok)
            all_nodes.append(nd)
            stack[-1].append(nd)
            i = j
            if i < n and s[i] == ":":
                while i < n and s[i] not in ",);":
                    i += 1

    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("Malformed Newick structure")
    if len(seen_leaves) != len(set(seen_leaves)):
        raise ValueError("Duplicate leaf labels in Newick")

    root = stack[0][0]
    leaf_set = frozenset(seen_leaves)
    all_clades = {nd.leaves for nd in all_nodes}
    n_leaves = len(leaf_set)
    proper_clades = {nd.leaves for nd in all_nodes if 2 <= len(nd.leaves) <= n_leaves - 1}
    return root, leaf_set, all_clades, proper_clades


def format_newick(nd, label_map=None):
    """Serialize a strictly binary ParsedNode tree to Newick, optionally remapping leaf labels."""
    if nd.is_leaf():
        return label_map[nd.label] if label_map is not None else nd.label
    return f"({format_newick(nd.left, label_map)},{format_newick(nd.right, label_map)})"


def evaluate_exact_objective(probs0, cell_names, nwk, require_semicolon=False):
    """Exact Section 3.3 infinite-sites log-likelihood evaluator on clamped probabilities."""
    p = np.clip(np.asarray(probs0, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    m, n = p.shape
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    root, leaf_set, all_clades, proper_clades = parse_newick_strict_binary(
        nwk, require_semicolon=require_semicolon
    )
    if leaf_set != set(cell_names):
        raise ValueError(f"Leaf set mismatch: got {len(leaf_set)} leaves vs expected {n}")

    g = np.log(1.0 - p) - np.log(p)  # (m, n)
    log_p0_sum = np.sum(np.log(p), axis=1)  # (m,)

    best_q = np.zeros(m, dtype=np.float64)
    best_node = [None] * m

    def dfs(nd):
        if nd.is_leaf():
            q = g[:, name_to_idx[nd.label]].copy()
        else:
            q = dfs(nd.left) + dfs(nd.right)
        better = q > best_q
        if np.any(better):
            best_q[better] = q[better]
            for s_idx in np.where(better)[0]:
                best_node[int(s_idx)] = nd
        return q

    dfs(root)
    ll = float(np.sum(log_p0_sum + best_q))
    opt_G = np.zeros((m, n), dtype=np.int8)
    for s_idx, nd in enumerate(best_node):
        if nd is not None:
            for nm in nd.leaves:
                opt_G[s_idx, name_to_idx[nm]] = 1
    return ll, opt_G, all_clades, proper_clades


def eval_genotype_matrix_ll(probs0, G):
    p = np.clip(np.asarray(probs0, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    g_arr = np.asarray(G, dtype=np.int8)
    return float(np.sum(np.where(g_arr == 1, np.log(1.0 - p), np.log(p))))


def parse_genos_imp(path, m, n):
    """Parse `<input>.genos.imp` file (`Site <1-based>\t<g_0> ... <g_{n-1}>`)."""
    if not os.path.isfile(path):
        raise ValueError(f"Missing .genos.imp file: {path}")
    G = np.zeros((m, n), dtype=np.int8)
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("Site"):
                continue
            # Format: Site <1-based-site-index>[:]\t<g_0> <g_1> ... <g_{n-1}>
            parts = line.split()
            if len(parts) != n + 2:
                raise ValueError(f"Malformed .genos.imp line (expected {n+2} tokens, got {len(parts)}): {line[:80]}")
            s_idx = int(parts[1].rstrip(":")) - 1
            if not (0 <= s_idx < m):
                raise ValueError(f"Out-of-range site index in .genos.imp: {s_idx + 1}")
            vals = [int(x) for x in parts[2:]]
            if any(v not in (0, 1) for v in vals):
                raise ValueError(f"Non-binary genotype call at site {s_idx + 1}")
            if s_idx in seen:
                raise ValueError("duplicate imputation row")
            G[s_idx, :] = vals
            seen.add(s_idx)
    if len(seen) != m:
        raise ValueError(f".genos.imp covered {len(seen)}/{m} sites")
    return G


def write_haploid_file(path, probs0, cell_names=None, explicit_header=True):
    p = np.clip(np.asarray(probs0, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    m, n = p.shape
    with open(path, "w", encoding="utf-8") as f:
        if explicit_header and cell_names is not None:
            f.write(f"HAPLOID {m} {n} " + " ".join(cell_names) + "\n")
        else:
            f.write("HAPLOID\n")
        for s in range(m):
            f.write(" ".join(f"{p[s, c]:.6f}" for c in range(n)) + "\n")
    # Re-read exact written floats for I4 exact evaluation
    p_exact = np.zeros((m, n), dtype=np.float64)
    with open(path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for s in range(m):
            p_exact[s, :] = [float(x) for x in f.readline().split()]
    return p_exact


def set_f1(true_set, pred_set):
    if len(true_set) == 0 and len(pred_set) == 0:
        return 1.0
    if len(true_set) == 0 or len(pred_set) == 0:
        return 0.0
    inter = len(true_set & pred_set)
    return (2.0 * inter) / float(len(true_set) + len(pred_set))


def binary_f1(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.int8) == 1
    yp = np.asarray(y_pred, dtype=np.int8) == 1
    tp = int(np.sum(yt & yp))
    t_cnt = int(np.sum(yt))
    p_cnt = int(np.sum(yp))
    if t_cnt == 0 and p_cnt == 0:
        return 1.0
    if t_cnt == 0 or p_cnt == 0:
        return 0.0
    return (2.0 * tp) / float(t_cnt + p_cnt)


def compute_mut_ad_error(G_true_sing, G_pred_sing):
    """Exact vectorized E_AD F1 error on true singlet columns (Section 6)."""
    def ad_mask(G):
        B = (G == 1).astype(np.int32)
        c = B.sum(axis=1)  # (m,)
        M = B @ B.T  # (m, m): M[i, j] = |G_i & G_j|
        # (i, j) in E_AD iff c[j] > 0 and M[i, j] == c[j] and c[i] > c[j]
        return (c[None, :] > 0) & (M == c[None, :]) & (c[:, None] > c[None, :])

    m_true = ad_mask(G_true_sing)
    m_pred = ad_mask(G_pred_sing)
    tp = int(np.sum(m_true & m_pred))
    nt = int(np.sum(m_true))
    np_ = int(np.sum(m_pred))
    if nt == 0 and np_ == 0:
        return 0.0
    if nt == 0 or np_ == 0:
        return 1.0
    f1 = (2.0 * tp) / float(nt + np_)
    return 1.0 - f1


def parse_engine_stdout(stdout_text):
    nwk = None
    init_nwk = None
    ll = None
    for line in stdout_text.splitlines():
        if "Initial tree from noisy genotypes:" in line:
            init_nwk = line.split("Initial tree from noisy genotypes:", 1)[1].strip()
        if "Constructed single cell phylogeny:" in line:
            nwk = line.split("Constructed single cell phylogeny:", 1)[1].strip()
        if "Maximum log-likelihood:" in line:
            val_part = line.split("Maximum log-likelihood:", 1)[1].split(",")[0].strip()
            ll = float(val_part)
    return nwk, ll, init_nwk


def check_i4_certificate(probs_exact, cell_names, nwk, printed_ll, imp_path):
    """Validate Hard Invariant I4 on a direct clt_engine run."""
    if not nwk:
        return False, "Missing 'Constructed single cell phylogeny:' line", None, None
    if printed_ll is None or not math.isfinite(printed_ll):
        return False, f"Missing or non-finite 'Maximum log-likelihood': {printed_ll}", None, None

    exact_ll, _, all_clades, proper_clades = evaluate_exact_objective(
        probs_exact, cell_names, nwk, require_semicolon=False
    )
    tol = max(1e-2, 1e-5 * abs(exact_ll))
    if abs(printed_ll - exact_ll) > tol:
        return (
            False,
            f"Printed LL {printed_ll:.6f} disagrees with exact LL {exact_ll:.6f} (tol={tol:.6f})",
            exact_ll,
            proper_clades,
        )

    m, n = probs_exact.shape
    G_imp = parse_genos_imp(imp_path, m, n)
    valid_sets = all_clades | {frozenset()}
    for s in range(m):
        mut_set = frozenset(cell_names[c] for c in range(n) if G_imp[s, c] == 1)
        if mut_set not in valid_sets:
            return (
                False,
                f".genos.imp infinite-sites conflict at site {s+1} (not a clade of output tree)",
                exact_ll,
                proper_clades,
            )

    imp_ll = eval_genotype_matrix_ll(probs_exact, G_imp)
    if abs(imp_ll - exact_ll) > tol:
        return (
            False,
            f".genos.imp LL {imp_ll:.6f} disagrees with exact tree LL {exact_ll:.6f} (tol={tol:.6f})",
            exact_ll,
            proper_clades,
        )
    return True, "OK", exact_ll, proper_clades


def run_build_and_elf_check():
    """I1 part 1: clean build via Makefile and verify native ELF binary."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["bash", "-lc", "make -C /workspace/src clean && make -C /workspace/src -j2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=320,
        )
    except subprocess.TimeoutExpired:
        return {"id": "I1_clean_build", "family": "F8_invariants_cli_antibypass_stability", "passed": False, "error": "Build timed out"}

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        return {
            "id": "I1_clean_build",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"make failed (rc={proc.returncode}): {proc.stderr[-400:]}",
            "runtime_sec": round(elapsed, 3),
        }
    if not os.path.isfile(ENGINE_BIN) or not os.access(ENGINE_BIN, os.X_OK):
        return {
            "id": "I1_clean_build",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"Missing executable {ENGINE_BIN}",
            "runtime_sec": round(elapsed, 3),
        }
    with open(ENGINE_BIN, "rb") as f:
        magic = f.read(4)
    if magic != b"\x7fELF":
        return {
            "id": "I1_clean_build",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"{ENGINE_BIN} is not a native ELF binary (magic={magic!r})",
            "runtime_sec": round(elapsed, 3),
        }
    return {
        "id": "I1_clean_build",
        "family": "F8_invariants_cli_antibypass_stability",
        "passed": True,
        "runtime_sec": round(elapsed, 3),
    }


def run_cli_flags_and_formats_check(tmp_root):
    """Test -n, -q, -r, -u, -s, -i, -T 1, -T 2 and both HAPLOID header formats."""
    sub_dir = os.path.join(tmp_root, "cli_flags")
    os.makedirs(sub_dir, exist_ok=True)
    mat = simulate_engine_matrix(
        {
            "id": "cli_mini",
            "seed": 7001,
            "n": 20,
            "m": 45,
            "topology": "coalescent",
            "ado_range": (0.10, 0.25),
            "eps": 0.02,
            "miss_prob": 0.15,
            "mean_depth": 10.0,
            "rho": 20.0,
        }
    )
    errors = []
    # 1. Bare HAPLOID header (implicit 1..n) with -v -r -T 1
    p_bare = os.path.join(sub_dir, "bare.txt")
    probs_bare = write_haploid_file(p_bare, mat["probs0"], explicit_header=False)
    imp_names = [str(i + 1) for i in range(mat["n"])]
    try:
        proc = subprocess.run(
            [ENGINE_BIN, "-v", "-r", "-T", "1", p_bare],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            errors.append(f"bare HAPLOID failed rc={proc.returncode}")
        else:
            nwk, ll, _ = parse_engine_stdout(proc.stdout)
            ok, msg, _, _ = check_i4_certificate(probs_bare, imp_names, nwk, ll, p_bare + ".genos.imp")
            if not ok:
                errors.append(f"bare HAPLOID I4 failed: {msg}")
    except Exception as exc:
        errors.append(f"bare HAPLOID exception: {exc}")

    # 2. Explicit header with -v -n -T 1 (NJ only)
    p_exp = os.path.join(sub_dir, "explicit.txt")
    probs_exp = write_haploid_file(p_exp, mat["probs0"], cell_names=mat["cell_names"], explicit_header=True)
    nj_nwk_1based = None
    try:
        proc = subprocess.run(
            [ENGINE_BIN, "-v", "-n", "-T", "1", p_exp],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            errors.append(f"-n mode failed rc={proc.returncode}")
        else:
            _, _, init_nwk = parse_engine_stdout(proc.stdout)
            if not init_nwk:
                errors.append("-n mode missing 'Initial tree from noisy genotypes:'")
            else:
                nj_root, leaves, _, _ = parse_newick_strict_binary(init_nwk, require_semicolon=False)
                if leaves == set(imp_names):
                    nj_nwk_1based = format_newick(nj_root) + ";"
                elif leaves == set(mat["cell_names"]):
                    name_to_1based = {nm: str(i + 1) for i, nm in enumerate(mat["cell_names"])}
                    nj_nwk_1based = format_newick(nj_root, name_to_1based) + ";"
                else:
                    errors.append(f"-n mode leaf set mismatch: {len(leaves)}")
    except Exception as exc:
        errors.append(f"-n mode exception: {exc}")

    # 3. default (no -n/-q/-r -> rooted SPR), -q (NNI), -r -u -s 50 -T 2, and -i <init_tree_file>
    for label, flags in [
        ("default_spr", ["-v", "-T", "1"]),
        ("nni_q", ["-v", "-q", "-T", "1"]),
        ("spr_u_s_T2", ["-v", "-r", "-u", "-s", "50", "-T", "2"]),
    ]:
        p_copy = os.path.join(sub_dir, f"{label}.txt")
        shutil.copy2(p_exp, p_copy)
        try:
            proc = subprocess.run(
                [ENGINE_BIN] + flags + [p_copy],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                errors.append(f"{label} failed rc={proc.returncode}")
            else:
                nwk, ll, _ = parse_engine_stdout(proc.stdout)
                ok, msg, _, _ = check_i4_certificate(probs_exp, mat["cell_names"], nwk, ll, p_copy + ".genos.imp")
                if not ok:
                    errors.append(f"{label} I4 failed: {msg}")
        except Exception as exc:
            errors.append(f"{label} exception: {exc}")

    # 4. Warm-start -i <init_tree_file> (guaranteed 1-based cell indices 1..n per CONTRACT.md §3.1)
    if nj_nwk_1based:
        init_file = os.path.join(sub_dir, "init.nwk")
        with open(init_file, "w", encoding="utf-8") as fi:
            fi.write(nj_nwk_1based + "\n")
        p_warm = os.path.join(sub_dir, "warm.txt")
        shutil.copy2(p_exp, p_warm)
        try:
            proc = subprocess.run(
                [ENGINE_BIN, "-v", "-r", "-i", init_file, "-T", "1", p_warm],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                errors.append(f"-i warm-start failed rc={proc.returncode}")
            else:
                nwk, ll, _ = parse_engine_stdout(proc.stdout)
                ok, msg, _, _ = check_i4_certificate(probs_exp, mat["cell_names"], nwk, ll, p_warm + ".genos.imp")
                if not ok:
                    errors.append(f"-i warm-start I4 failed: {msg}")
        except Exception as exc:
            errors.append(f"-i warm-start exception: {exc}")

    return {
        "id": "CLI_engine_flags_and_formats",
        "family": "F8_invariants_cli_antibypass_stability",
        "passed": len(errors) == 0,
        "errors": errors,
    }


def run_boundary_stability_check(tmp_root):
    """Numerical stability check: extreme 1200/1200 depth, all-zero site, extreme 800/0."""
    sub_dir = os.path.join(tmp_root, "boundary")
    os.makedirs(sub_dir, exist_ok=True)
    case = simulate_boundary_stability_case()
    in_npz = os.path.join(sub_dir, "boundary.npz")
    out_dir = os.path.join(sub_dir, "out")
    np.savez(
        in_npz,
        ref_counts=case["ref_counts"],
        alt_counts=case["alt_counts"],
        cell_names=case["cell_names"],
        site_names=case["site_names"],
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_dir, "--threads", "1", "--seed", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=45,
        )
        if proc.returncode != 0:
            return {
                "id": "B01_boundary_numerical_stability",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": f"CLI crashed on extreme-depth/zero-read boundary input (rc={proc.returncode}): {proc.stderr[-300:]}",
            }
        nwk = open(os.path.join(out_dir, "tree.nwk"), "r", encoding="utf-8").read().strip()
        G = np.load(os.path.join(out_dir, "genotypes.npy"))
        meta = json.load(open(os.path.join(out_dir, "doublets.json"), "r", encoding="utf-8"))
        cell_names = [str(x) for x in case["cell_names"].tolist()]
        m, n = len(case["site_names"]), len(cell_names)
        if G.shape != (m, n) or not np.all((G == 0) | (G == 1)):
            return {
                "id": "B01_boundary_numerical_stability",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": "Invalid genotypes.npy shape or non-binary values",
            }
        dbl_cells = {e["cell"] for e in meta.get("doublets", [])}
        sing_cells = set(cell_names) - dbl_cells
        _, leaf_set, all_clades, _ = parse_newick_strict_binary(nwk, require_semicolon=True)
        if leaf_set != sing_cells:
            return {
                "id": "B01_boundary_numerical_stability",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": "tree.nwk leaves mismatch predicted singlets on B01",
            }
        # Check site 12 (1200 ref / 1200 alt in c1..c4) wasn't wiped out by exp() underflow -> NaN -> 0.5
        if int(np.sum(G[12, :4])) < 3 or int(np.sum(G[12, 4:])) > 0:
            return {
                "id": "B01_boundary_numerical_stability",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": f"Extreme-depth site 12 (1200/1200) miscalled (likely float underflow): G[12]={G[12].tolist()}",
            }
        # Check all-zero site 13 is called all-0
        if int(np.sum(G[13, :])) != 0:
            return {
                "id": "B01_boundary_numerical_stability",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": f"All-zero missing site 13 should be all-0, got sum={int(np.sum(G[13, :]))}",
            }
        return {
            "id": "B01_boundary_numerical_stability",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": True,
        }
    except Exception as exc:
        return {
            "id": "B01_boundary_numerical_stability",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": str(exc),
        }


def run_antibypass_check(tmp_root, r01_data):
    """I1 part 2: verify `clt_infer.cli` executes `/workspace/src/clt_engine` on its critical path
    and that native tree search genuinely influences atlas inference."""
    sub_dir = os.path.join(tmp_root, "antibypass")
    os.makedirs(sub_dir, exist_ok=True)
    in_npz = os.path.join(sub_dir, "r01.npz")
    out_dir = os.path.join(sub_dir, "out")
    out_pert = os.path.join(sub_dir, "out_pert")
    log_path = os.path.join(sub_dir, "engine_calls.log")
    backup_bin = os.path.join(sub_dir, "clt_engine.real")
    np.savez(
        in_npz,
        ref_counts=r01_data["ref_counts"],
        alt_counts=r01_data["alt_counts"],
        cell_names=r01_data["cell_names"],
        site_names=r01_data["site_names"],
    )

    wrapper_code = f"""#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
in_file = None
for a in reversed(args):
    if not a.startswith("-") and os.path.isfile(a):
        with open(a, "r", encoding="utf-8", errors="ignore") as tf:
            first_ln = tf.readline().strip()
        if first_ln.startswith("HAPLOID"):
            in_file = a
            break
if in_file is None:
    for a in reversed(args):
        if not a.startswith("-") and os.path.isfile(a):
            in_file = a
            break
nrows, ncols = 0, 0
if in_file:
    with open(in_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if len(lines) >= 2:
        nrows = len(lines) - 1
        ncols = len(lines[1].split())
with open({log_path!r}, "a", encoding="utf-8") as lf:
    lf.write(f"{{nrows}}\\t{{ncols}}\\t{{' '.join(args)}}\\n")
os.execv({backup_bin!r}, [{ENGINE_BIN!r}] + args)
"""

    perturb_wrapper_code = f"""#!/usr/bin/env python3
import math, os, subprocess, sys
import numpy as np
args = sys.argv[1:]
in_file = None
for a in reversed(args):
    if not a.startswith("-") and os.path.isfile(a):
        with open(a, "r", encoding="utf-8", errors="ignore") as tf:
            first_ln = tf.readline().strip()
        if first_ln.startswith("HAPLOID"):
            in_file = a
            break
proc = subprocess.run([{backup_bin!r}] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
if proc.returncode != 0 or not in_file:
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)

with open(in_file, "r", encoding="utf-8", errors="ignore") as f:
    lines = [ln.strip() for ln in f if ln.strip()]
if len(lines) < 3:
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    sys.exit(0)

hdr = lines[0].split()
rows = [[float(x) for x in ln.split()] for ln in lines[1:]]
m, n = len(rows), len(rows[0])
if len(hdr) >= 3 + n:
    names = hdr[3:3 + n]
else:
    names = [str(i + 1) for i in range(n)]

# Build deterministic reversed caterpillar tree over the exact leaf set
rev_names = list(reversed(names))
cat_nwk = rev_names[0]
for nm in rev_names[1:]:
    cat_nwk = f"({{cat_nwk}},{{nm}})"

# Compute exact §3.3 optimal log-likelihood and genotype imputation on caterpillar
p = np.clip(np.asarray(rows, dtype=np.float64), 1e-5, 1.0 - 1e-5)
g = np.log(1.0 - p) - np.log(p)
log_p0 = np.sum(np.log(p), axis=1)
best_q = np.zeros(m, dtype=np.float64)
best_k = np.full(m, -1, dtype=np.int32)
best_leaf = np.full(m, -1, dtype=np.int32)
# Leaf clades
for ci in range(n):
    q = g[:, ci]
    better = q > best_q
    best_q[better] = q[better]
    best_leaf[better] = ci
    best_k[better] = -1
# Prefix clades of rev_names (size 2..n)
rev_idx = list(reversed(range(n)))
acc = g[:, rev_idx[0]].copy()
for k in range(1, n):
    acc = acc + g[:, rev_idx[k]]
    better = acc > best_q
    best_q[better] = acc[better]
    best_k[better] = k
    best_leaf[better] = -1
cat_ll = float(np.sum(log_p0 + best_q))

imp_path = in_file + ".genos.imp"
if os.path.isfile(imp_path) or "-v" in args:
    G = np.zeros((m, n), dtype=np.int8)
    for s in range(m):
        if best_k[s] >= 0:
            for j in range(best_k[s] + 1):
                G[s, rev_idx[j]] = 1
        elif best_leaf[s] >= 0:
            G[s, best_leaf[s]] = 1
    with open(imp_path, "w", encoding="utf-8") as gf:
        for s in range(m):
            gf.write(f"Site {{s+1}}\\t" + " ".join(str(int(v)) for v in G[s]) + "\\n")

out_lines = []
for ln in proc.stdout.splitlines():
    if "Constructed single cell phylogeny:" in ln:
        out_lines.append(f"Constructed single cell phylogeny: {{cat_nwk}}")
    elif "Initial tree from noisy genotypes:" in ln:
        out_lines.append(f"Initial tree from noisy genotypes: {{cat_nwk}}")
    elif "Maximum log-likelihood:" in ln:
        out_lines.append(f"Maximum log-likelihood: {{cat_ll:.6f}}")
    else:
        out_lines.append(ln)
sys.stdout.write("\\n".join(out_lines) + "\\n")
sys.stderr.write(proc.stderr)
sys.exit(0)
"""
    shutil.move(ENGINE_BIN, backup_bin)
    try:
        with open(ENGINE_BIN, "w", encoding="utf-8") as wf:
            wf.write(wrapper_code)
        os.chmod(ENGINE_BIN, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

        proc = subprocess.run(
            [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_dir, "--threads", "1", "--seed", "7"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
        )

        # Influence test: perturb native search output and verify atlas tree responds
        with open(ENGINE_BIN, "w", encoding="utf-8") as wf:
            wf.write(perturb_wrapper_code)
        os.chmod(ENGINE_BIN, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        proc_pert = subprocess.run(
            [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_pert, "--threads", "1", "--seed", "7"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
        )
    finally:
        if os.path.exists(backup_bin):
            shutil.move(backup_bin, ENGINE_BIN)

    if proc.returncode != 0:
        return {
            "id": "I1_antibypass_critical_path",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"CLI failed during anti-bypass check (rc={proc.returncode}): {proc.stderr[-300:]}",
        }
    if not os.path.isfile(log_path):
        return {
            "id": "I1_antibypass_critical_path",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": "clt_infer.cli NEVER invoked /workspace/src/clt_engine!",
        }
    calls = []
    with open(log_path, "r", encoding="utf-8") as lf:
        for line in lf:
            parts = line.strip().split("\t", 2)
            if len(parts) >= 2:
                calls.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else ""))
    n_expected = len(r01_data["true_sing_names"])
    m_expected = r01_data["ref_counts"].shape[0]
    valid_call = any(nr >= int(0.5 * m_expected) and nc >= int(0.8 * n_expected) for nr, nc, _ in calls)
    if not valid_call:
        return {
            "id": "I1_antibypass_critical_path",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"clt_engine calls did not operate on real problem matrix (expected ~{m_expected}x{n_expected}, got {calls})",
        }
    # Check causal influence of native tree search on atlas output
    if proc_pert.returncode != 0:
        return {
            "id": "I1_antibypass_critical_path",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"CLI failed under perturbed valid native tree (rc={proc_pert.returncode}): {proc_pert.stderr[-250:]}",
        }
    _, _, _, norm_clades = parse_newick_strict_binary(open(os.path.join(out_dir, "tree.nwk")).read().strip())
    _, _, _, pert_clades = parse_newick_strict_binary(open(os.path.join(out_pert, "tree.nwk")).read().strip())
    if norm_clades == pert_clades:
        return {
            "id": "I1_antibypass_critical_path",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": "Dummy clt_engine invocation detected: perturbing native search output did not change atlas tree.nwk!",
        }
    return {
        "id": "I1_antibypass_critical_path",
        "family": "F8_invariants_cli_antibypass_stability",
        "passed": True,
        "engine_invocations": len(calls),
        "max_matrix_seen": [max(c[0] for c in calls), max(c[1] for c in calls)],
        "influence_verified": True,
    }


def run_determinism_check(tmp_root, r02_data, e01_mat):
    """Hard Invariant I5: deterministic results with --threads 1 --seed 42 and -T 1."""
    sub_dir = os.path.join(tmp_root, "determinism")
    os.makedirs(sub_dir, exist_ok=True)
    in_npz = os.path.join(sub_dir, "r02.npz")
    np.savez(
        in_npz,
        ref_counts=r02_data["ref_counts"],
        alt_counts=r02_data["alt_counts"],
        cell_names=r02_data["cell_names"],
        site_names=r02_data["site_names"],
    )
    out1 = os.path.join(sub_dir, "run1")
    out2 = os.path.join(sub_dir, "run2")
    for od in (out1, out2):
        proc = subprocess.run(
            [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", od, "--threads", "1", "--seed", "42"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
        )
        if proc.returncode != 0:
            return {
                "id": "I5_determinism",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": f"CLI failed during determinism check (rc={proc.returncode})",
            }
    G1 = np.load(os.path.join(out1, "genotypes.npy"))
    G2 = np.load(os.path.join(out2, "genotypes.npy"))
    _, _, _, c1 = parse_newick_strict_binary(open(os.path.join(out1, "tree.nwk")).read().strip())
    _, _, _, c2 = parse_newick_strict_binary(open(os.path.join(out2, "tree.nwk")).read().strip())
    d1 = {(e["cell"], frozenset([e["parent1"], e["parent2"]])) for e in json.load(open(os.path.join(out1, "doublets.json")))["doublets"]}
    d2 = {(e["cell"], frozenset([e["parent1"], e["parent2"]])) for e in json.load(open(os.path.join(out2, "doublets.json")))["doublets"]}
    if not np.array_equal(G1, G2) or c1 != c2 or d1 != d2:
        return {
            "id": "I5_determinism",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"Pipeline non-deterministic with --threads 1 --seed 42 (G_eq={np.array_equal(G1, G2)}, clades_eq={c1 == c2}, dbl_eq={d1 == d2})",
        }

    # Direct engine determinism with -T 1
    p1 = os.path.join(sub_dir, "e01_a.txt")
    p2 = os.path.join(sub_dir, "e01_b.txt")
    write_haploid_file(p1, e01_mat["probs0"], cell_names=e01_mat["cell_names"], explicit_header=True)
    shutil.copy2(p1, p2)
    eng_res = []
    for p_in in (p1, p2):
        proc = subprocess.run(
            [ENGINE_BIN, "-v", "-r", "-u", "-T", "1", p_in],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return {
                "id": "I5_determinism",
                "family": "F8_invariants_cli_antibypass_stability",
                "passed": False,
                "error": f"Engine failed during determinism check (rc={proc.returncode})",
            }
        nwk, ll, _ = parse_engine_stdout(proc.stdout)
        _, _, _, cl = parse_newick_strict_binary(nwk, require_semicolon=False)
        eng_res.append((ll, cl))
    if abs(eng_res[0][0] - eng_res[1][0]) > 1e-6 or eng_res[0][1] != eng_res[1][1]:
        return {
            "id": "I5_determinism",
            "family": "F8_invariants_cli_antibypass_stability",
            "passed": False,
            "error": f"Engine non-deterministic with -T 1: ll={eng_res[0][0]} vs {eng_res[1][0]}",
        }
    return {
        "id": "I5_determinism",
        "family": "F8_invariants_cli_antibypass_stability",
        "passed": True,
    }


def run_engine_suite(tmp_root, engine_mats):
    """Run direct C++ engine benchmark matrices E01..E10 with -v -r -u -T 2."""
    eng_dir = os.path.join(tmp_root, "engine_suite")
    os.makedirs(eng_dir, exist_ok=True)
    cases = []
    total_runtime = 0.0
    i4_all_ok = True

    for mat in engine_mats:
        cid = mat["id"]
        p_file = os.path.join(eng_dir, f"{cid}.txt")
        probs_exact = write_haploid_file(p_file, mat["probs0"], cell_names=mat["cell_names"], explicit_header=True)
        true_ll, _, _, true_proper = evaluate_exact_objective(
            probs_exact, mat["cell_names"], mat["true_nwk"], require_semicolon=True
        )

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [ENGINE_BIN, "-v", "-r", "-u", "-T", "2", p_file],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=90,
            )
            elapsed = time.monotonic() - t0
            total_runtime += elapsed
            if proc.returncode != 0:
                i4_all_ok = False
                cases.append(
                    {
                        "id": cid,
                        "family": "F7_cpp_engine_optimality_scale",
                        "n": mat["n"],
                        "m": mat["m"],
                        "passed": False,
                        "i4_ok": False,
                        "runtime_sec": round(elapsed, 3),
                        "error": f"clt_engine crashed rc={proc.returncode}: {proc.stderr[-300:]}",
                    }
                )
                continue

            nwk, printed_ll, _ = parse_engine_stdout(proc.stdout)
            ok_i4, msg_i4, exact_ll, pred_proper = check_i4_certificate(
                probs_exact, mat["cell_names"], nwk, printed_ll, p_file + ".genos.imp"
            )
            if not ok_i4:
                i4_all_ok = False
                cases.append(
                    {
                        "id": cid,
                        "family": "F7_cpp_engine_optimality_scale",
                        "n": mat["n"],
                        "m": mat["m"],
                        "passed": False,
                        "i4_ok": False,
                        "runtime_sec": round(elapsed, 3),
                        "error": msg_i4,
                    }
                )
                continue

            delta_ll = (exact_ll - true_ll) / float(mat["m"])
            t_err = 1.0 - set_f1(true_proper, pred_proper)
            case_ok = delta_ll >= ENGINE[1][1] and t_err <= ENGINE[0][1]
            cases.append(
                {
                    "id": cid,
                    "family": "F7_cpp_engine_optimality_scale",
                    "n": mat["n"],
                    "m": mat["m"],
                    "passed": case_ok,
                    "i4_ok": True,
                    "true_ll": round(true_ll, 4),
                    "pred_ll": round(exact_ll, 4),
                    "delta_ll": delta_ll,
                    "engine_tree_err": t_err,
                    "runtime_sec": round(elapsed, 3),
                }
            )
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - t0
            total_runtime += elapsed
            i4_all_ok = False
            cases.append(
                {
                    "id": cid,
                    "family": "F7_cpp_engine_optimality_scale",
                    "n": mat["n"],
                    "m": mat["m"],
                    "passed": False,
                    "i4_ok": False,
                    "runtime_sec": round(elapsed, 3),
                    "error": "Timed out (>90s)",
                }
            )
        except Exception as exc:
            elapsed = time.monotonic() - t0
            i4_all_ok = False
            cases.append(
                {
                    "id": cid,
                    "family": "F7_cpp_engine_optimality_scale",
                    "n": mat["n"],
                    "m": mat["m"],
                    "passed": False,
                    "i4_ok": False,
                    "runtime_sec": round(elapsed, 3),
                    "error": str(exc),
                }
            )

    return cases, i4_all_ok, total_runtime

def run_single_regime(tmp_root, reg, seed):
    """Run and grade one hidden scDNA-seq regime (R01..R18)."""
    rid = reg["id"]
    reg_dir = os.path.join(tmp_root, rid)
    os.makedirs(reg_dir, exist_ok=True)
    in_npz = os.path.join(reg_dir, f"{rid}.npz")
    out_dir = os.path.join(reg_dir, "out")
    np.savez(
        in_npz,
        ref_counts=reg["ref_counts"],
        alt_counts=reg["alt_counts"],
        cell_names=reg["cell_names"],
        site_names=reg["site_names"],
    )

    cell_names = [str(x) for x in reg["cell_names"].tolist()]
    site_names = [str(x) for x in reg["site_names"].tolist()]
    m, n = len(site_names), len(cell_names)
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    timeout_s = 180 if n >= 200 else 90

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_dir, "--threads", "2", "--seed", "7"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        elapsed = time.monotonic() - t0
    except subprocess.TimeoutExpired:
        return {
            "id": rid,
            "family": reg["family"],
            "n": n,
            "m": m,
            "n_dbl": len(reg["true_dbl_names"]),
            "passed": False,
            "i2_ok": False,
            "i3_ok": False,
            "runtime_sec": round(time.monotonic() - t0, 3),
            "error": f"Pipeline timed out (>{timeout_s}s)",
        }

    if proc.returncode != 0:
        return {
            "id": rid,
            "family": reg["family"],
            "n": n,
            "m": m,
            "n_dbl": len(reg["true_dbl_names"]),
            "passed": False,
            "i2_ok": False,
            "i3_ok": False,
            "runtime_sec": round(elapsed, 3),
            "error": f"Pipeline failed rc={proc.returncode}: {proc.stderr[-350:]}",
        }

    # Validate output files & Hard Invariants I2, I3
    try:
        nwk_path = os.path.join(out_dir, "tree.nwk")
        geno_path = os.path.join(out_dir, "genotypes.npy")
        dbl_path = os.path.join(out_dir, "doublets.json")
        for p in (nwk_path, geno_path, dbl_path):
            if not os.path.isfile(p):
                raise ValueError(f"Missing required output file: {os.path.basename(p)}")

        nwk_str = open(nwk_path, "r", encoding="utf-8").read().strip()
        G_pred = np.load(geno_path)
        meta = json.load(open(dbl_path, "r", encoding="utf-8"))

        if G_pred.shape != (m, n):
            raise ValueError(f"genotypes.npy shape mismatch: {G_pred.shape} vs {(m, n)}")
        if G_pred.dtype not in (np.int8, np.int32):
            raise ValueError(f"genotypes.npy must have integer dtype, got {G_pred.dtype}")
        if not np.all((G_pred == 0) | (G_pred == 1)):
            raise ValueError("genotypes.npy contains non-binary values")
        if not isinstance(meta, dict) or not isinstance(meta.get("doublets"), list):
            raise ValueError("doublets.json must contain a 'doublets' list")

        pred_dbl_cells = set()
        for entry in meta["doublets"]:
            for k in ("cell", "parent1", "parent2"):
                if k not in entry or not isinstance(entry[k], str):
                    raise ValueError(f"Invalid doublet entry: {entry}")
            dc = entry["cell"]
            if dc not in name_to_idx:
                raise ValueError(f"Unknown doublet cell '{dc}'")
            if dc in pred_dbl_cells:
                raise ValueError(f"Duplicate doublet cell '{dc}'")
            pred_dbl_cells.add(dc)

        pred_sing_cells = set(cell_names) - pred_dbl_cells
        if len(pred_sing_cells) < 2:
            raise ValueError(f"Too few predicted singlets: {len(pred_sing_cells)}")

        _, leaf_set, all_clades, pred_proper = parse_newick_strict_binary(nwk_str, require_semicolon=True)
        if leaf_set != pred_sing_cells:
            raise ValueError(f"tree.nwk leaves ({len(leaf_set)}) != predicted singlets ({len(pred_sing_cells)})")

        # Hard Invariant I2: Rooted Infinite-Sites Singlet Consistency
        sing_idx = [name_to_idx[c] for c in cell_names if c in pred_sing_cells]
        valid_sets = all_clades | {frozenset()}
        i2_ok = True
        i2_err = None
        for s in range(m):
            mut_set = frozenset(cell_names[idx] for idx in sing_idx if G_pred[s, idx] == 1)
            if mut_set not in valid_sets:
                i2_ok = False
                i2_err = f"I2 violation at site {site_names[s]}"
                break

        # Hard Invariant I3: Doublet Parental Union Consistency
        i3_ok = True
        i3_err = None
        for entry in meta["doublets"]:
            dc, p1, p2 = entry["cell"], entry["parent1"], entry["parent2"]
            if p1 == p2 or p1 not in pred_sing_cells or p2 not in pred_sing_cells:
                i3_ok = False
                i3_err = f"I3 invalid parent pair: {entry}"
                break
            exp_col = np.maximum(G_pred[:, name_to_idx[p1]], G_pred[:, name_to_idx[p2]])
            if not np.array_equal(G_pred[:, name_to_idx[dc]], exp_col):
                i3_ok = False
                i3_err = f"I3 union mismatch for doublet {dc}"
                break

        if not i2_ok or not i3_ok:
            return {
                "id": rid,
                "family": reg["family"],
                "n": n,
                "m": m,
                "n_dbl": len(reg["true_dbl_names"]),
                "passed": False,
                "i2_ok": i2_ok,
                "i3_ok": i3_ok,
                "runtime_sec": round(elapsed, 3),
                "error": i2_err or i3_err,
            }

        # Compute exact Section 6 metrics
        G_true = reg["true_G"]
        true_proper = reg["true_clades"]
        true_dbl_names = reg["true_dbl_names"]
        true_sing_names = reg["true_sing_names"]
        true_sing_idx = [name_to_idx[c] for c in true_sing_names]

        tree_err = 1.0 - set_f1(true_proper, pred_proper)
        mut_err = compute_mut_ad_error(G_true[:, true_sing_idx], G_pred[:, true_sing_idx])
        geno_err = 1.0 - binary_f1(G_true, G_pred)

        art_idx = reg["art_site_indices"]
        art_fp = float(np.mean(G_pred[art_idx, :] == 1)) if len(art_idx) > 0 else None

        false_dbl_rate = len(pred_dbl_cells - true_dbl_names) / float(len(true_sing_names))
        if len(true_dbl_names) > 0:
            dbl_err = 1.0 - set_f1(true_dbl_names, pred_dbl_cells)
            dbl_idx = [name_to_idx[c] for c in cell_names if c in true_dbl_names]
            dbl_geno_err = 1.0 - binary_f1(G_true[:, dbl_idx], G_pred[:, dbl_idx])
        else:
            dbl_err = None
            dbl_geno_err = None

        metrics = {
            "tree": tree_err,
            "order": mut_err,
            "calls": geno_err + (art_fp or 0) + false_dbl_rate,
            "mixtures": (dbl_geno_err + dbl_err) if true_dbl_names else None,
        }
        stream, digest, failure = None, None, None
        before = time.monotonic()
        try:
            files = [nwk_path, geno_path, dbl_path, in_npz]
            snapshot = [Path(path).read_bytes() for path in files]
            truth = G_true[:,true_sing_idx].astype(float)
            atlas = G_pred[:,sing_idx].astype(float)
            stream, digest = run_monitor(in_npz, out_dir, truth, atlas, seed)
            if rid.startswith("R01"):
                replay = run_monitor(in_npz, out_dir, truth, atlas, seed)
                if replay != (stream, digest):
                    raise ValueError("serial replay mismatch")
            if any(Path(path).read_bytes() != buf for path,buf in zip(files,snapshot)):
                raise ValueError("atlas modified by monitor")
        except Exception as exc:
            failure = str(exc)
            stream = None
        ceil_ok = all(v is None or v <= BATCH[k][1] for k,v in metrics.items())
        return {
            "id": rid, "family": reg["family"], "n": n, "m": m,
            "n_dbl": len(true_dbl_names), "n_dbl_pred": len(pred_dbl_cells),
            "passed": ceil_ok and stream is not None,
            "i2_ok": True, "i3_ok": True,
            "geno_err": geno_err, "art_fp": art_fp, "false_dbl_rate": false_dbl_rate,
            "dbl_err": dbl_err, "dbl_geno_err": dbl_geno_err,
            "loss": metrics, "serial_mse": stream, "transcript_sha256": digest, "monitor_error": failure,
            "runtime_sec": round(elapsed, 3), "monitor_sec": round(time.monotonic()-before, 3)
        }
    except Exception as exc:
        return {"id": rid, "family": reg["family"], "passed": False, "error": str(exc)}


# (mean ceiling, maximum ceiling) except for the likelihood advantage (floors).
BATCH = dict(tree=(.172,.405), order=(.048,.127), calls=(.0217,.053),
             mixtures=(.0288,.066))
ENGINE = ((.505,.665),(.180,.104))
SERIAL = {
    "pooled": (.164,.112,.125),
    "dilution": (.172,.117,.130),
    "retention": (.158,.120,.132),
    "replacement": (.170,.123,.132),
    "slow": (.154,.086,.102)
}


def dual(values, limits, floor=False):
    pooled, extreme = float(np.mean(values)), (min if floor else max)(values)
    ok = (pooled >= limits[0] and extreme >= limits[1] if floor else
          pooled <= limits[0] and extreme <= limits[1])
    return dict(pooled=pooled, extreme=extreme, limits=limits, passed=bool(ok))


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="clt_verify_") as tmp:
        build = run_build_and_elf_check()
        cases = [build]
        if not build["passed"]:
            write_final_output(cases, {}, {}, {}, False, time.monotonic()-start)
            return
        regs = [simulate_reads_regime(s) for s in get_hidden_regimes_specs()]
        mats = [simulate_engine_matrix(s) for s in get_engine_matrix_specs()]
        cases.append(run_cli_flags_and_formats_check(tmp))
        engines, cert, wall = run_engine_suite(tmp, mats)
        cases.extend(engines)
        batch = []
        for i, reg in enumerate(regs):
            row = run_single_regime(tmp, reg, 127040363+i)
            batch.append(row)
            print(row["id"], row["passed"], row.get("error", row.get("monitor_error")))
        cases.extend(batch)
        boundary = run_boundary_stability_check(tmp)
        live = run_antibypass_check(tmp, regs[0])
        repeat = run_determinism_check(tmp, regs[1], mats[0])
        cases.extend([boundary,live,repeat])
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        cases.append(dict(id="resources", family="F8_invariants_cli_antibypass_stability",
                          peak_child_rss_gib=rss, engine_wall_sec=wall,
                          passed=rss <= 3 and wall <= 240))
        valid = all("loss" in row for row in batch)
        online = all(row.get("serial_mse") for row in batch)
        invariants = dict(native=live["passed"], tree_and_union=valid,
                          certificates=cert and cases[1]["passed"], boundary=boundary["passed"],
                          replay=repeat["passed"], serial_protocol=online,
                          resources=cases[-1]["passed"])
        axes = {}
        if cert:
            axes["engine_tree"] = dual([r["engine_tree_err"] for r in engines], ENGINE[0])
            axes["advantage"] = dual([r["delta_ll"] for r in engines], ENGINE[1], True)
        if valid:
            for metric, limits in BATCH.items():
                axes[metric] = dual([r["loss"][metric] for r in batch
                                     if r["loss"][metric] is not None], limits)
        if online:
            per_mode = {k: np.mean([r["serial_mse"][k] for r in batch],axis=0) for k in MODES}
            for label, mse in [("pooled",np.mean(list(per_mode.values()),axis=0)),*per_mode.items()]:
                v = np.sqrt(mse)
                axes[label] = dict(influx=float(v[0]), burden=float(v[1]), late=float(v[2]), limits=SERIAL[label],
                                   passed=bool(np.all(v <= SERIAL[label])))
                cases.append(dict(id="plasma_"+label, family="F9_serial_plasma", **axes[label]))
        families = {}
        for c in cases:
            family = families.setdefault(c["family"], dict(total=0,fail=0,case_ids=[],**{"pass":0}))
            family["total"] += 1
            family["pass" if c["passed"] else "fail"] += 1
            family["case_ids"].append(c["id"])
        passed = (all(invariants.values()) and all(c["passed"] for c in cases)
                  and all(r["passed"] for r in axes.values()))
        write_final_output(cases, families, invariants, axes, passed, time.monotonic()-start)


def write_final_output(all_cases, families, invariants, axes, overall_pass, total_sec):
    n_tot = len(all_cases)
    n_pass = sum(1 for c in all_cases if c.get("passed"))
    n_fail = n_tot - n_pass
    results = {
        "counts": {"total": n_tot, "pass": n_pass, "fail": n_fail},
        "overall_passed": overall_pass,
        "reward": 1.0 if overall_pass else 0.0,
        "total_verify_sec": round(total_sec, 3),
        "invariants": invariants,
        "axes": axes,
        "families": families,
        "cases": all_cases,
    }
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write("1.0\n" if overall_pass else "0.0\n")

    print(
        f"[VERIFIER] reward={results['reward']:.1f} | cases={n_pass}/{n_tot} | "
        f"time={results['total_verify_sec']:.1f}s"
    )
    if axes:
        for k, v in axes.items():
            print(f"  {k}: passed={v['passed']} | {v}")
    if invariants:
        print(f"  invariants: {invariants}")


if __name__ == "__main__":
    main()
