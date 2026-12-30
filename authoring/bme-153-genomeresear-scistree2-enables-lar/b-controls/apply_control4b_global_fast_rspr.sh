#!/usr/bin/env bash
# Control 4B: Ultra-Strong Competent Baseline (Full C++ rSPR+reroot engine + Per-Site Paralog LRT
# + Tree-Coupled Doublet Decomposition, using Global-Scalar Binomial EM without per-cell ADO,
# Beta-Binomial WGA overdispersion, or subclonal CNV allele balance).
# Proves that EVEN a clean full-stack implementation with a fast C++ rSPR engine and tree-coupled
# doublet detector MUST fail if it omits per-cell ADO/overdispersion/CNV modeling!
set -euo pipefail

# Build the fast C++ engine from solution/solve.sh (only the C++ part, NOT the Python part!)
bash /data/solve_cpp_only.sh

cat << 'EOF' > /workspace/clt_infer/cli.py
import os
import json
import math
import uuid
import argparse
import subprocess
import numpy as np
from scipy.special import gammaln, logsumexp
from .engine import get_executable_path


def log_binom_nocomb(r, a, p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return a * np.log(p) + r * np.log(1.0 - p)


def global_singlet_logliks(ref, alt, ado_global, eps_s):
    r = ref.astype(np.float64)
    a = alt.astype(np.float64)
    mask0 = (ref + alt) == 0
    eps = eps_s[:, None]
    ll0 = log_binom_nocomb(r, a, eps)
    l_no = log_binom_nocomb(r, a, 0.5) + math.log(max(1.0 - ado_global, 1e-4))
    l_d0 = log_binom_nocomb(r, a, eps) + math.log(max(0.5 * ado_global, 1e-5))
    l_d1 = log_binom_nocomb(r, a, 1.0 - eps) + math.log(max(0.5 * ado_global, 1e-5))
    ll1 = logsumexp(np.stack([l_no, l_d0, l_d1], axis=0), axis=0)
    return np.where(mask0, 0.0, ll0), np.where(mask0, 0.0, ll1)


def global_doublet_logliks(ref, alt, ado_global, eps_s):
    r = ref.astype(np.float64)
    a = alt.astype(np.float64)
    mask0 = (ref + alt) == 0
    eps = eps_s[:, None]
    ll00 = log_binom_nocomb(r, a, eps)
    # Standard Binomial 1/4 and 2/4 doublet dosage with global scalar ADO
    p01 = 0.25 * (1.0 - eps) + 0.75 * eps
    ll01 = logsumexp(np.stack([
        log_binom_nocomb(r, a, p01) + math.log(max(1.0 - 0.5 * ado_global, 1e-4)),
        log_binom_nocomb(r, a, eps) + math.log(max(0.45 * ado_global, 1e-5)),
        log_binom_nocomb(r, a, 1.0 - eps) + math.log(max(0.05 * ado_global, 1e-5)),
    ], axis=0), axis=0)
    ll11 = logsumexp(np.stack([
        log_binom_nocomb(r, a, 0.5) + math.log(max(1.0 - 0.25 * ado_global, 1e-4)),
        log_binom_nocomb(r, a, eps) + math.log(max(0.125 * ado_global, 1e-5)),
        log_binom_nocomb(r, a, 1.0 - eps) + math.log(max(0.125 * ado_global, 1e-5)),
    ], axis=0), axis=0)
    return np.where(mask0, 0.0, ll00), np.where(mask0, 0.0, ll01), np.where(mask0, 0.0, ll11)


def parse_tree_struct(nwk, cell_names):
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    n = len(cell_names)
    s = nwk.strip()
    if s.endswith(";"):
        s = s[:-1]
    left, right, parent = [-1] * (2 * n - 1), [-1] * (2 * n - 1), [-1] * (2 * n - 1)
    next_id = n
    stack = [[]]
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            stack.append([])
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            grp = stack.pop()
            cur = grp[0]
            for nxt in grp[1:]:
                u = next_id
                next_id += 1
                left[u], right[u] = cur, nxt
                parent[cur] = parent[nxt] = u
                cur = u
            stack[-1].append(cur)
            i += 1
            while i < len(s) and s[i] not in ",);":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in ",);:":
                j += 1
            stack[-1].append(name_to_idx[s[i:j].strip()])
            i = j
            if i < len(s) and s[i] == ":":
                while i < len(s) and s[i] not in ",);":
                    i += 1
    return n, next_id, left, right, parent, stack[0][0]


def relabel_newick(nwk, name_map):
    out, i, s = [], 0, nwk.strip()
    while i < len(s):
        if s[i] in "(),;: \t\n":
            out.append(s[i])
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in "(),;: \t\n":
                j += 1
            out.append(name_map.get(s[i:j], s[i:j]))
            i = j
    return "".join(out)


def run_cpp_engine(probs0, cell_names, threads=1):
    bin_path = get_executable_path()
    m, n = probs0.shape
    p = np.clip(probs0, 1e-5, 1.0 - 1e-5)
    fname = f"/tmp/{uuid.uuid4().hex}.gprob"
    try:
        with open(fname, "w", encoding="utf-8") as f:
            f.write("HAPLOID\n")
            for s in range(m):
                f.write(" ".join(f"{p[s, c]:.6f}" for c in range(n)) + "\n")
        proc = subprocess.run(
            [bin_path, "-v", "-r", "-u", "-T", str(max(1, int(threads))), fname],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
        )
        nwk_num = None
        for line in proc.stdout.splitlines():
            if "Constructed single cell phylogeny:" in line:
                nwk_num = line.split(":", 1)[1].strip()
        if not nwk_num.endswith(";"):
            nwk_num += ";"
        return relabel_newick(nwk_num, {str(i + 1): cell_names[i] for i in range(n)})
    finally:
        for fp in (fname, fname + ".genos.imp"):
            if os.path.exists(fp):
                os.remove(fp)


def impute_on_tree(nwk, cell_names, probs0):
    n, num_nodes, left, right, _, _ = parse_tree_struct(nwk, cell_names)
    m = probs0.shape[0]
    p = np.clip(probs0, 1e-5, 1.0 - 1e-5)
    w = np.log(1.0 - p) - np.log(p)
    Q = np.zeros((m, num_nodes), dtype=np.float64)
    Q[:, :n] = w
    for u in range(n, num_nodes):
        Q[:, u] = Q[:, left[u]] + Q[:, right[u]]
    Q_s = Q[:, :num_nodes - 1]
    best_u = np.argmax(Q_s, axis=1)
    best_q = Q_s[np.arange(m), best_u]
    masks = np.zeros((num_nodes, n), dtype=np.int8)
    for c in range(n):
        masks[c, c] = 1
    for u in range(n, num_nodes):
        masks[u] = masks[left[u]] | masks[right[u]]
    G = np.zeros((m, n), dtype=np.int8)
    for s in range(m):
        if best_q[s] > 0.0:
            G[s] = masks[best_u[s]]
    return G


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"].astype(np.int32)
    alt = data["alt_counts"].astype(np.int32)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    m, n = ref.shape
    N = ref + alt

    ado_glob = 0.20
    eps_s = np.full(m, 0.012, dtype=np.float64)
    is_art = np.zeros(m, dtype=bool)
    sing_idx = list(range(n))
    best_pairs = [None] * n

    for rnd in range(2):
        ll0, ll1 = global_singlet_logliks(ref[:, sing_idx], alt[:, sing_idx], ado_glob, eps_s)
        mx = np.maximum(ll0, ll1)
        p0 = np.where(N[:, sing_idx] == 0, 0.5, np.clip(np.exp(ll0 - mx) / (np.exp(ll0 - mx) + np.exp(ll1 - mx)), 1e-5, 1.0 - 1e-5))
        if rnd > 0 and np.any(is_art):
            p0[is_art, :] = 1.0 - 1e-5
        sing_names = [cell_names[i] for i in sing_idx]
        nwk_sing = run_cpp_engine(p0, sing_names, threads=threads)
        G_sing = impute_on_tree(nwk_sing, sing_names, p0)

        # Global scalar ADO MLE & per-site artifact LRT
        rs, as_, Ns = ref[:, sing_idx].astype(np.float64), alt[:, sing_idx].astype(np.float64), N[:, sing_idx]
        mut_m = (G_sing == 1) & (Ns >= 4)
        if np.sum(mut_m) > 10:
            ado_glob = float(np.clip(np.mean((as_[mut_m] == 0) | (rs[mut_m] == 0)), 0.03, 0.70))
        lrt_th = 4.0 + 1.2 * math.log(max(10, len(sing_idx)))
        for s in range(m):
            cov = Ns[s] > 0
            if np.sum(cov) == 0:
                continue
            eps0 = float(np.clip(np.sum(as_[s, cov]) / np.sum(Ns[s, cov]), 0.002, 0.35))
            wt = (G_sing[s] == 0) & cov
            eps1 = float(np.clip((np.sum(as_[s, wt]) + 0.3) / (np.sum(Ns[s, wt]) + 40.0), 0.002, 0.35)) if np.sum(wt) > 0 else eps0
            ll_h0 = float(np.sum(log_binom_nocomb(rs[s, cov], as_[s, cov], eps0)))
            l0s, l1s = global_singlet_logliks(ref[s:s+1, sing_idx], alt[s:s+1, sing_idx], ado_glob, np.array([eps1]))
            ll_h1 = float(np.sum(np.where(G_sing[s] == 1, l1s[0], l0s[0])))
            if eps0 >= 0.04 and (ll_h1 - ll_h0) < 1.6 * lrt_th:
                G_sing[s, :] = 0
                eps_s[s] = eps0
                is_art[s] = True
            else:
                eps_s[s] = eps1
                is_art[s] = False

        # Tree-coupled doublet detection under global Binomial model
        keep = np.where(~is_art)[0]
        if rnd == 0 and len(keep) >= 10:
            ll0_a, ll1_a = global_singlet_logliks(ref[keep], alt[keep], ado_glob, eps_s[keep])
            ll00_a, ll01_a, ll11_a = global_doublet_logliks(ref[keep], alt[keep], ado_glob, eps_s[keep])
            U, u_idx = np.unique(G_sing[keep].T, axis=0, return_index=True)
            U = U.astype(np.float64)
            K = U.shape[0]
            S_all = np.sum(ll0_a, axis=0)[:, None] + (ll1_a - ll0_a).T @ U.T
            d01 = (ll01_a - ll00_a).T
            d11 = (ll11_a - ll01_a).T
            C_all = np.sum(ll00_a, axis=0)[:, None] + d01 @ U.T
            tau = 18.0 + 3.2 * math.log(max(10, n))
            new_dbl = []
            for c in range(n):
                sc = S_all[c]
                bs = float(np.max(sc))
                top = np.argsort(sc)[-min(20, K):]
                Gu = U[top]
                W = (1.0 - Gu) * d01[c][None, :] + Gu * d11[c][None, :]
                sv = C_all[c, top][:, None] + W @ U.T
                non_nest = (Gu @ (1.0 - U).T >= 2.0) & ((1.0 - Gu) @ U.T >= 2.0)
                if not np.any(non_nest):
                    continue
                sv = np.where(non_nest, sv, -1e18)
                bi, bj = divmod(int(np.argmax(sv)), sv.shape[1])
                if float(sv[bi, bj]) - bs > tau:
                    p1, p2 = sing_idx[int(u_idx[top[bi]])], sing_idx[int(u_idx[bj])]
                    if p1 != c and p2 != c and p1 != p2:
                        new_dbl.append(c)
                        best_pairs[c] = (p1, p2)
            if new_dbl and len(new_dbl) <= int(0.30 * n):
                sing_idx = [i for i in range(n) if i not in set(new_dbl)]

    sing_set = set(sing_idx)
    G_full = np.zeros((m, n), dtype=np.int8)
    for pos, idx in enumerate(sing_idx):
        G_full[:, idx] = G_sing[:, pos]

    dbl_list = []
    for c in range(n):
        if c not in sing_set:
            pair = best_pairs[c]
            if pair is None or pair[0] not in sing_set or pair[1] not in sing_set or pair[0] == pair[1]:
                p1, p2 = sing_idx[0], sing_idx[1]
            else:
                p1, p2 = pair
            G_full[:, c] = np.maximum(G_full[:, p1], G_full[:, p2])
            dbl_list.append({"cell": cell_names[c], "parent1": cell_names[p1], "parent2": cell_names[p2]})

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(nwk_sing + "\n")
    np.save(os.path.join(output_dir, "genotypes.npy"), G_full)
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump({"doublets": dbl_list}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_pipeline(args.input, args.output, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()
EOF
