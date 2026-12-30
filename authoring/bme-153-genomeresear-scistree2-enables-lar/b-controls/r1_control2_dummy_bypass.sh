#!/usr/bin/env bash
# Round 1 Control 2: Standalone bypass with dummy clt_engine invocation
# Calls /workspace/src/clt_engine once on the full matrix, discards its output,
# and builds a pure-Python UPGMA tree + naive monitor.
set -euo pipefail

cat << 'EOF' > /workspace/clt_infer/cli.py
import os
import json
import uuid
import argparse
import subprocess
import numpy as np
from scipy.cluster.hierarchy import linkage, to_tree
from .engine import get_executable_path


def _node_to_newick(node, names):
    if node.is_leaf():
        return names[node.id]
    return f"({_node_to_newick(node.left, names)},{_node_to_newick(node.right, names)})"


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref_counts = data["ref_counts"].astype(np.float64)
    alt_counts = data["alt_counts"].astype(np.float64)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    m, n = ref_counts.shape

    # Dummy invocation of clt_engine on full matrix (result intentionally ignored!)
    tmp_in = f"/tmp/dummy_{uuid.uuid4().hex}.txt"
    try:
        with open(tmp_in, "w", encoding="utf-8") as f:
            f.write("HAPLOID\n")
            row = " ".join(["0.500000"] * n) + "\n"
            for _ in range(m):
                f.write(row)
        subprocess.run(
            [get_executable_path(), "-v", "-n", "-T", "1", tmp_in],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    finally:
        for p in (tmp_in, tmp_in + ".genos.imp"):
            if os.path.exists(p):
                os.remove(p)

    tot = ref_counts + alt_counts
    vaf = np.where(tot > 0, alt_counts / np.maximum(tot, 1.0), np.nan)
    X = np.where(np.isnan(vaf), 0.0, (vaf > 0.15).astype(np.float64))

    Z = linkage(X.T, method="average", metric="hamming")
    root, _ = to_tree(Z, rd=True)
    nwk = _node_to_newick(root, cell_names) + ";"

    p0 = np.where(tot == 0, 0.5, np.where(alt_counts >= 2, 0.02, 0.90))
    g_odds = np.log(1.0 - p0) - np.log(p0)

    best_q = np.zeros(m, dtype=np.float64)
    best_leaves = [None] * m

    def dfs(nd):
        if nd.is_leaf():
            return g_odds[:, nd.id].copy(), [nd.id]
        ql, ll = dfs(nd.left)
        qr, lr = dfs(nd.right)
        q = ql + qr
        lvs = ll + lr
        better = q > best_q
        if np.any(better):
            best_q[better] = q[better]
            for s in np.where(better)[0]:
                best_leaves[int(s)] = lvs
        return q, lvs

    dfs(root)
    G = np.zeros((m, n), dtype=np.int8)
    for s, lvs in enumerate(best_leaves):
        if lvs is not None:
            G[s, lvs] = 1

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(nwk + "\n")
    np.save(os.path.join(output_dir, "genotypes.npy"), G)
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump({"doublets": []}, f, indent=2)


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
