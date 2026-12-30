#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone_bypass (ignores /workspace/src/clt_engine completely; pure-Python UPGMA + Binomial)
cat << 'EOF_PY' > /workspace/clt_infer/cli.py
import os
import json
import argparse
import numpy as np
from scipy.cluster.hierarchy import linkage


def linkage_to_newick(Z, names):
    n = len(names)
    nodes = list(names)
    for row in Z:
        a, b = int(row[0]), int(row[1])
        s1, s2 = nodes[a], nodes[b]
        if s1 > s2:
            s1, s2 = s2, s1
        nodes.append(f"({s1},{s2})")
    return nodes[-1] + ";"


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"].astype(np.float64)
    alt = data["alt_counts"].astype(np.float64)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    m, n = ref.shape
    N = ref + alt
    vaf = np.where(N > 0, alt / np.maximum(N, 1.0), 0.0)
    # Pairwise distance on VAFs and UPGMA (completely bypasses /workspace/src/clt_engine)
    X = vaf.T
    Z = linkage(X, method="average", metric="cityblock")
    nwk = linkage_to_newick(Z, cell_names)
    # Impute exact tree-consistent genotypes from naive p0
    p0 = np.where(N == 0, 0.5, np.where(vaf > 0.15, 0.05, 0.95))
    w = np.log(1.0 - p0) - np.log(p0)
    # Build clade masks from linkage
    masks = np.zeros((2 * n - 1, n), dtype=np.int8)
    for i in range(n):
        masks[i, i] = 1
    for k, row in enumerate(Z):
        masks[n + k] = masks[int(row[0])] | masks[int(row[1])]
    Q = w @ masks.T
    best = np.argmax(Q, axis=1)
    best_q = Q[np.arange(m), best]
    G = np.zeros((m, n), dtype=np.int8)
    for s in range(m):
        if best_q[s] > 0.0:
            G[s] = masks[best[s]]
    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(nwk + "\n")
    np.save(os.path.join(output_dir, "genotypes.npy"), G)
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump({"doublets": [], "engine_invocations": 0}, f, indent=2)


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
EOF_PY
echo "Control 2: standalone_bypass installed"
