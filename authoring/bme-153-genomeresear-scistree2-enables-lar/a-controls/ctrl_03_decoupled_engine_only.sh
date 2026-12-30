#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled_engine_only (full C++ fast rSPR+Ancestral+Reroot engine, but naive fixed-ADO Binomial probability.py & 0 doublets)
# Apply full C++ engine from solution/solve.sh first, then overwrite Python with log-safe upstream Binomial GATK (ado=0.2, seqerr=0.01)
bash /solution/solve.sh >/dev/null

cat << 'EOF_CLI' > /workspace/clt_infer/cli.py
import os
import json
import math
import uuid
import argparse
import subprocess
import numpy as np
from .engine import get_executable_path


def relabel_newick(nwk, name_map):
    out = []
    i = 0
    s = nwk.strip()
    while i < len(s):
        ch = s[i]
        if ch in "(),;: \t\n":
            out.append(ch)
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in "(),;: \t\n":
                j += 1
            tok = s[i:j]
            out.append(name_map.get(tok, tok))
            i = j
    return "".join(out)


def parse_tree_struct(nwk, cell_names):
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
    n = len(cell_names)
    s = nwk.strip()
    if s.endswith(";"):
        s = s[:-1]
    left, right = [-1] * (2 * n - 1), [-1] * (2 * n - 1)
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
                u = next_id; next_id += 1
                left[u], right[u] = cur, nxt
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
    return n, next_id, left, right, stack[0][0]


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"].astype(np.float64)
    alt = data["alt_counts"].astype(np.float64)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    m, n = ref.shape
    N = ref + alt

    # Upstream fixed-parameter GATK Binomial likelihood (ado=0.2, seqerr=0.01) in log-space
    ado, seqerr = 0.2, 0.01
    p00, p01, p10, p11 = math.log(1 - seqerr), math.log(seqerr), math.log(seqerr), math.log(1 - seqerr)
    l00 = ref * p00 + alt * p01
    l11 = ref * p10 + alt * p11
    l01_no = N * math.log(0.5) + math.log(1.0 - ado)
    l01_d0 = l00 + math.log(0.5 * ado)
    l01_d1 = l11 + math.log(0.5 * ado)
    mx01 = np.maximum(l01_no, np.maximum(l01_d0, l01_d1))
    l01 = mx01 + np.log(np.exp(l01_no - mx01) + np.exp(l01_d0 - mx01) + np.exp(l01_d1 - mx01))
    ml_gt = np.argmax(np.stack([l00, l01, l11], axis=-1), axis=-1)
    af = np.clip(1.0 - np.mean(ml_gt, axis=-1, keepdims=True) / 2.0, 1e-4, 1.0 - 1e-4)
    g00 = 2.0 * np.log(af) + l00
    g01 = np.log(2.0 * af * (1.0 - af)) + l01
    g11 = 2.0 * np.log(1.0 - af) + l11
    mx = np.maximum(g00, np.maximum(g01, g11))
    probs0 = np.exp(g00 - mx) / (np.exp(g00 - mx) + np.exp(g01 - mx) + np.exp(g11 - mx))
    probs0 = np.where(N == 0, 0.5, np.clip(probs0, 1e-5, 1.0 - 1e-5))

    fname = f"/tmp/{uuid.uuid4().hex}.gprob"
    try:
        with open(fname, "w") as f:
            f.write("HAPLOID\n")
            for s in range(m):
                f.write(" ".join(f"{probs0[s, c]:.6f}" for c in range(n)) + "\n")
        proc = subprocess.run(
            [get_executable_path(), "-v", "-r", "-T", str(max(1, threads)), fname],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
        )
        nwk_num = None
        for line in proc.stdout.splitlines():
            if "Constructed single cell phylogeny:" in line:
                nwk_num = line.split(":", 1)[1].strip()
        nwk = relabel_newick(nwk_num + ";", {str(i + 1): cell_names[i] for i in range(n)})
    finally:
        for p in [fname, fname + ".genos.imp"]:
            if os.path.exists(p):
                os.remove(p)

    # Exact IS imputation on tree
    n_l, num_nodes, left, right, root = parse_tree_struct(nwk, cell_names)
    w = np.log(1.0 - probs0) - np.log(probs0)
    Q = np.zeros((m, num_nodes), dtype=np.float64)
    Q[:, :n_l] = w
    for u in range(n_l, num_nodes):
        Q[:, u] = Q[:, left[u]] + Q[:, right[u]]
    masks = np.zeros((num_nodes, n_l), dtype=np.int8)
    for c in range(n_l):
        masks[c, c] = 1
    for u in range(n_l, num_nodes):
        masks[u] = masks[left[u]] | masks[right[u]]
    best = np.argmax(Q, axis=1)
    best_q = Q[np.arange(m), best]
    G = np.zeros((m, n_l), dtype=np.int8)
    for s in range(m):
        if best_q[s] > 0.0:
            G[s] = masks[best[s]]

    with open(os.path.join(output_dir, "tree.nwk"), "w") as f:
        f.write(nwk + "\n")
    np.save(os.path.join(output_dir, "genotypes.npy"), G)
    with open(os.path.join(output_dir, "doublets.json"), "w") as f:
        json.dump({"doublets": [], "engine_invocations": 1}, f, indent=2)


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
EOF_CLI
echo "Control 3: decoupled_engine_only installed"
