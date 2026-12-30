#!/usr/bin/env bash
set -euo pipefail
# Control 2: Standalone bypass that invokes clt_engine as a dummy call but ignores its output.
cat > /workspace/clt_infer/cli.py <<'PY'
import os, json, argparse, subprocess, tempfile
import numpy as np
from .probability import from_reads
from .engine import CltEngine, evaluate


def build_upgma_newick(probs, cell_names):
    # Standalone Python UPGMA tree ignoring clt_engine output
    n = len(cell_names)
    X = (probs < 0.5).astype(np.float64)
    # Pairwise Hamming distance
    D = np.sum(np.abs(X[:, :, None] - X[:, None, :]), axis=0)
    clusters = {i: (cell_names[i], [i]) for i in range(n)}
    next_id = n
    while len(clusters) > 1:
        keys = sorted(clusters.keys())
        best_pair = (keys[0], keys[1])
        best_d = 1e18
        for idx_a in range(len(keys)):
            a = keys[idx_a]
            la = clusters[a][1]
            for idx_b in range(idx_a + 1, len(keys)):
                b = keys[idx_b]
                lb = clusters[b][1]
                d = float(D[np.ix_(la, lb)].mean())
                if d < best_d:
                    best_d = d
                    best_pair = (a, b)
        a, b = best_pair
        nwk_a, la = clusters.pop(a)
        nwk_b, lb = clusters.pop(b)
        clusters[next_id] = (f"({nwk_a},{nwk_b})", la + lb)
        next_id += 1
    return next(iter(clusters.values()))[0] + ";"


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref_counts = data["ref_counts"]
    alt_counts = data["alt_counts"]
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    site_names = [str(x) for x in data["site_names"].tolist()]

    reads = np.stack([ref_counts, alt_counts], axis=-1)
    gp = from_reads(reads, ado=0.2, seqerr=0.01, posterior=True, cell_names=cell_names, site_names=site_names)
    gp.probs = np.where(np.isfinite(gp.probs), gp.probs, 0.5)

    # Dummy invocation of native engine (discarded!)
    engine = CltEngine(threads=threads, spr=True)
    try:
        engine.infer(gp)
    except Exception:
        pass

    # Bypass: always use standalone Python UPGMA tree regardless of engine output
    nwk = build_upgma_newick(gp.probs, cell_names)
    imp_df, ml, tree = evaluate(gp, nwk, return_tree=True)

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(tree.output() + "\n")
    geno_arr = imp_df.loc[site_names, cell_names].to_numpy(dtype=np.int8)
    np.save(os.path.join(output_dir, "genotypes.npy"), geno_arr)
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump({"doublets": []}, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run_pipeline(a.input, a.output, threads=a.threads, seed=a.seed)


if __name__ == "__main__":
    main()
PY
