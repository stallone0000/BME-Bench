#!/usr/bin/env bash
# Control 3: Decoupled/static naive implementation
# Fixes log-space Binomial underflow and uses global static ADO=0.2, seqerr=0.01 + starter C++ engine,
# with naive high-alt-count doublet heuristic and no per-cell/per-site/Beta-Binomial modeling.
set -euo pipefail

cat << 'EOF' > /workspace/clt_infer/cli.py
import os
import json
import math
import argparse
import numpy as np
from scipy.special import gammaln
from .probability import from_probs
from .engine import CltEngine


def log_binom(k, n, p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log(1.0 - p)


def compute_logspace_binomial_probs(ref, alt, ado=0.20, eps=0.01, prior1=0.20):
    D = ref + alt
    cov = D > 0
    ll0 = log_binom(alt, D, eps)
    ll_het = log_binom(alt, D, 0.5)
    ll_hom = log_binom(alt, D, 1.0 - eps)
    a1 = math.log(1.0 - ado) + ll_het
    a2 = math.log(0.5 * ado) + ll0
    a3 = math.log(0.5 * ado) + ll_hom
    mx = np.maximum(np.maximum(a1, a2), a3)
    ll1 = mx + np.log(np.exp(a1 - mx) + np.exp(a2 - mx) + np.exp(a3 - mx))
    l0 = math.log(1.0 - prior1) + ll0
    l1 = math.log(prior1) + ll1
    mm = np.maximum(l0, l1)
    p0 = np.exp(l0 - mm) / (np.exp(l0 - mm) + np.exp(l1 - mm))
    p0 = np.where(cov, np.clip(p0, 1e-5, 1.0 - 1e-5), 0.5)
    return p0


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"].astype(np.float64)
    alt = data["alt_counts"].astype(np.float64)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    site_names = [str(x) for x in data["site_names"].tolist()]

    p0 = compute_logspace_binomial_probs(ref, alt, ado=0.20, eps=0.01)
    gp = from_probs(p0, cell_names=cell_names, site_names=site_names)
    engine = CltEngine(threads=threads, spr=True)
    tree, imp_df, ml = engine.infer(gp)

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(tree.output() + "\n")
    G = imp_df.loc[site_names, cell_names].to_numpy(dtype=np.int8)
    np.save(os.path.join(output_dir, "genotypes.npy"), G)
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump({"doublets": [], "singlet_log_likelihood": float(ml)}, f, indent=2)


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
