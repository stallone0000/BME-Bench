#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong_competent_baseline_global
# Full C++ fast rSPR+Ancestral+Reroot engine + per-site artifact filter + GLOBAL scalar MLE Binomial EM
# + exact tree-coupled doublet decomposition (missing per-cell ADO, Beta-Binomial overdispersion, and subclonal CNV balance!)
bash /solution/solve.sh >/dev/null
cp /workspace/clt_infer/cli.py /workspace/clt_infer/cli_helpers.py

cat << 'EOF_CLI' > /workspace/clt_infer/cli.py
import os
import json
import math
import argparse
import numpy as np
from .probability import (
    singlet_logliks,
    init_site_error_rates,
    filter_artifact_sites_on_tree,
)
from .cli_helpers import (
    run_cpp_engine,
    impute_on_tree,
    detect_doublets_tree_coupled,
)


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"].astype(np.int32)
    alt = data["alt_counts"].astype(np.int32)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    m, n = ref.shape
    N = ref + alt

    eps_s = init_site_error_rates(ref, alt)
    g_ado = 0.25
    is_art = np.zeros(m, dtype=bool)
    sing_idx = list(range(n))

    for em_round in range(2):
        ll0, ll1 = singlet_logliks(
            ref[:, sing_idx], alt[:, sing_idx],
            np.full(len(sing_idx), g_ado), np.full(len(sing_idx), 1e4), eps_s
        )
        mx = np.maximum(ll0, ll1)
        probs0 = np.exp(ll0 - mx) / (np.exp(ll0 - mx) + np.exp(ll1 - mx))
        probs0 = np.where(N[:, sing_idx] == 0, 0.5, np.clip(probs0, 1e-5, 1.0 - 1e-5))
        if em_round > 0 and np.any(is_art):
            probs0[is_art, :] = 1.0 - 1e-5

        sing_names = [cell_names[i] for i in sing_idx]
        nwk_sing = run_cpp_engine(probs0, sing_names, threads=threads, reroot=False)
        G_sing, sing_ll = impute_on_tree(nwk_sing, sing_names, probs0, allow_root=False)

        Ns = N[:, sing_idx]
        mt = (G_sing == 1) & (Ns >= 4)
        if np.any(mt):
            v = alt[:, sing_idx][mt] / Ns[mt].astype(np.float64)
            g_ado = float(np.clip(np.mean((v < 0.08) | (v > 0.92)), 0.05, 0.70))
        G_sing, eps_s, is_art = filter_artifact_sites_on_tree(
            ref[:, sing_idx], alt[:, sing_idx], G_sing,
            np.full(len(sing_idx), g_ado), np.full(len(sing_idx), 1e4), np.full(len(sing_idx), 0.50), eps_s
        )
        deltas, best_pairs = detect_doublets_tree_coupled(
            ref, alt, cell_names, sing_idx, G_sing, nwk_sing,
            np.full(n, g_ado), np.full(n, 1e4), np.full(n, 0.50), eps_s, is_art
        )
        tau = 16.0 + 3.2 * math.log(max(10, n))
        new_dbl = [c for c in range(n) if deltas[c] > tau and best_pairs[c] is not None]
        if len(new_dbl) > int(0.30 * n):
            new_dbl = sorted(new_dbl, key=lambda c: deltas[c], reverse=True)[:int(0.30 * n)]
        new_sing = [c for c in range(n) if c not in set(new_dbl)]
        if em_round == 0 and len(new_sing) >= 3:
            sing_idx = new_sing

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
        json.dump({"doublets": dbl_list, "singlet_log_likelihood": float(sing_ll), "engine_invocations": 2}, f, indent=2)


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

echo "Control 4: strong_competent_baseline_global installed"
