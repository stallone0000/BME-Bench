#!/usr/bin/env bash
set -euo pipefail
# Control 3: Decoupled/static partial implementation:
# - Uses starter NNI-only C++ engine (no SPR/reroot)
# - Log-space stabilized fixed-parameter Binomial likelihoods (passes boundary test, no ADO/WGA/doublet/artifact modeling)
# - Static variance-ranked monitor with uncoupled 1-step ridge regression (ignores background lesion & aliquots)
cat > /workspace/clt_infer/cli.py <<'PY'
import os, json, argparse
import numpy as np
from .probability import from_probs
from .engine import CltEngine


def safe_fixed_probs(ref, alt, ado=0.2, eps=0.01):
    ref = ref.astype(np.float64)
    alt = alt.astype(np.float64)
    tot = ref + alt
    l0 = ref * np.log(1.0 - eps) + alt * np.log(eps)
    l1_het = tot * np.log(0.5)
    l1_d0 = l0
    l1_d1 = ref * np.log(eps) + alt * np.log(1.0 - eps)
    m1 = np.maximum(l1_het + np.log(1.0 - ado), np.maximum(l1_d0 + np.log(0.5 * ado), l1_d1 + np.log(0.5 * ado)))
    l1 = m1 + np.log(
        np.exp(l1_het + np.log(1.0 - ado) - m1)
        + np.exp(l1_d0 + np.log(0.5 * ado) - m1)
        + np.exp(l1_d1 + np.log(0.5 * ado) - m1)
    )
    diff = np.clip(l1 - l0, -30.0, 30.0)
    p0 = 1.0 / (1.0 + np.exp(diff))
    p0 = np.where(tot == 0, 0.5, p0)
    return np.clip(p0, 1e-5, 1.0 - 1e-5)


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref = data["ref_counts"]
    alt = data["alt_counts"]
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    site_names = [str(x) for x in data["site_names"].tolist()]

    p0 = safe_fixed_probs(ref, alt)
    gp = from_probs(p0, cell_names=cell_names, site_names=site_names)
    engine = CltEngine(threads=threads, spr=True)
    tree, imp_df, ml = engine.infer(gp)

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(tree.output() + "\n")
    geno_arr = imp_df.loc[site_names, cell_names].to_numpy(dtype=np.int8)
    np.save(os.path.join(output_dir, "genotypes.npy"), geno_arr)
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump({"doublets": [], "singlet_log_likelihood": float(ml)}, f, indent=2)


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

cat > /workspace/clt_infer/monitor.py <<'PY'
import argparse, json, sys
from pathlib import Path
import numpy as np


class Monitor:
    """Decoupled static monitor: picks highest-variance sites, ignores background lesion and aliquots."""

    def __init__(self, G):
        self.G = G
        self.m, self.n = G.shape
        self.panel = None
        self.err = None
        self.sel = None
        self.p = 0.25

    def design(self, capacity, error, depth):
        self.err = np.asarray(error, dtype=float)
        p_s = self.G.mean(axis=1)
        var = p_s * (1.0 - p_s)
        order = np.argsort(-var)
        self.panel = order[:capacity].astype(int)
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        self.p = float(purity)
        self.sel = self.panel[:count]
        return self.sel

    def update(self, alt, total):
        alt = np.asarray(alt, dtype=float)
        tot = np.asarray(total, dtype=float)
        mask = tot > 0
        if not np.any(mask):
            return np.full(self.n, 1.0 / self.n)
        s = self.sel[mask]
        vaf = alt[mask] / tot[mask]
        e = self.err[s]
        z_est = np.clip((vaf - e) / np.maximum(1e-6, (1.0 - 2.0 * e) * self.p * 0.5), 0.0, 1.0)
        # Softmax match of columns to z_est
        G_sub = self.G[s, :]
        dist2 = np.sum((G_sub - z_est[:, None]) ** 2, axis=0)
        logits = -2.0 * dist2
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        return w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--atlas", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        names = data["cell_names"].tolist()
    doublets = json.loads((args.atlas / "doublets.json").read_text())["doublets"]
    excluded = {d["cell"] for d in doublets}
    keep = [c not in excluded for c in names]
    model = Monitor(np.load(args.atlas / "genotypes.npy")[:, keep].astype(float))
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg.pop("op")
        for key, value in msg.items():
            if isinstance(value, list):
                msg[key] = np.asarray(value)
        answer = np.asarray(getattr(model, op)(**msg))
        print(json.dumps(answer.tolist(), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
PY
