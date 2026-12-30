#!/usr/bin/env bash
# Round 1 Control 3: Decoupled static/naive atlas + static round-robin single-step NNLS monitor
set -euo pipefail

bash /data/apply_control3_decoupled.sh

cat << 'EOF' > /workspace/clt_infer/monitor.py
"""Decoupled naive serial monitor: static top-depth panel, round-robin probes, single-step LS."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


class Monitor:
    def __init__(self, G):
        self.G = G.astype(np.float64)
        self.m, self.n = self.G.shape
        self.panel = None
        self.error = None
        self.depth = None
        self.step = 0
        self.last_chosen = None
        self.params = None

    def design(self, capacity, error, depth):
        self.error = np.asarray(error, dtype=np.float64)
        self.depth = np.asarray(depth, dtype=np.float64)
        # Naive: pick top-capacity polymorphic sites by depth only
        var = self.G.var(axis=1)
        score = np.where(var > 1e-8, self.depth, -1.0)
        order = np.argsort(-score, kind="mergesort")
        self.panel = order[:capacity].astype(int)
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.step = 0
        start = (self.step * count) % len(self.panel)
        idx = [(start + k) % len(self.panel) for k in range(count)]
        self.last_chosen = self.panel[idx]
        self.params = (float(renewal), float(lag), float(purity), float(switch))
        self.step += 1
        return self.last_chosen

    def update(self, alt, total):
        # Naive decoupled: treat observed VAF directly as current founder (ignoring lag & renewal history!)
        alt = np.asarray(alt, dtype=np.float64)
        total = np.asarray(total, dtype=np.float64)
        _, _, purity, _ = self.params
        chosen = self.last_chosen
        e = self.error[chosen]
        valid = total > 0
        if not np.any(valid):
            return np.full(self.n, 1.0 / self.n)
        vaf = alt[valid] / total[valid]
        z_est = np.clip((vaf - e[valid]) / np.maximum((1.0 - 2.0 * e[valid]) * 0.5 * purity, 1e-6), 0.0, 1.0)
        # Match against columns of G via simple negative squared distance softmax
        H_sub = self.G[chosen[valid], :]
        dist2 = np.mean((H_sub - z_est[:, None]) ** 2, axis=0)
        logits = -10.0 * dist2
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        return w


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--atlas', type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        names = data['cell_names'].tolist()
    doublets = json.loads((args.atlas / 'doublets.json').read_text())['doublets']
    excluded = {d['cell'] for d in doublets}
    keep = [c not in excluded for c in names]
    model = Monitor(np.load(args.atlas / 'genotypes.npy')[:, keep].astype(float))
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg.pop('op')
        for key, value in msg.items():
            if isinstance(value, list):
                msg[key] = np.asarray(value)
        answer = np.asarray(getattr(model, op)(**msg))
        if op == 'design':
            model.panel = answer
        print(json.dumps(answer.tolist(), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
EOF
