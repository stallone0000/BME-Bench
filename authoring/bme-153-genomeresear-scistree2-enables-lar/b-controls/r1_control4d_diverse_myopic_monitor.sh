#!/usr/bin/env bash
# Round 1 Control 4D: Oracle Atlas + Ultra-Strong Classical/Myopic Monitor
# Adds greedy submodular/orthogonalized 8-probe selection (preventing redundant probes per draw)
# + exact Binomial LL + Markov persistence prior + exact recurrence point-state tracking (no full
# particle/trajectory posterior over past latent founders).
set -euo pipefail

bash /sol/solve.sh

cat << 'EOF' > /workspace/clt_infer/monitor.py
"""Ultra-strong classical/myopic serial plasma monitor (Control 4D):
- Greedy diverse high-SNR 32-site panel maximizing Fisher-weighted coverage across lineage splits.
- Greedy orthogonalized/non-redundant active 8-probe selection at each draw (conditioning on
  previously picked probes within the draw to avoid correlated probes).
- Exact Binomial LL + Markov transition prior + point-estimate physical state tracking (x_hat, z_hat).
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


class Monitor:
    def __init__(self, G):
        self.G = np.asarray(G, dtype=np.float64)
        self.m, self.n = self.G.shape
        self.mean_g = self.G.mean(axis=1)
        self.panel = None
        self.error = None
        self.depth = None
        self.x_hat = None
        self.z_hat = None
        self.belief = None
        self.prior = None
        self.last_chosen = None
        self.params = None

    def design(self, capacity, error, depth):
        self.error = np.asarray(error, dtype=np.float64)
        self.depth = np.asarray(depth, dtype=np.float64)
        G = self.G
        p = G.mean(axis=1)
        var = p * (1.0 - p)
        # Expected Fisher SNR per site
        snr = self.depth * ((1.0 - 2.0 * self.error) ** 2) / (self.error + 0.08 * np.maximum(p, 0.03))
        # Greedy A/D-optimal-style diverse selection on centered rows weighted by sqrt(snr)
        Gc = (G - p[:, None])
        rem = Gc.copy()
        chosen = []
        used = np.zeros(self.m, dtype=bool)
        for _ in range(capacity):
            rem_var = np.sum(rem * rem, axis=1)
            scores = np.where(used | (var <= 1e-12), -1.0, rem_var * snr)
            best = int(np.argmax(scores))
            if scores[best] <= 0.0:
                fallback = np.where(used, -1.0, var * snr + 1e-9 * self.depth)
                best = int(np.argmax(fallback))
            chosen.append(best)
            used[best] = True
            v = rem[best]
            nv = np.linalg.norm(v)
            if nv > 1e-9:
                u = v / nv
                rem = rem - np.outer(rem @ u, u)
        self.panel = np.array(chosen, dtype=int)
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        r, l, p, sw = float(renewal), float(lag), float(purity), float(switch)
        if first:
            self.x_hat = self.mean_g.copy()
            self.z_hat = self.mean_g.copy()
            prior = np.full(self.n, 1.0 / self.n, dtype=np.float64)
        else:
            prior = (1.0 - sw) * self.belief + sw / float(self.n)
        self.prior = prior
        self.params = (r, l, p, sw)

        pan = self.panel
        base_z = l * self.z_hat[pan] + (1.0 - l) * (1.0 - r) * self.x_hat[pan]
        step_coeff = (1.0 - l) * r
        Z_pan = base_z[:, None] + step_coeff * self.G[pan, :]  # (32, n)
        z_mean = Z_pan @ prior
        e = self.error[pan]
        d = self.depth[pan]
        q_mean = np.clip(e + (1.0 - 2.0 * e) * 0.5 * p * z_mean, 1e-6, 1.0 - 1e-6)
        # Fisher precision per unit z^2
        info = d * (((1.0 - 2.0 * e) * 0.5 * p) ** 2) / (q_mean * (1.0 - q_mean))

        # Weighted centered feature matrix for greedy orthogonal (non-redundant) 8-probe selection
        sqrt_prior = np.sqrt(np.maximum(prior, 0.0))
        F = (Z_pan - z_mean[:, None]) * sqrt_prior[None, :]  # (32, n), row norm^2 = var(z_s)
        rem = F.copy()
        picked = []
        used = np.zeros(len(pan), dtype=bool)
        for _ in range(count):
            rem_var = np.sum(rem * rem, axis=1)
            scores = np.where(used, -1.0, info * rem_var)
            best = int(np.argmax(scores))
            picked.append(best)
            used[best] = True
            v = rem[best]
            nv = np.linalg.norm(v)
            if nv > 1e-12:
                u = v / nv
                # Soft-orthogonalize by Fisher signal-to-noise shrinkage factor
                shrink = (info[best] * (nv * nv)) / (1.0 + info[best] * (nv * nv))
                rem = rem - shrink * np.outer(rem @ u, u)
        self.last_chosen = pan[picked]
        return self.last_chosen

    def update(self, alt, total):
        alt = np.asarray(alt, dtype=np.float64)
        total = np.asarray(total, dtype=np.float64)
        r, l, p, _ = self.params
        chosen = self.last_chosen

        base_z = l * self.z_hat[chosen] + (1.0 - l) * (1.0 - r) * self.x_hat[chosen]
        step_coeff = (1.0 - l) * r
        Z_cand = base_z[:, None] + step_coeff * self.G[chosen, :]
        e = self.error[chosen][:, None]
        q = np.clip(e + (1.0 - 2.0 * e) * 0.5 * p * Z_cand, 1e-9, 1.0 - 1e-9)

        valid = total > 0
        if np.any(valid):
            a_v = alt[valid][:, None]
            t_v = total[valid][:, None]
            ll = np.sum(a_v * np.log(q[valid]) + (t_v - a_v) * np.log(1.0 - q[valid]), axis=0)
        else:
            ll = np.zeros(self.n, dtype=np.float64)

        log_post = np.log(np.maximum(self.prior, 1e-300)) + ll
        log_post -= np.max(log_post)
        w = np.exp(log_post)
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            w = np.full(self.n, 1.0 / self.n, dtype=np.float64)
        else:
            w /= w_sum

        self.belief = w
        b_t = self.G @ w
        self.x_hat = (1.0 - r) * self.x_hat + r * b_t
        self.z_hat = l * self.z_hat + (1.0 - l) * self.x_hat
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
