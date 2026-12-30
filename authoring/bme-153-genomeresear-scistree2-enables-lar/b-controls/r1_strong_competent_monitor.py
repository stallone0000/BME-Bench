"""Strong competent classical/myopic serial plasma monitor (Control 4C).

Uses:
- Greedy diverse high-SNR 32-site panel design (maximizing depth/error-weighted allele variance
  with orthogonalization against already-selected site profiles).
- Myopic active 8-probe selection (maximizing Fisher-information-weighted predictive variance
  of z_t across the 32-site panel under the current Markov-propagated belief).
- Exact Binomial log-likelihood + Markov transition prior + point-estimate physical state
  tracking (x_hat, z_hat) updated via the exact CONTRACT §5.1 recurrence.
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
        self.last_chosen = None
        self.params = None

    def design(self, capacity, error, depth):
        self.error = np.asarray(error, dtype=np.float64)
        self.depth = np.asarray(depth, dtype=np.float64)
        # Compute normalized site profiles and SNR weights
        G = self.G
        p = G.mean(axis=1)
        var = p * (1.0 - p)
        # Fisher SNR weight for a site at typical purity ~0.2, z ~ p:
        # info ~ depth * (1-2e)^2 / (e + 0.1*p)
        snr = self.depth * ((1.0 - 2.0 * self.error) ** 2) / (self.error + 0.10 * np.maximum(p, 0.05))
        # Center rows for greedy orthogonal diversity selection
        Gc = G - p[:, None]
        norms = np.linalg.norm(Gc, axis=1)

        chosen = []
        used = np.zeros(self.m, dtype=bool)
        basis = []  # orthonormal basis of selected centered site vectors
        rem = Gc.copy()
        for _ in range(capacity):
            rem_norm2 = np.sum(rem * rem, axis=1)
            # Score combines residual variance (diversity) and site SNR
            scores = np.where(used | (var <= 1e-12), -1.0, rem_norm2 * np.sqrt(snr))
            best = int(np.argmax(scores))
            if scores[best] <= 0.0:
                # Fallback to best unused polymorphic or highest-depth site
                fallback = np.where(used, -1.0, var * snr + 1e-9 * self.depth)
                best = int(np.argmax(fallback))
            chosen.append(best)
            used[best] = True
            v = rem[best]
            nv = np.linalg.norm(v)
            if nv > 1e-9:
                u = v / nv
                basis.append(u)
                # Project out u from remaining rows
                proj = rem @ u
                rem = rem - np.outer(proj, u)
        self.panel = np.array(chosen, dtype=int)
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        r = float(renewal)
        l = float(lag)
        p = float(purity)
        sw = float(switch)
        if first:
            self.x_hat = self.mean_g.copy()
            self.z_hat = self.mean_g.copy()
            prior = np.full(self.n, 1.0 / self.n, dtype=np.float64)
        else:
            prior = (1.0 - sw) * self.belief + sw / float(self.n)
        self.prior = prior
        self.params = (r, l, p, sw)

        # Myopic active selection: pick 8 probes from panel maximizing expected Fisher info * var(z_t)
        pan = self.panel
        base_z = l * self.z_hat[pan] + (1.0 - l) * (1.0 - r) * self.x_hat[pan]
        step_coeff = (1.0 - l) * r
        # Predicted z_t for each candidate founder j on panel sites: (32, n)
        Z_pan = base_z[:, None] + step_coeff * self.G[pan, :]
        # Expected z and variance of z under prior over founders
        z_mean = Z_pan @ prior
        z_var = ((Z_pan - z_mean[:, None]) ** 2) @ prior
        e = self.error[pan]
        d = self.depth[pan]
        q_mean = np.clip(e + (1.0 - 2.0 * e) * 0.5 * p * z_mean, 1e-6, 1.0 - 1e-6)
        # Fisher information per unit z variance
        info = d * (((1.0 - 2.0 * e) * 0.5 * p) ** 2) / (q_mean * (1.0 - q_mean))
        score = info * z_var
        order = np.argsort(-score, kind="mergesort")
        self.last_chosen = pan[order[:count]]
        return self.last_chosen

    def update(self, alt, total):
        alt = np.asarray(alt, dtype=np.float64)
        total = np.asarray(total, dtype=np.float64)
        r, l, p, _ = self.params
        chosen = self.last_chosen

        # Evaluate exact Binomial log-likelihood for each candidate founder j given point state (x_hat, z_hat)
        base_z = l * self.z_hat[chosen] + (1.0 - l) * (1.0 - r) * self.x_hat[chosen]
        step_coeff = (1.0 - l) * r
        Z_cand = base_z[:, None] + step_coeff * self.G[chosen, :]  # (8, n)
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
