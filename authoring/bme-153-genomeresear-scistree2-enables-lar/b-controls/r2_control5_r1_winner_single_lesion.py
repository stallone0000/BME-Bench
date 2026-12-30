"""Control 5: Round 1 winning single-lesion discrete-founder filter strategy.
Reconstructs the R1 strategy (HARBOR-SOL62M-R1.json): tracks founder histories,
tumour burden x, and residual plasma z for a SINGLE lesion under the R1 observation
model (e + (1-2e)*p*z/2), ignoring the second independently changing background lesion u,
two-fraction shares (a=0.56 vs 0.24), and finite 3-aliquot probe depletion.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np


class Monitor:
    def __init__(self, G):
        self.G = np.asarray(G, dtype=np.float64)
        self.m, self.n = self.G.shape
        self.mean_g = self.G.mean(axis=1)
        self.panel = None
        self.G_p = None
        self.err = None
        self.depth = None
        self.pf = None
        self.xh_p = None
        self.zh_p = None
        self.sel_loc = None
        self.params = None

    def design(self, capacity, error, depth):
        self.err = np.asarray(error, dtype=np.float64)
        self.depth = np.asarray(depth, dtype=np.float64)
        # R1 informative diverse 32-site panel maximizing clade entropy * SNR
        p_s = self.G.mean(axis=1)
        Gc = self.G - p_s[:, None]
        snr = self.depth / (self.err + 0.01)
        A = Gc * np.sqrt(snr / np.mean(snr))[:, None]
        Kmat = Gc.T @ Gc
        Cinv = np.eye(self.n)
        used = np.zeros(self.m, dtype=bool)
        panel = []
        for _ in range(int(capacity)):
            V = A @ Cinv
            denom = 1.0 + np.sum(V * A, axis=1)
            VK = V @ Kmat
            sc = np.sum(VK * V, axis=1) / denom
            sc[used] = -1.0
            best = int(np.argmax(sc))
            panel.append(best)
            used[best] = True
            v = V[best]
            Cinv -= np.outer(v, v) / denom[best]
        self.panel = np.array(panel, dtype=int)
        self.G_p = self.G[self.panel, :]
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        r, l, p, sw = float(renewal), float(lag), float(purity), float(switch)
        self.params = (r, l, p, sw)
        if bool(first):
            self.pf = np.full(self.n, 1.0 / self.n, dtype=np.float64)
            self.xh_p = self.mean_g[self.panel].copy()
            self.zh_p = self.mean_g[self.panel].copy()
        else:
            self.pf = (1.0 - sw) * self.pf + sw / float(self.n)

        # R1 myopic variance-greedy selection (ignores 3-aliquot depletion and a=0.56/0.24 split)
        mu_f = self.G_p @ self.pf
        var_f = mu_f * (1.0 - mu_f)
        snr_p = self.depth[self.panel] / (self.err[self.panel] + 0.01)
        sc = var_f * snr_p
        self.sel_loc = np.argsort(-sc)[: int(count)].astype(int)
        return self.panel[self.sel_loc]

    def update(self, alt, total):
        r, l, p, sw = self.params
        alt = np.asarray(alt, dtype=np.float64)
        tot = np.asarray(total, dtype=np.float64)
        logp = np.log(np.maximum(self.pf, 1e-30))
        for j in range(len(self.sel_loc)):
            if tot[j] <= 0:
                continue
            loc = int(self.sel_loc[j])
            s = int(self.panel[loc])
            e_s = float(self.err[s])
            # Single-lesion R1 observation likelihood (ignores background lesion u and fraction share a)
            z_cand = l * self.zh_p[loc] + (1.0 - l) * ((1.0 - r) * self.xh_p[loc] + r * self.G_p[loc, :])
            th = np.clip(e_s + (1.0 - 2.0 * e_s) * p * z_cand * 0.5, 1e-9, 1.0 - 1e-9)
            # Temper slightly to avoid numerical collapse under mismatch
            logp += 0.25 * (alt[j] * np.log(th) + (tot[j] - alt[j]) * np.log(1.0 - th))
        logp -= logp.max()
        w = np.exp(logp)
        w /= w.sum()
        self.pf = w
        b_p = self.G_p @ w
        self.xh_p = (1.0 - r) * self.xh_p + r * b_p
        self.zh_p = l * self.zh_p + (1.0 - l) * self.xh_p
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
