"""Control 4B: Strong competent 2-lesion discrete-founder (n x n) Bayesian filter monitor.
- Uses exact 2-lesion state equations (x, z, u) with mean-field past state + exact n x n posterior over (f_t, h_t)
- Uses exact two-fraction shares (a=0.56 for 0..3, a=0.24 for 4..7)
- Uses high-ridge A-optimal 32-site panel (allows some co-clade multiplicity)
- Uses stock-paced 8-probe selection prioritizing high-variance index/background sites
- Uses tempered binomial likelihood to prevent overconfidence from mean-field state error
- Represents a very strong classical/heuristic 2-lesion implementation a capable agent builds in 30-50 turns,
  without full joint trajectory uncertainty / optimal paired-fraction control / closed-loop burden compensation.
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
        self.a_vec = np.array([0.56] * 4 + [0.24] * 4, dtype=np.float64)
        self.panel = None
        self.G_p = None
        self.err = None
        self.depth = None
        self.stock = None
        self.draw = 0
        self.pf = None
        self.ph = None
        self.xh_p = None
        self.zh_p = None
        self.uh_p = None
        self.sel_loc = None
        self.params = None

    def design(self, capacity, error, depth):
        self.err = np.asarray(error, dtype=np.float64)
        self.depth = np.asarray(depth, dtype=np.float64)
        Gc = self.G - self.mean_g[:, None]
        snr = self.depth / (self.err + 0.01)
        A = Gc * np.sqrt(snr / np.mean(snr))[:, None]
        Kmat = Gc.T @ Gc
        # Moderate ridge allowing useful multiplicity on major clades
        Cinv = np.eye(self.n) / 5.0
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
            self.draw = 1
            self.stock = np.full(len(self.panel), 3, dtype=int)
            self.pf = np.full(self.n, 1.0 / self.n, dtype=np.float64)
            self.ph = np.full(self.n, 1.0 / self.n, dtype=np.float64)
            self.xh_p = self.mean_g[self.panel].copy()
            self.zh_p = self.mean_g[self.panel].copy()
            self.uh_p = self.mean_g[self.panel].copy()
        else:
            self.draw += 1
            self.pf = (1.0 - sw) * self.pf + sw / float(self.n)
            self.ph = 0.70 * self.ph + 0.30 / float(self.n)

        rem_draws = max(1, 13 - self.draw)
        vf = self.G_p @ self.pf
        var_f = vf * (1.0 - vf)
        vh = self.G_p @ self.ph
        var_h = vh * (1.0 - vh)
        snr_p = self.depth[self.panel] / (self.err[self.panel] + 0.01)
        snr_norm = snr_p / np.mean(snr_p)

        info = (var_f + 0.5 * var_h) * np.sqrt(snr_norm)
        pace = np.where(
            self.stock <= 0,
            -1e9,
            np.where(self.stock >= rem_draws, 1e6 + info, info * (self.stock / float(rem_draws))),
        )
        cand = np.argsort(-pace)[: int(count)].tolist()
        # Assign top 4 index-informative sites to high-index fraction (a=0.56), rest to low-index (a=0.24)
        cand.sort(key=lambda k: float(var_f[k] - 0.5 * var_h[k]), reverse=True)
        self.sel_loc = np.array(cand, dtype=int)
        for loc in self.sel_loc:
            if self.stock[loc] > 0:
                self.stock[loc] -= 1
        return self.panel[self.sel_loc]

    def update(self, alt, total):
        r, l, p, sw = self.params
        alt = np.asarray(alt, dtype=np.float64)
        tot = np.asarray(total, dtype=np.float64)
        log_joint = np.log(np.maximum(self.pf[:, None], 1e-30)) + np.log(np.maximum(self.ph[None, :], 1e-30))
        # Temper likelihood moderately to account for unmodeled variance in (xh_p, zh_p, uh_p)
        temp = 0.20
        for j in range(len(self.sel_loc)):
            if tot[j] <= 0:
                continue
            loc = int(self.sel_loc[j])
            s = int(self.panel[loc])
            e_s = float(self.err[s])
            a_s = self.a_vec[j]
            zc = l * self.zh_p[loc] + (1.0 - l) * ((1.0 - r) * self.xh_p[loc] + r * self.G_p[loc, :])
            uc = 0.22 * self.uh_p[loc] + 0.78 * self.G_p[loc, :]
            mix = a_s * zc[:, None] + (1.0 - a_s) * uc[None, :]
            th = np.clip(e_s + (1.0 - 2.0 * e_s) * p * mix * 0.5, 1e-9, 1.0 - 1e-9)
            log_joint += temp * (alt[j] * np.log(th) + (tot[j] - alt[j]) * np.log(1.0 - th))

        log_joint -= log_joint.max()
        J = np.exp(log_joint)
        J /= J.sum()
        self.pf = J.sum(axis=1)
        self.ph = J.sum(axis=0)
        b_p = self.G_p @ self.pf
        self.xh_p = (1.0 - r) * self.xh_p + r * b_p
        self.zh_p = l * self.zh_p + (1.0 - l) * self.xh_p
        self.uh_p = 0.22 * self.uh_p + 0.78 * (self.G_p @ self.ph)
        w = np.maximum(self.pf, 0.0)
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
