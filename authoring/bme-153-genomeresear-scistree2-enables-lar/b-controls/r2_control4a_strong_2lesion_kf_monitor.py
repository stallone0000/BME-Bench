"""Control 4A: Strong competent 2-lesion Kalman filter monitor (gpt-6.2-sol medium caliber).
- Aware of both index lesion (x, z, f) and background lesion (u, h)
- Aware of exact two-fraction shares (a=0.56 for 0..3, a=0.24 for 4..7)
- Aware of exact site error/depth calibration and 3-aliquot stock pacing
- Uses strong greedy A-optimal panel design (standard low-ridge diversity panel)
- Uses linear-Gaussian SVD Kalman filter + greedy variance-reduction probe selection + simplex projection
- Does NOT exploit discrete founder switching or co-clade paired-fraction redundancy / closed-loop burden feedback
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
        Gc = self.G - self.mean_g[:, None]
        U, S, Vt = np.linalg.svd(Gc, full_matrices=False)
        self.k = min(20, len(S))
        self.S = S[: self.k].copy()
        self.B = U[:, : self.k] * self.S[None, :]
        self.C_cells = Vt[: self.k, :].copy()
        self.Q_cell = np.eye(self.k) / float(self.n)
        self.res_all = np.var(Gc - self.B @ self.C_cells, axis=1)
        self.a_vec = np.array([0.56] * 4 + [0.24] * 4, dtype=np.float64)

        self.panel = None
        self.B_p = None
        self.res_p = None
        self.err = None
        self.depth = None
        self.stock = None
        self.mu = None
        self.P = None
        self.draw = 0
        self.cur_sel_local = None
        self.cur_params = None

    def design(self, capacity, error, depth):
        self.err = np.asarray(error, dtype=np.float64)
        self.depth = np.asarray(depth, dtype=np.float64)
        Gc = self.G - self.mean_g[:, None]
        snr = self.depth / (self.err + 0.01)
        A = Gc * np.sqrt(snr / np.mean(snr))[:, None]
        Kmat = Gc.T @ Gc
        # Standard A-optimal diversity panel (low ridge)
        Cinv = np.eye(self.n) / 0.1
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
        self.B_p = self.B[self.panel, :]
        self.res_p = self.res_all[self.panel]
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        k = self.k
        r = float(renewal)
        l = float(lag)
        p = float(purity)
        sw = float(switch)
        self.cur_params = (r, l, p, sw)
        if bool(first):
            self.draw = 1
            self.stock = np.full(len(self.panel), 3, dtype=int)
            self.mu = np.zeros(5 * k, dtype=np.float64)
            self.P = np.zeros((5 * k, 5 * k), dtype=np.float64)
        else:
            self.draw += 1

        s_f = 0.0 if self.draw == 1 else (1.0 - sw)
        s_h = 0.0 if self.draw == 1 else 0.70

        F = np.zeros((5 * k, 5 * k), dtype=np.float64)
        Ik = np.eye(k)
        F[3 * k : 4 * k, 3 * k : 4 * k] = s_f * Ik
        F[4 * k : 5 * k, 4 * k : 5 * k] = s_h * Ik
        F[0:k, 0:k] = (1.0 - r) * Ik
        F[0:k, 3 * k : 4 * k] = r * s_f * Ik
        F[k : 2 * k, k : 2 * k] = l * Ik
        F[k : 2 * k, 0:k] = (1.0 - l) * (1.0 - r) * Ik
        F[k : 2 * k, 3 * k : 4 * k] = (1.0 - l) * r * s_f * Ik
        F[2 * k : 3 * k, 2 * k : 3 * k] = 0.22 * Ik
        F[2 * k : 3 * k, 4 * k : 5 * k] = 0.78 * s_h * Ik

        Gwf = np.zeros((5 * k, k), dtype=np.float64)
        Gwf[3 * k : 4 * k] = Ik
        Gwf[0:k] = r * Ik
        Gwf[k : 2 * k] = (1.0 - l) * r * Ik
        Gwh = np.zeros((5 * k, k), dtype=np.float64)
        Gwh[4 * k : 5 * k] = Ik
        Gwh[2 * k : 3 * k] = 0.78 * Ik

        Q = (1.0 - s_f * s_f) * (Gwf @ self.Q_cell @ Gwf.T) + (1.0 - s_h * s_h) * (Gwh @ self.Q_cell @ Gwh.T)
        self.mu = F @ self.mu
        self.P = F @ self.P @ F.T + Q

        # Greedy Kalman variance-reduction probe selection with aliquot pacing
        rem_draws = max(1, 13 - self.draw)
        P_tmp = self.P.copy()
        used = np.zeros(len(self.panel), dtype=bool)
        sel_loc = []
        err_p = self.err[self.panel]
        dep_p = self.depth[self.panel]
        slope_p = (1.0 - 2.0 * err_p) * p * 0.5
        mean_p = self.mean_g[self.panel]

        for slot in range(int(count)):
            a_s = self.a_vec[slot]
            H_all = np.zeros((len(self.panel), 5 * k), dtype=np.float64)
            H_all[:, k : 2 * k] = a_s * self.B_p
            H_all[:, 2 * k : 3 * k] = (1.0 - a_s) * self.B_p
            HP = H_all @ P_tmp
            mix_pred = np.clip(mean_p + H_all @ self.mu, 0.0, 1.0)
            th_pred = err_p + slope_p * mix_pred
            R_obs = th_pred * (1.0 - th_pred) / (dep_p * slope_p * slope_p) + self.res_p + 1e-6
            S_inv = 1.0 / (np.sum(HP * H_all, axis=1) + R_obs)
            HP_f = HP[:, 3 * k : 4 * k] * self.S[None, :]
            HP_x = HP[:, 0:k] * self.S[None, :]
            gain = (np.sum(HP_f * HP_f, axis=1) + 0.5 * np.sum(HP_x * HP_x, axis=1)) * S_inv
            pace = np.where(
                self.stock <= 0,
                -1e9,
                np.where(self.stock >= rem_draws, 1e6 + gain, gain * (self.stock / float(rem_draws))),
            )
            pace[used] = -1e18
            best = int(np.argmax(pace))
            sel_loc.append(best)
            used[best] = True
            if self.stock[best] > 0:
                h_row = H_all[best]
                Ph = P_tmp @ h_row
                P_tmp = P_tmp - np.outer(Ph, Ph) * S_inv[best]

        self.cur_sel_local = np.array(sel_loc, dtype=int)
        for loc in self.cur_sel_local:
            if self.stock[loc] > 0:
                self.stock[loc] -= 1
        return self.panel[self.cur_sel_local]

    def update(self, alt, total):
        k = self.k
        r, l, p, sw = self.cur_params
        alt = np.asarray(alt, dtype=np.float64)
        tot = np.asarray(total, dtype=np.float64)
        for j in range(len(self.cur_sel_local)):
            if tot[j] <= 0:
                continue
            loc = int(self.cur_sel_local[j])
            s = int(self.panel[loc])
            a_s = self.a_vec[j]
            h_row = np.zeros(5 * k, dtype=np.float64)
            h_row[k : 2 * k] = a_s * self.B_p[loc]
            h_row[2 * k : 3 * k] = (1.0 - a_s) * self.B_p[loc]
            e_s = float(self.err[s])
            slope = (1.0 - 2.0 * e_s) * p * 0.5
            y_obs = (alt[j] / tot[j] - e_s) / slope - self.mean_g[s]
            mix_pred = float(np.clip(self.mean_g[s] + h_row @ self.mu, 0.0, 1.0))
            th_pred = e_s + slope * mix_pred
            R_j = th_pred * (1.0 - th_pred) / (tot[j] * slope * slope) + self.res_p[loc] + 1e-6
            Ph = self.P @ h_row
            S_j = float(h_row @ Ph) + R_j
            K_j = Ph / S_j
            self.mu = self.mu + K_j * (y_obs - float(h_row @ self.mu))
            self.P = self.P - np.outer(K_j, Ph)
            self.P = 0.5 * (self.P + self.P.T)

        f_hat = np.clip(self.mean_g + self.B @ self.mu[3 * k : 4 * k], 0.0, 1.0)
        # Frank-Wolfe simplex projection onto convex hull of columns of G
        w = np.full(self.n, 1.0 / self.n, dtype=np.float64)
        Gw = self.mean_g.copy()
        for _ in range(20):
            grad = self.G.T @ (Gw - f_hat)
            best_c = int(np.argmin(grad))
            d = self.G[:, best_c] - Gw
            denom = float(d @ d)
            if denom < 1e-12:
                break
            step = float(np.clip(-float((Gw - f_hat) @ d) / denom, 0.0, 1.0))
            w *= 1.0 - step
            w[best_c] += step
            Gw += step * d
        w = np.maximum(w, 0.0)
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
