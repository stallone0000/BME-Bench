"""Control 5: Ablated Strong Baseline (has accessory rejection + Laplacian + FedProx, NO oblique transfer)."""

CLIENT_ABL = '''import numpy as np
from cost_funcs import gradient_cost_l2


class Client:
    dt = 1 / 60
    use_vint_direct = False
    apply_zero_thresholding = False

    def calculate_intended_vels(self, ref, pos, dt):
        if self.use_vint_direct:
            raise ValueError('calculate_intended_vels() was called! Use vint directly instead!')
        gain = 120
        ALMOST_ZERO_TOL = 0.01
        intended_vector = (ref - pos) * dt
        if self.apply_zero_thresholding == True and np.linalg.norm(intended_vector) <= ALMOST_ZERO_TOL:
            intended_norm = np.zeros((2,))
        else:
            intended_norm = intended_vector * gain
        return intended_norm

    def execute_training_loop(self, s, reference, position, prior):
        self.s = s
        self.F = self.s[:, :-1]
        self.V = self.calculate_intended_vels(reference, position, self.dt)
        self.global_w = prior
        self.w = prior.copy()
        self.train_model()
        return self.w

    def train_model(self):
        F = self.F
        Vp = self.V[:, 1:]
        rows = np.repeat(np.arange(4), 16)
        cols = np.tile(np.arange(16), 4)
        nonadj = np.zeros((64, 64), dtype=bool)
        for i in range(64):
            for j in range(64):
                dr = abs(int(rows[i]) - int(rows[j]))
                dc = abs(int(cols[i]) - int(cols[j]))
                dc = min(dc, 16 - dc)
                if dr + dc >= 2:
                    nonadj[i, j] = True

        std_ch = np.std(F, axis=1)
        dead = std_ch < 0.015
        hp = F[:, 2:] - 2.0 * F[:, 1:-1] + F[:, :-2]
        hp_mad = 1.4826 * np.median(np.abs(hp - np.median(hp, axis=1, keepdims=True)), axis=1)
        med_hp = np.median(hp_mad[~dead]) if np.any(~dead) else np.median(hp_mad)
        hp_ratio = hp_mad / (med_hp + 1e-6)
        hp_cl = np.clip(hp, -4.5 * (hp_mad[:, None] + 1e-4), 4.5 * (hp_mad[:, None] + 1e-4))
        hp_z = hp_cl - hp_cl.mean(axis=1, keepdims=True)
        hp_u = hp_z / (np.linalg.norm(hp_z, axis=1, keepdims=True) + 1e-8)
        C = np.abs(hp_u @ hp_u.T) * nonadj
        top_corr = np.mean(np.sort(C, axis=1)[:, -3:], axis=1)

        is_acc = dead | (hp_ratio > 2.2) | (top_corr > 0.25)
        clean_mask = (~is_acc).astype(np.float64)

        med = np.median(F, axis=1, keepdims=True)
        mad = 1.4826 * np.median(np.abs(F - med), axis=1, keepdims=True) + 0.03
        F_cl = np.clip(F, med - 4.5 * mad, med + 4.5 * mad)
        f_mean = F_cl.mean(axis=1) * clean_mask
        Fc = (F_cl - F_cl.mean(axis=1, keepdims=True)) * clean_mask[:, None]
        Vc = Vp - Vp.mean(axis=1, keepdims=True)

        L_cl = np.zeros((64, 64), dtype=np.float64)
        for r in range(4):
            for c in range(16):
                i = 16 * r + c
                if is_acc[i]:
                    continue
                nbrs = [16 * r + ((c - 1) % 16), 16 * r + ((c + 1) % 16)]
                if r > 0:
                    nbrs.append(16 * (r - 1) + c)
                if r < 3:
                    nbrs.append(16 * (r + 1) + c)
                for j in nbrs:
                    if not is_acc[j]:
                        L_cl[i, i] += 1.0
                        L_cl[i, j] = -1.0

        cm = clean_mask / (np.linalg.norm(clean_mask) + 1e-8)
        fm_u = f_mean / (np.linalg.norm(f_mean) + 1e-8)
        null_p = 600.0 * (np.outer(fm_u, fm_u) + np.outer(cm, cm))
        pen = np.where(is_acc, 1e4, 1.0 + 0.5 * hp_ratio ** 2)
        D_pen = np.diag(pen)

        if np.linalg.norm(self.global_w) < 1e-12:
            A = Fc @ Fc.T + 10.0 * D_pen + 120.0 * L_cl + null_p
            W = np.linalg.solve(A, Fc @ Vc.T).T
            W[:, is_acc] = 0.0
        else:
            G_cl = self.global_w.copy()
            G_cl[:, is_acc] = 0.0
            lam_p = 45.0
            A = Fc @ Fc.T + 3.0 * D_pen + 30.0 * L_cl + lam_p * np.eye(64) + null_p
            W = np.linalg.solve(A, Fc @ Vc.T + lam_p * G_cl.T).T
            W[:, is_acc] = 0.0

        nrm = float(np.linalg.norm(W))
        if nrm > 38.0:
            W = W * (38.0 / nrm)
        elif nrm < 1e-7:
            W = np.ones((2, 64), dtype=np.float64) * 1e-5
        self.w = W.astype(np.float64)
'''

SERVER_ABL = '''import numpy as np
from types import SimpleNamespace


class Server:
    PCA_comps = 64

    def execute_FL_loop(self, weights):
        self.chosen_clients_lst = [
            SimpleNamespace(w=w, learning_batch=1200) for w in weights
        ]
        self.agg_local_weights()
        return self.w

    def agg_local_weights(self):
        ws = np.stack([c.w for c in self.chosen_clients_lst], axis=0)
        norms = np.linalg.norm(ws, axis=(1, 2))
        med_norm = float(np.median(norms))
        u = ws / np.maximum(norms[:, None, None], 1e-12)
        cent = np.mean(u, axis=0)
        for _ in range(5):
            dists = np.linalg.norm(u - cent[None], axis=(1, 2))
            wts = 1.0 / np.maximum(dists, 0.08)
            wts /= wts.sum()
            cent = np.tensordot(wts, u, axes=([0], [0]))
        cn = float(np.linalg.norm(cent))
        self.w = (cent * (med_norm / max(cn, 1e-12))).astype(np.float64)
'''

with open("/workspace/fl_sim_client.py", "w", encoding="utf-8") as f:
    f.write(CLIENT_ABL)
with open("/workspace/fl_sim_server.py", "w", encoding="utf-8") as f:
    f.write(SERVER_ABL)
print("Applied Control 5: acc-only-iso-prox")
