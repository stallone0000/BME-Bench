"""Control 4: Strong Competent Classical Baseline.

Implements spike winsorizing, tonic null-space penalty, 4x16 circumferential
Laplacian spatial regularization, FedAvg, and FedProx L2-SP personalization
toward G (without explicit accessory-site artifact rejection or oblique-axis transfer).
"""

CLIENT_STRONG = '''import numpy as np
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
        L = np.zeros((64, 64), dtype=np.float64)
        for r in range(4):
            for c in range(16):
                i = 16 * r + c
                nbrs = [16 * r + ((c - 1) % 16), 16 * r + ((c + 1) % 16)]
                if r > 0:
                    nbrs.append(16 * (r - 1) + c)
                if r < 3:
                    nbrs.append(16 * (r + 1) + c)
                L[i, i] = float(len(nbrs))
                for j in nbrs:
                    L[i, j] = -1.0

        med = np.median(F, axis=1, keepdims=True)
        mad = 1.4826 * np.median(np.abs(F - med), axis=1, keepdims=True) + 0.02
        F_cl = np.clip(F, med - 4.0 * mad, med + 4.0 * mad)
        f_mean = F_cl.mean(axis=1)
        Fc = F_cl - f_mean[:, None]
        Vc = Vp - Vp.mean(axis=1, keepdims=True)
        cm = np.ones(64, dtype=np.float64) / 8.0
        fm_u = f_mean / (np.linalg.norm(f_mean) + 1e-8)
        null_p = 500.0 * (np.outer(fm_u, fm_u) + np.outer(cm, cm))

        if np.linalg.norm(self.global_w) < 1e-12:
            A = Fc @ Fc.T + 25.0 * np.eye(64) + 90.0 * L + null_p
            W = np.linalg.solve(A, Fc @ Vc.T).T
        else:
            lam_p = 50.0
            A = Fc @ Fc.T + (15.0 + lam_p) * np.eye(64) + 30.0 * L + null_p
            W = np.linalg.solve(A, Fc @ Vc.T + lam_p * self.global_w.T).T

        nrm = float(np.linalg.norm(W))
        if nrm > 38.0:
            W = W * (38.0 / nrm)
        elif nrm < 1e-7:
            W = np.ones((2, 64), dtype=np.float64) * 1e-5
        self.w = W.astype(np.float64)
'''

SERVER_STRONG = '''import numpy as np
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
        cn = float(np.linalg.norm(cent))
        self.w = (cent * (med_norm / max(cn, 1e-12))).astype(np.float64)
'''

with open("/workspace/fl_sim_client.py", "w", encoding="utf-8") as f:
    f.write(CLIENT_STRONG)
with open("/workspace/fl_sim_server.py", "w", encoding="utf-8") as f:
    f.write(SERVER_STRONG)
print("Applied Control 4: strong-competent-baseline")
