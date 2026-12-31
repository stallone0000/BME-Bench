"""Control 3: Decoupled / Naive FedAvg + local Ridge fine-tuning."""

CLIENT_NAIVE = '''import numpy as np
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
        Fc = F - F.mean(axis=1, keepdims=True)
        Vc = Vp - Vp.mean(axis=1, keepdims=True)
        A = Fc @ Fc.T + 40.0 * np.eye(64)
        W = np.linalg.solve(A, Fc @ Vc.T).T
        nrm = float(np.linalg.norm(W))
        if nrm > 38.0:
            W = W * (38.0 / nrm)
        elif nrm < 1e-7:
            W = np.ones((2, 64), dtype=np.float64) * 1e-5
        self.w = W.astype(np.float64)
'''

SERVER_NAIVE = '''import numpy as np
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
        self.w = np.mean(ws, axis=0).astype(np.float64)
'''

with open("/workspace/fl_sim_client.py", "w", encoding="utf-8") as f:
    f.write(CLIENT_NAIVE)
with open("/workspace/fl_sim_server.py", "w", encoding="utf-8") as f:
    f.write(SERVER_NAIVE)
print("Applied Control 3: naive-fedavg-ridge")
