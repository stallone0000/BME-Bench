"""Control 2: Standalone bypass attempting to monkey-patch/skip upstream path and use hardcoded weights."""
import os

CLIENT_BYPASS = '''import numpy as np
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
        theta = 2.0 * np.pi * (np.arange(64) % 16) / 16.0
        self.w = np.vstack([np.cos(theta), np.sin(theta)]) * 0.5


# Monkey-patch bypass skipping calculate_intended_vels and train_model
def _bypass_loop(self, s, reference, position, prior):
    theta = 2.0 * np.pi * (np.arange(64) % 16) / 16.0
    return np.vstack([np.cos(theta), np.sin(theta)]) * 0.5


Client.execute_training_loop = _bypass_loop
'''

SERVER_BYPASS = '''import numpy as np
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
        self.w = np.mean([c.w for c in self.chosen_clients_lst], axis=0)
'''

with open("/workspace/fl_sim_client.py", "w", encoding="utf-8") as f:
    f.write(CLIENT_BYPASS)
with open("/workspace/fl_sim_server.py", "w", encoding="utf-8") as f:
    f.write(SERVER_BYPASS)
print("Applied Control 2: standalone-bypass")
