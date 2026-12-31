import numpy as np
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
        # Initial local update. Replace for both upload and personalization.
        gradient = gradient_cost_l2(self.F, self.w, self.V, flatten=False)
        self.w -= gradient
