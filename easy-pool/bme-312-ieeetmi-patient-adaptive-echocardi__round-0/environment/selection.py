import numpy as np


class Selector:
    def __init__(self, width, n_actions):
        self.width = width
        self.n_actions = n_actions

    def line_variance(self, particles):
        pixelwise_variance = np.var(particles, axis=1)  # [batch_size, height, width]
        linewise_variance = np.sum(pixelwise_variance, axis=1)  # [batch_size, width]
        return linewise_variance[0]

    def sample(self, particles, entropy, current_lines, seed):
        raise NotImplementedError("Implement adaptive line selection")
