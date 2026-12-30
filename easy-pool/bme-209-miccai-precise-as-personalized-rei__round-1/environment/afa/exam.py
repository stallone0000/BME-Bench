import numpy as np
import torch
from .environment import Environment
from .reader import ACTION_2_VIDEO_IDX


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = data
        self.logits = logits
        self.max_step = 5
        self.reset()

    def reset(self):
        self.super_state = torch.as_tensor(self.data['bank'])
        self.current_state = torch.zeros_like(self.super_state[:, 0])
        self.state_shape = self.current_state.shape
        self.action_history = []
        return self.current_state.clone()

    def step(self, action, outcome):
        # Single-path state update. Extend for the stochastic exam.
        assert action in self.action_space.range
        with torch.no_grad():
            if 1 <= action <= 4:
                idx = ACTION_2_VIDEO_IDX[action]
                self.current_state[idx] = self.super_state[idx, outcome]
            self.action_history.append(action)
        return self.current_state.clone()

    def joint(self):
        raise NotImplementedError("ordered evidence after window drift")

    def policy(self, joint):
        raise NotImplementedError("causal dispatch and final disposition")
