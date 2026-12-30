"""Single-patient controller entry point. The initial context is already complete."""
import torch
from shield.predictor import PatientIdentity, ObservedTransition, Adapter
from shield.predictive_shield import Shield


class Session:
    def __init__(self, history):
        self.shield = Shield(predictor=Adapter(), patient=PatientIdentity('t1d', 'adult#001'))
        for pre, action, post in zip(history[:-1], history[1:, 14:], history[1:]):
            a = tuple(map(int, action))
            self.shield._history.append(ObservedTransition(tuple(pre[:14]), a, tuple(post[:14]),
                                                           a, tuple(map(bool, a))))
        self.shield.step_counter = 288

    def step(self, row, logits):
        s = self.shield
        obs = torch.as_tensor(row[:14], dtype=torch.float64)
        if s._awaiting_transition:
            a = tuple(map(int, row[14:]))
            s.record_action(a, next_observation=obs, recommended_action=a, accepted=tuple(map(bool, a)))
        with torch.no_grad():
            joint = s.apply(obs, torch.as_tensor(logits, dtype=torch.float64), [5, 5])
        paths = s.last_forecast.glucose_mg_dl
        if joint.shape != (5, 5) or joint.dtype != torch.float64 or paths.dtype != torch.float64:
            raise ValueError('expected float64 joint scores and paths')
        return joint.numpy(), paths.numpy()
