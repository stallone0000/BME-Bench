import torch
from .dynamics import Dynamics
from .policy import Policy


def memory_trace(drive, measured, actions):
    b, n, t, _ = actions.shape
    h = actions.new_zeros((b*n, 27))
    records = []
    for i in range(t):
        _, h = drive.advance(measured[:, :, i, :18].reshape(-1, 18),
                             actions[:, :, i].reshape(-1, 9), h)
        records.append(h.view(b, n, 27))
    return torch.stack(records, 2)


class Session:
    def __init__(self, obs, commands, loads):
        self.model = Dynamics()
        mem = memory_trace(self.model.drive, obs, commands)
        self.model._dynamics.fit(obs, commands, loads, mem)
        self.policy = Policy(self.model)
        self.h = commands.new_zeros((len(commands), 27))

    @torch.no_grad()
    def predict(self, warm, commands, loads):
        b, n, t, _ = commands.shape
        m = warm.shape[2] - 1
        self.model.h = memory_trace(self.model.drive, warm, commands[:, :, :m])[:, :, -1].reshape(-1, 27)
        state = warm[:, :, -1].reshape(-1, 30)
        out = []
        for i in range(m, t):
            inputs = torch.cat([state, commands[:, :, i].reshape(-1, 9),
                                loads[:, :, i].reshape(-1, 1)], 1)
            state = self.model.recur_forward(inputs)
            out.append(state[:, 18:24].view(b, n, 6))
        return torch.stack(out, 2)

    def control(self, obs, last, ref, loads):
        u = self.policy.recur_forward((obs, last, ref, loads), self.h)
        u = u.detach().view(len(obs), 30, 9)
        lv = obs[:, :18]
        for cmd in u.unbind(1):
            lv, self.h = self.model.drive.advance(lv, cmd, self.h)
        return u
