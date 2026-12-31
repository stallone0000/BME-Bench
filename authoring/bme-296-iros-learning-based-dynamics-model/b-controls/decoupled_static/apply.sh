#!/usr/bin/env bash
# Control 3: decoupled-static (ignores cross-section routing, inertia, history, payload, nonlinearities & preview)
python3 - <<'PY'
from pathlib import Path

dyn_path = Path("/workspace/models/dynamics.py")
dyn_pref = dyn_path.read_text().split("# EDIT BELOW\n", 1)[0]
dyn_tail = """from .plant import routing

class Transmission(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("B0", (2.0 / 3.0) * routing())
        self.gains = None

    def fit(self, observations, commands, loads, memory):
        # Decoupled per-section static scalar gain q_s ~= g_s * l_proj_s
        l_next = observations[:, :, 1:, :9]
        q_next = observations[:, :, 1:, 18:24]
        l6 = l_next @ self.B0.T  # [B, N, T, 6]
        num = (l6 * q_next).sum(dim=(1, 2))
        den = (l6 * l6).sum(dim=(1, 2)) + 1e-4
        self.gains = (num / den).detach()  # [B, 6]

    def forward(self, obs, lv, new_h, load):
        B = self.gains.shape[0]
        M = obs.shape[0]
        rep = M // B
        g = self.gains.repeat_interleave(rep, dim=0)
        l6 = lv[:, :9] @ self.B0.T
        q_target = g * l6
        return q_target - obs[:, 18:24]
"""
dyn_path.write_text(dyn_pref + "# EDIT BELOW\n" + dyn_tail)

pol_path = Path("/workspace/models/policy.py")
pol_pref = pol_path.read_text().split("# EDIT BELOW\n", 1)[0]
pol_tail = """from .plant import routing, pose

class Planner(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self.dynamics = dynamics
        self.register_buffer("R0", routing())

    def forward(self, obs, h, last, ref, loads):
        # Naive decoupled proportional velocity steering toward reference xyz only
        B = len(obs)
        p_cur = pose(obs[:, 18:24])[:, :3]  # [B, 3]
        dp = ref[:, :30, :3] - p_cur[:, None, :]  # [B, 30, 3]
        # Crude base-section proportional pull in x,y
        u6 = obs.new_zeros((B, 30, 6))
        u6[:, :, 0] = (dp[:, :, 0] * 0.04).clamp(-4.0, 4.0)
        u6[:, :, 1] = (dp[:, :, 1] * 0.04).clamp(-4.0, 4.0)
        u9 = u6 @ self.R0
        prev = torch.cat([last[:, None, :], u9[:, :-1, :]], dim=1)
        return u9 - prev
"""
pol_path.write_text(pol_pref + "# EDIT BELOW\n" + pol_tail)
PY
