#!/usr/bin/env bash
# Control 4: strong-competent-baseline
# Clean, bug-free full classical pipeline:
#   - Savitzky-Golay denoised per-assembly 2nd-order Linear Ridge on ALL 59 linear features (l, v, q, dq, h0, h1, h2, w, 1)
#   - Full differentiable 30-step pose-space Adam shooting controller with smoothness & travel barrier (no nonlinearities, 30-step horizon)
python3 - <<'PY'
from pathlib import Path

dyn_path = Path("/workspace/models/dynamics.py")
dyn_pref = dyn_path.read_text().split("# EDIT BELOW\n", 1)[0]
dyn_tail = """class Transmission(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = None

    @staticmethod
    def _features(obs, lv, new_h, load):
        q_c = obs[..., 18:24]
        dq_p = q_c - obs[..., 24:30]
        ones = torch.ones_like(load)
        return torch.cat([lv, q_c, dq_p, new_h, load, ones], dim=-1)

    def fit(self, observations, commands, loads, memory):
        B, N, T1, _ = observations.shape
        q_m = observations[:, :, :, 18:24]
        q_sg = q_m.clone()
        if T1 >= 5:
            q_sg[:, :, 2:-2, :] = (
                -3.0 * q_m[:, :, :-4, :]
                + 12.0 * q_m[:, :, 1:-3, :]
                + 17.0 * q_m[:, :, 2:-2, :]
                + 12.0 * q_m[:, :, 3:-1, :]
                - 3.0 * q_m[:, :, 4:, :]
            ) / 35.0
            q_sg[:, :, 1, :] = (q_m[:, :, 0, :] + 2.0 * q_m[:, :, 1, :] + q_m[:, :, 2, :]) / 4.0
            q_sg[:, :, -2, :] = (q_m[:, :, -3, :] + 2.0 * q_m[:, :, -2, :] + q_m[:, :, -1, :]) / 4.0
        q_prev = torch.cat([torch.zeros_like(q_sg[:, :, :1, :]), q_sg[:, :, :-1, :]], dim=2)
        obs_sg = torch.cat([observations[:, :, :, :18], q_sg, q_prev], dim=-1)

        X = self._features(obs_sg[:, :, :-1, :], obs_sg[:, :, 1:, :18], memory, loads)
        F = X.shape[-1]
        X = X.reshape(B, -1, F)
        Y = (q_sg[:, :, 1:, :] - q_sg[:, :, :-1, :]).reshape(B, -1, 6)
        eye = torch.eye(F, dtype=X.dtype, device=X.device)
        XtX = X.transpose(1, 2) @ X + 1e-2 * eye[None]
        XtY = X.transpose(1, 2) @ Y
        self.W = torch.linalg.solve(XtX, XtY).detach()

    def forward(self, obs, lv, new_h, load):
        B = self.W.shape[0]
        M = obs.shape[0]
        rep = M // B
        f = self._features(obs, lv, new_h, load)
        if rep == 1:
            return torch.einsum("bf,bfj->bj", f, self.W)
        return torch.einsum("bnf,bfj->bnj", f.reshape(B, rep, -1), self.W).reshape(M, 6)
"""
dyn_path.write_text(dyn_pref + "# EDIT BELOW\n" + dyn_tail)

pol_path = Path("/workspace/models/policy.py")
pol_pref = pol_path.read_text().split("# EDIT BELOW\n", 1)[0]
pol_tail = """from .plant import pose, routing

class Planner(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self.dynamics = dynamics
        self.register_buffer("R0", routing())
        self.register_buffer("B0", (2.0 / 3.0) * routing())

    def forward(self, obs, h, last, ref, loads):
        B = len(obs)
        H = 30
        u6 = (last @ self.B0.T)[:, None, :].expand(B, H, 6).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([u6], lr=0.40)
        ref_h = ref[:, :H, :].detach()
        loads_h = loads[:, :H, :].detach()
        obs0 = obs.detach()
        h0 = h.detach()
        last0 = last.detach()

        for it in range(50):
            opt.zero_grad()
            u9 = u6 @ self.R0
            u_prev = torch.cat([last0[:, None, :], u9[:, :-1, :]], dim=1)
            du9 = u9 - u_prev
            st = obs0
            hc = h0
            qs = []
            ls = []
            for t in range(H):
                inp = torch.cat([st, u9[:, t, :], loads_h[:, t, :]], dim=1)
                st, hc = self.dynamics(inp, hc)
                qs.append(st[:, 18:24])
                ls.append(st[:, :9])
            q_pred = torch.stack(qs, dim=1)
            l_pred = torch.stack(ls, dim=1)
            p_pred = pose(q_pred)
            dp2 = (p_pred[..., :3] - ref_h[..., :3]).square().sum(-1)
            dr2 = (p_pred[..., 3:] - ref_h[..., 3:]).square().sum(-1) * (40.514 ** 2)
            du2 = du9.square().mean(-1)
            l_pen = torch.relu(l_pred.abs() - 3.45).square().sum(-1)
            du_bar = torch.relu(du9.abs() - 2.6).square().sum(-1)
            loss = (dp2 + 30.0 * dr2 + 12.0 * du2 + 1000.0 * l_pen + 500.0 * du_bar).mean(1).sum()
            loss.backward()
            opt.step()
            if it == 25:
                opt.param_groups[0]["lr"] = 0.12
            elif it == 40:
                opt.param_groups[0]["lr"] = 0.04

        u9_out = u6.detach() @ self.R0
        return u9_out - torch.cat([last0[:, None, :], u9_out[:, :-1, :]], dim=1)
"""
pol_path.write_text(pol_pref + "# EDIT BELOW\n" + pol_tail)
PY
