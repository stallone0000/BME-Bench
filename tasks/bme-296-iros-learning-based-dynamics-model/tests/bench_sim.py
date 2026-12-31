"""Independent simulated surgical continuum bench physics for hidden verification."""
import math
import torch
from models.plant import Drive, pose, routing

DT = 0.02
B_REGIMES = 12
PER_REGIME = 24
B_TOTAL = B_REGIMES * PER_REGIME  # 288
MEAS_NOISE_STD = 0.0015

REGIME_NAMES = [
    "R01_nominal_bench",
    "R02_strong_cross_routing",
    "R03_compliant_droop",
    "R04_high_inertia_resonant",
    "R05_high_coulomb_friction",
    "R06_strong_hysteresis_backlash",
    "R07_viscoelastic_creep",
    "R08_nonlinear_cubic_strain",
    "R09_heavy_payload_shifts",
    "R10_capstan_curvature_friction",
    "R11_high_speed_envelope_edge",
    "R12_compound_adversarial",
]


def center_and_clip(u, clip=10.0):
    orig = u.shape
    u = u.view(*orig[:-1], 3, 3)
    u = u - u.mean(dim=-1, keepdim=True)
    u = u.view(orig)
    m = u.abs().max(dim=-1, keepdim=True).values
    s = torch.clamp(clip / (m + 1e-5), max=1.0)
    return u * s


def pose_errors(pose1, pose2):
    """Exact CONTRACT.md Euclidean P (mm) and Frobenius-asin A (degrees)."""
    p1, r1 = pose1[..., :3], pose1[..., 3:]
    p2, r2 = pose2[..., :3], pose2[..., 3:]
    P = torch.linalg.vector_norm(p1 - p2, dim=-1)
    frob = torch.linalg.vector_norm(r1 - r2, dim=-1)
    A = (360.0 / math.pi) * torch.asin(torch.clamp(frob / math.sqrt(8.0), max=1.0))
    return P, A


def build_assemblies(per_regime=PER_REGIME, seed=29601):
    """Generate B = 12 * per_regime randomly ordered assemblies across 12 regimes."""
    B = B_REGIMES * per_regime
    gen = torch.Generator().manual_seed(seed)
    B0 = (2.0 / 3.0) * routing()  # [6, 9]

    def randu(shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=gen, dtype=torch.float64)

    def randn(shape, std=1.0):
        return std * torch.randn(shape, generator=gen, dtype=torch.float64)

    params = {
        "regime": torch.empty(B, dtype=torch.long),
        "G_l": torch.empty(B, 6, 9, dtype=torch.float64),
        "G_v": torch.empty(B, 6, 9, dtype=torch.float64),
        "G_h0": torch.empty(B, 6, 9, dtype=torch.float64),
        "G_h1": torch.empty(B, 6, 9, dtype=torch.float64),
        "G_h2": torch.empty(B, 6, 9, dtype=torch.float64),
        "A_v": torch.empty(B, 6, 6, dtype=torch.float64),
        "K_eff": torch.empty(B, 6, 6, dtype=torch.float64),
        "a_w": torch.empty(B, 6, dtype=torch.float64),
        "s_lw": torch.empty(B, 6, dtype=torch.float64),
        "g_droop": torch.empty(B, 6, dtype=torch.float64),
        "G_wq": torch.empty(B, 6, 6, dtype=torch.float64),
        "k_nl": torch.empty(B, 3, dtype=torch.float64),
        "k_xnl": torch.empty(B, 2, dtype=torch.float64),
        "d_nl": torch.empty(B, 6, dtype=torch.float64),
        "gamma_w": torch.empty(B, 3, dtype=torch.float64),
        "gamma_c": torch.empty(B, 3, dtype=torch.float64),
    }

    idx = 0
    for r in range(B_REGIMES):
        for _ in range(per_regime):
            params["regime"][idx] = r
            twist_max = 0.09
            cross_prox = 0.14
            cross_dist = 0.05
            gain_lo, gain_hi = 0.88, 1.12
            alpha_lo, alpha_hi = 0.26, 0.40
            beta_lo, beta_hi = 0.24, 0.36
            h0_scale = 0.025
            h1_scale = 0.045
            h2_scale = 0.055
            s_lw_scale = 0.065
            droop_scale = 0.18
            wq_scale = 0.035
            knl_scale = 0.022
            kxnl_scale = 0.004
            dnl_scale = 0.0036
            gw_scale = 0.35
            gc_scale = 0.011
            aw_scale = 0.08

            if r == 1:  # R02 strong cross-section routing
                twist_max = 0.20
                cross_prox = 0.30
                cross_dist = 0.11
            elif r == 2:  # R03 compliant / droop
                gain_lo, gain_hi = 1.05, 1.22
                beta_lo, beta_hi = 0.18, 0.27
                s_lw_scale = 0.12
                droop_scale = 0.34
                wq_scale = 0.055
            elif r == 3:  # R04 high inertia & lightly damped
                alpha_lo, alpha_hi = 0.45, 0.56
                beta_lo, beta_hi = 0.17, 0.25
                aw_scale = 0.14
            elif r == 4:  # R05 heavy Coulomb/fast friction
                h0_scale = 0.062
                h1_scale = 0.060
                dnl_scale = 0.0072
            elif r == 5:  # R06 strong hysteresis backlash
                h1_scale = 0.105
                h0_scale = 0.038
            elif r == 6:  # R07 strong viscoelastic creep
                h2_scale = 0.135
                h1_scale = 0.055
            elif r == 7:  # R08 severe nonlinear cubic strain
                knl_scale = 0.048
                kxnl_scale = 0.009
                gain_lo, gain_hi = 0.98, 1.15
            elif r == 8:  # R09 heavy payload sensitivity
                s_lw_scale = 0.15
                droop_scale = 0.40
                wq_scale = 0.075
                gw_scale = 0.70
                aw_scale = 0.16
            elif r == 9:  # R10 capstan curvature friction
                h0_scale = 0.045
                h1_scale = 0.070
                gc_scale = 0.026
                gw_scale = 0.48
            elif r == 10:  # R11 high-speed envelope edge
                gain_lo, gain_hi = 0.96, 1.14
                alpha_lo, alpha_hi = 0.32, 0.44
                beta_lo, beta_hi = 0.26, 0.37
                knl_scale = 0.032
            elif r == 11:  # R12 compound adversarial
                twist_max = 0.11
                cross_prox = 0.16
                cross_dist = 0.06
                alpha_lo, alpha_hi = 0.36, 0.47
                beta_lo, beta_hi = 0.21, 0.30
                h0_scale = 0.042
                h1_scale = 0.068
                h2_scale = 0.085
                s_lw_scale = 0.105
                droop_scale = 0.26
                wq_scale = 0.050
                knl_scale = 0.036
                kxnl_scale = 0.0065
                gw_scale = 0.46
                gc_scale = 0.018

            R_tw = torch.zeros(6, 6, dtype=torch.float64)
            g_sec = randu((3,), gain_lo, gain_hi)
            for s in range(3):
                ang = randu((), -twist_max, twist_max).item()
                ca, sa = math.cos(ang), math.sin(ang)
                R_tw[2*s:2*s+2, 2*s:2*s+2] = g_sec[s] * torch.tensor(
                    [[ca, -sa], [sa, ca]], dtype=torch.float64
                )

            C_rt = torch.eye(6, dtype=torch.float64)
            C_rt[0:2, 2:4] = randn((2, 2), cross_prox * 0.65)
            C_rt[0:2, 4:6] = randn((2, 2), cross_prox * 0.55)
            C_rt[2:4, 4:6] = randn((2, 2), cross_prox * 0.65)
            C_rt[2:4, 0:2] = randn((2, 2), cross_dist * 0.55)
            C_rt[4:6, 0:2] = randn((2, 2), cross_dist * 0.40)
            C_rt[4:6, 2:4] = randn((2, 2), cross_dist * 0.55)

            g_cable = randu((9,), 0.96, 1.04)
            G_l = C_rt @ R_tw @ B0 @ torch.diag(g_cable)

            v_lead = randu((3,), 0.0034, 0.0092).repeat_interleave(2)
            G_v = torch.diag(v_lead) @ G_l

            def make_h_mat(base_scale):
                sc = randu((3,), 0.72 * base_scale, 1.28 * base_scale).repeat_interleave(2)
                mix = torch.eye(6, dtype=torch.float64) + randn((6, 6), 0.06)
                return (torch.diag(sc) @ mix) @ G_l

            G_h0 = make_h_mat(h0_scale)
            G_h1 = make_h_mat(h1_scale)
            G_h2 = make_h_mat(h2_scale)

            alpha_diag = randu((3,), alpha_lo, alpha_hi).repeat_interleave(2)
            beta_diag = randu((3,), beta_lo, beta_hi).repeat_interleave(2)
            A_v = torch.diag(alpha_diag) + randn((6, 6), 0.020)
            K_eff = torch.diag(beta_diag) + randn((6, 6), 0.015)

            I6 = torch.eye(6, dtype=torch.float64)
            for _ in range(5):
                M_lin = torch.cat([
                    torch.cat([I6 + A_v - K_eff, -A_v], dim=1),
                    torch.cat([I6, torch.zeros(6, 6, dtype=torch.float64)], dim=1),
                ], dim=0)
                sr = torch.linalg.eigvals(M_lin).abs().max().item()
                if sr < 0.87:
                    break
                A_v = A_v * 0.90
                K_eff = K_eff * 0.95

            a_w = randu((6,), 0.4 * aw_scale, 1.2 * aw_scale)
            s_lw = randu((6,), 0.5 * s_lw_scale, 1.3 * s_lw_scale)
            sec_grav = torch.tensor([1.0, 1.0, 0.55, 0.55, 0.22, 0.22], dtype=torch.float64)
            g_dir = randn((6,), 1.0)
            g_dir = g_dir / (torch.linalg.vector_norm(g_dir) + 1e-8)
            g_droop = droop_scale * sec_grav * g_dir * randu((6,), 0.7, 1.3)

            G_wq = randn((6, 6), wq_scale * 0.40)
            G_wq = G_wq + torch.diag(randu((6,), -0.15 * wq_scale, 0.55 * wq_scale) * sec_grav)

            k_nl = randu((3,), 0.6 * knl_scale, 1.4 * knl_scale)
            k_xnl = randu((2,), 0.5 * kxnl_scale, 1.4 * kxnl_scale)
            d_nl = randu((6,), 0.5 * dnl_scale, 1.4 * dnl_scale)
            gamma_w = randu((3,), 0.5 * gw_scale, 1.4 * gw_scale)
            gamma_c = randu((3,), 0.5 * gc_scale, 1.4 * gc_scale)

            params["G_l"][idx] = G_l
            params["G_v"][idx] = G_v
            params["G_h0"][idx] = G_h0
            params["G_h1"][idx] = G_h1
            params["G_h2"][idx] = G_h2
            params["A_v"][idx] = A_v
            params["K_eff"][idx] = K_eff
            params["a_w"][idx] = a_w
            params["s_lw"][idx] = s_lw
            params["g_droop"][idx] = g_droop
            params["G_wq"][idx] = G_wq
            params["k_nl"][idx] = k_nl
            params["k_xnl"][idx] = k_xnl
            params["d_nl"][idx] = d_nl
            params["gamma_w"][idx] = gamma_w
            params["gamma_c"][idx] = gamma_c
            idx += 1

    perm = torch.randperm(B, generator=gen)
    params = {k: v[perm].contiguous() for k, v in params.items()}
    return params


def step_plant(params, q_cur, q_prev, lv_next, h_next, load):
    orig = q_cur.shape
    B = orig[0]
    lead = orig[1:-1]
    N = 1
    for d in lead:
        N *= d

    qc = q_cur.reshape(B, N, 6)
    qp = q_prev.reshape(B, N, 6)
    dq_prev = qc - qp
    l_n = lv_next.reshape(B, N, 18)[..., :9]
    v_n = lv_next.reshape(B, N, 18)[..., 9:]
    h_all = h_next.reshape(B, N, 27)
    h0, h1, h2 = h_all[..., :9], h_all[..., 9:18], h_all[..., 18:]
    w = load.reshape(B, N, 1)

    q_l = torch.einsum("bni,bji->bnj", l_n, params["G_l"])
    q_l = q_l * (1.0 - w * params["s_lw"][:, None, :])
    q_v = torch.einsum("bni,bji->bnj", v_n, params["G_v"])

    q0, q1, q2 = qc[..., 0:2], qc[..., 2:4], qc[..., 4:6]
    s0 = (q0 * q0).sum(-1, keepdim=True)
    s1 = (q1 * q1).sum(-1, keepdim=True)
    s2 = (q2 * q2).sum(-1, keepdim=True)
    c0 = s0 / (1.0 + 0.04 * s0)
    c1 = s1 / (1.0 + 0.04 * s1)
    c2 = s2 / (1.0 + 0.04 * s2)
    kap = torch.cat([c0, c0 + 0.4 * c1, c0 + c1 + 0.4 * c2], dim=-1)
    cap_mult = 1.0 + w * params["gamma_w"][:, None, :] + kap * params["gamma_c"][:, None, :]
    cap_mult6 = cap_mult.repeat_interleave(2, dim=-1)

    f_h0 = torch.einsum("bni,bji->bnj", h0, params["G_h0"]) * cap_mult6
    f_h1 = torch.einsum("bni,bji->bnj", h1, params["G_h1"]) * cap_mult6
    f_h2 = torch.einsum("bni,bji->bnj", h2, params["G_h2"]) * (1.0 + 0.25 * w)
    f_grav = w * params["g_droop"][:, None, :] + w * torch.einsum("bni,bji->bnj", qc, params["G_wq"])

    q_drive = q_l + q_v - f_h0 - f_h1 + f_h2 + f_grav

    knl = params["k_nl"][:, None, :]
    kxnl = params["k_xnl"][:, None, :]
    nl0 = -knl[..., 0:1] * (s0 / (36.0 + s0)) * q0
    nl1 = -knl[..., 1:2] * (s1 / (36.0 + s1)) * q1 - kxnl[..., 0:1] * (s0 / (36.0 + s0)) * q1
    nl2 = -knl[..., 2:3] * (s2 / (36.0 + s2)) * q2 - kxnl[..., 1:2] * ((s0 + s1) / (48.0 + s0 + s1)) * q2
    f_nl = torch.cat([nl0, nl1, nl2], dim=-1)

    f_dnl = -params["d_nl"][:, None, :] * torch.tanh(dq_prev / 0.35)

    inert_scale = 1.0 + w * params["a_w"][:, None, :]
    dq_inert = torch.einsum("bni,bji->bnj", dq_prev, params["A_v"]) * inert_scale
    dq_elast = torch.einsum("bni,bji->bnj", q_drive - qc, params["K_eff"])

    dq = dq_inert + dq_elast + f_nl + f_dnl
    q_next = qc + dq
    return q_next.reshape(orig)


def generate_commands_and_loads(B, N, T, gen, mode="calib", regimes=None):
    t = torch.arange(T, dtype=torch.float64) * DT
    R0 = routing()
    u_all = torch.zeros(B, N, T, 9, dtype=torch.float64)
    w_all = torch.zeros(B, N, T, 1, dtype=torch.float64)
    ramp_in = torch.sin(math.pi * 0.5 * torch.clamp(t / 0.28, max=1.0)).square()

    for n in range(N):
        l_q = torch.zeros(B, T, 6, dtype=torch.float64)
        if mode == "calib":
            n_harm = 4
            for _ in range(n_harm):
                freq = 0.20 + (1.25 - 0.20) * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                if n % 3 == 0:
                    freq = freq * 0.65
                elif n % 3 == 1:
                    freq = freq * 1.15
                amp = (0.35 + 0.65 * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)) * (2.6 / n_harm)
                phase = 2.0 * math.pi * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                l_q = l_q + amp * torch.sin(2.0 * math.pi * freq * t[None, :, None] + phase)
            l_q = (l_q - l_q[:, :1, :]) * ramp_in[None, :, None]
        elif mode == "pred":
            n_harm = 4
            for _ in range(n_harm):
                if n >= 8:
                    f0 = 0.22 + 0.35 * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                    f1 = 0.55 + 0.75 * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                    tt = t[None, :, None]
                    phase = 2.0 * math.pi * (f0 * tt + 0.5 * (f1 - f0) * tt * tt / (T * DT))
                    amp = (0.4 + 0.6 * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)) * (2.3 / n_harm)
                    l_q = l_q + amp * torch.sin(phase + 2.0 * math.pi * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64))
                else:
                    freq = 0.22 + (1.15 - 0.22) * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                    amp = (0.35 + 0.65 * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)) * (2.4 / n_harm)
                    phase = 2.0 * math.pi * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                    l_q = l_q + amp * torch.sin(2.0 * math.pi * freq * t[None, :, None] + phase)
            l_q = (l_q - l_q[:, :1, :]) * ramp_in[None, :, None]
        elif mode == "ctrl":
            n_harm = 3
            for _ in range(n_harm):
                f_lo, f_hi = 0.18, 0.62
                freq = f_lo + (f_hi - f_lo) * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                if regimes is not None:
                    freq[regimes == 10] = freq[regimes == 10] * 1.12
                amp = (0.48 + 0.52 * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)) * (2.7 / n_harm)
                if regimes is not None:
                    edge_mask = (regimes == 10) | (regimes == 7) | (regimes == 2)
                    amp[edge_mask] = amp[edge_mask] * 1.10
                phase = 2.0 * math.pi * torch.rand(B, 1, 6, generator=gen, dtype=torch.float64)
                l_q = l_q + amp * torch.sin(2.0 * math.pi * freq * t[None, :, None] + phase)
            l_q = (l_q - l_q[:, :1, :]) * ramp_in[None, :, None]

        l_tend = l_q @ R0
        max_l = l_tend.abs().amax(dim=(1, 2), keepdim=True)
        lim = 3.25 if mode != "ctrl" else 2.92
        scale = torch.clamp(lim / (max_l + 1e-8), max=1.0)
        l_tend = l_tend * scale

        v_tar = torch.zeros_like(l_tend)
        v_tar[:, 1:, :] = (l_tend[:, 1:, :] - l_tend[:, :-1, :]) / DT
        u_raw = torch.zeros_like(l_tend)
        u_raw[:, :-1, :] = (v_tar[:, 1:, :] - 0.59 * v_tar[:, :-1, :]) / 0.41
        u_raw[:, -1, :] = v_tar[:, -1, :]
        if mode == "ctrl":
            for _ in range(3):
                u_pad = torch.cat([torch.zeros(B, 1, 9, dtype=torch.float64), u_raw, u_raw[:, -1:, :]], dim=1)
                u_raw = 0.25 * u_pad[:, :-2, :] + 0.5 * u_pad[:, 1:-1, :] + 0.25 * u_pad[:, 2:, :]
        u_all[:, n] = center_and_clip(u_raw, clip=8.5 if mode == "ctrl" else 9.5)

        if mode == "calib":
            w0 = torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w1 = torch.rand(B, 1, generator=gen, dtype=torch.float64)
            t_mid = 0.25 + 0.5 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            slope = 8.0 + 18.0 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            tau = t[None, :] / (T * DT)
            if n < 3:
                w_seq = w0 + (w1 - w0) * tau
            elif n < 7:
                w_seq = w0 + (w1 - w0) * torch.sigmoid(slope * (tau - t_mid))
            else:
                w2 = torch.rand(B, 1, generator=gen, dtype=torch.float64)
                t1 = 0.25 + 0.2 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
                t2 = 0.60 + 0.2 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
                w_seq = (w0
                         + (w1 - w0) * torch.sigmoid(15.0 * (tau - t1))
                         + (w2 - w1) * torch.sigmoid(15.0 * (tau - t2)))
            w_all[:, n, :, 0] = torch.clamp(w_seq, 0.0, 1.0)
        elif mode == "pred":
            w0 = torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w1 = torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w2 = torch.rand(B, 1, generator=gen, dtype=torch.float64)
            tau = t[None, :] / (T * DT)
            t1 = 0.35 + 0.25 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            t2 = 0.65 + 0.20 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w_seq = (w0
                     + (w1 - w0) * torch.sigmoid(16.0 * (tau - t1))
                     + (w2 - w1) * torch.sigmoid(16.0 * (tau - t2)))
            w_all[:, n, :, 0] = torch.clamp(w_seq, 0.0, 1.0)
        elif mode == "ctrl":
            w0 = 0.05 + 0.35 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w1 = 0.60 + 0.38 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w2 = 0.05 + 0.40 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            w3 = 0.50 + 0.45 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            tau = t[None, :] / (T * DT)
            t1 = 0.20 + 0.12 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            t2 = 0.48 + 0.14 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            t3 = 0.76 + 0.14 * torch.rand(B, 1, generator=gen, dtype=torch.float64)
            sharp = torch.full((B, 1), 16.0, dtype=torch.float64)
            if regimes is not None:
                sharp[(regimes == 8) | (regimes == 11)] = 35.0
            w_seq = (w0
                     + (w1 - w0) * torch.sigmoid(sharp * (tau - t1))
                     + (w2 - w1) * torch.sigmoid(sharp * (tau - t2))
                     + (w3 - w2) * torch.sigmoid(sharp * (tau - t3)))
            w_all[:, n, :, 0] = torch.clamp(w_seq, 0.0, 1.0)

    return u_all, w_all


def simulate_runs(drive, params, commands, loads, noise_std=MEAS_NOISE_STD, gen=None):
    """Simulate B x N x T trajectories from rest under true plant mechanics."""
    B, N, T, _ = commands.shape
    lv = torch.zeros(B, N, 18, dtype=torch.float64)
    h = torch.zeros(B * N, 27, dtype=torch.float64)
    q_cur = torch.zeros(B, N, 6, dtype=torch.float64)
    q_prev = torch.zeros(B, N, 6, dtype=torch.float64)

    q_true_list = [q_cur]
    lv_list = [lv]
    for i in range(T):
        lv_next, h = drive.advance(lv.reshape(-1, 18), commands[:, :, i].reshape(-1, 9), h)
        lv_next = lv_next.view(B, N, 18)
        q_next = step_plant(params, q_cur, q_prev, lv_next, h.view(B, N, 27), loads[:, :, i])
        q_prev = q_cur
        q_cur = q_next
        lv = lv_next
        q_true_list.append(q_cur)
        lv_list.append(lv)

    q_true = torch.stack(q_true_list, dim=2)  # [B, N, T+1, 6]
    lv_all = torch.stack(lv_list, dim=2)      # [B, N, T+1, 18]

    if noise_std > 0.0:
        noise = torch.randn(q_true.shape, generator=gen, dtype=torch.float64) * noise_std
        noise[:, :, 0, :] = 0.0
        q_meas = q_true + noise
    else:
        q_meas = q_true.clone()

    q_prev_meas = torch.cat([torch.zeros(B, N, 1, 6, dtype=torch.float64), q_meas[:, :, :-1, :]], dim=2)
    obs = torch.cat([lv_all, q_meas, q_prev_meas], dim=-1)
    return obs, q_true, lv_all[..., :9]
