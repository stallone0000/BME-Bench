import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from functools import lru_cache
from scipy import linalg

FS = 30.0
N_FRAMES = 300
N_REGIONS = 10
N_CHANNELS = 30

POOLED_CEILINGS = {
    "gain": 0.015,
    "light": 0.093,
    "motion": 0.066,
    "noise": 0.305,
    "spectrum": 0.0355,
}
REGIME_CEILINGS = {
    "gain_adj": 0.073,
    "light": 0.1195,
    "motion": 0.0775,
    "noise": 0.478,
    "spectrum": 0.0515,
}


@lru_cache(maxsize=4)
def _basis(N, Fs):
    two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
    hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)
    bpm_range = torch.arange(40, 180, dtype=torch.float)
    k = (bpm_range / 60.0) / (Fs / N)
    phase = k.view(1, -1, 1) * two_pi_n_over_N.view(1, 1, -1)
    return hanning * torch.sin(phase[0]), hanning * torch.cos(phase[0])


def cal_psd_hr(output, Fs=30, return_type="psd"):
    sine, cosine = _basis(output.size(-1), Fs)
    output = output.float()
    ca = (output @ sine.T) ** 2 + (output @ cosine.T) ** 2
    ca = ca.clamp_min(1e-12)
    ca = ca / ca.sum(-1, keepdim=True)
    return ca if return_type == "psd" else ca.argmax(-1).float() + 40


def single_psd_hr(output, Fs=30, return_type="psd"):
    # Identical to utils.util.single_psd_hr
    output = output.view(1, -1)
    N = output.size()[1]
    two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
    hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)
    bpm_range = torch.arange(40, 180, dtype=torch.float)
    k = (bpm_range / 60.0) / (Fs / N)
    out = (output * hanning).view(1, 1, -1).type(torch.FloatTensor)
    kv = k.view(1, -1, 1)
    tp = two_pi_n_over_N.view(1, 1, -1)
    ca = torch.sum(out * torch.sin(kv * tp), dim=-1) ** 2 + torch.sum(out * torch.cos(kv * tp), dim=-1) ** 2
    ca = ca.clamp_min(1e-12)
    ca = (1.0 / ca.sum().clamp_min(1e-12)) * ca
    ca = ca.view(-1)
    return ca if return_type == "psd" else ca.max(0)[1].type(torch.float) + 40


class RefTrainer:
    def __init__(self):
        self.student = torch.zeros(10, 3)
        self.teacher = self.student.clone()

    def continue_tta(self, video, proposal):
        clip_input = torch.tensor(video, dtype=torch.float32)
        base = torch.tensor(proposal, dtype=torch.float32)
        orig_params = (0.8 * self.student).requires_grad_()
        masks = torch.ones(9, 10, 1)
        for i in range(8):
            masks[i + 1, [i, (i + 1) % 8]] = 0
        augment_inputs = (masks[:, None] * clip_input).flatten(2)

        def predict(residual):
            return augment_inputs @ (base + residual).flatten()

        rppg = predict(orig_params)
        psds = cal_psd_hr(rppg)
        augment_rppgs = predict(self.teacher)[1:]
        augment_psds = cal_psd_hr(augment_rppgs)

        def confidence(views, reference):
            diff = F.normalize(views, dim=1) - F.normalize(reference, dim=0)
            return torch.exp(-torch.norm(diff, dim=1))

        confidence_scores = (
            confidence(augment_rppgs, rppg[0]) + confidence(augment_psds, psds[0])
        ) / 2
        uncertainty = 1 - confidence_scores
        pseudo_label = (confidence_scores.detach().unsqueeze(1) * augment_psds).mean(0)
        fisher_grads, = torch.autograd.grad(uncertainty.mean(), orig_params, retain_graph=True)
        means = fisher_grads.mean(1)
        fim_matrix = torch.outer(means, means)
        fim_matrix.diagonal().copy_(fisher_grads.square().mean(1))
        diag_fim = torch.diag(fim_matrix)
        protected = torch.argsort(diag_fim, stable=True)[:5]
        related = torch.argsort(fim_matrix[protected], descending=True, stable=True)[:, :2]
        frozen = set(protected.tolist() + related.flatten().tolist())

        losses = -(psds.log() * pseudo_label).sum(1)
        future_grads, = torch.autograd.grad(losses[1::2].mean(), orig_params, retain_graph=True)
        current_grads, = torch.autograd.grad(losses[0], orig_params)
        self.student = orig_params.detach().clone()
        for i in range(len(diag_fim)):
            if i in frozen:
                continue
            current_grad = current_grads[i]
            future_grad = future_grads[i]
            if min(torch.norm(current_grad), torch.norm(future_grad)) < 1e-8:
                continue
            cos_value = torch.dot(current_grad, future_grad) / (
                torch.norm(current_grad) * torch.norm(future_grad)
            )
            if cos_value > 0:
                weight = (
                    torch.norm(future_grad) * (cos_value - math.sqrt(2) / 2) / torch.norm(current_grad)
                )
                weight_exp = 1 / (1 + torch.exp(-weight))
                self.student[i] -= 0.009 * weight_exp * current_grad / (1 + torch.norm(current_grad))

        alpha = 0.90
        self.teacher = alpha * self.teacher + (1 - alpha) * self.student
        return (base + self.student).numpy().astype(float)


def sd(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - np.mean(z)
    return float(np.sqrt(np.mean(z * z)))


def gen_pulse(rng, bpm_lo=52.0, bpm_hi=135.0, max_drift=8.0, resp_max=0.16, extreme=False):
    t = np.arange(N_FRAMES, dtype=np.float64) / FS
    if extreme:
        if rng.random() < 0.5:
            f0 = rng.uniform(43.0, 56.0) / 60.0
        else:
            f0 = rng.uniform(130.0, 155.0) / 60.0
    else:
        f0 = rng.uniform(bpm_lo, bpm_hi) / 60.0
    drift_lin = rng.uniform(-max_drift, max_drift) / 60.0 * (t / 10.0 - 0.5)
    drift_sin = rng.uniform(0.0, max_drift * 0.4) / 60.0 * np.sin(
        2 * math.pi * rng.uniform(0.08, 0.25) * t + rng.uniform(0, 2 * math.pi)
    )
    f_t = np.clip(f0 + drift_lin + drift_sin, 40.5 / 60.0, 159.5 / 60.0)
    phi = rng.uniform(0, 2 * math.pi) + 2 * math.pi * np.cumsum(f_t) / FS
    h2 = rng.uniform(0.18, 0.35)
    h3 = rng.uniform(0.05, 0.14)
    psi2 = rng.uniform(-0.8, 0.8)
    psi3 = rng.uniform(-1.0, 1.0)
    w = np.cos(phi) + h2 * np.cos(2 * phi + psi2) + h3 * np.cos(3 * phi + psi3)
    resp = 1.0 + rng.uniform(0.06, resp_max) * np.sin(
        2 * math.pi * rng.uniform(0.14, 0.34) * t + rng.uniform(0, 2 * math.pi)
    )
    p = resp * w
    p -= p.mean()
    p /= sd(p)
    return p, float(np.mean(f_t))


def gen_disturbance_wave(rng, rms, inband_frac=0.35, bursty=False, hr_hint_hz=None):
    t = np.arange(N_FRAMES, dtype=np.float64) / FS
    w_slow = np.zeros(N_FRAMES)
    for _ in range(2):
        w_slow += rng.uniform(0.3, 1.0) * np.sin(
            2 * math.pi * rng.uniform(0.04, 0.45) * t + rng.uniform(0, 2 * math.pi)
        )
    if hr_hint_hz is not None and rng.random() < 0.75:
        f_ib = np.clip(hr_hint_hz + rng.uniform(-0.20, 0.20), 0.72, 2.80)
    else:
        f_ib = rng.uniform(0.72, 2.80)
    ph = rng.uniform(0, 2 * math.pi) + 2 * math.pi * np.cumsum(
        f_ib + rng.uniform(-0.07, 0.07) * (t / 10.0 - 0.5)
    ) / FS
    w_ib = np.cos(ph) + rng.uniform(0.12, 0.35) * np.cos(2 * ph + rng.uniform(0, 2 * math.pi))
    raw = rng.normal(0, 1, N_FRAMES)
    kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12])
    w_bb = np.convolve(raw, kernel, mode="same")
    for arr in (w_slow, w_ib, w_bb):
        arr -= arr.mean()
        s = sd(arr)
        if s > 1e-12:
            arr /= s
    c_ib = math.sqrt(inband_frac)
    c_rest = math.sqrt(max(1.0 - inband_frac, 0.05))
    r_slow = rng.uniform(0.45, 0.80)
    z = c_ib * w_ib + c_rest * (math.sqrt(r_slow) * w_slow + math.sqrt(1 - r_slow) * w_bb)
    if bursty:
        env = np.full(N_FRAMES, 0.07)
        n_bursts = int(rng.integers(1, 3))
        for _ in range(n_bursts):
            center = rng.uniform(1.0, 9.0)
            width = rng.uniform(0.45, 1.05)
            env += np.exp(-0.5 * ((t - center) / width) ** 2)
        z = z * env
    z -= z.mean()
    s = sd(z)
    if s > 1e-12:
        z = z / s * rms
    return z


def gls_beamformer(a, U, sigma2):
    inv_s = 1.0 / np.sqrt(np.maximum(sigma2, 1e-8))
    aw = a * inv_s
    Uw = U * inv_s[:, None]
    Q, _ = np.linalg.qr(Uw)
    aw_perp = aw - Q @ (Q.T @ aw)
    denom = float(np.dot(aw_perp, aw_perp))
    if denom < 1e-10:
        return np.zeros_like(a)
    return (aw_perp / denom) * inv_s


def gen_setup(rng, noise_scale=0.56, noise_aniso=2.4, color_wide=False):
    for _attempt in range(50):
        a = np.zeros((10, 3), dtype=np.float64)
        angles = 2 * math.pi * np.arange(8) / 8.0
        phi_p = rng.uniform(0, 2 * math.pi)
        perf = 1.0 + rng.uniform(0.18, 0.42) * np.cos(angles + phi_p) + rng.normal(0, 0.14, 8)
        perf = np.clip(perf, 0.25, 2.2)
        perf /= perf.mean()

        if color_wide:
            r_ratio = rng.uniform(0.24, 0.58)
            b_ratio = rng.uniform(0.14, 0.42)
            reg_jit = 0.06
        else:
            r_ratio = rng.uniform(0.32, 0.49)
            b_ratio = rng.uniform(0.19, 0.34)
            reg_jit = 0.04

        a[:8, 1] = perf
        a[:8, 0] = perf * np.clip(r_ratio + rng.normal(0, reg_jit, 8), 0.08, 0.85)
        a[:8, 2] = perf * np.clip(b_ratio + rng.normal(0, reg_jit, 8), 0.06, 0.72)
        a[:8, 1] /= a[:8, 1].mean()

        u_L1 = np.zeros((10, 3))
        sh1 = 1.0 + rng.uniform(0.12, 0.35) * np.cos(angles + rng.uniform(0, 2 * math.pi)) + rng.normal(0, 0.08, 8)
        sh1 = np.clip(sh1, 0.4, 1.8)
        rgb1 = np.array([rng.uniform(0.82, 1.18), rng.uniform(0.88, 1.12), rng.uniform(0.80, 1.18)])
        u_L1[:8] = sh1[:, None] * rgb1[None, :] + rng.normal(0, 0.05, (8, 3))
        u_L1[8:] = rng.uniform(0.75, 1.35, (2, 1)) * rgb1[None, :] + rng.normal(0, 0.05, (2, 3))

        u_L2 = np.zeros((10, 3))
        sh2 = 0.65 + 0.55 * np.cos(angles + rng.uniform(0, 2 * math.pi)) + rng.normal(0, 0.10, 8)
        rgb2 = np.array([rng.uniform(0.55, 0.95), rng.uniform(-0.25, 0.25), -rng.uniform(0.55, 0.95)])
        if rng.random() < 0.5:
            rgb2 = -rgb2
        u_L2[:8] = sh2[:, None] * rgb2[None, :] + rng.normal(0, 0.08, (8, 3))
        u_L2[8:] = rng.uniform(0.55, 1.25, (2, 1)) * rgb2[None, :] + rng.normal(0, 0.08, (2, 3))

        u_M1 = np.zeros((10, 3))
        phi_m = rng.uniform(0, 2 * math.pi)
        sm1 = np.cos(angles + phi_m) + rng.normal(0, 0.18, 8)
        rgb_m1 = np.array([rng.uniform(0.7, 1.15), rng.uniform(0.6, 1.05), rng.uniform(0.45, 0.95)])
        u_M1[:8] = sm1[:, None] * rgb_m1[None, :] + rng.normal(0, 0.10, (8, 3))
        u_M1[8:] = rng.normal(0, 0.14, (2, 3))

        u_M2 = np.zeros((10, 3))
        sm2 = np.sin(angles + phi_m) + 0.35 * np.cos(2 * angles + rng.uniform(0, 2 * math.pi)) + rng.normal(0, 0.18, 8)
        rgb_m2 = np.array([rng.uniform(0.55, 1.1), rng.uniform(0.55, 1.1), rng.uniform(0.5, 1.0)])
        u_M2[:8] = sm2[:, None] * rgb_m2[None, :] + rng.normal(0, 0.10, (8, 3))
        u_M2[8:] = rng.normal(0, 0.14, (2, 3))

        U = np.stack([u_L1.ravel(), u_L2.ravel(), u_M1.ravel(), u_M2.ravel()], axis=1)
        for k in range(4):
            U[:, k] = U[:, k] / np.linalg.norm(U[:, k]) * 3.5

        log_s = rng.uniform(-math.log(noise_aniso) / 2, math.log(noise_aniso) / 2, (10, 3))
        ch_mult = np.array([1.05, 0.85, 1.15])[None, :]
        sigma = noise_scale * np.exp(log_s) * ch_mult

        # Ensure well-conditioned setup & feasible head norm
        svals = np.linalg.svd(U, compute_uv=False)
        v_g = gls_beamformer(a.ravel(), U, sigma.ravel() ** 2)
        if svals[-1] / svals[0] > 0.25 and 0.1 < np.linalg.norm(v_g) < 1.45:
            return {"a": a.ravel(), "U": U, "sigma": sigma.ravel()}
    raise RuntimeError("Failed to generate well-conditioned setup")


REGIME_SPECS = [
    {"name": "R01_nominal_persistent", "schedule": [0]*12, "noise_scale": 0.50, "noise_aniso": 2.4, "drift_step": 0.015, "drift_pair": 0.032, "dormant": None, "inband": 0.35, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R02_dormant_light", "schedule": [0]*12, "noise_scale": 0.52, "noise_aniso": 2.4, "drift_step": 0.015, "drift_pair": 0.032, "dormant": "light", "inband": 0.40, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R03_dormant_motion", "schedule": [0]*12, "noise_scale": 0.52, "noise_aniso": 2.4, "drift_step": 0.015, "drift_pair": 0.032, "dormant": "motion", "inband": 0.40, "bursty": True, "color_wide": False, "extreme_hr": False},
    {"name": "R04_abrupt_aba_revisit", "schedule": [0,0,0,0, 1,1,1,1, 0,0,0,0], "noise_scale": 0.52, "noise_aniso": 2.5, "drift_step": 0.015, "drift_pair": 0.032, "dormant": "revisit_both", "inband": 0.40, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R05_multi_abc_revisit", "schedule": [0,0, 1,1, 2,2, 0,0, 1,1, 2,2], "noise_scale": 0.52, "noise_aniso": 2.5, "drift_step": 0.015, "drift_pair": 0.030, "dormant": "revisit_both", "inband": 0.38, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R06_inband_jamming", "schedule": [0]*6 + [1]*6, "noise_scale": 0.52, "noise_aniso": 2.4, "drift_step": 0.015, "drift_pair": 0.030, "dormant": None, "inband": 0.78, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R07_high_hetero_noise", "schedule": [0]*6 + [1]*6, "noise_scale": 0.80, "noise_aniso": 5.0, "drift_step": 0.015, "drift_pair": 0.030, "dormant": None, "inband": 0.35, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R08_bursty_motion", "schedule": [0]*6 + [1]*6, "noise_scale": 0.52, "noise_aniso": 2.6, "drift_step": 0.015, "drift_pair": 0.032, "dormant": None, "inband": 0.45, "bursty": True, "color_wide": False, "extreme_hr": False},
    {"name": "R09_chromatic_wide", "schedule": [0]*4 + [1]*4 + [0]*4, "noise_scale": 0.54, "noise_aniso": 2.6, "drift_step": 0.015, "drift_pair": 0.032, "dormant": "revisit_light", "inband": 0.40, "bursty": False, "color_wide": True, "extreme_hr": False},
    {"name": "R10_drifting_transfer", "schedule": [0]*12, "noise_scale": 0.52, "noise_aniso": 2.4, "drift_step": 0.040, "drift_pair": 0.035, "dormant": None, "inband": 0.35, "bursty": False, "color_wide": False, "extreme_hr": False},
    {"name": "R11_extreme_hr_drift", "schedule": [0]*6 + [1]*6, "noise_scale": 0.52, "noise_aniso": 2.4, "drift_step": 0.015, "drift_pair": 0.032, "dormant": None, "inband": 0.45, "bursty": False, "color_wide": False, "extreme_hr": True},
    {"name": "R12_combined_stress", "schedule": [0,0,0, 1,1,1, 0,0,0, 1,1,1], "noise_scale": 0.62, "noise_aniso": 3.5, "drift_step": 0.025, "drift_pair": 0.034, "dormant": "revisit_both", "inband": 0.60, "bursty": True, "color_wide": True, "extreme_hr": False},
]


def generate_stream(rng, spec):
    n_setups = max(spec["schedule"]) + 1
    setups = [
        gen_setup(rng, noise_scale=spec["noise_scale"], noise_aniso=spec["noise_aniso"], color_wide=spec["color_wide"])
        for _ in range(n_setups)
    ]
    # AR(1) drift state per setup
    drift_state = [np.zeros((30, 4)) for _ in range(n_setups)]
    seen_counts = [0] * n_setups
    pairs = []
    for step, sid in enumerate(spec["schedule"]):
        st = setups[sid]
        a = st["a"]
        U0 = st["U"]
        sig = st["sigma"]
        seen = seen_counts[sid]
        seen_counts[sid] += 1

        # Update small perturbation around U0
        innov = rng.normal(0, spec["drift_step"], U0.shape) * (np.linalg.norm(U0, axis=0, keepdims=True) / math.sqrt(30))
        drift_state[sid] = 0.85 * drift_state[sid] + innov
        U_cal = U0 + drift_state[sid]
        d_pair = rng.normal(0, spec["drift_pair"], U0.shape) * (np.linalg.norm(U0, axis=0, keepdims=True) / math.sqrt(30))
        U_meas = U_cal + d_pair

        # Determine calibration amplitudes (new setup initially exposes all 4 sources)
        amp_L_cal = rng.uniform(2.2, 3.6, 2)
        amp_M_cal = rng.uniform(1.8, 3.0, 2)
        amp_L_meas = rng.uniform(2.2, 3.6, 2)
        amp_M_meas = rng.uniform(1.8, 3.0, 2)

        dorm = spec["dormant"]
        is_revisit = (step > 0 and seen >= 2 and spec["schedule"][step - 1] != sid) or (
            step >= 4 and sid in spec["schedule"][: step - 2] and seen >= 2
        )
        if dorm == "light" and seen >= 2:
            # Make 1 or 2 light sources dormant in cal
            idx = step % 2
            amp_L_cal[idx] = rng.uniform(0.03, 0.08)
            if step % 3 == 0:
                amp_L_cal[1 - idx] = rng.uniform(0.03, 0.08)
        elif dorm == "motion" and seen >= 2:
            idx = step % 2
            amp_M_cal[idx] = rng.uniform(0.03, 0.08)
            if step % 3 == 0:
                amp_M_cal[1 - idx] = rng.uniform(0.03, 0.08)
        elif dorm == "revisit_light" and is_revisit:
            amp_L_cal *= rng.uniform(0.02, 0.07, 2)
        elif dorm == "revisit_both" and is_revisit:
            amp_L_cal[step % 2] = rng.uniform(0.02, 0.07)
            amp_M_cal[(step + 1) % 2] = rng.uniform(0.02, 0.07)
            if step % 2 == 0:
                amp_L_cal[(step + 1) % 2] = rng.uniform(0.03, 0.09)
                amp_M_cal[step % 2] = rng.uniform(0.03, 0.09)

        max_d = 14.0 if spec["extreme_hr"] else 8.0
        resp_m = 0.22 if spec["extreme_hr"] else 0.16
        p_cal, f_cal = gen_pulse(rng, max_drift=max_d, resp_max=resp_m, extreme=spec["extreme_hr"])
        p_meas, f_meas = gen_pulse(rng, max_drift=max_d, resp_max=resp_m, extreme=spec["extreme_hr"])

        hr_hint_c = f_cal if spec["inband"] > 0.55 else None
        hr_hint_m = f_meas if spec["inband"] > 0.55 else None

        sL_cal = np.column_stack([gen_disturbance_wave(rng, amp_L_cal[k], spec["inband"], False, hr_hint_c) for k in range(2)])
        sM_cal = np.column_stack([gen_disturbance_wave(rng, amp_M_cal[k], spec["inband"], spec["bursty"], hr_hint_c) for k in range(2)])
        sL_meas = np.column_stack([gen_disturbance_wave(rng, amp_L_meas[k], spec["inband"], False, hr_hint_m) for k in range(2)])
        sM_meas = np.column_stack([gen_disturbance_wave(rng, amp_M_meas[k], spec["inband"], spec["bursty"], hr_hint_m) for k in range(2)])

        E_cal = rng.normal(0, 1, (N_FRAMES, 30)) * sig[None, :]
        E_cal -= E_cal.mean(0)
        E_meas = rng.normal(0, 1, (N_FRAMES, 30)) * sig[None, :]
        E_meas -= E_meas.mean(0)

        L_cal = sL_cal @ U_cal[:, :2].T
        M_cal = sM_cal @ U_cal[:, 2:].T
        X_cal = np.outer(p_cal, a) + L_cal + M_cal + E_cal
        X_cal -= X_cal.mean(0)

        L_meas = sL_meas @ U_meas[:, :2].T
        M_meas = sM_meas @ U_meas[:, 2:].T
        pairs.append({
            "X_cal": X_cal.reshape(N_FRAMES, 10, 3),
            "p_meas": p_meas,
            "a": a,
            "L_meas": L_meas,
            "M_meas": M_meas,
            "E_meas": E_meas,
            "U_cal": U_cal,
            "sigma": sig,
        })
    return pairs


def invert_tta(video, v_target, student_init, teacher_init, iters=3):
    w = v_target.reshape(10, 3).copy()
    for _ in range(iters):
        tr = RefTrainer()
        tr.student = torch.tensor(student_init, dtype=torch.float32)
        tr.teacher = torch.tensor(teacher_init, dtype=torch.float32)
        v_out = tr.continue_tta(video, w)
        w = w + (v_target.reshape(10, 3) - v_out)
    nrm = np.linalg.norm(w)
    if nrm > 1.999:
        w = w * (1.999 / nrm)
    return w


# ============================================================
# BLIND FIRST-PRINCIPLES SOLVER (and ablation variants!)
# ============================================================
def estimate_noise_and_subspace(X, rank=5, n_iter=6):
    """Heteroscedastic Factor Analysis / iterative whitened SVD on X (300, 30)."""
    T, D = X.shape
    C = (X.T @ X) / T
    # Initialize sigma2 from residual of unweighted top-rank SVD
    evals, evecs = np.linalg.eigh(C)
    idx = np.argsort(evals)[::-1]
    V = evecs[:, idx[:rank]]
    P_perp = np.eye(D) - V @ V.T
    # Unbiased diagonal noise estimate from residual
    diag_p = np.maximum(np.diag(P_perp), 0.15)
    R = P_perp @ C @ P_perp
    sig2 = np.maximum(np.diag(R) / diag_p, 1e-4)

    for _ in range(n_iter):
        inv_s = 1.0 / np.sqrt(sig2)
        Cw = C * np.outer(inv_s, inv_s)
        ev, ec = np.linalg.eigh(Cw)
        idx = np.argsort(ev)[::-1]
        ev = ev[idx]
        ec = ec[:, idx]
        # Signal eigenvalues > 1 (noise floor is 1.0 in whitened space)
        k_eff = min(rank, int(np.sum(ev > 1.15)))
        k_eff = max(k_eff, 1)
        U_w = ec[:, :k_eff]
        lam = np.maximum(ev[:k_eff] - 1.0, 0.0)
        # Factor loadings L_f = diag(sqrt(sig2)) @ U_w @ diag(sqrt(lam))
        Lf = (np.sqrt(sig2)[:, None] * U_w) * np.sqrt(lam)[None, :]
        # Residual diagonal variance
        C_sig = Lf @ Lf.T
        sig2 = np.maximum(np.diag(C) - np.diag(C_sig), 1e-4)

    return sig2, C


def sobi_unmix(Xw, k=5, lags=(1, 2, 3, 5, 8, 12, 18, 25)):
    """Simple SOBI / Jacobi joint diagonalization on top-k whitened components."""
    T, D = Xw.shape
    U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    k = min(k, len(S))
    Z = U[:, :k] * math.sqrt(T)  # (T, k), Z^T Z / T = I
    # Build symmetrized time-lagged covariance matrices
    Ms = []
    for lag in lags:
        if lag < T:
            C_lag = (Z[:-lag].T @ Z[lag:]) / (T - lag)
            Ms.append(0.5 * (C_lag + C_lag.T))
    # Jacobi joint diagonalization (real orthogonal)
    Q = np.eye(k)
    for _sweep in range(25):
        max_off = 0.0
        for p in range(k):
            for q in range(p + 1, k):
                g1 = sum((M[p, p] - M[q, q]) ** 2 - 4 * M[p, q] ** 2 for M in Ms)
                # Standard Cardoso-Souloumiac 2x2 Givens angle
                h1 = np.array([M[p, p] - M[q, q] for M in Ms])
                h2 = np.array([2.0 * M[p, q] for M in Ms])
                G = np.array([[np.dot(h1, h1), np.dot(h1, h2)], [np.dot(h1, h2), np.dot(h2, h2)]])
                # Principal eigenvector of G gives (cos 2t, sin 2t)
                _, vecs = np.linalg.eigh(G)
                v = vecs[:, 1]
                if v[0] < 0:
                    v = -v
                cos2t, sin2t = v[0], v[1]
                c = math.sqrt(max(0.5 * (1.0 + cos2t), 0.0))
                s = sin2t / (2.0 * c) if c > 1e-12 else math.sqrt(0.5)
                if abs(s) > 1e-6:
                    max_off = max(max_off, abs(s))
                    for M in Ms:
                        mp = M[p, :].copy()
                        mq = M[q, :].copy()
                        M[p, :] = c * mp + s * mq
                        M[q, :] = -s * mp + c * mq
                        mp = M[:, p].copy()
                        mq = M[:, q].copy()
                        M[:, p] = c * mp + s * mq
                        M[:, q] = -s * mp + c * mq
                    qp = Q[:, p].copy()
                    qq = Q[:, q].copy()
                    Q[:, p] = c * qp + s * qq
                    Q[:, q] = -s * qp + c * qq
        if max_off < 1e-5:
            break
    # Separated sources S_sep = Z @ Q (unit variance), mixing matrix in whitened space: A_w = Vt[:k].T @ diag(S[:k]/sqrt(T)) @ Q
    S_sep = Z @ Q
    A_w = (Vt[:k].T * (S[:k] / math.sqrt(T))[None, :]) @ Q
    return S_sep, A_w


def score_pulse_candidate(col, wave):
    """Score how well (spatial column col (30,), temporal wave (300,)) matches pulse physics."""
    c3 = col.reshape(10, 3)
    # Orient so mean skin green is positive
    g_mean = np.mean(c3[:8, 1])
    if g_mean < 0:
        c3 = -c3
        wave = -wave
        g_mean = -g_mean
    norm_all = np.linalg.norm(c3) + 1e-12
    # 1. Reference energy fraction (pulse has ZERO reference energy!)
    ref_frac = np.linalg.norm(c3[8:]) / norm_all
    # 2. Skin positivity fraction
    skin = c3[:8]
    neg_frac = np.linalg.norm(np.minimum(skin, 0.0)) / (np.linalg.norm(skin) + 1e-12)
    # 3. Skin color ratio match to ~(0.4, 1.0, 0.26)
    mean_rgb = np.mean(skin, axis=0)
    prior = np.array([0.40, 1.0, 0.26])
    prior /= np.linalg.norm(prior)
    rgb_cos = float(np.dot(mean_rgb, prior) / (np.linalg.norm(mean_rgb) + 1e-12))
    # Per-patch color consistency (green dominant)
    g_dom = float(np.mean((skin[:, 1] > skin[:, 0]) & (skin[:, 1] > skin[:, 2])))
    # 4. Temporal HR-band concentration
    fft = np.abs(np.fft.rfft(wave * np.hanning(len(wave)))) ** 2
    freqs = np.fft.rfftfreq(len(wave), d=1.0 / FS)
    tot = np.sum(fft) + 1e-12
    in_hr = np.sum(fft[(freqs >= 0.65) & (freqs <= 3.0)]) / tot
    slow = np.sum(fft[freqs < 0.55]) / tot
    # Peakiness in HR band
    hr_bins = fft[(freqs >= 0.65) & (freqs <= 2.75)]
    peak_ratio = (np.max(hr_bins) / (np.mean(hr_bins) + 1e-12)) if len(hr_bins) else 0.0
    score = (
        -4.5 * ref_frac
        - 3.5 * neg_frac
        + 2.5 * rgb_cos
        + 1.0 * g_dom
        + 1.5 * in_hr
        - 1.2 * slow
        + 0.08 * min(peak_ratio, 25.0)
    )
    return score, c3.ravel(), wave


def extract_clip_model(X, unweighted=False):
    T, D = X.shape
    if unweighted:
        sig2 = np.ones(D) * 0.3
        C = (X.T @ X) / T
    else:
        sig2, C = estimate_noise_and_subspace(X, rank=5, n_iter=6)
    inv_s = 1.0 / np.sqrt(sig2)
    Xw = X * inv_s[None, :]
    Cw = (Xw.T @ Xw) / T
    ev, ec = np.linalg.eigh(Cw)
    idx = np.argsort(ev)[::-1]
    ev = ev[idx]
    # How many active components above noise floor?
    k_act = int(np.sum(ev > 1.35))
    k_act = max(2, min(5, k_act))
    S_sep, A_w = sobi_unmix(Xw, k=k_act)
    A_orig = A_w * np.sqrt(sig2)[:, None]

    best_i = 0
    best_sc = -1e9
    best_a = None
    for i in range(k_act):
        sc, a_cand, _ = score_pulse_candidate(A_orig[:, i], S_sep[:, i])
        if sc > best_sc:
            best_sc = sc
            best_i = i
            best_a = a_cand

    # Clean up a_hat: zero references, nonneg skin, normalize mean green = 1
    a_hat = best_a.reshape(10, 3).copy()
    a_hat[8:, :] = 0.0
    a_hat = np.maximum(a_hat, 0.0)
    gm = np.mean(a_hat[:8, 1])
    if gm > 1e-6:
        a_hat /= gm
    else:
        a_hat[:8, 1] = 1.0
        a_hat[:8, 0] = 0.4
        a_hat[:8, 2] = 0.26
    a_hat = a_hat.ravel()

    # Interference covariance estimate in original space from remaining components
    other_idx = [i for i in range(k_act) if i != best_i]
    U_act = A_orig[:, other_idx] if other_idx else np.zeros((30, 0))
    # Also compute exact residual covariance after subtracting pulse estimate p_hat * a_hat^T
    # Actually: from C_int = sum_{j != best_i} A_orig[:, j] A_orig[:, j]^T (signal excess)
    # Better: subtract noise from C, subtract pulse component
    C_int = U_act @ U_act.T
    return {
        "a": a_hat,
        "sig2": sig2,
        "U_act": U_act,
        "C_int": C_int,
        "k_int": len(other_idx),
        "C": C,
    }


def solve_beamformer_cov(a, C_int, sig2, int_boost=20.0):
    """MVDR/LCMV beamformer minimizing v^T (diag(sig2) + int_boost * C_int) v s.t. a^T v = 1."""
    R = np.diag(sig2) + int_boost * C_int
    # Add tiny ridge for numerical stability
    R = R + 1e-6 * np.eye(30)
    Ra = np.linalg.solve(R, a)
    denom = float(np.dot(a, Ra))
    if denom <= 1e-10:
        v = np.zeros(30)
        v[1:24:3] = 1.0 / 8.0
        return v
    return Ra / denom


class BlindSolver:
    def __init__(self, mode="full"):
        self.mode = mode  # full, ewma, no_preempt, stateless, unweighted, static

    def run_step(self, video, student, teacher, memory):
        if self.mode == "static":
            w = np.zeros((10, 3))
            w[:8, 1] = 1.0 / 8.0
            return w
        X = video.reshape(N_FRAMES, 30)
        est = extract_clip_model(X, unweighted=(self.mode == "unweighted"))

        if self.mode == "stateless":
            v_target = solve_beamformer_cov(est["a"], est["C_int"], est["sig2"], int_boost=30.0)
            return invert_tta(video, v_target, student, teacher, iters=2)

        if self.mode == "ewma":
            # Single-slot EWMA with change detection
            cur = memory.get("cur")
            if cur is None:
                cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "C_int": est["C_int"].copy(), "n": 1}
                memory["cur"] = cur
            else:
                d_sig = np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(cur["sig2"] + 1e-6)))
                d_a = np.linalg.norm(est["a"] - cur["a"]) / (np.linalg.norm(cur["a"]) + 1e-8)
                if d_sig > 0.35 or d_a > 0.28:
                    # Reset EWMA on abrupt switch
                    cur = {"a": est["a"].copy(), "sig2": est["sig2"].copy(), "C_int": est["C_int"].copy(), "n": 1}
                    memory["cur"] = cur
                else:
                    cur["n"] += 1
                    lr = 0.25
                    cur["a"] = (1 - lr) * cur["a"] + lr * est["a"]
                    cur["a"][:24] = np.maximum(cur["a"][:24], 0.0)
                    cur["a"][24:] = 0.0
                    cur["a"] /= np.mean(cur["a"][1:24:3])
                    cur["sig2"] = (1 - lr) * cur["sig2"] + lr * est["sig2"]
                    cur["C_int"] = 0.65 * cur["C_int"] + 0.35 * est["C_int"]
            # Combine current + ewma C_int
            C_use = 0.5 * cur["C_int"] + 0.5 * est["C_int"]
            v_target = solve_beamformer_cov(cur["a"], C_use, cur["sig2"], int_boost=30.0)
            return invert_tta(video, v_target, student, teacher, iters=2)

        # Multi-setup memory bank ("full", "no_preempt", "unweighted")
        bank = memory.setdefault("bank", [])
        best_idx = -1
        best_dist = 1e9
        for idx, proto in enumerate(bank):
            d_sig = np.mean(np.abs(np.log(est["sig2"] + 1e-6) - np.log(proto["sig2"] + 1e-6)))
            d_a = np.linalg.norm(est["a"] - proto["a"]) / (np.linalg.norm(proto["a"]) + 1e-8)
            dist = d_sig + 1.2 * d_a
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        thresh = 0.45 if self.mode != "unweighted" else 0.32
        if best_idx >= 0 and best_dist < thresh:
            proto = bank[best_idx]
            proto["n"] += 1
            w_new = 1.0 / proto["n"]
            # Pool a and sig2 across all visits to this setup
            proto["a"] = (1.0 - w_new) * proto["a"] + w_new * est["a"]
            proto["a"][24:] = 0.0
            proto["a"] = np.maximum(proto["a"], 0.0)
            proto["a"] /= np.mean(proto["a"][1:24:3])
            proto["sig2"] = (1.0 - w_new) * proto["sig2"] + w_new * est["sig2"]

            # Update disturbance memory: adapt active directions, preserve dormant directions!
            # Keep top-4 interference covariance by blending memory (protects dormant) + current (tracks drift)
            # Project current active subspace and keep orthogonal complement from proto["U_mem"]
            C_blend = 0.55 * proto["C_int"] + 0.45 * est["C_int"]
            # Update proto C_int only strongly when clip has full rank (4) interference, gently otherwise
            if est["k_int"] >= 4:
                proto["C_int"] = 0.55 * proto["C_int"] + 0.45 * est["C_int"]
            else:
                # Preserve dormant directions from proto["C_int"]!
                proto["C_int"] = 0.80 * proto["C_int"] + 0.20 * est["C_int"]
            a_use, sig2_use, C_use = proto["a"], proto["sig2"], C_blend + 0.45 * est["C_int"]
        else:
            proto = {
                "a": est["a"].copy(),
                "sig2": est["sig2"].copy(),
                "C_int": est["C_int"].copy(),
                "n": 1,
            }
            bank.append(proto)
            a_use, sig2_use, C_use = proto["a"], proto["sig2"], proto["C_int"]

        v_target = solve_beamformer_cov(a_use, C_use, sig2_use, int_boost=35.0)
        if self.mode == "no_preempt":
            w = v_target.reshape(10, 3)
            nrm = np.linalg.norm(w)
            return w * (1.999 / nrm) if nrm > 1.999 else w
        return invert_tta(video, v_target, student, teacher, iters=2)


def evaluate_all(n_streams=6):
    torch.set_num_threads(1)
    t0 = time.time()
    # Pre-generate dataset
    dataset = []
    for r_idx, spec in enumerate(REGIME_SPECS):
        rng = np.random.default_rng(202600 + r_idx * 997)
        streams = [generate_stream(rng, spec) for _ in range(n_streams)]
        dataset.append(streams)
    print(f"Generated {len(REGIME_SPECS)} regimes x {n_streams} streams in {time.time()-t0:.2f}s")

    modes = ["genie", "full", "ewma", "no_preempt", "stateless", "unweighted", "static"]
    for mode in modes:
        ts = time.time()
        solver = BlindSolver(mode=mode) if mode != "genie" else None
        reg_means = []
        guard_fails = 0
        for r_idx, streams in enumerate(dataset):
            gains, lights, motions, noises, specs = [], [], [], [], []
            for pairs in streams:
                tr = RefTrainer()
                memory = {}
                for pr in pairs:
                    X_cal = pr["X_cal"]
                    st_c = tr.student.numpy().copy().astype(np.float64)
                    te_c = tr.teacher.numpy().copy().astype(np.float64)
                    if mode == "genie":
                        v_opt = gls_beamformer(pr["a"], pr["U_cal"], pr["sigma"] ** 2)
                        w = invert_tta(X_cal, v_opt, st_c, te_c, iters=2)
                    else:
                        w = solver.run_step(X_cal.copy(), st_c, te_c, memory)
                    v = tr.continue_tta(X_cal, w).ravel()
                    g = float(np.dot(pr["a"], v))
                    if not (0.2 <= g <= 1.8):
                        guard_fails += 1
                    y = pr["p_meas"] * g + pr["L_meas"] @ v + pr["M_meas"] @ v + pr["E_meas"] @ v
                    sp_y = single_psd_hr(torch.tensor(y, dtype=torch.float32)).numpy()
                    sp_p = single_psd_hr(torch.tensor(pr["p_meas"], dtype=torch.float32)).numpy()
                    gains.append(abs(g - 1.0))
                    lights.append(sd(pr["L_meas"] @ v))
                    motions.append(sd(pr["M_meas"] @ v))
                    noises.append(sd(pr["E_meas"] @ v))
                    specs.append(0.5 * float(np.sum(np.abs(sp_y - sp_p))))
            mg, ml, mm, mn, ms = np.mean(gains), np.mean(lights), np.mean(motions), np.mean(noises), np.mean(specs)
            reg_means.append((mg, mg + 2.0 * mn / math.sqrt(300.0), ml, mm, mn, ms))
        arr = np.array(reg_means)
        pooled = arr.mean(axis=0)  # [gain, gain_adj, light, motion, noise, spec]
        worst = arr.max(axis=0)
        # Count regime failures
        rf_g = int(np.sum(arr[:, 1] > REGIME_CEILINGS["gain_adj"]))
        rf_l = int(np.sum(arr[:, 2] > REGIME_CEILINGS["light"]))
        rf_m = int(np.sum(arr[:, 3] > REGIME_CEILINGS["motion"]))
        rf_n = int(np.sum(arr[:, 4] > REGIME_CEILINGS["noise"]))
        rf_s = int(np.sum(arr[:, 5] > REGIME_CEILINGS["spectrum"]))
        pf = (
            int(pooled[0] > POOLED_CEILINGS["gain"])
            + int(pooled[2] > POOLED_CEILINGS["light"])
            + int(pooled[3] > POOLED_CEILINGS["motion"])
            + int(pooled[4] > POOLED_CEILINGS["noise"])
            + int(pooled[5] > POOLED_CEILINGS["spectrum"])
        )
        print(
            f"[{mode:10s}] {time.time()-ts:5.1f}s | "
            f"Pool G={pooled[0]:.4f}(.015) L={pooled[2]:.4f}(.093) M={pooled[3]:.4f}(.066) N={pooled[4]:.4f}(.305) S={pooled[5]:.4f}(.0355) | "
            f"MaxReg Ga={worst[1]:.4f}(.073) L={worst[2]:.4f}(.1195) M={worst[3]:.4f}(.0775) N={worst[4]:.4f}(.478) S={worst[5]:.4f}(.0515) | "
            f"Fail P={pf} R=({rf_g},{rf_l},{rf_m},{rf_n},{rf_s}) Guard={guard_fails}"
        )


if __name__ == "__main__":
    evaluate_all(n_streams=6)
