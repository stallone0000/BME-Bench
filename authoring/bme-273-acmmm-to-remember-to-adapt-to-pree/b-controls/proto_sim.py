import math
import time
import numpy as np
import torch

# Standalone copy of exact RppgEstimatorTrainer and single_psd_hr from environment/
# (for blind calibration without touching solution/ or tests/)
from functools import lru_cache
import torch.nn.functional as F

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
    unit_per_hz = Fs / N
    k = (bpm_range / 60.0) / unit_per_hz
    phase = k.view(1, -1, 1) * two_pi_n_over_N.view(1, 1, -1)
    return hanning * torch.sin(phase[0]), hanning * torch.cos(phase[0])


def cal_psd_hr(output, Fs=30, return_type="psd"):
    sine, cosine = _basis(output.size(-1), Fs)
    output = output.float()
    complex_absolute = (output @ sine.T) ** 2 + (output @ cosine.T) ** 2
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = complex_absolute / complex_absolute.sum(-1, keepdim=True)
    if return_type == "psd":
        return complex_absolute
    return complex_absolute.argmax(-1).float() + 40


def single_psd_hr(output, Fs=30, return_type="psd"):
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
    if return_type == "psd":
        return ca
    return ca.max(0)[1].type(torch.float) + 40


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


def gen_pulse(rng, bpm_lo=52.0, bpm_hi=135.0, max_drift=8.0, resp_max=0.16):
    t = np.arange(N_FRAMES, dtype=np.float64) / FS
    f0 = rng.uniform(bpm_lo, bpm_hi) / 60.0
    drift_lin = rng.uniform(-max_drift, max_drift) / 60.0 * (t / 10.0 - 0.5)
    drift_sin = rng.uniform(0.0, max_drift * 0.4) / 60.0 * np.sin(
        2 * math.pi * rng.uniform(0.08, 0.25) * t + rng.uniform(0, 2 * math.pi)
    )
    f_t = np.clip(f0 + drift_lin + drift_sin, 40.0 / 60.0, 160.0 / 60.0)
    phi = rng.uniform(0, 2 * math.pi) + 2 * math.pi * np.cumsum(f_t) / FS
    h2 = rng.uniform(0.18, 0.34)
    h3 = rng.uniform(0.05, 0.13)
    psi2 = rng.uniform(-0.8, 0.8)
    psi3 = rng.uniform(-1.0, 1.0)
    w = np.cos(phi) + h2 * np.cos(2 * phi + psi2) + h3 * np.cos(3 * phi + psi3)
    resp = 1.0 + rng.uniform(0.05, resp_max) * np.sin(
        2 * math.pi * rng.uniform(0.14, 0.34) * t + rng.uniform(0, 2 * math.pi)
    )
    p = resp * w
    p -= p.mean()
    p /= sd(p)
    return p


def gen_disturbance_wave(rng, rms, inband_frac=0.35, bursty=False, hr_hint_hz=None):
    t = np.arange(N_FRAMES, dtype=np.float64) / FS
    # Slow component
    w_slow = np.zeros(N_FRAMES)
    for _ in range(2):
        w_slow += rng.uniform(0.3, 1.0) * np.sin(
            2 * math.pi * rng.uniform(0.04, 0.45) * t + rng.uniform(0, 2 * math.pi)
        )
    # In-band oscillation + harmonic
    if hr_hint_hz is not None and rng.random() < 0.7:
        f_ib = np.clip(hr_hint_hz + rng.uniform(-0.22, 0.22), 0.70, 2.85)
    else:
        f_ib = rng.uniform(0.70, 2.85)
    ph = rng.uniform(0, 2 * math.pi) + 2 * math.pi * np.cumsum(
        f_ib + rng.uniform(-0.08, 0.08) * (t / 10.0 - 0.5)
    ) / FS
    w_ib = np.cos(ph) + rng.uniform(0.1, 0.35) * np.cos(2 * ph + rng.uniform(0, 2 * math.pi))
    # Broadband jitter (low-pass filtered white noise)
    raw = rng.normal(0, 1, N_FRAMES)
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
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
        env = np.full(N_FRAMES, 0.08)
        n_bursts = rng.integers(1, 3)
        for _ in range(n_bursts):
            center = rng.uniform(1.0, 9.0)
            width = rng.uniform(0.45, 1.1)
            env += np.exp(-0.5 * ((t - center) / width) ** 2)
        z = z * env
    z -= z.mean()
    s = sd(z)
    if s > 1e-12:
        z = z / s * rms
    return z


def gen_setup(rng, noise_scale=0.62, noise_aniso=2.2, color_wide=False):
    # Pulse signature a: shape (10, 3)
    a = np.zeros((10, 3), dtype=np.float64)
    angles = 2 * math.pi * np.arange(8) / 8.0
    # Smooth cyclic + regional perfusion heterogeneity
    phi_p = rng.uniform(0, 2 * math.pi)
    perf = 1.0 + rng.uniform(0.18, 0.42) * np.cos(angles + phi_p) + rng.normal(0, 0.14, 8)
    perf = np.clip(perf, 0.25, 2.2)
    perf /= perf.mean()

    if color_wide:
        r_ratio = rng.uniform(0.24, 0.60)
        b_ratio = rng.uniform(0.14, 0.44)
        reg_jit = 0.07
    else:
        r_ratio = rng.uniform(0.32, 0.49)
        b_ratio = rng.uniform(0.19, 0.34)
        reg_jit = 0.04

    a[:8, 1] = perf
    a[:8, 0] = perf * np.clip(r_ratio + rng.normal(0, reg_jit, 8), 0.08, 0.90)
    a[:8, 2] = perf * np.clip(b_ratio + rng.normal(0, reg_jit, 8), 0.06, 0.75)
    # Exact green mean 1
    a[:8, 1] /= a[:8, 1].mean()

    # Illumination patterns (2 cols, shape (10, 3) each)
    # L1: shared brightness across skin + references
    u_L1 = np.zeros((10, 3))
    sh1 = 1.0 + rng.uniform(0.12, 0.35) * np.cos(angles + rng.uniform(0, 2 * math.pi)) + rng.normal(0, 0.08, 8)
    sh1 = np.clip(sh1, 0.4, 1.8)
    rgb1 = np.array([rng.uniform(0.82, 1.18), rng.uniform(0.88, 1.12), rng.uniform(0.80, 1.18)])
    u_L1[:8] = sh1[:, None] * rgb1[None, :] + rng.normal(0, 0.05, (8, 3))
    u_L1[8:] = rng.uniform(0.75, 1.35, (2, 1)) * rgb1[None, :] + rng.normal(0, 0.05, (2, 3))

    # L2: chromatic + directional gradient across skin + references
    u_L2 = np.zeros((10, 3))
    sh2 = 0.65 + 0.55 * np.cos(angles + rng.uniform(0, 2 * math.pi)) + rng.normal(0, 0.10, 8)
    rgb2 = np.array([rng.uniform(0.55, 0.95), rng.uniform(-0.25, 0.25), -rng.uniform(0.55, 0.95)])
    if rng.random() < 0.5:
        rgb2 = -rgb2
    u_L2[:8] = sh2[:, None] * rgb2[None, :] + rng.normal(0, 0.08, (8, 3))
    u_L2[8:] = rng.uniform(0.55, 1.25, (2, 1)) * rgb2[None, :] + rng.normal(0, 0.08, (2, 3))

    # Motion patterns (2 cols, signed on skin, weaker on references)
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

    # Normalize each disturbance pattern to RMS ~ 1 across channels (||u||_2 = sqrt(30) ~ 5.48? No, match skin scale ~ 3.5)
    U = np.stack([u_L1.ravel(), u_L2.ravel(), u_M1.ravel(), u_M2.ravel()], axis=1)
    for k in range(4):
        U[:, k] = U[:, k] / np.linalg.norm(U[:, k]) * 3.5

    # Heteroscedastic per-channel noise scales
    log_s = rng.uniform(-math.log(noise_aniso) / 2, math.log(noise_aniso) / 2, (10, 3))
    # Channel-level tint: B often slightly noisier, G cleaner
    ch_mult = np.array([1.05, 0.85, 1.15])[None, :]
    sigma = noise_scale * np.exp(log_s) * ch_mult
    return {
        "a": a.ravel(),
        "U": U,
        "sigma": sigma.ravel(),
    }


def gls_beamformer(a, U, sigma2, reg_u=1e6):
    # Optimal MVDR/LCMV minimizing v^T diag(sigma2) v + reg_u ||U^T v||^2 s.t. a^T v = 1
    # Exact nulling: project in whitened space
    inv_s = 1.0 / np.sqrt(sigma2)
    aw = a * inv_s
    Uw = U * inv_s[:, None]
    Q, _ = np.linalg.qr(Uw)
    aw_perp = aw - Q @ (Q.T @ aw)
    denom = float(np.dot(aw_perp, aw_perp))
    vw = aw_perp / denom
    v = vw * inv_s
    return v


def invert_tta(video, v_target, student_init, teacher_init, iters=3):
    # Fixed-point iteration: find proposal w such that continue_tta(video, w) == v_target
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


def test_genie():
    rng = np.random.default_rng(12345)
    for drift_pair in [0.025, 0.035, 0.045]:
        for noise_scale in [0.55, 0.65, 0.75]:
            gains, lights, motions, noises, specs = [], [], [], [], []
            for s in range(32):
                setup = gen_setup(rng, noise_scale=noise_scale, noise_aniso=2.5)
                a = setup["a"]
                U0 = setup["U"]
                sig = setup["sigma"]
                tr = RefTrainer()
                for step in range(12):
                    # Cal & meas patterns with small perturbations
                    d_step = rng.normal(0, 0.02, U0.shape)
                    U_cal = U0 + d_step * np.linalg.norm(U0, axis=0, keepdims=True) / math.sqrt(30)
                    d_pair = rng.normal(0, drift_pair, U0.shape)
                    U_meas = U_cal + d_pair * np.linalg.norm(U0, axis=0, keepdims=True) / math.sqrt(30)

                    p_cal = gen_pulse(rng)
                    p_meas = gen_pulse(rng)
                    sL_cal = np.column_stack([gen_disturbance_wave(rng, rng.uniform(2.0, 3.8)) for _ in range(2)])
                    sM_cal = np.column_stack([gen_disturbance_wave(rng, rng.uniform(1.5, 3.2)) for _ in range(2)])
                    sL_meas = np.column_stack([gen_disturbance_wave(rng, rng.uniform(2.0, 3.8)) for _ in range(2)])
                    sM_meas = np.column_stack([gen_disturbance_wave(rng, rng.uniform(1.5, 3.2)) for _ in range(2)])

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
                    X_meas = np.outer(p_meas, a) + L_meas + M_meas + E_meas

                    v_opt = gls_beamformer(a, U_cal, sig ** 2)
                    w = invert_tta(X_cal.reshape(300, 10, 3), v_opt, tr.student.numpy().copy(), tr.teacher.numpy().copy())
                    v = tr.continue_tta(X_cal.reshape(300, 10, 3), w).ravel()

                    g = float(np.dot(a, v))
                    y = X_meas @ v
                    sp_y = single_psd_hr(torch.tensor(y, dtype=torch.float32)).numpy()
                    sp_p = single_psd_hr(torch.tensor(p_meas, dtype=torch.float32)).numpy()
                    gains.append(abs(g - 1.0))
                    lights.append(sd(L_meas @ v))
                    motions.append(sd(M_meas @ v))
                    noises.append(sd(E_meas @ v))
                    specs.append(0.5 * float(np.sum(np.abs(sp_y - sp_p))))
            print(
                f"drift={drift_pair:.3f} sig={noise_scale:.2f} | "
                f"Gain={np.mean(gains):.5f} (<=0.015) "
                f"Light={np.mean(lights):.4f} (<=0.093) "
                f"Motion={np.mean(motions):.4f} (<=0.066) "
                f"Noise={np.mean(noises):.4f} (<=0.305) "
                f"Spec={np.mean(specs):.4f} (<=0.0355)"
            )


if __name__ == "__main__":
    test_genie()
