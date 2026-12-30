import re
import numpy as np
import torch
import torch.nn.functional as F

LEAD_IDX = {
    "I": 0, "II": 1, "III": 2,
    "aVR": 3, "aVL": 4, "aVF": 5,
    "V1": 6, "V2": 7, "V3": 8, "V4": 9, "V5": 10, "V6": 11,
}

FRONTAL_IDENTITIES = [
    ("I", "II", "III", 1.0, -1.0),
    ("II", "I", "III", 1.0, 1.0),
    ("III", "II", "I", 1.0, -1.0),
    ("aVR", "I", "II", -0.5, -0.5),
    ("aVL", "I", "III", 0.5, -0.5),
    ("aVF", "II", "III", 0.5, 0.5),
]


def simplify_label(label: str) -> str:
    label = (label or "").lower()
    label = re.sub(r"[^\w\s]", "", label)
    label = re.sub(r"\s+", " ", label).strip()
    core = [
        "sinus rhythm",
        "sinus bradycardia",
        "sinus tachycardia",
        "first degree av block",
        "anteroseptal stemi",
        "inferior stemi",
        "left bundle branch block",
        "right bundle branch block",
        "prolonged qt",
        "hyperkalemia",
        "myocardial ischemia",
        "left ventricular hypertrophy",
        "atrial fibrillation",
    ]
    for c in core:
        if c in label:
            return c
    return "other"


def extract_first_cycle(ecg_pred: torch.Tensor, sampling_rate: float = 204.8, cycle_len: int = 165) -> torch.Tensor:
    """Extract a centered single cycle (B, 12, cycle_len) from full ECG (B, 12, L)."""
    B, n_lead, L = ecg_pred.shape
    pre = 62
    post = cycle_len - pre
    mid = L // 2
    return ecg_pred[:, :, mid - pre : mid + post]


def euler_ode_loss(
    beat_12_lc: torch.Tensor,
    omega_rad_s: float,
    eta_params: dict,
    fs: float = 204.8,
    z0: torch.Tensor = None,
) -> torch.Tensor:
    """State-dependent ODE Euler dynamical residual on a single cycle (12, Lc) or (B, 12, Lc).

    Starter defect: not implemented (raises NotImplementedError).
    Must evaluate f_z(x_l, y_l, h_l, t_l; eta) directly on the predicted state h_l per CONTRACT.md.
    """
    raise NotImplementedError("Implement state-dependent Euler ODE residual loss.")


def interlead_constraint_loss(
    gen_ecg_one: torch.Tensor,
    sim_ecg_one: torch.Tensor = None,
    omega_rad_s: float = None,
    eta_params: dict = None,
    cycle_len: int = 165,
    use_delta_t: bool = True,
    sampling_rate: float = 204.8,
    lead_idx: dict = LEAD_IDX,
) -> torch.Tensor:
    """Frontal-plane Einthoven & Goldberger inter-lead derivative consistency loss.

    NOTE (upstream defect): starter only computes static finite differences against sim_ecg_one
    when provided, ignoring state-dependent ODE parent derivatives f_z(x_l, y_l, h_l, t_l; eta)
    and frontal-plane self-consistency. Upgrade per CONTRACT.md.
    """
    if not torch.is_tensor(gen_ecg_one):
        gen_ecg_one = torch.as_tensor(gen_ecg_one, dtype=torch.float32)
    if sim_ecg_one is None:
        raise NotImplementedError("State-dependent ODE inter-lead constraint not implemented yet.")
    if not torch.is_tensor(sim_ecg_one):
        sim_ecg_one = torch.as_tensor(sim_ecg_one, dtype=gen_ecg_one.dtype, device=gen_ecg_one.device)
    else:
        sim_ecg_one = sim_ecg_one.to(device=gen_ecg_one.device, dtype=gen_ecg_one.dtype)

    dg = gen_ecg_one[..., 1:] - gen_ecg_one[..., :-1]
    ds = sim_ecg_one[..., 1:] - sim_ecg_one[..., :-1]
    if use_delta_t:
        dt = 1.0 / float(sampling_rate)
        dg = dg / dt
        ds = ds / dt

    I, II, III = lead_idx["I"], lead_idx["II"], lead_idx["III"]
    aVR, aVL, aVF = lead_idx["aVR"], lead_idx["aVL"], lead_idx["aVF"]

    r1 = dg[..., I, :] - (ds[..., II, :] - ds[..., III, :])
    r2 = dg[..., II, :] - (ds[..., I, :] + ds[..., III, :])
    r3 = dg[..., III, :] - (ds[..., II, :] - ds[..., I, :])
    r4 = dg[..., aVR, :] - (-(ds[..., I, :] + ds[..., II, :]) * 0.5)
    r5 = dg[..., aVL, :] - ((ds[..., I, :] - ds[..., III, :]) * 0.5)
    r6 = dg[..., aVF, :] - ((ds[..., II, :] + ds[..., III, :]) * 0.5)
    res = torch.stack([r1, r2, r3, r4, r5, r6], dim=-2)
    return (res ** 2).mean()


def multi_beat_spectral_loss(
    ecg_full: torch.Tensor,
    beat_pred: torch.Tensor,
    fs: float = 204.8,
    f_max: float = 40.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """One-sided log-magnitude rFFT spectral consistency between single-cycle beat and all beats in 10s ECG.

    To be implemented per CONTRACT.md.
    """
    raise NotImplementedError("Implement multi-beat log-magnitude spectral consistency loss.")


def get_simulator_loss(
    scheduler,
    beat_decoder,
    xt: torch.Tensor,
    noise_estim: torch.Tensor,
    t: torch.Tensor,
    omega_rad_s: float,
    eta_params: dict,
    z_std: float = 1.0,
    fs: float = 204.8,
):
    """Compute (euler_loss, interlead_loss) on Tweedie clean latent estimate decoded via beat_decoder.

    Starter defect: not wired to state-dependent ODE RHS. Upgrade per CONTRACT.md.
    """
    device = xt.device
    alphas_cumprod = scheduler.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    z0_pred = ((xt - (1.0 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()).float() * float(z_std)
    beat_pred = beat_decoder(z0_pred).permute(0, 2, 1)  # (B, 12, Lc)
    l_euler = euler_ode_loss(beat_pred, omega_rad_s=omega_rad_s, eta_params=eta_params, fs=fs)
    l_inter = interlead_constraint_loss(beat_pred, omega_rad_s=omega_rad_s, eta_params=eta_params, sampling_rate=fs)
    return l_euler, l_inter
