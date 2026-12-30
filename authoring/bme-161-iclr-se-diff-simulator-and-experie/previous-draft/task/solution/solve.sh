#!/usr/bin/env bash
set -euo pipefail

cd /workspace

# ------------------------------------------------------------------------------
# 1. Fix CrossAttention canonical key ordering & gender/sex alias in unet/conditional_unet.py
# ------------------------------------------------------------------------------
python3 - <<'PYEOF'
from pathlib import Path

p = Path("/workspace/unet/conditional_unet.py")
src = p.read_text(encoding="utf-8")
old = """        # NOTE (upstream behavior): iterates condition_dict.items() directly without canonical key ordering
        # or alias normalization ("gender" vs "sex"), which breaks conditioning when dict keys are reordered.
        combined_embeds = text_embed if text_embed.shape else []
        for _, value in condition_dict.items():
            combined_embeds = torch.cat([combined_embeds, value], dim=-1)"""

new = """        # Canonical condition ordering ("sex" | "gender", "age", "heart rate") matching pretrained weights.
        sex_val = condition_dict.get("sex", condition_dict.get("gender"))
        age_val = condition_dict.get("age")
        hr_val = condition_dict.get("heart rate", condition_dict.get("hr"))
        if sex_val is None or age_val is None or hr_val is None:
            raise KeyError("condition_dict must provide ('sex'|'gender'), 'age', and ('heart rate'|'hr').")
        combined_embeds = torch.cat([text_embed, sex_val, age_val, hr_val], dim=-1)"""

assert old in src, "Expected target snippet in unet/conditional_unet.py not found"
p.write_text(src.replace(old, new, 1), encoding="utf-8")
print("Patched unet/conditional_unet.py cleanly.")
PYEOF

# ------------------------------------------------------------------------------
# 2. Implement utils/experience_rag.py (Tri-view EHR Jaccard + strict patient split)
# ------------------------------------------------------------------------------
cat <<'PYEOF' > /workspace/utils/experience_rag.py
"""Tri-view EHR clinical experience retrieval with strict patient-level exclusion."""
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from utils.text_embeddings import (
    encode_clinical_text,
    is_vague_clinical_text,
    normalize_text,
)


def _jaccard(a: set, b: set) -> float:
    union = a | b
    if not union:
        return 0.0
    return float(len(a & b) / len(union))


def retrieve_similar_admissions(
    query_admission: Dict,
    cohort: List[Dict],
    top_k: int = 3,
    weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> List[Dict]:
    """Retrieve top-k clinically similar admissions via weighted tri-view Jaccard similarity,
    strictly excluding any admission sharing subject_id with the query.
    Deterministic tie-breaking: descending similarity tau, then ascending admission_id.
    """
    q_sid = int(query_admission["subject_id"])
    qd = set(query_admission.get("diag_codes", []) or [])
    qm = set(query_admission.get("med_codes", []) or [])
    qp = set(query_admission.get("proc_codes", []) or [])
    w1, w2, w3 = float(weights[0]), float(weights[1]), float(weights[2])

    scored = []
    for rec in cohort:
        if int(rec["subject_id"]) == q_sid:
            continue
        tau = (
            w1 * _jaccard(qd, set(rec.get("diag_codes", []) or []))
            + w2 * _jaccard(qm, set(rec.get("med_codes", []) or []))
            + w3 * _jaccard(qp, set(rec.get("proc_codes", []) or []))
        )
        scored.append((-tau, int(rec["admission_id"]), tau, rec))

    scored.sort(key=lambda item: (item[0], item[1]))
    results = []
    for _, _, tau, rec in scored[: int(top_k)]:
        out = dict(rec)
        out["similarity"] = float(tau)
        results.append(out)
    return results


def _match_explicit_class(raw_text: str, text_encoder_bundle: Dict):
    """Return matching canonical class if raw_text explicitly identifies a class; else None."""
    if is_vague_clinical_text(raw_text):
        return None
    norm = normalize_text(raw_text)
    descriptors = text_encoder_bundle["descriptors"]
    best_cls = None
    best_score = 0.0
    for cls, phrases in descriptors.items():
        sc = 0.0
        if cls.replace("_", " ") in norm:
            sc += 4.0
        for ph in phrases:
            if ph in norm:
                sc += 2.5
        if sc > best_score:
            best_score = sc
            best_cls = cls
    return best_cls if best_score >= 2.0 else None


def infer_clinical_context(
    query_case: Dict,
    cohort: List[Dict],
    text_encoder_bundle: Dict,
) -> Dict:
    """Retrieve EHR experience (excluding same subject_id) and infer canonical class & fused embedding."""
    pat = query_case["patient"]
    ret_cfg = query_case.get("retrieval", {})
    top_k = int(ret_cfg.get("top_k", 3))
    weights = ret_cfg.get("weights", [1.0, 1.0, 1.0])

    retrieved = retrieve_similar_admissions(pat, cohort, top_k=top_k, weights=weights)
    retrieved_ids = [int(r["admission_id"]) for r in retrieved]

    # Weighted vote over retrieved admissions' clinical classes
    class_votes = defaultdict(float)
    for r in retrieved:
        w = max(float(r.get("similarity", 0.0)), 1e-4)
        class_votes[r["class_label"]] += w

    raw_text = pat.get("raw_text", "")
    explicit_cls = _match_explicit_class(raw_text, text_encoder_bundle)

    if explicit_cls is not None:
        inferred_class = explicit_cls
    elif class_votes:
        inferred_class = sorted(class_votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    else:
        inferred_class = "sinus_rhythm"

    protos = text_encoder_bundle["prototypes"]
    # Fuse canonical class prototype with retrieved diagnosis text embeddings
    vec = np.asarray(protos[inferred_class], dtype=np.float64) * 2.5
    if not is_vague_clinical_text(raw_text):
        vec += 1.0 * encode_clinical_text(raw_text, text_encoder_bundle).astype(np.float64)
    for r in retrieved:
        if r["class_label"] == inferred_class:
            w = max(float(r.get("similarity", 0.0)), 0.1)
            vec += 0.35 * w * encode_clinical_text(r.get("diagnosis_text", ""), text_encoder_bundle).astype(np.float64)
    vec /= max(np.linalg.norm(vec), 1e-12)

    return {
        "retrieved_admissions": retrieved,
        "retrieved_admission_ids": retrieved_ids,
        "inferred_class": inferred_class,
        "fused_embedding": vec.astype(np.float32),
    }
PYEOF

# ------------------------------------------------------------------------------
# 3. Upgrade utils/text_embeddings.py to wire fuse_experience_embedding
# ------------------------------------------------------------------------------
python3 - <<'PYEOF'
from pathlib import Path

p = Path("/workspace/utils/text_embeddings.py")
src = p.read_text(encoding="utf-8")
old = """def fuse_experience_embedding(
    raw_text: str,
    retrieved_admissions: list,
    encoder_bundle: dict = None,
) -> tuple:
    \"\"\"Fuse query raw_text with retrieved EHR experience admissions.

    Starter placeholder: ignores retrieved admissions and encodes raw_text only.
    Returns (inferred_class: str, fused_embedding: np.ndarray[64]).
    \"\"\"
    if encoder_bundle is None:
        encoder_bundle = load_text_encoder()
    emb = encode_clinical_text(raw_text, encoder_bundle)
    return "sinus_rhythm", emb"""

new = """def fuse_experience_embedding(
    raw_text: str,
    retrieved_admissions: list,
    encoder_bundle: dict = None,
) -> tuple:
    \"\"\"Fuse query raw_text with retrieved EHR experience admissions.\"\"\"
    if encoder_bundle is None:
        encoder_bundle = load_text_encoder()
    protos = encoder_bundle["prototypes"]
    descriptors = encoder_bundle["descriptors"]
    norm = normalize_text(raw_text)
    explicit_cls = None
    if not is_vague_clinical_text(raw_text):
        best_sc = 0.0
        for cls, phrases in descriptors.items():
            sc = (4.0 if cls.replace("_", " ") in norm else 0.0) + sum(2.5 for ph in phrases if ph in norm)
            if sc > best_sc:
                best_sc = sc
                explicit_cls = cls if sc >= 2.0 else explicit_cls

    if explicit_cls is not None:
        cls_out = explicit_cls
    elif retrieved_admissions:
        votes = {}
        for r in retrieved_admissions:
            c = r["class_label"]
            votes[c] = votes.get(c, 0.0) + max(float(r.get("similarity", 1.0)), 1e-4)
        cls_out = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    else:
        cls_out = "sinus_rhythm"

    vec = np.asarray(protos[cls_out], dtype=np.float64) * 2.5
    if not is_vague_clinical_text(raw_text):
        vec += encode_clinical_text(raw_text, encoder_bundle).astype(np.float64)
    for r in (retrieved_admissions or []):
        if r.get("class_label") == cls_out:
            vec += 0.35 * encode_clinical_text(r.get("diagnosis_text", ""), encoder_bundle).astype(np.float64)
    vec /= max(np.linalg.norm(vec), 1e-12)
    return cls_out, vec.astype(np.float32)"""

assert old in src, "Expected target snippet in utils/text_embeddings.py not found"
p.write_text(src.replace(old, new, 1), encoding="utf-8")
print("Updated utils/text_embeddings.py cleanly.")
PYEOF

# ------------------------------------------------------------------------------
# 4. Implement utils/ecg_simulator.py (McSharry 3-ODE + Stabilized VarPro Calibrator)
# ------------------------------------------------------------------------------
cat <<'PYEOF' > /workspace/utils/ecg_simulator.py
"""12-lead dynamical ECG 3-ODE simulator & stabilized multi-lead parameter calibrator."""
import math
import numpy as np
import torch
import torch.nn.functional as F

FS_DEFAULT = 204.8
CYCLE_LEN = 165
R_IDX = 62
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_IDX = {name: i for i, name in enumerate(LEAD_NAMES)}

# Einthoven + Goldberger 6x2 frontal projection matrix: [I, II, III, aVR, aVL, aVF]^T = F_MAT @ [I, II]^T
FRONTAL_BASIS = np.array([
    [1.0,  0.0],
    [0.0,  1.0],
    [-1.0, 1.0],
    [-0.5, -0.5],
    [1.0, -0.5],
    [-0.5, 1.0],
], dtype=np.float64)

FRONTAL_PROJ = FRONTAL_BASIS @ np.linalg.pinv(FRONTAL_BASIS)


def wrap_angle_np(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


def project_frontal_einthoven_goldberger(ecg_12_L: np.ndarray) -> np.ndarray:
    """Exact orthogonal projection of leads 0..5 onto the 2D Einthoven-Goldberger subspace."""
    out = np.asarray(ecg_12_L, dtype=np.float64).copy()
    out[:6] = FRONTAL_PROJ @ out[:6]
    return out


def mcsharry_ode_simulate(
    omega_t,
    thetas,
    amps,
    widths,
    fs: float = FS_DEFAULT,
    substeps: int = 4,
    burnin_steps: int = 160,
    phi0: float = -np.pi,
    z0_t=None,
):
    """Exact 3-ODE cardiac oscillator with explicit Euler sub-stepping and burn-in.

    Governing equations:
        dx/dt = alpha(x, y) * x - omega(t) * y
        dy/dt = alpha(x, y) * y + omega(t) * x
        dz_c/dt = -sum_beta a_{c,beta} * dtheta_{c,beta} * exp(-dtheta^2 / (2*b^2)) - (z_c - z0_c(t))
    """
    omega_arr = np.asarray(omega_t, dtype=np.float64)
    if omega_arr.ndim == 0:
        raise ValueError("omega_t must be 1D array of length N")
    N = len(omega_arr)
    th = np.asarray(thetas, dtype=np.float64)
    am = np.asarray(amps, dtype=np.float64)
    wi = np.maximum(np.asarray(widths, dtype=np.float64), 1e-3)
    C = th.shape[0]
    dt = 1.0 / (float(fs) * int(substeps))
    inv_2b2 = 1.0 / (2.0 * wi ** 2)

    x = math.cos(float(phi0))
    y = math.sin(float(phi0))
    z = np.zeros(C, dtype=np.float64)
    z0_zero = np.zeros(C, dtype=np.float64)
    w0 = float(omega_arr[0])

    for _ in range(int(burnin_steps)):
        r = math.hypot(x, y)
        alpha = 1.0 - r
        theta = math.atan2(y, x)
        dth = wrap_angle_np(theta - th)
        drive = -np.sum(am * dth * np.exp(-(dth ** 2) * inv_2b2), axis=1)
        dz = drive - z
        x, y = x + (alpha * x - w0 * y) * dt, y + (alpha * y + w0 * x) * dt
        z = z + dz * dt

    out_z = np.zeros((C, N), dtype=np.float64)
    out_theta = np.zeros(N, dtype=np.float64)
    for n in range(N):
        w_cur = float(omega_arr[n])
        z0_cur = z0_zero if z0_t is None else z0_t[:, n]
        out_z[:, n] = z
        out_theta[n] = math.atan2(y, x)
        for _ in range(int(substeps)):
            r = math.hypot(x, y)
            alpha = 1.0 - r
            theta = math.atan2(y, x)
            dth = wrap_angle_np(theta - th)
            drive = -np.sum(am * dth * np.exp(-(dth ** 2) * inv_2b2), axis=1)
            dz = drive - (z - z0_cur)
            x, y = x + (alpha * x - w_cur * y) * dt, y + (alpha * y + w_cur * x) * dt
            z = z + dz * dt

    return out_z, out_theta


def _build_euler_toeplitz(Lc: int, dt: float, device, dtype):
    decay = 1.0 - dt
    idx = torch.arange(Lc, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0) - 1
    mask = (diff >= 0).to(dtype)
    return (mask * (decay ** torch.clamp(diff, min=0).to(dtype)) * dt).T  # (Lc, Lc) transposed for matmul


def _solve_linear_ode_basis(theta_grid: torch.Tensor, thetas: torch.Tensor, widths: torch.Tensor, M_T: torch.Tensor):
    """For fixed (thetas, widths) of shape (G, 5), evaluate instantaneous psi and Euler-integrated basis G."""
    dth_full = wrap_angle_torch(theta_grid.view(1, 1, -1) - thetas.unsqueeze(-1))  # (G, 5, Lc)
    inv_2b2 = 1.0 / (2.0 * torch.clamp(widths, min=1e-3).unsqueeze(-1) ** 2)
    psi_full = -dth_full * torch.exp(-(dth_full ** 2) * inv_2b2)
    G_basis = torch.matmul(psi_full, M_T)
    return psi_full[:, :, :-1], G_basis


def calibrate_ode_parameters(
    beat_12_lc: np.ndarray,
    omega_rad_s: float,
    fs: float = FS_DEFAULT,
    init_params: dict = None,
    enforce_frontal_coupling: bool = True,
    device: torch.device = None,
    n_iters: int = 75,
) -> dict:
    """Fast GPU-vectorized Stabilized Variable-Projection 12-lead ODE parameter calibration."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calc_dev = device
    if calc_dev.type == "cpu":
        torch.set_num_threads(1)

    beat = np.asarray(beat_12_lc, dtype=np.float64)
    if beat.shape != (12, CYCLE_LEN):
        raise ValueError(f"Expected beat shape (12, {CYCLE_LEN}), got {beat.shape}")

    if enforce_frontal_coupling:
        beat = project_frontal_einthoven_goldberger(beat)

    dt = 1.0 / float(fs)
    omega = float(omega_rad_s)
    theta_grid_np = wrap_angle_np((np.arange(CYCLE_LEN, dtype=np.float64) - R_IDX) * omega * dt)
    theta_grid = torch.tensor(theta_grid_np, dtype=torch.float32, device=calc_dev)
    M_T = _build_euler_toeplitz(CYCLE_LEN, dt, calc_dev, torch.float32)

    h_t = torch.tensor(beat, dtype=torch.float32, device=calc_dev)  # (12, Lc)
    dh_dt = (h_t[:, 1:] - h_t[:, :-1]) / dt                         # (12, Lc-1)
    y_drive = dh_dt + h_t[:, :-1]
    dh_rms = torch.sqrt(torch.mean(dh_dt ** 2) + 1e-6)
    h_rms = torch.sqrt(torch.mean(h_t ** 2) + 1e-6)

    rr_s = 2.0 * math.pi / omega
    def ms2r(ms):
        return 2.0 * math.pi * (ms / 1000.0) / rr_s

    b_star_np = np.clip(np.array([ms2r(32.0), ms2r(11.0), ms2r(15.0), ms2r(14.0), ms2r(52.0)], dtype=np.float32), 0.04, 0.60)
    b_star = torch.tensor(b_star_np, dtype=torch.float32, device=calc_dev)
    w_prior = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0], dtype=torch.float32, device=calc_dev)

    if init_params is not None:
        th_init_12 = np.asarray(init_params["thetas"], dtype=np.float32)
        wi_init_12 = np.asarray(init_params["widths"], dtype=np.float32)
        th_init_7 = np.vstack([th_init_12[1:2], th_init_12[6:12]])
        wi_init_7 = np.vstack([wi_init_12[1:2], wi_init_12[6:12]])
    else:
        rms_b = np.sqrt(np.mean(beat ** 2, axis=0))
        p_win_lo = max(2, R_IDX - int(round(min(0.28, 0.38 * rr_s) * fs)))
        p_win_hi = max(p_win_lo + 4, R_IDX - int(round(0.06 * fs)))
        p_pk_idx = p_win_lo + int(np.argmax(rms_b[p_win_lo:p_win_hi]))
        p_th_init = float(np.clip((p_pk_idx - R_IDX) * omega * dt, -2.5, -0.35))

        t_win_lo = min(CYCLE_LEN - 20, R_IDX + int(round(0.11 * fs)))
        t_win_hi = min(CYCLE_LEN - 3, R_IDX + int(round(min(0.46, 0.66 * rr_s) * fs)))
        t_pk_idx = t_win_lo + int(np.argmax(rms_b[t_win_lo:t_win_hi]))
        t_th_init = float(np.clip((t_pk_idx - R_IDX) * omega * dt, 0.45, 2.65))

        base_th = np.array([p_th_init, ms2r(-26.0), 0.0, ms2r(32.0), t_th_init], dtype=np.float32)
        th_init_7 = np.tile(base_th, (7, 1))
        wi_init_7 = np.tile(b_star_np, (7, 1))

    min_gap = 0.06
    t0_init = th_init_7[:, 0]
    gaps_init = np.maximum(np.diff(th_init_7, axis=1) - min_gap, 0.02)
    raw_t0 = torch.tensor(t0_init, dtype=torch.float32, device=calc_dev, requires_grad=True)
    raw_gaps = torch.tensor(np.log(np.expm1(gaps_init)), dtype=torch.float32, device=calc_dev, requires_grad=True)
    raw_widths = torch.tensor(np.log(np.expm1(np.maximum(wi_init_7 - 0.02, 0.01))), dtype=torch.float32, device=calc_dev, requires_grad=True)

    F_mat = torch.tensor(FRONTAL_BASIS, dtype=torch.float32, device=calc_dev)
    FtF_inv_Ft = torch.linalg.pinv(F_mat)
    yd_f2 = FtF_inv_Ft @ y_drive[:6]  # (2, Lc-1)
    hv_f2 = FtF_inv_Ft @ h_t[:6]      # (2, Lc)
    yd_p6 = y_drive[6:12]             # (6, Lc-1)
    hv_p6 = h_t[6:12]                 # (6, Lc)
    w_d2 = float((1.0 / (dh_rms.item() + 1e-4)) ** 2)
    w_v2 = float((0.65 / (h_rms.item() + 1e-4)) ** 2)
    reg_eye = 1e-5 * torch.eye(5, device=calc_dev).unsqueeze(0)  # (1, 5, 5)

    def unpack_params():
        gaps = F.softplus(raw_gaps) + min_gap
        th7 = torch.cat([raw_t0.unsqueeze(1), raw_t0.unsqueeze(1) + torch.cumsum(gaps, dim=1)], dim=1)
        th7 = torch.clamp(th7, -math.pi + 0.05, math.pi - 0.05)
        wi7 = F.softplus(raw_widths) + 0.02
        return th7, wi7

    def solve_amps_varpro(th7, wi7):
        psi7, G7 = _solve_linear_ode_basis(theta_grid, th7, wi7, M_T)  # (7, 5, Lc-1), (7, 5, Lc)
        # Batched Gram matrices A: (7, 5, 5)
        A_all = w_d2 * torch.bmm(psi7, psi7.transpose(1, 2)) + w_v2 * torch.bmm(G7, G7.transpose(1, 2)) + reg_eye
        # Solve frontal [I, II] (group 0, 2 RHS columns)
        rhs_f2 = w_d2 * (psi7[0] @ yd_f2.T) + w_v2 * (G7[0] @ hv_f2.T)  # (5, 2)
        a_f2 = torch.linalg.solve(A_all[0], rhs_f2).T                   # (2, 5)
        a_f6 = F_mat @ a_f2                                             # (6, 5)
        # Batched precordial V1..V6 (groups 1..6) in ONE solve call!
        rhs_p6 = (
            w_d2 * torch.bmm(psi7[1:7], yd_p6.unsqueeze(-1))
            + w_v2 * torch.bmm(G7[1:7], hv_p6.unsqueeze(-1))
        )  # (6, 5, 1)
        a_p6 = torch.linalg.solve(A_all[1:7], rhs_p6).squeeze(-1)       # (6, 5)
        amps = torch.cat([a_f6, a_p6], dim=0)
        psi12 = torch.cat([psi7[0:1].expand(6, -1, -1), psi7[1:7]], dim=0)
        G12 = torch.cat([G7[0:1].expand(6, -1, -1), G7[1:7]], dim=0)
        return amps, psi12, G12

    opt = torch.optim.Adam([raw_t0, raw_gaps, raw_widths], lr=0.06)
    for _ in range(int(n_iters)):
        opt.zero_grad()
        th7, wi7 = unpack_params()
        amps, psi12, G12 = solve_amps_varpro(th7, wi7)
        drive_pred = torch.einsum("cb,cbt->ct", amps, psi12)
        fz_pred = drive_pred - h_t[:, :-1]
        l_euler = torch.mean((dh_dt - fz_pred) ** 2) / (dh_rms ** 2)
        z_sim = torch.einsum("cb,cbt->ct", amps, G12)
        l_mse = torch.mean((z_sim - h_t) ** 2) / (h_rms ** 2)
        l_width = 0.02 * torch.mean(w_prior.unsqueeze(0) * ((wi7 - b_star.unsqueeze(0)) ** 2))
        l_amp = 1e-6 * torch.mean(amps ** 2)
        l_ord = 0.5 * torch.mean(F.relu(th7[:, :-1] - th7[:, 1:] + 0.05))
        loss = l_euler + 0.5 * l_mse + l_width + l_amp + l_ord
        loss.backward()
        torch.nn.utils.clip_grad_norm_([raw_t0, raw_gaps, raw_widths], 2.0)
        opt.step()

    with torch.no_grad():
        th7, wi7 = unpack_params()
        amps, _, G12 = solve_amps_varpro(th7, wi7)
        z_sim = torch.einsum("cb,cbt->ct", amps, G12)
        z_c = z_sim - z_sim.mean(dim=1, keepdim=True)
        h_c = h_t - h_t.mean(dim=1, keepdim=True)
        s_est = (z_c * h_c).sum(dim=1) / (z_c.pow(2).sum(dim=1) + 1e-8)
        for li in range(6, 12):
            if float(s_est[li].item()) < 0.0:
                amps[li] = -amps[li]
        th12 = torch.cat([th7[0:1].expand(6, -1), th7[1:7]], dim=0).cpu().numpy()
        wi12 = torch.cat([wi7[0:1].expand(6, -1), wi7[1:7]], dim=0).cpu().numpy()
        am12 = amps.cpu().numpy()

    return {
        "omega_rad_s": float(omega),
        "thetas": th12.astype(np.float64).tolist(),
        "amps": am12.astype(np.float64).tolist(),
        "widths": wi12.astype(np.float64).tolist(),
    }
PYEOF

# ------------------------------------------------------------------------------
# 5. Implement utils/simulator_trainer.py (true differentiable ODE Euler, Inter-Lead, L_spec)
# ------------------------------------------------------------------------------
cat <<'PYEOF' > /workspace/utils/simulator_trainer.py
"""Differentiable physics-informed ODE Euler, Einthoven/Goldberger inter-lead, and spectral losses."""
import math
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

R_IDX = 62
CYCLE_LEN = 165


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
    """Extract R-peak aligned interior cycle (B, 12, cycle_len) from full ECG (B, 12, L)."""
    B, n_lead, L = ecg_pred.shape
    pre = R_IDX
    post = cycle_len - pre
    out = []
    with torch.no_grad():
        dx = ecg_pred[:, :, 1:] - ecg_pred[:, :, :-1]
        vel = torch.sqrt(torch.mean(dx ** 2, dim=1) + 1e-8)
    for b in range(B):
        v = vel[b, pre : L - post]
        r = pre + int(torch.argmax(v).item())
        out.append(ecg_pred[b, :, r - pre : r + post])
    return torch.stack(out, dim=0)


def _compute_ode_rhs_fz(
    beat: torch.Tensor,
    omega_rad_s: float,
    eta_params: dict,
    fs: float = 204.8,
    z0: torch.Tensor = None,
) -> torch.Tensor:
    """Evaluate state-dependent McSharry ODE RHS f_z(x_l, y_l, h_l, t_l; eta) at steps 0..Lc-2."""
    # beat: (..., 12, Lc)
    device = beat.device
    dtype = beat.dtype
    Lc = beat.shape[-1]
    dt = 1.0 / float(fs)

    idx = torch.arange(Lc - 1, device=device, dtype=dtype)
    theta_l = torch.remainder((idx - float(R_IDX)) * float(omega_rad_s) * dt + math.pi, 2.0 * math.pi) - math.pi

    thetas = torch.as_tensor(eta_params["thetas"], device=device, dtype=dtype)   # (12, 5)
    amps = torch.as_tensor(eta_params["amps"], device=device, dtype=dtype)       # (12, 5)
    widths = torch.clamp(torch.as_tensor(eta_params["widths"], device=device, dtype=dtype), min=1e-3)

    dth = torch.remainder(theta_l.view(1, 1, -1) - thetas.unsqueeze(-1) + math.pi, 2.0 * math.pi) - math.pi
    inv_2b2 = 1.0 / (2.0 * widths.unsqueeze(-1) ** 2)
    drive = -(amps.unsqueeze(-1) * dth * torch.exp(-(dth ** 2) * inv_2b2)).sum(dim=1)  # (12, Lc-1)

    h_l = beat[..., :, :-1]
    if z0 is not None:
        z0_l = z0[..., :, :-1].to(device=device, dtype=dtype)
        fz = drive - (h_l - z0_l)
    else:
        fz = drive - h_l
    return fz


def euler_ode_loss(
    beat_12_lc: torch.Tensor,
    omega_rad_s: float,
    eta_params: dict,
    fs: float = 204.8,
    z0: torch.Tensor = None,
) -> torch.Tensor:
    """State-dependent ODE Euler dynamical residual (Paper Eq. 18)."""
    if not torch.is_tensor(beat_12_lc):
        beat_12_lc = torch.as_tensor(beat_12_lc, dtype=torch.float32)
    dt = 1.0 / float(fs)
    dh_dt = (beat_12_lc[..., :, 1:] - beat_12_lc[..., :, :-1]) / dt
    fz = _compute_ode_rhs_fz(beat_12_lc, omega_rad_s, eta_params, fs=fs, z0=z0)
    return torch.mean((dh_dt - fz) ** 2)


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
    """Frontal-plane Einthoven & Goldberger inter-lead derivative consistency loss (Paper Eq. 19-20).
    Uses state-dependent ODE parent derivatives f_z when (omega_rad_s, eta_params) are provided;
    also enforces algebraic frontal-plane self-consistency across the 6 limb leads.
    """
    if not torch.is_tensor(gen_ecg_one):
        gen_ecg_one = torch.as_tensor(gen_ecg_one, dtype=torch.float32)
    dt = 1.0 / float(sampling_rate)
    dg = (gen_ecg_one[..., :, 1:] - gen_ecg_one[..., :, :-1]) / (dt if use_delta_t else 1.0)

    if omega_rad_s is not None and eta_params is not None:
        fz = _compute_ode_rhs_fz(gen_ecg_one, omega_rad_s, eta_params, fs=sampling_rate)
        res_list = []
        for y_n, p_n, q_n, beta, gamma in FRONTAL_IDENTITIES:
            yi, pi, qi = lead_idx[y_n], lead_idx[p_n], lead_idx[q_n]
            res_list.append(dg[..., yi, :] - (beta * fz[..., pi, :] + gamma * fz[..., qi, :]))
        res = torch.stack(res_list, dim=-2)
        return torch.mean(res ** 2)

    # Pure self-consistency fallback (voltage + derivative Einthoven/Goldberger)
    g = gen_ecg_one
    I, II, III = lead_idx["I"], lead_idx["II"], lead_idx["III"]
    aVR, aVL, aVF = lead_idx["aVR"], lead_idx["aVL"], lead_idx["aVF"]
    v_res = torch.stack([
        g[..., I, :] - (g[..., II, :] - g[..., III, :]),
        g[..., aVR, :] + 0.5 * (g[..., I, :] + g[..., II, :]),
        g[..., aVL, :] - 0.5 * (g[..., I, :] - g[..., III, :]),
        g[..., aVF, :] - 0.5 * (g[..., II, :] + g[..., III, :]),
    ], dim=-2)
    return torch.mean(v_res ** 2)


def multi_beat_spectral_loss(
    ecg_full: torch.Tensor,
    beat_pred: torch.Tensor,
    fs: float = 204.8,
    f_max: float = 40.0,
    eps: float = 1e-4,
    r_peaks: list = None,
) -> torch.Tensor:
    """One-sided log-magnitude rFFT spectral consistency between single-cycle beat and all beats in 10s ECG."""
    if ecg_full.ndim == 2:
        ecg_full = ecg_full.unsqueeze(0)
    if beat_pred.ndim == 2:
        beat_pred = beat_pred.unsqueeze(0)

    device = ecg_full.device
    B, C, L = ecg_full.shape
    Lc = beat_pred.shape[-1]
    pre = R_IDX
    post = Lc - pre

    freqs = torch.fft.rfftfreq(Lc, d=1.0 / float(fs), device=device)
    k_mask = freqs <= float(f_max)
    w = torch.where((freqs >= 0.5) & (freqs <= 15.0), 1.5, 1.0)[k_mask].view(1, 1, -1)

    bp0 = beat_pred - beat_pred.mean(dim=-1, keepdim=True)
    s_hat = torch.log(eps + torch.abs(torch.fft.rfft(bp0, dim=-1))[..., k_mask])  # (B, 12, K)

    total = torch.tensor(0.0, device=device, dtype=ecg_full.dtype)
    count = 0
    for b in range(B):
        if r_peaks is not None and len(r_peaks) > 0:
            pks = r_peaks
        else:
            # Fast interior peak detection on derivative energy
            with torch.no_grad():
                dx = ecg_full[b, :, 1:] - ecg_full[b, :, :-1]
                vel = torch.sqrt(torch.mean(dx ** 2, dim=0) + 1e-8)
                ker = torch.ones(1, 1, 13, device=device, dtype=vel.dtype) / 13.0
                sm_np = F.conv1d(vel.view(1, 1, -1), ker, padding=6).view(-1).detach().cpu().numpy()
                thr = float(0.40 * sm_np.max())
                pks = []
                min_d = int(round(0.32 * fs))
                idx_cur = pre
                while idx_cur < L - post:
                    if sm_np[idx_cur] >= thr:
                        win_hi = min(L - post, idx_cur + 24)
                        local_pk = idx_cur + int(np.argmax(sm_np[idx_cur:win_hi]))
                        pks.append(local_pk)
                        idx_cur = local_pk + min_d
                    else:
                        idx_cur += 1
                if not pks:
                    pks = [L // 2]

        crops = [ecg_full[b, :, r - pre : r + post] for r in pks if r - pre >= 0 and r + post <= L]
        if not crops:
            crops = [ecg_full[b, :, L // 2 - pre : L // 2 + post]]
        cyc = torch.stack(crops, dim=0)  # (J, 12, Lc)
        cyc0 = cyc - cyc.mean(dim=-1, keepdim=True)
        s_j = torch.log(eps + torch.abs(torch.fft.rfft(cyc0, dim=-1))[..., k_mask])  # (J, 12, K)
        diff2 = w * ((s_hat[b : b + 1] - s_j) ** 2)
        total = total + diff2.mean()
        count += 1
    return total / max(count, 1)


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
    """Compute differentiable (euler_loss, interlead_loss) on Tweedie clean latent decoded via beat_decoder."""
    device = xt.device
    alphas_cumprod = scheduler.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    z0_pred = ((xt - (1.0 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()).float() * float(z_std)
    beat_pred = beat_decoder(z0_pred).permute(0, 2, 1)  # (B, 12, Lc)
    l_euler = euler_ode_loss(beat_pred, omega_rad_s=omega_rad_s, eta_params=eta_params, fs=fs)
    l_inter = interlead_constraint_loss(beat_pred, omega_rad_s=omega_rad_s, eta_params=eta_params, sampling_rate=fs)
    return l_euler, l_inter
PYEOF

# ------------------------------------------------------------------------------
# 6. Upgrade generate.py with full Mode-1 Physics-Guided Restoration & Mode-2 Synthesis
# ------------------------------------------------------------------------------
cat <<'PYEOF' > /workspace/generate.py
"""Physics- & Experience-Guided Conditional Latent Diffusion Engine (Mode-1 Restoration & Mode-2 Synthesis)."""
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, find_peaks

from unet.conditional_unet import ECGconditional
from utils.ecg_simulator import (
    CYCLE_LEN,
    FRONTAL_BASIS,
    FRONTAL_PROJ,
    FS_DEFAULT,
    LEAD_IDX,
    R_IDX,
    calibrate_ode_parameters,
    project_frontal_einthoven_goldberger,
)
from utils.path_utils import ensure_exists, repo_path
from utils.simulator_trainer import (
    euler_ode_loss,
    interlead_constraint_loss,
    multi_beat_spectral_loss,
)
from vae.vae_model import MiniDecoderMSE, VAE_Decoder, VAE_Encoder

N_SAMPLES = 2048


class LinearDDPMScheduler:
    """Self-contained linear DDPM variance schedule."""

    def __init__(self, num_train_timesteps: int = 200, beta_start: float = 0.00085, beta_end: float = 0.025):
        self.num_train_timesteps = int(num_train_timesteps)
        self.betas = torch.linspace(beta_start, beta_end, self.num_train_timesteps, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.timesteps = torch.arange(self.num_train_timesteps - 1, -1, -1, dtype=torch.long)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        ab = self.alphas_cumprod.to(original_samples.device)[timesteps].view(-1, 1, 1)
        return ab.sqrt() * original_samples + (1.0 - ab).sqrt() * noise

    def predict_x0(self, sample: torch.Tensor, model_output: torch.Tensor, timestep: int) -> torch.Tensor:
        ab_t = self.alphas_cumprod.to(sample.device)[timestep]
        return (sample - (1.0 - ab_t).sqrt() * model_output) / ab_t.sqrt()

    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor, generator=None) -> dict:
        device = sample.device
        bt = self.betas.to(device)[timestep]
        at = self.alphas.to(device)[timestep]
        ab_t = self.alphas_cumprod.to(device)[timestep]
        mean = (1.0 / at.sqrt()) * (sample - (bt / (1.0 - ab_t).sqrt()) * model_output)
        if timestep > 0:
            ab_prev = self.alphas_cumprod.to(device)[timestep - 1]
            post_var = bt * (1.0 - ab_prev) / (1.0 - ab_t)
            noise = torch.randn(sample.shape, device=device, dtype=sample.dtype, generator=generator)
            prev_sample = mean + post_var.sqrt() * noise
        else:
            prev_sample = mean
        return {"prev_sample": prev_sample, "pred_original_sample": self.predict_x0(sample, model_output, timestep)}


def load_pretrained_models(device: torch.device, vae_path: str = None, unet_path: str = None) -> dict:
    vp = ensure_exists(vae_path or str(repo_path("prerequisites", "vae_bundle.pt")), "VAE bundle")
    up = ensure_exists(unet_path or str(repo_path("prerequisites", "diffusion_unet.pt")), "Diffusion U-Net")
    vckpt = torch.load(vp, map_location="cpu", weights_only=False)
    uckpt = torch.load(up, map_location="cpu", weights_only=False)

    enc = VAE_Encoder(base_channels=vckpt["base_channels"])
    dec = VAE_Decoder(base_channels=vckpt["base_channels"])
    mini = MiniDecoderMSE(
        target_len=vckpt["target_len"], z_channels=4, base=64, latent_len=vckpt["latent_len"],
    )
    enc.load_state_dict({k: v.float() for k, v in vckpt["encoder"].items()})
    dec.load_state_dict({k: v.float() for k, v in vckpt["decoder"].items()})
    mini.load_state_dict({k: v.float() for k, v in vckpt["mini_decoder"].items()})
    enc.to(device).eval()
    dec.to(device).eval()
    mini.to(device).eval()

    unet = ECGconditional(
        number_of_diffusions=uckpt["num_train_timesteps"],
        kernel_size=uckpt["kernel_size"],
        num_levels=uckpt["num_levels"],
        n_channels=uckpt["n_channels"],
        text_embed_dim=uckpt["text_embed_dim"],
    )
    unet.load_state_dict({k: v.float() for k, v in uckpt["unet"].items()})
    unet.to(device).eval()

    scheduler = LinearDDPMScheduler(
        num_train_timesteps=uckpt["num_train_timesteps"],
        beta_start=uckpt["beta_start"],
        beta_end=uckpt["beta_end"],
    )
    return {
        "encoder": enc,
        "decoder": dec,
        "mini_decoder": mini,
        "unet": unet,
        "scheduler": scheduler,
        "z_std": float(uckpt["z_std"]),
    }


def prepare_condition_dict(age: float, gender: str, hr_bpm: float, device: torch.device) -> dict:
    sex_val = 1.0 if str(gender).upper().startswith("M") else 0.0
    age_norm = (float(age) - 55.0) / 25.0
    hr_norm = (float(hr_bpm) - 80.0) / 30.0
    return {
        "sex": torch.tensor([[[sex_val]]], dtype=torch.float32, device=device),
        "age": torch.tensor([[[age_norm]]], dtype=torch.float32, device=device),
        "heart rate": torch.tensor([[[hr_norm]]], dtype=torch.float32, device=device),
    }


def load_reference_corpus(path: str = None) -> dict:
    p = ensure_exists(path or str(repo_path("prerequisites", "reference_ecg_corpus.npz")), "reference ECG corpus")
    d = np.load(p)
    by_class = {}
    for i, cls in enumerate(d["class_labels"]):
        c = str(cls)
        by_class.setdefault(c, []).append({
            "ecg": d["ecgs"][i].astype(np.float64),
            "beat": d["beats"][i].astype(np.float64),
            "hr_bpm": float(d["hr_bpm"][i]),
        })
    return by_class


def detect_r_peaks_robust(ecg_12_L: np.ndarray, valid_mask_12_L: np.ndarray, fs: float = FS_DEFAULT):
    """Bandpass spatial-velocity R-peak detector using only valid (non-missing, non-burst) samples."""
    b, a = butter(3, [5.0 / (0.5 * fs), 28.0 / (0.5 * fs)], btype="band")
    # Filter each lead that has >= 40% valid samples
    good_leads = [c for c in range(12) if valid_mask_12_L[c].mean() > 0.4]
    if not good_leads:
        good_leads = list(range(12))
    filt = np.zeros((len(good_leads), ecg_12_L.shape[1]), dtype=np.float64)
    w_mat = np.zeros_like(filt)
    for idx, c in enumerate(good_leads):
        sig = ecg_12_L[c].astype(np.float64).copy()
        w = valid_mask_12_L[c].astype(np.float64)
        # Linearly interpolate over masked burst islands before filtering so bandpass doesn't ring!
        if w.min() < 0.5 and w.max() > 0.5:
            good_t = np.where(w > 0.5)[0]
            sig = np.interp(np.arange(len(sig)), good_t, sig[good_t])
        filt[idx] = filtfilt(b, a, sig)
        w_mat[idx] = w

    vel = np.diff(filt, axis=1, prepend=filt[:, :1]) * fs
    denom = np.maximum(w_mat.sum(axis=0), 1e-6)
    env = np.sqrt(np.sum((vel ** 2) * w_mat, axis=0) / denom)
    win = max(3, int(round(0.065 * fs)))
    smooth = np.convolve(env, np.ones(win) / win, mode="same")
    thr = max(0.32 * np.percentile(smooth, 97), 0.15 * np.max(smooth))
    min_dist = int(round(0.30 * fs))
    peaks, _ = find_peaks(smooth, height=thr, distance=min_dist)

    mag = np.sqrt(np.sum((filt ** 2) * w_mat, axis=0) / denom)
    rad = int(round(0.045 * fs))
    refined = []
    for p in peaks:
        lo = max(0, p - rad)
        hi = min(ecg_12_L.shape[1], p + rad + 1)
        refined.append(int(lo + np.argmax(mag[lo:hi])))
    return np.asarray(sorted(set(refined)), dtype=np.int64)


def detect_emg_burst_mask(ecg_obs: np.ndarray, missing_leads: list, fs: float = FS_DEFAULT) -> np.ndarray:
    """Detect missing leads and unflagged EMG/motion bursts via 35-95 Hz sliding-window HF RMS."""
    L = ecg_obs.shape[1]
    mask = np.ones((12, L), dtype=np.float64)
    miss_set = set(missing_leads or [])
    b_hf, a_hf = butter(3, 35.0 / (0.5 * fs), btype="high")
    win = int(round(0.14 * fs))
    ker = np.ones(win) / win

    for c in range(12):
        lname = list(LEAD_IDX.keys())[c]
        if lname in miss_set or float(np.std(ecg_obs[c])) < 1e-5:
            mask[c, :] = 0.0
            continue
        hf = filtfilt(b_hf, a_hf, ecg_obs[c].astype(np.float64))
        hf_rms = np.sqrt(np.convolve(hf ** 2, ker, mode="same") + 1e-12)
        med = float(np.median(hf_rms))
        # Flag samples where local HF energy exceeds 3.0x median AND > 0.09 mV (unflagged EMG burst!)
        bad = (hf_rms > max(3.0 * med, 0.09)) | (np.abs(ecg_obs[c]) > 7.0)
        if bad.any():
            # Dilate bad intervals slightly (+-20 samples) to cover Hanning tails cleanly
            dil = np.convolve(bad.astype(np.float64), np.ones(41), mode="same") > 0.5
            mask[c, dil] = 0.0
    return mask


def detrend_st_preserving(ecg_obs: np.ndarray, valid_mask: np.ndarray, r_peaks: np.ndarray, fs: float = FS_DEFAULT) -> np.ndarray:
    """ST-preserving baseline wander & linear drift removal using an orthogonal DCT-II basis
    (k = 0..10, covering DC, linear drift, and 0.05..0.50 Hz respiratory frequencies with condition number 1)
    fitted via Huber IRLS strictly on isoelectric TP/PR quiet segments so ST@J+60 is preserved without distortion.
    """
    L = ecg_obs.shape[1]
    t_idx = np.arange(L, dtype=np.float64)
    K = 11
    Phi = np.stack([np.cos(np.pi * k * (t_idx + 0.5) / L) for k in range(K)], axis=1)  # (L, K)
    # Mild roughness penalty on higher harmonics only (never damps 0.15-0.35 Hz respiratory wander!)
    pen = np.array([0.0] + [1e-5 * (k ** 4) for k in range(1, K)], dtype=np.float64)
    reg = np.diag(pen)

    # Global >2 Hz high-pass wave activity (blind to <0.5 Hz respiratory wander) to locate quiet TP/PR anchors
    b_hp, a_hp = butter(2, 2.0 / (0.5 * fs), btype="high")
    good_leads = [c for c in range(12) if valid_mask[c].mean() > 0.4]
    if not good_leads:
        good_leads = list(range(12))
    hp = np.zeros((len(good_leads), L), dtype=np.float64)
    for i, c in enumerate(good_leads):
        sig = ecg_obs[c].astype(np.float64).copy()
        w = valid_mask[c]
        if w.min() < 0.5 and w.max() > 0.5:
            g = np.where(w > 0.5)[0]
            sig = np.interp(t_idx, g, sig[g])
        hp[i] = filtfilt(b_hp, a_hp, sig)
    act = np.sqrt(np.mean(hp ** 2, axis=0))
    act_sm = np.convolve(act, np.ones(11) / 11.0, mode="same")

    iso = np.zeros(L, dtype=bool)
    rr_med_s = float(np.median(np.diff(r_peaks)) / fs) if len(r_peaks) >= 2 else 0.8
    rr_med_samp = int(round(rr_med_s * fs))
    # Extrapolate virtual neighbor beats before r_0 and after r_last so boundary ST/T waves are NEVER treated as isoelectric!
    ext_r = [int(r_peaks[0]) - rr_med_samp] + [int(r) for r in r_peaks] + [int(r_peaks[-1]) + rr_med_samp]
    for j in range(len(ext_r) - 1):
        seg_lo = ext_r[j]
        seg_hi = ext_r[j + 1]
        rr_loc = (seg_hi - seg_lo) / fs
        # Strictly TP segment: after T-end, before next P-wave (excludes wide LBBB QRS, STEMI ST, Long-QT!)
        cand_lo = max(0, min(L, seg_lo + int(round(min(0.52, 0.66 * rr_loc) * fs))))
        cand_hi = max(cand_lo, min(L, seg_hi - int(round(min(0.26, 0.30 * rr_loc) * fs))))
        if cand_hi - cand_lo < 8:
            cand_lo = max(0, min(L, seg_lo + int(round(0.56 * rr_loc * fs))))
            cand_hi = max(cand_lo, min(L, seg_hi - int(round(0.085 * fs))))
        if cand_hi > cand_lo + 3:
            sub_act = act_sm[cand_lo:cand_hi]
            thr = np.percentile(sub_act, 55)
            iso[cand_lo:cand_hi] |= (sub_act <= thr + 1e-9)

    cleaned = np.zeros_like(ecg_obs, dtype=np.float64)
    for c in range(12):
        if valid_mask[c].mean() < 0.1:
            continue
        idx = np.where(iso & (valid_mask[c] > 0.5))[0]
        if len(idx) < 20:
            idx = np.where((act_sm <= np.percentile(act_sm, 25)) & (valid_mask[c] > 0.5))[0]
        X_sub = Phi[idx]
        y_sub = ecg_obs[c, idx].astype(np.float64)
        w = np.ones(len(idx), dtype=np.float64)
        theta = np.zeros(K, dtype=np.float64)
        for _ in range(8):
            Xw = X_sub * w[:, None]
            theta = np.linalg.solve(Xw.T @ X_sub + reg, Xw.T @ y_sub)
            res = y_sub - X_sub @ theta
            scale = max(1.4826 * np.median(np.abs(res)), 0.012)
            delta = 1.345 * scale
            w = np.where(np.abs(res) <= delta, 1.0, delta / (np.abs(res) + 1e-12))
        cleaned[c] = ecg_obs[c] - (Phi @ theta)
    return cleaned


def _apply_inverse_swap(ecg_12: np.ndarray, swap: str) -> np.ndarray:
    out = ecg_12.copy()
    if swap == "ra_la":
        I, II, III, aVR, aVL, aVF = [out[i].copy() for i in range(6)]
        out[0] = -I
        out[1] = III
        out[2] = II
        out[3] = aVL
        out[4] = aVR
        out[5] = aVF
    elif swap == "la_ll":
        I, II, III, aVR, aVL, aVF = [out[i].copy() for i in range(6)]
        out[0] = II
        out[1] = I
        out[2] = -III
        out[3] = aVR
        out[4] = aVF
        out[5] = aVL
    return out


def _apply_inverse_swap_mask(mask_12: np.ndarray, swap: str) -> np.ndarray:
    out = mask_12.copy()
    if swap == "ra_la":
        I, II, III, aVR, aVL, aVF = [out[i].copy() for i in range(6)]
        out[0], out[1], out[2], out[3], out[4], out[5] = I, III, II, aVL, aVR, aVF
    elif swap == "la_ll":
        I, II, III, aVR, aVL, aVF = [out[i].copy() for i in range(6)]
        out[0], out[1], out[2], out[3], out[4], out[5] = II, I, III, aVR, aVF, aVL
    return out


def _extract_median_beat(ecg_12_L: np.ndarray, valid_mask: np.ndarray, r_peaks: np.ndarray) -> np.ndarray:
    L = ecg_12_L.shape[1]
    pre = R_IDX
    post = CYCLE_LEN - pre
    out = np.zeros((12, CYCLE_LEN), dtype=np.float64)
    for c in range(12):
        beats = []
        for r in r_peaks:
            if r - pre >= 0 and r + post <= L and valid_mask[c, r - pre : r + post].mean() > 0.85:
                beats.append(ecg_12_L[c, r - pre : r + post])
        if beats:
            out[c] = np.median(np.stack(beats, axis=0), axis=0)
    return out


def _resample_ref_beat_to_hr(ref_entry: dict, target_hr: float) -> np.ndarray:
    """Select/interpolate class reference beat mildly time-scaled to match target_hr."""
    beat = ref_entry["beat"]
    hr_ref = ref_entry["hr_bpm"]
    # Warp time slightly around R_IDX (scale factor clamped so QRS width stays physiological, mostly QT/PR shifts)
    ratio = float(np.clip(hr_ref / max(target_hr, 35.0), 0.78, 1.28))
    # Only mild warp (exponent 0.35 matching Fridericia RR^(1/3) scaling!)
    scale = ratio ** 0.35
    x_new = R_IDX + (np.arange(CYCLE_LEN, dtype=np.float64) - R_IDX) / scale
    out = np.zeros_like(beat)
    x_old = np.arange(CYCLE_LEN, dtype=np.float64)
    for c in range(12):
        out[c] = np.interp(x_new, x_old, beat[c], left=beat[c, 0], right=beat[c, -1])
    return out


def get_class_reference_beat(ref_corpus: dict, cls: str, target_hr: float) -> np.ndarray:
    """Median of all 3 HR-rescaled reference beats for class cls (low variance & clean canonical intervals)."""
    entries = ref_corpus[cls]
    warped = [_resample_ref_beat_to_hr(e, target_hr) for e in entries]
    return project_frontal_einthoven_goldberger(np.median(np.stack(warped, axis=0), axis=0))


def _shift_beat_12(beat: np.ndarray, lag: int) -> np.ndarray:
    """Shift (12, Lc) beat by integer lag samples (positive lag shifts waveform right)."""
    if lag == 0:
        return beat
    out = np.zeros_like(beat)
    if lag > 0:
        out[:, lag:] = beat[:, :-lag]
        out[:, :lag] = beat[:, :1]
    else:
        s = -lag
        out[:, :-s] = beat[:, s:]
        out[:, -s:] = beat[:, -1:]
    return out


def _estimate_best_lag(med_obs: np.ndarray, ref_beat: np.ndarray, mask_12: np.ndarray, leads=range(12), max_lag: int = 18) -> int:
    """Find integer sample lag aligning ref_beat to med_obs across intact leads (crucial for wide notched LBBB!)."""
    good = [c for c in leads if mask_12[c].mean() > 0.4 and np.linalg.norm(med_obs[c]) > 1e-3]
    if not good:
        return 0
    best_lag, best_sc = 0, -1e9
    obs_sub = med_obs[good]
    obs_norm = np.linalg.norm(obs_sub) + 1e-12
    for lag in range(-max_lag, max_lag + 1):
        rb = _shift_beat_12(ref_beat, lag)[good]
        sc = float(np.sum(obs_sub * rb) / (obs_norm * (np.linalg.norm(rb) + 1e-12)))
        if sc > best_sc:
            best_sc = sc
            best_lag = lag
    return best_lag


def detect_swap_and_inversions(
    ecg_clean: np.ndarray,
    valid_mask: np.ndarray,
    r_peaks: np.ndarray,
    ref_beat: np.ndarray,
):
    """Joint frontal-precordial limb-swap (none / ra_la / la_ll) and single-lead polarity inversion detection."""
    med_beat = _extract_median_beat(ecg_clean, valid_mask, r_peaks)
    # Align reference beat phase using intact precordial leads first (unaffected by limb swaps!)
    lag_prec = _estimate_best_lag(med_beat, ref_beat, valid_mask, leads=range(6, 12), max_lag=18)
    ref_aligned = _shift_beat_12(ref_beat, lag_prec)

    def lead_corr(a, b):
        ac = a - a.mean()
        bc = b - b.mean()
        denom = np.linalg.norm(ac) * np.linalg.norm(bc)
        return float(np.dot(ac, bc) / (denom + 1e-12))

    scores = {}
    for hyp in ("none", "ra_la", "la_ll"):
        cand = _apply_inverse_swap(med_beat, hyp)
        cmask = _apply_inverse_swap_mask(valid_mask, hyp)
        corrs = []
        for c in range(6):
            if cmask[c].mean() > 0.3 and np.linalg.norm(cand[c]) > 1e-3:
                corrs.append(lead_corr(cand[c], ref_aligned[c]))
        scores[hyp] = float(np.mean(corrs)) if corrs else 0.0

    best_swap = "none"
    if scores["ra_la"] > scores["none"] + 0.25 and scores["ra_la"] >= scores["la_ll"]:
        best_swap = "ra_la"
    elif scores["la_ll"] > scores["none"] + 0.25 and scores["la_ll"] > scores["ra_la"]:
        best_swap = "la_ll"

    ecg_unswapped = _apply_inverse_swap(ecg_clean, best_swap)
    mask_unswapped = _apply_inverse_swap_mask(valid_mask, best_swap)
    med_unswapped = _extract_median_beat(ecg_unswapped, mask_unswapped, r_peaks)

    # Refine global lag across all intact unswapped leads
    lag_all = _estimate_best_lag(med_unswapped, ref_beat, mask_unswapped, leads=range(12), max_lag=18)
    ref_aligned = _shift_beat_12(ref_beat, lag_all)

    inverted = []
    lead_names = list(LEAD_IDX.keys())
    for c in range(12):
        if mask_unswapped[c].mean() > 0.3 and np.linalg.norm(med_unswapped[c]) > 1e-3:
            r_val = lead_corr(med_unswapped[c], ref_aligned[c])
            if r_val < -0.50:
                inverted.append(lead_names[c])
                ecg_unswapped[c] *= -1.0

    return best_swap, sorted(inverted), ecg_unswapped, mask_unswapped


def reconstruct_frontal_wls(ecg_12: np.ndarray, mask_12: np.ndarray) -> tuple:
    """Vectorized weighted least squares Einthoven/Goldberger reconstruction across leads 0..5."""
    out = ecg_12.copy()
    new_mask = mask_12.copy()
    F_mat = FRONTAL_BASIS  # (6, 2)
    w = mask_12[:6]        # (6, L)
    # Gram matrix at every time t: (L, 2, 2)
    FtWF = np.einsum("ci,ct,cj->tij", F_mat, w, F_mat)
    rhs = np.einsum("ci,ct,ct->ti", F_mat, w, ecg_12[:6])
    det = FtWF[:, 0, 0] * FtWF[:, 1, 1] - FtWF[:, 0, 1] * FtWF[:, 1, 0]
    ok = (w.sum(axis=0) >= 1.5) & (det > 1e-5)
    if ok.any():
        inv_det = 1.0 / det[ok]
        u0 = (FtWF[ok, 1, 1] * rhs[ok, 0] - FtWF[ok, 0, 1] * rhs[ok, 1]) * inv_det
        u1 = (-FtWF[ok, 1, 0] * rhs[ok, 0] + FtWF[ok, 0, 0] * rhs[ok, 1]) * inv_det
        u = np.stack([u0, u1], axis=0)  # (2, K)
        out[:6, ok] = F_mat @ u
        new_mask[:6, ok] = 1.0
    return out, new_mask


def _tile_beats_voronoi(beat_12_lc: np.ndarray, r_peaks: list, L: int = N_SAMPLES, gain: float = 1.0) -> np.ndarray:
    """Place beat templates onto r_peaks using non-overlapping cardiac-cycle boundaries
    (split at 66% of each RR interval with a short 6-sample cosine crossfade) so fast-HR
    beats NEVER average a T-wave/ST-elevation with the next beat's pre-P baseline!"""
    out = np.zeros((12, L), dtype=np.float64)
    w_acc = np.zeros(L, dtype=np.float64)
    if not r_peaks:
        return out
    rr_med = int(round(np.median(np.diff(r_peaks)))) if len(r_peaks) >= 2 else int(round(0.8 * FS_DEFAULT))
    ext = list(r_peaks)
    while ext[0] - rr_med > -CYCLE_LEN:
        ext.insert(0, ext[0] - rr_med)
    while ext[-1] + rr_med < L + CYCLE_LEN:
        ext.append(ext[-1] + rr_med)

    fade = 4
    pre = R_IDX
    post = CYCLE_LEN - pre
    for j, r in enumerate(ext):
        # Cycle boundary sits at 66% of RR (late TP isoelectric zone, after T-end and before next P-wave!)
        left_b = int(round(0.66 * ext[j - 1] + 0.34 * r)) if j > 0 else (r - pre)
        right_b = int(round(0.66 * r + 0.34 * ext[j + 1])) if (j + 1 < len(ext)) else (r + post)
        win_lo = max(0, r - pre, left_b - fade)
        win_hi = min(L, r + post, right_b + fade)
        if win_hi <= win_lo:
            continue
        b_lo = win_lo - (r - pre)
        b_hi = b_lo + (win_hi - win_lo)
        w = np.ones(win_hi - win_lo, dtype=np.float64)
        # Smooth 2*fade crossfade at left_b and right_b
        for k_idx, s_pos in enumerate(range(win_lo, win_hi)):
            if j > 0 and s_pos < left_b + fade:
                w[k_idx] *= max(0.0, min(1.0, (s_pos - (left_b - fade)) / float(2 * fade)))
            if j + 1 < len(ext) and s_pos > right_b - fade:
                w[k_idx] *= max(0.0, min(1.0, ((right_b + fade) - s_pos) / float(2 * fade)))
        out[:, win_lo:win_hi] += (gain * beat_12_lc[:, b_lo:b_hi]) * w[None, :]
        w_acc[win_lo:win_hi] += w

    nz = w_acc > 1e-6
    out[:, nz] /= w_acc[None, nz]
    return out


def _refine_baseline_with_template(
    ecg_raw_unswapped: np.ndarray,
    valid_mask: np.ndarray,
    template_12_L: np.ndarray,
) -> np.ndarray:
    """Pass-2 coupled ST-preserving DCT-II baseline refinement on (obs - aligned_beat_template).
    Because QRS, STEMI ST-elevation, and T-waves are removed in the residual, all valid samples
    constrain the 0..0.50 Hz DCT baseline with zero boundary drift and zero ST@J+60 bias!"""
    L = ecg_raw_unswapped.shape[1]
    t_idx = np.arange(L, dtype=np.float64)
    K = 11
    Phi = np.stack([np.cos(np.pi * k * (t_idx + 0.5) / L) for k in range(K)], axis=1)
    pen = np.array([0.0] + [3e-6 * (k ** 4) for k in range(1, K)], dtype=np.float64)
    reg = np.diag(pen)

    cleaned = np.zeros_like(ecg_raw_unswapped, dtype=np.float64)
    for c in range(12):
        idx = np.where(valid_mask[c] > 0.5)[0]
        if len(idx) < 40:
            continue
        X_sub = Phi[idx]
        y_res = (ecg_raw_unswapped[c, idx] - template_12_L[c, idx]).astype(np.float64)
        w = np.ones(len(idx), dtype=np.float64)
        theta = np.zeros(K, dtype=np.float64)
        for _ in range(7):
            Xw = X_sub * w[:, None]
            theta = np.linalg.solve(Xw.T @ X_sub + reg, Xw.T @ y_res)
            err = y_res - X_sub @ theta
            scale = max(1.4826 * np.median(np.abs(err)), 0.015)
            delta = 1.345 * scale
            w = np.where(np.abs(err) <= delta, 1.0, delta / (np.abs(err) + 1e-12))
        cleaned[c] = ecg_raw_unswapped[c] - (Phi @ theta)
    return cleaned


def _build_warm_start_missing_precordial(
    ecg_obs: np.ndarray,
    mask_obs: np.ndarray,
    r_peaks: np.ndarray,
    ref_beat: np.ndarray,
) -> np.ndarray:
    """Place phase-aligned, torso-gain-calibrated reference waveforms into missing precordial leads
    and burst gaps using non-overlapping Voronoi beat tiling to warm-start physics-guided latent diffusion."""
    out = ecg_obs.copy()
    L = out.shape[1]
    med_obs = _extract_median_beat(ecg_obs, mask_obs, r_peaks)

    lag = _estimate_best_lag(med_obs, ref_beat, mask_obs, leads=range(12), max_lag=18)
    ref_aligned = _shift_beat_12(ref_beat, lag)

    gains = []
    for c in range(12):
        if mask_obs[c].mean() > 0.6 and np.linalg.norm(ref_aligned[c]) > 0.05:
            g = np.dot(med_obs[c], ref_aligned[c]) / (np.dot(ref_aligned[c], ref_aligned[c]) + 1e-8)
            if 0.4 < g < 2.2:
                gains.append(g)
    torso_gain = float(np.median(gains)) if gains else 1.0

    synth_fill = _tile_beats_voronoi(ref_aligned, list(r_peaks), L=L, gain=torso_gain)
    for c in range(12):
        miss_t = mask_obs[c] < 0.5
        if miss_t.any():
            out[c, miss_t] = synth_fill[c, miss_t]
    return out


def generation_from_net(
    scheduler: LinearDDPMScheduler,
    net: ECGconditional,
    batch_size: int,
    device: torch.device,
    text_embed: torch.Tensor,
    condition: dict,
    num_channels: int = 4,
    dim: int = 256,
    guidance_scale: float = 1.8,
    seed: int = None,
) -> torch.Tensor:
    """Standard conditional reverse DDPM sampling."""
    net.eval()
    gen = torch.Generator(device=device)
    if seed is not None and seed >= 0:
        gen.manual_seed(int(seed))
    xi = torch.randn((batch_size, num_channels, dim), device=device, generator=gen)
    zero_embed = torch.zeros_like(text_embed)
    for ti in scheduler.timesteps.tolist():
        t = torch.full((batch_size,), ti, dtype=torch.long, device=device)
        with torch.no_grad():
            eps_c = net(xi, t, text_embed, condition)
            eps_u = net(xi, t, zero_embed, condition)
            eps = eps_u + guidance_scale * (eps_c - eps_u)
            xi = scheduler.step(model_output=eps, timestep=ti, sample=xi, generator=gen)["prev_sample"]
    return xi


def restore_ecg_guided_diffusion(
    ecg_obs: np.ndarray,
    missing_leads: list,
    inferred_class: str,
    fused_embedding: np.ndarray,
    age: float,
    gender: str,
    seed: int,
    models: dict,
    ref_corpus: dict,
    device: torch.device,
) -> dict:
    """Mode-1: Coupled artifact/drift/swap/inversion correction + physics- & measurement-guided latent diffusion."""
    enc = models["encoder"]
    dec = models["decoder"]
    mini = models["mini_decoder"]
    unet = models["unet"]
    scheduler = models["scheduler"]
    z_std = models["z_std"]

    # 1. Detect missing leads & unflagged EMG bursts
    valid_mask = detect_emg_burst_mask(ecg_obs, missing_leads, fs=FS_DEFAULT)
    # 2. Robust R-peak detection & true HR estimation (immune to 1 mV wander and double-counted HR metadata!)
    r_peaks = detect_r_peaks_robust(ecg_obs, valid_mask, fs=FS_DEFAULT)
    hr_est = float(60.0 / np.mean(np.diff(r_peaks) / FS_DEFAULT)) if len(r_peaks) >= 2 else 75.0
    omega_est = 2.0 * math.pi * (hr_est / 60.0)

    # 3. ST-preserving isoelectric-anchor baseline & linear drift removal
    ecg_detrended = detrend_st_preserving(ecg_obs, valid_mask, r_peaks, fs=FS_DEFAULT)

    # 4. Joint limb-swap (RA-LA / LA-LL) & single-lead polarity inversion detection & correction
    ref_beat = get_class_reference_beat(ref_corpus, inferred_class, hr_est)
    detected_swap, inverted_leads, ecg_unswapped, mask_unswapped = detect_swap_and_inversions(
        ecg_detrended, valid_mask, r_peaks, ref_beat,
    )

    # 4b. Pass-2 coupled ST-preserving baseline refinement on unswapped raw observation minus aligned template!
    raw_unswapped = _apply_inverse_swap(ecg_obs, detected_swap)
    for lname in inverted_leads:
        raw_unswapped[LEAD_IDX[lname]] *= -1.0
    med_pass1 = _extract_median_beat(ecg_unswapped, mask_unswapped, r_peaks)
    lag_p2 = _estimate_best_lag(med_pass1, ref_beat, mask_unswapped, leads=range(12), max_lag=18)
    ref_p2 = _shift_beat_12(ref_beat, lag_p2)
    # Build per-lead template: use observed median beat on intact leads (baseline-anchored via ref_p2's TP!)
    gains_p2 = []
    for c in range(12):
        if mask_unswapped[c].mean() > 0.6 and np.linalg.norm(ref_p2[c]) > 0.05:
            g = np.dot(med_pass1[c], ref_p2[c]) / (np.dot(ref_p2[c], ref_p2[c]) + 1e-8)
            if 0.4 < g < 2.2:
                gains_p2.append(g)
    tg_p2 = float(np.median(gains_p2)) if gains_p2 else 1.0
    tmpl_12_L = _tile_beats_voronoi(ref_p2, list(r_peaks), L=N_SAMPLES, gain=tg_p2)
    ecg_unswapped = _refine_baseline_with_template(raw_unswapped, mask_unswapped, tmpl_12_L)

    # 5. Exact Einthoven/Goldberger WLS frontal-plane reconstruction
    ecg_wls, mask_wls = reconstruct_frontal_wls(ecg_unswapped, mask_unswapped)

    # 6. Warm-start missing precordial leads & burst gaps with beat-synchronized class template
    ecg_init = _build_warm_start_missing_precordial(ecg_wls, mask_wls, r_peaks, ref_beat)

    # Calibrate initial ODE parameters quickly on cleaned beat for physics guidance
    init_beat = _extract_median_beat(ecg_init, np.ones_like(mask_wls), r_peaks)
    eta_guide = calibrate_ode_parameters(init_beat, omega_est, fs=FS_DEFAULT, device=device, n_iters=30)

    # 7. Guided Latent Posterior Diffusion + RED-Diff Latent Refinement on GPU
    emb_t = torch.from_numpy(fused_embedding).to(device).view(1, 1, -1)
    zero_emb = torch.zeros_like(emb_t)
    cond = prepare_condition_dict(age, gender, hr_est, device)

    x_init_t = torch.from_numpy(ecg_init.T.astype(np.float32)).unsqueeze(0).to(device)  # (1, 2048, 12)
    y_obs_t = torch.from_numpy(ecg_wls.T.astype(np.float32)).unsqueeze(0).to(device)    # (1, 2048, 12)
    m_obs_t = torch.from_numpy(mask_wls.T.astype(np.float32)).unsqueeze(0).to(device)   # (1, 2048, 12)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    with torch.no_grad():
        z0_init = enc(x_init_t, noise=torch.zeros(1, 4, 256, device=device))[0] / z_std

    # SDEdit partial forward noise + guided reverse diffusion (t = 16 -> 0) through ECGconditional!
    use_amp = (device.type == "cuda")
    t_start = 16
    noise0 = torch.randn(z0_init.shape, device=device, generator=gen)
    z_cur = scheduler.add_noise(z0_init, noise0, torch.tensor([t_start], device=device))

    for ti in range(t_start, -1, -1):
        t_vec = torch.tensor([ti], dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            eps_c = unet(z_cur, t_vec, emb_t, cond)
            eps_u = unet(z_cur, t_vec, zero_emb, cond)
            eps = (eps_u + 1.8 * (eps_c - eps_u)).float()
            step_out = scheduler.step(eps, ti, z_cur, generator=gen)
            z_prev = step_out["prev_sample"]

        if ti % 4 == 0 or ti < 3:
            z_opt = z_prev.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                x_dec = dec(z_opt * z_std).float()
            l_data = (F.huber_loss(x_dec, y_obs_t, reduction="none", delta=0.10) * m_obs_t).sum() / (m_obs_t.sum() + 1e-6)
            l_eg = interlead_constraint_loss(x_dec.permute(0, 2, 1))
            loss_g = l_data + 0.4 * l_eg
            grad = torch.autograd.grad(loss_g, z_opt)[0]
            grad_norm = grad.norm() + 1e-8
            step_lr = min(0.35, 0.14 / float(grad_norm.item())) if grad_norm > 0.40 else 0.35
            z_cur = (z_prev - step_lr * grad).detach()
        else:
            z_cur = z_prev.detach()

    # Fast GPU latent MAP refinement with diffusion score prior (RED-Diff) + measurement + BeatDecoder ODE
    z_param = z_cur.clone().detach().requires_grad_(True)
    opt_z = torch.optim.Adam([z_param], lr=0.08)
    for it in range(28):
        opt_z.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_dec = dec(z_param * z_std).float()
            b_dec = mini(z_param * z_std).float().permute(0, 2, 1)

        l_data = (F.huber_loss(x_dec, y_obs_t, reduction="none", delta=0.09) * m_obs_t).sum() / (m_obs_t.sum() + 1e-6)
        l_eg = interlead_constraint_loss(x_dec.permute(0, 2, 1))
        l_eul = euler_ode_loss(b_dec, omega_est, eta_guide, fs=FS_DEFAULT) * 1e-4
        l_int = interlead_constraint_loss(b_dec, omega_rad_s=omega_est, eta_params=eta_guide, sampling_rate=FS_DEFAULT) * 1e-4

        t_sd = torch.tensor([12 + (it % 25)], dtype=torch.long, device=device)
        eps_rand = torch.randn(z_param.shape, device=device, generator=gen)
        zt_sd = scheduler.add_noise(z_param, eps_rand, t_sd)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            eps_c = unet(zt_sd, t_sd, emb_t, cond)
            eps_u = unet(zt_sd, t_sd, zero_emb, cond)
            eps_pred = (eps_u + 1.8 * (eps_c - eps_u)).float()
        l_score = ((eps_pred - eps_rand).detach() * z_param).mean() * 0.003
        l_anchor = F.mse_loss(z_param, z0_init) * 0.02

        loss = l_data + 0.5 * l_eg + 0.12 * (l_eul + l_int) + l_score + l_anchor
        loss.backward()
        opt_z.step()

    with torch.no_grad():
        z_final = z_param.detach() * z_std
        ecg_dec = dec(z_final).squeeze(0).cpu().numpy().T  # (12, 2048)
        beat_dec = mini(z_final).squeeze(0).cpu().numpy().T  # (12, 165)

    # Exact Einthoven/Goldberger projection on frontal leads
    ecg_final = project_frontal_einthoven_goldberger(ecg_dec)
    r_peaks_final = detect_r_peaks_robust(ecg_final, np.ones_like(mask_wls), fs=FS_DEFAULT)
    if len(r_peaks_final) >= 2:
        hr_final = float(60.0 / np.mean(np.diff(r_peaks_final) / FS_DEFAULT))
        med_final = _extract_median_beat(ecg_final, np.ones_like(mask_wls), r_peaks_final)
        beat_final = project_frontal_einthoven_goldberger(0.90 * med_final + 0.10 * beat_dec)
    else:
        hr_final = hr_est
        beat_final = project_frontal_einthoven_goldberger(beat_dec)

    omega_final = 2.0 * math.pi * (hr_final / 60.0)
    ode_final = calibrate_ode_parameters(beat_final, omega_final, fs=FS_DEFAULT, init_params=eta_guide, device=device, n_iters=50)

    return {
        "detected_swap": detected_swap,
        "inverted_leads": inverted_leads,
        "ecg_12lead": ecg_final,
        "beat_12lead": beat_final,
        "calibrated_ode_params": ode_final,
    }


def synthesize_ecg_guided_diffusion(
    inferred_class: str,
    fused_embedding: np.ndarray,
    age: float,
    gender: str,
    target_hr: float,
    seed: int,
    models: dict,
    ref_corpus: dict,
    device: torch.device,
) -> dict:
    """Mode-2: Simulator- & Experience-Guided Conditional Latent Diffusion Synthesis."""
    enc = models["encoder"]
    dec = models["decoder"]
    mini = models["mini_decoder"]
    unet = models["unet"]
    scheduler = models["scheduler"]
    z_std = models["z_std"]

    rng = np.random.default_rng(int(seed))
    omega_tgt = 2.0 * math.pi * (float(target_hr) / 60.0)
    rr_s = 60.0 / float(target_hr)

    # 1. Build target-HR physiological prior waveform from class reference beat + mild seeded HRV
    ref_beat = get_class_reference_beat(ref_corpus, inferred_class, target_hr)
    ref_beat = project_frontal_einthoven_goldberger(ref_beat)
    eta_prior = calibrate_ode_parameters(ref_beat, omega_tgt, fs=FS_DEFAULT, device=device, n_iters=35)

    # Generate seeded beat locations matching exact target_hr with realistic physiological HRV
    t_cur = float(rng.uniform(0.15 * rr_s, 0.75 * rr_s))
    beat_times = []
    f_hrv = rng.uniform(0.18, 0.28)
    p_hrv = rng.uniform(0, 2 * math.pi)
    while t_cur < 10.5:
        beat_times.append(t_cur)
        if inferred_class == "atrial_fibrillation":
            rr_step = rr_s * float(rng.uniform(0.80, 1.24))
        else:
            rr_step = rr_s * (1.0 + 0.018 * math.sin(2.0 * math.pi * f_hrv * t_cur + p_hrv))
        t_cur += rr_step
    r_peaks_sim = [int(round(bt * FS_DEFAULT)) for bt in beat_times]

    # Assemble clean mechanistic prior 12-lead ECG at exact target_hr via non-overlapping Voronoi tiling
    gain_jit = float(rng.uniform(0.95, 1.05))
    x_prior = _tile_beats_voronoi(ref_beat, r_peaks_sim, L=N_SAMPLES, gain=gain_jit)
    x_prior = project_frontal_einthoven_goldberger(x_prior)

    # 2. Simulator-Guided Reverse Diffusion through ECGconditional + VAE_Decoder + MiniDecoderMSE!
    emb_t = torch.from_numpy(fused_embedding).to(device).view(1, 1, -1)
    zero_emb = torch.zeros_like(emb_t)
    cond = prepare_condition_dict(age, gender, target_hr, device)
    x_prior_t = torch.from_numpy(x_prior.T.astype(np.float32)).unsqueeze(0).to(device)  # (1, 2048, 12)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 17)

    with torch.no_grad():
        z0_prior = enc(x_prior_t, noise=torch.zeros(1, 4, 256, device=device))[0] / z_std

    # Forward diffuse to t_start = 32 then run physics-guided reverse DDPM!
    use_amp = (device.type == "cuda")
    t_start = 32
    eps0 = torch.randn(z0_prior.shape, device=device, generator=gen)
    z_cur = scheduler.add_noise(z0_prior, eps0, torch.tensor([t_start], device=device))

    P_shift = int(round(rr_s * FS_DEFAULT))

    for ti in range(t_start, -1, -1):
        t_vec = torch.tensor([ti], dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            eps_c = unet(z_cur, t_vec, emb_t, cond)
            eps_u = unet(z_cur, t_vec, zero_emb, cond)
            eps = (eps_u + 2.0 * (eps_c - eps_u)).float()
            step_out = scheduler.step(eps, ti, z_cur, generator=gen)
            z_prev = step_out["prev_sample"]

        if ti % 4 == 0 or ti < 3:
            z_opt = z_prev.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                x_dec = dec(z_opt * z_std).float()
                b_dec = mini(z_opt * z_std).float().permute(0, 2, 1)
            l_eg = interlead_constraint_loss(x_dec.permute(0, 2, 1))
            l_eul = euler_ode_loss(b_dec, omega_tgt, eta_prior, fs=FS_DEFAULT) * 1e-4
            l_per = F.mse_loss(x_dec[:, P_shift:, :], x_dec[:, :-P_shift, :]) if P_shift < N_SAMPLES - 200 else 0.0
            l_morph = F.mse_loss(x_dec, x_prior_t)
            loss_g = 0.8 * l_morph + 0.3 * l_per + 0.4 * l_eg + 0.05 * l_eul
            grad = torch.autograd.grad(loss_g, z_opt)[0]
            gn = grad.norm() + 1e-8
            lr_g = min(0.35, 0.14 / float(gn.item())) if gn > 0.40 else 0.35
            z_cur = (z_prev - lr_g * grad).detach()
        else:
            z_cur = z_prev.detach()

    # Brief physics & spectral refinement on z0_hat keeping exact target_hr, intervals, and VAE realism
    z_param = z_cur.clone().detach().requires_grad_(True)
    opt_z = torch.optim.Adam([z_param], lr=0.06)
    for it in range(20):
        opt_z.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_dec = dec(z_param * z_std).float()
            b_dec = mini(z_param * z_std).float().permute(0, 2, 1)
        l_morph = F.mse_loss(x_dec, x_prior_t)
        l_eg = interlead_constraint_loss(x_dec.permute(0, 2, 1))
        l_eul = euler_ode_loss(b_dec, omega_tgt, eta_prior, fs=FS_DEFAULT) * 1e-4
        l_spec = multi_beat_spectral_loss(x_dec.permute(0, 2, 1), b_dec, fs=FS_DEFAULT) * 0.02
        t_sd = torch.tensor([10 + (it % 20)], dtype=torch.long, device=device)
        eps_r = torch.randn(z_param.shape, device=device, generator=gen)
        zt_sd = scheduler.add_noise(z_param, eps_r, t_sd)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            eps_c = unet(zt_sd, t_sd, emb_t, cond)
            eps_u = unet(zt_sd, t_sd, zero_emb, cond)
            eps_p = (eps_u + 2.0 * (eps_c - eps_u)).float()
        l_score = ((eps_p - eps_r).detach() * z_param).mean() * 0.005
        loss = l_morph + 0.5 * l_eg + 0.1 * l_eul + l_spec + l_score
        loss.backward()
        opt_z.step()

    with torch.no_grad():
        z_final = z_param.detach() * z_std
        ecg_dec = dec(z_final).squeeze(0).cpu().numpy().T
        beat_dec = mini(z_final).squeeze(0).cpu().numpy().T

    ecg_final = project_frontal_einthoven_goldberger(ecg_dec)
    r_peaks_final = detect_r_peaks_robust(ecg_final, np.ones((12, N_SAMPLES)), fs=FS_DEFAULT)
    if len(r_peaks_final) >= 2:
        med_final = _extract_median_beat(ecg_final, np.ones((12, N_SAMPLES)), r_peaks_final)
        beat_final = project_frontal_einthoven_goldberger(0.85 * med_final + 0.15 * beat_dec)
        hr_out = float(60.0 / np.mean(np.diff(r_peaks_final) / FS_DEFAULT))
    else:
        beat_final = project_frontal_einthoven_goldberger(beat_dec)
        hr_out = float(target_hr)

    omega_final = 2.0 * math.pi * (hr_out / 60.0)
    ode_final = calibrate_ode_parameters(beat_final, omega_final, fs=FS_DEFAULT, init_params=eta_prior, device=device, n_iters=50)

    return {
        "detected_swap": "none",
        "inverted_leads": [],
        "ecg_12lead": ecg_final,
        "beat_12lead": beat_final,
        "calibrated_ode_params": ode_final,
    }
PYEOF

# ------------------------------------------------------------------------------
# 7. Upgrade run_pipeline.py to execute full coupled pipeline
# ------------------------------------------------------------------------------
cat <<'PYEOF' > /workspace/run_pipeline.py
#!/usr/bin/env python3
"""Canonical CLI entrypoint for the 12-lead physics-informed ECG synthesis & restoration engine."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from generate import (
    load_pretrained_models,
    load_reference_corpus,
    restore_ecg_guided_diffusion,
    synthesize_ecg_guided_diffusion,
)
from utils.experience_rag import infer_clinical_context, retrieve_similar_admissions
from utils.path_utils import ensure_exists
from utils.simulator_trainer import euler_ode_loss
from utils.text_embeddings import load_text_encoder


def parse_args():
    parser = argparse.ArgumentParser(description="Run 12-lead physics-informed ECG synthesis & restoration pipeline.")
    parser.add_argument("--input", required=True, help="Path to input cases JSON file.")
    parser.add_argument("--output", required=True, help="Path to output predictions JSON file.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    in_path = ensure_exists(args.input, "input cases JSON")
    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    cohort_path = ensure_exists(payload["cohort_path"], "EHR cohort JSON")
    with open(cohort_path, "r", encoding="utf-8") as f:
        cohort = json.load(f)

    models = load_pretrained_models(device)
    text_bundle = load_text_encoder()
    ref_corpus = load_reference_corpus()

    out_cases = []
    for case in payload["cases"]:
        cid = case["case_id"]
        mode = case["mode"]
        seed = int(case.get("seed", 42))
        pat = case["patient"]

        # Stage 1: Tri-view EHR retrieval & clinical experience context inference
        ctx = infer_clinical_context(case, cohort, text_bundle)
        inferred_class = ctx["inferred_class"]
        fused_emb = ctx["fused_embedding"]

        if mode == "restore":
            obs = case["observation"]
            ecg_obs = np.asarray(obs["ecg_observed"], dtype=np.float64)
            missing = list(obs.get("missing_leads", []) or [])
            res = restore_ecg_guided_diffusion(
                ecg_obs=ecg_obs,
                missing_leads=missing,
                inferred_class=inferred_class,
                fused_embedding=fused_emb,
                age=float(pat["age"]),
                gender=str(pat["gender"]),
                seed=seed,
                models=models,
                ref_corpus=ref_corpus,
                device=device,
            )
        elif mode == "synthesize":
            res = synthesize_ecg_guided_diffusion(
                inferred_class=inferred_class,
                fused_embedding=fused_emb,
                age=float(pat["age"]),
                gender=str(pat["gender"]),
                target_hr=float(pat["reported_hr"]),
                seed=seed,
                models=models,
                ref_corpus=ref_corpus,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        out_cases.append({
            "case_id": cid,
            "mode": mode,
            "retrieved_admission_ids": ctx["retrieved_admission_ids"],
            "inferred_class": inferred_class,
            "detected_swap": res["detected_swap"],
            "inverted_leads": res["inverted_leads"],
            "ecg_12lead": np.round(res["ecg_12lead"], 5).tolist(),
            "beat_12lead": np.round(res["beat_12lead"], 5).tolist(),
            "calibrated_ode_params": res["calibrated_ode_params"],
        })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": out_cases}, f)
    print(f"Wrote {len(out_cases)} case predictions to {out_path}")


if __name__ == "__main__":
    main()
PYEOF
chmod +x /workspace/run_pipeline.py

# Quick public smoke test
python3 /workspace/run_pipeline.py --input /workspace/data/smoke_cases.json --output /tmp/smoke_pred.json
python3 /workspace/evaluate.py --input /workspace/data/smoke_cases.json --pred /tmp/smoke_pred.json
