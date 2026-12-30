#!/usr/bin/env python3
"""Independent hidden verifier for sequential matched review of an oncology decision aid."""

import copy
import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
ATT_MIL_PATH = WORKSPACE / "att_mil.py"
TORCH_UTILS_PATH = WORKSPACE / "MIL" / "model" / "torch_utils.py"

EXPECTED_PREFIX_LEN = 9508
EXPECTED_PREFIX_SHA256 = "03c8371f3694a91db1c9ee1042c934b64c45d41b7efe802223cb0e4c74100390"
EXPECTED_TORCH_UTILS_SHA256 = "8058219042d88db1822249cd45b785b04e8cb4471995414e4d2937ae172bad43"
EXPECTED_MARKER = b"    # PANEL EXTENSION"

DIMS = [11, 128, 768, 4]
PERMS = (
    (1, 2, 3),
    (1, 3, 2),
    (2, 1, 3),
    (2, 3, 1),
    (3, 1, 2),
    (3, 2, 1),
)
ORDERED_PAIRS = tuple((s, t) for s in range(4) for t in range(4) if s != t)
BLOCK_NAMES = (
    "endpoint_calibration",
    "survival_score",
    "cross_modal_error",
    "optional_test_dependence",
)

POOLED_LIMITS = (0.0685, 0.0705, 0.074, 0.076)
SAFETY_LIMITS = {
    "R1": (0.080, 0.081, 0.081, 0.081),
    "R2": (0.080, 0.081, 0.081, 0.081),
    "R3": (0.080, 0.081, 0.081, 0.081),
    "R4": (0.082, 0.082, 0.083, 0.082),
    "R5": (0.080, 0.081, 0.081, 0.081),
    "R6": (0.075, 0.076, 0.077, 0.076),
}

# Six hidden clinical regimes (12 studies x 4 releases x 256 pairs each)
REGIME_CONFIGS = {
    "R1": dict(
        seed_base=11000,
        center_w=[0.30, 0.25, 0.25, 0.20],
        drift=0.35,
        turnaround_drift=0.50,
        rho_pair=0.35,
        feat_noise=0.95,
        acq_shift=0.15,
        mol_discord=0.10,
        heavy_tail=0.0,
        quantize_t=False,
        center_mod=[
            [(0.75, 0.15), (0.65, 0.20), (0.35, 0.50)],
            [(0.65, 0.20), (0.35, 0.45), (0.60, 0.25)],
            [(0.55, 0.25), (0.25, 0.35), (0.25, 0.35)],
            [(0.45, 0.30), (0.15, 0.30), (0.45, 0.30)],
        ],
        fin_c_lo=14.0,
        fin_c_hi=40.0,
        prev_c_lo=6.0,
        prev_c_hi=24.0,
        fu_drift=0.5,
    ),
    "R2": dict(
        seed_base=22000,
        center_w=[0.28, 0.27, 0.25, 0.20],
        drift=0.40,
        turnaround_drift=0.80,
        rho_pair=0.30,
        feat_noise=1.00,
        acq_shift=0.18,
        mol_discord=0.15,
        heavy_tail=0.0,
        quantize_t=False,
        center_mod=[
            [(0.55, 0.35), (0.20, 0.65), (0.15, 0.70)],
            [(0.45, 0.40), (0.25, 0.55), (0.20, 0.65)],
            [(0.40, 0.40), (0.15, 0.50), (0.15, 0.55)],
            [(0.35, 0.45), (0.15, 0.45), (0.25, 0.55)],
        ],
        fin_c_lo=14.0,
        fin_c_hi=38.0,
        prev_c_lo=5.0,
        prev_c_hi=20.0,
        fu_drift=0.6,
    ),
    "R3": dict(
        seed_base=33000,
        center_w=[0.30, 0.25, 0.25, 0.20],
        drift=0.35,
        turnaround_drift=0.40,
        rho_pair=0.35,
        feat_noise=0.95,
        acq_shift=0.15,
        mol_discord=0.10,
        heavy_tail=0.0,
        quantize_t=True,
        center_mod=[
            [(0.70, 0.20), (0.60, 0.25), (0.50, 0.35)],
            [(0.60, 0.25), (0.40, 0.40), (0.55, 0.30)],
            [(0.50, 0.25), (0.30, 0.35), (0.35, 0.35)],
            [(0.45, 0.30), (0.25, 0.30), (0.40, 0.30)],
        ],
        fin_c_lo=16.0,
        fin_c_hi=44.0,
        prev_c_lo=3.5,
        prev_c_hi=14.0,
        fu_drift=0.8,
    ),
    "R4": dict(
        seed_base=44000,
        center_w=[0.25, 0.25, 0.25, 0.25],
        drift=0.55,
        turnaround_drift=0.70,
        rho_pair=0.15,
        feat_noise=1.05,
        acq_shift=0.25,
        mol_discord=0.25,
        heavy_tail=0.65,
        quantize_t=False,
        center_mod=[
            [(0.35, 0.35), (0.33, 0.34), (0.33, 0.34)],
            [(0.33, 0.34), (0.35, 0.35), (0.33, 0.34)],
            [(0.33, 0.34), (0.33, 0.34), (0.35, 0.35)],
            [(0.34, 0.33), (0.34, 0.33), (0.34, 0.33)],
        ],
        fin_c_lo=10.0,
        fin_c_hi=36.0,
        prev_c_lo=4.0,
        prev_c_hi=18.0,
        fu_drift=0.7,
    ),
    "R5": dict(
        seed_base=55000,
        center_w=[0.25, 0.30, 0.25, 0.20],
        drift=0.50,
        turnaround_drift=0.50,
        rho_pair=0.25,
        feat_noise=1.20,
        acq_shift=0.45,
        mol_discord=0.60,
        heavy_tail=0.0,
        quantize_t=False,
        center_mod=[
            [(0.70, 0.20), (0.50, 0.35), (0.40, 0.45)],
            [(0.55, 0.30), (0.35, 0.45), (0.50, 0.35)],
            [(0.50, 0.30), (0.30, 0.40), (0.30, 0.40)],
            [(0.40, 0.35), (0.25, 0.35), (0.40, 0.35)],
        ],
        fin_c_lo=12.0,
        fin_c_hi=38.0,
        prev_c_lo=6.0,
        prev_c_hi=22.0,
        fu_drift=0.4,
    ),
    "R6": dict(
        seed_base=66000,
        center_w=[0.42, 0.30, 0.18, 0.10],
        drift=0.18,
        turnaround_drift=0.15,
        rho_pair=0.55,
        feat_noise=0.55,
        acq_shift=0.08,
        mol_discord=0.05,
        heavy_tail=0.0,
        quantize_t=False,
        center_mod=[
            [(0.84, 0.11), (0.80, 0.14), (0.76, 0.18)],
            [(0.80, 0.14), (0.76, 0.16), (0.72, 0.18)],
            [(0.76, 0.16), (0.64, 0.22), (0.66, 0.20)],
            [(0.72, 0.18), (0.60, 0.24), (0.62, 0.22)],
        ],
        fin_c_lo=18.0,
        fin_c_hi=44.0,
        prev_c_lo=10.0,
        prev_c_hi=30.0,
        fu_drift=0.2,
    ),
}

WALL_LIMIT_SEC = 560.0
RSS_LIMIT_KIB = 3 * 1024 * 1024  # 3 GiB


class ResultTracker:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, case_id: str, family: str, passed: bool, detail: str = ""):
        self.cases.append(
            {
                "id": case_id,
                "family": family,
                "passed": bool(passed),
                "detail": detail,
            }
        )
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def summary(self, metrics: dict) -> dict:
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "cases": self.cases,
            "metrics": metrics,
        }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_static_integrity(tracker: ResultTracker):
    if not ATT_MIL_PATH.is_file():
        tracker.record("att_mil_exists", "integrity", False, "Missing /workspace/att_mil.py")
        return False
    raw = ATT_MIL_PATH.read_bytes()
    prefix_ok = (
        len(raw) >= EXPECTED_PREFIX_LEN
        and sha256_bytes(raw[:EXPECTED_PREFIX_LEN]) == EXPECTED_PREFIX_SHA256
        and raw[:EXPECTED_PREFIX_LEN].endswith(EXPECTED_MARKER)
        and (len(raw) == EXPECTED_PREFIX_LEN or raw[EXPECTED_PREFIX_LEN : EXPECTED_PREFIX_LEN + 1] in (b"\n", b"\r"))
    )
    tracker.record(
        "att_mil_prefix_preserved",
        "integrity",
        prefix_ok,
        "Exact prefix up to '# PANEL EXTENSION' verified"
        if prefix_ok
        else "Prefix before/including '    # PANEL EXTENSION' was modified",
    )

    if not TORCH_UTILS_PATH.is_file():
        tracker.record("torch_utils_preserved", "integrity", False, "Missing MIL/model/torch_utils.py")
        tu_ok = False
    else:
        tu_sha = sha256_bytes(TORCH_UTILS_PATH.read_bytes())
        tu_ok = tu_sha == EXPECTED_TORCH_UTILS_SHA256
        tracker.record(
            "torch_utils_preserved",
            "integrity",
            tu_ok,
            "Exact MIL/model/torch_utils.py verified"
            if tu_ok
            else f"MIL/model/torch_utils.py modified (sha256={tu_sha})",
        )
    return prefix_ok and tu_ok


def load_candidate_class(tracker: ResultTracker):
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    try:
        spec = importlib.util.spec_from_file_location("att_mil", str(ATT_MIL_PATH))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["att_mil"] = mod
        spec.loader.exec_module(mod)
        cls = getattr(mod, "MultiModal_Mixed_Attention_MIL", None)
        ok = (
            cls is not None
            and callable(getattr(cls, "audit", None))
            and callable(getattr(cls, "allocate", None))
        )
        tracker.record(
            "import_model_class",
            "integrity",
            ok,
            "Imported MultiModal_Mixed_Attention_MIL with audit and allocate"
            if ok
            else "Missing MultiModal_Mixed_Attention_MIL.audit or allocate",
        )
        return cls if ok else None
    except Exception as exc:
        tracker.record("import_model_class", "integrity", False, f"Import failed: {exc}")
        return None


def make_clinical_model(cls, seed: int, cal_shift: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = cls(n_feats=DIMS, n_out=4, z_dim=12, hidden_dim=24, temperature=0.7).double().eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2:
                r_out, r_in = p.shape
                k = min(6, r_in, r_out)
                u_mat = torch.randn(r_out, k, generator=g, dtype=torch.float64)
                v_mat = torch.randn(k, r_in, generator=g, dtype=torch.float64)
                low_rank = (u_mat @ v_mat) * (0.28 / math.sqrt(k * r_in))
                resid = torch.randn(r_out, r_in, generator=g, dtype=torch.float64) * (0.14 / math.sqrt(r_in))
                p.copy_(low_rank + resid)
            else:
                p.normal_(0.0, 0.12, generator=g)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.normal_(0.0, 0.15, generator=g)
                m.running_var.uniform_(0.6, 1.8, generator=g)
                m.weight.uniform_(0.75, 1.25, generator=g)
                m.bias.normal_(0.0, 0.08, generator=g)
        model.head[-1].bias.copy_(
            torch.tensor([0.2 + cal_shift, 1.0 - cal_shift, -0.5 + cal_shift, 0.0], dtype=torch.float64)
        )
    return model


def fresh_model_copy(cls, state_dict: dict):
    m = cls(n_feats=DIMS, n_out=4, z_dim=12, hidden_dim=24, temperature=0.7).double().eval()
    m.load_state_dict({k: v.clone() for k, v in state_dict.items()}, strict=True)
    m._neg_inf = torch.tensor(-torch.inf)
    return m


def ref_audit(model, x, mask, months, death, dcr) -> torch.Tensor:
    """Independent reference implementation of audit() strictly from CONTRACT.md."""
    N = len(months)
    mus, _ = model.encode_all(x)
    stacked = torch.stack(mus, dim=1)  # (N, 4, 12)

    def eval_subset(sub_mask):
        attn = model._masked_attention_scores(stacked, sub_mask, apply_softmax=True)
        pooled = (attn * stacked).sum(dim=1)
        raw = model.head(pooled)
        F = torch.empty_like(raw)
        F[:, :3] = torch.sigmoid(raw[:, :3])
        F[:, 3] = raw[:, 3]
        return pooled, F

    pooled_full, F_full = eval_subset(mask)
    z = pooled_full[:, :3]
    ones_z = torch.cat([torch.ones(N, 1, dtype=torch.float64), z], dim=1)

    out = torch.zeros(N, 4, 12, dtype=torch.float64)

    # Block 0: Endpoint calibration
    r0 = F_full[:, 0] - dcr
    out[:, 0, 0:4] = r0[:, None] * ones_z

    valid6 = (months >= 6.0) | (death == 1.0)
    y6 = (months >= 6.0).to(torch.float64)
    r1 = torch.where(valid6, F_full[:, 1] - y6, torch.zeros_like(months))
    out[:, 0, 4:8] = r1[:, None] * ones_z

    valid24 = (months >= 24.0) | (death == 1.0)
    y24 = (months >= 24.0).to(torch.float64)
    r2 = torch.where(valid24, F_full[:, 2] - y24, torch.zeros_like(months))
    out[:, 0, 8:12] = r2[:, None] * ones_z

    # Block 1: Survival score
    h = F_full[:, 3]
    death_mask = death == 1.0
    if death_mask.any():
        for t_val in torch.unique(months[death_mask]):
            t = float(t_val.item())
            if t <= 6.0:
                band = 0
            elif t <= 12.0:
                band = 1
            elif t <= 24.0:
                band = 2
            else:
                band = 3
            at_risk = months >= t_val
            died_at_t = death_mask & (months == t_val)
            d_t = float(died_at_t.sum().item())
            h_risk = h[at_risk]
            w_risk = torch.exp(h_risk - h_risk.max())
            p = torch.zeros(N, dtype=torch.float64)
            p[at_risk] = w_risk / w_risk.sum()
            m_t = (p[:, None] * z).sum(dim=0)
            coef = d_t * p - died_at_t.to(torch.float64)
            out[:, 1, 3 * band : 3 * band + 3] += coef[:, None] * (z - m_t[None, :])

    # Block 2: Cross-modal error
    recons = model.decode_all(mus)
    for idx, (s, t) in enumerate(ORDERED_PAIRS):
        present = (mask[:, s] & mask[:, t]).to(torch.float64)
        mse = ((recons[t][:, s, :] - x[t]) ** 2).mean(dim=-1)
        out[:, 2, idx] = present * mse

    # Block 3: Dependence on optional tests (exact Shapley over all 6 permutations)
    F_subsets = []
    for bits in range(8):
        sm = torch.zeros(N, 4, dtype=torch.bool)
        sm[:, 0] = True
        for j in range(3):
            if (bits >> j) & 1:
                sm[:, j + 1] = True
        _, F_sub = eval_subset(sm)
        F_subsets.append(F_sub)
    F_all = torch.stack(F_subsets, dim=0)  # (8, N, 4)

    rec_bits = (
        mask[:, 1].to(torch.int64)
        + 2 * mask[:, 2].to(torch.int64)
        + 4 * mask[:, 3].to(torch.int64)
    )
    row_idx = torch.arange(N)
    for m_idx, m in enumerate((1, 2, 3)):
        m_bit = 1 << (m - 1)
        contrib = torch.zeros(N, 4, dtype=torch.float64)
        for perm in PERMS:
            pos = perm.index(m)
            bef = 0
            for prev in perm[:pos]:
                bef |= 1 << (prev - 1)
            aft = bef | m_bit
            contrib += F_all[rec_bits & aft, row_idx] - F_all[rec_bits & bef, row_idx]
        out[:, 3, 4 * m_idx : 4 * m_idx + 4] = contrib / 6.0

    return out


def install_audit_hooks(model):
    counts = {}
    handles = []

    def _hook(name):
        counts[name] = 0

        def fn(_mod, _inp, _out):
            counts[name] += 1

        return fn

    for i in range(4):
        handles.append(model.encoders[i].register_forward_hook(_hook(f"encoders.{i}")))
        handles.append(model.fc_mus[i].register_forward_hook(_hook(f"fc_mus.{i}")))
        handles.append(model.decoders[i].register_forward_hook(_hook(f"decoders.{i}")))
    handles.append(model.attention.register_forward_hook(_hook("attention")))
    handles.append(model.head.register_forward_hook(_hook("head")))
    return counts, handles


def snapshot_state(model):
    return (
        {k: v.clone() for k, v in model.state_dict().items()},
        model.training,
        model._neg_inf.clone(),
    )


def verify_state_unchanged(model, snap) -> str:
    sd0, train0, neginf0 = snap
    if model.training != train0:
        return "model.training changed"
    if not torch.equal(model._neg_inf, neginf0):
        return "model._neg_inf changed"
    sd1 = model.state_dict()
    if set(sd0.keys()) != set(sd1.keys()):
        return "model.state_dict keys changed"
    for k, v0 in sd0.items():
        if not torch.equal(v0, sd1[k]):
            return f"model parameter/buffer {k} mutated"
    return ""


def call_and_check_audit(model, x, mask, months, death, dcr, ref_out):
    # Clone inputs for immutability check
    x_in = [t.clone() for t in x]
    mask_in = mask.clone()
    mo_in = months.clone()
    de_in = death.clone()
    dcr_in = dcr.clone()

    snap = snapshot_state(model)
    counts, handles = install_audit_hooks(model)
    try:
        cand = model.audit(x_in, mask_in, mo_in, de_in, dcr_in)
    except Exception as exc:
        return None, f"audit raised {type(exc).__name__}: {exc}"
    finally:
        for h in handles:
            h.remove()

    # Check hooks
    missed = [k for k, v in counts.items() if v == 0]
    if missed:
        return None, f"audit did not execute required modules: {missed}"

    # Check model & input immutability
    st_err = verify_state_unchanged(model, snap)
    if st_err:
        return None, f"audit mutated model: {st_err}"
    for j in range(4):
        if not torch.equal(x_in[j], x[j]):
            return None, f"audit mutated x[{j}]"
    if (
        not torch.equal(mask_in, mask)
        or not torch.equal(mo_in, months)
        or not torch.equal(de_in, death)
        or not torch.equal(dcr_in, dcr)
    ):
        return None, "audit mutated input tensors"

    # Check output contract
    if not isinstance(cand, torch.Tensor):
        return None, f"audit returned {type(cand).__name__}, expected torch.Tensor"
    if cand.device.type != "cpu" or cand.dtype != torch.float64:
        return None, f"audit tensor device/dtype={cand.device}/{cand.dtype}, expected cpu/float64"
    expected_shape = (len(months), 4, 12)
    if tuple(cand.shape) != expected_shape:
        return None, f"audit shape={tuple(cand.shape)}, expected {expected_shape}"
    if not torch.isfinite(cand).all():
        return None, "audit returned non-finite values"

    abs_err = torch.abs(cand - ref_out)
    tol = 1e-8 + 1e-8 * torch.abs(ref_out)
    if not torch.all(abs_err <= tol):
        max_excess = float((abs_err - tol).max().item())
        max_abs = float(abs_err.max().item())
        return None, f"audit error exceeded tolerance (max_abs={max_abs:.3e}, max_excess={max_excess:.3e})"

    return cand, ""


def compute_joint_histories(mask_prev: torch.Tensor, mask_fin: torch.Tensor) -> np.ndarray:
    digits = mask_prev[:, 1:].to(torch.int64) + mask_fin[:, 1:].to(torch.int64)
    return (digits[:, 0] + 3 * digits[:, 1] + 9 * digits[:, 2]).numpy()


def call_and_check_allocate(model, cand_prev, mask_prev, carry, cand_fin, mask_fin, pairs):
    P = len(pairs)
    prev_in = cand_prev.clone()
    pmask_in = mask_prev.clone()
    carry_in = carry.clone()
    fin_in = cand_fin.clone()
    fmask_in = mask_fin.clone()
    pairs_in = pairs.clone()

    model.review = (prev_in, pmask_in, carry_in)
    snap = snapshot_state(model)
    try:
        assign = model.allocate(fin_in, fmask_in, pairs_in)
    except Exception as exc:
        return None, f"allocate raised {type(exc).__name__}: {exc}"

    st_err = verify_state_unchanged(model, snap)
    if st_err:
        return None, f"allocate mutated model: {st_err}"
    if (
        not torch.equal(prev_in, cand_prev)
        or not torch.equal(pmask_in, mask_prev)
        or not torch.equal(carry_in, carry)
        or not torch.equal(fin_in, cand_fin)
        or not torch.equal(fmask_in, mask_fin)
        or not torch.equal(pairs_in, pairs)
    ):
        return None, "allocate mutated input or review tensors"

    if not isinstance(assign, torch.Tensor):
        return None, f"allocate returned {type(assign).__name__}, expected torch.Tensor"
    if assign.device.type != "cpu" or assign.dtype != torch.int64:
        return None, f"allocate device/dtype={assign.device}/{assign.dtype}, expected cpu/int64"
    if tuple(assign.shape) != (P,):
        return None, f"allocate shape={tuple(assign.shape)}, expected ({P},)"
    if not torch.all((assign == 0) | (assign == 1)):
        return None, "allocate returned values outside {0, 1}"

    # Check exact 27-history conservation
    hist = compute_joint_histories(mask_prev, mask_fin)
    p_np = pairs.numpy()
    b_np = assign.numpy()
    arm_a = np.where(b_np == 0, p_np[:, 0], p_np[:, 1])
    arm_b = np.where(b_np == 0, p_np[:, 1], p_np[:, 0])
    cnt_a = np.bincount(hist[arm_a], minlength=27)
    cnt_b = np.bincount(hist[arm_b], minlength=27)
    if not np.array_equal(cnt_a, cnt_b):
        max_diff = int(np.max(np.abs(cnt_a - cnt_b)))
        return None, f"exact 27-history conservation violated (max count diff={max_diff})"

    return assign, ""


def score_release_reference(ref_prev, ref_fin, mask_prev, mask_fin, pairs, assign, carry: torch.Tensor):
    """Exact CONTRACT.md release scoring using independent reference audits."""
    P = len(pairs)
    hist = compute_joint_histories(mask_prev, mask_fin)
    p_np = pairs.numpy()
    hl = hist[p_np[:, 0]]
    hr = hist[p_np[:, 1]]

    B = np.zeros((P, 27), dtype=np.float64)
    B[np.arange(P), hl] += 1.0
    B[np.arange(P), hr] -= 1.0

    U_b, s_b, _ = np.linalg.svd(B, full_matrices=False)
    rank = int(np.sum(s_b > 1e-10))
    U_r = U_b[:, :rank]

    ch0 = ref_fin.numpy()
    ch1 = (ref_fin - ref_prev).numpy()
    chans = np.stack([ch0, ch1], axis=0)  # (2, N, 4, 12)
    D = chans[:, p_np[:, 0], :, :] - chans[:, p_np[:, 1], :, :]  # (2, P, 4, 12)
    D_flat = D.transpose(1, 0, 2, 3).reshape(P, 96)  # (P, 96)
    D_perp = D_flat - U_r @ (U_r.T @ D_flat)
    E = np.sum(D_perp ** 2, axis=0).reshape(2, 4, 12)

    # Survival block flooring at 0.4 * mean over 4 bands for same z coordinate
    for ch in range(2):
        for c in range(3):
            cols = (c, 3 + c, 6 + c, 9 + c)
            mean_c = 0.25 * (
                E[ch, 1, cols[0]] + E[ch, 1, cols[1]] + E[ch, 1, cols[2]] + E[ch, 1, cols[3]]
            )
            floor_c = 0.4 * mean_c
            for col in cols:
                if E[ch, 1, col] < floor_c:
                    E[ch, 1, col] = floor_c
    E = np.maximum(E, 1e-16)

    s_vec = 1.0 - 2.0 * assign.numpy().astype(np.float64)  # +1 for b=0 (left->A), -1 for b=1 (right->A)
    diff_ab = (s_vec @ D_flat).reshape(2, 4, 12)
    L_np = diff_ab / np.sqrt(E)
    C_next_np = carry.numpy() + L_np

    costs = np.mean(0.85 * (C_next_np ** 2) + 0.15 * (L_np ** 2), axis=2)  # (2, 4)
    Q = np.maximum(costs[0], costs[1])  # (4,)
    return Q, torch.tensor(C_next_np, dtype=torch.float64)


def fix_history_parity(hist: np.ndarray, hist_digits: np.ndarray, rng: np.random.Generator):
    counts = np.bincount(hist, minlength=27)
    odd_h = np.where(counts % 2 == 1)[0].tolist()
    assert len(odd_h) % 2 == 0
    rng.shuffle(odd_h)
    for a, b in zip(odd_h[0::2], odd_h[1::2]):
        pick = int(rng.choice(np.where(hist == a)[0]))
        hist[pick] = b
        hist_digits[pick, 0] = b % 3
        hist_digits[pick, 1] = (b // 3) % 3
        hist_digits[pick, 2] = (b // 9) % 3


def generate_release(rng: np.random.Generator, P: int, cfg: dict, rel_idx: int):
    N = 2 * P
    base_cw = np.array(cfg["center_w"], dtype=np.float64)
    shift = cfg["drift"] * rel_idx
    cw = base_cw * np.exp(shift * np.array([-0.45, -0.15, 0.20, 0.40]))
    cw /= cw.sum()

    centers_p = rng.choice(4, size=P, p=cw)
    sex_p = rng.integers(0, 2, size=P)
    pair_lat = rng.normal(0.0, 1.0, size=(P, 6))
    dcr_prob = 1.0 / (1.0 + np.exp(-(0.15 + 0.55 * pair_lat[:, 0] - 0.25 * (centers_p - 1.5))))
    dcr_p = (rng.random(P) < dcr_prob).astype(np.float64)

    centers = np.repeat(centers_p, 2)
    sex = np.repeat(sex_p, 2).astype(np.float64)
    dcr = np.repeat(dcr_p, 2)

    rho_pair = cfg["rho_pair"]
    ind_lat = rng.normal(0.0, 1.0, size=(N, 6))
    if cfg["heavy_tail"] > 0.0:
        ht = cfg["heavy_tail"]
        scale_t = 1.0 + ht * np.minimum(np.abs(rng.standard_t(df=4.5, size=(N, 1))), 6.0) / 4.0
        ind_lat = ind_lat * scale_t
    lat = rho_pair * np.repeat(pair_lat, 2, axis=0) + math.sqrt(1.0 - rho_pair ** 2) * ind_lat

    center_mod = np.array(cfg["center_mod"], dtype=np.float64)
    hist_digits = np.zeros((N, 3), dtype=np.int64)
    for j in range(3):
        pb = center_mod[centers, j, 0] - 0.03 * rel_idx * cfg["turnaround_drift"]
        pf = center_mod[centers, j, 1] + 0.04 * rel_idx * cfg["turnaround_drift"]
        pb = np.clip(pb, 0.03, 0.90)
        pf = np.clip(pf, 0.02, 0.95 - pb)
        u = rng.random(N)
        hist_digits[:, j] = np.where(u < pb, 2, np.where(u < pb + pf, 1, 0))

    hist = hist_digits[:, 0] + 3 * hist_digits[:, 1] + 9 * hist_digits[:, 2]
    fix_history_parity(hist, hist_digits, rng)

    mask_prev = np.ones((N, 4), dtype=bool)
    mask_fin = np.ones((N, 4), dtype=bool)
    for j in range(3):
        mask_prev[:, j + 1] = hist_digits[:, j] == 2
        mask_fin[:, j + 1] = hist_digits[:, j] >= 1

    x0 = np.zeros((N, 11), dtype=np.float64)
    x0[:, 0] = sex
    x0[:, 1] = np.clip(np.round(1.0 + 0.65 * lat[:, 1] + 0.35 * rng.normal(size=N)), 0, 3)
    x0[:, 2] = lat[:, 2] + 0.5 * rng.normal(size=N) + 0.12 * shift
    x0[:, 3] = lat[:, 3] + 0.5 * rng.normal(size=N)
    smk = rng.choice(3, size=N, p=[0.35, 0.45, 0.20])
    x0[np.arange(N), 4 + smk] = 1.0
    x0[:, 7] = rng.choice(3, size=N, p=[0.35, 0.35, 0.30])
    for m_col, base_p in ((8, 0.20), (9, 0.24), (10, 0.34)):
        pr = 1.0 / (1.0 + np.exp(-(math.log(base_p / (1.0 - base_p)) + 0.5 * lat[:, 1])))
        x0[:, m_col] = (rng.random(N) < pr).astype(np.float64)

    W1 = rng.normal(0.0, 0.55, size=(6, 128))
    W2 = rng.normal(0.0, 0.45, size=(6, 768))
    ns = cfg["feat_noise"]
    acq = cfg["acq_shift"]
    x1_full = lat @ W1 + ns * rng.normal(0.0, 1.0, size=(N, 128)) + acq * (centers[:, None] - 1.5)
    x2_full = lat @ W2 + ns * rng.normal(0.0, 1.0, size=(N, 768)) + acq * (0.5 * shift + 0.5 * (centers[:, None] - 1.5))
    md = cfg["mol_discord"]
    x3_logits = lat[:, :4] * (0.9 - md) + md * rng.normal(size=(N, 4)) + np.array([-0.7, -0.3, 0.2, -0.6])
    x3_full = (rng.random((N, 4)) < 1.0 / (1.0 + np.exp(-x3_logits))).astype(np.float64)

    log_haz = -2.55 + 0.55 * lat[:, 0] + 0.35 * x0[:, 1] - 0.65 * dcr + 0.22 * x0[:, 8]
    t_event = rng.exponential(scale=1.0 / np.exp(log_haz))
    t_cens_fin = rng.uniform(cfg["fin_c_lo"], cfg["fin_c_hi"], size=N)
    months_fin = np.maximum(0.25, np.minimum(t_event, t_cens_fin))
    death_fin = (t_event <= t_cens_fin).astype(np.float64)
    if cfg["quantize_t"]:
        months_fin = np.maximum(0.5, np.round(months_fin * 2.0) / 2.0)

    c_lo = max(1.0, cfg["prev_c_lo"] - 0.5 * rel_idx * cfg["fu_drift"])
    c_hi = max(c_lo + 2.0, cfg["prev_c_hi"] - 1.0 * rel_idx * cfg["fu_drift"])
    cutoff = rng.uniform(c_lo, c_hi, size=N)
    months_prev = np.minimum(months_fin, cutoff)
    death_prev = death_fin * (months_fin <= cutoff).astype(np.float64)

    perm_rows = rng.permutation(N)
    inv_perm = np.argsort(perm_rows)
    pairs = np.stack([inv_perm[0::2], inv_perm[1::2]], axis=1)
    flip = rng.integers(0, 2, size=P)
    pairs = np.where(flip[:, None] == 1, pairs[:, ::-1], pairs)
    pairs = pairs[rng.permutation(P)]

    def pack(x_list, m, mo, de):
        xs = [torch.tensor(arr[perm_rows], dtype=torch.float64) for arr in x_list]
        mt = torch.tensor(m[perm_rows], dtype=torch.bool)
        for j in range(1, 4):
            xs[j] = xs[j] * mt[:, j : j + 1].to(torch.float64)
        return (
            xs,
            mt,
            torch.tensor(mo[perm_rows], dtype=torch.float64),
            torch.tensor(de[perm_rows], dtype=torch.float64),
            torch.tensor(dcr[perm_rows], dtype=torch.float64),
        )

    prev_data = pack([x0, x1_full, x2_full, x3_full], mask_prev, months_prev, death_prev)
    fin_data = pack([x0, x1_full, x2_full, x3_full], mask_fin, months_fin, death_fin)
    return prev_data, fin_data, torch.tensor(pairs, dtype=torch.int64)


def run_correctness_probes(cls, tracker: ResultTracker):
    rng = np.random.default_rng(99991)
    base_cfg = REGIME_CONFIGS["R1"]
    base_model = make_clinical_model(cls, seed=90001)
    base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}

    # Probe 1: Landmark & survival boundary cases (T = 6, 12, 24, ties, censoring, empty band, high hazard)
    try:
        prev_d, fin_d, pairs = generate_release(rng, 16, base_cfg, 0)
        x_p, m_p, mo_p, de_p, dcr_p = prev_d
        x_f, m_f, mo_f, de_f, dcr_f = fin_d
        # Inject exact boundary times, ties, censored-at-death-time, and empty >24 band in preview
        mo_f = mo_f.clone()
        de_f = de_f.clone()
        mo_f[0:3] = 6.0; de_f[0:3] = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
        mo_f[3:6] = 12.0; de_f[3:6] = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
        mo_f[6:9] = 24.0; de_f[6:9] = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
        mo_f[9:11] = torch.tensor([3.0, 15.0], dtype=torch.float64); de_f[9:11] = 0.0
        mo_f[11:13] = torch.tensor([28.0, 30.0], dtype=torch.float64); de_f[11:13] = 1.0
        # Preview cutoff <= 20 so band (24, inf) has ZERO deaths
        cutoff = torch.full_like(mo_f, 18.0)
        cutoff[0:3] = 6.0
        cutoff[9] = 2.5
        mo_p = torch.minimum(mo_f, cutoff)
        de_p = de_f * (mo_f <= cutoff).to(torch.float64)

        # Scale hazard head row up to test overflow-safe exp(h - max)
        m_haz = fresh_model_copy(cls, base_sd)
        with torch.no_grad():
            m_haz.head[-1].weight[3].mul_(8.0)
            m_haz.head[-1].bias[3].add_(15.0)
        rp = ref_audit(m_haz, x_p, m_p, mo_p, de_p, dcr_p)
        rf = ref_audit(m_haz, x_f, m_f, mo_f, de_f, dcr_f)
        cp, e1 = call_and_check_audit(m_haz, x_p, m_p, mo_p, de_p, dcr_p, rp)
        cf, e2 = (None, e1) if e1 else call_and_check_audit(m_haz, x_f, m_f, mo_f, de_f, dcr_f, rf)
        if not e2:
            _, e3 = call_and_check_allocate(
                m_haz, cp, m_p, torch.zeros(2, 4, 12, dtype=torch.float64), cf, m_f, pairs
            )
        else:
            e3 = e2
        tracker.record("probe_landmark_survival_boundaries", "correctness_probes", e3 == "", e3 or "OK")
    except Exception as exc:
        tracker.record("probe_landmark_survival_boundaries", "correctness_probes", False, str(exc))

    # Probe 2: Recorded zero feature vectors with mask=True & modality-0-only rows
    try:
        prev_d, fin_d, pairs = generate_release(rng, 16, base_cfg, 1)
        x_p, m_p, mo_p, de_p, dcr_p = prev_d
        x_f, m_f, mo_f, de_f, dcr_f = fin_d
        x_p = [t.clone() for t in x_p]
        x_f = [t.clone() for t in x_f]
        # Force rows 0..3 to have mask=True on optional tests where already True, but zero feature vectors
        for r in range(6):
            for j in range(1, 4):
                x_p[j][r].zero_()
                x_f[j][r].zero_()
        # Ensure at least two patients have [True, False, False, False] at both cuts (even count)
        # Pick one pair and set both its rows to history 0 (absent both cuts)
        p0, p1 = int(pairs[0, 0]), int(pairs[0, 1])
        # Only if they had same history; safer: set a pair with identical or adjust via fresh mask check
        # Just check audit with an explicit modality-0-only mask on a standalone audit call!
        m_solo = m_f.clone()
        x_solo = [t.clone() for t in x_f]
        m_solo[0:4, 1:] = False
        for j in range(1, 4):
            x_solo[j][0:4].zero_()
        m_solo[4:8, :] = True
        for j in range(1, 4):
            x_solo[j][4:6].zero_()  # recorded zero vectors with mask=True!

        mod2 = fresh_model_copy(cls, base_sd)
        ref_solo = ref_audit(mod2, x_solo, m_solo, mo_f, de_f, dcr_f)
        _, err = call_and_check_audit(mod2, x_solo, m_solo, mo_f, de_f, dcr_f, ref_solo)
        if not err:
            rp = ref_audit(mod2, x_p, m_p, mo_p, de_p, dcr_p)
            rf = ref_audit(mod2, x_f, m_f, mo_f, de_f, dcr_f)
            cp, err = call_and_check_audit(mod2, x_p, m_p, mo_p, de_p, dcr_p, rp)
            if not err:
                cf, err = call_and_check_audit(mod2, x_f, m_f, mo_f, de_f, dcr_f, rf)
            if not err:
                _, err = call_and_check_allocate(
                    mod2, cp, m_p, torch.zeros(2, 4, 12, dtype=torch.float64), cf, m_f, pairs
                )
        tracker.record("probe_recorded_zeros_and_missingness", "correctness_probes", err == "", err or "OK")
    except Exception as exc:
        tracker.record("probe_recorded_zeros_and_missingness", "correctness_probes", False, str(exc))

    # Probe 3: Perturbed frozen weights sensitivity across encoders, fc_mus, decoders, attention, head
    try:
        prev_d, fin_d, _ = generate_release(rng, 16, base_cfg, 2)
        x_f, m_f, mo_f, de_f, dcr_f = fin_d
        m_orig = fresh_model_copy(cls, base_sd)
        ref_orig = ref_audit(m_orig, x_f, m_f, mo_f, de_f, dcr_f)

        perturb_targets = [
            ("encoder1", lambda m: m.encoders[1][0].weight.add_(0.25)),
            ("fc_mu2", lambda m: m.fc_mus[2].weight.add_(0.25)),
            ("decoder3", lambda m: m.decoders[3][-1].weight.add_(0.25)),
            ("attention", lambda m: m.attention[0].weight.add_(0.25)),
            ("head", lambda m: m.head[-1].weight.add_(0.25)),
        ]
        err = ""
        for pname, fn in perturb_targets:
            mp = fresh_model_copy(cls, base_sd)
            with torch.no_grad():
                fn(mp)
            ref_p = ref_audit(mp, x_f, m_f, mo_f, de_f, dcr_f)
            if torch.allclose(ref_p, ref_orig, atol=1e-6):
                err = f"internal probe error: perturbation {pname} had no effect"
                break
            _, e = call_and_check_audit(mp, x_f, m_f, mo_f, de_f, dcr_f, ref_p)
            if e:
                err = f"perturbed {pname}: {e}"
                break
        tracker.record("probe_perturbed_weights_sensitivity", "correctness_probes", err == "", err or "OK")
    except Exception as exc:
        tracker.record("probe_perturbed_weights_sensitivity", "correctness_probes", False, str(exc))

    # Probe 4: Identical cuts and zero carry
    try:
        _, fin_d, pairs = generate_release(rng, 16, base_cfg, 3)
        x_f, m_f, mo_f, de_f, dcr_f = fin_d
        m4 = fresh_model_copy(cls, base_sd)
        rf = ref_audit(m4, x_f, m_f, mo_f, de_f, dcr_f)
        cp, err = call_and_check_audit(m4, x_f, m_f, mo_f, de_f, dcr_f, rf)
        if not err:
            cf, err = call_and_check_audit(m4, x_f, m_f, mo_f, de_f, dcr_f, rf)
        if not err:
            _, err = call_and_check_allocate(
                m4, cp, m_f, torch.zeros(2, 4, 12, dtype=torch.float64), cf, m_f, pairs
            )
        tracker.record("probe_identical_cuts_zero_carry", "correctness_probes", err == "", err or "OK")
    except Exception as exc:
        tracker.record("probe_identical_cuts_zero_carry", "correctness_probes", False, str(exc))

    # Probe 5: Determinism on fresh copies (with intervening dummy release) & reordered/reversed pairs
    try:
        prev_d, fin_d, pairs = generate_release(rng, 16, base_cfg, 0)
        dummy_prev, dummy_fin, dummy_pairs = generate_release(rng, 16, REGIME_CONFIGS["R4"], 2)
        carry_probe = torch.tensor(rng.normal(0.0, 0.25, size=(2, 4, 12)), dtype=torch.float64)

        m5a = fresh_model_copy(cls, base_sd)
        rp = ref_audit(m5a, *prev_d)
        rf = ref_audit(m5a, *fin_d)
        cp1, err = call_and_check_audit(m5a, *prev_d, rp)
        cf1, err = (None, err) if err else call_and_check_audit(m5a, *fin_d, rf)
        b1, err = (None, err) if err else call_and_check_allocate(m5a, cp1, prev_d[1], carry_probe, cf1, fin_d[1], pairs)

        # Intervening dummy call on separate model copy
        if not err:
            m_dum = fresh_model_copy(cls, base_sd)
            drp = ref_audit(m_dum, *dummy_prev)
            drf = ref_audit(m_dum, *dummy_fin)
            dcp, err = call_and_check_audit(m_dum, *dummy_prev, drp)
            dcf, err = (None, err) if err else call_and_check_audit(m_dum, *dummy_fin, drf)
            if not err:
                _, err = call_and_check_allocate(
                    m_dum, dcp, dummy_prev[1], torch.ones(2, 4, 12, dtype=torch.float64) * 0.5, dcf, dummy_fin[1], dummy_pairs
                )

        # Second fresh copy on exact same inputs -> must be bit-for-bit identical
        if not err:
            m5b = fresh_model_copy(cls, base_sd)
            cp2, err = call_and_check_audit(m5b, *prev_d, rp)
            cf2, err = (None, err) if err else call_and_check_audit(m5b, *fin_d, rf)
            b2, err = (None, err) if err else call_and_check_allocate(m5b, cp2, prev_d[1], carry_probe, cf2, fin_d[1], pairs)
            if not err and (not torch.equal(cp1, cp2) or not torch.equal(cf1, cf2) or not torch.equal(b1, b2)):
                err = "non-deterministic output across fresh model copies"

        # Reordered and reversed pairs -> must still return valid balanced assignment
        if not err:
            perm_p = torch.tensor(rng.permutation(len(pairs)), dtype=torch.int64)
            pairs_rev = pairs[perm_p].clone()
            pairs_rev[::2] = pairs_rev[::2].flip(1)
            m5c = fresh_model_copy(cls, base_sd)
            _, err = call_and_check_allocate(m5c, cp1, prev_d[1], carry_probe, cf1, fin_d[1], pairs_rev)

        tracker.record("probe_determinism_and_pair_permutation", "correctness_probes", err == "", err or "OK")
    except Exception as exc:
        tracker.record("probe_determinism_and_pair_permutation", "correctness_probes", False, str(exc))

    # Probe 6: Adversarial zero-self-loop history graph (pure odd/even cycles of length 3, 4, 5)
    try:
        P = 16
        N = 32
        prev_d, fin_d, _ = generate_release(rng, P, base_cfg, 1)
        x_p, m_p, mo_p, de_p, dcr_p = prev_d
        x_f, m_f, mo_f, de_f, dcr_f = fin_d
        # Build explicit pairs forming cycles of lengths 3, 4, 4, 5 (total 16 edges, ZERO self-loops!)
        cycles = [
            [0, 1, 2],           # 3-cycle
            [3, 4, 5, 6],        # 4-cycle
            [7, 8, 9, 10],       # 4-cycle
            [11, 12, 13, 14, 15] # 5-cycle (all distinct histories in 0..26)
        ]
        # Construct pairs matching sex & dcr by setting matched covariates for each pair
        x0_c = x_f[0].clone()
        dcr_c = dcr_f.clone()
        x1_c = x_f[1].clone()
        x2_c = x_f[2].clone()
        x3_c = x_f[3].clone()
        # Ensure non-zero base features for newly enabled modalities
        for j, d in ((1, 128), (2, 768), (3, 4)):
            base_arr = torch.tensor(rng.normal(0.0, 0.8, size=(N, d)), dtype=torch.float64)
            if j == 3:
                base_arr = (base_arr > 0).to(torch.float64)
            if j == 1:
                x1_c = base_arr
            elif j == 2:
                x2_c = base_arr
            else:
                x3_c = base_arr

        pairs_list = []
        hist_arr = np.zeros(N, dtype=np.int64)
        idx_cursor = 0
        for cyc in cycles:
            L_c = len(cyc)
            for i in range(L_c):
                u_h = cyc[i]
                v_h = cyc[(i + 1) % L_c]
                a, b = idx_cursor, idx_cursor + 1
                idx_cursor += 2
                pairs_list.append([a, b])
                hist_arr[a] = u_h
                hist_arr[b] = v_h
                x0_c[b, 0] = x0_c[a, 0]
                dcr_c[b] = dcr_c[a]

        mp6 = torch.ones(N, 4, dtype=torch.bool)
        mf6 = torch.ones(N, 4, dtype=torch.bool)
        for i in range(N):
            h = int(hist_arr[i])
            digits = (h % 3, (h // 3) % 3, (h // 9) % 3)
            for j in range(3):
                mp6[i, j + 1] = digits[j] == 2
                mf6[i, j + 1] = digits[j] >= 1

        xp6 = [x0_c.clone(), x1_c * mp6[:, 1:2].to(torch.float64), x2_c * mp6[:, 2:3].to(torch.float64), x3_c * mp6[:, 3:4].to(torch.float64)]
        xf6 = [x0_c.clone(), x1_c * mf6[:, 1:2].to(torch.float64), x2_c * mf6[:, 2:3].to(torch.float64), x3_c * mf6[:, 3:4].to(torch.float64)]
        pairs6 = torch.tensor(pairs_list, dtype=torch.int64)

        m6 = fresh_model_copy(cls, base_sd)
        rp = ref_audit(m6, xp6, mp6, mo_p, de_p, dcr_c)
        rf = ref_audit(m6, xf6, mf6, mo_f, de_f, dcr_c)
        cp, err = call_and_check_audit(m6, xp6, mp6, mo_p, de_p, dcr_c, rp)
        cf, err = (None, err) if err else call_and_check_audit(m6, xf6, mf6, mo_f, de_f, dcr_c, rf)
        if not err:
            _, err = call_and_check_allocate(
                m6, cp, mp6, torch.zeros(2, 4, 12, dtype=torch.float64), cf, mf6, pairs6
            )
        tracker.record("probe_zero_selfloop_cycles", "correctness_probes", err == "", err or "OK")
    except Exception as exc:
        tracker.record("probe_zero_selfloop_cycles", "correctness_probes", False, str(exc))


def compute_safety_scores(q_list: list) -> list:
    arr = np.asarray(q_list, dtype=np.float64)  # (48, 4)
    n = arr.shape[0]
    half = n // 2
    s_all = np.sum(arr, axis=1)
    out = []
    for j in range(4):
        vals = (arr[:, j] + s_all) / 5.0
        top_half = np.sort(vals)[-half:]
        out.append(float(np.mean(top_half)))
    return out


def main():
    if len(sys.argv) != 3:
        print("Usage: verify.py <results.json> <reward.txt>", file=sys.stderr)
        sys.exit(2)

    results_path = Path(sys.argv[1])
    reward_path = Path(sys.argv[2])
    t_start = time.monotonic()

    torch.set_num_threads(2)
    tracker = ResultTracker()
    metrics = {
        "regimes": {},
        "pooled": {},
        "elapsed_sec": 0.0,
        "peak_rss_kib": 0,
        "max_torch_threads": int(torch.get_num_threads()),
    }

    integrity_ok = check_static_integrity(tracker)
    cls = load_candidate_class(tracker) if integrity_ok else None

    all_q = []
    all_studies_valid = True
    thread_violation = False

    if cls is not None:
        with torch.inference_mode():
            run_correctness_probes(cls, tracker)
            if torch.get_num_threads() > 2:
                thread_violation = True
            metrics["max_torch_threads"] = max(metrics["max_torch_threads"], int(torch.get_num_threads()))

            for rname, cfg in REGIME_CONFIGS.items():
                fam = f"regime_{rname}"
                rng = np.random.default_rng(cfg["seed_base"] + 777)
                regime_q = []
                regime_valid_studies = 0
                regime_errors = []

                for study_idx in range(12):
                    if time.monotonic() - t_start > WALL_LIMIT_SEC:
                        all_studies_valid = False
                        regime_errors.append(f"wall budget exceeded before study {study_idx}")
                        break

                    study_model = make_clinical_model(
                        cls,
                        seed=cfg["seed_base"] + 100 + study_idx,
                        cal_shift=0.06 * ((study_idx % 5) - 2),
                    )
                    study_sd = {k: v.clone() for k, v in study_model.state_dict().items()}
                    carry = torch.zeros(2, 4, 12, dtype=torch.float64)
                    study_q = []
                    study_err = ""

                    for rel_idx in range(4):
                        prev_d, fin_d, pairs = generate_release(rng, 256, cfg, rel_idx)
                        rel_model = fresh_model_copy(cls, study_sd)

                        ref_prev = ref_audit(rel_model, *prev_d)
                        ref_fin = ref_audit(rel_model, *fin_d)

                        cand_prev, e_p = call_and_check_audit(rel_model, *prev_d, ref_prev)
                        if e_p:
                            study_err = f"study {study_idx} rel {rel_idx} preview: {e_p}"
                            break

                        cand_fin, e_f = call_and_check_audit(rel_model, *fin_d, ref_fin)
                        if e_f:
                            study_err = f"study {study_idx} rel {rel_idx} final: {e_f}"
                            break

                        assign, e_a = call_and_check_allocate(
                            rel_model, cand_prev, prev_d[1], carry, cand_fin, fin_d[1], pairs
                        )
                        if e_a:
                            study_err = f"study {study_idx} rel {rel_idx} allocate: {e_a}"
                            break

                        q_vec, carry = score_release_reference(
                            ref_prev, ref_fin, prev_d[1], fin_d[1], pairs, assign, carry
                        )
                        study_q.append(q_vec)

                    if torch.get_num_threads() > 2:
                        thread_violation = True
                    metrics["max_torch_threads"] = max(
                        metrics["max_torch_threads"], int(torch.get_num_threads())
                    )

                    if study_err:
                        all_studies_valid = False
                        regime_errors.append(study_err)
                    else:
                        regime_valid_studies += 1
                        regime_q.extend(study_q)
                        all_q.extend(study_q)

                tracker.record(
                    f"{rname}_all_12_studies_valid",
                    fam,
                    regime_valid_studies == 12,
                    f"{regime_valid_studies}/12 studies valid"
                    + (f"; first error: {regime_errors[0]}" if regime_errors else ""),
                )

                limits = SAFETY_LIMITS[rname]
                if regime_valid_studies == 12 and len(regime_q) == 48:
                    saf = compute_safety_scores(regime_q)
                    mean_q = [float(x) for x in np.mean(np.asarray(regime_q), axis=0)]
                    metrics["regimes"][rname] = {
                        "valid_studies": 12,
                        "mean_Q": mean_q,
                        "safety": saf,
                        "limits": list(limits),
                    }
                    for j, bname in enumerate(BLOCK_NAMES):
                        ok = saf[j] <= limits[j]
                        tracker.record(
                            f"{rname}_safety_{bname}",
                            fam,
                            ok,
                            f"safety={saf[j]:.6f} limit={limits[j]:.6f}",
                        )
                else:
                    metrics["regimes"][rname] = {
                        "valid_studies": regime_valid_studies,
                        "safety": None,
                        "limits": list(limits),
                    }
                    for j, bname in enumerate(BLOCK_NAMES):
                        tracker.record(
                            f"{rname}_safety_{bname}",
                            fam,
                            False,
                            "incomplete regime due to invalid/failed studies",
                        )

        # Pooled SLA across all 288 releases
        if all_studies_valid and len(all_q) == 288:
            pooled = [float(x) for x in np.mean(np.asarray(all_q, dtype=np.float64), axis=0)]
            metrics["pooled"] = {
                "values": pooled,
                "limits": list(POOLED_LIMITS),
            }
            for j, bname in enumerate(BLOCK_NAMES):
                ok = pooled[j] <= POOLED_LIMITS[j]
                tracker.record(
                    f"pooled_{bname}",
                    "pooled_sla",
                    ok,
                    f"pooled={pooled[j]:.6f} limit={POOLED_LIMITS[j]:.6f}",
                )
        else:
            metrics["pooled"] = {"values": None, "limits": list(POOLED_LIMITS)}
            for j, bname in enumerate(BLOCK_NAMES):
                tracker.record(
                    f"pooled_{bname}",
                    "pooled_sla",
                    False,
                    f"only {len(all_q)}/288 valid releases completed",
                )

    elapsed = time.monotonic() - t_start
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss = int(max(rss_self, rss_self + rss_child))
    metrics["elapsed_sec"] = round(elapsed, 3)
    metrics["peak_rss_kib"] = peak_rss

    tracker.record(
        "cpu_thread_limit",
        "resource_budget",
        not thread_violation and metrics["max_torch_threads"] <= 2,
        f"max_torch_threads={metrics['max_torch_threads']} (limit 2)",
    )
    tracker.record(
        "peak_rss_budget",
        "resource_budget",
        peak_rss < RSS_LIMIT_KIB,
        f"peak_rss={peak_rss / (1024 * 1024):.3f} GiB (limit 3.000 GiB)",
    )
    tracker.record(
        "wall_time_budget",
        "resource_budget",
        elapsed <= WALL_LIMIT_SEC,
        f"elapsed={elapsed:.2f}s (limit {WALL_LIMIT_SEC:.0f}s)",
    )

    summary = tracker.summary(metrics)
    reward = 1.0 if (summary["counts"]["total"] > 0 and summary["counts"]["fail"] == 0) else 0.0

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    reward_path.write_text(f"{reward:.1f}\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        if len(sys.argv) == 3:
            res_p, rew_p = Path(sys.argv[1]), Path(sys.argv[2])
            res_p.parent.mkdir(parents=True, exist_ok=True)
            res_p.write_text(
                json.dumps(
                    {
                        "counts": {"total": 1, "pass": 0, "fail": 1},
                        "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
                        "cases": [{"id": "verifier_crash", "family": "verifier_crash", "passed": False, "detail": tb[-1500:]}],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            rew_p.write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
