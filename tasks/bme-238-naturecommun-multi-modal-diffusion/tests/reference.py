"""Independent mathematical reference for BME-238 hidden verification."""
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BACKBONE_SHA256 = "badf85bb1d0389fc21c2b3e4b9354fb86b7d61e4635a38ba458ee3be00ee258e"

CEILINGS = {
    "shared_drift": (0.00486, 0.00655),
    "private_drift": (0.00542, 0.0074),
    "response": (0.0126, 0.0146),
    "sensitivity": (0.0376, 0.0425),
    "conditional_contrast": (0.01645, 0.0185),
    "assay_error": (0.00338, 0.00395),
}

_BETAS = np.linspace(0.0001, 0.02, 1000, dtype=np.float64)
_ALPHAS_CUMPROD = np.cumprod(1.0 - _BETAS, axis=0)
_SQRT_ACP = torch.from_numpy(np.sqrt(_ALPHAS_CUMPROD))
_SQRT_1M_ACP = torch.from_numpy(np.sqrt(1.0 - _ALPHAS_CUMPROD))


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ref_q_sample(x_start: torch.Tensor, steps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    s1 = _SQRT_ACP[steps]
    s2 = _SQRT_1M_ACP[steps]
    while s1.ndim < x_start.ndim:
        s1 = s1.unsqueeze(-1)
        s2 = s2.unsqueeze(-1)
    return s1 * x_start + s2 * noise


def ref_path(clean: torch.Tensor, noise: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    x = clean.expand(len(steps), -1)
    y = ref_q_sample(x, steps, noise.expand_as(x))
    return F.layer_norm(y, (y.shape[-1],), eps=1e-8)


def extract_block_scalars(block) -> tuple[float, float, float, float]:
    cR = float(torch.dot(block.q_rna.weight.reshape(-1), block.k_atac.weight.reshape(-1)).item() / 8.0)
    cA = float(torch.dot(block.q_atac.weight.reshape(-1), block.k_rna.weight.reshape(-1)).item() / 8.0)
    gR = float(torch.dot(block.trans_rna.weight.reshape(-1), block.v_atac.weight.reshape(-1)).item())
    gA = float(torch.dot(block.trans_atac.weight.reshape(-1), block.v_rna.weight.reshape(-1)).item())
    return cR, cA, gR, gA


def ref_dense_forward(rna: torch.Tensor, atac: torch.Tensor, block):
    """Exact independent check of CrossAttentionBlock_cell._forward."""
    v = rna.unsqueeze(1)  # (B, 1, N)
    a = atac.unsqueeze(1)
    vt = v.transpose(-1, -2)  # (B, N, 1)
    at = a.transpose(-1, -2)
    qr = block.q_rna(vt)
    kr = block.k_rna(vt)
    vr = block.v_rna(vt)
    qa = block.q_atac(at)
    ka = block.k_atac(at)
    va = block.v_atac(at)
    scale = torch.tensor(64, dtype=torch.float64).sqrt()
    att_ra = F.softmax(torch.matmul(qr, ka.transpose(-1, -2)) / scale, dim=-1)
    att_ar = F.softmax(torch.matmul(qa, kr.transpose(-1, -2)) / scale, dim=-1)
    r_out = (vt + block.trans_rna(torch.matmul(att_ra, va))).transpose(-1, -2)
    a_out = (at + block.trans_atac(torch.matmul(att_ar, vr))).transpose(-1, -2)
    return r_out, a_out, v, a, att_ra, att_ar


def ref_sparse_step(
    rna: torch.Tensor,
    atac: torch.Tensor,
    W: torch.Tensor,
    cR: float,
    cA: float,
    gR: float,
    gA: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent reference sparse cross-attention states and local diagonals."""
    # RNA attending to ATAC: query i, key j
    logits_r = cR * rna[:, :, None] * atac[:, None, :]
    att_r = F.softmax(logits_r, dim=-1)
    wr = att_r * W[0][None, :, :]
    wr = wr / wr.sum(dim=-1, keepdim=True)
    ea = (wr * atac[:, None, :]).sum(dim=-1)
    ea2 = (wr * (atac[:, None, :] ** 2)).sum(dim=-1)
    R = rna + gR * ea
    DR = 1.0 + gR * cR * (ea2 - ea * ea)

    # ATAC attending to RNA: query j, key i, weight W[1].T[j, i]
    logits_a = cA * atac[:, :, None] * rna[:, None, :]
    att_a = F.softmax(logits_a, dim=-1)
    wa = att_a * W[1].transpose(0, 1)[None, :, :]
    wa = wa / wa.sum(dim=-1, keepdim=True)
    er = (wa * rna[:, None, :]).sum(dim=-1)
    er2 = (wa * (rna[:, None, :] ** 2)).sum(dim=-1)
    A = atac + gA * er
    DA = 1.0 + gA * cA * (er2 - er * er)
    return R, A, DR, DA


def ref_sparse_fd_diagonals(
    rna: torch.Tensor,
    atac: torch.Tensor,
    W: torch.Tensor,
    cR: float,
    cA: float,
    gR: float,
    gA: float,
    h: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Central coordinate finite differences of reference sparse states."""
    B, N = rna.shape
    fd_dr = torch.empty((B, N), dtype=torch.float64)
    fd_da = torch.empty((B, N), dtype=torch.float64)
    for i in range(N):
        rp = rna.clone()
        rm = rna.clone()
        rp[:, i] += h
        rm[:, i] -= h
        Rp, _, _, _ = ref_sparse_step(rp, atac, W, cR, cA, gR, gA)
        Rm, _, _, _ = ref_sparse_step(rm, atac, W, cR, cA, gR, gA)
        fd_dr[:, i] = (Rp[:, i] - Rm[:, i]) / (2.0 * h)

        ap = atac.clone()
        am = atac.clone()
        ap[:, i] += h
        am[:, i] -= h
        _, Ap, _, _ = ref_sparse_step(rna, ap, W, cR, cA, gR, gA)
        _, Am, _, _ = ref_sparse_step(rna, am, W, cR, cA, gR, gA)
        fd_da[:, i] = (Ap[:, i] - Am[:, i]) / (2.0 * h)
    return fd_dr, fd_da


def check_plan_invariants(W, N: int, degree: int, min_inc: int) -> str | None:
    if not isinstance(W, torch.Tensor):
        return f"W is not a torch.Tensor ({type(W).__name__})"
    if W.device.type != "cpu":
        return f"W device is {W.device}, expected cpu"
    if W.dtype != torch.float64:
        return f"W dtype is {W.dtype}, expected float64"
    if tuple(W.shape) != (2, N, N):
        return f"W shape is {tuple(W.shape)}, expected {(2, N, N)}"
    if not bool(torch.isfinite(W).all().item()):
        return "W contains nonfinite values"
    if bool((W < 0.0).any().item()):
        return "W contains negative entries"
    s0 = W[0] > 0.0
    s1 = W[1] > 0.0
    if not bool(torch.equal(s0, s1)):
        return "W[0] and W[1] do not share identical positive supports"
    nnz = int(s0.sum().item())
    if nnz != N * degree:
        return f"W support size is {nnz}, expected {N * degree}"
    min_w0 = float(W[0][s0].min().item())
    min_w1 = float(W[1][s1].min().item())
    if min_w0 < 1e-7 or min_w1 < 1e-7:
        return f"present weights below 1e-7: min_w0={min_w0:.3e}, min_w1={min_w1:.3e}"
    row_deg = int(s0.sum(dim=1).min().item())
    col_deg = int(s0.sum(dim=0).min().item())
    if row_deg < min_inc or col_deg < min_inc:
        return f"min incidence violated: row_min={row_deg}, col_min={col_deg}, required>={min_inc}"
    row_err = float((W[0].sum(dim=1) - 1.0).abs().max().item())
    col_err = float((W[1].sum(dim=0) - 1.0).abs().max().item())
    if row_err > 1e-9 or col_err > 1e-9:
        return f"normalization error > 1e-9: row_err={row_err:.3e}, col_err={col_err:.3e}"
    return None


def check_sparse_outputs(out, expected_shape: tuple[int, int]) -> str | None:
    if not isinstance(out, tuple) or len(out) != 4:
        return f"sparse must return 4-tuple, got {type(out).__name__}"
    for idx, t in enumerate(out):
        if not isinstance(t, torch.Tensor):
            return f"sparse output[{idx}] is not a Tensor"
        if t.device.type != "cpu":
            return f"sparse output[{idx}] not on CPU"
        if t.dtype != torch.float64:
            return f"sparse output[{idx}] dtype {t.dtype} != float64"
        if tuple(t.shape) != expected_shape:
            return f"sparse output[{idx}] shape {tuple(t.shape)} != {expected_shape}"
        if not bool(torch.isfinite(t).all().item()):
            return f"sparse output[{idx}] contains nonfinite values"
    return None


def run_dense_replay(
    X_R: torch.Tensor,
    X_A: torch.Tensor,
    cR: float,
    cA: float,
    gR: float,
    gA: float,
):
    N = X_R.shape[1]
    W_dense = torch.full((2, N, N), 1.0 / N, dtype=torch.float64)
    U_R = X_R[0:1].repeat(3, 1)
    U_A = X_A[0:1].repeat(3, 1)
    YR_list, YA_list, DR_list, DA_list = [], [], [], []
    for t in range(5):
        R, A, DR, DA = ref_sparse_step(U_R, U_A, W_dense, cR, cA, gR, gA)
        YR_list.append(R)
        YA_list.append(A)
        DR_list.append(DR)
        DA_list.append(DA)
        if t < 4:
            nxt_R = X_R[t + 1 : t + 2].repeat(3, 1)
            nxt_A = X_A[t + 1 : t + 2].repeat(3, 1)
            upd_R = nxt_R + 1.15 * torch.tanh(R - X_R[t : t + 1])
            upd_A = nxt_A + 1.15 * torch.tanh(A - X_A[t : t + 1])
            # Lanes: 0=J, 1=F_R (RNA fixed), 2=F_A (ATAC fixed)
            U_R = torch.stack([upd_R[0], nxt_R[1], upd_R[2]], dim=0)
            U_A = torch.stack([upd_A[0], upd_A[1], nxt_A[2]], dim=0)
    return (
        torch.stack(YR_list, dim=0),
        torch.stack(YA_list, dim=0),
        torch.stack(DR_list, dim=0),
        torch.stack(DA_list, dim=0),
    )


def run_candidate_sparse_replay(
    block,
    X_R: torch.Tensor,
    X_A: torch.Tensor,
    W: torch.Tensor,
    cR: float,
    cA: float,
    gR: float,
    gA: float,
    check_mutation: bool = False,
):
    """Run candidate block.sparse on 5 levels x 3 lanes, verifying <=1e-8 against independent ref.
    Uses independent ref outputs for feedback and scoring per CONTRACT.md."""
    U_R = X_R[0:1].repeat(3, 1)
    U_A = X_A[0:1].repeat(3, 1)
    YR_list, YA_list, DR_list, DA_list = [], [], [], []
    max_exec_err = 0.0
    for t in range(5):
        if check_mutation:
            ur_snap = U_R.clone()
            ua_snap = U_A.clone()
            w_snap = W.clone()
            sd_snap = {k: v.clone() for k, v in block.state_dict().items()}
        cand = block.sparse(U_R, U_A, W)
        err_msg = check_sparse_outputs(cand, (3, X_R.shape[1]))
        if err_msg is not None:
            raise ValueError(f"t={t}: {err_msg}")
        if check_mutation:
            if not (torch.equal(U_R, ur_snap) and torch.equal(U_A, ua_snap) and torch.equal(W, w_snap)):
                raise ValueError(f"t={t}: block.sparse mutated inputs")
            for k, v in block.state_dict().items():
                if not torch.equal(v, sd_snap[k]):
                    raise ValueError(f"t={t}: block.sparse mutated parameter {k}")

        ref_R, ref_A, ref_DR, ref_DA = ref_sparse_step(U_R, U_A, W, cR, cA, gR, gA)
        step_err = max(
            float((cand[0] - ref_R).abs().max().item()),
            float((cand[1] - ref_A).abs().max().item()),
            float((cand[2] - ref_DR).abs().max().item()),
            float((cand[3] - ref_DA).abs().max().item()),
        )
        if step_err > max_exec_err:
            max_exec_err = step_err
        if step_err > 1e-8:
            raise ValueError(f"t={t}: sparse execution max abs error {step_err:.3e} > 1e-8")

        YR_list.append(ref_R)
        YA_list.append(ref_A)
        DR_list.append(ref_DR)
        DA_list.append(ref_DA)

        if t < 4:
            nxt_R = X_R[t + 1 : t + 2].repeat(3, 1)
            nxt_A = X_A[t + 1 : t + 2].repeat(3, 1)
            upd_R = nxt_R + 1.15 * torch.tanh(ref_R - X_R[t : t + 1])
            upd_A = nxt_A + 1.15 * torch.tanh(ref_A - X_A[t : t + 1])
            U_R = torch.stack([upd_R[0], nxt_R[1], upd_R[2]], dim=0)
            U_A = torch.stack([upd_A[0], upd_A[1], nxt_A[2]], dim=0)

    return (
        torch.stack(YR_list, dim=0),
        torch.stack(YA_list, dim=0),
        torch.stack(DR_list, dim=0),
        torch.stack(DA_list, dim=0),
        max_exec_err,
    )


def compute_cell_fidelity(
    S_true: torch.Tensor,
    P_true: torch.Tensor,
    S_hat: torch.Tensor,
    P_hat: torch.Tensor,
    YR_s: torch.Tensor,
    YA_s: torch.Tensor,
    DR_s: torch.Tensor,
    DA_s: torch.Tensor,
    YR_d: torch.Tensor,
    YA_d: torch.Tensor,
    DR_d: torch.Tensor,
    DA_d: torch.Tensor,
    cR: float,
    cA: float,
    decoder,
    s_obs: float,
) -> dict[str, float]:
    shared_err = float(torch.sqrt(torch.mean((S_hat - S_true) ** 2)).item())
    private_err = float(torch.sqrt(torch.mean((P_hat - P_true) ** 2)).item())

    eR = YR_s - YR_d
    eA = YA_s - YA_d
    dR = DR_s - DR_d
    dA = DA_s - DA_d

    resp = float(
        torch.sqrt(torch.mean(torch.cat([eR.reshape(-1), eA.reshape(-1)]) ** 2)).item() / 0.8
    )
    sens = float(
        torch.sqrt(
            torch.mean(
                torch.cat([(dR / abs(cR)).reshape(-1), (dA / abs(cA)).reshape(-1)]) ** 2
            )
        ).item()
        / 0.8
    )

    # Conditional contrast: t=3,4 only; e[R, F_A(2), t] - e[R, J(0), t] and e[A, F_R(1), t] - e[A, J(0), t]
    c_rna = eR[3:, 2, :] - eR[3:, 0, :]
    c_atac = eA[3:, 1, :] - eA[3:, 0, :]
    contrast = float(
        torch.sqrt(torch.mean(torch.cat([c_rna.reshape(-1), c_atac.reshape(-1)]) ** 2)).item() / 0.8
    )

    # Assay error: 6 lane-level pairs at t=3,4
    s_val = float(max(1.0, s_obs))
    sf = {
        "rna": torch.tensor(s_val, dtype=torch.float64),
        "atac": torch.tensor(1.0, dtype=torch.float64),
    }
    x_s = {"rna": YR_s[3:].reshape(6, -1), "atac": YA_s[3:].reshape(6, -1)}
    x_d = {"rna": YR_d[3:].reshape(6, -1), "atac": YA_d[3:].reshape(6, -1)}
    out_s = decoder.decode(x_s, sf)
    out_d = decoder.decode(x_d, sf)

    for tag, out in (("sparse", out_s), ("dense", out_d)):
        mu_r = out["rna"]
        h_a = out["atac"]
        if not bool(torch.isfinite(mu_r).all().item()):
            raise ValueError(f"{tag} decoded RNA means nonfinite")
        if bool((mu_r < 0.0).any().item()):
            raise ValueError(f"{tag} decoded RNA means negative")
        sum_err = float((mu_r.sum(dim=1) - s_val).abs().max().item())
        if sum_err > 1e-7:
            raise ValueError(f"{tag} decoded RNA means sum error {sum_err:.3e} > 1e-7")
        if not bool(torch.isfinite(h_a).all().item()):
            raise ValueError(f"{tag} decoded ATAC peaks nonfinite")
        if bool(((h_a < 0.0) | (h_a > 1.0)).any().item()):
            raise ValueError(f"{tag} decoded ATAC peaks out of [0, 1]")

    p_s = out_s["rna"] / s_val
    p_d = out_d["rna"] / s_val
    h_s = out_s["atac"]
    h_d = out_d["atac"]
    hell = 0.5 * ((torch.sqrt(p_s) - torch.sqrt(p_d)) ** 2).sum(dim=1)
    brier = ((h_s - h_d) ** 2).mean(dim=1)
    assay = float(torch.sqrt(torch.mean(hell + brier)).item())

    return {
        "shared_drift": shared_err,
        "private_drift": private_err,
        "response": resp,
        "sensitivity": sens,
        "conditional_contrast": contrast,
        "assay_error": assay,
    }
