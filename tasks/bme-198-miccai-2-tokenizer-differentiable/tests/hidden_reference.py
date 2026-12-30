"""Independent reference implementation of the multiphase CT memory contract.

Strictly derived from CONTRACT.md without trusting runtime-mutated workspace modules.
"""
import hashlib
import math
from pathlib import Path
import torch
import torch.nn.functional as F

MARKER = b"# === Extension point ===\n"

EXPECTED_FULL_SHA256 = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "rma.py": "5e2a371426bb5e206834d407d0500b94af8dc1defb53c37962960ef5bdcc414c",
    "reader.py": "3d59d353c6ffefddef386559f7061d0b9d2738766dea25562612f8eb0b5d399b",
}

EXPECTED_PREFIX_SHA256 = {
    "svr.py": ("1473cc25a186eb1e62fbdcde901009919280fea97b6825127e13efe6536d674c", 4794),
    "tta.py": ("4b1de6635e43d5e211ece27d0be4cdbc2a11f4f2787a77afac2aed3809e123fc", 2437),
}

CONSERVATION_TOL = 2e-8
INTERLEAVE_TOL = 1e-12
PSD_ASYM_TOL = 1e-10
PSD_EIG_TOL = -1e-10
GRAD_ATOL = 2e-9
GRAD_RTOL = 2e-8

QUALITY_LIMITS = {
    "log_evidence": {"pooled": 0.00578, "worst": 0.00668},
    "location": {"pooled": 0.00744, "worst": 0.00860},
    "attenuation_windows": {"pooled": 0.00484, "worst": 0.00557},
    "query_sensitivity": {"pooled": 0.00770, "worst": 0.00890},
    "enhancement_curve": {"pooled": 0.00228, "worst": 0.00259},
}


def check_workspace_file_integrity(workspace_root: Path):
    """Verify untouched immutable files and exact prefix bytes through the marker."""
    codec_dir = workspace_root / "codec"
    failures = []
    for fname, expected_sha in EXPECTED_FULL_SHA256.items():
        fpath = codec_dir / fname
        if not fpath.is_file():
            failures.append(f"Missing immutable file codec/{fname}")
            continue
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            failures.append(f"Modified immutable file codec/{fname}: got {actual_sha}, expected {expected_sha}")

    for fname, (expected_sha, expected_len) in EXPECTED_PREFIX_SHA256.items():
        fpath = codec_dir / fname
        if not fpath.is_file():
            failures.append(f"Missing extension file codec/{fname}")
            continue
        raw = fpath.read_bytes()
        idx = raw.find(MARKER)
        if idx < 0:
            failures.append(f"Missing marker in codec/{fname}")
            continue
        prefix = raw[: idx + len(MARKER)]
        actual_sha = hashlib.sha256(prefix).hexdigest()
        if len(prefix) != expected_len or actual_sha != expected_sha:
            failures.append(
                f"Modified immutable prefix in codec/{fname}: len={len(prefix)} (exp {expected_len}), "
                f"sha={actual_sha} (exp {expected_sha})"
            )
    return failures


def _relative_attention_1d(seq: torch.Tensor, width: float) -> torch.Tensor:
    """Identity-projection single-head relative attention with Gaussian offset bias."""
    # seq: [B, S, 8]
    S = seq.shape[1]
    scale = math.sqrt(8.0)
    scores = torch.matmul(seq, seq.transpose(-2, -1)) / scale  # [B, S, S]
    pos = torch.arange(S, dtype=seq.dtype, device=seq.device)
    rel = pos[None, :] - pos[:, None]  # key - query
    bias = -0.5 * (rel / width) ** 2
    attn = torch.softmax(scores + bias[None, :, :], dim=-1)
    return torch.matmul(attn, seq)


def ref_patches(hu: torch.Tensor, spacing: tuple) -> torch.Tensor:
    """Independent reference implementation of reader.patches per CONTRACT.md."""
    T, H, W = hu.shape
    z = torch.linspace(-1.0, 1.0, T, dtype=torch.float64)
    y = torch.linspace(-1.0, 1.0, H, dtype=torch.float64)
    x = torch.linspace(-1.0, 1.0, W, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")

    def window(c: float, w: float) -> torch.Tensor:
        return ((hu - c) / w + 0.5).clamp(0.0, 1.0)

    feats = torch.stack(
        [
            xx,
            yy,
            zz,
            hu.clamp(-1000.0, 1500.0) / 1000.0,
            window(-550.0, 900.0),
            window(50.0, 340.0),
            window(400.0, 1400.0),
            window(100.0, 140.0),
        ],
        dim=-1,
    )
    # 4x4 non-overlapping average pooling starting at upper-left
    x0 = feats.view(T, H // 4, 4, W // 4, 4, 8).mean(dim=(2, 4)).reshape(1, T, -1, 8)
    N = x0.shape[2]
    # Spatial attention on flattened slice [T, N, 8]
    sp = _relative_attention_1d(x0.view(T, N, 8), 0.74).view(1, T, N, 8)
    # Temporal attention across slices at corresponding patch index [N, T, 8]
    tm = _relative_attention_1d(sp.permute(0, 2, 1, 3).contiguous().view(N, T, 8), 3.2 / float(spacing[0]))
    ctx = tm.view(1, N, T, 8).permute(0, 2, 1, 3).contiguous()
    return (0.73 * x0 + 0.27 * ctx).detach().contiguous()


def ref_peak_hold(v: torch.Tensor) -> torch.Tensor:
    base = v[0, :, 3]
    high = pool = base.new_zeros(base.shape)
    available = torch.ones_like(base)
    out = []
    for phase, (fraction, duration) in enumerate([(0,0), (.45,3), (.6,5), (.85,9)]):
        excess = v[phase,:,3] - base
        high = torch.where(high >= excess, high, excess)
        pool = (1-fraction)*pool + fraction*excess.relu()
        available = available / (1 + duration*pool)
        bound = 1 - available
        frame = v[phase].clone()
        frame[:,3] += 1.4*high + .4*bound
        frame[:,6] = bound
        out.append(frame)
    return torch.stack(out)


def ref_series_pack(
    x: torch.Tensor,
    field: torch.Tensor,
    masses: torch.Tensor,
    gates: torch.Tensor,
):
    """Independent differentiable implementation of reader.series_pack.

    Returns (emitted [4, 42, 8], prior [M, 42], v_fine_raw [4, 24, 8], b_fine [24]).
    """
    X = x.reshape(4, -1, 8)  # [4, P, 8]
    P = X.shape[1]
    saliency = torch.logsumexp(field.reshape(24, 4, P), dim=1)  # [24, P]
    keep = torch.argsort(saliency, dim=1, descending=True, stable=True)[:, :2]  # [24, 2]
    top2_sal = saliency.gather(1, keep)  # [24, 2]
    top2_w = torch.softmax(top2_sal, dim=1)  # [24, 2]

    # Gather X at the two selected tracks per slot: [4, 24, 2, 8]
    idx_flat = keep.reshape(-1)  # [48]
    X_sel = X[:, idx_flat, :].reshape(4, 24, 2, 8)
    v_fine = (top2_w[None, :, :, None] * X_sel).sum(dim=2)  # [4, 24, 8]

    # Disjoint pair and quartet arithmetic means BEFORE peak_hold
    v_pair = 0.5 * (v_fine[:, 0::2, :] + v_fine[:, 1::2, :])  # [4, 12, 8]
    v_quad = 0.25 * (
        v_fine[:, 0::4, :] + v_fine[:, 1::4, :] + v_fine[:, 2::4, :] + v_fine[:, 3::4, :]
    )  # [4, 6, 8]
    v_raw = torch.cat([v_fine, v_pair, v_quad], dim=1)  # [4, 42, 8]
    emitted = ref_peak_hold(v_raw)

    b_fine = torch.softmax(masses[0:24], dim=0)
    b_pair = torch.softmax(masses[24:36], dim=0)
    b_quad = torch.softmax(masses[36:42], dim=0)
    prior = torch.cat(
        [
            gates[:, 0:1] * b_fine[None, :],
            gates[:, 1:2] * b_pair[None, :],
            gates[:, 2:3] * b_quad[None, :],
        ],
        dim=1,
    )
    return emitted, prior, v_fine, b_fine


def ref_response(values: torch.Tensor, questions: torch.Tensor, prior: torch.Tensor):
    """Independent exact differentiable readout (z, y, j) with centered covariance."""
    D = values[0]  # [R, 8]
    u = torch.matmul(questions, D[:, :4].T) + torch.log(prior)  # [M, R]
    z = torch.logsumexp(u, dim=-1)  # [M]
    w = torch.exp(u - z[:, None])  # [M, R]
    y = torch.matmul(w, D)  # [M, 8]
    diff = D[None, :, :] - y[:, None, :]  # [M, R, 8]
    j = torch.einsum("mr,mrc,mrd->mcd", w, diff, diff[:, :, :4])  # [M, 8, 4]
    return z, y, j


def ref_dense_target(x: torch.Tensor, questions: torch.Tensor):
    """Compute exact dense target (z, y, j) over all P tracks across 4 phases."""
    raw = x.reshape(4, -1, 8)
    P = raw.shape[1]
    M = questions.shape[0]
    emitted = ref_peak_hold(raw)
    prior = torch.full((M, P), 1.0 / P, dtype=torch.float64)
    zs, ys, js = [], [], []
    for p in range(4):
        z, y, j = ref_response(emitted[p : p + 1], questions, prior)
        zs.append(z)
        ys.append(y)
        js.append(j)
    return torch.stack(zs, dim=0), torch.stack(ys, dim=0), torch.stack(js, dim=0)


def check_tensor_contract(t, expected_shape, name, lo=None, hi=None):
    """Validate dense strided finite CPU float64 tensor contract and optional range."""
    errs = []
    if not isinstance(t, torch.Tensor):
        return [f"{name}: expected torch.Tensor, got {type(t).__name__}"]
    if t.dtype != torch.float64:
        errs.append(f"{name}: expected float64, got {t.dtype}")
    if t.device.type != "cpu":
        errs.append(f"{name}: expected cpu tensor, got {t.device}")
    if t.layout != torch.strided or t.is_sparse:
        errs.append(f"{name}: expected dense strided tensor, got layout={t.layout}")
    if tuple(t.shape) != tuple(expected_shape):
        errs.append(f"{name}: expected shape {tuple(expected_shape)}, got {tuple(t.shape)}")
    if not torch.isfinite(t).all().item():
        errs.append(f"{name}: contains NaN or Inf")
    else:
        if lo is not None and t.min().item() < lo:
            errs.append(f"{name}: min value {t.min().item():.6g} < {lo}")
        if hi is not None and t.max().item() > hi:
            errs.append(f"{name}: max value {t.max().item():.6g} > {hi}")
    return errs


def compute_conservation_errors(x: torch.Tensor, v_fine: torch.Tensor, b_fine: torch.Tensor):
    """Return dict of the 16 absolute conservation residuals."""
    X = x.reshape(4, -1, 8)
    errs = {}
    for c, label in [(0, "x_baseline"), (1, "y_baseline"), (2, "z_baseline")]:
        lhs = (b_fine * v_fine[0, :, c]).sum().item()
        rhs = X[0, :, c].mean().item()
        errs[label] = abs(lhs - rhs)
    for p, pname in enumerate(["baseline", "arterial", "venous", "delayed"]):
        lhs = (b_fine * v_fine[p, :, 3]).sum().item()
        rhs = X[p, :, 3].mean().item()
        errs[f"atten_{pname}"] = abs(lhs - rhs)
    for p in (1,2,3):
        for c in range(3):
            compact = b_fine @ (v_fine[0,:,c]*(v_fine[p,:,3]-v_fine[0,:,3]))
            dense = (X[0,:,c]*(X[p,:,3]-X[0,:,3])).mean()
            errs[f"dipole_{p}_{c}"] = abs((compact-dense).item())
    return errs


def compute_study_quality_metrics(x, questions, gates, field, masses, dense_cache=None):
    """Compute the 5 RMS study errors using fixed independent reference operators."""
    if dense_cache is None:
        zd, yd, jd = ref_dense_target(x, questions)
    else:
        zd, yd, jd = dense_cache
    emitted, prior, v_fine, b_fine = ref_series_pack(x, field, masses, gates)
    zc, yc, jc = [], [], []
    for p in range(4):
        z, y, j = ref_response(emitted[p : p + 1], questions, prior)
        zc.append(z)
        yc.append(y)
        jc.append(j)
    zc = torch.stack(zc, dim=0)
    yc = torch.stack(yc, dim=0)
    jc = torch.stack(jc, dim=0)

    dz = zc - zd
    dy = yc - yd
    dj = jc - jd
    denh = dy[1:4, :, [3, 6, 7]] - dy[0:1, :, [3, 6, 7]]

    metrics = {
        "log_evidence": float(dz.square().mean().sqrt().item()),
        "location": float(dy[:, :, :3].square().mean().sqrt().item()),
        "attenuation_windows": float(dy[:, :, 3:8].square().mean().sqrt().item()),
        "query_sensitivity": float(dj.square().mean().sqrt().item()),
        "enhancement_curve": float(denh.square().mean().sqrt().item()),
    }
    cons_errs = compute_conservation_errors(x, v_fine, b_fine)
    return metrics, cons_errs, emitted, prior


def check_psd_matrix_batch(j: torch.Tensor):
    """Verify j[:, :4, :4] symmetry <= 1e-10 and min eigenvalue >= -1e-10."""
    j4 = j[:, :4, :4]
    asym = (j4 - j4.transpose(-1, -2)).abs().max().item()
    sym = 0.5 * (j4 + j4.transpose(-1, -2))
    min_eig = torch.linalg.eigvalsh(sym).min().item()
    return asym, min_eig


def check_close_contract(actual: torch.Tensor, ref: torch.Tensor):
    """Check |actual - ref| <= 2e-9 + 2e-8 * |ref| elementwise; return (ok, max_ratio, max_abs)."""
    diff = (actual - ref).abs()
    tol = GRAD_ATOL + GRAD_RTOL * ref.abs()
    ok = bool((diff <= tol).all().item())
    max_ratio = float((diff / tol).max().item())
    max_abs = float(diff.max().item())
    return ok, max_ratio, max_abs
