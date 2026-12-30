"""Independent forward physics, continuous safety checker, and accuracy metrics."""
import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np

AXES = ("tracking_mm", "intrinsic_shape", "volume_ratio", "reconstruction", "velocity_mm_s")

POOLED_CEILINGS = {
    "tracking_mm": 0.0293,
    "intrinsic_shape": 0.00233,
    "volume_ratio": 0.00108,
    "reconstruction": 0.00118,
    "velocity_mm_s": 0.199,
}

REGIME_CEILINGS = {
    "Exchange": {
        "tracking_mm": 0.0164,
        "intrinsic_shape": 0.00127,
        "volume_ratio": 0.000595,
        "reconstruction": 0.00065,
        "velocity_mm_s": 0.107,
    },
    "Interleaving": {
        "tracking_mm": 0.0148,
        "intrinsic_shape": 0.00122,
        "volume_ratio": 0.00054,
        "reconstruction": 0.000585,
        "velocity_mm_s": 0.110,
    },
    "Leakage": {
        "tracking_mm": 0.0171,
        "intrinsic_shape": 0.00136,
        "volume_ratio": 0.00064,
        "reconstruction": 0.00070,
        "velocity_mm_s": 0.118,
    },
    "Dropout": {
        "tracking_mm": 0.017,
        "intrinsic_shape": 0.00134,
        "volume_ratio": 0.00064,
        "reconstruction": 0.00068,
        "velocity_mm_s": 0.109,
    },
}


class RefKernel:
    """Compiled independent C++17 reference forward and backward operator."""

    def __init__(self, src_path: Path, build_dir: Path):
        so_path = build_dir / "ref_kernel.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src_path), "-o", str(so_path)],
            check=True,
        )
        self._lib = ct.CDLL(str(so_path))
        nd_f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self._lib.ref_render.argtypes = [ct.c_int] * 4 + [nd_f64] * 3
        self._lib.ref_render.restype = None
        self._lib.ref_backward.argtypes = [ct.c_int] * 4 + [nd_f64] * 4
        self._lib.ref_backward.restype = None

    def render(self, shape, spacing, records):
        sp = np.ascontiguousarray(spacing, dtype=np.float64)
        rec = np.ascontiguousarray(records, dtype=np.float64)
        out = np.zeros(shape, dtype=np.float64)
        self._lib.ref_render(len(rec), int(shape[0]), int(shape[1]), int(shape[2]), sp, rec, out)
        return out

    def backward(self, spacing, records, cotangent):
        sp = np.ascontiguousarray(spacing, dtype=np.float64)
        rec = np.ascontiguousarray(records, dtype=np.float64)
        cot = np.ascontiguousarray(cotangent, dtype=np.float64)
        out = np.zeros((len(rec), 13), dtype=np.float64)
        self._lib.ref_backward(len(rec), *cot.shape, sp, rec, cot, out)
        return out


def compute_kinematics(case, d, s):
    """Compute U, F, C, G, J, L, Sigma, P, halfbox from (d, s) per CONTRACT.md."""
    weights = case["weights"]
    spatial = case["spatial"]
    center = case["center"]
    width = case["width"]
    basis = case["basis"]

    U = np.einsum("nm,kmc->knc", weights, d)
    F = np.exp(np.einsum("nm,kmc->knc", weights, np.log(s)))
    C = center[None, :, :] + U
    G = np.eye(3, dtype=np.float64)[None, None, :, :] + np.einsum("kmi,nmj->knij", d, spatial)
    J = np.linalg.det(G)
    L = np.einsum("knij,njc,knc->knic", G, basis, width[None, :, :] * F)
    Sigma = np.einsum("knic,knjc->knij", L, L)
    # Invert Sigma (caller checks J > 0 / finiteness first)
    P = np.linalg.inv(Sigma)
    diag_sigma = np.diagonal(Sigma, axis1=-2, axis2=-1)
    halfbox = 3.75 * np.sqrt(np.maximum(diag_sigma, 0.0))
    return dict(U=U, F=F, C=C, G=G, J=J, L=L, Sigma=Sigma, P=P, halfbox=halfbox)


def check_continuous_jacobian_safety(spatial, d, j_lo=0.40, j_hi=1.60):
    """Exact closed-cycle continuous check: j_lo <= det(G(x)) <= j_hi for all x in [0, 1]
    along every segment k -> (k + 1) mod T, including interior cubic stationary points."""
    T = d.shape[0]
    N = spatial.shape[0]
    eye = np.eye(3, dtype=np.float64)[None, :, :]
    G_all = eye[None, :, :, :] + np.einsum("kmi,nmj->knij", d, spatial)

    global_min = float("inf")
    global_max = float("-inf")
    worst_info = None

    for k in range(T):
        kn = (k + 1) % T
        G0 = G_all[k]          # (N, 3, 3)
        dG = G_all[kn] - G0    # (N, 3, 3)

        j0 = np.linalg.det(G0)
        j1 = np.linalg.det(G0 + dG)
        jm1 = np.linalg.det(G0 - dG)
        j2 = np.linalg.det(G0 + 2.0 * dG)

        # Cubic J(x) = c0 + c1*x + c2*x^2 + c3*x^3
        c0 = j0
        c2 = 0.5 * (j1 + jm1) - j0
        c3 = (j2 - 2.0 * j1 + j0 - 2.0 * c2) / 6.0
        c1 = j1 - c0 - c2 - c3

        # Endpoint checks
        seg_min = np.minimum(j0, j1)
        seg_max = np.maximum(j0, j1)

        # Exact stationary points: 3*c3*x^2 + 2*c2*x + c1 = 0
        for n in range(N):
            a_q = 3.0 * c3[n]
            b_q = 2.0 * c2[n]
            c_q = c1[n]
            roots = []
            if abs(a_q) > 1e-14:
                disc = b_q * b_q - 4.0 * a_q * c_q
                if disc >= 0.0:
                    sq = np.sqrt(disc)
                    for r in ((-b_q - sq) / (2.0 * a_q), (-b_q + sq) / (2.0 * a_q)):
                        if 0.0 < r < 1.0:
                            roots.append(r)
            elif abs(b_q) > 1e-14:
                r = -c_q / b_q
                if 0.0 < r < 1.0:
                    roots.append(r)

            for r in roots:
                val = float(np.linalg.det(G0[n] + r * dG[n]))
                if val < seg_min[n]:
                    seg_min[n] = val
                if val > seg_max[n]:
                    seg_max[n] = val

        k_min = float(np.min(seg_min))
        k_max = float(np.max(seg_max))
        if k_min < global_min:
            global_min = k_min
            if k_min < j_lo:
                worst_info = f"seg {k}->{kn} min J={k_min:.6f}"
        if k_max > global_max:
            global_max = k_max
            if k_max > j_hi:
                worst_info = f"seg {k}->{kn} max J={k_max:.6f}"

    ok = (global_min >= j_lo) and (global_max <= j_hi)
    return ok, global_min, global_max, worst_info


def build_equilibrium_records(kin, a):
    """Build (T, N, 16) equilibrium Gaussian records."""
    T, N = kin["J"].shape
    recs = np.zeros((T, N, 16), dtype=np.float64)
    recs[:, :, 0:3] = kin["C"]
    recs[:, :, 3] = a[None, :] / kin["J"]
    recs[:, :, 4:13] = kin["P"].reshape(T, N, 9)
    recs[:, :, 13:16] = kin["halfbox"]
    return recs


def render_equilibrium_series(ref_kernel: RefKernel, case, kin, a):
    """Render equilibrium volumes V[T, D, H, W] and return (V, records)."""
    T = len(case["time"])
    D, H, W = case["cine"].shape[1:]
    spacing = case["spacing"]
    recs = build_equilibrium_records(kin, a)
    V = np.zeros((T, D, H, W), dtype=np.float64)
    for k in range(T):
        V[k] = ref_kernel.render((D, H, W), spacing, recs[k])
    return V, recs


def simulate_acquisition(
    ref_kernel: RefKernel,
    case_params,
    kin,
    a,
    r_tx,
    b_gain,
    l_leak,
    ghosts,
    noise_field,
    impulse_field,
    valid,
):
    """Execute the full signal and acquisition physics pipeline from CONTRACT.md."""
    T = len(case_params["time"])
    D = case_params["profile"].shape[1]
    H, W = valid.shape[2], valid.shape[3]
    N = len(case_params["center"])
    spacing = case_params["spacing"]

    # Two-pool preparation & exchange evolution
    m = np.ones((T, N, 2), dtype=np.float64)
    tag = case_params["tag"]
    bound = case_params["bound"]
    recovery = case_params["recovery"]

    for k in range(T - 1):
        q = tag[k, 0:3]
        phase = kin["C"][k] @ q + tag[k, 3]
        qSq = np.einsum("i,nij,j->n", q, kin["Sigma"][k], q)
        visibility = np.exp(-0.5 * qSq)
        depth = tag[k, 4] * np.exp(r_tx[k])
        ret_f = 1.0 - depth * (1.0 + visibility * np.cos(phase))
        ret_b = 1.0 - depth * bound
        dev = np.stack([ret_f * m[k, :, 0] - 1.0, ret_b * m[k, :, 1] - 1.0], axis=-1)
        m[k + 1] = 1.0 + np.einsum("nij,nj->ni", recovery[k], dev)

    # Render V (equilibrium) and R (prepared)
    eq_recs = build_equilibrium_records(kin, a)
    V = np.zeros((T, D, H, W), dtype=np.float64)
    R = np.zeros((T, D, H, W), dtype=np.float64)
    for k in range(T):
        V[k] = ref_kernel.render((D, H, W), spacing, eq_recs[k])
        prep_rec = eq_recs[k].copy()
        prep_rec[:, 3] *= m[k, :, 0]
        R[k] = ref_kernel.render((D, H, W), spacing, prep_rec)

    # Slice profile & line-dependent temporal exposures
    B = np.einsum("kzi,kihw->kzhw", case_params["profile"], R)
    E = np.einsum("ztk,kzhw->tzhw", case_params["mix"], B)
    O = np.einsum("ztk,kzhw->tzhw", case_params["alternate"], B)

    # 1D DFT along row axis (axis=-2): even from E, odd from O
    spec = np.fft.fft(E, axis=-2)
    spec_o = np.fft.fft(O, axis=-2)
    spec[..., 1::2, :] = spec_o[..., 1::2, :]
    I = np.fft.ifft(spec, axis=-2).real

    # Receiver gain & paired-slice SMS leakage
    gain = np.exp(b_gain[:, None] * case_params["sensitivity"][None, :])[:, :, None, None]
    D0 = gain * I
    partner = (np.arange(D) + D // 2) % D
    D0_partner_roll = np.roll(D0[:, partner], W // 2, axis=-1)
    D1 = D0 + (l_leak[:, None] * case_params["folding"][None, :])[:, :, None, None] * D0_partner_roll

    # Plane ghosts
    D2 = D1.copy()
    for (t, z, axis, shift, alpha) in ghosts:
        # axis=0 -> rows, axis=1 -> columns inside 2D plane (H, W)
        D2[t, z] = D1[t, z] + alpha * np.roll(D1[t, z], shift, axis=axis)

    # Gaussian noise + sparse impulses + zero-fill invalid mask
    cine = D2 + noise_field + impulse_field
    cine = np.where(valid, cine, 0.0)
    return V, cine


def compute_sequence_Q(case):
    """Exact Q from CONTRACT.md."""
    prof_sq = np.sum(case["profile"] ** 2, axis=-1)  # (T, D)
    exp_sq = 0.5 * (case["mix"] ** 2 + case["alternate"] ** 2)  # (D, T, T)
    E_tz = np.einsum("ztk,kz->tz", exp_sq, prof_sq)  # (T, D)
    Q2 = float(np.mean(case["valid"] * E_tz[:, :, None, None]))
    return float(np.sqrt(max(Q2, 0.0)))


def compute_sequence_metrics(time, U_fit, F_fit, J_fit, V_fit, U_true, F_true, J_true, V_true):
    """Compute the 5 exact RMS statistics from CONTRACT.md."""
    dU = U_fit - U_true
    dF = F_fit - F_true
    dJ = J_fit - J_true
    dV = V_fit - V_true

    tracking_mm = float(np.sqrt(np.mean(np.sum(dU[1:] ** 2, axis=-1))))
    intrinsic_shape = float(np.sqrt(np.mean(dF[1:] ** 2)))
    volume_ratio = float(np.sqrt(np.mean(dJ[1:] ** 2)))
    reconstruction = float(np.sqrt(np.mean(dV[1:] ** 2)))

    dt = np.diff(time)[:, None, None]
    vel_diff = (dU[1:] - dU[:-1]) / dt
    velocity_mm_s = float(np.sqrt(np.mean(np.sum(vel_diff ** 2, axis=-1))))

    return {
        "tracking_mm": tracking_mm,
        "intrinsic_shape": intrinsic_shape,
        "volume_ratio": volume_ratio,
        "reconstruction": reconstruction,
        "velocity_mm_s": velocity_mm_s,
    }
