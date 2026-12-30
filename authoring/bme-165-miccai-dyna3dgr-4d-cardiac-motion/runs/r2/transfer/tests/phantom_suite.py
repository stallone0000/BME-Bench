"""Material exchange and interleaved 4D cardiac cine phantom generator, reference physics, and probes."""
import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np

T_DIM = 7
D_DIM = 12
H_DIM = 32
W_DIM = 32
N_DIM = 120
M_DIM = 18

REGIME_NAMES = [
    "regime_0_exchange",
    "regime_1_interleaving",
    "regime_2_slice_leakage",
    "regime_3_dropout_delay",
]

POOLED_CEILINGS = {
    "tracking": 0.0293,
    "intrinsic_shape": 0.00233,
    "volume_ratio": 0.00108,
    "reconstruction": 0.00118,
    "velocity": 0.199
}

REGIME_CEILINGS = [
    {
        "tracking": 0.0164,
        "intrinsic_shape": 0.00127,
        "volume_ratio": 0.000595,
        "reconstruction": 0.00065,
        "velocity": 0.107
    },
    {
        "tracking": 0.0148,
        "intrinsic_shape": 0.00122,
        "volume_ratio": 0.00054,
        "reconstruction": 0.000585,
        "velocity": 0.11
    },
    {
        "tracking": 0.0171,
        "intrinsic_shape": 0.00136,
        "volume_ratio": 0.00064,
        "reconstruction": 0.0007,
        "velocity": 0.118
    },
    {
        "tracking": 0.017,
        "intrinsic_shape": 0.00134,
        "volume_ratio": 0.00064,
        "reconstruction": 0.00068,
        "velocity": 0.109
    }
]


def compile_ref_kernel(src_cpp: Path, out_so: Path):
    subprocess.run(
        ["g++", "-std=c++17", "-fPIC", "-shared", "-O3", str(src_cpp), "-o", str(out_so)],
        check=True,
    )
    lib = ct.CDLL(str(out_so))
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.ref_render.argtypes = [ct.c_int] * 4 + [ptr, ptr, ptr]
    lib.ref_render.restype = None
    lib.ref_backward.argtypes = [ct.c_int] * 4 + [ptr, ptr, ptr, ptr]
    lib.ref_backward.restype = None
    return lib


def ref_render(ref_lib, shape, spacing, records):
    out = np.zeros(shape, dtype=np.float64)
    sp = np.ascontiguousarray(spacing, dtype=np.float64)
    rec = np.ascontiguousarray(records, dtype=np.float64)
    ref_lib.ref_render(len(rec), *shape, sp, rec, out)
    return out


def ref_backward(ref_lib, spacing, records, cotangent):
    grads = np.zeros((len(records), 13), dtype=np.float64)
    sp = np.ascontiguousarray(spacing, dtype=np.float64)
    rec = np.ascontiguousarray(records, dtype=np.float64)
    cot = np.ascontiguousarray(cotangent, dtype=np.float64)
    ref_lib.ref_backward(len(rec), *cot.shape, sp, rec, cot, grads)
    return grads


def compute_kinematics(case, d, s, a):
    w = case["weights"]      # (N, M)
    sp = case["spatial"]     # (N, M, 3)
    center = case["center"]  # (N, 3)
    basis = case["basis"]    # (N, 3, 3)
    width = case["width"]    # (N, 3)

    U = np.einsum("nm,tmc->tnc", w, d)
    F = np.exp(np.einsum("nm,tmc->tnc", w, np.log(s)))
    C = center[None, :, :] + U
    I3 = np.eye(3, dtype=np.float64)[None, None, :, :]
    G = I3 + np.einsum("tmi,nmj->tnij", d, sp)
    J = np.linalg.det(G)

    wf = width[None, :, :] * F
    GB = np.einsum("tnij,njk->tnik", G, basis)
    L = GB * wf[:, :, None, :]
    Sigma = np.einsum("tnik,tnjk->tnij", L, L)
    P = np.linalg.inv(Sigma)
    halfbox = 3.75 * np.sqrt(np.diagonal(Sigma, axis1=-2, axis2=-1))
    eq_peak = a[None, :] / J
    return U, F, C, G, J, Sigma, P, halfbox, eq_peak


def check_jacobian_path(spatial, d):
    """Exact extrema of det(A+xB) along every straight segment, including closure."""
    F = np.eye(3) + np.einsum("tmi,nmj->tnij",d,spatial)
    A = F
    B = np.roll(F,-1,axis=0)-A
    c0 = np.linalg.det(A)
    c3 = np.linalg.det(B)
    pos, neg = np.linalg.det(A+B), np.linalg.det(A-B)
    c1, c2 = .5*(pos-neg)-c3, .5*(pos+neg)-c0
    lo, hi = c0.min(), c0.max()
    # Stable quadratic formula for 3*c3*x^2+2*c2*x+c1=0 (also linear).
    disc = c2*c2-3*c3*c1
    q = -c2-np.copysign(np.sqrt(np.maximum(0.,disc)),c2)
    with np.errstate(divide='ignore',invalid='ignore'):
        for x in (q/(3*c3),c1/q):
            x = np.where((disc>=0)&(x>0)&(x<1), x, 0.)
            val = c0+x*(c1+x*(c2+x*c3))
            lo, hi = min(lo,val.min()), max(hi,val.max())
    return float(lo), float(hi)


def compute_m(case, C, Sigma, drive):
    # Two normalized longitudinal pools, exchange and T1 encoded in recovery.
    mag = np.ones((*C.shape[:2],2))
    for k, pulse in enumerate(case['tag']):
        wave = pulse[:3]
        visibility = np.exp(-.5*np.einsum('i,nij,j->n',wave,Sigma[k],wave))
        depth = pulse[4]*np.exp(drive[k])
        sat = depth*(1+visibility*np.cos(C[k]@wave+pulse[3]))
        retained = np.stack([1-sat,1-depth*case['bound']],axis=1)
        mag[k+1] = 1 + np.einsum('nij,nj->ni',case['recovery'][k],mag[k]*retained-1)
    return mag[...,0]


def build_records(C, peaks, P, halfbox):
    T, N = peaks.shape
    recs = np.empty((T, N, 16), dtype=np.float64)
    recs[:, :, 0:3] = C
    recs[:, :, 3] = peaks
    recs[:, :, 4:13] = P.reshape(T, N, 9)
    recs[:, :, 13:16] = halfbox
    return recs


def render_equilibrium_series(ref_lib, case, d, s, a):
    shape = case["cine"].shape[1:]
    T = len(case["time"])
    U, F, C, G, J, Sigma, P, halfbox, eq_peak = compute_kinematics(case, d, s, a)
    rec_eq = build_records(C, eq_peak, P, halfbox)
    V = np.stack([ref_render(ref_lib, shape, case["spacing"], rec_eq[k]) for k in range(T)])
    return U, F, J, V, rec_eq


def compute_Q(valid, mix, alternate, profile):
    # Energy of even/odd projections on distinct row indices, before receive effects.
    norm2 = (profile**2).sum(-1)
    energy = np.einsum('ztk,kz->tz', (mix**2+alternate**2)*.5, norm2)
    return float(np.sqrt((valid*energy[:,:,None,None]).mean()))


def compute_sequence_metrics(time, U_hat, F_hat, J_hat, V_hat, U_true, F_true, J_true, V_true):
    dU = U_hat - U_true
    tracking = float(np.sqrt(np.mean(np.sum(dU[1:] ** 2, axis=-1))))
    intrinsic_shape = float(np.sqrt(np.mean((F_hat[1:] - F_true[1:]) ** 2)))
    volume_ratio = float(np.sqrt(np.mean((J_hat[1:] - J_true[1:]) ** 2)))
    reconstruction = float(np.sqrt(np.mean((V_hat[1:] - V_true[1:]) ** 2)))
    dt = np.diff(time)[:, None, None]
    dvel = np.diff(dU, axis=0) / dt
    velocity = float(np.sqrt(np.mean(np.sum(dvel ** 2, axis=-1))))
    return {
        "tracking": tracking,
        "intrinsic_shape": intrinsic_shape,
        "volume_ratio": volume_ratio,
        "reconstruction": reconstruction,
        "velocity": velocity,
    }


# Each protocol uses a fixed panel of digital reference objects. The scanner
# stream controls the acquisition independently of the reference object.
PANEL = (7815493, 2712649578, 5120291)
SEED = 3433265367


def _generate_one_sequence(ref_lib, regime: int, seq_idx: int):
    seed = PANEL[seq_idx % len(PANEL)] + 1000 * regime + 37 * seq_idx
    scanner = np.random.default_rng([SEED,regime,seq_idx])
    rng = np.random.default_rng(seed)
    T, D, H, W, N, M = T_DIM, D_DIM, H_DIM, W_DIM, N_DIM, M_DIM

    spacing = np.array([
        5.3 * rng.uniform(0.985, 1.015),
        2.45 * rng.uniform(0.985, 1.015),
        2.45 * rng.uniform(0.985, 1.015),
    ], dtype=np.float64)

    base_t = np.linspace(0.0, 0.857, T)
    jitter = rng.uniform(-0.012, 0.012, size=T)
    jitter[0] = 0.0
    time = np.sort(np.clip(base_t + jitter, 0.0, 0.94))
    time[0] = 0.0

    # LV myocardium: 5 short-axis rings x 12 sectors x 2 transmural layers = 120 elements
    z_span = (D - 1) * spacing[0]
    x_span = (H - 1) * spacing[1]
    y_span = (W - 1) * spacing[2]
    z0_c = 0.5 * z_span + rng.uniform(-1.5, 1.5)
    x0_c = 0.5 * x_span + rng.uniform(-1.5, 1.5)
    y0_c = 0.5 * y_span + rng.uniform(-1.5, 1.5)

    n_rings, n_sec, n_lay = 5, 12, 2
    z_rings = np.linspace(z0_c - 0.30 * z_span, z0_c + 0.30 * z_span, n_rings)
    ellip = rng.uniform(0.93, 1.07)
    theta0 = rng.uniform(0.0, 2.0 * np.pi)

    centers, bases, widths, thetas, layers = [], [], [], [], []
    for ri, zv in enumerate(z_rings):
        u_ring = (ri / (n_rings - 1)) - 0.5
        taper = 1.0 - 0.16 * (u_ring + 0.5)
        for li in range(n_lay):
            rad = (18.8 + 8.2 * li) * taper
            for si in range(n_sec):
                th = theta0 + 2.0 * np.pi * (si + 0.25 * ri + 0.5 * li) / n_sec
                cx = x0_c + rad * ellip * np.cos(th)
                cy = y0_c + rad / ellip * np.sin(th)
                cz = zv + rng.uniform(-0.45, 0.45)
                centers.append([cz, cx, cy])
                er = np.array([0.08 * u_ring, np.cos(th), np.sin(th)], dtype=np.float64)
                er /= np.linalg.norm(er)
                et = np.array([0.0, -np.sin(th), np.cos(th)], dtype=np.float64)
                et -= np.dot(et, er) * er
                et /= np.linalg.norm(et)
                el = np.cross(er, et)
                el /= np.linalg.norm(el)
                bases.append(np.column_stack([er, et, el]))
                widths.append([
                    3.2 * rng.uniform(0.90, 1.10),
                    3.9 * rng.uniform(0.90, 1.10),
                    4.1 * rng.uniform(0.90, 1.10),
                ])
                thetas.append(th)
                layers.append(li)

    center = np.array(centers, dtype=np.float64)
    basis = np.array(bases, dtype=np.float64)
    width = np.array(widths, dtype=np.float64)

    # 18 control nodes: 3 rings x 6 sectors
    c_rings = np.linspace(z0_c - 0.27 * z_span, z0_c + 0.27 * z_span, 3)
    nodes, node_meta = [], []
    for ci, zv in enumerate(c_rings):
        u_c = (ci / 2.0) - 0.5
        taper = 1.0 - 0.15 * (u_c + 0.5)
        rad = 22.8 * taper
        for si in range(6):
            th = theta0 + 2.0 * np.pi * (si + 0.35 * ci) / 6.0
            nodes.append([zv, x0_c + rad * ellip * np.cos(th), y0_c + rad / ellip * np.sin(th)])
            node_meta.append((u_c, th))
    nodes = np.array(nodes, dtype=np.float64)
    radius = rng.uniform(12.6, 14.1, size=M)

    diff = center[:, None, :] - nodes[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    inv_r2 = 1.0 / (radius ** 2)
    log_phi = -0.5 * dist2 * inv_r2[None, :]
    log_phi -= np.max(log_phi, axis=1, keepdims=True)
    phi = np.exp(log_phi)
    weights = phi / np.sum(phi, axis=1, keepdims=True)
    g = -diff * inv_r2[None, :, None]
    g_bar = np.einsum("nm,nmc->nc", weights, g)
    spatial = weights[:, :, None] * (g - g_bar[:, None, :])

    # Equilibrium peaks and ~12% relative calibration peak
    a_true = np.clip(
        0.58 + 0.14 * np.cos(thetas) + 0.06 * (np.array(layers) - 0.5) + rng.normal(0.0, 0.065, size=N),
        0.26,
        0.88,
    )
    peak = np.clip(a_true * np.exp(rng.normal(0.0, 0.12, size=N)), 0.08, 1.)

    # Prospective paired change in tissue contrast and regional contraction.
    load = np.random.default_rng([1388274706,regime,seq_idx])
    contrast = load.uniform(.94,1.06,N)
    a_true *= contrast
    peak = np.clip(peak*contrast,.04,1.)
    # Regional delay and viscoelastic relaxation with a common systolic clock.
    power = rng.uniform(.665,.765)
    relax = rng.uniform(.052,.115,M)
    lag = rng.uniform(.008,.033,M)
    lesion = rng.uniform(0., 2*np.pi)
    u, theta = np.array(node_meta).T
    scar = np.exp(2.5*(np.cos(theta-lesion)-1)-2*u*u)
    lag += [.052,.068,.080,.101][regime]*scar
    def activation(t):
        return np.sin(np.pi*np.maximum(0,t-lag)**power)**2
    A = np.array([activation(t) for t in time])
    S = np.zeros_like(A)
    for k in range(1,T):
        S[k] = A[k]+(S[k-1]-A[k])*np.exp((time[k-1]-time[k])/relax)
    shortening = rng.uniform(4.4,5.9,M)*(1-.47*scar)
    twist = rng.uniform(3.,4.8,M)*u + .55*np.sin(2*theta)
    longitudinal = rng.uniform(3.3,4.6,M)*(.5-u)+.45*np.cos(theta)
    peak_d = np.stack([longitudinal,-shortening*np.cos(theta)-twist*np.sin(theta),
                        -shortening*np.sin(theta)+twist*np.cos(theta)],-1)
    peak_d += rng.normal(0,.19,(M,3))
    resp = rng.normal(0,.55,(2,3))
    bulk = np.stack([np.sin(2*np.pi*time),1-np.cos(2*np.pi*time)],axis=1)@resp
    bulk += rng.normal(0,.11,(T,3))
    bulk[0] = 0.
    peak_d *= load.uniform(.9,1.1,(M,1))
    d_true = A[:,:,None]*peak_d+bulk[:,None,:]
    sr = rng.uniform(.16,.26,M)*(1-.4*scar)
    sc = -rng.uniform(.45,.72,M)*sr
    s_true = np.exp(load.uniform(.9,1.1,(M,1))*S[:,:,None]*np.stack([sr,sc,-sr-sc],axis=1))
    j_min, j_max = check_jacobian_path(spatial,d_true)
    assert .45 < j_min <= j_max < 1.55
    assert np.max(abs(d_true)) < 14 and np.all((s_true>=.55)&(s_true<=1.6))
    assert np.allclose(s_true.prod(-1),1,atol=1e-13,rtol=0)

    t1 = rng.uniform(.84,1.31,N)
    from scipy.linalg import expm
    # Normalized exchange generator. Positive rates with different pool capacities.
    kf = rng.uniform(.55,1.35,N)*(1.55 if regime==0 else 1.)
    kb = kf*rng.uniform(3.5,6.,N)
    rates = np.stack([-1/t1-kf,kf,kb,-rng.uniform(1.6,2.5,N)-kb],-1).reshape(N,2,2)
    recovery = expm(np.diff(time)[:,None,None,None]*rates)
    bound = rng.uniform(1.1,1.9,N)
    drive = scanner.uniform(-.115,.115,T-1)
    direction = rng.normal(size=(T-1,3))
    direction[:,regime%3] *= 1.75
    direction /= np.linalg.norm(direction,axis=1)[:,None]
    depth = [.36,.26,.29,.315][regime]
    tag = np.column_stack((direction*rng.uniform(.19,.43,(T-1,1)),
                           rng.uniform(-np.pi,np.pi,T-1),rng.uniform(depth-.045,depth+.045,T-1)))
    profile = np.zeros((T,D,D))
    mix = np.zeros((D,T,T))
    alternate = np.zeros_like(mix)
    for z in range(D):
        for k in range(T):
            p = [.19,.115,.11,.13][regime]
            left,right = p*rng.uniform(.78,1.22,2)
            profile[k,z,z] = 1-left-right
            profile[k,z,max(z-1,0)] += left
            profile[k,z,min(z+1,D-1)] += right
            side = 1 if (z+k)%2 else -1
            blur = [.15,.26,.16,.175][regime]*rng.uniform(.88,1.12)
            mix[z,k,k],mix[z,k,(k+side)%T],mix[z,k,(k-side)%T] = 1-1.3*blur,blur,.3*blur
            alternate[z,k,k],alternate[z,k,(k-side)%T] = 1-1.55*blur,1.55*blur
    sensitivity = (-1.)**np.arange(D)*rng.uniform(.67,1.,D)
    b_true = scanner.uniform(-.19,.19,T)
    folding = rng.choice([-1.,1.],D)*rng.uniform(.7,1.,D)
    leak = scanner.choice([-1.,1.],T)*scanner.uniform(.055,.18 if regime!=2 else .235,T)
    valid = rng.random((T,D,H,W)) > [.045,.06,.08,.065][regime]
    for k in range(T):
        if k or regime==3:
            missing = rng.choice(np.arange(1,D-1),size=2 if regime==3 else 1,replace=False)
            valid[k,missing] = False
        for _ in range(3):
            z = rng.integers(2,D-2)
            h,w = rng.integers(3,H-10,2)
            valid[k,z,h:h+9,w:w+10] = False
    noise_val = [.0055,.006,.0065,.006][regime]
    case = dict(time=time, spacing=spacing, center=center, width=width, basis=basis,
                peak=peak, nodes=nodes, radius=radius, weights=weights, spatial=spatial,
                power=np.array(power), relax=relax, recovery=recovery, bound=bound,
                t1=t1, tag=tag, profile=profile, mix=mix, alternate=alternate,
                sensitivity=sensitivity, folding=folding, noise=np.array(noise_val),
                cine=np.zeros((T,D,H,W)),valid=valid)

    # Exact clean & prepared forward physics
    U_t, F_t, C_t, G_t, J_t, Sig_t, P_t, hb_t, eq_t = compute_kinematics(case, d_true, s_true, a_true)
    m_t = compute_m(case, C_t, Sig_t, drive)
    rec_eq = build_records(C_t, eq_t, P_t, hb_t)
    rec_pr = build_records(C_t, eq_t * m_t, P_t, hb_t)
    V_true = np.stack([ref_render(ref_lib, (D, H, W), spacing, rec_eq[k]) for k in range(T)])
    R_true = np.stack([ref_render(ref_lib, (D, H, W), spacing, rec_pr[k]) for k in range(T)])

    B_true = np.einsum("kzi,kihw->kzhw", profile, R_true)
    # Line-interleaved acquisitions. Compute with Fourier line selection here.
    even = np.einsum("ztk,kzhw->tzhw",mix,B_true)
    odd = np.einsum("ztk,kzhw->tzhw",alternate,B_true)
    spectrum = np.fft.fft(even,axis=2)
    spectrum[:,:,1::2] = np.fft.fft(odd,axis=2)[:,:,1::2]
    base = np.fft.ifft(spectrum,axis=2).real
    base *= np.exp(b_true[:,None]*sensitivity)[...,None,None]
    aliased = np.roll(base,(D//2,W//2),axis=(1,3))
    A_true = base+(leak[:,None]*folding)[...,None,None]*aliased

    # Corruptions in exact CONTRACT.md order:
    # 1. Phase-encode ghosts (circular roll by 6..14 along row or col, scale in [0.15, 0.25], <=1 per plane)
    cine = A_true.copy()
    thermal = rng.normal(0,noise_val, size=cine.shape)
    rng = scanner
    ghost_prob = {0: 0.12, 1: 0.14, 2: 0.29, 3: 0.16}[regime]
    for t in range(T):
        for z in range(D):
            if rng.random() < ghost_prob:
                shift = int(rng.integers(6, 15))  # inclusive 6..14
                axis = int(rng.integers(0, 2))    # 0=row, 1=col
                scale = float(rng.uniform(0.15, 0.25))
                cine[t, z] = A_true[t, z] + scale * np.roll(A_true[t, z], shift, axis=axis)

    # 2. Independent zero-mean Gaussian noise
    cine += thermal

    # 3. Sparse impulses of either sign with magnitude in [0.35, 1.30]
    imp_prob = {0: 0.008, 1: 0.010, 2: 0.028, 3: 0.016}[regime]
    imp_mask = rng.random(cine.shape) < imp_prob
    n_imp = int(imp_mask.sum())
    if n_imp > 0:
        imp_signs = rng.choice([-1.0, 1.0], size=n_imp)
        imp_mags = rng.uniform(0.35, 1.30, size=n_imp)
        cine[imp_mask] += imp_signs * imp_mags

    # 4. Zero fill at invalid samples last (no clipping or rescaling)
    cine[~valid] = 0.0
    case["cine"] = cine

    Q = compute_Q(valid, mix, alternate, profile)
    truth = {
        "regime": regime,
        "regime_name": REGIME_NAMES[regime],
        "seq_idx": seq_idx,
        "Q": Q,
        "d": d_true,
        "s": s_true,
        "a": a_true,
        "b": b_true, "leak": leak, "drive":drive,
        "U": U_t,
        "F": F_t,
        "J": J_t,
        "V": V_true,
    }
    return case, truth


def generate_suite(ref_lib):
    cases = []
    truths = []
    for regime in range(4):
        for seq_idx in range(6):
            case, truth = _generate_one_sequence(ref_lib, regime, seq_idx)
            cases.append(case)
            truths.append(truth)
    return cases, truths


def build_native_probes():
    """Adversarial native render & backward probes strictly from CONTRACT.md."""
    rng = np.random.default_rng(20260799)
    probes = []

    # 1. Zero peak probe (dL/dpeak must be nonzero, dL/dC=0, dL/dP=0, no NaN/Inf)
    shape = (5, 7, 8)
    spacing = np.array([3.2, 1.7, 2.1], dtype=np.float64)
    P_sym = np.array([[0.18, 0.03, -0.02], [0.03, 0.25, 0.04], [-0.02, 0.04, 0.21]], dtype=np.float64)
    recs = np.array([
        [6.4, 5.1, 6.3, 0.0, *P_sym.ravel(), 8.0, 6.0, 7.0],
        [9.0, 7.0, 8.5, 0.0, *np.diag([0.2, 0.3, 0.15]).ravel(), 7.5, 6.5, 6.5],
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("zero_peak", shape, spacing, recs, cot))

    # 2. Nonsymmetric precision probe (verifies 0.5*(P + P^T)r for dC and independent 9 entries for dP)
    shape = (6, 8, 9)
    spacing = np.array([2.8, 1.9, 2.3], dtype=np.float64)
    P_nonsym1 = np.array([[0.22, 0.14, -0.09], [-0.05, 0.31, 0.12], [0.07, -0.04, 0.19]], dtype=np.float64)
    P_nonsym2 = np.array([[0.15, -0.08, 0.11], [0.09, 0.24, -0.07], [-0.06, 0.13, 0.28]], dtype=np.float64)
    recs = np.array([
        [7.1, 6.2, 9.5, 0.85, *P_nonsym1.ravel(), 9.0, 7.0, 8.0],
        [9.8, 8.4, 11.2, -0.45, *P_nonsym2.ravel(), 8.5, 7.5, 8.5],
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("nonsymmetric_precision", shape, spacing, recs, cot))

    # 3. Rotated anisotropic overlapping multi-Gaussian probe
    shape = (7, 11, 12)
    spacing = np.array([3.5, 2.0, 1.8], dtype=np.float64)
    rec_list = []
    for _ in range(12):
        Q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        w = rng.uniform(1.5, 3.8, size=3)
        Sig = Q_rot @ np.diag(w ** 2) @ Q_rot.T
        P = np.linalg.inv(Sig)
        hb = 3.75 * np.sqrt(np.diag(Sig))
        c = np.array([rng.uniform(2.0, 20.0), rng.uniform(2.0, 18.0), rng.uniform(2.0, 18.0)])
        pk = rng.uniform(-0.6, 1.1)
        rec_list.append(np.concatenate([c, [pk], P.ravel(), hb]))
    recs = np.array(rec_list, dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("rotated_anisotropic_multi", shape, spacing, recs, cot))

    # 4. Exact integer boundaries probe (support indices held fixed at exact boundaries)
    shape = (6, 8, 8)
    spacing = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    P_diag = np.diag([0.25, 0.25, 0.25])
    # mean = [2.0, 3.0, 4.0], expand = [1.0, 2.0, 1.0] -> exact integer start/end!
    # Also +/- 1e-13 boundary neighbors and edge-of-grid clipping
    recs = np.array([
        [4.0, 6.0, 8.0, 0.75, *P_diag.ravel(), 2.0, 4.0, 2.0],
        [0.0, 0.0, 0.0, 0.50, *P_diag.ravel(), 2.0, 2.0, 2.0],
        [10.0, 14.0, 14.0, 0.65, *P_diag.ravel(), 2.0, 2.0, 2.0],
        [4.0 + 1e-13, 6.0 - 1e-13, 8.0, 0.40, *P_diag.ravel(), 2.0, 4.0, 2.0],
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("exact_boundaries", shape, spacing, recs, cot))

    # 5. Empty intersections probe (outside grid and strictly between integer voxels)
    shape = (5, 6, 7)
    spacing = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    P_id = np.eye(3, dtype=np.float64)
    recs = np.array([
        [-10.0, 4.0, 4.0, 1.0, *P_id.ravel(), 2.0, 2.0, 2.0],      # negative z outside
        [30.0, 4.0, 4.0, 1.0, *P_id.ravel(), 2.0, 2.0, 2.0],       # high z outside
        [3.0, 5.0, 7.0, 1.0, *P_id.ravel(), 0.4, 0.4, 0.4],        # strictly between integers (1.5 +/- 0.2)
        [4.0, 4.0, 4.0, 1.0, *P_id.ravel(), -0.5, 2.0, 2.0],       # negative halfbox -> z0 > z1
    ], dtype=np.float64)
    cot = rng.normal(0.0, 1.0, size=shape)
    probes.append(("empty_intersections", shape, spacing, recs, cot))

    return probes
