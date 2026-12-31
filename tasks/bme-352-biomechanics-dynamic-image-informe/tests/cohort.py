"""Hidden cohort generator for the registered slice forecast verifier.

Every quantity is generated deterministically from fixed seeds.  The clean latent
trajectories are produced with the reference replay engine (ref_mech / ref_td),
which shares the public mechanics and implements the CONTRACT transport balance.
"""
import numpy as np
import ref_mech as M
from ref_mech import physics, X, Y, tri, N, E
from ref_td import TimeDependentPDEVariationalProblem

NODE_X = (np.arange(N) % 8) * 2.0
NODE_Y = (np.arange(N) // 8) * 2.0
CX = NODE_X[tri].mean(1)
CY = NODE_Y[tri].mean(1)
SIDE = 14.0
ZCLIP = 2.35

# ---------------------------------------------------------------------------
# Regime table.  Each regime shares a schedule and acquisition conditions.
#   gaps      : scan gaps in days (5 entries, 1..3)
#   B         : batch size
#   logE      : (lo, hi) subject stiffness level (natural log kPa)
#   aE, aD, aG: mode amplitudes for log E, log D0, log G0
#   aR        : daily-change mode amplitude (per day)
#   sf, su    : nominal sigma for fraction / displacement (mm)
#   drift_f, drift_u : scanner response scale (fraction units / mm)
#   art       : probability that a 2x2 patch is corrupted at a scan
#   artk      : (lo, hi) artifact magnitude in nominal sigmas
#   miss      : scalar dropout probability
#   chdrop    : probability that a whole channel drops at a scan
#   L         : (lo, hi) phase periods in mm
#   edge      : tumour centre drawn near the clamped boundary
#   amp0,w0   : initial lesion amplitude / width ranges
# ---------------------------------------------------------------------------
BASE = dict(B=64, gaps=(2, 2, 2, 2, 2), logE=(-0.9, -0.2), aE=0.10, aD=0.16, aG=0.09,
            aR=0.012, sf=0.010, su=0.0020, drift_f=0.010, drift_u=0.010, art=0.03,
            artk=(3.0, 6.0), miss=0.02, chdrop=0.0, L=(0.35, 0.7), edge=False,
            amp0=(0.45, 0.9), w0=(1.7, 2.6), G0=(-2.25, -1.75), D0=(-1.0, -0.45))

REGIMES = [
    dict(name="R01_reference", B=112),
    dict(name="R02_low_snr", B=64, sf=0.020, su=0.0040),
    dict(name="R03_patch_artifacts", B=80, art=0.14, artk=(4.0, 10.0)),
    dict(name="R04_phase_wrap", B=72, L=(0.07, 0.16)),
    dict(name="R05_scanner_drift", B=64, drift_f=0.05, drift_u=0.06),
    dict(name="R06_boundary_lesion", B=72, edge=True),
    dict(name="R07_soft_large_strain", B=96, logE=(-1.55, -1.15), L=(0.6, 1.2)),
    dict(name="R08_stiff_small_strain", B=48, logE=(0.1, 0.6)),
    dict(name="R09_fast_growth", B=64, G0=(-1.8, -1.4), D0=(-0.7, -0.25), aR=0.02),
    dict(name="R10_dropout", B=56, miss=0.18, chdrop=0.12),
    dict(name="R11_long_irregular_gaps", B=64, gaps=(3, 1, 2.5, 1.5, 3)),
    dict(name="R12_compound_stress", B=80, gaps=(1, 3, 1.5, 2, 2.5), sf=0.014, su=0.0028,
         art=0.08, artk=(3.0, 8.0), L=(0.1, 0.3), drift_u=0.03, miss=0.08, chdrop=0.05,
         logE=(-1.3, 0.2)),
]
SEED0 = 0x5E3A_2026


def regime_cfg(r):
    cfg = dict(BASE)
    cfg.update(REGIMES[r])
    return cfg


def _orth(rng, k):
    q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    return q


def _basis(kx, ky, x0=0.0, y0=0.0):
    return np.cos(np.pi * kx * (CX + x0) / SIDE) * np.cos(np.pi * ky * (CY + y0) / SIDE)


def make_fields_prior(rng, cfg, B):
    mean = np.zeros((B, 5, E))
    modes = np.zeros((B, 5, E, 16))
    for b in range(B):
        # heterogeneous background: tract-like stripe plus smooth drift
        ang = rng.uniform(0, np.pi)
        s = np.cos(ang) * (CX - 7) + np.sin(ang) * (CY - 7)
        stripe = np.exp(-0.5 * (s / rng.uniform(1.5, 3.0)) ** 2)
        lvl = rng.uniform(*cfg["logE"])
        mean[b, 0] = lvl + rng.uniform(-0.25, 0.25) * stripe + 0.05 * _basis(1, 0, rng.uniform(0, 14))
        mean[b, 1] = rng.uniform(*cfg["D0"]) + rng.uniform(0.1, 0.3) * stripe
        mean[b, 2] = rng.uniform(*cfg["G0"]) - rng.uniform(0.0, 0.15) * stripe
        mean[b, 3] = rng.uniform(-0.025, 0.025)
        mean[b, 4] = rng.uniform(-0.03, 0.01)
        # spatial loading groups with subject specific rotations
        bE = np.stack([_basis(0, 0), _basis(1, 0), _basis(0, 1), _basis(1, 1), _basis(2, 0), _basis(0, 2)], 1)
        bE = bE @ _orth(rng, 6)
        bD = np.stack([_basis(0, 0), _basis(1, 0), _basis(0, 1), _basis(1, 1)], 1) @ _orth(rng, 4)
        bG = np.stack([_basis(0, 0), _basis(1, 0), _basis(0, 1), _basis(1, 1)], 1) @ _orth(rng, 4)
        modes[b, 0, :, 0:6] = cfg["aE"] * bE
        modes[b, 1, :, 6:10] = cfg["aD"] * bD
        modes[b, 2, :, 10:14] = cfg["aG"] * bG
        # cross loadings: stiffer tissue slows diffusion, weak coupling of growth
        modes[b, 1, :, 0:6] = -0.6 * cfg["aD"] / cfg["aE"] * 0.25 * modes[b, 0, :, 0:6]
        modes[b, 0, :, 6:10] = 0.15 * cfg["aE"] / cfg["aD"] * modes[b, 1, :, 6:10]
        modes[b, 3, :, 6:10] = 0.25 * cfg["aR"] / cfg["aD"] * modes[b, 1, :, 6:10]
        modes[b, 4, :, 10:14] = 0.25 * cfg["aR"] / cfg["aG"] * modes[b, 2, :, 10:14]
        modes[b, 3, :, 14] = cfg["aR"] * (1.0 + 0.3 * _basis(1, 0))
        modes[b, 4, :, 15] = cfg["aR"] * (1.0 + 0.3 * _basis(0, 1))
        modes[b, 1, :, 14] = 0.5 * cfg["aD"] * _basis(0, 0)
        modes[b, 2, :, 15] = 0.5 * cfg["aG"] * _basis(0, 0)
    return mean, modes


def make_initial(rng, cfg, B):
    init = np.zeros((B, N))
    for b in range(B):
        if cfg["edge"]:
            side = rng.integers(4)
            t = rng.uniform(3.0, 11.0)
            d = rng.uniform(1.2, 2.8)
            cx, cy = [(d, t), (SIDE - d, t), (t, d), (t, SIDE - d)][side]
        else:
            cx, cy = rng.uniform(4.5, 9.5, 2)
        sx, sy = rng.uniform(*cfg["w0"], 2)
        th = rng.uniform(0, np.pi)
        dx, dy = NODE_X - cx, NODE_Y - cy
        u = np.cos(th) * dx + np.sin(th) * dy
        v = -np.sin(th) * dx + np.cos(th) * dy
        g = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
        # secondary satellite with small weight makes outlines less symmetric
        g2 = np.exp(-0.5 * ((NODE_X - cx - rng.uniform(-3, 3)) ** 2 + (NODE_Y - cy - rng.uniform(-3, 3)) ** 2) / 2.0)
        init[b] = np.clip(rng.uniform(*cfg["amp0"]) * g + rng.uniform(0, 0.15) * g2, 0.0, 1.0)
    return init


def nodal_detJ(disp):
    """det(I + grad u) per triangle from nodal displacement (B,64,2)."""
    ux, uy = disp[..., 0], disp[..., 1]
    a = ux @ X.T
    b = ux @ Y.T
    c = uy @ X.T
    d = uy @ Y.T
    return (1 + a) * (1 + d) - b * c


def run_branch(initial, times, fields, finite):
    path = TimeDependentPDEVariationalProblem(times).solveFwd(initial, fields, finite)
    fr = np.stack([path.data[i][0] for i in range(len(times))], 1)
    disp = np.stack([path.data[i][1][0] for i in range(len(times))], 1)
    P5 = np.stack([np.broadcast_to(c, (initial.shape[0], E)) for c in path.data[-1][1][1]], -1)
    return fr, disp, P5


def fields_of(mean, modes, z):
    return mean + np.einsum('bcek,bk->bce', modes, z)


def make_design(rng, cfg, B):
    """Scanner/registration response maps (B,4,64,3,22)."""
    D = np.zeros((B, 4, N, 3, 22))
    xs, ys = (NODE_X - 7) / 7, (NODE_Y - 7) / 7
    for b in range(B):
        sf = cfg["drift_f"] * rng.uniform(0.6, 1.4)
        su = cfg["drift_u"] * rng.uniform(0.6, 1.4)
        for k in range(4):
            tk = (k + 1) / 4
            # fraction: per-scan offset, shared linear drift, shared gradients
            D[b, k, :, 0, k] = sf
            D[b, k, :, 0, 4] = sf * tk
            D[b, k, :, 0, 5] = sf * xs * tk
            D[b, k, :, 0, 6] = sf * ys * tk
            # displacement: per-scan registration translation
            D[b, k, :, 1, 7 + k] = su
            D[b, k, :, 2, 11 + k] = su
            # shared in-plane rotation drifting over time
            D[b, k, :, 1, 15] = -su * ys * tk
            D[b, k, :, 2, 15] = su * xs * tk
            # shared scaling (registration zoom) and shear
            D[b, k, :, 1, 16] = su * xs * tk
            D[b, k, :, 2, 16] = su * ys * tk
            D[b, k, :, 1, 17] = su * ys * tk
            D[b, k, :, 2, 17] = su * xs * tk
            # slow bias fields common to scans
            D[b, k, :, 1, 18] = su * 0.5 * np.cos(np.pi * xs / 2)
            D[b, k, :, 2, 19] = su * 0.5 * np.cos(np.pi * ys / 2)
            # cross-talk of fraction into displacement read-out and vice versa
            D[b, k, :, 0, 20] = sf * 0.5 * xs * ys
            D[b, k, :, 1, 21] = su * 0.4 * xs * ys * tk
            D[b, k, :, 2, 21] = -su * 0.4 * xs * ys * tk
        D[b] *= 1.0 + 0.05 * rng.normal(size=D[b].shape) * (D[b] != 0)
    return D


def wrap(v, L):
    return np.mod(v + L / 2, L) - L / 2


def make_regime(r, B_override=None):
    cfg = regime_cfg(r)
    rng = np.random.default_rng([SEED0, r])
    B = cfg["B"] if B_override is None else B_override
    times = np.concatenate([[0.0], np.cumsum(np.asarray(cfg["gaps"], dtype=np.float64))])
    initial = make_initial(rng, cfg, B)
    mean, modes = make_fields_prior(rng, cfg, B)
    branch = rng.permutation(np.arange(B) % 2).astype(bool)
    z = np.clip(rng.normal(size=(B, 16)), -ZCLIP, ZCLIP)
    # resample implausible subjects (both branches must stay comfortably admissible)
    for it in range(40):
        f = fields_of(mean, modes, z)
        ok = np.ones(B, bool)
        for fin in (False, True):
            fr, disp, _ = run_branch(initial, times, f, fin)
            J = nodal_detJ(disp)
            ok &= (J.min((1, 2)) > 0.72) & (J.max((1, 2)) < 1.30)
            ok &= ((fr[:, -1] > 0.25).sum(1) >= 6) & ((fr[:, -1] > 0.25).sum(1) <= 52)
        if ok.all():
            break
        bad = ~ok
        z[bad] = np.clip(rng.normal(size=(bad.sum(), 16)), -ZCLIP, ZCLIP)
        if it > 20:
            initial[bad] = make_initial(rng, cfg, bad.sum())
    else:
        raise RuntimeError("cohort generation failed for regime %d" % r)
    f = fields_of(mean, modes, z)
    fr_s, disp_s, P_s = run_branch(initial, times, f, False)
    fr_f, disp_f, P_f = run_branch(initial, times, f, True)
    sel = branch[:, None, None]
    fr = np.where(sel, fr_f, fr_s)
    disp = np.where(sel[..., None], disp_f, disp_s)
    P5 = np.where(sel, P_f, P_s)
    clean = np.concatenate([fr[:, 1:5, :, None], disp[:, 1:5]], -1)  # (B,4,64,3)

    design = make_design(rng, cfg, B)
    amp = rng.normal(size=(B, 22))
    drift = np.einsum('bkncj,bj->bknc', design, amp)
    sig = np.zeros((B, 4, 1, 3))
    sig[..., 0] = cfg["sf"] * rng.uniform(0.8, 1.25, (B, 4, 1))
    sig[..., 1:] = cfg["su"] * rng.uniform(0.8, 1.25, (B, 4, 1, 1))
    noise = rng.normal(size=clean.shape) * sig
    # 2x2 patch artifacts aligned with the grid origin
    art = np.zeros_like(clean)
    pid = (NODE_X // 4).astype(int) + 4 * (NODE_Y // 4).astype(int)
    for b in range(B):
        for k in range(4):
            hit = rng.random(16) < cfg["art"]
            for p in np.nonzero(hit)[0]:
                nodes = pid == p
                kind = rng.integers(3)  # 0 fraction, 1 displacement, 2 both
                mag = rng.uniform(*cfg["artk"])
                if kind in (0, 2):
                    art[b, k, nodes, 0] = rng.choice([-1, 1]) * mag * sig[b, k, 0, 0] * \
                        (1 + 0.1 * rng.normal(size=nodes.sum()))
                if kind in (1, 2):
                    for c in (1, 2):
                        off = rng.choice([-1, 1]) * rng.uniform(*cfg["artk"]) * sig[b, k, 0, c]
                        art[b, k, nodes, c] = off * (1 + 0.1 * rng.normal(size=nodes.sum()))
    data = clean + drift + noise + art
    period = np.zeros((B, 4, N, 2))
    for b in range(B):
        for k in range(4):
            base = rng.uniform(*cfg["L"], 2)
            period[b, k] = base[None, :] * rng.uniform(0.9, 1.1, (N, 2))
    data[..., 1:] = wrap(data[..., 1:], period)
    miss = rng.random(data.shape) < cfg["miss"]
    chd = rng.random((B, 4, 1, 3)) < cfg["chdrop"]
    data[miss | chd] = np.nan

    scans = dict(times=times, initial=initial, mean=mean, modes=modes, data=data,
                 sigma=sig, design=design, period=period)
    t5 = times[-1]
    truth = dict(branch=branch, z=z, frac=fr[:, 5], disp=disp[:, 5], P=P5,
                 logE=f[:, 0], logD=f[:, 1] + t5 * f[:, 3], logG=f[:, 2] + t5 * f[:, 4],
                 frac_path=fr, disp_path=disp)
    for k in scans:
        scans[k] = np.ascontiguousarray(scans[k], dtype=np.float64)
    return scans, truth
