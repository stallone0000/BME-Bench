"""Hidden examination generator written from the public acquisition contract.

Every case is a pure function of (master seed, case index); the decoder,
anatomy and cardiac drives come from a pristine copy of the shipped module
prefix (``ref/ref_modules.py``), never from the candidate workspace.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref"))
import ref_modules as M  # noqa: E402

R, A, N, NP = M.R, M.A, M.N, M.P
FACES = M.topology()
PATH = np.array([72, 0, 12, 24, 36, 48, 60, 73])
GRID = np.arange(32) / 32.0
ED0, FIELDS = M.anatomy(np.ones(2))
OBS_KEYS = ("ed", "fields", "bank", "mean", "scale", "bpm", "times",
            "xyz", "phase", "axes", "period")

MASTER_SEED = 731_904_221

# ----------------------------------------------------------------- geometry

def volumes(cine):
    """cine (...,2,74,3) -> (...,2) mL using oriented faces."""
    a = cine[..., FACES[:, 0], :]
    b = cine[..., FACES[:, 1], :]
    c = cine[..., FACES[:, 2], :]
    return np.einsum("...fc,...fc->...", a, np.cross(b, c)) / 6000.0


def face_cross(cine):
    a = cine[..., FACES[:, 0], :]
    return np.cross(cine[..., FACES[:, 1], :] - a, cine[..., FACES[:, 2], :] - a)


def discrete_face_ratio(cine):
    """cine (T,2,74,3), phase-zero first; min over phases of dot(n_t,n_0)/|n_0|^2."""
    n = face_cross(cine)
    n0 = n[0]
    return float((np.einsum("tbfc,bfc->tbf", n, n0) / np.einsum("bfc,bfc->bf", n0, n0)).min())


def continuous_face_ratio(ed, fields, bank, code):
    """Exact minimum of the orientation ratio over all 128 linear bank intervals + wrap."""
    knots = ed[None] + np.einsum("vck,bkp,tp->tbvc", fields, code, bank, optimize=True)
    a = knots[:, :, FACES[:, 0], :]
    u = knots[:, :, FACES[:, 1], :] - a
    v = knots[:, :, FACES[:, 2], :] - a
    du = np.roll(u, -1, axis=0) - u
    dv = np.roll(v, -1, axis=0) - v
    n = np.cross(u[0], v[0])
    nn = np.einsum("bfc,bfc->bf", n, n)
    if not np.all(nn > 0) or not np.all(np.isfinite(nn)):
        return -np.inf
    c0 = np.einsum("tbfc,bfc->tbf", np.cross(u, v), n) / nn
    c1 = np.einsum("tbfc,bfc->tbf", np.cross(u, dv) + np.cross(du, v), n) / nn
    c2 = np.einsum("tbfc,bfc->tbf", np.cross(du, dv), n) / nn
    m = np.minimum(c0, c0 + c1 + c2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = -c1 / (2.0 * c2)
    inner = (c2 > 0) & (rs > 0) & (rs < 1)
    val = c0 + c1 * rs + c2 * rs * rs
    m = np.where(inner, np.minimum(m, val), m)
    return float(m.min())


def ef_and_min(v):
    """v (32,2) -> (min volume per chamber, EF per chamber)."""
    vmin = v.min(axis=0)
    return vmin, 1.0 - vmin / v[0]


# ----------------------------------------------------------------- regimes
#   Each knob is a (lo, hi) uniform range.  Values stay inside the public
#   contract (exact ranges where the contract states exact ranges, the
#   "typical" ranges otherwise).

NOMINAL = dict(
    bpm=(55, 95), T=(12, 14), size=(0.92, 1.08),
    zmult=(0.45, 0.7), deficit=(0.88, 1.05), recovery=(0.0, 0.0),
    dmax=(0.03, 0.05), emax=(0.02, 0.035),
    w=(0.16, 0.34), delta=(0.045, 0.07),
    tconst=(0.5, 1.4), tamp=(0.4, 1.0), rconst=(0.01, 0.022), ramp=(0.008, 0.018),
    jump_p=(0.01, 0.02), arc_p=(0.01, 0.02), jump_mm=(3.0, 5.0), arc_mm=(2.5, 4.0),
    radial_sd=(0.15, 0.35), noise=(0.4, 0.5), df=(4.0, 5.0),
    shadow_p=(0.15, 0.3), shadow_w=(1, 2), loss_p=(0.02, 0.04),
    period=(3.8, 5.0), bg=(0.35, 0.40), phnoise=(0.14, 0.17),
    fshift_p=(0.01, 0.025), gross_p=(0.003, 0.008),
    fade_c=(0.01, 0.025), fade_all=(0.02, 0.04),
)

STRESS = dict(
    bpm=(45, 120), T=(10, 16), size=(0.88, 1.12),
    zmult=(0.8, 1.0), deficit=(0.68, 1.08), recovery=(0.12, 0.32),
    dmax=(0.07, 0.085), emax=(0.05, 0.065),
    w=(0.36, 0.46), delta=(0.07, 0.085),
    tconst=(1.6, 2.5), tamp=(1.4, 2.5), rconst=(0.028, 0.04), ramp=(0.025, 0.04),
    jump_p=(0.04, 0.06), arc_p=(0.04, 0.06), jump_mm=(4.0, 7.0), arc_mm=(3.0, 6.0),
    radial_sd=(0.55, 0.8), noise=(0.6, 0.7), df=(2.6, 3.0),
    shadow_p=(0.6, 0.85), shadow_w=(2, 3), loss_p=(0.08, 0.12),
    period=(3.4, 3.8), bg=(0.44, 0.48), phnoise=(0.19, 0.215),
    fshift_p=(0.05, 0.08), gross_p=(0.015, 0.025),
    fade_c=(0.06, 0.10), fade_all=(0.08, 0.14),
)


def _reg(name, **over):
    p = dict(NOMINAL)
    for k, v in over.items():
        p[k] = STRESS[k] if v == "S" else v
    return name, p


REGIMES = [
    _reg("R01_nominal_paired"),
    _reg("R02_sparse_tachycardia", bpm=(100, 120), T=(10, 11)),
    _reg("R03_bradycardia_dense_delayed_recovery", bpm=(45, 58), T=(15, 16), recovery="S"),
    _reg("R04_heavy_view_sharing", w="S", delta="S"),
    _reg("R05_extreme_clock_desync", dmax="S", emax="S"),
    _reg("R06_breath_hold_pose_drift", tconst="S", tamp="S", rconst="S", ramp="S"),
    _reg("R07_tracking_jumps_and_arcs", jump_p="S", arc_p="S", jump_mm="S", arc_mm="S"),
    _reg("R08_shadow_and_contour_loss", shadow_p="S", shadow_w="S", loss_p="S"),
    _reg("R09_heavy_tail_noise_radial_scaling", noise="S", df="S", radial_sd="S"),
    _reg("R10_phase_wrap_reference_stress", period="S", bg="S", phnoise="S",
         fshift_p="S", gross_p="S"),
    _reg("R11_phase_fades_chamber_pathology", fade_c="S", fade_all="S",
         deficit=(0.66, 0.86), zmult="S"),
    ("R12_combined_stress", None),
]
REGIME_SIZES = [60] * 11 + [300]
REGIME_NAMES = [r[0] for r in REGIMES]


def _combined(rng):
    """Every knob interpolated between nominal and stress levels."""
    p = {}
    lam = rng.uniform(0.35, 0.8)
    for k in NOMINAL:
        a, b = NOMINAL[k], STRESS[k]
        if k in ("bpm", "T", "size"):
            p[k] = STRESS[k]
            continue
        lo = a[0] + lam * (b[0] - a[0])
        hi = a[1] + lam * (b[1] - a[1])
        p[k] = (min(lo, hi), max(lo, hi))
    return p


def U(rng, r):
    return float(rng.uniform(r[0], r[1])) if r[1] > r[0] else float(r[0])


def Ui(rng, r):
    return int(rng.integers(int(r[0]), int(r[1]) + 1))


# ----------------------------------------------------------------- sampling

def sample_code(rng, p, mean, size, bank):
    ed = ED0 * size[:, None, None]
    for _ in range(400):
        z = mean.copy()
        f = rng.uniform(p["deficit"][0], p["deficit"][1], 2)
        z[:, :2, 0] *= f[:, None]
        z += U(rng, p["zmult"]) * M.SCALE[None] * rng.standard_normal((2, 8, 3))
        if p["recovery"][1] > 0:
            r = rng.uniform(p["recovery"][0], p["recovery"][1], 2)
            z[:, :2, 2] += r[:, None] * z[:, :2, 0]
            z[:, :2, 1] += 0.5 * r[:, None] * z[:, :2, 0] * rng.uniform(0, 1, (2, 1))
        cine = M.decode(ed, FIELDS, bank, z, GRID)
        v = volumes(cine)
        vmin, ef = ef_and_min(v)
        if vmin.min() < 24.0 or ef.min() < 0.2 or ef.max() > 0.76:
            continue
        if discrete_face_ratio(cine) < 0.17:
            continue
        if continuous_face_ratio(ed, FIELDS, bank, z) < 0.12:
            continue
        return ed, z
    raise RuntimeError("code sampling failed")


def centred(rng, amp, bound):
    for _ in range(1000):
        x = rng.uniform(-amp, amp, 6)
        x -= x.mean()
        if np.abs(x).max() < bound:
            return x
    raise RuntimeError("clock sampling failed")


def random_axes(rng):
    out = np.empty((6, 3, 3))
    for s in range(6):
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        q = q * np.sign(np.diag(r))[None]
        out[s] = q.T
    return out


def wrap(u):
    return u - np.floor(u + 0.5)


def split(rng, T):
    return int(rng.integers(3, T - 3 + 1))


def make_case(idx, regime, boundary=None):
    """Return (obs dict, truth dict)."""
    rng = np.random.default_rng([MASTER_SEED, idx])
    if regime == "R12_combined_stress":
        p = _combined(rng)
    elif regime is None:
        p = dict(NOMINAL)
    else:
        p = dict(REGIMES[REGIME_NAMES.index(regime)][1])
    b = boundary or {}
    p.update(b.get("over", {}))

    bpm = float(b["bpm"]) if "bpm" in b else U(rng, p["bpm"])
    T = int(b["T"]) if "T" in b else Ui(rng, p["T"])
    bank = M.dynamics([bpm])[0]
    mean = b.get("mean", M.MEAN).copy()
    size = rng.uniform(p["size"][0], p["size"][1], 2)
    ed, z = sample_code(rng, p, mean, size, bank)
    if b.get("exact_mean"):
        z = mean.copy()

    if b.get("zero_clock"):
        d = np.zeros(6)
        e = np.zeros(6)
    else:
        d = centred(rng, U(rng, p["dmax"]), 0.0795)
        e = centred(rng, U(rng, p["emax"]), 0.0595)

    u0 = rng.uniform(0.05, 0.9)
    times = (np.arange(T) + np.clip(u0 + 0.12 * rng.standard_normal(T), 0.0, 0.995)) / T
    tau = np.mod(times[None, :] + d[:, None] + e[:, None] * np.sin(2 * np.pi * times[None, :]), 1.0)

    sl = [np.arange(12 * s, 12 * s + 12) for s in range(6)]
    cine_tau = M.decode(ed, FIELDS, bank, z, tau.ravel()).reshape(6, T, 2, 74, 3)
    D = np.empty((T, 2, N, 3))
    for s in range(6):
        D[:, :, sl[s]] = cine_tau[s][:, :, sl[s]] - ed[None, :, sl[s]]

    # ---------------- contour stream
    share = not b.get("no_share", False)
    xyz = np.empty((T, 2, N, 3))
    if share:
        wmat = np.empty((6, T))
        dmat = np.empty((6, T))
        for s in range(6):
            k = split(rng, T)
            for run in (slice(0, k), slice(k, T)):
                wmat[s, run] = U(rng, p["w"])
                dmat[s, run] = U(rng, p["delta"]) * (1 if rng.random() < 0.5 else -1)
        cine_b = M.decode(ed, FIELDS, bank, z, (tau + dmat).ravel()).reshape(6, T, 2, 74, 3)
        for s in range(6):
            Bs = cine_b[s][:, :, sl[s]] - ed[None, :, sl[s]]
            w = wmat[s][:, None, None, None]
            xyz[:, :, sl[s]] = ed[None, :, sl[s]] + (1 - w) * D[:, :, sl[s]] + w * Bs
    else:
        xyz[:] = ed[None, :, :N] + D

    art = b.get("artefacts", "all")
    if art == "all":
        ph_t = 2 * np.pi * times
        for s in range(6):
            c = rng.uniform(*p["tconst"], 3) * rng.choice([-1, 1], 3)
            amp = rng.uniform(*p["tamp"], 3)
            phi = rng.uniform(0, 2 * np.pi, 3)
            trans = c[None] + amp[None] * np.cos(ph_t[:, None] + phi[None])
            th = U(rng, p["rconst"]) * rng.choice([-1, 1]) + \
                U(rng, p["ramp"]) * np.cos(ph_t + rng.uniform(0, 2 * np.pi))
            rot = np.stack([-ed[:, sl[s], 1], ed[:, sl[s], 0], np.zeros((2, 12))], -1)
            xyz[:, :, sl[s]] += trans[:, None, None, :] + th[:, None, None, None] * rot[None]
        jp, ap = U(rng, p["jump_p"]), U(rng, p["arc_p"])
        for s in range(6):
            for j in range(T):
                if rng.random() < jp:
                    v = rng.standard_normal(3)
                    xyz[j, :, sl[s]] += v / np.linalg.norm(v) * U(rng, p["jump_mm"])
                for ch in range(2):
                    if rng.random() < ap:
                        L = int(rng.integers(2, 5))
                        a0 = int(rng.integers(0, 12))
                        ids = 12 * s + (a0 + np.arange(L)) % 12
                        v = rng.standard_normal(3)
                        xyz[j, ch, ids] += v / np.linalg.norm(v) * U(rng, p["arc_mm"])
        rsd = U(rng, p["radial_sd"])
        for s in range(6):
            off = rsd * rng.standard_normal((T, 2))
            xyz[:, :, sl[s]] += off[:, :, None, None] * FIELDS[None, None, sl[s], :, 0]
    if art in ("all", "noise"):
        sd = U(rng, p["noise"])
        df = U(rng, p["df"])
        xyz += rng.standard_t(df, xyz.shape) * sd * math.sqrt((df - 2) / df)
    if art == "all":
        shp, lp = U(rng, p["shadow_p"]), U(rng, p["loss_p"])
        for s in range(6):
            for ch in range(2):
                if rng.random() < shp:
                    W = Ui(rng, p["shadow_w"])
                    a0 = int(rng.integers(0, 12))
                    for j in range(T):
                        lo = a0 - int(rng.integers(0, W + 1))
                        hi = a0 + int(rng.integers(0, W))
                        ids = 12 * s + np.arange(lo, hi + 1) % 12
                        xyz[j, ch, ids] = np.nan
                for j in range(T):
                    if rng.random() < lp:
                        xyz[j, ch, sl[s]] = np.nan

    # ---------------- phase stream
    axes = random_axes(rng)
    period = rng.uniform(p["period"][0], p["period"][1], (6, 3))
    if b.get("no_phase"):
        phase = np.full((T, 2, N, 3), np.nan)
    else:
        bgsd = U(rng, p["bg"])
        nsd = U(rng, p["phnoise"]) if art != "none" else 0.0
        clean_ph = art == "none"
        phase = np.empty((T, 2, N, 3))
        fsp = 0.0 if clean_ph or art == "noise" else U(rng, p["fshift_p"])
        grp = 0.0 if clean_ph or art == "noise" else U(rng, p["gross_p"])
        for s in range(6):
            k = split(rng, T)
            sign = np.empty(T)
            bref = np.empty((T, 3))
            for run in (slice(0, k), slice(k, T)):
                sign[run] = rng.choice([-1.0, 1.0])
                bref[run] = rng.uniform(-0.5, 0.5, 3) * period[s]
            g = bgsd * rng.standard_normal(3)
            h = bgsd * rng.standard_normal(3)
            x = ed[:, sl[s], 0]
            y = ed[:, sl[s], 1]
            proj = np.einsum("tbvc,ac->tbva", D[:, :, sl[s]], axes[s])
            val = sign[:, None, None, None] * proj + bref[:, None, None, :] + \
                g[None, None, None] * x[None, :, :, None] / 50.0 + \
                h[None, None, None] * y[None, :, :, None] / 28.0
            val += nsd * rng.standard_normal(val.shape)
            fs = rng.random(T) < fsp
            val[fs] += (rng.uniform(-0.5, 0.5, (int(fs.sum()), 3)) * period[s])[:, None, None, :]
            gm = rng.random(val.shape) < grp
            val[gm] += rng.uniform(0.8, 2.5, int(gm.sum())) * rng.choice([-1, 1], int(gm.sum()))
            phase[:, :, sl[s]] = 2 * np.pi * wrap(val / period[s][None, None, None, :])
        if art == "all":
            fc, fa = U(rng, p["fade_c"]), U(rng, p["fade_all"])
            phase[rng.random(phase.shape) < fc] = np.nan
            for s in range(6):
                lost = rng.random((T, 2)) < fa
                for j, ch in zip(*np.nonzero(lost)):
                    phase[j, ch, sl[s]] = np.nan

    for s in b.get("lose_slice", ()):  # heavy loss of one slice's frames
        xyz[:, :, sl[s]] = np.nan
        keep = rng.choice(T, 2, replace=False)
        m = np.ones(T, bool)
        m[keep] = False
        tmp = phase[:, :, sl[s]]
        tmp[m] = np.nan
        phase[:, :, sl[s]] = tmp

    obs = dict(ed=ed.astype(np.float64), fields=FIELDS.astype(np.float64),
               bank=bank.astype(np.float64), mean=mean.astype(np.float64),
               scale=M.SCALE.astype(np.float64), bpm=np.array(bpm, dtype=np.float64),
               times=times, xyz=xyz, phase=phase, axes=axes, period=period)
    truth = dict(z=z, d=d, e=e, ed=ed, bank=bank)
    return obs, truth


BOUNDARIES = [
    ("B1_clean_calibration_no_phase", dict(bpm=70.0, T=12, no_share=True, artefacts="none",
                                           no_phase=True, exact_mean=True, zero_clock=True)),
    ("B2_bradycardia_sparse_point_noise", dict(bpm=45.0, T=10, no_share=True, artefacts="noise")),
    ("B3_tachycardia_dense_clean_phase", dict(bpm=120.0, T=16, no_share=True, artefacts="none")),
    ("B4_heavy_single_slice_loss", dict(lose_slice=(3,))),
    ("B5_changed_nominal_mean", dict(mean=np.concatenate([M.MEAN[:1] * 0.82, M.MEAN[1:] * 1.12], 0)
                                     + np.pad(np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 0],
                                                         [0.6, 0, 0]], [[0, 0, 0], [0, 0, 0],
                                                         [0, 0, 0], [-0.5, 0, 0]]]),
                                              ((0, 0), (0, 4), (0, 0))))),
]

REPEATS = [37, 151, 299, 455, 604, 902]


def cohort_index():
    """List of (case_id, regime_name) for the 960 scored subjects."""
    out = []
    cid = 0
    for name, n in zip(REGIME_NAMES, REGIME_SIZES):
        for _ in range(n):
            out.append((cid, name))
            cid += 1
    return out
