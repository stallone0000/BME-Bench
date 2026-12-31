"""Hidden site generator (verifier side only).

Independent implementation of the observation process described in the public
contract. Every site is fully determined by its integer seed and regime.
Returns (panel, J, meta) where J[N,3] is the hidden first visit number in
1..T+1 (T+1 = never documented in the record).
"""
import numpy as np

N_SITE = 5120
T_SITE = 9

# Twelve hidden sites: two per adversarial regime.
REGIMES = [
    ("nominal", 35101), ("nominal", 35102),
    ("lot_drift", 35103), ("lot_drift", 35104),
    ("damaged_qc", 35105), ("damaged_qc", 35106),
    ("sparse_panels", 35107), ("sparse_panels", 35108),
    ("persistent_stress", 35109), ("persistent_stress", 35110),
    ("billing_carry", 35111), ("billing_carry", 35112),
]

_TEMPLATES = np.array([
    [0.0, 0.0, 0.0, 0.0],      # quiet
    [0.85, 0.30, -0.20, 1.20],  # glycemic-type stress
    [0.10, 0.90, 0.35, 1.00],   # renal-type stress
    [-0.25, 0.70, 0.95, 1.40],  # cardio-renal stress
])


def _regime_params(regime, rng):
    p = dict(
        L=int(rng.integers(3, 5)), drift_scale=(0.75, 1.35), interf=0.18,
        offset=1.0, qc_damage=0.02, gross=0.008, miss=float(rng.uniform(0.08, 0.15)),
        panel_miss=float(rng.uniform(0.04, 0.08)),
        burden=np.array([0.07, 0.07, 0.06]) * rng.uniform(0.8, 1.2, 3),
        persist=float(rng.uniform(0.35, 0.6)), copy=float(rng.uniform(0.15, 0.3)),
        sens=rng.uniform(0.72, 0.86, 3), fp=rng.uniform(0.02, 0.05, 3),
        sigma=rng.uniform(0.30, 0.42, 4), base=np.array([0.35, 0.25, 0.30]) * rng.uniform(0.85, 1.15, 3),
        lot_swap=0.05,
    )
    if regime == "lot_drift":
        p.update(L=int(rng.integers(6, 8)), drift_scale=(0.6, 1.6), interf=0.32, offset=1.6, lot_swap=0.2)
    elif regime == "damaged_qc":
        p.update(qc_damage=0.08, gross=0.025)
    elif regime == "sparse_panels":
        p.update(miss=float(rng.uniform(0.25, 0.32)), panel_miss=float(rng.uniform(0.15, 0.2)))
    elif regime == "persistent_stress":
        p.update(burden=np.array([0.13, 0.13, 0.12]) * rng.uniform(0.9, 1.1, 3),
                 persist=float(rng.uniform(0.75, 0.85)))
    elif regime == "billing_carry":
        p.update(copy=float(rng.uniform(0.42, 0.52)), sens=rng.uniform(0.6, 0.7, 3),
                 fp=rng.uniform(0.06, 0.09, 3))
    return p


def _signature(rng):
    sig = _TEMPLATES.copy()
    jit = rng.uniform(-0.08, 0.08, (3, 4))
    sig[1:] += jit
    # keep every flag-axis entry at least 0.05 away from the 0.6 mimic boundary
    flag = sig[1:, :3]
    near = np.abs(flag - 0.6) < 0.05
    flag[near] = np.where(flag[near] >= 0.6, 0.65, 0.55)
    sig[1:, :3] = flag
    return sig


def _draw_profiles(rng, n, probs):
    """probs: [3] fractions for profiles 1..3, balance quiet."""
    cdf = np.cumsum(np.r_[1.0 - probs.sum(), probs])
    u = rng.random(n)
    return np.minimum(np.searchsorted(cdf, u, side="right"), 3)


def make_site(regime, seed, N=N_SITE, T=T_SITE):
    rng = np.random.default_rng(seed)
    pr = _regime_params(regime, rng)
    L = pr["L"]

    gaps = rng.integers(16, 61, (N, T))
    day = np.cumsum(gaps, axis=1).astype(np.int64)
    tier = rng.choice(3, N, p=[0.4, 0.35, 0.25]).astype(np.int64)
    tier_mult = np.array([0.6, 1.0, 1.7])
    annual = pr["base"][None, :] * tier_mult[tier][:, None] * np.exp(rng.normal(0, 0.45, (N, 3)))

    # chronic onset: exponential event time, documented at the next visit
    event_day = rng.exponential(1.0, (N, 3)) / annual * 365.0
    hit = day[:, :, None] >= event_day[:, None, :]          # N,T,3
    J = np.where(hit.any(1), hit.argmax(1) + 1, T + 1).astype(np.int64)
    active = (np.arange(1, T + 1)[None, :, None] >= J[:, None, :])  # N,T,3

    # transient profile chain (any current episode, including quiet, continues
    # with probability persist**(gap/38); otherwise a fresh draw by burden[t])
    wave = 1.0 + 0.35 * np.sin(np.linspace(0, np.pi, T) + rng.uniform(0, np.pi))
    burden = np.clip(pr["burden"][None, :] * wave[:, None], 0.01, 0.3)
    prof = np.zeros((N, T), dtype=np.int64)
    prof[:, 0] = _draw_profiles(rng, N, burden[0])
    for t in range(1, T):
        cont = rng.random(N) < pr["persist"] ** (gaps[:, t] / 38.0)
        prof[:, t] = np.where(cont, prof[:, t - 1], _draw_profiles(rng, N, burden[t]))
    sig = _signature(rng)

    # billing
    sens, fp, copy = pr["sens"], pr["fp"], pr["copy"]
    mimic_pos = np.clip(sens - 0.07 + rng.uniform(-0.01, 0.01, 3), 0.0, 1.0)
    claim = np.zeros((N, T, 3), dtype=np.int64)
    for t in range(T):
        mim = sig[prof[:, t], :3] > 0.6
        pf = np.where(active[:, t], sens, np.where(mim, mimic_pos, fp))
        fresh = (rng.random((N, 3)) < pf).astype(np.int64)
        if t == 0:
            claim[:, 0] = fresh
        else:
            cp = rng.random((N, 3)) < copy
            claim[:, t] = np.where(cp, claim[:, t - 1], fresh)

    # instrument lots: calendar-driven with sporadic swaps
    enrol = rng.uniform(0, 240, N)
    cal = enrol[:, None] + day
    bounds = np.sort(rng.uniform(0, cal.max(), L - 1))
    lot = np.searchsorted(bounds, cal).astype(np.int64)
    swap = rng.random((N, T)) < pr["lot_swap"]
    lot[swap] = rng.integers(0, L, swap.sum())

    lo, hi = pr["drift_scale"]
    Ms, bs = [], []
    for _ in range(L):
        M = np.diag(rng.uniform(lo, hi, 4) * rng.choice([1.0, 1.0, 1.0, -1.0], 4))
        off = rng.uniform(-pr["interf"], pr["interf"], (4, 4))
        np.fill_diagonal(off, 0.0)
        M = M + off
        while np.linalg.cond(M) > 8:
            M = 0.7 * M + 0.3 * np.diag(np.sign(np.diag(M)))
        Ms.append(M)
        bs.append(rng.uniform(-pr["offset"], pr["offset"], 4))
    Ms, bs = np.array(Ms), np.array(bs)
    lot_noise = rng.uniform(0.9, 1.1, L)
    sigma = pr["sigma"]

    ref_true = np.zeros((N, T, 4))
    ref_true[..., :3] = active
    ref_true += sig[prof]
    lab = np.einsum("ntij,ntj->nti", Ms[lot], ref_true) + bs[lot]
    lab += rng.normal(0, 1, (N, T, 4)) * sigma[None, None, :] * lot_noise[lot][..., None]
    gross = rng.random((N, T, 4)) < pr["gross"]
    lab[gross] += rng.choice([-1.0, 1.0], gross.sum()) * rng.uniform(2.0, 6.0, gross.sum())
    miss = rng.random((N, T, 4)) < pr["miss"]
    miss |= (rng.random((N, T)) < pr["panel_miss"])[..., None]
    lab[miss] = np.nan

    reference = rng.uniform(-1.2, 2.6, (L, 48, 4))
    qc = np.einsum("lij,lrj->lri", Ms, reference) + bs[:, None, :] + rng.normal(0, 0.1, (L, 48, 4))
    dmg = rng.random((L, 48, 4)) < pr["qc_damage"]
    qc[dmg] += rng.choice([-1.0, 1.0], dmg.sum()) * rng.uniform(1.0, 5.0, dmg.sum())

    panel = dict(
        day=day, tier=tier, annual=annual.astype(np.float64), claim=claim,
        lab=lab.astype(np.float64), lot=lot, reference=reference, qc=qc,
        sigma=sigma.astype(np.float64), signature=sig.astype(np.float64),
        burden=burden.astype(np.float64), persist=np.array(float(pr["persist"])),
        copy=np.array(float(copy)), sens=sens.astype(np.float64), fp=fp.astype(np.float64),
    )
    meta = dict(regime=regime, seed=seed, L=L, ever=float((J <= T).mean()),
                stress=float((prof > 0).mean()))
    return panel, J, meta


def boundary_panels():
    """Valid but degenerate small panels (interface-only checks)."""
    out = []
    ref = np.tile(np.eye(5)[:, :4], (1, 10, 1))[:, :48]
    out.append(("smoke_like_N2_T2", dict(
        day=np.array([[30, 61], [33, 60]]), tier=np.array([1, 2]),
        annual=np.full((2, 3), .3), lab=np.zeros((2, 2, 4)),
        lot=np.zeros((2, 2), np.int64), qc=ref.copy(), reference=ref,
        claim=np.zeros((2, 2, 3), np.int64), sigma=np.full(4, .3),
        signature=np.zeros((4, 4)), burden=np.full((2, 3), .1),
        persist=np.array(.5), copy=np.array(.2), sens=np.full(3, .8), fp=np.full(3, .05))))
    # small site: all labs missing for some patients, unused lot, all-one claims
    p, _, _ = make_site("nominal", 35190, N=48, T=5)
    p["lab"][:5] = np.nan
    p["claim"][5:8] = 1
    p["lot"] = np.minimum(p["lot"], 0)  # every specimen on lot 0, other lots unused
    out.append(("missing_and_unused_lot_N48_T5", p))
    p, _, _ = make_site("damaged_qc", 35191, N=7, T=3)
    p["lab"][:, :, 3] = np.nan          # stress channel never measured
    out.append(("tiny_N7_T3_no_stress_channel", p))
    return out
