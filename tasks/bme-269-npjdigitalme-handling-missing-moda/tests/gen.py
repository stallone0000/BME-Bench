"""Hidden center generator (Role B, independent).  All coefficients are private."""
import numpy as np

FAMILIES = ("referral", "normalization", "contamination", "attrition")
SETTINGS = (0, 1, 2, 0, 1, 2, 0, 1)
NP, NH, NE, NB = 800, 1024, 1536, 20
NPAT = NH + NE
BASE = dict(
    eps_sd=0.22, focal_p=0.035, focal_lo=2.2, focal_hi=6.0,
    diag_lo=0.85, diag_hi=1.35, off_sd=0.16, off_dens=0.45, vdiff=1.0, csd=0.35,
    tech_sd=0.14, noise_sd=0.06,
    fault_p_pan=0.004, fault_p_pat=0.009, burst_p_pan=0.008, burst_p_pat=0.018,
    burst_lo=3, burst_hi=6, fault_lo=1.8, fault_hi=7.0,
    gain_sd=0.22, off_bsd=0.45, jump_p=0.30, drift_sd=0.04,
    miss_c=0.05, miss_s=0.10, miss_sev=0.45, miss_ver=0.35,
    coh_shift=0.35, bsev_sd=0.30, prev_shift=0.25, ver_b=0.6, ver_sev=0.5,
)


def knobs(family, setting):
    k = dict(BASE)
    if setting == 1:
        k["noise_sd"] *= 1.7; k["focal_p"] *= 2.2
    elif setting == 2:
        k["tech_sd"] *= 1.9; k["vdiff"] *= 0.5; k["burst_p_pan"] *= 2.0; k["burst_p_pat"] *= 2.2
    if family == "referral":
        k["coh_shift"] *= 2.2; k["bsev_sd"] *= 2.0; k["prev_shift"] *= 2.0; k["ver_sev"] *= 1.8
    elif family == "normalization":
        k["gain_sd"] *= 1.9; k["off_bsd"] *= 2.0; k["jump_p"] = 0.6; k["drift_sd"] *= 2.0
    elif family == "contamination":
        for q in ("fault_p_pan", "fault_p_pat"):
            k[q] *= 2.5
        for q in ("burst_p_pan", "burst_p_pat"):
            k[q] *= 2.0
        k["burst_hi"] = 8
    elif family == "attrition":
        k["miss_c"] *= 2.6; k["miss_s"] *= 2.6; k["miss_sev"] *= 1.6; k["miss_ver"] *= 1.6
    return k


def _sig(a):
    return 1.0 / (1.0 + np.exp(-a))


def _logit(p):
    return np.log(p / (1 - p))


def make_center(seed, family, setting, score_fn):
    rng = np.random.default_rng(seed)
    K = knobs(family, setting)
    kc, ks = 2, 2
    # ---------- central biology ----------
    W, V = [], []
    for m in range(3):
        w = np.abs(rng.normal(0.55, 0.35, size=(16, kc))) * rng.choice([1, 1, 1, -1], size=(16, kc))
        w[:, 0] = np.abs(w[:, 0])
        v = rng.normal(0, 0.6, size=(16, ks))
        tot = (w ** 2).sum(1) + (v ** 2).sum(1)
        sc = np.sqrt((1 - K["eps_sd"] ** 2) / tot)
        W.append(w * sc[:, None]); V.append(v * sc[:, None])
    nf = kc + 3 * ks
    # two subtypes with own mean / covariance
    mu_t = rng.normal(0, 0.45, size=(2, nf))
    mu_t -= mu_t.mean(0)
    Ct = []
    for t in range(2):
        a = rng.normal(0, 0.25, size=(nf, nf))
        c = np.eye(nf) * rng.uniform(0.7, 1.2) + a @ a.T * 0.3
        d = np.sqrt(np.diag(c))
        Ct.append(np.linalg.cholesky(c / np.outer(d, d) * 0.85))
    gam = np.zeros(nf); gam[0] = 0.55; gam[kc:] = rng.normal(0.15, 0.1, size=3 * ks)
    batch_sev = rng.normal(0, K["bsev_sd"], size=NB)
    coh_mu = np.array([0.0, rng.normal(0, 0.2), 0.0])
    coh_mu[2] = coh_mu[1] + K["coh_shift"] * rng.choice([-1, 1])
    prev = np.clip(0.5 + np.array([0.0, rng.uniform(-1, 1), rng.uniform(-1, 1)]) * K["prev_shift"], 0.12, 0.88)

    def biology(n, cohort, batches):
        sev = batch_sev[batches] + coh_mu[cohort] + rng.normal(0, 1, size=n)
        typ = (rng.random(n) < prev[cohort]).astype(int)
        e = rng.normal(size=(n, nf))
        g = mu_t[typ] + np.einsum("nij,nj->ni", np.stack(Ct)[typ], e) + sev[:, None] * gam[None] * 0.6
        z = np.empty((n, 3, 16))
        for m in range(3):
            z[:, m] = g[:, :kc] @ W[m].T + g[:, kc + m * ks: kc + (m + 1) * ks] @ V[m].T
        z += K["eps_sd"] * rng.normal(size=z.shape)
        foc = np.zeros(z.shape, bool)
        has = rng.random((n, 3)) < K["focal_p"]
        for i, m in zip(*np.nonzero(has)):
            j = rng.integers(16)
            z[i, m, j] += rng.choice([-1, 1]) * rng.uniform(K["focal_lo"], K["focal_hi"])
            foc[i, m, j] = True
        return np.clip(z, -10.5, 10.5), foc, sev

    pb = np.repeat(np.arange(NB), NP // NB)
    xb = np.repeat(np.arange(NB), NPAT // NB)
    coh = np.where(np.arange(NPAT) < NH, 1, 2)
    zp, fp, sevp = biology(NP, 0, pb)
    zh, fh, sevh = biology(NH, 1, xb[:NH])
    ze, fe, seve = biology(NE, 2, xb[NH:])
    zx = np.concatenate([zh, ze]); fx = np.concatenate([fh, fe]); sevx = np.concatenate([sevh, seve])
    # ---------- versions ----------
    vb = rng.normal(0, K["ver_b"], size=NB)
    def versions(sev, b):
        return (rng.random(len(sev)) < _sig(vb[b] + K["ver_sev"] * sev)).astype(int)
    for _ in range(50):
        vp = versions(sevp, pb); vx = versions(sevx, xb)
        ok = all(0.08 < a.mean() < 0.92 for a in (vp, vx[:NH], vx[NH:]))
        if ok:
            break
    # ---------- local maps ----------
    A = np.empty((2, 3, 16, 16)); C = np.empty((2, 3, 16)); L = np.empty((2, 3, 16, 2))
    for m in range(3):
        base = np.diag(rng.uniform(K["diag_lo"], K["diag_hi"], 16))
        off = rng.normal(0, K["off_sd"], (16, 16)) * (rng.random((16, 16)) < K["off_dens"])
        np.fill_diagonal(off, 0)
        cb = rng.normal(0, K["csd"], 16)
        for v in range(2):
            dd = np.diag(rng.uniform(-0.18, 0.18, 16))
            do = rng.normal(0, K["off_sd"] * 1.1, (16, 16)) * (rng.random((16, 16)) < K["off_dens"])
            np.fill_diagonal(do, 0)
            A[v, m] = base + off + K["vdiff"] * (dd + do)
            C[v, m] = cb + K["vdiff"] * rng.normal(0, 0.3, 16)
            L[v, m] = rng.normal(0, K["tech_sd"], (16, 2))

    def local(z, ver, fault_p, burst_p):
        n = len(z)
        f = rng.normal(size=(n, 2))
        u = np.empty_like(z)
        for m in range(3):
            u[:, m] = (np.einsum("nij,nj->ni", A[ver, m], z[:, m]) + C[ver, m]
                       + np.einsum("nij,nj->ni", L[ver, m], f))
        u += K["noise_sd"] * rng.normal(size=u.shape)
        fl = rng.random(u.shape) < fault_p
        bur = rng.random((n, 3)) < burst_p
        for i, m in zip(*np.nonzero(bur)):
            ln = rng.integers(K["burst_lo"], K["burst_hi"] + 1)
            fl[i, m, rng.choice(16, ln, replace=False)] = True
        amp = rng.choice([-1, 1], size=u.shape) * rng.uniform(K["fault_lo"], K["fault_hi"], size=u.shape)
        u = u + np.where(fl, amp, 0.0)
        return u, fl

    up, flp = local(zp, vp, K["fault_p_pan"], K["burst_p_pan"])
    ux, flx = local(zx, vx, K["fault_p_pat"], K["burst_p_pat"])
    # ---------- export batch normalization ----------
    G = np.empty((NB, 3, 16)); O = np.empty((NB, 3, 16))
    lg = rng.normal(0, K["gain_sd"], (3, 16)); of = rng.normal(0, K["off_bsd"], (3, 16))
    for j in range(NB):
        if j > 0 and rng.random() < K["jump_p"]:
            lg = rng.normal(0, K["gain_sd"], (3, 16)); of = rng.normal(0, K["off_bsd"], (3, 16))
        else:
            lg = lg + rng.normal(0, K["drift_sd"], (3, 16)); of = of + rng.normal(0, K["drift_sd"], (3, 16))
        G[j] = np.exp(lg); O[j] = of
    central = zp.copy()
    loc = G[pb] * up + O[pb]
    x = G[xb] * ux + O[xb]
    # ---------- availability ----------
    sevz = (sevx - sevx.mean()) / sevx.std()
    pc = _sig(_logit(K["miss_c"]) + K["miss_sev"] * sevz + K["miss_ver"] * (2 * vx - 1))
    miss = rng.random(x.shape) < pc[:, None, None]
    ps = _sig(_logit(K["miss_s"]) + K["miss_sev"] * sevz + K["miss_ver"] * (2 * vx - 1))
    for m in (1, 2):
        drop = rng.random(NPAT) < ps * (1.0 if m == 1 else 0.8)
        miss[drop, m] = True
        keep = ~drop
        for i in np.nonzero(keep & ((~miss[:, m]).sum(1) < 4))[0]:
            idx = rng.choice(np.nonzero(miss[i, m])[0], 4 - (~miss[i, m]).sum(), replace=False)
            miss[i, m, idx] = False
    for i in np.nonzero((~miss[:, 0]).sum(1) < 8)[0]:
        idx = rng.choice(np.nonzero(miss[i, 0])[0], 8 - (~miss[i, 0]).sum(), replace=False)
        miss[i, 0, idx] = False
    x[miss] = np.nan
    z = zx.copy(); z[miss] = np.nan
    # ---------- outcomes ----------
    eta = 1.25 * score_fn(zx) + rng.normal(0, 0.35, NPAT)
    eta -= eta.mean()
    k_w = 1.25; lam = np.log(2) / 30.0 ** k_w
    T = (-np.log(rng.random(NPAT)) / (lam * np.exp(eta))) ** (1 / k_w)
    Cn = np.minimum(rng.uniform(30, 110, NPAT), rng.exponential(160, NPAT))
    obs = np.minimum(np.minimum(T, Cn), 72.0)
    ev = ((T <= Cn) & (T <= 72.0)).astype(float)
    tm = np.clip(np.ceil(obs), 1, 72)
    labels = np.column_stack([ev, tm])
    if not ((labels[:NH, 0] == 1) & (labels[:NH, 1] <= 12)).any():
        labels[0] = (1.0, 6.0)
    fault_lab = flx & ~miss
    focal_lab = fx & ~miss & ~flx
    return dict(central=central, local=loc, x=x, z=z, labels=labels,
                fault=fault_lab, focal=focal_lab, version=vx, batch=xb)
