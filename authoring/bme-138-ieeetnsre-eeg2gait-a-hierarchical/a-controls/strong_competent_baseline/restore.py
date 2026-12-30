# Strong competent Round 2 causal baseline:
# Full 19-state 3-DOF moving-cap IEKF (dx, dy, theta) + 3-DOF cap-slip GLRT +
# +/-65 uV amplifier rail-clipping mask + causal AR(4) bank-dropout predictor +
# standard per-channel Huber IRLS and single-exponential pop/variance tracking.
# (Omits <30 mm adjacent sweat-bridge coupling, 2-state biphasic rebound KF, and
# continuous multi-level impedance gain KF.)
from scipy.linalg import solve

n = len(eeg)
z_out = np.empty((n, 12), dtype=np.float64)
d_out = np.empty((n, 2), dtype=np.float64)
if n == 0:
    return z_out, d_out

C = len(sigma)
inv_sig = 1.0 / np.maximum(sigma, 1e-6)
harmonic = np.arange(1, 4, dtype=np.float64)
G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]

S = 19
F_tr = np.eye(S, dtype=np.float64)
F_tr[np.arange(7), np.arange(7) + 7] = 1.0
F_tr[0, 14] = 0.5; F_tr[7, 14] = 1.0
F_tr[1, 15] = 0.5; F_tr[8, 15] = 1.0
F_tr[4, 16] = 0.5; F_tr[11, 16] = 1.0
F_tr[5, 17] = 0.5; F_tr[12, 17] = 1.0
F_tr[6, 18] = 0.5; F_tr[13, 18] = 1.0
F_tr[16:19, 16:19] *= 0.97

init_sd = np.array([
    0.70, 0.70, 0.35, 0.35, 1.65, 1.65, 0.035,
    0.025, 0.025, 0.011, 0.011, 0.016, 0.016, 0.0004,
    0.0015, 0.0015, 0.0025, 0.0025, 0.00006,
], dtype=np.float64)
dyn_noise = np.array([
    0.0007, 0.0007, 0.00105, 0.00105, 0.0020, 0.0020, 0.000045,
    0.00025, 0.00025, 0.00031, 0.00031, 0.00045, 0.00045, 0.000012,
    0.000034, 0.000034, 0.00014, 0.00014, 0.0000035,
], dtype=np.float64) ** 2

cov = np.diag(init_sd ** 2)
cov[7, 8] = cov[8, 7] = 0.65 * init_sd[7] * init_sd[8]
cov[14, 15] = cov[15, 14] = 0.45 * init_sd[14] * init_sd[15]
state = np.zeros(S, dtype=np.float64)
state[7:9] = 0.065
I7 = np.eye(7)
I8 = np.eye(8)
agility_idx = np.array([14, 15, 9, 10])
opposition = np.array([-1.0, 1.0])

# Simple per-channel residual variance EWMA + scalar single-exponential pop tracker (no gain KF, no sweat-bridge matrix)
var_ewma = np.ones(C, dtype=np.float64)
pop_scalar = np.zeros(C, dtype=np.float64)
pop_var = np.zeros(C, dtype=np.float64)

lead_w0 = lead * inv_sig[:, None]
gx_w0 = gradient[0] * inv_sig[:, None]
gy_w0 = gradient[1] * inv_sig[:, None]
gt_w0 = G_theta * inv_sig[:, None]
nuis_w0 = nuisance * inv_sig[:, None]
b_hist = np.zeros((4, 8), dtype=np.float64)
b_var = np.full(8, 1.0, dtype=np.float64)
b_norm = np.zeros((8, 4, 4), dtype=np.float64)
b_cross = np.zeros((8, 4), dtype=np.float64)
b_floor = 1.0 / np.maximum(np.sum(nuis_w0 ** 2, axis=0), 1e-9)
ar_diag = np.arange(4)

slip_mem = np.array([0.0, 0.66, 0.86, 0.94])
slip_info = np.zeros((4, 3, 3), dtype=np.float64)
slip_var = np.zeros((4, 3, 3), dtype=np.float64)
slip_score = np.zeros((4, 3), dtype=np.float64)
slip_cooldown = 0
bank_age = 0
gait_ev = np.zeros(4, dtype=np.float64)
emitted = np.zeros(4, dtype=np.float64)
last_rate = np.zeros(4, dtype=np.float64)

def motor(params):
    ph = params[:2, None] * harmonic[None, :]
    c, s = np.cos(ph), np.sin(ph)
    w = np.stack((c, s), axis=-1).reshape(2, 6)
    dv = (np.stack((-s, c), axis=-1) * harmonic[None, :, None]).reshape(2, 6)
    return (w * params[2:4, None]).reshape(12), w, dv

def start_init(y_w, nom_w, art_w):
    rem = art_w @ solve(art_w.T @ art_w + 1e-7 * I8, art_w.T, assume_a='pos', check_finite=False)
    proj = np.eye(len(y_w)) - rem
    sig_p = proj @ y_w
    nom_p = (proj @ nom_w).reshape(-1, 2, 6)
    ph_g = np.arange(96) * (2.0 * np.pi / 96.0)
    lp = np.repeat(ph_g, 9)
    rp = lp + np.pi + np.tile(np.linspace(-0.52, 0.52, 9), 96)
    def mk(vals, mp):
        pv = vals[:, None] * harmonic[None, :]
        wv = np.stack((np.cos(pv), np.sin(pv)), axis=-1).reshape(-1, 6)
        return mp @ wv.T
    L_b, R_b = mk(lp, nom_p[:, 0]), mk(rp, nom_p[:, 1])
    ll = np.sum(L_b * L_b, axis=0) + 1e-10
    rr = np.sum(R_b * R_b, axis=0) + 1e-10
    lr = np.sum(L_b * R_b, axis=0)
    ly, ry = sig_p @ L_b, sig_p @ R_b
    det = np.maximum(ll * rr - lr * lr, 1e-10)
    aL = np.clip((rr * ly - lr * ry) / det, 0.5, 1.35)
    aR = np.clip((ry - lr * aL) / rr, 0.5, 1.35)
    aL = np.clip((ly - lr * aR) / ll, 0.5, 1.35)
    en = ll * aL ** 2 + rr * aR ** 2 + 2.0 * lr * aL * aR - 2.0 * (ly * aL + ry * aR)
    k = int(np.argmin(en))
    return np.array([lp[k], rp[k], aL[k], aR[k]], dtype=np.float64)

for t in range(n):
    row_raw = eeg[t]
    finite = np.isfinite(row_raw)
    saturated = finite & (np.abs(row_raw) >= 64.99)
    avail = finite & (~saturated)
    count = int(np.count_nonzero(avail))
    bank_age = bank_age + 1 if count < 19 else 0

    if t > 0:
        state = F_tr @ state
        cov = F_tr @ cov @ F_tr.T
        cov.flat[::(S + 1)] += dyn_noise
        agility = 5.0 * np.maximum(np.abs(gait_ev) - 2.0, 0.0)
        cov[agility_idx, agility_idx] += dyn_noise[agility_idx] * agility
        cov[14, 15] += 0.48 * dyn_noise[14]
        cov[15, 14] += 0.48 * dyn_noise[15]
        if count < 19:
            state[14:16] *= 0.94; state[9:11] *= 0.96; state[11:14] *= 0.97
        state[2:4] = np.clip(state[2:4], 0.5, 1.35)
        state[4:6] = np.clip(state[4:6], -4.5, 4.5)
        state[6] = np.clip(state[6], -0.085, 0.085)

    pop_scalar *= 0.975
    pop_var *= 0.970

    if t == 0:
        if count >= 12:
            state[:4] = start_init(row_raw[avail] * inv_sig[avail], lead_w0[avail], nuis_w0[avail])
        else:
            state[:4] = np.array([0.0, np.pi, 0.95, 0.95])
    if count == 0:
        emitted = state[:4].copy(); last_rate = state[7:11].copy()
        z_out[t] = motor(emitted)[0]; d_out[t] = np.clip(state[4:6], -4.5, 4.5)
        gait_ev *= 0.69; slip_info.fill(0.0); slip_var.fill(0.0); slip_score.fill(0.0)
        continue

    av_idx = np.nonzero(avail)[0]
    inv_s_a = inv_sig[av_idx]
    nom = lead_w0[av_idx]; gx = gx_w0[av_idx]; gy = gy_w0[av_idx]; gt = gt_w0[av_idx]; art = nuis_w0[av_idx]
    y = (row_raw[av_idx] - pop_scalar[av_idx]) * inv_s_a
    base_w = 1.0 / np.maximum(var_ewma[av_idx] + pop_var[av_idx] * (inv_s_a ** 2), 0.7)

    b_guess = b_hist[0].copy()
    if t >= 6:
        reg = b_norm.copy()
        reg[:, ar_diag, ar_diag] += 2.0 * b_floor[:, None] + 1e-8
        ar = np.linalg.solve(reg, b_cross[:, :, None])[:, :, 0]
        b_guess = np.sum(ar * b_hist.T, axis=1)
        b_guess = np.clip(b_guess, b_hist[0] - 4.0 * np.sqrt(b_var), b_hist[0] + 4.0 * np.sqrt(b_var))
    nuis_unc = (2.5 + 0.25 * bank_age) if count < 24 else 5000.0
    b_prec = 1.0 / (np.maximum(b_var, 2.0 * b_floor) * nuis_unc)
    if t < 10:
        b_prec *= 0.04

    prior = state[:7].copy()
    params = prior.copy()

    def fit_frame(par, pri, info, n_it):
        w = base_w
        for it in range(n_it):
            src, wv, dv = motor(par)
            maps = nom + par[4] * gx + par[5] * gy + par[6] * gt
            fld = maps @ src
            sens = np.column_stack((
                maps[:, :6] @ (dv[0] * par[2]),
                maps[:, 6:] @ (dv[1] * par[3]),
                maps[:, :6] @ wv[0], maps[:, 6:] @ wv[1],
                gx @ src, gy @ src, gt @ src,
            ))
            rem = y - fld
            wa = art.T * w
            an = wa @ art
            an.flat[::9] += b_prec + 1e-8
            rhs = np.column_stack((wa @ sens, wa @ rem + b_prec * b_guess))
            prof = solve(an, rhs, assume_a='pos', check_finite=False)
            adj = sens - art @ prof[:, :7]
            res = rem - art @ prof[:, 7]
            ws = sens.T * w
            norm = 0.5 * (ws @ adj + (ws @ adj).T)
            sc = ws @ res
            post = solve(norm + info + 1e-9 * I7, I7, assume_a='pos', check_finite=False)
            step = post @ (sc - info @ (par - pri))
            if it == n_it - 1:
                break
            par = par + np.clip(step, [-0.28, -0.28, -0.30, -0.30, -1.3, -1.3, -0.035],
                                      [ 0.28,  0.28,  0.30,  0.30,  1.3,  1.3,  0.035])
            par[2:4] = np.clip(par[2:4], 0.5, 1.35)
            par[4:6] = np.clip(par[4:6], -4.5, 4.5)
            par[6] = np.clip(par[6], -0.085, 0.085)
            std_r = np.abs(res - adj @ step) * np.sqrt(base_w)
            w = base_w / (1.0 + (std_r / (3.8 if it == 0 else 2.85)) ** 4)
        return par, step, post, norm, sc, prof, adj, an, res, w

    def inv_prior():
        return solve(cov[:7, :7] + 1e-10 * I7, I7, assume_a='pos', check_finite=False)

    info = inv_prior()
    meas = fit_frame(params, prior, info, 6 if t < 3 else 4)
    params, step, post, norm, sc = meas[:5]

    if t >= 3 and count >= 24:
        gait_n = norm[:4, :4] + 1e-6 * np.eye(4)
        reg_c = solve(gait_n, norm[:4, 4:], assume_a='pos', check_finite=False).T
        sp_info = 0.5 * ((norm[4:, 4:] - reg_c @ norm[:4, 4:]) + (norm[4:, 4:] - reg_c @ norm[:4, 4:]).T)
        sp_score = sc[4:] - reg_c @ sc[:4] + sp_info @ (params[4:] - prior[4:])
        slip_info = slip_mem[:, None, None] * slip_info + sp_info
        slip_var = (slip_mem ** 2)[:, None, None] * slip_var + sp_info
        slip_score = slip_mem[:, None] * slip_score + sp_score
        sc_mm = np.array([1.0, 1.0, 1.0 / 70.0])
        S_mat = np.outer(sc_mm, sc_mm)
        shifts_mm = np.linalg.solve(slip_info * S_mat[None] + 0.20 * np.eye(3), (slip_score * sc_mm[None])[:, :, None])[:, :, 0]
        sig_stat = np.sum((slip_score * sc_mm[None]) * np.linalg.solve(slip_var * S_mat[None] + 0.20 * np.eye(3), (slip_score * sc_mm[None])[:, :, None])[:, :, 0], axis=1)
        shift_norm = np.linalg.norm(shifts_mm, axis=1)
        trig = (sig_stat > np.array([28.0, 23.0, 21.0, 22.0])) & (shift_norm > 0.40) & (shift_norm < 5.5)
        if slip_cooldown == 0 and np.any(trig):
            best = int(np.argmax(np.where(trig, sig_stat, 0.0)))
            cand_sh = shifts_mm[best] * sc_mm
            cand_sh[:2] = np.clip(cand_sh[:2], -3.4, 3.4)
            cand_sh[2] = float(np.clip(cand_sh[2], -0.060, 0.060))
            prior[4:6] = np.clip(prior[4:6] + cand_sh[:2], -4.5, 4.5)
            prior[6] = np.clip(prior[6] + cand_sh[2], -0.085, 0.085)
            cov[4, 4] += 0.25; cov[5, 5] += 0.25; cov[6, 6] += 0.00025
            state[11:14] *= 0.85; state[16:19] *= 0.85
            info = inv_prior(); params[4:] = prior[4:]
            meas = fit_frame(params, prior, info, 5)
            params, step, post = meas[:3]
            slip_info.fill(0.0); slip_var.fill(0.0); slip_score.fill(0.0)
            slip_cooldown = 5
    else:
        slip_info *= slip_mem[:, None, None]; slip_var *= (slip_mem ** 2)[:, None, None]; slip_score *= slip_mem[:, None]
    slip_cooldown = max(slip_cooldown - 1, 0)

    upd = params + step
    rel_p = (opposition @ upd[:2]) % (2.0 * np.pi) - np.pi
    exc = rel_p - np.clip(rel_p, -0.5, 0.5)
    pc = post[:2, :2] @ opposition
    upd[:2] -= exc * pc / max(float(opposition @ pc), 1e-12)
    upd[2:4] = np.clip(upd[2:4], 0.5, 1.35)
    upd[4:6] = np.clip(upd[4:6], -4.5, 4.5)
    upd[6] = np.clip(upd[6], -0.085, 0.085)

    exp_u = np.sqrt(np.maximum(cov.diagonal()[:4] - post.diagonal()[:4], 1e-13))
    gait_ev = 0.69 * gait_ev + np.clip((upd[:4] - prior[:4]) / exp_u, -4.0, 4.0)
    cond = cov[7:, :7] @ info
    state[7:] += cond @ (upd - prior)
    state[:7] = upd
    state[7:9] = np.clip(state[7:9], 0.5 * 2.0 * np.pi / 100.0, 1.7 * 2.0 * np.pi / 100.0)
    state[9:11] = np.clip(state[9:11], -0.025, 0.025)
    state[11:13] = np.clip(state[11:13], -0.10, 0.10)
    state[13] = np.clip(state[13], -0.0025, 0.0025)
    state[14:16] = np.clip(state[14:16], -0.005, 0.005)
    state[16:18] = np.clip(state[16:18], -0.009, 0.009)
    state[18] = np.clip(state[18], -0.0002, 0.0002)

    cp = cond @ post
    cov[7:, 7:] += (cp - cov[7:, :7]) @ cond.T
    cov[7:, :7] = cp; cov[:7, 7:] = cp.T; cov[:7, :7] = post
    cov = 0.5 * (cov + cov.T)

    rate = state[7:11]
    if t <= 1:
        emitted = state[:4].copy()
    else:
        integ = emitted + 0.5 * (rate + last_rate)
        diff = integ - state[:4]
        emitted = state[:4] + 0.55 * diff / (1.0 + np.abs(diff) / 0.04)
        emitted[2:] = np.clip(emitted[2:], 0.5, 1.35)
    last_rate = rate.copy()
    z_out[t] = motor(emitted)[0]
    d_out[t] = state[4:6]

    prof, adj, bn_fit, res, w_used = meas[5:]
    moved = upd - params
    b_fit = prof[:, 7] - prof[:, :7] @ moved
    if count >= 25:
        b_err = b_fit - b_guess
        b_var = 0.952 * b_var + 0.048 * np.minimum(b_err ** 2, 30.0 * (b_var + b_floor))
        feats = b_hist.T
        b_norm = 0.984 * b_norm + feats[:, :, None] * feats[:, None, :]
        b_cross = 0.984 * b_cross + b_fit[:, None] * feats
    b_hist[1:] = b_hist[:-1]; b_hist[0] = b_fit

    # Standard residual variance inflation & single-exponential pop tracker (no bridge/gain/biphasic model)
    if count >= 22:
        r_u = res - adj @ moved
        var_ewma[av_idx] = np.clip(0.92 * var_ewma[av_idx] + 0.08 * np.minimum(r_u ** 2, 30.0), 0.9, 14.0)
        onset = np.abs(r_u) > 7.5
        if 0 < np.count_nonzero(onset) <= 3:
            chs = av_idx[onset]
            pop_scalar[chs] += r_u[onset] * sigma[chs]
            pop_var[chs] += 6.0

return z_out, d_out
