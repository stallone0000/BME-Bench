        if not hasattr(self, '_epoch'):
            self._epoch = 0
            self._K_fft = None
            self._K_fft32 = None
            self._bank_state_box = [None]
        if self._K_fft is None:
            self._K_fft = _sfft.rfft(kernel, n=_FFT_N, axis=-1)
            self._K_fft32 = self._K_fft.astype(np.complex64)
        q_noise = _SpectralNoise.from_quiet(quiet[:, :1200])
        G0, tau0, phi0, _ = _calibrate_r2(quiet, self._K_fft, self._epoch, self._bank_state_box[0], q_noise)
        r_noise = q_noise.with_radar_extra(radar, low_band_only=True)
        eng = _RadarEngine(radar, self._K_fft32, G0, tau0, phi0, r_noise)
        pairs = eng.detect_initial_beats(int(count))
        self._epoch += 1
        return {
            "eng": eng,
            "q_noise": q_noise,
            "pairs": pairs,
            "count": int(count),
            "bank_state_box": self._bank_state_box,
        }


import math
import numpy as np
from scipy import fft as _sfft, linalg as _slinalg, ndimage as _sndimage, signal as _ssignal
from scipy.sparse.linalg import LinearOperator as _LinearOperator, cg as _cg

_FFT_N = 128
_OMEGA = 2.0 * math.pi * np.arange(_FFT_N // 2 + 1, dtype=np.float64) / _FFT_N
_OMEGA32 = _OMEGA.astype(np.float32)
_PI32 = np.float32(math.pi)
_BANK_OF_RX = np.arange(50, dtype=np.int64) // 10
_BANK_X = (np.arange(5, dtype=np.float64) - 2.0) / 2.0
_BANK_Q = _BANK_X ** 2 - 0.5
_U_NODES = np.array([0.0, 0.5, 1.0], dtype=np.float64)


def _lagrange3_weights(u: np.ndarray) -> np.ndarray:
    return np.column_stack(((1.0 - u) * (1.0 - 2.0 * u), 4.0 * u * (1.0 - u), u * (2.0 * u - 1.0)))


def _gauss_psd(omega: np.ndarray, sigma: float) -> np.ndarray:
    offsets = np.arange(-6, 7, dtype=np.float64)
    taps = np.exp(-0.5 * (offsets / sigma) ** 2)
    taps /= taps.sum()
    return (taps @ np.cos(offsets[:, None] * omega[None, :])) ** 2


def _eval_bank_response(K_fft_bank: np.ndarray, G: float, tau: float, phi: float) -> np.ndarray:
    mult = np.exp(1j * (phi - _OMEGA * tau))
    mult[0] = math.cos(phi)
    mult[-1] = math.cos(phi - math.pi * tau)
    H = _sfft.irfft(K_fft_bank * mult, n=_FFT_N, axis=-1)[..., :65] * G
    H[..., 0] = 0.0
    H[..., -1] = 0.0
    return H


def _eval_banks_batch(K_fft_sub: np.ndarray, logG: np.ndarray, tau: np.ndarray, phi: np.ndarray):
    G = np.exp(logG)[:, :, None, None]
    ang = phi[:, :, None] - tau[:, :, None] * _OMEGA[None, None, :]
    mult = np.cos(ang) + 1j * np.sin(ang)
    mult[..., 0] = np.cos(phi)
    mult[..., -1] = np.cos(phi - math.pi * tau)

    dt_m = (-1j * _OMEGA[None, None, :]) * mult
    dt_m[..., 0] = 0.0
    dt_m[..., -1] = math.pi * np.sin(phi - math.pi * tau)

    dp_m = 1j * mult
    dp_m[..., 0] = -np.sin(phi)
    dp_m[..., -1] = -np.sin(phi - math.pi * tau)

    m_all = np.stack((mult, dt_m, dp_m), axis=0)[:, :, :, None, :]
    res = _sfft.irfft(K_fft_sub[None, :, :, :, :] * m_all, n=_FFT_N, axis=-1)[..., :65] * G[None, :, :, :, :]
    res[..., 0] = 0.0
    res[..., -1] = 0.0
    return res[0], res[1], res[2]


def _eval_drift_nodes(K_fft32: np.ndarray, G0: np.ndarray, tau0: np.ndarray, phi0: np.ndarray, dr_par: np.ndarray, need_derivs: bool = False):
    dt_b = dr_par[0] * _BANK_X + dr_par[1] * _BANK_Q
    dG_b = dr_par[2] * _BANK_X + dr_par[3] * _BANK_Q
    dp_b = dr_par[4] * _BANK_X + dr_par[5] * _BANK_Q
    Gb = (G0[None, :, :] * np.exp(_U_NODES[:, None, None] * dG_b[None, None, :]))[:, :, _BANK_OF_RX].astype(np.float32)
    tb = (tau0[None, :, :] + _U_NODES[:, None, None] * dt_b[None, None, :])[:, :, _BANK_OF_RX].astype(np.float32)
    pb = (phi0[None, :, :] + _U_NODES[:, None, None] * dp_b[None, None, :])[:, :, _BANK_OF_RX].astype(np.float32)
    ang = pb[:, :, :, None] - tb[:, :, :, None] * _OMEGA32[None, None, None, :]
    mult = np.cos(ang) + np.complex64(1j) * np.sin(ang)
    mult[..., 0] = np.cos(pb)
    mult[..., -1] = np.cos(pb - _PI32 * tb)

    H = _sfft.irfft(K_fft32[None, :, :, :, :] * mult[:, :, None, :, :], n=_FFT_N, axis=-1)[..., :65] * Gb[:, :, None, :, None]
    H[..., 0] = 0.0
    H[..., -1] = 0.0
    if not need_derivs:
        return H

    dt_m = (np.complex64(-1j) * _OMEGA32[None, None, None, :]) * mult
    dt_m[..., 0] = 0.0
    dt_m[..., -1] = _PI32 * np.sin(pb - _PI32 * tb)
    dHt = _sfft.irfft(K_fft32[None, :, :, :, :] * dt_m[:, :, None, :, :], n=_FFT_N, axis=-1)[..., :65] * Gb[:, :, None, :, None]
    dHt[..., 0] = 0.0
    dHt[..., -1] = 0.0

    dp_m = np.complex64(1j) * mult
    dp_m[..., 0] = -np.sin(pb)
    dp_m[..., -1] = -np.sin(pb - _PI32 * tb)
    dHp = _sfft.irfft(K_fft32[None, :, :, :, :] * dp_m[:, :, None, :, :], n=_FFT_N, axis=-1)[..., :65] * Gb[:, :, None, :, None]
    dHp[..., 0] = 0.0
    dHp[..., -1] = 0.0
    return H, dHt, dHp


class _SpectralNoise:
    def __init__(self, scale: np.ndarray, loadings_shared: np.ndarray, loadings_extra=None):
        self.scale = scale.astype(np.float64)
        self.shared = loadings_shared.astype(np.float64)
        self.extra = None if loadings_extra is None else loadings_extra.astype(np.float64)

    @classmethod
    def from_quiet(cls, quiet_bg: np.ndarray) -> "_SpectralNoise":
        length = quiet_bg.shape[-1]
        spec = _sfft.rfft(_ssignal.detrend(quiet_bg, axis=-1), axis=-1)
        omega = 2.0 * math.pi * _sfft.rfftfreq(length)
        hi = omega >= 1.7
        var = np.sum(np.abs(spec[:, hi]) ** 2, axis=1) / (length * int(hi.sum()))
        var = np.clip(var, 0.30 ** 2, 3.0 ** 2)
        scale = np.sqrt(var)
        band = (omega >= 0.06) & (omega <= 0.85)
        s_sh = _gauss_psd(omega[band], 1.5)
        w_spec = spec[:, band] / scale[:, None]
        cov = (w_spec @ w_spec.conj().T).real / (length * band.sum()) - np.eye(50)
        vals, vecs = _slinalg.eigh(cov, subset_by_index=(46, 49))
        loadings = scale[:, None] * vecs * np.sqrt(np.maximum(vals, 0.0) / float(np.mean(s_sh)))
        return cls(scale, loadings, None)

    def with_radar_extra(self, radar_residual: np.ndarray, low_band_only: bool = True) -> "_SpectralNoise":
        length = radar_residual.shape[-1]
        spec = _sfft.rfft(_ssignal.detrend(radar_residual, axis=-1), axis=-1)
        omega = 2.0 * math.pi * _sfft.rfftfreq(length)
        band = ((omega >= 0.05) & (omega <= 0.36)) if low_band_only else ((omega >= 0.06) & (omega <= 0.85))
        if not np.any(band):
            return _SpectralNoise(self.scale, self.shared, np.zeros((50, 2), dtype=np.float64))
        if low_band_only:
            ws = self.shared / self.scale[:, None]
            Q, _ = _slinalg.qr(ws, mode="economic")
            P_orth = np.eye(50) - Q @ Q.T
            samples = P_orth @ (spec[:, band] / self.scale[:, None])
            cov = (samples @ samples.conj().T).real / (length * band.sum()) - P_orth
            vals, vecs = _slinalg.eigh(cov, subset_by_index=(48, 49))
            s_ex = _gauss_psd(omega[band], 1.25)
            extra = self.scale[:, None] * vecs * np.sqrt(np.maximum(vals, 0.0) / float(np.mean(s_ex)))
            return _SpectralNoise(self.scale, self.shared, extra)
        w_spec = spec[:, band] / self.scale[:, None]
        cov_all = (w_spec @ w_spec.conj().T).real / (length * band.sum()) - np.eye(50)
        vals6, vecs6 = _slinalg.eigh(cov_all, subset_by_index=(44, 49))
        ws = self.shared / self.scale[:, None]
        Q_sh, _ = _slinalg.qr(ws, mode="economic")
        overlap = np.sum((Q_sh.T @ vecs6) ** 2, axis=0)
        order = np.argsort(overlap)
        ex_idx, sh_idx = order[:2], order[2:]
        s_sh = float(np.mean(_gauss_psd(omega[band], 1.5)))
        s_ex = float(np.mean(_gauss_psd(omega[band], 1.25)))
        shared = self.scale[:, None] * vecs6[:, sh_idx] * np.sqrt(np.maximum(vals6[sh_idx], 0.0) / s_sh)
        extra = self.scale[:, None] * vecs6[:, ex_idx] * np.sqrt(np.maximum(vals6[ex_idx], 0.0) / s_ex)
        return _SpectralNoise(self.scale, shared, extra)

    def make_operators_f32(self, length: int):
        inv_std = (1.0 / self.scale).astype(np.float64)
        omega = 2.0 * math.pi * _sfft.rfftfreq(length)
        psd_sh = _gauss_psd(omega, 1.5)
        hp = np.sqrt(-np.expm1(-((omega / 0.045) ** 4)))
        hp2 = hp * hp

        M_sh = self.shared * inv_std[:, None]
        if self.extra is not None:
            M_ex = self.extra * inv_std[:, None]
            M = np.hstack([M_sh, M_ex])
            psd_ex = _gauss_psd(omega, 1.25)
            d_psd = np.vstack([np.repeat(psd_sh[None, :], 4, axis=0), np.repeat(psd_ex[None, :], 2, axis=0)])
        else:
            M = M_sh
            d_psd = np.repeat(psd_sh[None, :], 4, axis=0)

        s_sq = np.sum(M * M, axis=0)
        U_c = np.ascontiguousarray((M / np.sqrt(np.maximum(s_sq, 1e-18))[None, :]).astype(np.float32))
        UT = np.ascontiguousarray(U_c.T)
        lam = 1.0 + s_sq[:, None] * d_psd
        w_att = np.ascontiguousarray(np.repeat((1.0 / np.sqrt(lam) - 1.0).astype(np.float32), 2, axis=1))
        p_att = np.ascontiguousarray(np.repeat((1.0 / lam - 1.0).astype(np.float32), 2, axis=1))
        inv32 = inv_std.astype(np.float32)[:, None]
        hp_r = np.ascontiguousarray(np.repeat(hp.astype(np.float32), 2))[None, :]
        hp2_inv = np.ascontiguousarray(inv32 * np.repeat(hp2.astype(np.float32), 2)[None, :])

        def _w2d(sp: np.ndarray) -> np.ndarray:
            sc_r = np.ascontiguousarray(sp * inv32).view(np.float32)
            return ((sc_r + U_c @ (w_att * (UT @ sc_r))) * hp_r).view(np.complex64)

        def _p2d(sp: np.ndarray) -> np.ndarray:
            sc_r = np.ascontiguousarray(sp * inv32).view(np.float32)
            return ((sc_r + U_c @ (p_att * (UT @ sc_r))) * hp2_inv).view(np.complex64)

        def _wp2d(sp: np.ndarray):
            sc_r = np.ascontiguousarray(sp * inv32).view(np.float32)
            pr = UT @ sc_r
            sw = ((sc_r + U_c @ (w_att * pr)) * hp_r).view(np.complex64)
            sp_out = ((sc_r + U_c @ (p_att * pr)) * hp2_inv).view(np.complex64)
            return sw, sp_out

        def whiten(spectrum: np.ndarray) -> np.ndarray:
            if spectrum.ndim == 2:
                return _w2d(spectrum)
            out = np.empty_like(spectrum)
            for b in range(spectrum.shape[0]):
                out[b] = _w2d(spectrum[b])
            return out

        def precision(spectrum: np.ndarray) -> np.ndarray:
            if spectrum.ndim == 2:
                return _p2d(spectrum)
            out = np.empty_like(spectrum)
            for b in range(spectrum.shape[0]):
                out[b] = _p2d(spectrum[b])
            return out

        def whiten_and_prec(spectrum: np.ndarray):
            if spectrum.ndim == 2:
                return _wp2d(spectrum)
            sw = np.empty_like(spectrum)
            sp_out = np.empty_like(spectrum)
            for b in range(spectrum.shape[0]):
                sw[b], sp_out[b] = _wp2d(spectrum[b])
            return sw, sp_out

        return whiten, precision, whiten_and_prec

    def make_pilot_whiten(self, length: int, extra_var=None):
        var = self.scale ** 2
        has_ev = extra_var is not None and bool(np.any(extra_var > 0.0))
        if has_ev:
            var = var + extra_var
        inv_std = 1.0 / np.sqrt(var)
        omega = 2.0 * math.pi * _sfft.rfftfreq(length)
        psd_sh = _gauss_psd(omega, 1.5)
        hp = np.sqrt(-np.expm1(-((omega / 0.045) ** 4)))
        M = self.shared * inv_std[:, None]
        inv32 = inv_std.astype(np.float32)[:, None]

        if not has_ev:
            s_sq = np.sum(M * M, axis=0)
            U_c = np.ascontiguousarray((M / np.sqrt(np.maximum(s_sq, 1e-18))[None, :]).astype(np.float32))
            UT = np.ascontiguousarray(U_c.T)
            lam = 1.0 + s_sq[:, None] * psd_sh[None, :]
            w_att = np.ascontiguousarray(np.repeat((1.0 / np.sqrt(lam) - 1.0).astype(np.float32), 2, axis=1))
            hp_r = np.ascontiguousarray(np.repeat(hp.astype(np.float32), 2))[None, :]

            def whiten(spectrum: np.ndarray) -> np.ndarray:
                if spectrum.ndim == 2:
                    sc_r = np.ascontiguousarray(spectrum * inv32).view(np.float32)
                    return ((sc_r + U_c @ (w_att * (UT @ sc_r))) * hp_r).view(np.complex64)
                out = np.empty_like(spectrum)
                for b in range(spectrum.shape[0]):
                    sc_r = np.ascontiguousarray(spectrum[b] * inv32).view(np.float32)
                    out[b] = ((sc_r + U_c @ (w_att * (UT @ sc_r))) * hp_r).view(np.complex64)
                return out

            return whiten

        U, R = _slinalg.qr(M, mode="economic")
        k = U.shape[1]
        Rd = R[None, :, :] * psd_sh[:, None, None]
        A = np.matmul(Rd, R.T[None, :, :]) + np.eye(k)[None, :, :]
        lam, V = np.linalg.eigh(A)
        lam = np.maximum(lam, 1.0)
        W_core = np.ascontiguousarray(np.matmul(V * (1.0 / np.sqrt(lam) - 1.0)[:, None, :], np.swapaxes(V, 1, 2)).astype(np.float32))
        UT = np.ascontiguousarray(U.T.astype(np.float32))
        U_c = np.ascontiguousarray(U.astype(np.float32))
        hp32 = hp.astype(np.float32)
        n_f = len(omega)

        def whiten(spectrum: np.ndarray) -> np.ndarray:
            sc = spectrum * inv32
            if sc.ndim == 2:
                sc_r = np.ascontiguousarray(sc).view(np.float32)
                proj_r = (UT @ sc_r).reshape(k, n_f, 2)
                corr_r = np.matmul(W_core, proj_r.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(k, 2 * n_f)
                return (sc_r + U_c @ corr_r).view(np.complex64) * hp32[None, :]
            B = sc.shape[0]
            sc_r = np.ascontiguousarray(sc).view(np.float32)
            proj_r = np.matmul(UT, sc_r).reshape(B, k, n_f, 2)
            p_f = proj_r.transpose(2, 1, 0, 3).reshape(n_f, k, 2 * B)
            c_f = np.matmul(W_core, p_f).reshape(n_f, k, B, 2).transpose(2, 1, 0, 3).reshape(B, k, 2 * n_f)
            return (sc_r + np.matmul(U_c, c_f)).view(np.complex64) * hp32[None, None, :]

        return whiten


def _scan_bank_single_vib(K_fft_b0_bank: np.ndarray, obs_bank: np.ndarray, inv_var_bank: np.ndarray):
    tau_grid = np.linspace(-2.2, 2.2, 19)
    w = inv_var_bank[:, None]
    mult0 = np.exp(-1j * tau_grid[:, None] * _OMEGA[None, :])
    mult0[:, 0] = 1.0
    mult0[:, -1] = np.cos(-math.pi * tau_grid)
    mult1 = 1j * mult0
    mult1[:, 0] = 0.0
    mult1[:, -1] = np.sin(math.pi * tau_grid)
    B0 = _sfft.irfft(K_fft_b0_bank[None, :, :] * mult0[:, None, :], n=_FFT_N, axis=-1)[..., :65]
    B1 = _sfft.irfft(K_fft_b0_bank[None, :, :] * mult1[:, None, :], n=_FFT_N, axis=-1)[..., :65]
    B0[..., 0] = B0[..., -1] = 0.0
    B1[..., 0] = B1[..., -1] = 0.0
    wB0 = B0 * w[None, :, :]
    wB1 = B1 * w[None, :, :]
    g00 = np.sum(wB0 * B0, axis=(1, 2))
    g11 = np.sum(wB1 * B1, axis=(1, 2))
    g01 = np.sum(wB0 * B1, axis=(1, 2))
    y0 = np.sum(wB0 * obs_bank[None, :, :], axis=(1, 2))
    y1 = np.sum(wB1 * obs_bank[None, :, :], axis=(1, 2))
    det = np.maximum(g00 * g11 - g01 * g01, 1e-12)
    u = (g11 * y0 - g01 * y1) / det
    v = (g00 * y1 - g01 * y0) / det
    G_c = np.clip(np.hypot(u, v), 0.68, 1.32)
    phi_c = np.clip(np.arctan2(v, u), -1.10, 1.10)
    uc, vc = G_c * np.cos(phi_c), G_c * np.sin(phi_c)
    sc = 2.0 * (uc * y0 + vc * y1) - (uc * uc * g00 + 2.0 * uc * vc * g01 + vc * vc * g11)
    ix = int(np.argmax(sc))
    return float(G_c[ix]), float(tau_grid[ix]), float(phi_c[ix]), float(sc[ix])


def _calibrate_r2(quiet, K_fft, epoch, prev_state, noise):
    if prev_state is None:
        G = np.ones((2, 5), dtype=np.float64)
        tau = np.zeros((2, 5), dtype=np.float64)
        phi = np.zeros((2, 5), dtype=np.float64)
    else:
        G, tau, phi = [a.copy() for a in prev_state]

    L_win = 128
    mid = L_win // 2
    pilots_raw = [quiet[:, c - mid:c + mid] for c in (1280, 1480)]
    pilots_raw32 = [np.ascontiguousarray(w, dtype=np.float32) for w in pilots_raw]
    win_sl = slice(mid - 32, mid + 33)

    bank_init = np.zeros((5, 2, 3), dtype=np.float64)
    bank_scores = np.zeros(5, dtype=np.float64)

    for j in range(5):
        sl = slice(10 * j, 10 * j + 10)
        inv_v = 1.0 / (noise.scale[sl] ** 2)
        ws = noise.shared[sl] * np.sqrt(inv_v)[:, None]
        Q, _ = _slinalg.qr(ws, mode="economic")
        P_bank = np.eye(10) - Q @ Q.T
        hp_p = pilots_raw[0][sl] - _sndimage.gaussian_filter1d(pilots_raw[0][sl], 10, axis=-1)
        hp_m = pilots_raw[1][sl] - _sndimage.gaussian_filter1d(pilots_raw[1][sl], 10, axis=-1)
        y_p = (P_bank @ (hp_p[:, win_sl] * np.sqrt(inv_v)[:, None])) / np.sqrt(inv_v)[:, None]
        y_m = (P_bank @ (hp_m[:, win_sl] * np.sqrt(inv_v)[:, None])) / np.sqrt(inv_v)[:, None]

        e_comb = np.maximum(np.sum(y_p ** 2, axis=1) * inv_v, np.sum(y_m ** 2, axis=1) * inv_v)
        order = np.argsort(e_comb)
        w_scan = inv_v.copy()
        w_scan[order[7:]] *= 0.05

        M_proj = (1.0 / np.sqrt(inv_v))[:, None] * P_bank * np.sqrt(inv_v)[None, :]
        K0_proj = M_proj @ K_fft[0, 0, sl]
        K1_proj = M_proj @ K_fft[1, 0, sl]
        g0, t0, p0, _ = _scan_bank_single_vib(K0_proj, 0.5 * (y_p + y_m) / 1.2, w_scan)
        g1, t1, p1, _ = _scan_bank_single_vib(K1_proj, 0.5 * (y_p - y_m) / 1.2, w_scan)
        bank_init[j, 0] = (g0, t0, p0)
        bank_init[j, 1] = (g1, t1, p1)

        if epoch > 0:
            H0_j = _eval_bank_response(K_fft[0, 0, sl], g0, t0, p0)
            H1_j = _eval_bank_response(K_fft[1, 0, sl], g1, t1, p1)
            pred_p = 1.2 * (M_proj @ (H0_j + H1_j))
            pred_m = 1.2 * (M_proj @ (H0_j - H1_j))
            ll = 0.0
            for obs_w, pr_w in ((y_p, pred_p), (y_m, pred_m)):
                e0_ch = np.sum(obs_w ** 2, axis=1) * inv_v
                e1_ch = np.sum((obs_w - pr_w) ** 2, axis=1) * inv_v
                wt = np.minimum(1.0, 110.0 / np.maximum(e1_ch, 110.0))
                ll += float(np.sum(np.clip((e0_ch - e1_ch) * wt, -25.0, 35.0)))
            bank_scores[j] = ll

    switched = (0, 1, 2, 3, 4) if epoch == 0 else tuple(sorted(int(x) for x in np.argsort(bank_scores)[-2:]))
    n_sw = len(switched)
    n_par = 6 * n_sw
    theta = np.zeros((2, n_sw, 3), dtype=np.float64)
    K_fft_sub = np.empty((2, n_sw, 10, _FFT_N // 2 + 1), dtype=np.complex128)
    for si, j in enumerate(switched):
        sl = slice(10 * j, 10 * j + 10)
        for b in range(2):
            g_i, t_i, p_i = bank_init[j, b]
            theta[b, si] = (math.log(g_i), t_i, p_i)
            K_fft_sub[b, si] = K_fft[b, 0, sl]

    def _build_pilot_and_jac(th: np.ndarray):
        Hb, dHt, dHp = _eval_banks_batch(K_fft_sub, th[..., 0], th[..., 1], th[..., 2])
        H0 = np.zeros((50, 65), dtype=np.float64)
        H1 = np.zeros((50, 65), dtype=np.float64)
        J_p = np.zeros((n_par, 50, 65), dtype=np.float64)
        for si, j in enumerate(switched):
            sl = slice(10 * j, 10 * j + 10)
            H0[sl] = Hb[0, si]
            H1[sl] = Hb[1, si]
            for b in range(2):
                base = 3 * (b * n_sw + si)
                J_p[base, sl] = 1.2 * Hb[b, si]
                J_p[base + 1, sl] = 1.2 * dHt[b, si]
                J_p[base + 2, sl] = 1.2 * dHp[b, si]
        return 1.2 * (H0 + H1), 1.2 * (H0 - H1), J_p

    wh_base = noise.make_pilot_whiten(L_win)
    pp0, pm0, _ = _build_pilot_and_jac(theta)
    extra_vars = []
    for raw_w, pr_w in zip(pilots_raw32, (pp0, pm0)):
        res = raw_w.copy()
        res[:, win_sl] -= pr_w.astype(np.float32)
        zw = _sfft.irfft(wh_base(_sfft.rfft(res)), n=L_win)[:, win_sl]
        e_ch = np.mean(zw ** 2, axis=1, dtype=np.float64)
        extra_vars.append(np.where(e_ch > 2.2, (e_ch - 1.0) * (noise.scale ** 2), 0.0))

    prior_diag = np.tile([4.0, 0.25, 0.8], 2 * n_sw)
    n_fw = L_win // 2 + 1
    pw_w = np.full(n_fw, 2.0 / L_win, dtype=np.float32)
    pw_w[0] = pw_w[-1] = np.float32(1.0 / L_win)
    sq_pw_w = np.sqrt(pw_w)

    J_pad = np.zeros((n_par, 50, L_win), dtype=np.float32)
    buf = np.zeros((50, L_win), dtype=np.float32)
    for irls in range(2):
        whs = [noise.make_pilot_whiten(L_win, extra_var=ev) for ev in extra_vars]
        targets_f = [wh(_sfft.rfft(raw_w)) * sq_pw_w[None, :] for wh, raw_w in zip(whs, pilots_raw32)]
        for _ in range(3 if irls == 0 else 2):
            pp, pm, J_p = _build_pilot_and_jac(theta)
            H_mat = np.diag(prior_diag)
            grad = -prior_diag * theta.ravel()
            J_pad[:, :, win_sl] = J_p
            sp_Jp = _sfft.rfft(J_pad, axis=-1)
            for wi, (pr_w, tgt_f) in enumerate(zip((pp, pm), targets_f)):
                wh = whs[wi]
                buf.fill(0.0)
                buf[:, win_sl] = pr_w
                res_f = np.ascontiguousarray(tgt_f - wh(_sfft.rfft(buf)) * sq_pw_w[None, :]).view(np.float32).ravel()
                sp_Jw = sp_Jp if wi == 0 else np.concatenate((sp_Jp[:n_par // 2], -sp_Jp[n_par // 2:]), axis=0)
                Jw_r = np.ascontiguousarray(wh(sp_Jw) * sq_pw_w[None, None, :]).view(np.float32).reshape(n_par, -1)
                H_mat += (Jw_r @ Jw_r.T).astype(np.float64)
                grad += (Jw_r @ res_f).astype(np.float64)
            try:
                step = _slinalg.solve(H_mat, grad, assume_a="pos").reshape(theta.shape)
            except _slinalg.LinAlgError:
                break
            step[..., 0] = np.clip(step[..., 0], -0.35, 0.35)
            step[..., 1] = np.clip(step[..., 1], -0.60, 0.60)
            step[..., 2] = np.clip(step[..., 2], -0.45, 0.45)
            theta = theta + step
            theta[..., 0] = np.clip(theta[..., 0], math.log(0.68), math.log(1.32))
            theta[..., 1] = np.clip(theta[..., 1], -2.20, 2.20)
            theta[..., 2] = np.clip(theta[..., 2], -1.10, 1.10)
            if float(np.max(np.abs(step))) < 3e-4:
                break
        if irls == 0:
            pp, pm, _ = _build_pilot_and_jac(theta)
            for wi, (raw_w, pr_w) in enumerate(zip(pilots_raw32, (pp, pm))):
                res = raw_w.copy()
                res[:, win_sl] -= pr_w.astype(np.float32)
                zw = _sfft.irfft(wh_base(_sfft.rfft(res)), n=L_win)[:, win_sl]
                e_ch = np.mean(zw ** 2, axis=1, dtype=np.float64)
                extra_vars[wi] = np.where(e_ch > 1.85, (e_ch - 1.0) * (noise.scale ** 2), 0.0)

    for si, j in enumerate(switched):
        for b in range(2):
            G[b, j] = math.exp(theta[b, si, 0])
            tau[b, j] = theta[b, si, 1]
            phi[b, j] = theta[b, si, 2]

    return G, tau, phi, switched


class _RadarEngine:
    def __init__(self, radar, K_fft32, G0, tau0, phi0, noise):
        self.radar = np.ascontiguousarray(radar, dtype=np.float32)
        self.K_fft32 = K_fft32
        self.G0 = G0.copy()
        self.tau0 = tau0.copy()
        self.phi0 = phi0.copy()
        self.noise = noise
        self.size = radar.shape[1]
        self.length = _sfft.next_fast_len(self.size + 192, real=True)
        self.offset = 64
        self._last_mask = None
        self._pad_buf = np.zeros((50, self.length), dtype=np.float32)
        n_freq = self.length // 2 + 1
        pw = np.full(n_freq, 2.0 / self.length, dtype=np.float32)
        pw[0] = np.float32(1.0 / self.length)
        if self.length % 2 == 0:
            pw[-1] = np.float32(1.0 / self.length)
        self._parseval_w = pw
        self._sqrt_pw = np.sqrt(pw)

        self.set_noise(noise)
        self.H0 = self.eval_static(0.0, np.zeros(6))
        self.set_static_templates(self.H0)
        self.cleaned = self.radar
        self.data_w = self.raw_data_w
        products = np.sum(self.templates.conj() * self.data_w[None, :, :], axis=1)
        self.match = np.roll(_sfft.irfft(products, n=self.length, axis=-1), -self.offset, axis=-1).astype(np.float64)

    def eval_static(self, u: float, dr_par: np.ndarray) -> np.ndarray:
        H3 = _eval_drift_nodes(self.K_fft32, self.G0, self.tau0, self.phi0, dr_par, need_derivs=False)
        w = _lagrange3_weights(np.array([u]))[0].astype(np.float32)
        return np.tensordot(w, H3, axes=(0, 0))

    def set_noise(self, noise: _SpectralNoise):
        self.noise = noise
        self.whiten, self.precision, self.whiten_and_prec = noise.make_operators_f32(self.length)
        self.raw_data_w = self._spec_w(self.radar)

    def _spec_w(self, x: np.ndarray) -> np.ndarray:
        buf = self._pad_buf
        buf.fill(0.0)
        buf[:, self.offset:self.offset + self.size] = x
        return self.whiten(_sfft.rfft(buf, axis=-1))

    def _prec_and_loss(self, res_raw32: np.ndarray, need_prec: bool = True):
        buf = self._pad_buf
        buf.fill(0.0)
        buf[:, self.offset:self.offset + self.size] = res_raw32
        sp = _sfft.rfft(buf, axis=-1)
        if not need_prec:
            sw = self.whiten(sp)
            return 0.5 * float(np.sum((sw.real ** 2 + sw.imag ** 2) * self._parseval_w[None, :], dtype=np.float64))
        sw, sp_p = self.whiten_and_prec(sp)
        loss = 0.5 * float(np.sum((sw.real ** 2 + sw.imag ** 2) * self._parseval_w[None, :], dtype=np.float64))
        res_p = _sfft.irfft(sp_p, n=self.length, axis=-1)[:, self.offset:self.offset + self.size]
        return loss, res_p

    def set_static_templates(self, H32: np.ndarray):
        self.H_stat = H32.reshape(4, 50, 65)
        basis = np.zeros((4, 50, self.length), dtype=np.float32)
        basis[..., :33] = self.H_stat[..., 32:]
        basis[..., -32:] = self.H_stat[..., :32]
        self.templates = self.whiten(_sfft.rfft(basis, axis=-1))
        tf = self.templates.transpose(2, 0, 1)
        products = np.matmul(tf.conj(), np.swapaxes(tf, 1, 2)).transpose(1, 2, 0)
        self.gram = _sfft.irfft(products, n=self.length, axis=-1).astype(np.float64)

    def update_signal(self, radar32: np.ndarray):
        self.cleaned = radar32
        self.data_w = self._spec_w(radar32)
        products = np.sum(self.templates.conj() * self.data_w[None, :, :], axis=1)
        self.match = np.roll(_sfft.irfft(products, n=self.length, axis=-1), -self.offset, axis=-1).astype(np.float64)

    def repair_from_residual(self, pred32: np.ndarray, skip_if_same: bool = False) -> bool:
        residual = self.radar - pred32
        buf = self._pad_buf
        buf.fill(0.0)
        buf[:, self.offset:self.offset + self.size] = residual
        sp_r = _sfft.rfft(buf, axis=-1)
        sw_r, sp_p = self.whiten_and_prec(sp_r)
        zw = _sfft.irfft(sw_r, n=self.length, axis=-1)[:, self.offset:self.offset + self.size]
        pred_w = _sfft.irfft(self.raw_data_w - sw_r, n=self.length, axis=-1)[:, self.offset:self.offset + self.size]
        denom = np.float32(1.0) + np.float32(0.003) * _sndimage.uniform_filter1d(pred_w ** 2, size=31, axis=1)
        pw = (zw ** 2) / denom
        s35 = np.float32(35.0) * _sndimage.uniform_filter1d(pw, size=35, axis=1)
        s51 = np.float32(51.0) * _sndimage.uniform_filter1d(pw, size=51, axis=1)
        mask = np.zeros_like(residual, dtype=bool)
        for ch in range(50):
            ev = np.maximum(s35[ch] - 85.0, (s51[ch] - 110.0) * 0.85)
            for _ in range(12):
                c = int(np.argmax(ev))
                if ev[c] <= 0.0:
                    break
                cands = np.arange(max(0, c - 12), min(self.size, c + 13))
                pref = np.r_[0.0, np.cumsum(np.minimum(pw[ch], 25.0), dtype=np.float64)]
                st = np.maximum(cands - 25, 0)
                en = np.minimum(cands + 26, self.size)
                ll = pref[en] - pref[st] - 1.65 * (en - st)
                sel = int(cands[int(np.argmax(ll))])
                mask[ch, max(0, sel - 27):min(self.size, sel + 28)] = True
                ev[max(0, sel - 36):min(self.size, sel + 37)] = -1.0
        ch_cnt = mask.sum(axis=0)
        wide = np.nonzero(ch_cnt > 14)[0]
        if len(wide):
            for t in wide:
                active_ch = np.nonzero(mask[:, t])[0]
                keep = active_ch[np.argsort(pw[active_ch, t])[-10:]]
                mask[:, t] = False
                mask[keep, t] = True
        if not mask.any():
            return False
        if skip_if_same and self._last_mask is not None:
            if int(np.sum(mask & ~self._last_mask)) < 55:
                return False
            mask = mask | self._last_mask
        self._last_mask = mask
        channels, times = np.nonzero(mask)
        indices = times + self.offset
        work = np.zeros((50, self.length), dtype=np.float32)

        def restricted(values):
            work[channels, indices] = values.astype(np.float32, copy=False)
            out = _sfft.irfft(self.precision(_sfft.rfft(work, axis=-1)), n=self.length, axis=-1)
            return out[channels, indices].astype(np.float64)

        target = _sfft.irfft(sp_p, n=self.length, axis=-1)
        rhs = target[channels, indices].astype(np.float64)
        op = _LinearOperator((len(rhs), len(rhs)), matvec=restricted)
        var_m = self.noise.scale[channels] ** 2
        pre = _LinearOperator(op.shape, matvec=lambda v: var_m * v)
        corr, _ = _cg(op, rhs, M=pre, maxiter=4, rtol=0.02)
        rep = self.radar.copy()
        rep[channels, times] -= corr.astype(np.float32)
        self.update_signal(rep)
        return True

    def _profile(self, residual: np.ndarray, vib: int, positions: np.ndarray):
        basis = np.arange(2 * vib, 2 * vib + 2)
        j = np.floor(positions).astype(int)
        f = positions - j
        corr = residual[basis[:, None], j] * (1.0 - f) + residual[basis[:, None], j + 1] * f
        auto = self.gram[basis[:, None], basis, 0]
        adj = self.gram[basis[:, None], basis, 1]
        blend = f * (1.0 - f)
        gm = auto[..., None] * (1.0 - 2.0 * blend) + (adj + adj.T)[..., None] * blend
        m00, m11, m01 = gm[0, 0], gm[1, 1], gm[0, 1]
        y0, y1 = corr
        det = np.maximum(m00 * m11 - m01 * m01, 1e-12)
        c0 = (m11 * y0 - m01 * y1) / det
        c1 = (m00 * y1 - m01 * y0) / det
        p = np.sign(c1)
        outside_cone = c0 < np.abs(c1)
        ep = np.maximum((y0 + p * y1) / np.maximum(m00 + m11 + 2.0 * p * m01, 1e-12), 0.0)
        c0 = np.where(outside_cone, ep, c0)
        c1 = np.where(outside_cone, p * ep, c1)
        return c0 * y0 + c1 * y1, c0, c1

    def _contrib(self, pkt, positions):
        vib, center, a, q = pkt
        j = int(math.floor(center))
        f = center - j
        cols = self.gram[:, 2 * int(vib):2 * int(vib) + 2]
        c = (1.0 - f) * cols[:, :, (positions - j) % self.length] + f * cols[:, :, (positions - j - 1) % self.length]
        return a * c[:, 0, :] + q * c[:, 1, :]

    def _pick(self, residual, mode, candidates):
        sc, a, q = self._profile(residual, mode, candidates)
        i = int(np.argmax(sc))
        return [mode, float(candidates[i]), float(a[i]), float(q[i])], float(sc[i])

    def _profile_int(self, residual: np.ndarray, vib: int, lo: int, hi: int):
        b0, b1 = 2 * vib, 2 * vib + 1
        y0 = residual[b0, lo:hi]
        y1 = residual[b1, lo:hi]
        m00 = self.gram[b0, b0, 0]
        m11 = self.gram[b1, b1, 0]
        m01 = self.gram[b0, b1, 0]
        det = max(m00 * m11 - m01 * m01, 1e-12)
        c0 = (m11 * y0 - m01 * y1) / det
        c1 = (m00 * y1 - m01 * y0) / det
        p = np.sign(c1)
        outside_cone = c0 < np.abs(c1)
        if np.any(outside_cone):
            ep = np.maximum((y0 + p * y1) / np.maximum(m00 + m11 + 2.0 * p * m01, 1e-12), 0.0)
            c0 = np.where(outside_cone, ep, c0)
            c1 = np.where(outside_cone, p * ep, c1)
        return c0 * y0 + c1 * y1, c0, c1

    def detect_initial_beats(self, count: int):
        lo, hi = min(80, max(1, self.size // 4)), max(2, self.size - 16)
        residual = self.match[:, :self.size].copy()
        packets = []
        pos_full = np.arange(self.size)
        if hi > lo + 2:
            for _ in range(4 * count + 8):
                best_sc, best_m, best_c = -1.0, 0, lo
                for m in (0, 1):
                    sc_arr, _, _ = self._profile_int(residual, m, lo, hi)
                    idx = int(np.argmax(sc_arr))
                    if sc_arr[idx] > best_sc:
                        best_sc, best_m, best_c = float(sc_arr[idx]), m, lo + idx
                if best_sc < 65.0:
                    break
                cands = np.arange(max(1.0, best_c - 0.9), min(self.size - 2.0, best_c + 0.91), 0.10)
                pkt, sc = self._pick(residual, best_m, cands)
                packets.append((pkt, sc))
                residual -= self._contrib(pkt, pos_full)

        prim = sorted([(p, sc) for p, sc in packets if p[0] == 0 and p[2] > 0.20], key=lambda x: x[0][1])
        sec = sorted([(p, sc) for p, sc in packets if p[0] == 1 and p[2] > 0.14], key=lambda x: x[0][1])

        pairs = []
        for p0, sc0 in prim:
            _, c0, a0, q0 = p0
            for p1, sc1 in sec:
                _, c1, a1, q1 = p1
                if not (37.0 <= c1 - c0 <= 76.0):
                    continue
                g = 0.5 * (a0 + a1 / 0.70)
                if g < 0.35:
                    continue
                a_est = (a0 / g - 1.0) / 0.35
                b_est = (c1 - c0 - 55.0 + 5.2 * a_est) / 12.5
                ang0, ang1 = q0 / max(a0, 1e-6), q1 / max(a1, 1e-6)
                err = (
                    (max(0.0, 0.68 - g, g - 1.32) / 0.08) ** 2
                    + (max(0.0, abs(a_est) - 1.05) / 0.14) ** 2
                    + (max(0.0, abs(b_est) - 1.05) / 0.14) ** 2
                    + ((ang0 - ang1) / 0.22) ** 2
                )
                sc = 10.0 + 0.025 * (sc0 + sc1) + 8.0 * (a0 + a1) - min(err, 120.0)
                pairs.append((p0, p1, sc, g, sc0 + sc1))

        if len(pairs) >= count:
            centers = np.array([pr[0][1] for pr in pairs])
            c1s = np.array([pr[1][1] for pr in pairs])
            scores = np.array([pr[2] for pr in pairs])
            gs = np.array([pr[3] for pr in pairs])
            en_tot = np.array([pr[4] for pr in pairs])
            pair_en = np.maximum(en_tot - 220.0, 0.0) * 0.015 + np.maximum(gs - 0.78, 0.0) * 20.0
            for i in range(len(pairs)):
                shadow = (centers >= centers[i] - 71.0) & (centers <= centers[i] - 38.0) & (en_tot > 1.25 * en_tot[i])
                if np.any(shadow):
                    scores[i] -= 35.0
            sep = centers[:, None] - centers[None, :]
            valid = (sep >= 86.0) & (sep <= 258.0) & (c1s[:, None] > c1s[None, :])
            n_p = len(pairs)
            skip_pen = np.zeros((n_p, n_p), dtype=np.float64)
            for j in range(n_p):
                for i in range(j + 1, n_p):
                    if not valid[i, j]:
                        continue
                    mid_mask = (centers > centers[j] + 15.0) & (centers < centers[i] - 15.0)
                    not_echo = (centers < centers[j] + 38.0) | (centers > centers[j] + 71.0)
                    skip_pen[i, j] = float(np.sum(pair_en[mid_mask & not_echo]))

            best = np.where((centers >= 86.0) & (centers <= 168.0), scores, -1e12)
            for i in range(n_p):
                if best[i] > -1e11:
                    best[i] -= float(np.sum(pair_en[centers < centers[i] - 15.0]))
            paths = []
            for _ in range(count - 1):
                opts = np.where(valid, best[None, :] - skip_pen, -1e12)
                idx = np.argmax(opts, axis=1)
                best = scores + opts[np.arange(n_p), idx]
                paths.append(idx)
            end_ok = (self.size - centers >= 92.0) & (self.size - centers <= 168.0)
            best_end = np.where(end_ok, best, -1e12)
            ix = int(np.argmax(best_end))
            if best_end[ix] > -1e10:
                ordered = [pairs[ix][:2]]
                for pt in reversed(paths):
                    ix = int(pt[ix])
                    ordered.append(pairs[ix][:2])
                ordered.reverse()
                return ordered

        pos = np.arange(self.size)
        s0 = self._profile(self.match, 0, pos)[0]
        s1 = self._profile(self.match, 1, pos)[0]
        s1p = np.pad(s1, (0, 77))
        best_s1 = np.max(np.lib.stride_tricks.sliding_window_view(s1p[38:], 38)[:self.size], axis=-1)
        val = s0 + 0.45 * best_s1
        anc = None
        if self.size >= 260:
            first = np.full(self.size, -1e12)
            first[88:min(168, self.size)] = val[88:min(168, self.size)]
            paths = []
            for _ in range(count - 1):
                pad = np.pad(first, (256, 0), constant_values=-1e12)
                ch = np.lib.stride_tricks.sliding_window_view(pad, 256 - 86 + 1)[:self.size]
                idx = np.argmax(ch, axis=-1)
                first = val + ch[pos, idx]
                paths.append(pos + idx - 256)
            last = np.arange(max(0, self.size - 165), max(1, self.size - 90))
            if len(last) and float(np.max(first[last])) > -1e10:
                ix = int(last[int(np.argmax(first[last]))])
                anc = [ix]
                for pt in reversed(paths):
                    ix = int(pt[ix])
                    anc.append(ix)
                anc.reverse()
        if anc is None:
            anc = list(np.linspace(max(32.0, 0.14 * self.size), max(33.0, self.size - 90.0), count))
        out = []
        for c in anc:
            p0 = self._pick(self.match, 0, np.arange(max(1.0, c - 1.5), min(self.size - 2.0, c + 1.6), 0.25))[0]
            hi1 = min(self.size - 1.5, c + 74.0)
            lo1 = min(hi1 - 0.5, max(1.0, c + 38.0))
            p1 = self._pick(self.match, 1, np.arange(lo1, hi1 + 0.01, 0.25))[0]
            out.append((p0, p1))
        return out

    def detect_dual_echoes(self, prim_c0, prim_c1, prim_a0, prim_a1, residual_sig32):
        rw = self._spec_w(residual_sig32)
        mf = np.roll(_sfft.irfft(np.sum(self.templates.conj() * rw[None, :, :], axis=1), n=self.length, axis=-1), -self.offset, axis=-1)[:, :self.size].astype(np.float64)
        g0_auto = self.gram[0:2, 0:2, 0]
        g1_auto = self.gram[2:4, 2:4, 0]
        deltas = np.arange(39.5, 68.6, 0.5)
        echoes = []
        pos = np.arange(self.size)
        for k in range(len(prim_c0)):
            c0, c1, a0, a1 = float(prim_c0[k]), float(prim_c1[k]), float(prim_a0[k]), float(prim_a1[k])
            t0 = c0 + deltas
            valid0 = (t0 >= 1.0) & (t0 < self.size - 2.0)
            if not np.any(valid0):
                continue
            d_v = deltas[valid0]
            t0 = t0[valid0]
            t1 = c1 + d_v
            j0 = np.floor(t0).astype(int)
            f0 = t0 - j0
            rhs = a0 * ((1.0 - f0)[None, :] * mf[0:2, j0] + f0[None, :] * mf[0:2, j0 + 1])
            has1 = (t1 >= 1.0) & (t1 < self.size - 2.0)
            lag = int(round(c1 - c0)) % self.length
            g01 = self.gram[0:2, 2:4, lag]
            G_full = (a0 * a0) * g0_auto + (a1 * a1) * g1_auto + a0 * a1 * (g01 + g01.T)
            G_0only = (a0 * a0) * g0_auto
            if np.any(has1):
                t1h = t1[has1]
                j1 = np.floor(t1h).astype(int)
                f1 = t1h - j1
                rhs[:, has1] += a1 * ((1.0 - f1)[None, :] * mf[2:4, j1] + f1[None, :] * mf[2:4, j1 + 1])
            g00 = np.where(has1, G_full[0, 0], G_0only[0, 0])
            g11 = np.where(has1, G_full[1, 1], G_0only[1, 1])
            g01s = np.where(has1, G_full[0, 1], G_0only[0, 1])
            det = np.maximum(g00 * g11 - g01s * g01s, 1e-12)
            gam = (g11 * rhs[0] - g01s * rhs[1]) / det
            gam_p = (g00 * rhs[1] - g01s * rhs[0]) / det
            pos_g = gam > 0.0
            p_ref = np.where(pos_g, np.clip(gam_p / np.where(pos_g, gam, 1.0), -1.0, 1.0), 0.0)
            vr = rhs[0] + p_ref * rhs[1]
            vgv = g00 + 2.0 * p_ref * g01s + p_ref * p_ref * g11
            gam_c = np.where(pos_g, np.clip(vr / np.maximum(vgv, 1e-12), 0.0, 1.0), 0.0)
            sc = np.where(pos_g, 2.0 * gam_c * vr - gam_c * gam_c * vgv, 0.0)
            ix = int(np.argmax(sc))
            if sc[ix] > 52.0 and 0.24 <= gam_c[ix] <= 0.85:
                d_sel, g_sel, p_sel = float(d_v[ix]), float(gam_c[ix]), float(p_ref[ix])
                echoes.append((k, d_sel, g_sel, p_sel))
                mf -= self._contrib([0, c0 + d_sel, g_sel * a0, g_sel * a0 * p_sel], pos)
                if 1.0 <= c1 + d_sel < self.size - 2.0:
                    mf -= self._contrib([1, c1 + d_sel, g_sel * a1, g_sel * a1 * p_sel], pos)
        return echoes
