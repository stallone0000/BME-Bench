"""Independent deterministic hidden chest-subtraction phantom generator."""

from __future__ import annotations

import math
import numpy as np

YY, XX = np.mgrid[:64, :64].astype(np.float64)

REGIMES = (
    "oblique_parallax_warp",
    "subtractive_cancellation",
    "additive_ghost_retention",
    "boundary_large_shift",
    "clutter_anatomy_devices",
    "compound_shift_overlap",
)


def render_gaussians_batch(params: np.ndarray) -> np.ndarray:
    """Render (..., 6) Gaussian parameters onto (..., 64, 64) float64."""
    cx = params[..., 0][..., None, None]
    cy = params[..., 1][..., None, None]
    s1 = params[..., 2][..., None, None]
    s2 = params[..., 3][..., None, None]
    th = params[..., 4][..., None, None]
    amp = params[..., 5][..., None, None]

    dx = XX - cx
    dy = YY - cy
    c = np.cos(th)
    s = np.sin(th)
    a = dx * c + dy * s
    b = -dx * s + dy * c
    return amp * np.exp(-0.5 * ((a / s1) ** 2 + (b / s2) ** 2))


def sample_reports(
    rng: np.random.Generator,
    n: int,
    min_sep: float = 11.0,
    edge_bias: bool = False,
) -> np.ndarray:
    reps = np.zeros((n, 4, 6), dtype=np.float64)
    for i in range(n):
        rows = []
        for lung in (0, 1):
            if edge_bias:
                x_lo, x_hi = (9.5, 27.0) if lung == 0 else (36.0, 53.5)
                y_lo, y_hi = 10.0, 53.0
            else:
                x_lo, x_hi = (11.0, 26.5) if lung == 0 else (36.5, 52.0)
                y_lo, y_hi = 12.0, 51.0
            x1 = x2 = y1 = y2 = 0.0
            for _ in range(250):
                x1, x2 = rng.uniform(x_lo, x_hi, 2)
                y1, y2 = rng.uniform(y_lo, y_hi, 2)
                if math.hypot(x1 - x2, y1 - y2) >= min_sep:
                    break
            for cx, cy in ((x1, y1), (x2, y2)):
                s1 = rng.uniform(1.8, 5.0)
                s2 = rng.uniform(0.88, min(3.45, s1 * 0.96))
                th = rng.uniform(-math.pi, math.pi)
                amp = rng.uniform(0.058, 0.12)
                rows.append((cx, cy, s1, s2, th, amp))
        perm = rng.permutation(4)
        reps[i] = np.asarray(rows, dtype=np.float64)[perm]
    return reps


class SiteGeometry:
    """Smooth lung-distinct spatial warp, depth-peak parallax, distortion, and attenuation response."""

    def __init__(self, rng: np.random.Generator, regime: str):
        self.regime = regime
        warp_scale = 1.25 if regime == "oblique_parallax_warp" else (
            1.10 if regime in ("boundary_large_shift", "compound_shift_overlap") else 0.92
        )
        par_scale = 1.35 if regime == "oblique_parallax_warp" else (
            1.10 if regime == "compound_shift_overlap" else 0.95
        )
        resp_scale = 1.25 if regime in ("boundary_large_shift", "oblique_parallax_warp") else 0.95

        # Draw until diffeomorphic and interior-preserving across both lung regions
        for _ in range(100):
            self.ax = np.array([
                rng.uniform(-2.3, 2.3),
                rng.uniform(-1.2, 1.2),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-0.7, 0.7),
                rng.uniform(-0.7, 0.7),
                rng.uniform(-0.7, 0.7),
            ]) * warp_scale
            self.ay = np.array([
                rng.uniform(-2.3, 2.3),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.2, 1.2),
                rng.uniform(-0.7, 0.7),
                rng.uniform(-0.7, 0.7),
                rng.uniform(-0.7, 0.7),
            ]) * warp_scale
            self.lx = np.array([
                rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.9),
                rng.uniform(-0.75, 0.75),
                rng.uniform(-0.75, 0.75),
            ]) * warp_scale
            self.ly = np.array([
                rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.9),
                rng.uniform(-0.75, 0.75),
                rng.uniform(-0.75, 0.75),
            ]) * warp_scale

            # Depth-correlated oblique-stage parallax depending on peak and position
            self.px = np.array([
                rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.6),
                rng.uniform(-0.7, 0.7),
                rng.uniform(-0.6, 0.6),
                rng.uniform(-0.5, 0.5),
            ]) * par_scale
            self.py = np.array([
                rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.6),
                rng.uniform(-0.6, 0.6),
                rng.uniform(-0.7, 0.7),
                rng.uniform(-0.5, 0.5),
            ]) * par_scale

            if self._check_well_behaved():
                break

        # Centroid bias of an anisotropic insert with respect to its
        # mechanical mount. Its quadrupole rotates with the insert axis.
        phi = rng.uniform(0, 2*math.pi, 2)
        self.bias = np.stack((np.cos(phi), np.sin(phi)), 1) * rng.uniform(1.35, 1.95, (2,1))

        self.ms1 = np.array([
            rng.uniform(-0.09, 0.09),
            rng.uniform(-0.06, 0.06),
            rng.uniform(-0.06, 0.06),
            rng.uniform(-0.05, 0.05),
            rng.uniform(-0.05, 0.05),
        ]) * warp_scale
        self.ms2 = np.array([
            rng.uniform(-0.09, 0.09),
            rng.uniform(-0.06, 0.06),
            rng.uniform(-0.06, 0.06),
            rng.uniform(-0.05, 0.05),
            rng.uniform(-0.05, 0.05),
        ]) * warp_scale
        self.dth = np.array([
            rng.uniform(-0.16, 0.16),
            rng.uniform(-0.09, 0.09),
            rng.uniform(-0.09, 0.09),
            rng.uniform(-0.08, 0.08),
            rng.uniform(-0.07, 0.07),
        ]) * warp_scale

        self.resp = np.array([
            rng.uniform(-0.10, 0.10),
            rng.uniform(-0.13, 0.13),
            rng.uniform(-0.13, 0.13),
            rng.uniform(-0.07, 0.07),
            rng.uniform(-0.07, 0.07),
            rng.uniform(-0.07, 0.07),
            rng.uniform(-0.11, 0.11),
            rng.uniform(-0.07, 0.07),
            rng.uniform(-0.07, 0.07),
        ]) * resp_scale

    def _warp_xy_vec(self, x: np.ndarray, y: np.ndarray, peak: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (x - 31.5) / 24.0
        v = (y - 31.5) / 24.0
        q = (peak - 0.089) / 0.031
        side = np.tanh((x - 31.5) / 3.5)

        dx = (
            self.ax[0] + self.ax[1] * u + self.ax[2] * v
            + self.ax[3] * u * u + self.ax[4] * u * v + self.ax[5] * v * v
            + side * (self.lx[0] + self.lx[1] * u + self.lx[2] * v)
            + q * (self.px[0] + self.px[1] * u + self.px[2] * v + self.px[3] * side)
        )
        dy = (
            self.ay[0] + self.ay[1] * u + self.ay[2] * v
            + self.ay[3] * u * u + self.ay[4] * u * v + self.ay[5] * v * v
            + side * (self.ly[0] + self.ly[1] * u + self.ly[2] * v)
            + q * (self.py[0] + self.py[1] * u + self.py[2] * v + self.py[3] * side)
        )
        return x + dx, y + dy

    def _check_well_behaved(self) -> bool:
        xs = np.array([11.0, 18.0, 26.0, 37.0, 45.0, 52.0])
        ys = np.array([12.0, 31.5, 51.0])
        gx, gy = np.meshgrid(xs, ys)
        gx = gx.ravel()
        gy = gy.ravel()
        for pk in (0.06, 0.09, 0.12):
            p_arr = np.full_like(gx, pk)
            wx, wy = self._warp_xy_vec(gx, gy, p_arr)
            if wx.min() < 4.5 or wx.max() > 58.5 or wy.min() < 4.5 or wy.max() > 58.5:
                return False
            # Keep left and right lungs separated across the midline
            right_lung_x = wx[gx < 31.5]
            left_lung_x = wx[gx > 31.5]
            if left_lung_x.min() - right_lung_x.max() < 4.0:
                return False
            eps = 0.25
            xp, yp = self._warp_xy_vec(gx + eps, gy, p_arr)
            xm, ym = self._warp_xy_vec(gx - eps, gy, p_arr)
            xyp, yyp = self._warp_xy_vec(gx, gy + eps, p_arr)
            xym, yym = self._warp_xy_vec(gx, gy - eps, p_arr)
            j11 = (xp - xm) / (2.0 * eps)
            j12 = (xyp - xym) / (2.0 * eps)
            j21 = (yp - ym) / (2.0 * eps)
            j22 = (yyp - yym) / (2.0 * eps)
            det = j11 * j22 - j12 * j21
            if det.min() < 0.55 or det.max() > 1.75:
                return False
        return True

    def transform_reports(self, reports: np.ndarray) -> np.ndarray:
        """Transform (..., 6) nominal reports to calibrated (..., 6) parameters."""
        shape = reports.shape
        flat = reports.reshape(-1, 6)
        x, y, s1, s2, th, peak = [flat[:, k] for k in range(6)]
        cx, cy = self._warp_xy_vec(x, y, peak)

        eps = 0.25
        xp, yp = self._warp_xy_vec(x + eps, y, peak)
        xm, ym = self._warp_xy_vec(x - eps, y, peak)
        xyp, yyp = self._warp_xy_vec(x, y + eps, peak)
        xym, yym = self._warp_xy_vec(x, y - eps, peak)
        j11 = (xp - xm) / (2.0 * eps)
        j12 = (xyp - xym) / (2.0 * eps)
        j21 = (yp - ym) / (2.0 * eps)
        j22 = (yyp - yym) / (2.0 * eps)

        u = (x - 31.5) / 24.0
        v = (y - 31.5) / 24.0
        q = (peak - 0.089) / 0.031
        side = np.tanh((x - 31.5) / 3.5)

        f1 = self.ms1[0] + self.ms1[1] * u + self.ms1[2] * v + self.ms1[3] * side + self.ms1[4] * q
        f2 = self.ms2[0] + self.ms2[1] * u + self.ms2[2] * v + self.ms2[3] * side + self.ms2[4] * q
        ft = self.dth[0] + self.dth[1] * u + self.dth[2] * v + self.dth[3] * side + self.dth[4] * q

        s1_m = s1 * np.exp(np.clip(f1, -0.22, 0.22))
        s2_m = s2 * np.exp(np.clip(f2, -0.22, 0.22))
        th_m = th + ft

        c = np.cos(th_m)
        s = np.sin(th_m)
        # Covariance Sigma = R diag(s1^2, s2^2) R^T
        v1 = s1_m * s1_m
        v2 = s2_m * s2_m
        sig11 = c * c * v1 + s * s * v2
        sig22 = s * s * v1 + c * c * v2
        sig12 = c * s * (v1 - v2)

        # Warped covariance J Sigma J^T
        t11 = j11 * sig11 + j12 * sig12
        t12 = j11 * sig12 + j12 * sig22
        t21 = j21 * sig11 + j22 * sig12
        t22 = j21 * sig12 + j22 * sig22

        w11 = t11 * j11 + t12 * j12
        w12 = t11 * j21 + t12 * j22
        w22 = t21 * j21 + t22 * j22

        # Analytic 2x2 symmetric eigendecomposition
        tr = 0.5 * (w11 + w22)
        diff = 0.5 * (w11 - w22)
        rad = np.hypot(diff, w12)
        lam1 = np.maximum(tr + rad, 0.5)
        lam2 = np.maximum(tr - rad, 0.3)
        s1_cal = np.clip(np.sqrt(lam1), 1.3, 6.0)
        s2_cal = np.clip(np.sqrt(lam2), 0.65, 4.1)
        th_cal = 0.5 * np.arctan2(2.0 * w12, w11 - w22)

        rlog = (
            self.resp[0] + self.resp[1] * u + self.resp[2] * v
            + self.resp[3] * u * u + self.resp[4] * u * v + self.resp[5] * v * v
            + self.resp[6] * side + self.resp[7] * side * v + self.resp[8] * q
        )
        amp_cal = np.clip(peak * np.exp(np.clip(rlog, -0.32, 0.32)), 0.036, 0.168)

        bx, by = self.bias[(side > 0).astype(int)].T
        ecc = (s1-s2)/(s1+s2)
        u2, v2 = np.cos(2*th), np.sin(2*th)
        cx += 2*ecc*(bx*u2 + by*v2)
        cy += 2*ecc*(bx*v2 - by*u2)
        out = np.column_stack([cx, cy, s1_cal, s2_cal, th_cal, amp_cal])
        return out.reshape(shape)


def soft_saturate_centers(vals: np.ndarray, lo: float = 2.5, hi: float = 60.5, k: float = 2.0) -> np.ndarray:
    out = vals.copy()
    low_edge = lo + 3.0
    high_edge = hi - 3.0
    m_lo = out < low_edge
    out[m_lo] = low_edge - k * np.tanh((low_edge - out[m_lo]) / k)
    m_hi = out > high_edge
    out[m_hi] = high_edge + k * np.tanh((out[m_hi] - high_edge) / k)
    return out


def _correlated_noise_batch(rng: np.random.Generator, n: int, rms: float) -> np.ndarray:
    white = rng.normal(0.0, 1.0, (n, 64, 64))
    ks = np.arange(-4, 5, dtype=np.float64)
    ker = np.exp(-0.5 * (ks / 1.3) ** 2)
    ker /= ker.sum()
    # Separable 1D convolution along axes 1 and 2 via FFT-free padded matrix multiply
    M = np.zeros((64, 64), dtype=np.float64)
    for idx in range(64):
        for off, w in zip(ks.astype(int), ker):
            j = idx + off
            if 0 <= j < 64:
                M[idx, j] += w
    corr = np.matmul(np.matmul(M, white), M.T)
    std = np.maximum(corr.std(axis=(1, 2), keepdims=True), 1e-8)
    corr /= std
    w2 = rng.normal(0.0, 1.0, (n, 64, 64))
    return rms * (0.74 * corr + 0.67 * w2)


def generate_clutter_batch(
    rng: np.random.Generator,
    n: int,
    regime: str,
    anchor_centers: np.ndarray | None = None,
) -> np.ndarray:
    u = (XX - 31.5) / 31.5
    v = (YY - 31.5) / 31.5

    bias_amp = 0.015 if regime == "clutter_anatomy_devices" else (
        0.013 if regime in ("subtractive_cancellation", "compound_shift_overlap") else 0.011
    )
    rib_amp = 0.010 if regime == "clutter_anatomy_devices" else (
        0.0085 if regime in ("subtractive_cancellation", "compound_shift_overlap") else 0.0070
    )
    st_amp = 0.011 if regime == "clutter_anatomy_devices" else 0.008
    noise_rms = 0.0070 if regime == "clutter_anatomy_devices" else (
        0.0072 if regime == "compound_shift_overlap" else 0.0064
    )

    # Smooth 2D nonuniform subtraction bias
    c0 = rng.normal(0, 0.45, (n, 1, 1))
    c1 = rng.normal(0, 0.55, (n, 1, 1))
    c2 = rng.normal(0, 0.55, (n, 1, 1))
    c3 = rng.normal(0, 0.35, (n, 1, 1))
    c4 = rng.normal(0, 0.35, (n, 1, 1))
    c5 = rng.normal(0, 0.35, (n, 1, 1))
    out = bias_amp * (c0 + c1 * u + c2 * v + c3 * (u * u - 0.33) + c4 * u * v + c5 * (v * v - 0.33))

    # Residual ribs & mediastinal/diaphragmatic soft tissue
    lung_env = (
        np.exp(-0.5 * (((XX - 19.0) / 10.5) ** 2 + ((YY - 31.5) / 22.0) ** 2))
        + np.exp(-0.5 * (((XX - 44.0) / 10.5) ** 2 + ((YY - 31.5) / 22.0) ** 2))
    )
    for i in range(n):
        period = rng.uniform(7.8, 10.8)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        arch = rng.uniform(2.0, 4.5) * ((XX - 31.5) / 28.0) ** 2
        sign_r = rng.choice([-1.0, 1.0])
        out[i] += rib_amp * sign_r * np.cos(2.0 * math.pi * (YY - arch) / period + phase) * lung_env

        med = st_amp * rng.normal(0, 0.65) * np.exp(-0.5 * ((XX - 31.5 + rng.uniform(-1.5, 1.5)) / 4.8) ** 2)
        diaph_y = 55.0 + rng.uniform(-3.0, 3.0) + 3.0 * np.cos((XX - 31.5) / 18.0)
        diaph = st_amp * rng.normal(0, 0.65) / (1.0 + np.exp(-(YY - diaph_y) / 2.8))
        out[i] += med + diaph

        # Devices (catheter/wire lines or small metallic ports)
        p_dev = 0.55 if regime == "clutter_anatomy_devices" else (0.28 if regime == "compound_shift_overlap" else 0.16)
        if rng.random() < p_dev:
            if rng.random() < 0.55:
                x0, y0 = rng.uniform(6, 58), rng.uniform(6, 58)
                ang = rng.uniform(-math.pi, math.pi)
                length = rng.uniform(12, 26)
                x1 = float(np.clip(x0 + length * math.cos(ang), 2, 61))
                y1 = float(np.clip(y0 + length * math.sin(ang), 2, 61))
                dx_l, dy_l = x1 - x0, y1 - y0
                l2 = max(dx_l * dx_l + dy_l * dy_l, 1.0)
                t = np.clip(((XX - x0) * dx_l + (YY - y0) * dy_l) / l2, 0.0, 1.0)
                dist2 = (XX - (x0 + t * dx_l)) ** 2 + (YY - (y0 + t * dy_l)) ** 2
                dev_amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.024, 0.055)
                out[i] += dev_amp * np.exp(-0.5 * dist2 / (rng.uniform(0.75, 1.05) ** 2))
            else:
                cx, cy = rng.uniform(8, 56), rng.uniform(8, 56)
                dev_amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.032, 0.068)
                p_dev_g = np.array([cx, cy, rng.uniform(1.0, 1.6), rng.uniform(0.85, 1.3), rng.uniform(-math.pi, math.pi), dev_amp])
                out[i] += render_gaussians_batch(p_dev_g)

        # Unreported focal lung opacities (positive log-attenuation distractors)
        probs_u = [0.22, 0.48, 0.30] if regime == "clutter_anatomy_devices" else (
            [0.42, 0.42, 0.16] if regime == "compound_shift_overlap" else [0.55, 0.35, 0.10]
        )
        n_unrep = int(rng.choice([0, 1, 2], p=probs_u))
        for _ in range(n_unrep):
            if anchor_centers is not None and rng.random() < (0.40 if regime == "clutter_anatomy_devices" else 0.25):
                # Sample distractor offset 3.2-6.5 px from a study anchor (challenging distractor without exact overlap)
                j_ref = int(rng.integers(0, 4))
                ang_d = rng.uniform(0.0, 2.0 * math.pi)
                rad_d = rng.uniform(3.2, 6.5)
                cx = float(np.clip(anchor_centers[i, j_ref, 0] + rad_d * math.cos(ang_d), 6.0, 57.0))
                cy = float(np.clip(anchor_centers[i, j_ref, 1] + rad_d * math.sin(ang_d), 6.0, 57.0))
            else:
                cx = rng.uniform(8, 56)
                cy = rng.uniform(8, 56)
            s1 = rng.uniform(1.8, 4.3)
            s2 = rng.uniform(0.95, min(3.0, s1))
            th = rng.uniform(-math.pi, math.pi)
            amp = rng.uniform(0.042, 0.082)
            out[i] += render_gaussians_batch(np.array([cx, cy, s1, s2, th, amp]))

    out += _correlated_noise_batch(rng, n, noise_rms)
    return out


def generate_site(regime_idx: int, site_idx: int, master_seed: int = 63819527) -> dict:
    """Generate one complete independent site: 96 cal, 256 report-only, 4x64 paired."""
    regime = REGIMES[regime_idx]
    ss = np.random.SeedSequence([master_seed, regime_idx, site_idx])
    rng = np.random.default_rng(ss)
    geom = SiteGeometry(rng, regime)

    min_sep = 8.5 if regime == "compound_shift_overlap" else 11.0
    edge_bias = (regime == "boundary_large_shift")

    # Small descriptor deviations for calibration archive, held-out report-only, and prior R
    sp_cal, sw_cal, sa_cal, samp_cal = 0.225, 0.046, 0.058, 0.046
    cal_noise_std = 0.0028

    def perturb_cal(p_cal: np.ndarray) -> np.ndarray:
        out = p_cal.copy()
        out[..., 0] += rng.normal(0.0, sp_cal, out.shape[:-1])
        out[..., 1] += rng.normal(0.0, sp_cal, out.shape[:-1])
        out[..., 2] = np.clip(out[..., 2] * np.exp(rng.normal(0.0, sw_cal, out.shape[:-1])), 1.0, 6.8)
        out[..., 3] = np.clip(out[..., 3] * np.exp(rng.normal(0.0, sw_cal, out.shape[:-1])), 0.6, 4.8)
        out[..., 4] += rng.normal(0.0, sa_cal, out.shape[:-1])
        out[..., 5] = np.clip(out[..., 5] * np.exp(rng.normal(0.0, samp_cal, out.shape[:-1])), 0.02, 0.24)
        return out

    # 1. Calibration archive (96 pairs)
    cal_reports = sample_reports(rng, 96, min_sep=min_sep, edge_bias=edge_bias)
    cal_p = perturb_cal(geom.transform_reports(cal_reports))
    cal_images = render_gaussians_batch(cal_p).sum(axis=1) + rng.normal(0.0, cal_noise_std, (96, 64, 64))

    # 2. Report-only held-out cohort (256 studies)
    ro_reports = sample_reports(rng, 256, min_sep=min_sep, edge_bias=edge_bias)
    ro_p = perturb_cal(geom.transform_reports(ro_reports))
    ro_clean = render_gaussians_batch(ro_p).sum(axis=1)
    assert float(ro_clean.max()) <= 0.78, f"ro_clean exceeded safe ceiling: {ro_clean.max()}"

    # 3. Four paired acquisition packets (64 studies each)
    if regime == "subtractive_cancellation":
        b_signs = [-1, -1, -1, 1]
        b_mag_range = (0.58, 0.90)
        shift_range = (4.0, 6.6)
        p_prior = 0.80
        cur_k_probs = [0.42, 0.38, 0.20]
    elif regime == "additive_ghost_retention":
        b_signs = [1, 1, 1, -1]
        b_mag_range = (0.58, 0.90)
        shift_range = (4.4, 7.6)
        p_prior = 0.84
        cur_k_probs = [0.50, 0.35, 0.15]
    elif regime == "boundary_large_shift":
        b_signs = [-1, 1, -1, 1]
        b_mag_range = (0.40, 0.85)
        shift_range = (6.0, 8.0)
        p_prior = 0.68
        cur_k_probs = [0.42, 0.38, 0.20]
    elif regime == "clutter_anatomy_devices":
        b_signs = [1, -1, 1, -1]
        b_mag_range = (0.38, 0.85)
        shift_range = (4.5, 7.5)
        p_prior = 0.70
        cur_k_probs = [0.44, 0.38, 0.18]
    elif regime == "compound_shift_overlap":
        b_signs = [-1, 1, -1, 1]
        b_mag_range = (0.45, 0.88)
        shift_range = (4.5, 7.8)
        p_prior = 0.74
        cur_k_probs = [0.44, 0.38, 0.18]
    else:  # oblique_parallax_warp
        b_signs = [1, -1, -1, 1]
        b_mag_range = (0.40, 0.80)
        shift_range = (4.5, 7.5)
        p_prior = 0.68
        cur_k_probs = [0.42, 0.38, 0.20]

    rng.shuffle(b_signs)
    if regime == "compound_shift_overlap":
        sp_cur, sw_cur, sa_cur, samp_cur = 0.74, 0.135, 0.145, 0.135
    else:
        sp_cur, sw_cur, sa_cur, samp_cur = 0.66, 0.115, 0.125, 0.115

    packets = []
    base_ang = rng.uniform(0.0, 2.0 * math.pi)
    for pkt_idx in range(4):
        ang = base_ang + pkt_idx * (math.pi / 2.0) + rng.uniform(-0.35, 0.35)
        # Interleaved trajectories, anonymized and randomly permuted.
        mode = (rng.permutation(64) < rng.integers(24,41)).astype(int)
        direction = np.array([ang, ang+math.pi+rng.uniform(-.58,.58)])
        rad = rng.uniform(*shift_range, size=2)
        dx_pkt = (rad*np.cos(direction))[mode,None]
        dy_pkt = (rad*np.sin(direction))[mode,None]
        stroke = direction + rng.uniform(.82,2.32,2)
        half = rng.uniform(2.5,3.75,2)
        motion = np.column_stack([half*np.cos(stroke), half*np.sin(stroke)])[mode]
        gains = rng.permutation([rng.uniform(.7,.86),rng.uniform(1.14,1.30)])
        g = gains[mode,None,None]
        b = b_signs[pkt_idx] * rng.uniform(*b_mag_range,size=2)[mode,None,None]
        # Trigger jitter common to all current inserts of one study.
        drift = rng.normal(0,.82,(64,1,2))
        p_reports = sample_reports(rng, 64, min_sep=min_sep, edge_bias=edge_bias)
        p_cal = geom.transform_reports(p_reports)

        # Prior R
        r_p = perturb_cal(p_cal)
        r_mask = rng.random((64, 4)) < p_prior
        r_comp = render_gaussians_batch(r_p) * r_mask[:, :, None, None]
        img_R = r_comp.sum(axis=1)

        # Current T
        cur_mask = np.zeros((64, 4), dtype=bool)
        for i in range(64):
            n_cur = int(rng.choice([2, 3, 4], p=cur_k_probs))
            cur_mask[i, rng.choice(4, size=n_cur, replace=False)] = True

        t_p = p_cal.copy()
        t_p[..., 0] = soft_saturate_centers(t_p[..., 0] + dx_pkt + drift[...,0] + rng.normal(0.0, sp_cur, (64, 4)))
        t_p[..., 1] = soft_saturate_centers(t_p[..., 1] + dy_pkt + drift[...,1] + rng.normal(0.0, sp_cur, (64, 4)))
        t_p[..., 2] = np.clip(t_p[..., 2] * np.exp(rng.normal(0.0, sw_cur, (64, 4))), 1.0, 6.8)
        t_p[..., 3] = np.clip(t_p[..., 3] * np.exp(rng.normal(0.0, sw_cur, (64, 4))), 0.6, 4.5)
        t_p[..., 4] += rng.normal(0.0, sa_cur, (64, 4))
        t_p[..., 5] = np.clip(t_p[..., 5] * np.exp(rng.normal(0.0, samp_cur, (64, 4))), 0.025, 0.28)

        p_T = render_gaussians_batch(t_p) * cur_mask[:, :, None, None]
        # Respect contract mass <= 30 and F <= 0.35 with margin
        masses = p_T.sum(axis=(2, 3))
        over = masses > 27.5
        if np.any(over):
            p_T[over] *= (27.5 / masses[over])[:, None, None]
        assert float(p_T.max()) <= 0.32, f"T max exceeded safe ceiling: {p_T.max()}"

        # Two log frames averaged by the reconstruction.
        # Scale to the same physical insert strength as the sharp target.
        t_p[...,5] *= np.minimum(1.,27.5/np.maximum(masses,1e-12)) * cur_mask
        img_T = np.zeros_like(img_R)
        for sign in (-1,1):
            pulse = t_p.copy()
            pulse[...,:2] += sign*motion[:,None]
            img_T += .5 * render_gaussians_batch(pulse).sum(axis=1)
        anchor_t = np.stack([
            soft_saturate_centers(p_cal[..., 0] + dx_pkt),
            soft_saturate_centers(p_cal[..., 1] + dy_pkt),
        ], axis=-1)
        clutter = generate_clutter_batch(rng, 64, regime, anchor_centers=anchor_t)
        p_images = g * img_T + b * img_R + 1.25 * clutter

        packets.append({
            "images": np.ascontiguousarray(p_images, dtype=np.float32),
            "reports": np.ascontiguousarray(p_reports, dtype=np.float32),
            "T": p_T.reshape(64, 4, 4096),  # float64
        })

    # Verify both S and U nonempty
    all_T_sum = np.concatenate([pkt["T"].sum(axis=-1) for pkt in packets], axis=0)
    assert np.any(all_T_sum > 0) and np.any(all_T_sum == 0)

    return {
        "regime": regime,
        "regime_idx": regime_idx,
        "site_idx": site_idx,
        "cal_images": np.ascontiguousarray(cal_images, dtype=np.float32),
        "cal_reports": np.ascontiguousarray(cal_reports, dtype=np.float32),
        "ro_reports": np.ascontiguousarray(ro_reports, dtype=np.float32),
        "ro_clean": np.ascontiguousarray(ro_clean, dtype=np.float32),
        "packets": packets,
    }
