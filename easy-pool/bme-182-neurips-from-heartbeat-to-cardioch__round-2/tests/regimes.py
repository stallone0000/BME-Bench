"""Independent hidden acquisition regimes and online tick-by-tick simulator.

Strictly implements every equation and parameter bound in CONTRACT.md.
"""
from dataclasses import dataclass
import numpy as np
import canonical as canon

METRIC_NAMES = ("voltage", "change", "delay", "position", "work", "area")

# Exact inclusive ceilings from CONTRACT.md Binary decision table.
REGIME_CEILINGS = {
    176: {"voltage": 0.00930, "change": 0.01047, "delay": 1.565, "position": 0.2067, "work": 78.2, "area": 0.007855},
    186: {"voltage": 0.01037, "change": 0.01184, "delay": 1.707, "position": 0.2093, "work": 79.9, "area": 0.007637},
    168: {"voltage": 0.01091, "change": 0.01341, "delay": 1.794, "position": 0.2006, "work": 70.3, "area": 0.007891},
    174: {"voltage": 0.01075, "change": 0.01269, "delay": 1.842, "position": 0.2165, "work": 83.4, "area": 0.008022},
    180: {"voltage": 0.00946, "change": 0.01088, "delay": 1.576, "position": 0.2261, "work": 91.5, "area": 0.008108},
    162: {"voltage": 0.01098, "change": 0.01364, "delay": 1.827, "position": 0.2092, "work": 73.4, "area": 0.008485},
}

POOLED_CEILINGS = {
    "voltage": 0.00994,
    "change": 0.01174,
    "delay": 1.659,
    "position": 0.2042,
    "work": 77.5,
    "area": 0.007726,
}


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    tp: int
    B: int
    T: int
    seed: int
    graded: bool
    sigma: float
    ar: float
    echo_range: tuple
    tap_range: tuple
    mv_range: tuple
    fault_prob: float
    burst_prob: float
    burst_std_range: tuple
    p_unlock: float
    rhythm_range: tuple
    rhythm_reset_prob: float
    drift_range: tuple
    drift_reset_prob: float
    retention_range: tuple
    radii: tuple
    noise: float
    bias: float
    broad_prob: float
    span_range: tuple
    resp_scale: float
    cov_diag: tuple
    cov_corr: float
    outage_probs: tuple  # probs for 0, 1, 2 persistent missing channels
    short_mode: str = ""


GRADED_REGIMES = (
    RegimeSpec(
        name="regime_tp176", tp=176, B=40, T=20, seed=810176, graded=True,
        sigma=0.0375, ar=0.33, echo_range=(0.49, 0.70), tap_range=(10, 20),
        mv_range=(0.90, 1.12), fault_prob=0.195, burst_prob=0.062,
        burst_std_range=(0.31, 0.45), p_unlock=0.25,
        rhythm_range=(0.91, 0.96), rhythm_reset_prob=0.02,
        drift_range=(0.86, 0.95), drift_reset_prob=0.04,
        retention_range=(0.52, 0.86), radii=(27.7, 25.7, 77.5),
        noise=0.335, bias=0.19, broad_prob=0.062, span_range=(2.4, 4.0),
        resp_scale=2.15, cov_diag=(0.86, 0.86, 0.85, 0.85, 0.88),
        cov_corr=0.26, outage_probs=(0.46, 0.36, 0.18),
    ),
    RegimeSpec(
        name="regime_tp186", tp=186, B=40, T=20, seed=810186, graded=True,
        sigma=0.0395, ar=0.36, echo_range=(0.53, 0.76), tap_range=(11, 22),
        mv_range=(0.88, 1.14), fault_prob=0.22, burst_prob=0.072,
        burst_std_range=(0.33, 0.48), p_unlock=0.29,
        rhythm_range=(0.90, 0.95), rhythm_reset_prob=0.03,
        drift_range=(0.85, 0.94), drift_reset_prob=0.05,
        retention_range=(0.48, 0.84), radii=(27.8, 25.7, 77.8),
        noise=0.335, bias=0.19, broad_prob=0.068, span_range=(2.3, 3.8),
        resp_scale=2.25, cov_diag=(0.88, 0.88, 0.86, 0.86, 0.84),
        cov_corr=0.28, outage_probs=(0.44, 0.36, 0.20),
    ),
    RegimeSpec(
        name="regime_tp168", tp=168, B=40, T=20, seed=810168, graded=True,
        sigma=0.0390, ar=0.36, echo_range=(0.55, 0.79), tap_range=(9, 21),
        mv_range=(0.88, 1.12), fault_prob=0.24, burst_prob=0.082,
        burst_std_range=(0.34, 0.50), p_unlock=0.37,
        rhythm_range=(0.90, 0.95), rhythm_reset_prob=0.045,
        drift_range=(0.84, 0.94), drift_reset_prob=0.065,
        retention_range=(0.46, 0.82), radii=(26.2, 24.6, 74.5),
        noise=0.325, bias=0.185, broad_prob=0.062, span_range=(2.4, 3.9),
        resp_scale=2.35, cov_diag=(0.89, 0.89, 0.87, 0.87, 0.88),
        cov_corr=0.24, outage_probs=(0.42, 0.38, 0.20),
    ),
    RegimeSpec(
        name="regime_tp174", tp=174, B=40, T=20, seed=810174, graded=True,
        sigma=0.0390, ar=0.36, echo_range=(0.54, 0.79), tap_range=(10, 23),
        mv_range=(0.86, 1.14), fault_prob=0.235, burst_prob=0.078,
        burst_std_range=(0.34, 0.50), p_unlock=0.36,
        rhythm_range=(0.90, 0.95), rhythm_reset_prob=0.04,
        drift_range=(0.84, 0.94), drift_reset_prob=0.06,
        retention_range=(0.47, 0.85), radii=(28.1, 26.1, 78.8),
        noise=0.345, bias=0.195, broad_prob=0.078, span_range=(2.3, 3.8),
        resp_scale=2.30, cov_diag=(0.89, 0.89, 0.87, 0.87, 0.89),
        cov_corr=0.25, outage_probs=(0.42, 0.38, 0.20),
    ),
    RegimeSpec(
        name="regime_tp180", tp=180, B=40, T=20, seed=810180, graded=True,
        sigma=0.0370, ar=0.33, echo_range=(0.50, 0.72), tap_range=(11, 21),
        mv_range=(0.90, 1.12), fault_prob=0.195, burst_prob=0.062,
        burst_std_range=(0.31, 0.45), p_unlock=0.26,
        rhythm_range=(0.91, 0.96), rhythm_reset_prob=0.02,
        drift_range=(0.85, 0.94), drift_reset_prob=0.055,
        retention_range=(0.50, 0.87), radii=(29.0, 27.0, 81.0),
        noise=0.365, bias=0.21, broad_prob=0.088, span_range=(2.2, 3.7),
        resp_scale=2.15, cov_diag=(0.86, 0.86, 0.85, 0.85, 0.91),
        cov_corr=0.27, outage_probs=(0.46, 0.35, 0.19),
    ),
    RegimeSpec(
        name="regime_tp162", tp=162, B=40, T=20, seed=810162, graded=True,
        sigma=0.0400, ar=0.38, echo_range=(0.59, 0.83), tap_range=(9, 23),
        mv_range=(0.86, 1.15), fault_prob=0.26, burst_prob=0.092,
        burst_std_range=(0.36, 0.54), p_unlock=0.43,
        rhythm_range=(0.90, 0.95), rhythm_reset_prob=0.055,
        drift_range=(0.84, 0.94), drift_reset_prob=0.075,
        retention_range=(0.45, 0.84), radii=(26.6, 24.8, 75.5),
        noise=0.325, bias=0.185, broad_prob=0.078, span_range=(2.3, 3.8),
        resp_scale=2.40, cov_diag=(0.90, 0.90, 0.88, 0.88, 0.90),
        cov_corr=0.23, outage_probs=(0.40, 0.38, 0.22),
    ),
)

SHORT_REGIMES = (
    RegimeSpec(
        name="short_b2", tp=176, B=2, T=3, seed=920002, graded=False,
        sigma=0.045, ar=0.40, echo_range=(0.55, 0.82), tap_range=(9, 23),
        mv_range=(0.85, 1.15), fault_prob=0.28, burst_prob=0.10,
        burst_std_range=(0.38, 0.55), p_unlock=0.65,
        rhythm_range=(0.90, 0.95), rhythm_reset_prob=0.0,
        drift_range=(0.85, 0.94), drift_reset_prob=0.0,
        retention_range=(0.50, 0.85), radii=(28.0, 26.0, 78.0),
        noise=0.35, bias=0.22, broad_prob=0.10, span_range=(2.2, 3.6),
        resp_scale=2.10, cov_diag=(0.90, 0.90, 0.90, 0.90, 0.90),
        cov_corr=0.25, outage_probs=(0.0, 0.5, 0.5),
        short_mode="b2",
    ),
    RegimeSpec(
        name="short_b6", tp=168, B=6, T=3, seed=920006, graded=False,
        sigma=0.048, ar=0.45, echo_range=(0.58, 0.84), tap_range=(9, 23),
        mv_range=(0.82, 1.18), fault_prob=0.28, burst_prob=0.10,
        burst_std_range=(0.40, 0.55), p_unlock=0.65,
        rhythm_range=(0.90, 0.95), rhythm_reset_prob=0.0,
        drift_range=(0.84, 0.94), drift_reset_prob=0.0,
        retention_range=(0.45, 0.85), radii=(28.5, 26.5, 79.0),
        noise=0.38, bias=0.24, broad_prob=0.10, span_range=(2.0, 3.5),
        resp_scale=2.20, cov_diag=(0.92, 0.92, 0.92, 0.92, 0.92),
        cov_corr=0.25, outage_probs=(0.2, 0.4, 0.4),
        short_mode="b6",
    ),
)


def _wrap_half_open(val, half):
    """Wrap val into half-open [-half, half) using nonnegative remainder."""
    period = 2.0 * half
    out = ((val + half) % period) - half
    # Guard IEEE-754 boundary where tiny negative remainder rounds to period
    return np.where(out >= half, -half, out)


def _build_cov(diag, corr_base):
    c = corr_base
    corr = np.array([
        [1.0, 1.15 * c, 0.55 * c, 0.40 * c, 0.75 * c],
        [1.15 * c, 1.0, 0.45 * c, 1.05 * c, 0.85 * c],
        [0.55 * c, 0.45 * c, 1.0, 1.35 * c, 0.90 * c],
        [0.40 * c, 1.05 * c, 1.35 * c, 1.0, 1.05 * c],
        [0.75 * c, 0.85 * c, 0.90 * c, 1.05 * c, 1.0],
    ], dtype=np.float64)
    sd = np.sqrt(np.asarray(diag, dtype=np.float64))
    cov = corr * np.outer(sd, sd)
    # Ensure strict symmetry and positive definiteness
    cov = 0.5 * (cov + cov.T)
    np.linalg.cholesky(cov)
    return cov


def _rot_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    R = np.zeros(theta.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


class RegimeSimulator:
    """Strictly online tick-by-tick physical simulator for one run."""

    def __init__(self, spec: RegimeSpec, encoder: canon.CanonicalEncoder):
        self.spec = spec
        self.encoder = encoder
        self.rng = np.random.default_rng(spec.seed)
        B = spec.B

        self.cov = _build_cov(spec.cov_diag, spec.cov_corr)
        self.L_cov = np.linalg.cholesky(self.cov)
        self.mv = self.rng.uniform(spec.mv_range[0], spec.mv_range[1], size=12).astype(np.float64)
        self.echo = self.rng.uniform(spec.echo_range[0], spec.echo_range[1], size=12).astype(np.float64)
        self.tap = self.rng.integers(spec.tap_range[0], spec.tap_range[1] + 1, size=12).astype(np.float64)
        self.radii = np.asarray(spec.radii, dtype=np.float64)

        # Optical markers (radii 8..15 mm), diverse unit rays, pitches 0.67..1.08 mm
        m_rad = self.rng.uniform(8.0, 15.0, size=24)
        m_ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False) + self.rng.uniform(-0.08, 0.08, size=24)
        self.marker = np.column_stack([m_rad * np.cos(m_ang), m_rad * np.sin(m_ang)]).astype(np.float64)
        # Mix radial and tangential ray directions so both translation and rotation are well-conditioned
        r_ang = m_ang + np.where(np.arange(24) % 2 == 0, np.pi / 2.0, 0.0) + self.rng.uniform(-0.35, 0.35, size=24)
        self.ray = np.column_stack([np.cos(r_ang), np.sin(r_ang)]).astype(np.float64)
        self.ray /= np.linalg.norm(self.ray, axis=-1, keepdims=True)
        self.pitch = self.rng.uniform(0.67, 1.08, size=24).astype(np.float64)

        # Per-rig response matrix (B, 20, 3) in inverse mm
        raw_resp = self.rng.normal(0.0, 1.0, size=(B, 20, 3))
        col_norm = np.linalg.norm(raw_resp, axis=1, keepdims=True) + 1e-12
        self.response = (raw_resp / col_norm * spec.resp_scale).astype(np.float64)

        # Persistent run-long channel outages (0..2 channels per rig, including Lead II)
        self.outage = np.zeros((B, 12), dtype=bool)
        for b in range(B):
            k_out = int(self.rng.choice([0, 1, 2], p=spec.outage_probs))
            if k_out > 0:
                if spec.short_mode == "b2" and b == 0:
                    self.outage[b, [1, 7]] = True
                elif spec.short_mode == "b6" and b in (0, 3):
                    self.outage[b, [1, 5 if b == 0 else 9]] = True
                else:
                    cols = self.rng.choice(12, size=k_out, replace=False)
                    self.outage[b, cols] = True

        # Precompute baseline basis (4, 600)
        n = np.arange(600, dtype=np.float64)
        h = 2.0 * n / 599.0 - 1.0
        self._base_mat = np.vstack([np.ones(600), h, np.cos(np.pi * h), np.sin(np.pi * h)])

        # Latent state before tick 0
        self.x = np.zeros((B, 5, 5), dtype=np.float64)
        self.u = np.zeros((B, 3), dtype=np.float64)
        self.c = np.zeros((B, 3), dtype=np.float64)
        self.m = np.zeros(B, dtype=np.int64)
        self.R_prev = np.broadcast_to(np.eye(3, dtype=np.float64), (B, 3, 3)).copy()
        self.next_tick = 0

    def _sample_ar1(self, shape_lead):
        sigma = self.spec.sigma
        ar = self.spec.ar
        z = self.rng.normal(0.0, 1.0, size=shape_lead + (600,))
        out = np.empty_like(z)
        out[..., 0] = sigma * z[..., 0]
        scale = sigma * np.sqrt(1.0 - ar * ar)
        for i in range(1, 600):
            out[..., i] = ar * out[..., i - 1] + scale * z[..., i]
        return out

    def step_tick(self, tick: int):
        assert tick == self.next_tick, f"Expected tick {self.next_tick}, got {tick}"
        self.next_tick += 1
        spec = self.spec
        B = spec.B
        rng = self.rng

        if tick == 0:
            r = np.zeros(B, dtype=np.float64)
            d = np.zeros(B, dtype=np.float64)
            a = np.zeros(B, dtype=np.float64)
            unlocked = np.ones(B, dtype=np.float64)
        else:
            r = np.where(
                rng.random(B) < spec.rhythm_reset_prob,
                0.0,
                rng.uniform(spec.rhythm_range[0], spec.rhythm_range[1], size=B),
            )
            d = np.where(
                rng.random(B) < spec.drift_reset_prob,
                0.0,
                rng.uniform(spec.drift_range[0], spec.drift_range[1], size=B),
            )
            a = rng.uniform(spec.retention_range[0], spec.retention_range[1], size=B)
            unlocked = (rng.random(B) < spec.p_unlock).astype(np.float64)

        # Short-run adversarial interventions allowed by CONTRACT.md
        fixture_shock = np.zeros((B, 3), dtype=np.float64)
        if spec.short_mode == "b2" and tick == 1:
            # Force simultaneous reset of all 3 transition factors + fixed fixture shock on rig 1
            r[1] = 0.0
            d[1] = 0.0
            a[1] = 0.0
            unlocked[:] = np.array([1.0, 0.0])
            fixture_shock[1] = np.array([2.1, -2.0, 1.9])
        elif spec.short_mode == "b6" and tick == 1:
            # Simultaneous reset + fixture shock on rigs 1 and 4
            r[[1, 4]] = 0.0
            d[[1, 4]] = 0.0
            a[[1, 4]] = 0.0
            fixture_shock[1] = np.array([2.1, 2.0, -2.1])
            fixture_shock[4] = np.array([-2.0, -1.9, 2.1])
        elif spec.short_mode == "b6" and tick == 2:
            fixture_shock[2] = np.array([1.8, -2.1, 1.5])

        # Evolve clean heart state x: each spatial column has covariance cov
        inn_x = np.einsum("ij,bjk->bik", self.L_cov, rng.normal(size=(B, 5, 5)))
        self.x = r[:, None, None] * self.x + np.sqrt(1.0 - r * r)[:, None, None] * inn_x

        # Evolve fixture displacement u
        self.u = d[:, None] * self.u + np.sqrt(1.0 - d * d)[:, None] * rng.normal(size=(B, 3))
        if np.any(fixture_shock != 0.0):
            self.u = self.u + fixture_shock

        # Evolve rotating collar m
        m_draw = rng.integers(-3, 4, size=B, dtype=np.int64)
        self.m = np.where(unlocked > 0.5, m_draw, self.m)
        theta = self.m.astype(np.float64) * (np.pi / 12.0)
        R_cur = _rot_z(theta)

        # Evolve carrier strain c
        e1_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        reseat_jump = 1.85 * np.einsum("bij,j->bi", R_cur - self.R_prev, e1_vec)
        eps_c = rng.normal(0.0, 0.035, size=(B, 3))
        self.c = a[:, None] * self.c + (1.0 - a)[:, None] * self.u + reseat_jump + eps_c
        self.R_prev = R_cur

        # Optical fringes (only on unlocks; NaN on locked rows)
        Q_cur = R_cur[:, :2, :2]
        eye2 = np.eye(2, dtype=np.float64)[None, :, :]
        # disp_marker: (B, 24, 2)
        disp_m = self.u[:, None, :2] + np.einsum("bij,mj->bmi", Q_cur - eye2, self.marker)
        L_true = np.einsum("mj,bmj->bm", self.ray, disp_m) + rng.normal(0.0, 0.048, size=(B, 24))
        half_p = 0.5 * self.pitch[None, :]
        fringe = _wrap_half_open(L_true, half_p)
        # 8.5% uniform outliers on [-pitch/2, pitch/2)
        out_f = rng.random((B, 24)) < 0.085
        uni_f = rng.uniform(-half_p, half_p, size=(B, 24))
        fringe = np.where(out_f, uni_f, fringe)
        fringe = np.where(unlocked[:, None] > 0.5, fringe, np.nan)

        # Electrical quantities at numbered contacts before contact faults
        # artifact: (B, 4, 5)
        c_collar = np.einsum("bji,bj->bi", R_cur, self.c)  # R.T @ c
        artifact = np.einsum("bkj,bj->bk", self.response, c_collar).reshape(B, 4, 5)
        H_rot = canon.basis(canon.ANGLE[None, :] + theta[:, None])  # (B, 12, 5)
        f_elec = (
            np.einsum("bls,bfs->blf", H_rot, self.x[:, :4, :])
            + np.einsum("ls,bfs->blf", canon.H, artifact)
        ) * canon.SCALE[:4]

        # Contact faults
        is_fault = rng.random((B, 12)) < spec.fault_prob
        fault_mean = np.array([0.0, 0.0, -0.20, -0.20], dtype=np.float64)
        fault_std = np.array([5.0, 10.0, 0.29, 0.32], dtype=np.float64)
        fault_delta = rng.normal(fault_mean, fault_std, size=(B, 12, 4))
        f_faulted = np.where(is_fault[:, :, None], f_elec + fault_delta, f_elec)

        cal_for_v = {"tp": np.array(float(spec.tp), dtype=np.float64), "mv": self.mv}
        V = canon.voltage(f_faulted, cal_for_v)  # (B, 12, 600)

        # Dual-path echo
        trace = np.empty_like(V)
        for l in range(12):
            e_l = self.echo[l]
            k_l = int(self.tap[l])
            trace[:, l, :] = (V[:, l, :] + e_l * np.roll(V[:, l, :], k_l, axis=-1)) / (1.0 + e_l)

        # Additive baseline
        b_coef = rng.normal(0.0, np.array([0.13, 0.07, 0.055, 0.055]), size=(B, 12, 4))
        trace = trace + np.einsum("blk,kn->bln", b_coef, self._base_mat)

        # Stationary AR(1) electronics noise
        trace = trace + self._sample_ar1((B, 12))

        # Bursts (prob 0.05..0.10, length 14..37, std 0.28..0.55 mV, wrap mod 600)
        for b in range(B):
            for l in range(12):
                if rng.random() < spec.burst_prob:
                    blen = int(rng.integers(14, 38))
                    bstart = int(rng.integers(0, 600))
                    bstd = float(rng.uniform(spec.burst_std_range[0], spec.burst_std_range[1]))
                    idx = (bstart + np.arange(blen)) % 600
                    trace[b, l, idx] += rng.normal(0.0, bstd, size=blen)

        # Gaps (prob 0.065, length 16..43, wrap mod 600)
        for b in range(B):
            for l in range(12):
                if rng.random() < 0.065:
                    glen = int(rng.integers(16, 44))
                    gstart = int(rng.integers(0, 600))
                    idx = (gstart + np.arange(glen)) % 600
                    trace[b, l, idx] = np.nan

        # Whole lead-beat dropouts (prob 0.025) and run-long outages
        drop_beat = rng.random((B, 12)) < 0.025
        mask_all = self.outage | drop_beat
        trace[mask_all, :] = np.nan

        # Adversarial short-run waveform stress: wrapped trigger bursts/gaps and entire missing lead bank
        if spec.short_mode == "b2":
            if tick == 0:
                # Straddle sample 0 (trigger) with burst on rig 1 lead 0 and gap on rig 1 lead 1
                idx_b = (588 + np.arange(26)) % 600
                trace[1, 0, idx_b] += rng.normal(0.0, 0.52, size=26)
                idx_g = (586 + np.arange(30)) % 600
                trace[1, 1, idx_g] = np.nan
            elif tick == 1:
                # Entire missing lead bank on rig 0
                trace[0, :, :] = np.nan
            elif tick == 2:
                idx_g = (590 + np.arange(24)) % 600
                trace[0, 2, idx_g] = np.nan
                trace[1, [3, 4, 8], :] = np.nan
        elif spec.short_mode == "b6":
            if tick == 0:
                for b_idx in (1, 4):
                    idx_b = (585 + np.arange(30)) % 600
                    trace[b_idx, 1, idx_b] += rng.normal(0.0, 0.54, size=30)
                    idx_g = (582 + np.arange(34)) % 600
                    trace[b_idx, 0, idx_g] = np.nan
            elif tick == 1:
                # Entire missing lead bank on rig 2
                trace[2, :, :] = np.nan
                # Additional dropouts on rig 5
                trace[5, [0, 1, 2, 6, 10], :] = np.nan
            elif tick == 2:
                # Gap across T wave and trigger on multiple rigs
                for b_idx in (0, 3, 5):
                    idx_g = (588 + np.arange(25)) % 600
                    trace[b_idx, 2, idx_g] = np.nan

        # Render clean truth through canonical instrument
        clean_study_render = {
            "tp": np.array(float(spec.tp), dtype=np.float64),
            "mv": self.mv,
            "radii": self.radii,
        }
        true_clean, true_lag, true_phase, true_xyz = canon.render(
            self.encoder, self.x, clean_study_render
        )

        # Mechanical observations (8 tracks x 8 readings = 64 per rig)
        vertex = rng.integers(0, 192, size=(B, 64), dtype=np.int64)
        # Mix systolic-focused frames with wider cycle coverage
        is_sys = rng.random((B, 64)) < 0.70
        fr_sys = rng.integers(10, 33, size=(B, 64), dtype=np.int64)
        fr_all = rng.integers(2, 48, size=(B, 64), dtype=np.int64)
        frame = np.where(is_sys, fr_sys, fr_all).astype(np.int64)

        beam = rng.normal(0.0, 1.0, size=(B, 64, 3))
        beam /= np.linalg.norm(beam, axis=-1, keepdims=True)
        span_tracks = rng.uniform(spec.span_range[0], spec.span_range[1], size=(B, 8))
        span = np.repeat(span_tracks, 8, axis=1).astype(np.float64)

        v_phys = (24 * (vertex // 24) + (vertex + self.m[:, None]) % 24).astype(np.int64)
        reg_study = {
            "radii": self.radii,
            "vertex": v_phys,
            "frame": frame,
            "beam": beam,
        }
        ideal = canon.tracks(self.x, true_phase, reg_study)
        offset = np.repeat(rng.normal(0.0, spec.bias, size=(B, 8)), 8, axis=1)
        point = rng.normal(0.0, spec.noise, size=(B, 64))
        is_broad = rng.random((B, 64)) < spec.broad_prob
        broad = np.where(is_broad, rng.normal(0.0, 3.8, size=(B, 64)), 0.0)
        z_unfolded = ideal + 1.25 * np.einsum("bmj,bj->bm", beam, self.u) + offset + point + broad
        tags = _wrap_half_open(z_unfolded, span)

        calibration = {
            "echo": self.echo.copy(),
            "tap": self.tap.copy(),
            "tick": np.array(float(tick), dtype=np.float64),
            "mv": self.mv.copy(),
            "tp": np.array(float(spec.tp), dtype=np.float64),
            "sigma": np.array(float(spec.sigma), dtype=np.float64),
            "ar": np.array(float(spec.ar), dtype=np.float64),
        }
        study = {
            **{k: v.copy() for k, v in calibration.items()},
            "cov": self.cov.copy(),
            "rhythm": r.copy(),
            "drift": d.copy(),
            "retention": a.copy(),
            "response": self.response.copy(),
            "rho": np.zeros(B - 1, dtype=np.float64),
            "unlocked": unlocked.copy(),
            "marker": self.marker.copy(),
            "ray": self.ray.copy(),
            "pitch": self.pitch.copy(),
            "fringe": fringe.astype(np.float64),
            "radii": self.radii.copy(),
            "vertex": vertex.copy(),
            "frame": frame.copy(),
            "beam": beam.astype(np.float64),
            "tags": tags.astype(np.float64),
            "span": span.copy(),
            "noise": np.array(float(spec.noise), dtype=np.float64),
            "bias": np.array(float(spec.bias), dtype=np.float64),
        }
        truth = {
            "x": self.x.copy(),
            "clean": true_clean,
            "lag": true_lag,
            "xyz": true_xyz,
            "render_study": clean_study_render,
        }
        return trace.astype(np.float64), calibration, study, truth
