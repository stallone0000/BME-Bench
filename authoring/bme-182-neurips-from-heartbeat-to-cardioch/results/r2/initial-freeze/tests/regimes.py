"""Six adversarial hidden biomedical regimes + two 3-tick interface/outage stress runs.

All equations, noise distributions, wrapping, outages and sensor rules strictly
implement CONTRACT.md. Ticks are generated sequentially on demand (strict causality).
"""
import numpy as np
import ref_model as rm

MASTER_SEED = 618433179325

METRICS = ('voltage', 'voltage_change', 'delay', 'position', 'work', 'area')
POOLED_LIMITS = dict(zip(METRICS, (0.00995, 0.01174, 1.659, 0.204, 77.1, 0.007721)))
PROFILE_LIMITS = {
    176: (0.00914, 0.01037, 1.53, 0.2042, 77.4, 0.007759),
    186: (0.01024, 0.01166, 1.652, 0.2057, 80.3, 0.007504),
    168: (0.01073, 0.01326, 1.758, 0.1978, 68.8, 0.007773),
    174: (0.01055, 0.01244, 1.806, 0.2114, 81.1, 0.007834),
    180: (0.00931, 0.01066, 1.563, 0.2214, 91.1, 0.007955),
    162: (0.01083, 0.01362, 1.852, 0.2056, 72.3, 0.008343),
}

_T_IDX = np.arange(600, dtype=np.float64)
_H_BASE = 2.0 * _T_IDX / 599.0 - 1.0
_B_BASE = np.stack(
    [np.ones(600), _H_BASE, np.cos(np.pi * _H_BASE), np.sin(np.pi * _H_BASE)],
    axis=-1,
)
_BASE_STDS = np.array([0.13, 0.07, 0.055, 0.055], dtype=np.float64)
_FAULT_MEAN = np.array([0.0, 0.0, -0.20, -0.20], dtype=np.float64)
_FAULT_STD = np.array([5.0, 10.0, 0.29, 0.32], dtype=np.float64)


GRADED_REGIMES = [
    dict(
        name="regime_1_nominal_coupled",
        seed=918201,
        B=40,
        T=20,
        mv=[1.00, 1.05, 0.96, 0.92, 1.02, 0.98, 1.06, 1.10, 1.08, 1.02, 0.95, 0.92],
        tp=176.0,
        sigma=0.039,
        ar=0.30,
        radii=[28.0, 26.0, 78.0],
        cov=[
            [0.84, 0.34, 0.14, 0.10, 0.32],
            [0.34, 0.88, 0.10, 0.24, 0.38],
            [0.14, 0.10, 0.80, 0.28, 0.34],
            [0.10, 0.24, 0.28, 0.84, 0.42],
            [0.32, 0.38, 0.34, 0.42, 0.88],
        ],
        noise=0.45,
        bias=0.25,
        resp_scale=(1.8, 2.5),
        n_outages=0,
        r_range=(0.90, 0.95),
        d_range=(0.88, 0.94),
        a_range=(0.70, 0.82),
        p_r_break=0.02,
        p_d_break=0.06,
        p_fault=0.18,
        p_burst=0.05,
        burst_std=(0.28, 0.44),
        span_range=(3.5, 4.4),
        p_broad=0.05,
    ),
    dict(
        name="regime_2_fixture_shock_slow_carrier",
        seed=918202,
        B=40,
        T=20,
        mv=[0.94, 1.02, 1.06, 0.90, 0.98, 1.04, 1.12, 1.08, 1.00, 0.96, 0.92, 0.98],
        tp=186.0,
        sigma=0.038,
        ar=0.32,
        radii=[30.0, 27.0, 81.0],
        cov=[
            [0.80, 0.30, 0.16, 0.12, 0.30],
            [0.30, 0.84, 0.12, 0.26, 0.36],
            [0.16, 0.12, 0.76, 0.26, 0.32],
            [0.12, 0.26, 0.26, 0.80, 0.40],
            [0.30, 0.36, 0.32, 0.40, 0.84],
        ],
        noise=0.43,
        bias=0.25,
        resp_scale=(2.1, 2.8),
        n_outages=1,
        r_range=(0.91, 0.96),
        d_range=(0.84, 0.93),
        a_range=(0.78, 0.88),
        p_r_break=0.02,
        p_d_break=0.12,
        p_fault=0.21,
        p_burst=0.06,
        burst_std=(0.30, 0.46),
        span_range=(3.2, 4.1),
        p_broad=0.06,
    ),
    dict(
        name="regime_3_dual_outage_high_load",
        seed=918203,
        B=40,
        T=20,
        mv=[1.04, 0.98, 0.95, 1.06, 0.92, 1.00, 1.08, 1.12, 1.04, 0.96, 0.94, 1.02],
        tp=168.0,
        sigma=0.038,
        ar=0.30,
        radii=[27.0, 25.0, 76.0],
        cov=[
            [0.84, 0.36, 0.12, 0.10, 0.34],
            [0.36, 0.88, 0.10, 0.24, 0.40],
            [0.12, 0.10, 0.80, 0.30, 0.34],
            [0.10, 0.24, 0.30, 0.82, 0.42],
            [0.34, 0.40, 0.34, 0.42, 0.86],
        ],
        noise=0.42,
        bias=0.24,
        resp_scale=(1.8, 2.5),
        n_outages=2,
        r_range=(0.92, 0.96),
        d_range=(0.88, 0.95),
        a_range=(0.66, 0.80),
        p_r_break=0.02,
        p_d_break=0.06,
        p_fault=0.25,
        p_burst=0.07,
        burst_std=(0.30, 0.48),
        span_range=(3.4, 4.3),
        p_broad=0.06,
    ),
    dict(
        name="regime_4_burst_colored_high_load",
        seed=918204,
        B=40,
        T=20,
        mv=[0.96, 1.06, 1.00, 0.94, 1.08, 0.95, 1.04, 1.14, 1.06, 0.98, 0.92, 0.96],
        tp=174.0,
        sigma=0.040,
        ar=0.44,
        radii=[29.0, 27.0, 80.0],
        cov=[
            [0.82, 0.32, 0.14, 0.12, 0.30],
            [0.32, 0.86, 0.12, 0.26, 0.38],
            [0.14, 0.12, 0.78, 0.28, 0.32],
            [0.12, 0.26, 0.28, 0.82, 0.42],
            [0.30, 0.38, 0.32, 0.42, 0.84],
        ],
        noise=0.44,
        bias=0.25,
        resp_scale=(1.8, 2.5),
        n_outages=1,
        r_range=(0.92, 0.96),
        d_range=(0.88, 0.95),
        a_range=(0.68, 0.82),
        p_r_break=0.02,
        p_d_break=0.06,
        p_fault=0.22,
        p_burst=0.10,
        burst_std=(0.35, 0.55),
        span_range=(3.3, 4.2),
        p_broad=0.07,
    ),
    dict(
        name="regime_5_tight_wrap_broad_mech",
        seed=918205,
        B=40,
        T=20,
        mv=[1.02, 1.00, 0.96, 1.04, 0.94, 1.06, 1.08, 1.10, 1.02, 0.98, 0.94, 0.96],
        tp=180.0,
        sigma=0.037,
        ar=0.28,
        radii=[30.0, 28.0, 82.0],
        cov=[
            [0.80, 0.34, 0.14, 0.10, 0.32],
            [0.34, 0.84, 0.12, 0.24, 0.38],
            [0.14, 0.12, 0.78, 0.28, 0.34],
            [0.10, 0.24, 0.28, 0.80, 0.40],
            [0.32, 0.38, 0.34, 0.40, 0.82],
        ],
        noise=0.46,
        bias=0.29,
        resp_scale=(1.8, 2.5),
        n_outages=1,
        r_range=(0.92, 0.96),
        d_range=(0.86, 0.94),
        a_range=(0.66, 0.80),
        p_r_break=0.02,
        p_d_break=0.08,
        p_fault=0.19,
        p_burst=0.06,
        burst_std=(0.28, 0.45),
        span_range=(2.5, 3.3),
        p_broad=0.10,
    ),
    dict(
        name="regime_6_rhythm_break_high_fault",
        seed=918206,
        B=40,
        T=20,
        mv=[0.84, 1.12, 0.92, 1.08, 0.88, 1.16, 1.22, 1.14, 0.98, 0.90, 0.86, 1.04],
        tp=162.0,
        sigma=0.036,
        ar=0.33,
        radii=[26.0, 24.0, 74.0],
        cov=[
            [0.82, 0.36, 0.16, 0.12, 0.36],
            [0.36, 0.86, 0.12, 0.26, 0.42],
            [0.16, 0.12, 0.78, 0.30, 0.36],
            [0.12, 0.26, 0.30, 0.82, 0.44],
            [0.36, 0.42, 0.36, 0.44, 0.88],
        ],
        noise=0.43,
        bias=0.26,
        resp_scale=(1.9, 2.6),
        n_outages=1,
        r_range=(0.91, 0.95),
        d_range=(0.85, 0.94),
        a_range=(0.45, 0.85),
        p_r_break=0.025,
        p_d_break=0.08,
        p_fault=0.28,
        p_burst=0.08,
        burst_std=(0.30, 0.48),
        span_range=(3.0, 3.9),
        p_broad=0.08,
    ),
]


STRESS_RUNS = [
    dict(
        name="stress_A_b2_missing_bank_trigger_gap",
        seed=918301,
        B=2,
        T=3,
        mv=[0.95, 1.05, 1.00, 0.90, 1.10, 0.98, 1.02, 1.15, 0.92, 1.04, 0.88, 1.06],
        tp=170.0,
        sigma=0.042,
        ar=0.38,
        radii=[29.0, 26.0, 80.0],
        cov=[
            [0.90, 0.35, 0.15, 0.10, 0.35],
            [0.35, 0.95, 0.10, 0.25, 0.40],
            [0.15, 0.10, 0.85, 0.30, 0.35],
            [0.10, 0.25, 0.30, 0.90, 0.45],
            [0.35, 0.40, 0.35, 0.45, 0.95],
        ],
        noise=0.45,
        bias=0.28,
        resp_scale=(2.0, 2.7),
        n_outages=1,
        r_range=(0.85, 0.92),
        d_range=(0.75, 0.90),
        a_range=(0.65, 0.85),
        p_r_break=0.0,
        p_d_break=0.5,
        p_fault=0.25,
        p_burst=0.10,
        burst_std=(0.35, 0.55),
        span_range=(2.5, 3.2),
        p_broad=0.10,
        stress_mode="A",
    ),
    dict(
        name="stress_B_b6_dual_outage_reset",
        seed=918302,
        B=6,
        T=3,
        mv=[1.08, 0.92, 1.04, 0.96, 1.12, 0.88, 1.00, 1.16, 1.02, 0.94, 0.90, 1.06],
        tp=184.0,
        sigma=0.044,
        ar=0.46,
        radii=[31.0, 28.0, 83.0],
        cov=[
            [0.88, 0.32, 0.14, 0.12, 0.30],
            [0.32, 0.92, 0.12, 0.28, 0.38],
            [0.14, 0.12, 0.82, 0.28, 0.32],
            [0.12, 0.28, 0.28, 0.86, 0.42],
            [0.30, 0.38, 0.32, 0.42, 0.92],
        ],
        noise=0.46,
        bias=0.30,
        resp_scale=(2.1, 2.8),
        n_outages=2,
        r_range=(0.88, 0.95),
        d_range=(0.80, 0.92),
        a_range=(0.55, 0.88),
        p_r_break=0.0,
        p_d_break=0.0,
        p_fault=0.28,
        p_burst=0.10,
        burst_std=(0.35, 0.55),
        span_range=(2.6, 3.6),
        p_broad=0.10,
        stress_mode="B",
    ),
]


for cfg, rate in zip(GRADED_REGIMES + STRESS_RUNS, (.22, .38, .27, .33, .30, .45, .55, .65)):
    cfg['p_unlock'] = rate


def regime_limits(cfg):
    return dict(zip(METRICS, PROFILE_LIMITS[cfg["tp"]]))


def _readonly_copy(arr, dtype=np.float64):
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


class RegimeStream:
    """Online tick-by-tick generator for one run."""

    def __init__(self, cfg, ref_encoder):
        self.cfg = cfg
        self.ref_encoder = ref_encoder
        self.B = int(cfg["B"])
        self.T = int(cfg["T"])
        self.rng = np.random.default_rng([int(cfg["seed"]), 17352])

        self.mv = np.asarray(cfg["mv"], dtype=np.float64)
        self.tp = float(cfg["tp"])
        self.sigma = float(cfg["sigma"])
        self.ar = float(cfg["ar"])
        self.radii = np.asarray(cfg["radii"], dtype=np.float64)
        self.cov = np.asarray(cfg["cov"], dtype=np.float64)
        self.L_cov = np.linalg.cholesky(self.cov)
        self.noise = float(cfg["noise"])
        self.bias = float(cfg["bias"])

        self.response = np.zeros((self.B, 20, 3), dtype=np.float64)
        for b in range(self.B):
            q, _ = np.linalg.qr(self.rng.normal(0.0, 1.0, (20, 3)))
            scales = self.rng.uniform(cfg["resp_scale"][0], cfg["resp_scale"][1], 3)
            self.response[b] = q[:, :3] * scales[None, :]

        self.outages = np.zeros((self.B, 12), dtype=bool)
        n_out = int(cfg["n_outages"])
        if n_out == 2:
            for b in range(self.B):
                if b % 2 == 0:
                    other = int(self.rng.choice([i for i in range(12) if i != 1]))
                    self.outages[b, [1, other]] = True
                else:
                    self.outages[b, self.rng.choice(12, size=2, replace=False)] = True
        elif n_out == 1:
            for b in range(self.B):
                lead = 1 if (b % 3 == 0) else int(self.rng.integers(0, 12))
                self.outages[b, lead] = True

        # Fixed optical head, static surveyed planar target locations.
        random = self.rng
        alpha, beta = random.uniform(-np.pi, np.pi, (2, 24))
        self.marker = random.uniform(8., 15., (24, 1))*np.column_stack((np.cos(alpha), np.sin(alpha)))
        self.ray = np.column_stack((np.cos(beta), np.sin(beta)))
        self.pitch = random.uniform(.67, 1.08, 24)
        self.index = np.zeros(self.B, dtype=int)
        self.echo = random.uniform(.48, .84, 12)
        self.tap = random.integers(9, 24, 12)
        self.x_prev = np.zeros((self.B, 5, 5), dtype=np.float64)
        self.u_prev = np.zeros((self.B, 3), dtype=np.float64)
        self.c_prev = np.zeros((self.B, 3), dtype=np.float64)
        # The hardware stays calibrated across trials. Every acquisition uses new innovations.
        self.rng = np.random.default_rng([int(cfg["seed"]), MASTER_SEED])

    def next_tick(self, tick):
        B = self.B
        cfg = self.cfg
        if tick == 0:
            r = np.zeros(B, dtype=np.float64)
            d = np.zeros(B, dtype=np.float64)
            a = np.zeros(B, dtype=np.float64)
        else:
            r = self.rng.uniform(cfg["r_range"][0], cfg["r_range"][1], B)
            d = self.rng.uniform(cfg["d_range"][0], cfg["d_range"][1], B)
            a = self.rng.uniform(cfg["a_range"][0], cfg["a_range"][1], B)
            r[self.rng.random(B) < cfg["p_r_break"]] = 0.0
            d[self.rng.random(B) < cfg["p_d_break"]] = 0.0
            if cfg.get("stress_mode") == "B" and tick == 2:
                # Explicit mid-run simultaneous reset on half the rigs
                r[:3] = 0.0
                d[:3] = 0.0
                a[:3] = 0.0
            elif cfg.get("stress_mode") == "A" and tick == 2:
                d[1] = 0.0

        eps_x = self.rng.normal(0.0, 1.0, (B, 5, 5))
        innov_x = np.einsum("ij,bjk->bik", self.L_cov, eps_x)
        x = r[:, None, None] * self.x_prev + np.sqrt(1.0 - r ** 2)[:, None, None] * innov_x
        u = d[:, None] * self.u_prev + np.sqrt(1.0 - d ** 2)[:, None] * self.rng.normal(0.0, 1.0, (B, 3))
        if cfg.get("stress_mode") == "A" and tick == 2:
            u[1] = np.array([2.1, -1.8, 1.6], dtype=np.float64)
        unlock = (self.rng.random(B) < cfg['p_unlock']) | (tick == 0)
        last = self.index.copy()
        self.index[unlock] = self.rng.integers(-3, 4, unlock.sum())
        theta = np.pi*self.index/12
        cs, sn = np.cos(theta), np.sin(theta)
        rot = np.zeros((B, 3, 3))
        rot[:, 0, 0] = rot[:, 1, 1] = cs
        rot[:, 0, 1] = -sn
        rot[:, 1, 0] = sn
        rot[:, 2, 2] = 1.
        # Eccentric cable strain impulse in fixed coordinates.
        impulse = 1.85*np.column_stack((cs-np.cos(np.pi*last/12),
                                        sn-np.sin(np.pi*last/12), np.zeros(B)))
        c = impulse + a[:, None] * self.c_prev + (1.0 - a)[:, None] * u + 0.035 * self.rng.normal(0.0, 1.0, (B, 3))
        self.x_prev, self.u_prev, self.c_prev = x, u, c

        # Electrical synthesis with carrier deformation + contact faults
        contact_basis = rm.basis(rm.ANGLE[None, :] + theta[:, None])
        local = np.einsum("bji,bj->bi", rot, c)
        artifact = np.einsum("bij,bj->bi", self.response, local).reshape(B, 4, 5)
        f_obs = (contact_basis @ x[:, :4].transpose(0, 2, 1)
                 + rm.H @ artifact.transpose(0, 2, 1))*rm.SCALE[:4]
        is_fault = self.rng.random((B, 12)) < cfg["p_fault"]
        f_faulted = f_obs.copy()
        n_f = int(is_fault.sum())
        if n_f > 0:
            f_faulted[is_fault] += _FAULT_MEAN + self.rng.normal(0.0, 1.0, (n_f, 4)) * _FAULT_STD

        cal_mut = dict(
            echo=self.echo.copy(),
            tap=self.tap.astype(float),
            tick=np.array(float(tick), dtype=np.float64),
            mv=self.mv.copy(),
            tp=np.array(self.tp, dtype=np.float64),
            sigma=np.array(self.sigma, dtype=np.float64),
            ar=np.array(self.ar, dtype=np.float64),
        )
        trace = rm.voltage(f_faulted, cal_mut)

        delayed = (np.arange(600)-self.tap[:, None]) % 600
        trace = (trace + self.echo[:, None]*trace[:, np.arange(12)[:, None], delayed])/(1+self.echo[:, None])

        # Baseline variation
        b_coef = self.rng.normal(0.0, 1.0, (B, 12, 4)) * _BASE_STDS
        trace += np.einsum("blk,tk->blt", b_coef, _B_BASE)

        # AR(1) stationary electronics noise (no wraparound)
        z_n = self.rng.normal(0.0, 1.0, (B, 12, 600))
        e_n = np.empty_like(z_n)
        e_n[..., 0] = self.sigma * z_n[..., 0]
        s_ar = self.sigma * np.sqrt(1.0 - self.ar ** 2)
        for j in range(1, 600):
            e_n[..., j] = self.ar * e_n[..., j - 1] + s_ar * z_n[..., j]
        trace += e_n

        # Bursts
        is_burst = self.rng.random((B, 12)) < cfg["p_burst"]
        for b_i, l_i in np.argwhere(is_burst):
            L = int(self.rng.integers(14, 38))
            st = int(self.rng.integers(0, 600))
            sb = float(self.rng.uniform(cfg["burst_std"][0], cfg["burst_std"][1]))
            idx = (st + np.arange(L)) % 600
            trace[b_i, l_i, idx] += self.rng.normal(0.0, sb, L)

        # Gaps (wrap modulo 600, may straddle trigger)
        is_gap = self.rng.random((B, 12)) < 0.065
        for b_i, l_i in np.argwhere(is_gap):
            L = int(self.rng.integers(16, 44))
            st = int(self.rng.integers(0, 600))
            idx = (st + np.arange(L)) % 600
            trace[b_i, l_i, idx] = np.nan

        # Whole lead-beat dropouts & persistent outages
        is_drop = self.rng.random((B, 12)) < 0.025
        trace[is_drop] = np.nan
        trace[self.outages] = np.nan

        # Explicit stress edge cases per CONTRACT.md
        if cfg.get("stress_mode") == "A":
            if tick == 1:
                # Entire missing lead bank on rig 0!
                trace[0, :, :] = np.nan
            if tick in (0, 2):
                # Deterministic gap straddling trigger (584..599, 0..21) on rig 1
                trig_gap = (584 + np.arange(38)) % 600
                for ch in (0, 1, 6, 7):
                    trace[1, ch, trig_gap] = np.nan
        elif cfg.get("stress_mode") == "B":
            if tick == 1:
                # Burst straddling trigger + trigger gap on different rigs
                trig_b = (590 + np.arange(26)) % 600
                for ch in range(12):
                    trace[0, ch, trig_b] += self.rng.normal(0.0, 0.52, 26)
                trig_g = (586 + np.arange(30)) % 600
                trace[2, 1, trig_g] = np.nan
                trace[3, 4, :] = np.nan

        # Mechanical tracks (8 tracks x 8 readings = 64 per rig-beat)
        vertex = self.rng.integers(24, 192, size=(B, 64), dtype=np.int64)
        frame = np.hstack([
            self.rng.integers(12, 29, size=(B, 48), dtype=np.int64),
            self.rng.integers(5, 42, size=(B, 16), dtype=np.int64),
        ])
        beam = self.rng.normal(0.0, 1.0, (B, 64, 3))
        beam /= np.linalg.norm(beam, axis=-1, keepdims=True)
        span = np.empty((B, 64), dtype=np.float64)
        for b in range(B):
            for k in range(8):
                span[b, 8 * k:8 * (k + 1)] = self.rng.uniform(
                    cfg["span_range"][0], cfg["span_range"][1]
                )

        # In-plane interferometer only fires during a clutch event.
        motion = self.marker @ (rot[:, :2, :2]-np.eye(2)).transpose(0, 2, 1) + u[:, None, :2]
        length = (self.ray*motion).sum(-1) + self.rng.normal(0., .048, (B, 24))
        fringe = (length + .5*self.pitch) % self.pitch - .5*self.pitch
        spurious = self.rng.random((B, 24)) < .085
        fringe[spurious] = (self.rng.uniform(-.5, .5, (B, 24))*self.pitch)[spurious]
        fringe[~unlock] = np.nan

        study_mut = dict(
            marker=self.marker.copy(), ray=self.ray.copy(), pitch=self.pitch.copy(),
            fringe=fringe, unlocked=unlock.astype(float),
            **cal_mut,
            radii=self.radii.copy(),
            rho=np.zeros(B - 1, dtype=np.float64),
            cov=self.cov.copy(),
            rhythm=r,
            drift=d,
            retention=a,
            response=self.response.copy(),
            span=span,
            vertex=vertex,
            frame=frame,
            beam=beam,
            noise=np.array(self.noise, dtype=np.float64),
            bias=np.array(self.bias, dtype=np.float64),
        )

        clean_true, lag_true, phase_true, xyz_true = rm.render(self.ref_encoder, x, study_mut)
        registered = dict(study_mut, vertex=vertex//24*24+(vertex+self.index[:, None])%24)
        ideal = rm.tracks(x, phase_true, registered)
        offset = self.rng.normal(0.0, self.bias, (B, 8))
        point = self.rng.normal(0.0, self.noise, (B, 64))
        is_broad = self.rng.random((B, 64)) < cfg["p_broad"]
        broad = np.where(is_broad, self.rng.normal(0.0, 3.8, (B, 64)), 0.0)
        z_mech = (
            ideal
            + 1.25 * np.einsum("bji,bi->bj", beam, u)
            + np.repeat(offset, 8, axis=1)
            + point
            + broad
        )
        tags = (z_mech + span) % (2.0 * span) - span
        # Guard against rare IEEE-754 wrap rounding to +span
        tags = np.where(tags >= span, -span, tags)
        study_mut["tags"] = tags

        # Build read-only dicts for stage 1 and stage 2
        trace_ro = _readonly_copy(trace, np.float64)
        cal_ro = {k: _readonly_copy(v, np.float64) for k, v in cal_mut.items()}
        study_ro = {}
        for k, v in study_mut.items():
            dt = np.int64 if k in ("vertex", "frame") else np.float64
            study_ro[k] = _readonly_copy(v, dt)

        truth = dict(
            x=x, index=self.index.copy(), u=u, c=c,
            clean=clean_true,
            lag=lag_true,
            xyz=xyz_true,
            C=rm.facet_cross(xyz_true),
        )
        return trace_ro, cal_ro, study_ro, truth
