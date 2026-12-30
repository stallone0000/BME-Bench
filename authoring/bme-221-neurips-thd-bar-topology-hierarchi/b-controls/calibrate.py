"""Design and calibrate all 12 independent hidden regimes strictly from CONTRACT.md."""
import time
import numpy as np
import torch
from model.norm_ms_quantizer import NormMSVectorQuantizer
from model.standard_1020_chorder import standard_1020
from solvers import (
    TOPO,
    compute_scale_embeddings,
    ExactBayesSolver,
    MyopicExactSpatialSolver,
    NoPickupCouplingSolver,
    ExactPJensenASolver,
    FactorizedTemporalMapPickupSolver,
    CoordinateMeanFieldSolver,
)

CEILINGS_POOLED = {
    "waveform": 18.15,
    "local_contrast": 9.42,
    "amplitude": 10.84,
    "token_brier": 0.46,
    "outage_brier": 0.187,
}
CEILINGS_REGIME = {
    "waveform": 21.95,
    "local_contrast": 11.15,
    "amplitude": 12.5,
    "token_brier": 0.534,
    "outage_brier": 0.231,
}


def make_bank(rng, freqs=None, phases=None):
    t = np.arange(200, dtype=np.float64) / 200.0
    if freqs is None:
        freqs = np.sort(rng.choice(np.arange(2, 46), size=3, replace=False))
    if phases is None:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
    rows = []
    for f, ph in zip(freqs, phases):
        ang = 2.0 * np.pi * f * t + ph
        rows.append(np.cos(ang))
        rows.append(np.sin(ang))
    return np.stack(rows, axis=0)


def make_book_and_kernels(rng, scale_gains, book_scale=5.2, rot_strength=0.45, band_aniso=0.55):
    """Create physically structured 5x6 EEG rhythm codebook and 5x6x6 kernels.
    Tokens represent distinct rhythm power/phase states (some quiet, some band-dominant,
    some broadband with opposing phases) so both phase AND amplitude carry information.
    """
    # Base directions in R^6 with distinct band amplitude profiles + phase diversity
    # 5 tokens: 3 band-dominant rhythms + 1 broadband burst + 1 low-amplitude quiescent state
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(5, 3))
    # Amplitude profiles (5, 3) for the 3 bands
    base_amps = np.array([
        [1.35, 0.45, 0.35],
        [0.40, 1.35, 0.45],
        [0.35, 0.45, 1.35],
        [1.10, 1.05, 0.95],
        [0.25, 0.25, 0.25],
    ], dtype=np.float64)
    # Mix with isotropic random variation controlled by band_aniso
    iso_amps = rng.uniform(0.55, 1.25, size=(5, 3))
    amps = band_aniso * base_amps + (1.0 - band_aniso) * iso_amps
    amps *= rng.uniform(0.88, 1.12, size=(5, 3))
    # Randomize token ordering
    amps = amps[rng.permutation(5)]

    book = np.empty((5, 6), dtype=np.float64)
    for b in range(3):
        book[:, 2 * b] = amps[:, b] * np.cos(angles[:, b])
        book[:, 2 * b + 1] = amps[:, b] * np.sin(angles[:, b])
    # Center slightly to reduce trivial DC bias while preserving distinct radii
    book = book - 0.35 * book.mean(axis=0, keepdims=True)
    # Normalize RMS row norm to book_scale
    rms_norm = np.sqrt(np.mean(np.sum(book * book, axis=1)))
    book = book * (book_scale / rms_norm)

    kernels = np.empty((5, 6, 6), dtype=np.float64)
    for s in range(5):
        if rot_strength > 0:
            A = np.eye(6) + rot_strength * rng.normal(size=(6, 6))
            Q, R = np.linalg.qr(A)
            Q = Q * np.sign(np.diag(R))[None, :]
        else:
            Q = np.eye(6)
        M_s = scale_gains[s] * Q
        kernels[s] = 2.0 * M_s - np.eye(6)
    return book, kernels


def make_transition(rng, n, diag_prob, shift=0):
    mat = np.full((n, n), (1.0 - diag_prob) / (n - 1), dtype=np.float64)
    for i in range(n):
        j = (i + shift) % n
        mat[i, j] = diag_prob
    mat *= rng.uniform(0.88, 1.12, size=(n, n))
    mat /= mat.sum(axis=1, keepdims=True)
    return mat


def make_zone_p(rng, peak_prob, coupling="root_plus_prev"):
    zp = np.empty((3, 5, 5, 5), dtype=np.float64)
    for k in range(3):
        perm = rng.permutation(5)
        for r in range(5):
            for pz in range(5):
                if coupling == "root_plus_prev":
                    target = (perm[r] + pz + k) % 5
                elif coupling == "sticky_or_jump":
                    target = pz if (r % 2 == 0) else (pz + r + k + 1) % 5
                else:
                    target = (2 * r + pz + k) % 5
                row = np.full(5, (1.0 - peak_prob) / 4.0, dtype=np.float64)
                row[target] = peak_prob
                row *= rng.uniform(0.94, 1.06, size=5)
                row /= row.sum()
                zp[k, r, pz] = row
    return zp


def make_local_p(rng, peak_s2, peak_s3, peak_s4):
    lp = np.empty((138, 5, 5), dtype=np.float64)
    for idx in range(138):
        node = idx + 4
        pk = peak_s2 if node < 16 else (peak_s3 if node < 52 else peak_s4)
        perm = rng.permutation(5)
        for p in range(5):
            row = np.full(5, (1.0 - pk) / 4.0, dtype=np.float64)
            row[perm[p]] = pk
            row *= rng.uniform(0.90, 1.10, size=5)
            row /= row.sum()
            lp[idx, p] = row
    return lp


def generate_recording(rng, cfg):
    T = cfg["T"]
    book, kernels = make_book_and_kernels(
        rng,
        cfg["scale_gains"],
        book_scale=cfg["book_scale"],
        rot_strength=cfg.get("rot_strength", 0.45),
        band_aniso=cfg.get("band_aniso", 0.55),
    )
    E, _, _ = compute_scale_embeddings(book, kernels)

    base_global_p = make_transition(rng, 5, cfg["global_diag"], shift=cfg.get("global_shift", 0))
    base_zone_p = make_zone_p(rng, cfg["zone_peak"], cfg.get("zone_coupling", "root_plus_prev"))
    base_local_p = make_local_p(rng, cfg["peak_s2"], cfg["peak_s3"], cfg["peak_s4"])
    base_switch = make_transition(rng, 3, cfg["switch_diag"], shift=cfg.get("switch_shift", 0))
    base_bank = make_bank(rng)

    # Pickup field aligned partially with coarse scalp space (realistic common-mode + gradient)
    ch_coords = np.linspace(-1.0, 1.0, 90)
    pickup_base = np.zeros((3, 90, 6), dtype=np.float64)
    for u in range(3):
        # Mix a root-like direction with a distinct interference direction
        g_vec = rng.normal(size=(6,))
        g_vec /= np.linalg.norm(g_vec)
        if u > 0:
            # Partially mimic difference of two root embeddings so naive coarse pickup gets fooled
            root_diff = E[0, u] - E[0, 0]
            rd_norm = np.linalg.norm(root_diff)
            if rd_norm > 1e-6:
                g_vec = 0.65 * (root_diff / rd_norm) + 0.35 * g_vec
                g_vec /= np.linalg.norm(g_vec)
        amp = cfg["pickup_amp"] * (0.2 if u == 0 else 1.0)
        if cfg.get("spatial_tilt", False):
            spatial = 0.55 + 0.75 * ch_coords * (1.0 if u == 1 else -1.0)
        else:
            spatial = 1.0 + 0.25 * ch_coords * (u - 1)
        pickup_base[u] = amp * (
            spatial[:, None] * g_vec[None, :]
            + 0.25 * rng.normal(size=(90, 6)) * (0.2 if u == 0 else 1.0)
        )

    outage_zones = [set() for _ in range(T)]
    mode = cfg["outage_mode"]
    if mode == "single_random":
        n_out = max(3, T // 4)
        ts = rng.choice(np.arange(1, T), size=min(n_out, T - 1), replace=False)
        for t in ts:
            outage_zones[int(t)].add(int(rng.integers(0, 3)))
    elif mode == "rolling":
        for t in range(1, T, 2):
            outage_zones[t].add((t // 2) % 3)
            if t % 8 == 5:
                outage_zones[t].add(((t // 2) + 1) % 3)
    elif mode == "burst":
        t = 2
        k = int(rng.integers(0, 3))
        while t < T - 1:
            burst_len = int(rng.integers(2, 4))
            for dt in range(burst_len):
                if t + dt < T:
                    outage_zones[t + dt].add(k)
            k = (k + 1) % 3
            t += burst_len + 3
    elif mode == "heavy_with_m0":
        for t in range(1, T):
            if t == T // 2:
                outage_zones[t].update({0, 1, 2})
            elif t % 3 == 0:
                outage_zones[t].add((t // 3) % 3)

    if not any(len(s) > 0 for s in outage_zones):
        outage_zones[min(2, T - 1)].add(0)

    frames = []
    truth = {
        "x_true": np.empty((T, 142), dtype=np.int64),
        "u_true": np.empty(T, dtype=np.int64),
        "C_true": np.empty((T, 90, 6), dtype=np.float64),
        "B_true": np.empty((T, 90, 3), dtype=np.float64),
        "outage_events": [],
    }

    r_prev = 0
    z_prev = [0, 0, 0]
    u_prev = 0
    parents = TOPO["parents"]
    anc = TOPO["ch_anc"]
    zone_chs = TOPO["zone_chs"]

    for t in range(T):
        bank = make_bank(rng) if cfg.get("vary_bank", False) else base_bank.copy()
        if cfg.get("vary_trans", False) and (t % 5 == 0 and t > 0):
            global_p = make_transition(rng, 5, cfg["global_diag"], shift=int(rng.integers(0, 2)))
            zone_p = make_zone_p(rng, cfg["zone_peak"], cfg.get("zone_coupling", "root_plus_prev"))
            local_p = make_local_p(rng, cfg["peak_s2"], cfg["peak_s3"], cfg["peak_s4"])
            switch = make_transition(rng, 3, cfg["switch_diag"])
        else:
            global_p = base_global_p.copy()
            zone_p = base_zone_p.copy()
            local_p = base_local_p.copy()
            switch = base_switch.copy()

        u_t = int(rng.choice(3, p=switch[u_prev]))
        r_t = int(rng.choice(5, p=global_p[r_prev]))
        z_t = [int(rng.choice(5, p=zone_p[k, r_t, z_prev[k]])) for k in range(3)]

        x = np.empty(142, dtype=np.int64)
        x[0] = r_t
        x[1] = z_t[0]
        x[2] = z_t[1]
        x[3] = z_t[2]
        for v in range(4, 142):
            x[v] = int(rng.choice(5, p=local_p[v - 4, x[parents[v]]]))

        C = (
            E[0, x[0]][None, :]
            + E[1, x[1 + anc[:, 0]]]
            + E[2, x[4 + anc[:, 1]]]
            + E[3, x[16 + anc[:, 2]]]
            + E[4, x[52:]]
        )
        B = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            B[:, b] = np.hypot(C[:, 2 * b], C[:, 2 * b + 1])

        present = []
        for k in range(3):
            if k in outage_zones[t]:
                continue
            for c in zone_chs[k]:
                if rng.random() >= cfg["ch_drop_rate"]:
                    present.append(c)
        present_set = set(present)
        for k in range(3):
            if all(c not in present_set for c in zone_chs[k]):
                truth["outage_events"].append((t, k, zone_p[k, r_t, z_prev[k]].copy()))

        if cfg.get("shuffle_names", True) and len(present) > 0:
            rng.shuffle(present)
        M = len(present)
        names = [standard_1020[c] for c in present]

        if M > 0:
            if cfg.get("hetero_sigma", False):
                ch_scale = rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=(M, 1))
                band_scale = rng.uniform(0.75, 1.35, size=(M, 6))
                sigma = ch_scale * band_scale
            else:
                sigma = rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=(M, 6))
            drift = 1.0 + 0.08 * np.sin(0.4 * t)
            field = pickup_base[:, present, :] * drift
            eps = rng.normal(0.0, sigma)
            coeff_meas = C[present] + field[u_t] + eps
            w = rng.normal(0.0, 1.5, size=(M, 200))
            w_perp = w - ((w @ bank.T) * 0.01) @ bank
            eeg = coeff_meas @ bank + w_perp
        else:
            sigma = np.empty((0, 6), dtype=np.float64)
            field = np.empty((3, 0, 6), dtype=np.float64)
            eeg = np.empty((0, 200), dtype=np.float64)

        frames.append({
            "names": names,
            "eeg": eeg,
            "bank": bank,
            "sigma": sigma,
            "field": field,
            "switch": switch,
            "book": book.copy(),
            "kernels": kernels.copy(),
            "global_p": global_p,
            "zone_p": zone_p,
            "local_p": local_p,
        })
        truth["x_true"][t] = x
        truth["u_true"][t] = u_t
        truth["C_true"][t] = C
        truth["B_true"][t] = B
        r_prev, z_prev, u_prev = r_t, z_t, u_t

    return frames, truth


def score_recording(decoder, frames, truth, solver_cls):
    T = len(frames)
    solver = solver_cls()
    P_all = np.empty((T, 142, 5), dtype=np.float64)
    A_all = np.empty((T, 90, 3), dtype=np.float64)
    for t in range(T):
        P, A = solver.forward(frames[t])
        P_all[t] = P
        A_all[t] = A

    D_all = decoder.decode(P_all, frames[0]["book"], frames[0]["kernels"])
    C_all = truth["C_true"]
    B_all = truth["B_true"]
    E_all = D_all - C_all
    reg = decoder.regional(E_all)
    reg_exp = decoder.expand_chans_by_copy(
        torch.as_tensor(reg, dtype=torch.float64),
        decoder.levels[2],
        decoder.levels[-1],
    ).numpy()
    R_all = E_all - reg_exp

    wf = float(np.mean(np.sum(E_all * E_all, axis=-1)) / 2.0)
    lc = float(np.mean(np.sum(R_all * R_all, axis=-1)) / 2.0)
    amp = float(np.mean(np.sum((A_all - B_all) ** 2, axis=-1)) / 2.0)

    x_true = truth["x_true"]
    oh = np.zeros_like(P_all)
    oh[np.arange(T)[:, None], np.arange(142)[None, :], x_true] = 1.0
    tb = float(np.mean(np.sum((P_all - oh) ** 2, axis=-1)))

    ob = float(np.mean([
        1.0 + np.dot(P_all[t, k + 1], P_all[t, k + 1]) - 2.0 * np.dot(q, P_all[t, k + 1])
        for (t, k, q) in truth["outage_events"]
    ]))
    max_B = float(np.max(B_all))
    return dict(waveform=wf, local_contrast=lc, amplitude=amp, token_brier=tb, outage_brier=ob, max_B=max_B)


def main():
    decoder = NormMSVectorQuantizer()
    # Test calibrated baseline profile
    cfg = dict(
        T=24,
        book_scale=4.7,
        scale_gains=[1.05, 1.05, 1.05, 1.00, 1.05],
        rot_strength=0.40,
        band_aniso=0.65,
        global_diag=0.80,
        zone_peak=0.928,
        peak_s2=0.64,
        peak_s3=0.58,
        peak_s4=0.52,
        switch_diag=0.72,
        pickup_amp=5.5,
        ch_drop_rate=0.16,
        sigma_lo=2.4,
        sigma_hi=4.2,
        outage_mode="rolling",
        vary_bank=True,
        vary_trans=False,
        hetero_sigma=True,
        shuffle_names=True,
    )
    rng = np.random.default_rng(202502)
    recs = [generate_recording(rng, cfg) for _ in range(5)]

    solvers = [
        ("ExactBayes", ExactBayesSolver),
        ("MyopicSpatial", MyopicExactSpatialSolver),
        ("NoPickup", NoPickupCouplingSolver),
        ("ExactP_JensenA", ExactPJensenASolver),
        ("FactTemp_MapU_JensenA", FactorizedTemporalMapPickupSolver),
        ("CoordMeanField", CoordinateMeanFieldSolver),
    ]
    print(f"{'Solver':<24} {'WF':>7} {'LC':>7} {'AMP':>7} {'TB':>7} {'OB':>7} {'maxB':>6} {'Time':>6}")
    print(f"{'POOLED CEILING':<24} {18.15:7.3f} {9.42:7.3f} {10.84:7.3f} {0.460:7.3f} {0.187:7.3f}")
    print(f"{'TARGET (20% headroom)':<24} {14.52:7.3f} {7.54:7.3f} {8.67:7.3f} {0.368:7.3f} {0.150:7.3f}")
    for name, cls in solvers:
        t0 = time.perf_counter()
        ms = [score_recording(decoder, f, tr, cls) for f, tr in recs]
        dt = time.perf_counter() - t0
        avg = {k: np.mean([m[k] for m in ms]) for k in ms[0]}
        print(
            f"{name:<24} {avg['waveform']:7.3f} {avg['local_contrast']:7.3f} "
            f"{avg['amplitude']:7.3f} {avg['token_brier']:7.3f} {avg['outage_brier']:7.3f} {avg['max_B']:6.1f} {dt:5.2f}s"
        )


if __name__ == "__main__":
    main()
