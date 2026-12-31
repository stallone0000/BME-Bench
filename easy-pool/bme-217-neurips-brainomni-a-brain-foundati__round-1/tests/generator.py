"""Independent adversarial hidden workload generator strictly from CONTRACT.md."""
from __future__ import annotations

import numpy as np
from scipy.fft import idct
from device import field as device_field

C = 64
T = 512
S = 16
BLOCK_LEN = 16
N_BLOCKS = T // BLOCK_LEN  # 32
FS = 256.0


REGIME_SPECS = [
    {
        "name": "regime_0_baseline_multimodal",
        "kind_counts": (22, 21, 21),
        "absent_counts": (6, 5, 5),
        "row_scale": 1.13,
        "n_switches": (2,),
        "b_g": (0.21, 0.25),
        "b_a": (0.09, 0.13),
        "r_amp": (3.5, 7.5),
        "r_bb": (2.0, 4.2),
        "tap": (0.12, 0.30),
        "lags": (1, 2),
        "sigma": (0.042, 0.068),
        "erasure_rate": (0.08, 0.13),
        "fault_rate": (0.10, 0.16),
        "fault_std": (0.6, 1.4),
        "fault_burst": False,
        "interval_drop": False,
        "psd_mode": "broad_neuro",
        "budget": (1280, 1472),
        "force_switch_in_window": False,
    },
    {
        "name": "regime_1_severe_ref_coupling",
        "kind_counts": (24, 20, 20),
        "absent_counts": (6, 5, 5),
        "row_scale": 1.12,
        "n_switches": (3,),
        "b_g": (0.22, 0.27),
        "b_a": (0.16, 0.20),
        "r_amp": (11.0, 15.0),
        "r_bb": (6.0, 9.0),
        "tap": (0.14, 0.34),
        "lags": (1, 2, 3),
        "sigma": (0.042, 0.068),
        "erasure_rate": (0.10, 0.15),
        "fault_rate": (0.12, 0.18),
        "fault_std": (0.7, 1.6),
        "fault_burst": False,
        "interval_drop": False,
        "psd_mode": "broad_neuro",
        "budget": (1248, 1440),
        "force_switch_in_window": False,
    },
    {
        "name": "regime_2_heavy_gain_switches",
        "kind_counts": (20, 22, 22),
        "absent_counts": (5, 6, 5),
        "row_scale": 1.12,
        "n_switches": (3,),
        "b_g": (0.27, 0.31),
        "b_a": (0.12, 0.17),
        "r_amp": (5.5, 11.0),
        "r_bb": (2.8, 6.0),
        "tap": (0.16, 0.36),
        "lags": (1, 2, 3),
        "sigma": (0.042, 0.068),
        "erasure_rate": (0.10, 0.15),
        "fault_rate": (0.12, 0.18),
        "fault_std": (0.7, 1.6),
        "fault_burst": False,
        "interval_drop": False,
        "psd_mode": "mixed_overlap",
        "budget": (1216, 1408),
        "force_switch_in_window": True,
    },
    {
        "name": "regime_3_burst_contact_faults",
        "kind_counts": (22, 22, 20),
        "absent_counts": (6, 6, 4),
        "row_scale": 1.10,
        "n_switches": (2, 3),
        "b_g": (0.23, 0.28),
        "b_a": (0.11, 0.16),
        "r_amp": (4.5, 10.0),
        "r_bb": (2.2, 5.5),
        "tap": (0.14, 0.32),
        "lags": (1, 2, 3),
        "sigma": (0.032, 0.058),
        "erasure_rate": (0.07, 0.11),
        "fault_rate": (0.28, 0.36),
        "fault_std": (1.0, 2.0),
        "fault_burst": True,
        "interval_drop": False,
        "psd_mode": "broad_neuro",
        "budget": (1216, 1408),
        "force_switch_in_window": False,
    },
    {
        "name": "regime_4_long_memory_erasure",
        "kind_counts": (21, 22, 21),
        "absent_counts": (5, 6, 5),
        "row_scale": 1.06,
        "n_switches": (2, 3),
        "b_g": (0.22, 0.28),
        "b_a": (0.10, 0.16),
        "r_amp": (4.5, 9.5),
        "r_bb": (2.2, 5.0),
        "tap": (0.35, 0.50),
        "lags": (2, 3, 4),
        "sigma": (0.028, 0.052),
        "erasure_rate": (0.20, 0.27),
        "fault_rate": (0.08, 0.13),
        "fault_std": (0.6, 1.5),
        "fault_burst": False,
        "interval_drop": True,
        "psd_mode": "mixed_overlap",
        "budget": (1248, 1440),
        "force_switch_in_window": False,
    },
    {
        "name": "regime_5_narrowband_spectral_overlap",
        "kind_counts": (22, 21, 21),
        "absent_counts": (5, 5, 6),
        "row_scale": 1.12,
        "n_switches": (2, 3),
        "b_g": (0.22, 0.28),
        "b_a": (0.11, 0.17),
        "r_amp": (5.5, 11.5),
        "r_bb": (2.8, 6.2),
        "tap": (0.18, 0.38),
        "lags": (1, 2, 3),
        "sigma": (0.050, 0.082),
        "erasure_rate": (0.12, 0.18),
        "fault_rate": (0.16, 0.22),
        "fault_std": (0.7, 1.7),
        "fault_burst": False,
        "interval_drop": False,
        "psd_mode": "narrowband",
        "budget": (1088, 1248),
        "force_switch_in_window": False,
    },
    {
        "name": "regime_6_tight_budget_diff_playback",
        "kind_counts": (21, 21, 22),
        "absent_counts": (5, 5, 6),
        "row_scale": 1.06,
        "n_switches": (2, 3),
        "b_g": (0.22, 0.27),
        "b_a": (0.11, 0.16),
        "r_amp": (4.5, 9.5),
        "r_bb": (2.2, 5.2),
        "tap": (0.14, 0.32),
        "lags": (1, 2, 3),
        "sigma": (0.052, 0.086),
        "erasure_rate": (0.09, 0.13),
        "fault_rate": (0.10, 0.15),
        "fault_std": (0.6, 1.4),
        "fault_burst": False,
        "interval_drop": False,
        "psd_mode": "broad_neuro",
        "budget": (1024, 1120),
        "force_switch_in_window": False,
    },
    {
        "name": "regime_7_compound_adversarial",
        "kind_counts": (22, 21, 21),
        "absent_counts": (6, 5, 5),
        "row_scale": 1.06,
        "n_switches": (3,),
        "b_g": (0.25, 0.30),
        "b_a": (0.14, 0.19),
        "r_amp": (8.0, 14.0),
        "r_bb": (4.5, 8.5),
        "tap": (0.24, 0.42),
        "lags": (2, 3, 4),
        "sigma": (0.028, 0.052),
        "erasure_rate": (0.12, 0.17),
        "fault_rate": (0.15, 0.21),
        "fault_std": (0.8, 1.7),
        "fault_burst": True,
        "interval_drop": False,
        "psd_mode": "mixed_overlap",
        "budget": (1152, 1312),
        "force_switch_in_window": True,
    },
]


def _fib_sphere(n: int, rng: np.random.Generator, jitter: float) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * idx + rng.uniform(0.0, 2.0 * np.pi)
    pts = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
    # Random SO(3) rotation so geometry changes cleanly between recordings
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    pts = pts @ q_mat.T
    pts = pts + rng.normal(0.0, jitter, size=pts.shape)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def _encode_leadfield(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode arbitrary (C, 16) matrix L into (query, gain) for device.field."""
    eps = 1e-4
    pos = np.maximum(L, 0.0) + eps
    neg = np.maximum(-L, 0.0) + eps
    gain = np.maximum(pos.sum(axis=1), neg.sum(axis=1)) * 1.15
    p0 = pos / gain[:, None]
    p1 = neg / gain[:, None]
    a0 = 1.0 - p0.sum(axis=1, keepdims=True)
    a1 = 1.0 - p1.sum(axis=1, keepdims=True)
    P0 = np.concatenate([p0, a0], axis=1)
    P1 = np.concatenate([p1, a1], axis=1)
    scale = np.sqrt(17.0)
    query = np.concatenate([scale * np.log(P0), scale * np.log(P1)], axis=1)
    return query.astype(np.float64), gain.astype(np.float64)


def _build_geometry(
    rng: np.random.Generator,
    kind_counts: tuple[int, int, int],
    absent_counts: tuple[int, int, int],
    row_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    for _attempt in range(200):
        kind = np.array(
            [0] * kind_counts[0] + [1] * kind_counts[1] + [2] * kind_counts[2],
            dtype=np.int64,
        )
        rng.shuffle(kind)

        src_pos = _fib_sphere(S, rng, jitter=0.10) * rng.uniform(0.60, 0.76, size=(S, 1))
        src_ori = rng.normal(size=(S, 3))
        src_ori /= np.linalg.norm(src_ori, axis=1, keepdims=True)

        sen_pos = _fib_sphere(C, rng, jitter=0.08)
        sen_ori = sen_pos + rng.normal(0.0, 0.06, size=sen_pos.shape)
        sen_ori /= np.linalg.norm(sen_ori, axis=1, keepdims=True)

        L = np.zeros((C, S), dtype=np.float64)
        for c in range(C):
            diff = sen_pos[c] - src_pos
            dist = np.linalg.norm(diff, axis=1) + 0.16
            if kind[c] == 0:
                # Scalp potential (radial + tangential dipole potential)
                L[c] = np.sum(src_ori * diff, axis=1) / (dist**3)
            elif kind[c] == 1:
                # Axial gradiometer (radial difference of B)
                b1 = np.cross(src_ori, diff) / (dist[:, None] ** 3)
                diff2 = (1.16 * sen_pos[c]) - src_pos
                dist2 = np.linalg.norm(diff2, axis=1) + 0.16
                b2 = np.cross(src_ori, diff2) / (dist2[:, None] ** 3)
                L[c] = np.sum((b1 - b2) * sen_ori[c], axis=1)
            else:
                # Magnetometer (B . n)
                b = np.cross(src_ori, diff) / (dist[:, None] ** 3)
                L[c] = np.sum(b * sen_ori[c], axis=1)

        # Clean within-type mean reference of the full array + dimensionless scale
        for k in (0, 1, 2):
            idx = kind == k
            L[idx] -= L[idx].mean(axis=0, keepdims=True)
            k_scale = row_scale * rng.uniform(0.95, 1.05)
            rms_row = float(np.sqrt(np.mean(np.sum(L[idx] ** 2, axis=1))))
            if rms_row < 1e-8:
                break
            L[idx] *= k_scale / rms_row
        else:
            # Normalize global RMS row norm tightly to row_scale
            global_rms = float(np.sqrt(np.mean(np.sum(L**2, axis=1))))
            L *= row_scale / global_rms

            sv_full = np.linalg.svd(L, compute_uv=False)
            cond_full = sv_full[0] / max(sv_full[-1], 1e-12)
            row_norms = np.linalg.norm(L, axis=1)
            if cond_full > 9.0 or row_norms.min() < 0.35 or row_norms.max() > 2.2:
                continue

            # Select 16 absent leads across kinds
            absent = np.zeros(C, dtype=bool)
            for k in (0, 1, 2):
                idx = np.where(kind == k)[0]
                chosen = rng.choice(idx, size=absent_counts[k], replace=False)
                absent[chosen] = True

            sv_obs = np.linalg.svd(L[~absent], compute_uv=False)
            cond_obs = sv_obs[0] / max(sv_obs[-1], 1e-12)
            if cond_obs > 11.0:
                continue

            # Pick 4 disjoint same-kind ordered pairs from H
            pair_kinds = [0, 1, 2, int(np.argmax(absent_counts))]
            rng.shuffle(pair_kinds)
            used: set[int] = set()
            pairs = []
            ok = True
            for pk in pair_kinds:
                cands = [int(i) for i in np.where(absent & (kind == pk))[0] if int(i) not in used]
                if len(cands) < 2:
                    ok = False
                    break
                rng.shuffle(cands)
                found_pair = None
                for a_i in range(len(cands)):
                    for b_i in range(a_i + 1, len(cands)):
                        i0, i1 = cands[a_i], cands[b_i]
                        if np.linalg.norm(L[i0] - L[i1]) >= 0.35:
                            found_pair = (i0, i1)
                            break
                    if found_pair is not None:
                        break
                if found_pair is None:
                    ok = False
                    break
                used.add(found_pair[0])
                used.add(found_pair[1])
                pairs.append(found_pair)
            if not ok:
                continue

            query, gain = _encode_leadfield(L)
            L_auth = device_field(query, gain)
            assert np.max(np.abs(L_auth - L)) < 1e-10
            return kind, absent, np.array(pairs, dtype=np.int64), query, gain, L_auth

    raise RuntimeError("Failed to sample well-conditioned geometry")


def _sample_intervals(rng: np.random.Generator, n_switches: int) -> list[tuple[int, int]]:
    n_int = n_switches + 1
    rem = N_BLOCKS - 6 * n_int
    assert rem >= 0
    cuts = np.sort(rng.integers(0, rem + 1, size=n_int - 1))
    extra = np.diff(np.concatenate([[0], cuts, [rem]]))
    lengths = 6 + extra
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    return [(int(bounds[e]), int(bounds[e + 1])) for e in range(n_int)]


def _sample_psd(rng: np.random.Generator, mode: str) -> np.ndarray:
    freqs = np.arange(T, dtype=np.float64) / 4.0  # bin k -> k/4 Hz
    psd = np.zeros((S, T), dtype=np.float64)
    for s in range(S):
        if mode == "broad_neuro":
            f_lo = rng.uniform(0.25, 2.0)
            f_hi = rng.uniform(32.0, 56.0)
            alpha_exp = rng.uniform(0.8, 1.4)
            base = np.where((freqs >= f_lo) & (freqs <= f_hi), 1.0 / (freqs + 2.0) ** alpha_exp, 0.0)
            p = base.copy()
            for _ in range(int(rng.integers(1, 3))):
                f0 = rng.uniform(max(f_lo + 1.0, 3.0), f_hi - 3.0)
                bw = rng.uniform(1.5, 4.5)
                p += rng.uniform(1.5, 4.0) * np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
            p[(freqs < f_lo) | (freqs > f_hi)] = 0.0
        elif mode == "narrowband":
            # Overlapping narrowband neuro rhythms with strict spectral zeros elsewhere
            bands = [(0.5, 5.5), (4.0, 10.0), (7.5, 16.0), (12.0, 26.0), (20.0, 38.0), (30.0, 52.0)]
            chosen = rng.choice(len(bands), size=int(rng.integers(2, 4)), replace=False)
            p = np.zeros(T, dtype=np.float64)
            for bi in chosen:
                lo, hi = bands[int(bi)]
                mid = rng.uniform(lo + 0.5, hi - 0.5)
                bw = rng.uniform(0.75, 2.2)
                mask = (freqs >= lo) & (freqs <= hi)
                p[mask] += rng.uniform(1.0, 3.0) * (
                    0.15 + np.exp(-0.5 * ((freqs[mask] - mid) / bw) ** 2)
                )
        elif mode == "mixed_overlap":
            f_lo = rng.uniform(0.5, 3.0)
            f_hi = rng.uniform(24.0, 64.0)
            p = np.where((freqs >= f_lo) & (freqs <= f_hi), 1.0 / (freqs + 1.5) ** 1.05, 0.0)
            for _ in range(int(rng.integers(1, 4))):
                f0 = rng.uniform(f_lo + 1.0, f_hi - 2.0)
                bw = rng.uniform(1.0, 3.5)
                p += rng.uniform(1.5, 5.0) * np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
            p[(freqs < f_lo) | (freqs > f_hi)] = 0.0
        elif mode == "sparse_boundary":
            # Very sparse exact-zero PSD for boundary stability check
            p = np.zeros(T, dtype=np.float64)
            bins = rng.choice(np.arange(2, 120), size=6, replace=False)
            p[bins] = rng.uniform(0.5, 3.0, size=6)
        else:
            raise ValueError(mode)

        s_sum = float(p.sum())
        assert s_sum > 0.0
        psd[s] = p * (float(T) / s_sum)
    return psd


def _sample_valid(
    rng: np.random.Generator,
    kind: np.ndarray,
    absent: np.ndarray,
    intervals: list[tuple[int, int]],
    erasure_rate: float,
    interval_drop: bool,
    min_per_kind_block: int = 4,
) -> np.ndarray:
    valid_blk = np.zeros((C, N_BLOCKS), dtype=bool)
    conn = ~absent
    valid_blk[conn, :] = True

    # Optionally drop 1-2 connected sensors across an entire calibration interval
    if interval_drop:
        for k in (0, 1, 2):
            conn_k = np.where(conn & (kind == k))[0]
            c_drop = int(rng.choice(conn_k))
            e_drop = int(rng.integers(0, len(intervals)))
            b0, b1 = intervals[e_drop]
            valid_blk[c_drop, b0:b1] = False

    # Add block erasures (mix of isolated and 2-3 block drops)
    conn_idx = np.where(conn)[0]
    for c in conn_idx:
        b = 0
        while b < N_BLOCKS:
            if rng.random() < erasure_rate:
                run_len = int(rng.integers(1, 4)) if rng.random() < 0.4 else 1
                valid_blk[c, b : min(N_BLOCKS, b + run_len)] = False
                b += run_len
            else:
                b += 1

    # Repair: every connected sensor delivered at least once anywhere
    for c in conn_idx:
        if not np.any(valid_blk[c]):
            valid_blk[c, int(rng.integers(0, N_BLOCKS))] = True

    # Repair: at least min_per_kind_block sensors of each kind deliver each block
    for k in (0, 1, 2):
        conn_k = np.where(conn & (kind == k))[0]
        for b in range(N_BLOCKS):
            present = conn_k[valid_blk[conn_k, b]]
            if len(present) < min_per_kind_block:
                missing = conn_k[~valid_blk[conn_k, b]]
                need = min_per_kind_block - len(present)
                add = rng.choice(missing, size=need, replace=False)
                valid_blk[add, b] = True

    return np.repeat(valid_blk, BLOCK_LEN, axis=1)


def _sample_faults(
    rng: np.random.Generator,
    valid: np.ndarray,
    kind: np.ndarray,
    fault_rate: float,
    fault_std_range: tuple[float, float],
    burst: bool,
) -> tuple[np.ndarray, int, int]:
    valid_blk = valid[:, ::BLOCK_LEN]
    fault_blk = np.zeros((C, N_BLOCKS), dtype=bool)
    n_delivered = int(valid_blk.sum())
    max_faults = (n_delivered - 1) // 2  # strictly fewer than half
    target_faults = min(max_faults, max(1, int(round(fault_rate * n_delivered))))

    delivered_pairs = list(zip(*np.where(valid_blk)))
    rng.shuffle(delivered_pairs)

    if burst:
        # Multi-block bursts (length 2..5) + some isolated faults
        count = 0
        for c, b in delivered_pairs:
            if count >= target_faults:
                break
            if fault_blk[c, b]:
                continue
            run_len = int(rng.integers(2, 6)) if rng.random() < 0.7 else 1
            for bb in range(b, min(N_BLOCKS, b + run_len)):
                if count >= target_faults:
                    break
                if valid_blk[c, bb] and not fault_blk[c, bb]:
                    # Keep at least 3 clean sensors per kind in each block for identifiability
                    clean_same_kind = int(
                        np.sum(valid_blk[:, bb] & (~fault_blk[:, bb]) & (kind == kind[c]))
                    )
                    if clean_same_kind <= 3:
                        continue
                    fault_blk[c, bb] = True
                    count += 1
    else:
        count = 0
        for c, b in delivered_pairs:
            if count >= target_faults:
                break
            clean_same_kind = int(
                np.sum(valid_blk[:, b] & (~fault_blk[:, b]) & (kind == kind[c]))
            )
            if clean_same_kind <= 3:
                continue
            fault_blk[c, b] = True
            count += 1

    # Add extra Gaussian noise with shared per-(sensor, block) std
    extra = np.zeros((C, T), dtype=np.float64)
    n_faults = int(fault_blk.sum())
    assert n_faults < 0.5 * n_delivered
    for c, b in zip(*np.where(fault_blk)):
        f_std = rng.uniform(fault_std_range[0], fault_std_range[1])
        extra[c, b * BLOCK_LEN : (b + 1) * BLOCK_LEN] = rng.normal(0.0, f_std, size=BLOCK_LEN)
    return extra, n_faults, n_delivered


def _synthesize_recording(rng: np.random.Generator, spec: dict, rec_id: str) -> dict:
    kind, absent, pairs, query, gain, L = _build_geometry(
        rng, spec["kind_counts"], spec["absent_counts"], spec["row_scale"]
    )
    n_switches = int(rng.choice(spec["n_switches"]))
    intervals = _sample_intervals(rng, n_switches)

    psd = _sample_psd(rng, spec["psd_mode"])
    coeffs = rng.normal(0.0, np.sqrt(psd))
    coeffs[psd == 0.0] = 0.0
    J = idct(coeffs, type=2, norm="ortho", axis=-1)
    Y = L @ J

    tap = rng.uniform(spec["tap"][0], spec["tap"][1], size=C).astype(np.float64)
    lag = rng.choice(spec["lags"], size=C).astype(np.int64)
    M = np.empty_like(Y)
    t_idx = np.arange(T)
    for c in range(C):
        prev_idx = np.maximum(0, t_idx - int(lag[c]))
        M[c] = (1.0 - tap[c]) * Y[c] + tap[c] * Y[c, prev_idx]

    erasure_rate = float(rng.uniform(spec["erasure_rate"][0], spec["erasure_rate"][1]))
    valid = _sample_valid(
        rng,
        kind,
        absent,
        intervals,
        erasure_rate=erasure_rate,
        interval_drop=bool(spec["interval_drop"]),
        min_per_kind_block=spec.get("min_per_kind_block", 4),
    )

    # Per-interval mismatch g, a averaging 1 over connected leads per kind
    b_g = float(rng.uniform(spec["b_g"][0], spec["b_g"][1]))
    b_a = float(rng.uniform(spec["b_a"][0], spec["b_a"][1]))
    n_int = len(intervals)
    g = np.ones((C, n_int), dtype=np.float64)
    a = np.ones((C, n_int), dtype=np.float64)
    conn = ~absent
    for e in range(n_int):
        for k in (0, 1, 2):
            conn_k = np.where(conn & (kind == k))[0]
            dg = rng.uniform(-b_g, b_g, size=len(conn_k))
            g[conn_k, e] = 1.0 + (dg - dg.mean())
            da = rng.uniform(-b_a, b_a, size=len(conn_k))
            a[conn_k, e] = 1.0 + (da - da.mean())
            assert np.all(g[conn_k, e] > 0.0) and abs(g[conn_k, e].mean() - 1.0) < 1e-12
            assert np.all(a[conn_k, e] > 0.0) and abs(a[conn_k, e].mean() - 1.0) < 1e-12

    # Unknown per-kind common reference r[k, t]
    t_sec = np.arange(T, dtype=np.float64) / FS
    r = np.zeros((3, T), dtype=np.float64)
    for k in (0, 1, 2):
        freq = float(rng.uniform(0.3, 1.8))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(spec["r_amp"][0], spec["r_amp"][1]))
        bb_std = float(rng.uniform(spec["r_bb"][0], spec["r_bb"][1]))
        sinusoid = amp * np.sin(2.0 * np.pi * freq * t_sec + phase)
        walk = np.cumsum(rng.normal(0.0, 0.08 * amp, size=T))
        broadband = rng.normal(0.0, bb_std, size=T)
        r[k] = sinusoid + walk + broadband

    # Background noise + contact faults
    sigma = rng.uniform(spec["sigma"][0], spec["sigma"][1], size=C).astype(np.float64)
    noise = rng.normal(0.0, sigma[:, None], size=(C, T))
    fault_rate = float(rng.uniform(spec["fault_rate"][0], spec["fault_rate"][1]))
    extra_fault, n_faults, n_delivered = _sample_faults(
        rng,
        valid,
        kind,
        fault_rate=fault_rate,
        fault_std_range=spec["fault_std"],
        burst=bool(spec["fault_burst"]),
    )
    noise = noise + extra_fault

    x = np.zeros((C, T), dtype=np.float64)
    for e, (b0, b1) in enumerate(intervals):
        t0, t1 = b0 * BLOCK_LEN, b1 * BLOCK_LEN
        x[:, t0:t1] = g[:, e : e + 1] * M[:, t0:t1] + a[:, e : e + 1] * r[kind, t0:t1] + noise[:, t0:t1]
    x[~valid] = 0.0

    # Playback interval start & byte budget
    if spec.get("fixed_start") is not None:
        start_val = int(spec["fixed_start"])
    elif spec["force_switch_in_window"]:
        # Ensure at least one switch boundary falls strictly inside (start, start+128)
        sw_samples = [b0 * BLOCK_LEN for (b0, _b1) in intervals[1:]]
        sw = int(rng.choice(sw_samples))
        lo_w = max(0, (sw - 112) // 8)
        hi_w = min(48, (sw - 16) // 8)
        start_val = 8 * int(rng.integers(lo_w, max(lo_w + 1, hi_w + 1)))
    else:
        start_val = 8 * int(rng.integers(0, 49))

    if spec.get("fixed_budget") is not None:
        budget_val = int(spec["fixed_budget"])
    else:
        budget_val = int(rng.integers(spec["budget"][0], spec["budget"][1] + 1))

    # Contract invariant self-checks
    H = np.where(~np.any(valid, axis=1))[0]
    assert len(H) == 16
    assert len(np.unique(pairs)) == 8
    for h_i in range(4):
        i0, i1 = int(pairs[h_i, 0]), int(pairs[h_i, 1])
        assert i0 in H and i1 in H and kind[i0] == kind[i1]
        assert np.linalg.norm(L[i0] - L[i1]) > 0.0
    for k in (0, 1, 2):
        for b in range(N_BLOCKS):
            assert int(np.sum(valid[kind == k, b * BLOCK_LEN])) >= 2
    assert 0 <= start_val <= 384 and start_val % 8 == 0
    assert 1024 <= budget_val <= 1536
    assert np.allclose(psd.sum(axis=1), float(T), rtol=1e-12, atol=1e-12)

    p = {
        "x": x.astype(np.float64),
        "valid": valid.astype(bool),
        "kind": kind.astype(np.int64),
        "query": query.astype(np.float64),
        "gain": gain.astype(np.float64),
        "tap": tap.astype(np.float64),
        "lag": lag.astype(np.int64),
        "sigma": sigma.astype(np.float64),
        "psd": psd.astype(np.float64),
        "pairs": pairs.astype(np.int64),
        "start": np.array(start_val, dtype=np.int64),
        "budget": np.array(budget_val, dtype=np.int64),
    }
    truth = {
        "id": rec_id,
        "L": L,
        "J": J,
        "Y": Y,
        "H": H,
        "intervals": intervals,
        "n_faults": n_faults,
        "n_delivered": n_delivered,
    }
    return {"p": p, "truth": truth}


def generate_scored_suite(master_seed: int = 2026123101) -> list[dict]:
    """Generate 8 regimes x 10 independent recordings = 80 scored recordings."""
    ss = np.random.SeedSequence(master_seed)
    regime_seeds = ss.spawn(len(REGIME_SPECS))
    suite = []
    for r_idx, (spec, r_ss) in enumerate(zip(REGIME_SPECS, regime_seeds)):
        rec_seeds = r_ss.spawn(10)
        recordings = []
        for i, rec_ss in enumerate(rec_seeds):
            rng = np.random.default_rng(rec_ss)
            rec = _synthesize_recording(rng, spec, f"r{r_idx}_{i:02d}")
            recordings.append(rec)
        suite.append({"regime": spec["name"], "recordings": recordings})
    return suite


def generate_boundary_suite(master_seed: int = 2026123199) -> list[dict]:
    """Generate 3 boundary recordings checking hard limits and purity only."""
    ss = np.random.SeedSequence(master_seed)
    b_seeds = ss.spawn(3)

    # Boundary 1: min budget (1024), start=0, max b_g/b_a/tap/lag, heavy faults (~44%), large amplitude
    spec_b1 = {
        "kind_counts": (22, 21, 21),
        "absent_counts": (6, 5, 5),
        "row_scale": 1.00,
        "n_switches": (3,),
        "b_g": (0.31, 0.31),
        "b_a": (0.20, 0.20),
        "r_amp": (15.0, 15.0),
        "r_bb": (9.0, 9.0),
        "tap": (0.50, 0.50),
        "lags": (4,),
        "sigma": (0.098, 0.098),
        "erasure_rate": (0.12, 0.12),
        "fault_rate": (0.44, 0.44),
        "fault_std": (2.0, 2.0),
        "fault_burst": True,
        "interval_drop": False,
        "psd_mode": "sparse_boundary",
        "budget": (1024, 1024),
        "fixed_budget": 1024,
        "fixed_start": 0,
        "force_switch_in_window": False,
    }
    rec_b1 = _synthesize_recording(np.random.default_rng(b_seeds[0]), spec_b1, "boundary_0_extreme_min_budget")

    # Boundary 2: max budget (1536), start=384, hits exact min 2 sensors per kind per block
    spec_b2 = {
        "kind_counts": (22, 21, 21),
        "absent_counts": (6, 5, 5),
        "row_scale": 1.00,
        "n_switches": (3,),
        "b_g": (0.28, 0.30),
        "b_a": (0.18, 0.20),
        "r_amp": (12.0, 15.0),
        "r_bb": (7.0, 9.0),
        "tap": (0.25, 0.45),
        "lags": (1, 2, 3, 4),
        "sigma": (0.025, 0.025),
        "erasure_rate": (0.45, 0.45),
        "fault_rate": (0.15, 0.15),
        "fault_std": (1.0, 2.0),
        "fault_burst": False,
        "interval_drop": True,
        "min_per_kind_block": 2,
        "psd_mode": "narrowband",
        "budget": (1536, 1536),
        "fixed_budget": 1536,
        "fixed_start": 384,
        "force_switch_in_window": False,
    }
    rng_b2 = np.random.default_rng(b_seeds[1])
    rec_b2 = _synthesize_recording(rng_b2, spec_b2, "boundary_1_min_connectivity_max_start")
    # Explicitly force one block to have exactly 2 delivered sensors per kind
    p2 = rec_b2["p"]
    v2 = p2["valid"].copy()
    k2 = p2["kind"]
    for k in (0, 1, 2):
        present = np.where((k2 == k) & v2[:, 0])[0]
        if len(present) > 2:
            # Drop extras in block 0 only if they remain delivered elsewhere
            for c in present[2:]:
                if np.any(v2[c, BLOCK_LEN:]):
                    v2[c, :BLOCK_LEN] = False
            # Keep at least 2
            if int(np.sum((k2 == k) & v2[:, 0])) < 2:
                v2[present[:2], :BLOCK_LEN] = True
    p2["valid"] = v2
    p2["x"][~v2] = 0.0

    # Boundary 3: tap=0.0, lag=1, sparse zero-heavy PSD, minimal faults, budget=1024
    spec_b3 = {
        "kind_counts": (22, 21, 21),
        "absent_counts": (6, 5, 5),
        "row_scale": 1.00,
        "n_switches": (2,),
        "b_g": (0.20, 0.20),
        "b_a": (0.08, 0.08),
        "r_amp": (2.5, 2.5),
        "r_bb": (1.5, 1.5),
        "tap": (0.0, 0.0),
        "lags": (1,),
        "sigma": (0.098, 0.098),
        "erasure_rate": (0.05, 0.05),
        "fault_rate": (0.01, 0.02),
        "fault_std": (0.5, 0.5),
        "fault_burst": False,
        "interval_drop": False,
        "psd_mode": "sparse_boundary",
        "budget": (1024, 1024),
        "fixed_budget": 1024,
        "fixed_start": 192,
        "force_switch_in_window": False,
    }
    rec_b3 = _synthesize_recording(np.random.default_rng(b_seeds[2]), spec_b3, "boundary_2_zero_tap_sparse_psd")

    return [rec_b1, rec_b2, rec_b3]


def generate_smoke_case() -> dict:
    """Exact small interface smoke fixture from smoke.py."""
    return {
        "x": np.zeros((12, 32), dtype=np.float64),
        "valid": np.ones((12, 32), dtype=bool),
        "query": np.zeros((12, 34), dtype=np.float64),
        "gain": np.ones(12, dtype=np.float64),
        "kind": (np.arange(12, dtype=np.int64) % 3),
        "sigma": np.ones(12, dtype=np.float64),
        "tap": np.zeros(12, dtype=np.float64),
        "lag": np.ones(12, dtype=np.int64),
        "psd": np.ones((16, 32), dtype=np.float64),
        "budget": np.array(64, dtype=np.int64),
        "pairs": np.array([[0, 3], [1, 4], [2, 5], [6, 9]], dtype=np.int64),
        "start": np.array(0, dtype=np.int64),
    }
