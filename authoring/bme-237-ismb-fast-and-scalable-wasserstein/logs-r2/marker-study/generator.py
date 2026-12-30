"""Round 2 synthetic acquisition phantom generator for BME-237."""
import numpy as np
import torch
from scipy.special import erf

from panel.geometry import Geometry
from panel.layers import cayley

SQRT2 = np.sqrt(2.0)

SEED = 734593
REGIMES = ["Capture shift", "Optical jump", "Crowded wells", "Sparse reference"]
METRICS = ["Miss", "Mean", "Local", "Dose", "Flux", "Excess"]
CEILINGS = {
    "Capture shift": [
        0.015047,
        0.012401,
        0.004338,
        0.009143,
        0.021711,
        0.016201
    ],
    "Optical jump": [
        0.01454,
        0.012225,
        0.004057,
        0.008787,
        0.02097,
        0.01508
    ],
    "Crowded wells": [
        0.017131,
        0.013655,
        0.004683,
        0.010794,
        0.024161,
        0.018612
    ],
    "Sparse reference": [
        0.017665,
        0.016696,
        0.004747,
        0.010316,
        0.026736,
        0.019516
    ]
}
POOL_CEILINGS = [0.015911, 0.013542, 0.00438, 0.009605, 0.023089, 0.017138]

def norm_cdf(z):
    return 0.5 * (1.0 + erf(z / SQRT2))


def compute_P_all(s_field, q, rx_b, rv, sigma, edge, mix, weights):
    """Exact marginal bin probabilities P_t(S) for all G gates simultaneously.

    s_field: (G, 9, N)
    q, rx_b, rv: (G, N)
    sigma: (G, 2)
    edge: (G, 2, 23)
    mix: (3, 5)
    Returns: (G, 3, 2, 24)
    """
    s_even = s_field[:, 0::2, :]  # (G, 5, N)
    mu0 = q[:, None, :] + s_even
    mu1 = rx_b[:, None, :] + rv[:, None, :] * s_even

    z0 = (edge[:, 0, None, None, :] - mu0[..., None]) / sigma[:, 0, None, None, None]
    z1 = (edge[:, 1, None, None, :] - mu1[..., None]) / sigma[:, 1, None, None, None]

    c0 = (norm_cdf(z0)*weights[:,None,:,None]).sum(axis=2)  # (G, 5, 23)
    c1 = (norm_cdf(z1)*weights[:,None,:,None]).sum(axis=2)  # (G, 5, 23)

    G = s_field.shape[0]
    p0 = np.empty((G, 5, 24), dtype=np.float64)
    p0[:, :, 0] = c0[:, :, 0]
    p0[:, :, 1:23] = c0[:, :, 1:] - c0[:, :, :-1]
    p0[:, :, 23] = 1.0 - c0[:, :, -1]

    p1 = np.empty((G, 5, 24), dtype=np.float64)
    p1[:, :, 0] = c1[:, :, 0]
    p1[:, :, 1:23] = c1[:, :, 1:] - c1[:, :, :-1]
    p1[:, :, 23] = 1.0 - c1[:, :, -1]

    p0 = np.clip(p0, 0.0, 1.0)
    p1 = np.clip(p1, 0.0, 1.0)

    out = np.empty((G, 3, 2, 24), dtype=np.float64)
    out[:, :, 0, :] = np.einsum("wd,gdb->gwb", mix, p0)
    out[:, :, 1, :] = np.einsum("wd,gdb->gwb", mix, p1)
    return out


def forward_kinetics(k, C, h, tau, dose, pulses, retains, dts, fracs):
    """Exact biophysical ODE + irreversible substrate conversion kinetics.

    k, C, h, tau: (..., N), dose: (9,)
    Returns s_read, s_end of shape (T, ..., 9, N)
    """
    T = len(pulses)
    D = np.zeros_like(dose)
    a0 = np.zeros(k.shape[:-1] + (len(dose), k.shape[-1]), dtype=np.float64)
    I0 = np.zeros_like(a0)
    k_ = k[..., None, :]
    C_ = C[..., None, :]
    h_ = h[..., None, :]
    tau_ = tau[..., None, :]

    s_read = []
    s_end = []
    for t in range(T):
        D = retains[t] * D + pulses[t] * dose
        F = 1.0 / (1.0 + (C_ / D[:, None]) ** h_)

        u_r = fracs[t] * dts[t]
        ex_r = np.exp(-u_r / tau_)
        Ir = I0 + u_r * F + (a0 - F) * tau_ * (1.0 - ex_r)
        s_read.append(3.0 * (1.0 - np.exp(-k_ * Ir)))

        u_e = dts[t]
        ex_e = np.exp(-u_e / tau_)
        a_end = F + (a0 - F) * ex_e
        I_end = I0 + u_e * F + (a0 - F) * tau_ * (1.0 - ex_e)
        s_end.append(3.0 * (1.0 - np.exp(-k_ * I_end)))
        a0, I0 = a_end, I_end

    return np.stack(s_read, axis=0), np.stack(s_end, axis=0)


def _sample_lbnn(rng):
    """Draw a generic full-rank LBNN with non-degenerate pair sums."""
    for _ in range(32):
        W0 = rng.normal(0.0, 1.0, (48, 48))
        b0 = rng.normal(0.0, 0.2, (48,))
        a0_p = np.array(float(rng.uniform(0.8, 1.45)), dtype=np.float64)
        W1 = rng.normal(0.0, 1.0, (1, 48))
        b1 = rng.normal(0.0, 0.2, (1,))
        a1_p = np.array(float(rng.uniform(0.8, 1.45)), dtype=np.float64)
        with torch.no_grad():
            tW0 = torch.tensor(W0, dtype=torch.float64)
            Q0 = cayley(float(a0_p) * tW0 / tW0.norm()).numpy()
            tW1 = torch.tensor(W1, dtype=torch.float64)
            Q1 = cayley(float(a1_p) * tW1 / tW1.norm()).numpy()
        pair_sum = Q1[0, 0::2] + Q1[0, 1::2]
        if float(np.dot(pair_sum, pair_sum)) > 0.25:
            return W0, b0, a0_p, W1, b1, a1_p, Q0, Q1
    raise RuntimeError("Failed to sample non-degenerate LBNN")


def generate_plate(seed, regime, G=112, N=40):
    """Generate one complete 5-interval hidden plate strictly obeying CONTRACT.md."""
    rng = np.random.default_rng(seed)
    dose = np.exp(np.linspace(-2.0, 2.0, 9))

    W0, b0, a0_p, W1, b1, a1_p, Q0, Q1 = _sample_lbnn(rng)
    q1 = Q1[0]
    min_gap = 3.0 * np.maximum(0.0, q1[0::2] - q1[1::2]) + 0.16
    pair_sum = q1[0::2] + q1[1::2]
    pair_sum_sq = float(np.dot(pair_sum, pair_sum))

    # Construct untreated cells x in z-space so:
    # - control scores span ~3 units per gate
    # - cells occupy diverse GroupSort(24) activation regions
    # - no cell crosses an activation boundary on s in [0, 3]
    # - x + s*v >= 0.25 on s in [0, 3]
    z = np.zeros((G, N, 48), dtype=np.float64)
    for g in range(G):
        base_sgn = rng.choice([-1.0, 1.0], size=24)
        base_avg = rng.normal(0.0, 0.5, size=24)
        span = rng.uniform(2.75, 3.25)
        q_target = np.linspace(-0.5 * span, 0.5 * span, N) + rng.normal(0.0, 0.015, N)
        q_target = np.sort(q_target)
        q_target = np.maximum.accumulate(q_target + np.arange(N) * 1e-4)

        flip_prob = rng.uniform(0.32, 0.48)
        flips = rng.choice([1.0, -1.0], size=(N, 24), p=[1.0 - flip_prob, flip_prob])
        sgn = base_sgn[None, :] * flips
        gap = min_gap[None, :] + rng.uniform(0.12, 0.85, size=(N, 24))
        diff = sgn * gap
        avg = base_avg[None, :] + rng.normal(0.0, 0.48, size=(N, 24))

        cur_phi = np.sum(
            q1[0::2] * (avg + 0.5 * gap) + q1[1::2] * (avg - 0.5 * gap), axis=1
        ) + b1[0]
        delta_phi = -(q_target - (-cur_phi))
        avg = avg + (delta_phi[:, None] / pair_sum_sq) * pair_sum[None, :]
        z[g, :, 0::2] = avg + 0.5 * diff
        z[g, :, 1::2] = avg - 0.5 * diff

    x = (z - b0[None, None, :]) @ Q0
    shift = np.maximum(0.0, 3.25 - x.min(axis=(0, 1)))
    x = x + shift[None, None, :]
    b0 = b0 - Q0 @ shift

    # Shuffle cells within each gate once per plate
    for g in range(G):
        x[g] = x[g, rng.permutation(N)]

    geom_data = {
        "x": x,
        "layers.0.weight": W0,
        "layers.0.bias": b0,
        "layers.0.alpha": a0_p,
        "layers.1.weight": W1,
        "layers.1.bias": b1,
        "layers.1.alpha": a1_p,
    }
    geom = Geometry(geom_data)
    q, v = geom.score, geom.direction

    # Verify geometry invariants on [0, 3]
    y3 = x + 3.0 * v
    if y3.min() < 0.0:
        raise RuntimeError(f"Generated negative marker at s=3: {y3.min()}")
    with torch.no_grad():
        q3 = -geom.phi(torch.tensor(y3.reshape(-1, 48), dtype=torch.float64)).numpy().reshape(G, N)
    if np.max(np.abs(q3 - (q + 3.0))) > 1e-10:
        raise RuntimeError("Generated plate crossed GroupSort boundary on [0, 3]")

    # Reporter (unit norm) and intercept per gate
    reporter = np.zeros((G, 48), dtype=np.float64)
    bias = np.zeros(G, dtype=np.float64)
    for g in range(G):
        vm = v[g].mean(axis=0)
        vm = vm / np.linalg.norm(vm)
        u = rng.normal(0.0, 1.0, 48)
        u = u - np.dot(u, vm) * vm
        u = u / np.linalg.norm(u)
        c_v = rng.uniform(0.50, 0.80) * rng.choice([-1.0, 1.0])
        r = c_v * vm + np.sqrt(1.0 - c_v ** 2) * u
        reporter[g] = r / np.linalg.norm(r)
        rx = x[g] @ reporter[g]
        bias[g] = -float(rx.mean())

    # Protocol: loading pulse, near washout, stronger rechallenge, reduced exposure, final pulse
    pulses = np.array([1.05, 0.04, 1.65, 0.26, 1.35], dtype=np.float64) * rng.uniform(0.95, 1.05, 5)
    retains = np.array([0.00, 0.12, 0.18, 0.26, 0.20], dtype=np.float64) * rng.uniform(0.95, 1.05, 5)
    retains[0] = 0.0
    dts = np.array([1.00, 0.95, 1.00, 0.95, 1.05], dtype=np.float64) * rng.uniform(0.95, 1.05, 5)
    fracs = np.array([1.00, 0.95, 0.78, 0.82, 0.74], dtype=np.float64)

    sigma_lo, sigma_hi = 0.15, 0.20
    depth_lo, depth_hi = 18500, 23000
    carry_base = np.array([0.0, 0.14, 0.16, 0.14, 0.16], dtype=np.float64)
    mix_blend = 0.0
    k_mu, C_mu, h_mu, tau_mu = np.log(0.50), np.log(1.00), np.log(1.50), np.log(0.55)

    if regime == "Crowded wells":
        mix_blend = 0.33
        carry_base *= 1.95
    elif regime == "Sparse reference":
        sigma_lo, sigma_hi = 0.21, 0.26
    elif regime not in REGIMES:
        raise ValueError(regime)

    sigma = rng.uniform(sigma_lo, sigma_hi, (G, 2))

    # Smooth rank profiles in cosine basis cos(m * pi * r), m = 0..6 (up to 3 cycles/unit rank)
    r_grid = (np.arange(N) + 0.5) / N
    basis = np.stack([np.cos(m * np.pi * r_grid) for m in range(7)], axis=0)
    mode_scale = np.array([0.0, 0.20, 0.105, 0.055, 0.028, 0.014, 0.007], dtype=np.float64)

    k_all = np.zeros((G, N), dtype=np.float64)
    C_all = np.zeros((G, N), dtype=np.float64)
    h_all = np.zeros((G, N), dtype=np.float64)
    tau_all = np.zeros((G, N), dtype=np.float64)

    for g in range(G):
        order = np.lexsort((np.arange(N), q[g]))
        q_ord = q[g, order]
        for attempt in range(60):
            scale = 1.0 if attempt < 20 else 0.72 ** (attempt - 19)
            lk = k_mu + rng.normal(0.0, 0.16) + (rng.normal(0.0, mode_scale) * scale) @ basis
            lC = C_mu + rng.normal(0.0, 0.18) + (rng.normal(0.0, mode_scale * 1.1) * scale) @ basis
            lh = h_mu + rng.normal(0.0, 0.12) + (rng.normal(0.0, mode_scale * 0.7) * scale) @ basis
            lt = tau_mu + rng.normal(0.0, 0.14) + (rng.normal(0.0, mode_scale * 0.8) * scale) @ basis
            sr, se = forward_kinetics(
                np.exp(lk), np.exp(lC), np.exp(lh), np.exp(lt),
                dose, pulses, retains, dts, fracs,
            )
            if (
                np.all(np.diff(q_ord[None, None, :] + sr, axis=-1) >= 1e-6)
                and np.all(np.diff(q_ord[None, None, :] + se, axis=-1) >= 1e-6)
            ):
                k_all[g, order] = np.exp(lk)
                C_all[g, order] = np.exp(lC)
                h_all[g, order] = np.exp(lh)
                tau_all[g, order] = np.exp(lt)
                break
        else:
            raise RuntimeError(f"Failed to generate monotone kinetic profile for gate {g}")

    s_read, s_end = forward_kinetics(k_all, C_all, h_all, tau_all, dose, pulses, retains, dts, fracs)

    rx_b = np.einsum("gnd,gd->gn", x, reporter) + bias[:, None]
    rv = np.einsum("gnd,gd->gn", v, reporter)

    # 23 strictly increasing bin edges per gate and detector (~0.25 spacing)
    edge = np.zeros((G, 2, 23), dtype=np.float64)
    for g in range(G):
        lo0 = float(q[g].min()) - 0.1
        hi0 = float((q[g] + 3.0).max()) + 0.1
        sp0 = max(0.24, (hi0 - lo0) / 22.0)
        edge[g, 0] = 0.5 * (lo0 + hi0) + (np.arange(23) - 11.0) * sp0

        vals1 = np.concatenate([rx_b[g], rx_b[g] + rv[g] * 3.0])
        lo1 = float(vals1.min()) - 0.1
        hi1 = float(vals1.max()) + 0.1
        sp1 = max(0.23, (hi1 - lo1) / 22.0)
        edge[g, 1] = 0.5 * (lo1 + hi1) + (np.arange(23) - 11.0) * sp1

    base_mix = np.array(
        [
            [0.52, 0.28, 0.12, 0.06, 0.02],
            [0.08, 0.24, 0.36, 0.24, 0.08],
            [0.02, 0.06, 0.12, 0.28, 0.52],
        ],
        dtype=np.float64,
    )
    unif_mix = np.full((3, 5), 0.2, dtype=np.float64)
    partner = np.array([g + 1 if g % 2 == 0 else g - 1 for g in range(G)], dtype=np.int64)

    # A new fluidics state can displace both channels and change capture.
    # It persists between resets. Each lane has its own switching times.
    ranks = q.argsort(1).argsort(1)
    spatial = np.cos(np.pi*(ranks[...,None]+.5)/N*np.arange(1,4))
    scale = np.array([.085,.075,.34,.22,.13])
    if regime == 'Capture shift':
        scale[2:] *= 1.65
    if regime == 'Optical jump':
        scale[:2] *= 1.85
    state = rng.normal(size=(G,5))
    packets = []
    H_prev = np.zeros((G, 3, 2, 24), dtype=np.float64)
    for t in range(5):
        mix = (1.0 - mix_blend) * base_mix + mix_blend * unif_mix
        mix = np.clip(mix + rng.uniform(-0.02, 0.02, mix.shape), 0.01, None)
        mix = mix / mix.sum(axis=1, keepdims=True)
        carry = float(carry_base[t] * rng.uniform(0.92, 1.08)) if t > 0 else 0.0
        bleed = rng.uniform(0.04, 0.28, size=G)

        reset = rng.random((G,1)) < (.82 if regime == 'Optical jump' else .46)
        rho = np.where(reset,0.,.92)
        state = rho*state + np.sqrt(1-rho**2)*rng.normal(size=state.shape)
        drift = state*scale
        log_weight = (spatial @ drift[:,2:,None])[...,0]
        weights = np.exp(log_weight)
        weights /= weights.sum(1,keepdims=True)
        displaced = edge - drift[:,:2,None]
        H_t = compute_P_all(s_read[t], q, rx_b, rv, sigma, displaced, mix, weights)
        # Blank aliquot measured in a dedicated, clean lane.
        cuts = (displaced[:,:,:,None]-np.stack([q,rx_b],1)[:,:,None,:])/sigma[:,:,None,None]
        cdf = (norm_cdf(cuts)*weights[:,None,None,:]).sum(-1)
        blank = np.diff(cdf,axis=-1,prepend=0.,append=1.).clip(0)
        blank /= blank.sum(-1,keepdims=True)
        depth = 135 if regime == "Sparse reference" else 460
        reference = np.array([[rng.multinomial(rng.integers(depth,2*depth), prob) for prob in row]
                              for row in blank])
        L_t = (1.0 - carry) * H_t + carry * H_prev
        Q_t = (1.0 - bleed[:, None, None, None]) * L_t + bleed[:, None, None, None] * L_t[partner]
        Q_t = np.clip(Q_t, 0.0, 1.0)
        Q_t = Q_t / Q_t.sum(axis=-1, keepdims=True)

        M = rng.integers(depth_lo, depth_hi, size=(G, 3, 2))
        counts = np.empty((G, 3, 2, 24), dtype=np.int64)
        for g in range(G):
            for w in range(3):
                for p in range(2):
                    counts[g, w, p] = rng.multinomial(int(M[g, w, p]), Q_t[g, w, p])
        H_prev = H_t

        pkt = dict(geom_data)
        pkt.update(
            dose=dose,
            reporter=reporter,
            bias=bias,
            sigma=sigma,
            edge=edge,
            epoch=np.array(t, dtype=np.int64),
            pulse=np.array(pulses[t], dtype=np.float64),
            retain=np.array(retains[t], dtype=np.float64),
            dt=np.array(dts[t], dtype=np.float64),
            fraction=np.array(fracs[t], dtype=np.float64),
            mix=mix,
            carry=np.array(carry, dtype=np.float64),
            bleed=bleed,
            counts=counts,
            reference=reference,
        )
        packets.append(pkt)

    return {
        "regime": regime,
        "packets": packets,
        "s_end": s_end,
        "geom": geom,
        "rx_b": rx_b,
        "rv": rv,
    }


def build_plate_schedule():
    rng = np.random.default_rng(SEED)
    entries = [(i,regime,int(rng.integers(2**52))) for i,regime in enumerate(REGIMES*5)]
    rng.shuffle(entries)
    return entries
