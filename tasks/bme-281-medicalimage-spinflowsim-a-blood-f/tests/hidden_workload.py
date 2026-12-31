"""Independent hidden workload generator for gated microvascular diffusion MRI.

Constructs 15 structurally distinct 3D hepatic capillary networks, an 84-encoding
gradient bank (60 observed PGSE + 24 unobserved vascular contrasts), and 12
adversarial clinical/physical acquisition regimes (3 acquisitions each = 36 total).
"""

import numpy as np


PREFIX_MARKER = b"    # BEGIN EXTENSION"
EXPECTED_PREFIX_SHA256 = (
    "640142981675e209a1e3bd9da200e8b8bcd4b5dfb415ac638feb500a86e087fd"
)

CEILINGS_POOLED = {
    "f": 0.000825,
    "d": 0.00481,
    "U": 0.157,
    "dC": 0.395,
    "R": 0.00385,
    "gain": 0.000603,
}

CEILINGS_PEAK = {
    "f": 0.00105,
    "d": 0.00629,
    "U": 0.231,
    "dC": 0.536,
    "R": 0.00553,
    "gain": 0.00079,
}

N_NETWORKS = 15
K_KNOTS = 12
A_TOTAL = 84
A_OBS = 60
L_SAMPLES = 201
S_SPINS = 384
DT_SEC = 0.0005
V_VOXELS = 512
T_PHASES = 8
M_SHOTS = 78
ACQS_PER_REGIME = 3


def _make_rotation(rng):
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def build_network_geometry(arch_id, rng, pipenet_cls, u_scale=2.05):
    """Build one of 15 distinct 3D capillary network graphs in mm."""
    edges = []

    if arch_id == 0:
        coords = [[0.0, 0.0, 0.0]]
        layers = [
            (0.040, [-0.025, 0.025], [0.0, 0.0]),
            (0.085, [-0.040, 0.0, 0.040], [0.012, -0.012, 0.012]),
            (0.130, [-0.025, 0.025], [-0.008, 0.008]),
        ]
        idx_layers = [[0]]
        for lx, ys, zs in layers:
            cur = []
            for y, z in zip(ys, zs):
                cur.append(len(coords))
                coords.append([lx, y, z])
            idx_layers.append(cur)
        out = len(coords)
        coords.append([0.175, 0.0, 0.0])
        edges += [(0, 1, 0.0048), (0, 2, 0.0048)]
        edges += [(1, 3, 0.0042), (1, 4, 0.0045), (2, 4, 0.0045), (2, 5, 0.0042)]
        edges += [(3, 4, 0.0036), (4, 5, 0.0036)]
        edges += [(3, 6, 0.0043), (4, 6, 0.0044), (4, 7, 0.0044), (5, 7, 0.0043)]
        edges += [(6, out, 0.0049), (7, out, 0.0049)]
        u_max = 8.5

    elif arch_id == 1:
        coords = [[0.0, 0.0, 0.0]]
        ys = [-0.032, 0.0, 0.032]
        zs = [0.010, -0.014, 0.008]
        grid = []
        for s in range(4):
            row = []
            for c in range(3):
                row.append(len(coords))
                coords.append([0.055 * (s + 1), ys[c], zs[c]])
            grid.append(row)
        out = len(coords)
        coords.append([0.055 * 5, 0.0, 0.0])
        for c in range(3):
            edges.append((0, grid[0][c], 0.0046 + 0.0004 * c))
            edges.append((grid[-1][c], out, 0.0046 + 0.0004 * c))
        for s in range(3):
            for c in range(3):
                edges.append((grid[s][c], grid[s + 1][c], 0.0044 + 0.0005 * c))
            if s % 2 == 0:
                edges.append((grid[s][0], grid[s + 1][1], 0.0030))
            else:
                edges.append((grid[s][2], grid[s + 1][1], 0.0030))
        u_max = 9.5

    elif arch_id == 2:
        coords = [[0.0, 0.0, 0.0]]
        grid = []
        for s in range(6):
            row = []
            sgn = 1.0 if (s % 2 == 0) else -1.0
            for dy, dz in [(-0.022, 0.018), (0.022, -0.018)]:
                row.append(len(coords))
                coords.append([0.026 * (s + 1), dy + 0.018 * sgn, dz - 0.015 * sgn])
            grid.append(row)
        out = len(coords)
        coords.append([0.026 * 7, 0.0, 0.0])
        edges += [(0, grid[0][0], 0.0038), (0, grid[0][1], 0.0041)]
        for s in range(5):
            edges += [
                (grid[s][0], grid[s + 1][0], 0.0036),
                (grid[s][1], grid[s + 1][1], 0.0040),
                (grid[s][0], grid[s + 1][1], 0.0033),
            ]
            if s % 2 == 1:
                edges.append((grid[s][1], grid[s + 1][0], 0.0034))
        edges += [(grid[-1][0], out, 0.0039), (grid[-1][1], out, 0.0041)]
        u_max = 7.5

    elif arch_id == 3:
        coords = [[0.0, 0.0, 0.0]]
        s1 = len(coords); coords.append([0.065, 0.035, 0.010])
        s2 = len(coords); coords.append([0.130, 0.030, -0.008])
        fine = []
        for l in range(3):
            row = []
            for k in range(3):
                row.append(len(coords))
                coords.append([0.045 * (l + 1), -0.015 - 0.022 * k, (k - 1) * 0.022])
            fine.append(row)
        out = len(coords); coords.append([0.190, 0.0, 0.0])
        edges += [(0, s1, 0.0072), (s1, s2, 0.0074), (s2, out, 0.0072)]
        for k in range(3):
            edges.append((0, fine[0][k], 0.0034))
            edges.append((fine[-1][k], out, 0.0034))
        for l in range(2):
            for k in range(3):
                edges.append((fine[l][k], fine[l + 1][k], 0.0032))
                if k < 2:
                    edges.append((fine[l][k], fine[l + 1][k + 1], 0.0030))
        edges += [(s1, fine[1][0], 0.0031), (fine[1][0], s2, 0.0031)]
        u_max = 10.0

    elif arch_id == 4:
        coords = [[0.0, 0.0, 0.0]]
        ring1, ring2, ring3 = [], [], []
        for ang in np.linspace(0, 2 * np.pi, 4, endpoint=False):
            ring1.append(len(coords))
            coords.append([0.042, 0.036 * np.cos(ang), 0.036 * np.sin(ang)])
        for ang in np.linspace(np.pi / 4, 2 * np.pi + np.pi / 4, 4, endpoint=False):
            ring2.append(len(coords))
            coords.append([0.092, 0.042 * np.cos(ang), 0.042 * np.sin(ang)])
        for ang in np.linspace(0, 2 * np.pi, 4, endpoint=False):
            ring3.append(len(coords))
            coords.append([0.142, 0.032 * np.cos(ang), 0.032 * np.sin(ang)])
        out = len(coords); coords.append([0.184, 0.0, 0.0])
        for i in range(4):
            edges += [
                (0, ring1[i], 0.0045),
                (ring1[i], ring2[i], 0.0040),
                (ring1[i], ring2[(i - 1) % 4], 0.0038),
                (ring2[i], ring3[i], 0.0041),
                (ring2[i], ring3[(i + 1) % 4], 0.0037),
                (ring3[i], out, 0.0045),
            ]
        u_max = 8.0

    elif arch_id == 5:
        coords = [[0.0, 0.0, 0.0]]
        layers = []
        for l in range(6):
            row = []
            for k in range(3):
                row.append(len(coords))
                ang = l * 1.1 + k * 2.1
                coords.append([0.024 * (l + 1), 0.024 * np.cos(ang), 0.024 * np.sin(ang)])
            layers.append(row)
        out = len(coords); coords.append([0.024 * 7, 0.0, 0.0])
        for k in range(3):
            edges.append((0, layers[0][k], 0.0042))
            edges.append((layers[-1][k], out, 0.0042))
        for l in range(5):
            for k in range(3):
                edges.append((layers[l][k], layers[l + 1][k], 0.0038))
                edges.append((layers[l][k], layers[l + 1][(k + 1) % 3], 0.0035))
        u_max = 7.8

    elif arch_id == 6:
        coords = [[0.0, 0.0, 0.0]]
        n1 = len(coords); coords.append([0.085, 0.030, 0.025])
        n2 = len(coords); coords.append([0.085, -0.032, -0.022])
        n3 = len(coords); coords.append([0.175, 0.025, -0.028])
        n4 = len(coords); coords.append([0.175, -0.028, 0.026])
        out = len(coords); coords.append([0.265, 0.0, 0.0])
        edges += [
            (0, n1, 0.0058), (0, n2, 0.0054),
            (n1, n3, 0.0055), (n2, n4, 0.0052),
            (n1, n4, 0.0046), (n2, n3, 0.0048),
            (n3, out, 0.0057), (n4, out, 0.0053),
        ]
        u_max = 9.0

    elif arch_id == 7:
        coords = [[0.0, 0.0, 0.0]]
        h1, h2 = [], []
        for s in range(6):
            th = s * (np.pi / 2.2)
            r_h = 0.034
            h1.append(len(coords)); coords.append([0.032 * (s + 1), r_h * np.cos(th), r_h * np.sin(th)])
            h2.append(len(coords)); coords.append([0.032 * (s + 1), -r_h * np.cos(th), -r_h * np.sin(th)])
        out = len(coords); coords.append([0.032 * 7, 0.0, 0.0])
        edges += [(0, h1[0], 0.0046), (0, h2[0], 0.0044)]
        for s in range(5):
            edges += [(h1[s], h1[s + 1], 0.0045), (h2[s], h2[s + 1], 0.0042)]
            if s % 2 == 1:
                edges.append((h1[s], h2[s + 1], 0.0033))
        edges += [(h1[-1], out, 0.0046), (h2[-1], out, 0.0044)]
        u_max = 8.4

    elif arch_id == 8:
        coords = [[0.0, 0.0, 0.0]]
        a1 = len(coords); coords.append([0.040, 0.028, 0.012])
        a2 = len(coords); coords.append([0.048, -0.024, -0.015])
        b1 = len(coords); coords.append([0.090, 0.048, 0.026])
        b2 = len(coords); coords.append([0.095, 0.012, -0.018])
        b3 = len(coords); coords.append([0.092, -0.014, 0.020])
        b4 = len(coords); coords.append([0.098, -0.046, -0.024])
        c1 = len(coords); coords.append([0.145, 0.026, -0.010])
        c2 = len(coords); coords.append([0.148, -0.022, 0.014])
        out = len(coords); coords.append([0.195, 0.0, 0.0])
        edges += [
            (0, a1, 0.0056), (0, a2, 0.0050),
            (a1, b1, 0.0041), (a1, b2, 0.0039),
            (a2, b3, 0.0038), (a2, b4, 0.0035),
            (b2, b3, 0.0032),
            (b1, c1, 0.0042), (b2, c1, 0.0038),
            (b3, c2, 0.0039), (b4, c2, 0.0036),
            (b2, c2, 0.0033), (b3, c1, 0.0033),
            (c1, out, 0.0055), (c2, out, 0.0051),
        ]
        u_max = 8.8

    elif arch_id == 9:
        coords = [[0.0, 0.0, 0.0]]
        fan1, fan2, fan3 = [], [], []
        for y in [-0.045, -0.015, 0.015, 0.045]:
            fan1.append(len(coords)); coords.append([0.048, y, 0.003 * np.sign(y)])
        for y in [-0.055, -0.020, 0.020, 0.055]:
            fan2.append(len(coords)); coords.append([0.105, y, -0.003 * np.sign(y)])
        for y in [-0.032, 0.0, 0.032]:
            fan3.append(len(coords)); coords.append([0.160, y, 0.002])
        out = len(coords); coords.append([0.210, 0.0, 0.0])
        for i in range(4):
            edges.append((0, fan1[i], 0.0043 + 0.0003 * (i % 2)))
            edges.append((fan1[i], fan2[i], 0.0040 + 0.0004 * (i == 1)))
        edges += [(fan1[0], fan2[1], 0.0034), (fan1[3], fan2[2], 0.0034)]
        edges += [
            (fan2[0], fan3[0], 0.0041), (fan2[1], fan3[0], 0.0039),
            (fan2[1], fan3[1], 0.0042), (fan2[2], fan3[1], 0.0042),
            (fan2[2], fan3[2], 0.0039), (fan2[3], fan3[2], 0.0041),
        ]
        for j in range(3):
            edges.append((fan3[j], out, 0.0047))
        u_max = 8.2

    elif arch_id == 10:
        coords = [[0.0, 0.0, 0.0]]
        l1, l2 = [], []
        for y, z in [(-0.026, 0.014), (0.0, -0.022), (0.026, 0.014)]:
            l1.append(len(coords)); coords.append([0.045, y, z])
        mid = len(coords); coords.append([0.095, 0.0, 0.0])
        for y, z in [(-0.028, -0.014), (0.0, 0.024), (0.028, -0.014)]:
            l2.append(len(coords)); coords.append([0.145, y, z])
        out = len(coords); coords.append([0.195, 0.0, 0.0])
        for k in range(3):
            edges += [
                (0, l1[k], 0.0052),
                (l1[k], mid, 0.0031 + 0.0003 * k),
                (mid, l2[k], 0.0031 + 0.0003 * k),
                (l2[k], out, 0.0052),
                (l1[k], l2[k], 0.0038),
            ]
        u_max = 9.2

    elif arch_id == 11:
        coords = [[0.0, 0.0, 0.0]]
        a1 = len(coords); coords.append([0.035, 0.040, 0.012])
        a2 = len(coords); coords.append([0.038, -0.035, -0.014])
        b1 = len(coords); coords.append([0.015, 0.075, 0.032])
        b2 = len(coords); coords.append([0.020, -0.072, -0.028])
        c1 = len(coords); coords.append([0.075, 0.055, -0.018])
        c2 = len(coords); coords.append([0.078, -0.052, 0.020])
        d1 = len(coords); coords.append([0.115, 0.020, 0.015])
        d2 = len(coords); coords.append([0.118, -0.022, -0.012])
        out = len(coords); coords.append([0.155, 0.0, 0.0])
        edges += [
            (0, a1, 0.0046), (0, a2, 0.0044),
            (a1, b1, 0.0042), (a2, b2, 0.0041),
            (a1, c1, 0.0035), (a2, c2, 0.0036),
            (b1, c1, 0.0043), (b2, c2, 0.0042),
            (c1, d1, 0.0044), (c2, d2, 0.0043),
            (c1, d2, 0.0033), (c2, d1, 0.0033),
            (d1, out, 0.0048), (d2, out, 0.0047),
        ]
        u_max = 7.6

    elif arch_id == 12:
        coords = [[0.0, 0.0, 0.0]]
        rings = []
        rads = [0.0032, 0.0038, 0.0045, 0.0052, 0.0060]
        for s in range(3):
            row = []
            for k in range(5):
                ang = 2.0 * np.pi * k / 5.0 + 0.25 * s
                row.append(len(coords))
                coords.append([0.052 * (s + 1), 0.035 * np.cos(ang), 0.035 * np.sin(ang)])
            rings.append(row)
        out = len(coords); coords.append([0.208, 0.0, 0.0])
        for k in range(5):
            edges += [
                (0, rings[0][k], rads[k]),
                (rings[0][k], rings[1][k], rads[k]),
                (rings[1][k], rings[2][k], rads[k]),
                (rings[2][k], out, rads[k]),
                (rings[0][k], rings[1][(k + 1) % 5], 0.0030),
            ]
        u_max = 9.8

    elif arch_id == 13:
        coords = [[0.0, 0.0, 0.0]]
        layers = []
        for l in range(5):
            row = []
            for k in range(3):
                row.append(len(coords))
                coords.append([
                    0.022 * (l + 1) + float(rng.uniform(-0.003, 0.003)),
                    0.024 * np.cos(1.7 * l + 2.1 * k),
                    0.024 * np.sin(1.7 * l + 2.1 * k),
                ])
            layers.append(row)
        out = len(coords); coords.append([0.135, 0.0, 0.0])
        for k in range(3):
            edges.append((0, layers[0][k], 0.0037 + 0.0003 * k))
            edges.append((layers[-1][k], out, 0.0039 + 0.0002 * k))
        for l in range(4):
            for k in range(3):
                edges.append((layers[l][k], layers[l + 1][k], 0.0034 + 0.0004 * ((l + k) % 2)))
                edges.append((layers[l][k], layers[l + 1][(k + 2) % 3], 0.0032))
        u_max = 7.2

    else:
        coords = [[0.0, 0.0, 0.0]]
        ladd = []
        for s in range(4):
            row = []
            row.append(len(coords)); coords.append([0.048 * (s + 1), 0.022, 0.024])
            row.append(len(coords)); coords.append([0.048 * (s + 1), -0.022, -0.024])
            ladd.append(row)
        out = len(coords); coords.append([0.240, 0.0, 0.0])
        edges += [(0, ladd[0][0], 0.0052), (0, ladd[0][1], 0.0044)]
        for s in range(3):
            edges += [
                (ladd[s][0], ladd[s + 1][0], 0.0050),
                (ladd[s][1], ladd[s + 1][1], 0.0042),
                (ladd[s][0], ladd[s + 1][1], 0.0038),
            ]
            if s == 1:
                edges.append((ladd[s][1], ladd[s + 1][0], 0.0036))
        edges += [(ladd[-1][0], out, 0.0051), (ladd[-1][1], out, 0.0045)]
        u_max = 8.6

    nodes = _make_rotation(rng) @ np.array(coords, dtype=float).T
    n_nodes = nodes.shape[1]
    radii = np.full((n_nodes, n_nodes), np.nan, dtype=float)
    for u, v, r_val in edges:
        radii[u, v] = r_val
        radii[v, u] = r_val
    idxin, idxout = 0, n_nodes - 1

    probe = pipenet_cls(nodes, radii.copy(), 1.0e-4, idxin, idxout)
    vm_probe, _ = probe.calcMicroPar()
    qin_max = 1.0e-4 * (u_max / vm_probe) * u_scale
    qin_min = qin_max * (0.08 + 0.04 * (arch_id % 3))
    q_knots = np.linspace(qin_min, qin_max, K_KNOTS)
    return nodes, radii, idxin, idxout, q_knots


def _make_flow_comp_grad(bval, gdur, gdir, dt, nsample=L_SAMPLES):
    gn = gdir / np.linalg.norm(gdir)
    n1 = int(np.round(gdur / dt))
    g_raw = np.zeros(nsample, dtype=float)
    g_raw[0:n1] = 1.0
    g_raw[n1:3 * n1] = -1.0
    g_raw[3 * n1:4 * n1] = 1.0
    gamma = 267.522187e6
    q_t = gamma * np.cumsum(g_raw) * dt
    b_unit = float(np.sum(q_t * q_t) * dt)
    g_time = np.sqrt(bval / b_unit) * g_raw
    return np.stack([g_time * gn[0], g_time * gn[1], g_time * gn[2]], axis=0)


def build_gradient_bank(get_grad_pgse_fn, dt=DT_SEC, n_samples=L_SAMPLES):
    """Build 84 gradient waveforms (60 observed PGSE + 24 unobserved vascular contrasts)
    and the interleaved M=78 acquisition b-value schedule."""
    def fib_dirs(n, offset=0.0):
        idx = np.arange(n) + 0.5
        z = idx / n
        r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        phi = np.pi * (3.0 - np.sqrt(5.0)) * idx + offset
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)

    dirs_clin = fib_dirs(10, offset=0.25)
    grads = []
    b_obs = []

    for i, bv in enumerate([6.0, 16.0, 36.0, 75.0]):
        for j in range(5):
            d = dirs_clin[(i * 2 + j) % 10]
            gx, gy, gz, _ = get_grad_pgse_fn(bv, 0.006, 0.014, d, dt, n_samples)
            grads.append(np.stack([gx, gy, gz], axis=0))
            b_obs.append(bv)
    for i, bv in enumerate([5.0, 14.0, 32.0, 68.0]):
        for j in range(5):
            d = dirs_clin[(i * 3 + j + 1) % 10]
            gx, gy, gz, _ = get_grad_pgse_fn(bv, 0.010, 0.025, d, dt, n_samples)
            grads.append(np.stack([gx, gy, gz], axis=0))
            b_obs.append(bv)
    for i, bv in enumerate([4.0, 12.0, 28.0, 60.0]):
        for j in range(5):
            d = dirs_clin[(i * 4 + j + 2) % 10]
            gx, gy, gz, _ = get_grad_pgse_fn(bv, 0.014, 0.042, d, dt, n_samples)
            grads.append(np.stack([gx, gy, gz], axis=0))
            b_obs.append(bv)

    assert len(grads) == A_OBS

    dirs_u = fib_dirs(A_TOTAL - A_OBS, offset=2.8)
    for idx in range(A_TOTAL - A_OBS):
        d = dirs_u[idx]
        if idx < 8:
            bv = [12.0, 25.0, 45.0, 80.0, 18.0, 35.0, 58.0, 95.0][idx]
            gx, gy, gz, _ = get_grad_pgse_fn(bv, 0.016, 0.058, d, dt, n_samples)
            grads.append(np.stack([gx, gy, gz], axis=0))
        elif idx < 16:
            bv = [10.0, 22.0, 40.0, 72.0, 15.0, 30.0, 52.0, 88.0][idx - 8]
            gx, gy, gz, _ = get_grad_pgse_fn(bv, 0.009, 0.022, d, dt, n_samples)
            grads.append(np.stack([gx, gy, gz], axis=0))
        else:
            bv = [20.0, 38.0, 60.0, 90.0, 28.0, 48.0, 75.0, 100.0][idx - 16]
            grads.append(_make_flow_comp_grad(bv, 0.016, d, dt, n_samples))

    gradients = np.ascontiguousarray(np.array(grads, dtype=np.float64))
    assert gradients.shape == (A_TOTAL, 3, n_samples)

    # Interleaved M=78 schedule: 6 b=0, 60 vascular (0<b<=100), 12 high-b (>100)
    b_hi = np.array([140., 175., 215., 260., 310., 370., 440., 520., 610., 710., 820., 950.])
    b_full = np.empty(M_SHOTS, dtype=np.float64)
    idx_b0 = [0, 13, 26, 39, 52, 65]
    idx_hi = [6, 12, 19, 25, 32, 38, 45, 51, 58, 64, 71, 77]
    used = set(idx_b0) | set(idx_hi)
    idx_vasc = [i for i in range(M_SHOTS) if i not in used]
    assert len(idx_vasc) == A_OBS
    b_full[idx_b0] = 0.0
    b_full[idx_hi] = b_hi
    b_full[idx_vasc] = np.array(b_obs, dtype=np.float64)
    return gradients, b_full


def reference_encode(walk, gradients, dt):
    """Exact Traj2Signal magnitude reference (matches syn.Traj2Signal to ~1e-15)."""
    gamma = 267.522187e6
    phase = -gamma * dt * np.einsum("acl,cls->as", gradients, walk, optimize=True)
    sig = np.mean(np.exp(1j * phase), axis=1)
    return np.abs(sig)


def regime_configs():
    """12 distinct clinical/physical regimes spanning perfusion, diffusion, drift,
    regional motion, impulsive contamination, missingness, noise, and saturation."""
    return [
        # (name, sigma, f_lo, f_hi, d_lo, d_hi, a0_std, a1_std,
        #  step_prob, step_amp_max, imp_prob, nan_prob, nan_b0_prob, sat_boost)
        ("R01_baseline_healthy",    0.0041, 0.11, 0.25, 0.85, 1.55, 0.05, 0.07, 0.40, 0.15, 0.008, 0.04, 0.06, 0.00),
        ("R02_hypoperfusion",       0.0039, 0.06, 0.17, 0.50, 1.25, 0.05, 0.08, 0.42, 0.16, 0.010, 0.04, 0.07, 0.00),
        ("R03_hypervascular",       0.0044, 0.20, 0.42, 0.70, 2.15, 0.05, 0.08, 0.45, 0.17, 0.010, 0.04, 0.07, 0.10),
        ("R04_heavy_drift",         0.0042, 0.10, 0.26, 0.65, 1.85, 0.10, 0.15, 0.45, 0.17, 0.010, 0.05, 0.09, 0.00),
        ("R05_severe_motion",       0.0041, 0.10, 0.26, 0.65, 1.85, 0.06, 0.09, 0.75, 0.24, 0.012, 0.05, 0.09, 0.00),
        ("R06_heavy_impulses",      0.0042, 0.10, 0.26, 0.65, 1.85, 0.06, 0.09, 0.48, 0.18, 0.042, 0.05, 0.07, 0.00),
        ("R07_heavy_dropout",       0.0041, 0.10, 0.28, 0.65, 1.85, 0.05, 0.08, 0.45, 0.17, 0.012, 0.18, 0.35, 0.00),
        ("R08_high_thermal_noise",  0.0054, 0.12, 0.28, 0.70, 1.80, 0.05, 0.08, 0.42, 0.16, 0.010, 0.05, 0.07, 0.00),
        ("R09_strong_pulsatility",  0.0043, 0.10, 0.28, 0.65, 1.90, 0.06, 0.09, 0.48, 0.18, 0.012, 0.05, 0.09, 0.70),
        ("R10_extreme_bounds",      0.0041, 0.04, 0.42, 0.28, 2.65, 0.06, 0.09, 0.45, 0.18, 0.012, 0.06, 0.10, 0.25),
        ("R11_compound_artifacts",  0.0044, 0.09, 0.28, 0.60, 2.00, 0.09, 0.14, 0.68, 0.21, 0.032, 0.07, 0.14, 0.25),
        ("R12_full_clinical_stress",0.0050, 0.09, 0.30, 0.55, 2.05, 0.08, 0.12, 0.60, 0.19, 0.024, 0.12, 0.24, 0.45),
    ]


def generate_acquisition(cfg, spectra, b, seed):
    """Synthesize one complete gated acquisition strictly following CONTRACT.md."""
    (
        _name, sigma, f_lo, f_hi, d_lo, d_hi, a0_std, a1_std,
        step_prob, step_amp_max, imp_prob, nan_prob, nan_b0_prob, sat_boost,
    ) = cfg
    rng = np.random.default_rng(seed)
    V, T, M = V_VOXELS, T_PHASES, M_SHOTS
    N, K, _A = spectra.shape
    x = np.linspace(-1.0, 1.0, V, dtype=np.float64)

    n_true = rng.integers(0, N, size=V)
    f_true = rng.uniform(f_lo, f_hi, size=V)
    d_true = rng.uniform(d_lo, d_hi, size=V)

    theta = 2.0 * np.pi * np.arange(T)[None, :] / T
    u_mean = rng.uniform(1.8, K - 2.8, size=(V, 1))
    amp1 = rng.uniform(1.2, 3.6 + 2.2 * sat_boost, size=(V, 1))
    phi1 = rng.uniform(0.0, 2.0 * np.pi, size=(V, 1))
    amp2 = amp1 * rng.uniform(0.10, 0.35, size=(V, 1))
    phi2 = rng.uniform(0.0, 2.0 * np.pi, size=(V, 1))
    irreg = rng.normal(0.0, 0.22, size=(V, T))
    u_true = np.clip(
        u_mean + amp1 * np.cos(theta - phi1) + amp2 * np.cos(2.0 * theta - phi2) + irreg,
        0.0,
        K - 1.0,
    )

    k0 = np.minimum(np.floor(u_true).astype(int), K - 2)
    alpha = u_true - k0
    w_true = np.zeros((V, T, N, K), dtype=np.float64)
    vv = np.arange(V)[:, None]
    tt = np.arange(T)[None, :]
    w_true[vv, tt, n_true[:, None], k0] = 1.0 - alpha
    w_true[vv, tt, n_true[:, None], k0 + 1] = alpha

    is_b0 = b == 0.0
    is_vasc = (b > 0.0) & (b <= 100.0)
    B_true = np.zeros((V, T, M), dtype=np.float64)
    B_true[:, :, is_b0] = 1.0
    spec_obs = spectra[:, :, :A_OBS]
    B_true[:, :, is_vasc] = (
        (1.0 - alpha[:, :, None]) * spec_obs[n_true[:, None], k0]
        + alpha[:, :, None] * spec_obs[n_true[:, None], k0 + 1]
    )

    E_tis = np.exp(-b[None, :] * d_true[:, None] / 1000.0)
    s_true = (1.0 - f_true[:, None, None]) * E_tis[:, None, :] + f_true[:, None, None] * B_true

    a0 = rng.normal(0.0, a0_std, size=(T, M))
    a1 = rng.normal(0.0, a1_std, size=(T, M))
    a0 -= a0.mean(axis=0, keepdims=True)
    a1 -= a1.mean(axis=0, keepdims=True)
    a0 = np.clip(a0, -0.22, 0.22); a0 -= a0.mean(axis=0, keepdims=True)
    a1 = np.clip(a1, -0.26, 0.26); a1 -= a1.mean(axis=0, keepdims=True)

    gain_true = 1.0 + a0[None, :, :] + a1[None, :, :] * x[:, None, None]
    for t in range(T):
        for m in range(M):
            if rng.random() < step_prob:
                w_int = int(rng.integers(28, 210))
                l = int(rng.integers(12, V - w_int - 12))
                r = l + w_int
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                amp = sgn * float(rng.uniform(0.045, step_amp_max))
                cur_slice = gain_true[l:r, t, m]
                if cur_slice.min() + amp < 0.48:
                    amp = max(0.045, 0.48 - float(cur_slice.min())) if sgn > 0 else -(float(cur_slice.min()) - 0.48)
                if cur_slice.max() + amp > 1.52:
                    amp = min(-0.045, 1.52 - float(cur_slice.max())) if sgn < 0 else (1.52 - float(cur_slice.max()))
                if abs(amp) >= 0.03:
                    gain_true[l:r, t, m] += amp

    assert float(gain_true.min()) >= 0.45 and float(gain_true.max()) <= 1.55

    y = gain_true * s_true + rng.normal(0.0, sigma, size=(V, T, M))
    imp_mask = rng.random((V, T, M)) < imp_prob
    n_imp = int(imp_mask.sum())
    if n_imp > 0:
        imp_vals = rng.choice([-1.0, 1.0], size=n_imp) * rng.uniform(0.07, 0.42, size=n_imp)
        y[imp_mask] += imp_vals

    nan_mask = rng.random((V, T, M)) < nan_prob
    nan_b0 = rng.random((V, T, int(is_b0.sum()))) < nan_b0_prob
    nan_mask[:, :, is_b0] |= nan_b0
    if nan_prob >= 0.12:
        for t in range(T):
            for m in range(M):
                if rng.random() < 0.08:
                    w_m = int(rng.integers(20, 60))
                    l_m = int(rng.integers(0, V - w_m))
                    nan_mask[l_m:l_m + w_m, t, m] = True
    y[nan_mask] = np.nan

    truth = {
        "f": f_true,
        "d": d_true,
        "w": w_true,
        "gain": gain_true,
    }
    return np.ascontiguousarray(y), x, float(sigma), truth
