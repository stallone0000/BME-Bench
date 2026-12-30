"""Independent deterministic 4D cardiac cine suite generator (24 sequences, 4 regimes)."""
import numpy as np

T_FRAMES = 7
D_SLICES = 15
H_ROWS = 36
W_COLS = 38
N_ELEMS = 144
M_NODES = 24


def compute_jacobian_det(spatial, d_all):
    """Compute J[t, n] = det(I + sum_m d[t, m, i] * spatial[n, m, j])."""
    T = d_all.shape[0]
    N = spatial.shape[0]
    J = np.empty((T, N), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    for t in range(T):
        M_mat = np.einsum("mi,nmj->nij", d_all[t], spatial)
        J[t] = np.linalg.det(eye3 + M_mat)
    return J


def _rotation_matrix_from_tilt(tilt_x, tilt_y):
    cx, sx = np.cos(tilt_x), np.sin(tilt_x)
    cy, sy = np.cos(tilt_y), np.sin(tilt_y)
    Rx = np.array([[cx, -sx, 0.0], [sx, cx, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
    return Ry @ Rx


def _make_anatomy(rng, spacing, r_base, r_apex, z_half, tilt_deg, width_base, rad_ctrl, layout_mode):
    fov = np.array([(D_SLICES - 1) * spacing[0],
                    (H_ROWS - 1) * spacing[1],
                    (W_COLS - 1) * spacing[2]], dtype=np.float64)
    c0 = fov * 0.5 + rng.uniform([-1.5, -2.0, -2.0], [1.5, 2.0, 2.0])
    R_tilt = _rotation_matrix_from_tilt(
        np.deg2rad(rng.uniform(-tilt_deg, tilt_deg)),
        np.deg2rad(rng.uniform(-tilt_deg, tilt_deg)),
    )

    centers, bases, widths, a_list = [], [], [], []
    if layout_mode == "transmural":
        n_rings, n_sec, n_lay = 6, 12, 2
        z_vals = np.linspace(-z_half, z_half, n_rings)
        for iz, zl in enumerate(z_vals):
            frac = iz / (n_rings - 1)
            R0 = r_apex + (r_base - r_apex) * np.sin(0.5 * np.pi * (0.22 + 0.78 * frac))
            for isec in range(n_sec):
                for il in range(n_lay):
                    th = 2.0 * np.pi * (isec + 0.38 * il + 0.22 * (iz % 2)) / n_sec
                    R = R0 + (il - 0.5) * 4.4 + rng.uniform(-0.35, 0.35)
                    loc = np.array([zl + rng.uniform(-0.4, 0.4), R * np.cos(th), R * np.sin(th)])
                    centers.append(c0 + R_tilt @ loc)
                    er = R_tilt @ np.array([0.0, np.cos(th), np.sin(th)])
                    ec = R_tilt @ np.array([0.0, -np.sin(th), np.cos(th)])
                    el = R_tilt @ np.array([1.0, 0.0, 0.0])
                    bases.append(np.column_stack([er, ec, el]))
                    w_loc = width_base * rng.uniform(0.92, 1.08, size=3)
                    widths.append(w_loc)
                    tex = 0.54 + 0.24 * np.cos(3.0 * th + 1.4 * iz) * (1.0 if il == 0 else -0.85)
                    tex += 0.10 * np.sin(2.0 * th - 0.9 * iz)
                    a_list.append(float(np.clip(tex + rng.uniform(-0.10, 0.10), 0.15, 0.92)))
    else:
        n_rings, n_sec = 8, 18
        z_vals = np.linspace(-z_half, z_half, n_rings)
        for iz, zl in enumerate(z_vals):
            frac = iz / (n_rings - 1)
            R0 = r_apex + (r_base - r_apex) * np.sin(0.5 * np.pi * (0.20 + 0.80 * frac))
            for isec in range(n_sec):
                th = 2.0 * np.pi * (isec + 0.5 * (iz % 2)) / n_sec
                R = R0 + rng.uniform(-0.8, 0.8)
                loc = np.array([zl + rng.uniform(-0.35, 0.35), R * np.cos(th), R * np.sin(th)])
                centers.append(c0 + R_tilt @ loc)
                er = R_tilt @ np.array([0.0, np.cos(th), np.sin(th)])
                ec = R_tilt @ np.array([0.0, -np.sin(th), np.cos(th)])
                el = R_tilt @ np.array([1.0, 0.0, 0.0])
                bases.append(np.column_stack([er, ec, el]))
                w_loc = width_base * rng.uniform(0.92, 1.08, size=3)
                widths.append(w_loc)
                tex = 0.53 + 0.26 * np.sin(4.0 * th + 1.8 * iz) + 0.12 * np.cos(2.0 * th - 1.2 * iz)
                a_list.append(float(np.clip(tex + rng.uniform(-0.10, 0.10), 0.15, 0.92)))

    center = np.array(centers, dtype=np.float64)
    basis = np.array(bases, dtype=np.float64)
    width = np.array(widths, dtype=np.float64)
    a_true = np.array(a_list, dtype=np.float64)

    m_rings, m_sec = 4, 6
    mz_vals = np.linspace(-z_half * 0.92, z_half * 0.92, m_rings)
    nodes = []
    node_meta = []
    for iz, zl in enumerate(mz_vals):
        frac = iz / (m_rings - 1)
        R = r_apex + (r_base - r_apex) * np.sin(0.5 * np.pi * (0.22 + 0.78 * frac))
        for isec in range(m_sec):
            th = 2.0 * np.pi * (isec + 0.5 * (iz % 2)) / m_sec
            loc = np.array([zl, R * np.cos(th), R * np.sin(th)])
            nodes.append(c0 + R_tilt @ loc)
            er = R_tilt @ np.array([0.0, np.cos(th), np.sin(th)])
            ec = R_tilt @ np.array([0.0, -np.sin(th), np.cos(th)])
            el = R_tilt @ np.array([1.0, 0.0, 0.0])
            node_meta.append((frac, th, er, ec, el))
    nodes = np.array(nodes, dtype=np.float64)
    radius = rad_ctrl * rng.uniform(0.95, 1.05, size=M_NODES)

    diff = center[:, None, :] - nodes[None, :, :]
    inv_r2 = 1.0 / (radius[None, :] ** 2)
    log_k = -0.5 * np.sum(diff * diff, axis=-1) * inv_r2
    log_k -= np.max(log_k, axis=1, keepdims=True)
    k = np.exp(log_k)
    weights = k / np.sum(k, axis=1, keepdims=True)
    grad_log_k = -diff * inv_r2[:, :, None]
    mean_grad = np.sum(weights[:, :, None] * grad_log_k, axis=1, keepdims=True)
    spatial = weights[:, :, None] * (grad_log_k - mean_grad)

    peak = np.clip(a_true * np.exp(rng.normal(0.0, 0.12, size=N_ELEMS)), 0.04, 1.0)
    return dict(
        c0=c0, R_tilt=R_tilt, center=center, basis=basis, width=width,
        a_true=a_true, peak=peak, nodes=nodes, radius=radius,
        weights=weights, spatial=spatial, node_meta=node_meta,
    )


def _cardiac_wave(tau, peak_t=0.34, sharp=1.5):
    tau = np.mod(tau, 1.0)
    s1 = np.sin(np.pi * np.power(tau, np.log(0.5) / np.log(peak_t)))
    return np.power(np.clip(s1, 0.0, 1.0), sharp)


def _make_mix_matrix(rng, mode):
    mix = np.zeros((D_SLICES, T_FRAMES, T_FRAMES), dtype=np.float64)
    for z in range(D_SLICES):
        z_frac = z / (D_SLICES - 1)
        for t in range(T_FRAMES):
            row = np.zeros(T_FRAMES, dtype=np.float64)
            if mode == "mild":
                w_prev = 0.05 + 0.06 * z_frac
                w_next = 0.06 + 0.05 * (1.0 - z_frac)
                row[t] = 1.0 - w_prev - w_next
                row[(t - 1) % T_FRAMES] += w_prev
                row[(t + 1) % T_FRAMES] += w_next
            elif mode == "moderate":
                w_prev = 0.12 + 0.08 * np.sin(np.pi * z_frac)
                w_next = 0.12 + 0.07 * z_frac
                row[t] = 1.0 - w_prev - w_next
                row[(t - 1) % T_FRAMES] += w_prev
                row[(t + 1) % T_FRAMES] += w_next
            elif mode == "severe":
                phase_shift = 0.07 * (z % 3 - 1)
                w0 = 0.54 - 0.06 * (z % 2)
                w_p1 = 0.21 + phase_shift
                w_n1 = 0.19 - phase_shift
                w_n2 = 1.0 - w0 - w_p1 - w_n1
                row[t] = w0
                row[(t - 1) % T_FRAMES] += w_p1
                row[(t + 1) % T_FRAMES] += w_n1
                row[(t + 2) % T_FRAMES] += w_n2
            elif mode == "combined":
                w0 = 0.60 - 0.05 * z_frac
                w_p1 = 0.18 + 0.04 * (z % 2)
                w_n1 = 1.0 - w0 - w_p1
                row[t] = w0
                row[(t - 1) % T_FRAMES] += w_p1
                row[(t + 1) % T_FRAMES] += w_n1
            else:
                row[t] = 1.0
            row = np.clip(row, 0.0, None)
            row /= row.sum()
            mix[z, t] = row
    return mix


def _apply_motion(rng, anat, time, regime_cfg):
    d_true = np.zeros((T_FRAMES, M_NODES, 3), dtype=np.float64)
    s_true = np.ones((T_FRAMES, M_NODES, 3), dtype=np.float64)
    resp_amp = np.array(regime_cfg["resp_amp"], dtype=np.float64)
    infarct_th = regime_cfg.get("infarct_theta", None)
    infarct_atten = regime_cfg.get("infarct_atten", 1.0)
    infarct_delay = regime_cfg.get("infarct_delay", 0.0)
    infarct_bulge = regime_cfg.get("infarct_bulge", 0.0)
    async_s = regime_cfg.get("async_width_lag", 0.0)

    for t in range(1, T_FRAMES):
        tau = time[t]
        resp = resp_amp * np.sin(0.85 * np.pi * tau) + 0.35 * resp_amp * (1.0 - np.cos(1.3 * np.pi * tau))
        p_global = _cardiac_wave(tau, peak_t=regime_cfg["peak_t"], sharp=regime_cfg["sharp"])
        for m, (frac, th, er, ec, el) in enumerate(anat["node_meta"]):
            local_atten = 1.0
            local_delay = 0.0
            seg = 0.0
            if infarct_th is not None:
                dth = np.arctan2(np.sin(th - infarct_th), np.cos(th - infarct_th))
                seg = float(np.exp(-0.5 * (dth / 0.85) ** 2) * (0.4 + 0.6 * (1.0 - abs(frac - 0.5) * 1.2)))
                local_atten = 1.0 - seg * (1.0 - infarct_atten) + 0.14 * (1.0 - seg)
                local_delay = seg * infarct_delay

            p_u = _cardiac_wave(max(0.0, tau - local_delay), peak_t=regime_cfg["peak_t"], sharp=regime_cfg["sharp"])
            p_s = _cardiac_wave(max(0.0, tau - local_delay - async_s), peak_t=regime_cfg["peak_t"], sharp=regime_cfg["sharp"])
            if tau <= local_delay + async_s:
                p_s = 0.25 * p_u

            u_rad = -regime_cfg["rad_amp"] * local_atten * (0.75 + 0.35 * np.sin(np.pi * frac)) * p_u
            # Paradoxical outward systolic bulging in ischemic segment
            u_rad += infarct_bulge * seg * p_global
            u_tor = regime_cfg["tor_amp"] * local_atten * (2.0 * frac - 1.0) * p_u
            u_lon = -regime_cfg["lon_amp"] * local_atten * (0.20 + 0.80 * frac) * p_u
            u_rad += 0.35 * np.cos(2.0 * th + 1.1 * frac) * p_u

            d_true[t, m] = u_rad * er + u_tor * ec + u_lon * el + resp

            sr = 1.0 + regime_cfg["sr_amp"] * local_atten * (0.85 + 0.25 * np.cos(th)) * p_s
            sc = 1.0 - regime_cfg["sc_amp"] * local_atten * (0.90 + 0.20 * np.sin(th + frac)) * p_s
            sl = 1.0 - regime_cfg["sl_amp"] * local_atten * (0.85 + 0.25 * frac) * p_s
            s_true[t, m] = [sr, sc, sl]

    d_true = np.clip(d_true, -12.5, 12.5)
    s_true = np.clip(s_true, 0.65, 1.50)
    d_true[0] = 0.0
    s_true[0] = 1.0
    logs = np.log(s_true)
    return d_true, np.exp(logs - logs.mean(-1, keepdims=True))


def records(case, d, s, a):
    """Equilibrium spin density, in material order. RF preparation is separate."""
    G = np.eye(3) + np.einsum("mi,nmj->nij", d, case["spatial"])
    frame = G @ case["basis"]
    w = case["width"] * np.exp(case["weights"] @ np.log(s))
    L = frame * w[:, None, :]
    cov = L @ L.transpose(0, 2, 1)
    P = np.linalg.inv(cov)
    peak = a / np.linalg.det(G)
    return np.ascontiguousarray(np.column_stack([
        case["center"] + case["weights"] @ d, peak,
        P.reshape(len(a), 9), 3.75*np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    ]))


def det_path(spatial, d):
    # Interior mechanical checks in addition to the sampled frames.
    v = np.concatenate([d, *(d[:-1] + q*np.diff(d, axis=0) for q in (.25,.5,.75))])
    return compute_jacobian_det(spatial, v)


SEED = 630455
PROTOCOLS = ("distal_loss", "interleave_jump", "oblique_delay", "slab_loss")
SUITE_SPECS = [
    dict(family=name, name=f"{name}_{k+1}_{panel+1}", protocol=j,
         seed=np.random.SeedSequence([SEED+250149*panel, j, k]), variant=k)
    for j, name in enumerate(PROTOCOLS) for panel in range(2) for k in range(3)
]


def generate_sequence(spec, ref_render_fn):
    rng = np.random.default_rng(spec["seed"])
    j, k = spec["protocol"], spec["variant"]
    spacing = np.array([5.0, 2.1, 2.1])*rng.uniform(.985,1.015,3)
    time = np.array([0., .13, .265, .405, .56, .72, .87])
    time[1:] += rng.uniform(-.009,.009,6)
    anat = _make_anatomy(rng, spacing, 22+rng.uniform(-.5,.5), 14.5, 22,
                         [5.,6.,9.,6.][j], np.array([2.7,3.3,3.9]),
                         14.8, 'rings' if k==1 else 'transmural')
    resp = np.array([[1.,-.5,.7],[-1.8,1.,-.8],[1.3,.9,-.7],[-1.3,-1.2,1.8]])[j]
    cfg = dict(peak_t=rng.uniform(.32,.37), sharp=rng.uniform(1.4,1.65),
               rad_amp=rng.uniform(3.65,4.15), tor_amp=[3.3,2.5,2.9,3.1][j],
               lon_amp=rng.uniform(4.3,5.1), sr_amp=.26, sc_amp=.13, sl_amp=.11,
               resp_amp=resp*rng.uniform(.8,1.2), async_width_lag=.025+.008*k,
               infarct_theta=rng.uniform(-np.pi,np.pi), infarct_atten=[.6,.45,.25,.55][j],
               infarct_delay=[.07,.095,.145,.08][j], infarct_bulge=[.6,1.,1.6,.75][j])
    d,s = _apply_motion(rng,anat,time,cfg)
    a = anat["a_true"]
    T,Z,H,W = T_FRAMES,D_SLICES,H_ROWS,W_COLS
    direction = rng.normal(size=(T-1,3))
    direction[:,j%3] *= 2.
    direction /= np.linalg.norm(direction, axis=1)[:,None]
    tag = np.column_stack((direction*rng.uniform(.22,.42,(T-1,1)),
                           rng.uniform(-np.pi,np.pi,T-1), rng.uniform(.11,.23,T-1)))
    mix = _make_mix_matrix(rng, "combined" if j==1 else "moderate")
    profile = np.zeros((T,Z,Z))
    for t in range(T):
        for z in range(Z):
            left,right = rng.uniform(.05,.13,2)
            if j==2:
                left,right = (.18,.04) if (z+t)%2 else (.04,.18)
            profile[t,z,max(z-1,0)] += left
            profile[t,z,min(z+1,Z-1)] += right
            profile[t,z,z] += 1-left-right
    sensitivity = (-1.)**np.arange(Z)*rng.uniform(.72,1.,Z)
    drift = rng.uniform(-.13,.13,T)
    if j==1:
        drift[2:4] = [.18,-.18]
    sigma = [.010,.0095,.0095,.010][j]
    case = {key:anat[key] for key in ("center","width","basis","nodes","radius",
                                        "weights","spatial","peak")}
    case.update(time=time, spacing=spacing, mix=mix, profile=profile, tag=tag,
                t1=rng.uniform(.85,1.35,N_ELEMS), sensitivity=sensitivity,
                noise=np.array(sigma))
    Jpath = det_path(case["spatial"],d)
    assert .50 < Jpath.min() and Jpath.max() < 1.50
    assert np.max(abs(s.prod(2)-1)) < 1e-12
    clean = np.empty((T,Z,H,W))
    prepared = np.empty_like(clean)
    mag = np.ones_like(a)
    for t in range(T):
        r = records(case,d[t],s[t],a)
        clean[t] = ref_render_fn((Z,H,W),spacing,r)
        r[:,3] *= mag
        prepared[t] = ref_render_fn((Z,H,W),spacing,r)
        if t < T-1:
            phase = r[:,:3] @ tag[t,:3] + tag[t,3]
            sat = 1 - tag[t,4]*(1+np.cos(phase))
            mag = 1 - (1-mag*sat)*np.exp((time[t]-time[t+1])/case['t1'])

    slabs = np.einsum('kzi,kihw->kzhw',profile,prepared)
    acq = np.einsum('ztk,kzhw->tzhw',mix,slabs)
    acq *= np.exp(drift[:,None]*sensitivity)[...,None,None]
    valid = rng.random(acq.shape) > [.08,.05,.06,.07][j]
    missing = [[(1,3),(2,4),(2,3),(3,5),(4,11),(5,10)],
               [(1,8),(2,10),(4,4),(5,6)],
               [(1,6),(2,9),(4,8),(5,4)],
               [(1,5),(2,7),(2,8),(3,5),(3,6),(4,9),(5,7)]][j]
    for t,z in missing:
        valid[t,z] = False
    for t in range(1,T):
        z = rng.integers(4,11)
        x,y = rng.integers(5,21,2)
        valid[t,z,x:x+10,y:y+11] = False
    for t in rng.choice(np.arange(1,T),size=3+k,replace=False):
        z = rng.choice([z for z in range(4,11) if valid[t,z].any()])
        acq[t,z] += rng.uniform(.15,.25)*np.roll(acq[t,z],rng.integers(6,15),rng.integers(2))
    acq += rng.normal(0,sigma,acq.shape)
    spikes = rng.random(acq.shape) < .01+.003*k
    acq[spikes] += rng.uniform(.35,1.3,spikes.sum())*rng.choice([-1,1],spikes.sum())
    case.update(cine=np.where(valid,acq,0.), valid=valid)
    truth = dict(U_true=case['weights']@d, F_true=np.exp(case['weights']@np.log(s)),
                 J_true=Jpath[:T], V_true=clean)
    return case, truth
