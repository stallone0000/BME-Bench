"""Independent multi-physics 3D-elevation TRUS phantom generator."""
import math
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.special import expit
import torch

from src.engine import expand_features

H = 80
W = 96
T_CAL = 12
T_DEP = 10

REGIME_SPECS = [
    {
        "name": "nominal_sweep",
        "motion_scale": 1.0,
        "indent_amp": 0.55,
        "fascia_amp": 0.55,
        "elev_step": 0.70,
        "sulcus_depth": 0.12,
        "shape_evol": 1.0,
        "shift_amp": 0.08,
        "shadow_depth": 0.42,
        "reverb_amp": 0.22,
        "ringdown_amp": 0.10,
        "asym_scale": 0.75,
        "gate_bias_scale": 0.85,
        "noise_elec": 0.022,
        "att_y": 0.18,
    },
    {
        "name": "strong_probe_indentation",
        "motion_scale": 1.05,
        "indent_amp": 1.55,
        "fascia_amp": 0.65,
        "elev_step": 0.75,
        "sulcus_depth": 0.15,
        "shape_evol": 1.0,
        "shift_amp": 0.10,
        "shadow_depth": 0.45,
        "reverb_amp": 0.24,
        "ringdown_amp": 0.12,
        "asym_scale": 0.80,
        "gate_bias_scale": 0.90,
        "noise_elec": 0.024,
        "att_y": 0.20,
    },
    {
        "name": "fascial_shear_sliding",
        "motion_scale": 1.05,
        "indent_amp": 0.75,
        "fascia_amp": 1.40,
        "elev_step": 0.75,
        "sulcus_depth": 0.14,
        "shape_evol": 1.0,
        "shift_amp": 0.10,
        "shadow_depth": 0.45,
        "reverb_amp": 0.24,
        "ringdown_amp": 0.12,
        "asym_scale": 0.80,
        "gate_bias_scale": 0.90,
        "noise_elec": 0.024,
        "att_y": 0.20,
    },
    {
        "name": "large_motion_speckle_decorr",
        "motion_scale": 1.55,
        "indent_amp": 0.90,
        "fascia_amp": 0.85,
        "elev_step": 1.15,
        "sulcus_depth": 0.14,
        "shape_evol": 1.25,
        "shift_amp": 0.10,
        "shadow_depth": 0.45,
        "reverb_amp": 0.25,
        "ringdown_amp": 0.12,
        "asym_scale": 0.85,
        "gate_bias_scale": 0.90,
        "noise_elec": 0.024,
        "att_y": 0.20,
    },
    {
        "name": "concave_bilobar_evolution",
        "motion_scale": 1.05,
        "indent_amp": 0.80,
        "fascia_amp": 0.70,
        "elev_step": 0.85,
        "sulcus_depth": 0.25,
        "shape_evol": 1.65,
        "shift_amp": 0.10,
        "shadow_depth": 0.45,
        "reverb_amp": 0.25,
        "ringdown_amp": 0.12,
        "asym_scale": 0.85,
        "gate_bias_scale": 0.95,
        "noise_elec": 0.024,
        "att_y": 0.20,
    },
    {
        "name": "abrupt_coupling_shift",
        "motion_scale": 1.00,
        "indent_amp": 0.72,
        "fascia_amp": 0.68,
        "elev_step": 0.70,
        "sulcus_depth": 0.14,
        "shape_evol": 1.05,
        "shift_amp": 0.19,
        "shadow_depth": 0.45,
        "reverb_amp": 0.24,
        "ringdown_amp": 0.11,
        "asym_scale": 0.90,
        "gate_bias_scale": 1.20,
        "noise_elec": 0.020,
        "att_y": 0.20,
    },
    {
        "name": "deep_moving_shadows",
        "motion_scale": 1.05,
        "indent_amp": 0.75,
        "fascia_amp": 0.70,
        "elev_step": 0.75,
        "sulcus_depth": 0.15,
        "shape_evol": 1.05,
        "shift_amp": 0.12,
        "shadow_depth": 0.74,
        "reverb_amp": 0.24,
        "ringdown_amp": 0.12,
        "asym_scale": 0.85,
        "gate_bias_scale": 1.25,
        "noise_elec": 0.024,
        "att_y": 0.22,
    },
    {
        "name": "exterior_double_echo",
        "motion_scale": 1.05,
        "indent_amp": 0.75,
        "fascia_amp": 0.75,
        "elev_step": 0.75,
        "sulcus_depth": 0.15,
        "shape_evol": 1.05,
        "shift_amp": 0.11,
        "shadow_depth": 0.46,
        "reverb_amp": 0.56,
        "ringdown_amp": 0.12,
        "asym_scale": 0.85,
        "gate_bias_scale": 0.95,
        "noise_elec": 0.024,
        "att_y": 0.20,
    },
    {
        "name": "stationary_ringdown_clutter",
        "motion_scale": 1.10,
        "indent_amp": 0.85,
        "fascia_amp": 0.75,
        "elev_step": 0.75,
        "sulcus_depth": 0.14,
        "shape_evol": 1.05,
        "shift_amp": 0.11,
        "shadow_depth": 0.48,
        "reverb_amp": 0.28,
        "ringdown_amp": 0.30,
        "asym_scale": 0.85,
        "gate_bias_scale": 0.95,
        "noise_elec": 0.024,
        "att_y": 0.20,
    },
    {
        "name": "flip_asymmetric_bias",
        "motion_scale": 1.05,
        "indent_amp": 0.75,
        "fascia_amp": 0.70,
        "elev_step": 0.75,
        "sulcus_depth": 0.15,
        "shape_evol": 1.05,
        "shift_amp": 0.14,
        "shadow_depth": 0.50,
        "reverb_amp": 0.28,
        "ringdown_amp": 0.12,
        "asym_scale": 1.45,
        "gate_bias_scale": 1.25,
        "noise_elec": 0.024,
        "att_y": 0.22,
    },
    {
        "name": "low_snr_high_attenuation",
        "motion_scale": 1.05,
        "indent_amp": 0.75,
        "fascia_amp": 0.70,
        "elev_step": 0.80,
        "sulcus_depth": 0.14,
        "shape_evol": 1.05,
        "shift_amp": 0.14,
        "shadow_depth": 0.52,
        "reverb_amp": 0.26,
        "ringdown_amp": 0.16,
        "asym_scale": 0.90,
        "gate_bias_scale": 1.00,
        "noise_elec": 0.048,
        "att_y": 0.42,
    },
    {
        "name": "compound_adversarial",
        "motion_scale": 1.18,
        "indent_amp": 1.08,
        "fascia_amp": 1.08,
        "elev_step": 0.88,
        "sulcus_depth": 0.20,
        "shape_evol": 1.25,
        "shift_amp": 0.17,
        "shadow_depth": 0.58,
        "reverb_amp": 0.38,
        "ringdown_amp": 0.19,
        "asym_scale": 1.16,
        "gate_bias_scale": 1.15,
        "noise_elec": 0.026,
        "att_y": 0.25,
    },
]

_YY, _XX = np.meshgrid(
    np.arange(H, dtype=np.float32),
    np.arange(W, dtype=np.float32),
    indexing="ij",
)
_XN = (_XX - 0.5 * (W - 1)) / (0.5 * W)
_YN = (_YY - 0.5 * (H - 1)) / (0.5 * H)


def _jacobian_det(flow_pair):
    df_dy, df_dx = np.gradient(flow_pair, axis=(1, 2))
    ux, uy = df_dx[0], df_dy[0]
    vx, vy = df_dx[1], df_dy[1]
    return (1.0 - ux) * (1.0 - vy) - uy * vx


def _contour_radius(phi, rx, ry, sulcus_d, sulcus_w, ant_d, c2, p2, c3, p3):
    ell = (rx * ry) / np.sqrt((ry * np.cos(phi)) ** 2 + (rx * np.sin(phi)) ** 2)
    d_post = np.arctan2(np.sin(phi - 0.5 * np.pi), np.cos(phi - 0.5 * np.pi))
    d_ant = np.arctan2(np.sin(phi + 0.5 * np.pi), np.cos(phi + 0.5 * np.pi))
    mod = (
        1.0
        - sulcus_d * np.exp(-0.5 * (d_post / sulcus_w) ** 2)
        - ant_d * np.exp(-0.5 * (d_ant / 0.55) ** 2)
        + c2 * np.cos(2.0 * phi + p2)
        + c3 * np.cos(3.0 * phi + p3)
    )
    return ell * np.clip(mod, 0.55, 1.35)


def _eval_material_sdf(X, Y, params):
    cx, cy, rx, ry, rot, sulcus_d, sulcus_w, ant_d, c2, p2, c3, p3 = params
    dx = X - cx
    dy = Y - cy
    cr, sr = math.cos(rot), math.sin(rot)
    lx = cr * dx + sr * dy
    ly = -sr * dx + cr * dy

    thetas = np.linspace(-np.pi, np.pi, 360, endpoint=False, dtype=np.float64)
    rad_c = _contour_radius(thetas, rx, ry, sulcus_d, sulcus_w, ant_d, c2, p2, c3, p3)
    pts = np.stack([rad_c * np.cos(thetas), rad_c * np.sin(thetas)], axis=1)
    tree = cKDTree(pts)

    q = np.stack([lx.ravel(), ly.ravel()], axis=1)
    dist, _ = tree.query(q, workers=1)
    dist = dist.reshape(X.shape)

    phi = np.arctan2(ly, lx)
    r_eval = _contour_radius(phi, rx, ry, sulcus_d, sulcus_w, ant_d, c2, p2, c3, p3)
    r_pt = np.hypot(lx, ly)
    sign = np.where(r_pt <= r_eval, 1.0, -1.0)
    return (sign * dist).astype(np.float32)


def _sample_shape_trajectory(rng, T, spec):
    cx0 = rng.uniform(43.0, 53.0)
    cy0 = rng.uniform(35.0, 44.0)
    rx0 = rng.uniform(18.5, 22.5)
    ry0 = rng.uniform(14.0, 17.0)
    rot0 = rng.uniform(-0.22, 0.22)
    sulcus0 = spec["sulcus_depth"] * rng.uniform(0.85, 1.15)
    sulcus_w = rng.uniform(0.32, 0.44)
    ant0 = rng.uniform(0.04, 0.11)
    c2_0 = rng.uniform(-0.045, 0.045)
    p2 = rng.uniform(0.0, 2.0 * np.pi)
    c3_0 = rng.uniform(-0.035, 0.035)
    p3 = rng.uniform(0.0, 2.0 * np.pi)

    ev = spec["shape_evol"]
    vcx = rng.uniform(-0.22, 0.22) * ev
    vcy = rng.uniform(-0.18, 0.18) * ev
    vrx = rng.uniform(-0.24, 0.24) * ev
    vry = rng.uniform(-0.20, 0.20) * ev
    vrot = rng.uniform(-0.015, 0.015) * ev
    vsul = rng.uniform(-0.008, 0.010) * ev
    vc2 = rng.uniform(-0.004, 0.004) * ev
    vc3 = rng.uniform(-0.004, 0.004) * ev

    traj = []
    for t in range(T):
        s = t - 0.5 * (T - 1)
        curve = math.sin(0.35 * t) * 0.4 * ev
        cx = cx0 + vcx * s
        cy = cy0 + vcy * s
        rx = np.clip(rx0 + vrx * s + 0.35 * curve, 15.5, 24.5)
        ry = np.clip(ry0 + vry * s - 0.25 * curve, 12.0, 19.0)
        rot = rot0 + vrot * s
        sul = float(np.clip(sulcus0 + vsul * s + 0.012 * curve, 0.03, 0.30))
        ant = float(np.clip(ant0 + 0.004 * s, 0.02, 0.14))
        c2 = float(np.clip(c2_0 + vc2 * s, -0.07, 0.07))
        c3 = float(np.clip(c3_0 + vc3 * s, -0.06, 0.06))
        traj.append((cx, cy, rx, ry, rot, sul, sulcus_w, ant, c2, p2, c3, p3))
    return traj


def _sample_motion_params(rng, spec):
    ms = spec["motion_scale"]
    return {
        "tx_a": rng.uniform(0.7, 1.45) * ms,
        "ty_a": rng.uniform(0.5, 1.05) * ms,
        "ph_tx": rng.uniform(0.0, 2.0 * np.pi),
        "ph_ty": rng.uniform(0.0, 2.0 * np.pi),
        "om_t": rng.uniform(0.45, 0.85),
        "dth_a": rng.uniform(0.012, 0.024) * ms,
        "ph_th": rng.uniform(0.0, 2.0 * np.pi),
        "sx_a": rng.uniform(0.010, 0.022) * ms,
        "ph_s": rng.uniform(0.0, 2.0 * np.pi),
        "flx_u": rng.uniform(-0.48, 0.48) * ms,
        "flx_v": rng.uniform(-0.38, 0.38) * ms,
        "cx_ref": 48.0 + rng.uniform(-5.0, 5.0),
        "cy_ref": 40.0 + rng.uniform(-4.0, 4.0),
        "x_tip0": 48.0 + rng.uniform(-7.0, 7.0),
        "y_tip0": 56.0 + rng.uniform(-3.0, 4.0),
        "sig_x": rng.uniform(12.5, 15.5),
        "sig_y": rng.uniform(10.5, 13.5),
        "ph_ind": rng.uniform(0.0, 2.0 * np.pi),
        "ph_fas": rng.uniform(0.0, 2.0 * np.pi),
    }


def _generate_step_flow(rng, spec, mp, Z_prev, k, T):
    om = mp["om_t"]
    tx = mp["tx_a"] * math.sin(mp["ph_tx"] + om * k) + rng.uniform(-0.18, 0.18)
    ty = mp["ty_a"] * math.cos(mp["ph_ty"] + 0.9 * om * k) + rng.uniform(-0.14, 0.14)
    dtheta = mp["dth_a"] * math.sin(mp["ph_th"] + 0.75 * om * k)
    sx = mp["sx_a"] * math.sin(mp["ph_s"] + 0.8 * om * k)
    sy = -0.75 * sx
    flex_u = mp["flx_u"] * math.cos(mp["ph_th"] + 0.65 * k)
    flex_v = mp["flx_v"] * math.sin(mp["ph_s"] + 0.65 * k)

    dx = _XX - mp["cx_ref"]
    dy = _YY - mp["cy_ref"]

    u_glob = tx + (math.cos(dtheta) - 1.0) * dx - math.sin(dtheta) * dy + sx * dx + flex_u * (_YN ** 2 - 0.33)
    v_glob = ty + math.sin(dtheta) * dx + (math.cos(dtheta) - 1.0) * dy + sy * dy + flex_v * (_XN ** 2 - 0.33)

    # Smoothly evolving localized non-polynomial posterior probe-tip indentation with lateral bulging
    x_tip = mp["x_tip0"] + 4.5 * math.sin(mp["ph_ind"] + 0.45 * k)
    y_tip = mp["y_tip0"] + 2.0 * math.cos(mp["ph_ind"] + 0.35 * k)
    sig_x = mp["sig_x"]
    sig_y = mp["sig_y"]
    a_ind = spec["indent_amp"] * (0.45 + 0.55 * math.sin(mp["ph_ind"] + 0.62 * k))
    gx = (_XX - x_tip) / sig_x
    gy = (_YY - y_tip) / sig_y
    gauss_tip = np.exp(-0.5 * (gx ** 2 + gy ** 2)).astype(np.float32)
    v_ind = -a_ind * gauss_tip
    u_ind = 0.62 * a_ind * (sig_x / sig_y) * gx * gauss_tip

    # Smooth differential shear/sliding across exterior periprostatic fascia
    g_ext = expit((-Z_prev - 3.8) / 2.8).astype(np.float32)
    env_f = np.exp(-0.5 * ((_XN * 0.85) ** 2 + (_YN * 0.85) ** 2)).astype(np.float32)
    a_fx = spec["fascia_amp"] * 0.85 * math.sin(mp["ph_fas"] + 0.58 * k)
    a_fy = spec["fascia_amp"] * 0.60 * math.cos(mp["ph_fas"] + 0.52 * k)
    u_fas = a_fx * g_ext * env_f
    v_fas = a_fy * g_ext * env_f

    u_nonrigid = u_ind + u_fas
    v_nonrigid = v_ind + v_fas

    scale = 1.0
    for _ in range(12):
        flow_pair = np.stack([u_glob + scale * u_nonrigid, v_glob + scale * v_nonrigid], axis=0).astype(np.float32)
        det = _jacobian_det(flow_pair)
        if det.min() >= 0.68 and det.max() <= 1.38 and np.abs(flow_pair).max() <= 18.0:
            break
        scale *= 0.82
    else:
        flow_pair = np.stack([u_glob, v_glob], axis=0).astype(np.float32)
        det = _jacobian_det(flow_pair)
        if det.min() < 0.68 or det.max() > 1.38:
            flow_pair *= 0.5
    return flow_pair.astype(np.float32)


def _compute_base_features(images, rng, t_shift, shift_sign, spec):
    T = images.shape[0]
    feats = np.empty((T, 12, H, W), dtype=np.float32)
    # 12 well-conditioned single-frame encoder activations spanning persistent
    # spatial bias, smooth drift, abrupt mid-sweep jumps, directional flip-asymmetric
    # modes, and high-frequency speckle flicker.
    u = (_XN * 2.2).astype(np.float32)
    v = (_YN * 2.2).astype(np.float32)
    ch0 = np.ones((H, W), dtype=np.float32)
    ch1 = (1.6 * u).astype(np.float32)
    ch2 = (1.6 * v).astype(np.float32)

    # Smooth frame-dependent drift & abrupt mid-sweep jump latent encoder states
    drift_a = np.linspace(-1.2, 1.2, T, dtype=np.float32) + rng.normal(0.0, 0.30, size=T).astype(np.float32)
    drift_b = np.sin(np.linspace(0.0, 2.2 * np.pi, T, dtype=np.float32) + rng.uniform(0, 6.28))
    jump_vec = np.where(np.arange(T) >= t_shift, shift_sign * 1.5, -shift_sign * 0.8).astype(np.float32)
    jump_vec = jump_vec + rng.normal(0.0, 0.25, size=T).astype(np.float32)

    for t in range(T):
        im = images[t]
        g12 = ndimage.gaussian_filter(im, sigma=1.2, mode="nearest")
        hf = im - g12

        # Temporally-varying smooth latent encoder activations (independent of Z)
        f3 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=5.0)
        f3 = 1.6 * f3 / (f3.std() + 1e-6) + 0.65 * drift_a[t]
        f4 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=5.0)
        f4 = 1.6 * f4 / (f4.std() + 1e-6) + 0.65 * drift_b[t]
        f5 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=5.0)
        f5 = 1.5 * f5 / (f5.std() + 1e-6) + 1.15 * jump_vec[t]
        f6 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=4.0)
        f6 = 1.7 * f6 / (f6.std() + 1e-6)
        f7 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=4.0)
        f7 = 1.7 * f7 / (f7.std() + 1e-6)
        f8 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=3.5)
        f8 = 1.7 * f8 / (f8.std() + 1e-6)
        f9 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=3.5)
        f9 = 1.7 * f9 / (f9.std() + 1e-6)
        f10 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=3.0)
        f10 = 1.7 * f10 / (f10.std() + 1e-6)

        f0 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=4.0)
        f0 = 1.4 * f0 / (f0.std() + 1e-6) + 0.85 * ch0
        f1 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=4.0)
        f1 = 1.4 * f1 / (f1.std() + 1e-6) + 0.85 * ch1
        f2 = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=4.0)
        f2 = 1.4 * f2 / (f2.std() + 1e-6) + 0.85 * ch2

        feats[t, 0] = f0
        feats[t, 1] = f1
        feats[t, 2] = f2
        feats[t, 3] = f3
        feats[t, 4] = f4
        feats[t, 5] = f5
        feats[t, 6] = f6
        feats[t, 7] = f7
        feats[t, 8] = f8
        feats[t, 9] = f9
        feats[t, 10] = f10
        feats[t, 11] = np.clip(hf / 0.025, -3.5, 3.5)
    return feats


def _sample_scanner_config(rng, spec):
    # Random orthogonal 12x12 mixing matrix -> zero fixed channel semantics
    A = rng.normal(size=(12, 12))
    Q, R = np.linalg.qr(A)
    Q = (Q * np.sign(np.diag(R))).astype(np.float32)

    # True residual weights in raw feature basis (12 base + 12 acoustic-gated)
    w_base = np.zeros(12, dtype=np.float32)
    w_base[0] = rng.uniform(-0.65, 0.65)
    w_base[1] = rng.uniform(-0.48, 0.48) * spec["asym_scale"]
    w_base[2] = rng.uniform(-0.42, 0.42)
    w_base[3] = rng.uniform(-0.38, 0.38) * spec["asym_scale"]
    w_base[4] = rng.uniform(-0.35, 0.35)
    w_base[5] = rng.uniform(-0.55, 0.55)  # smooth drift + flicker
    w_base[6] = rng.uniform(-0.55, 0.55)  # smooth drift + flicker
    w_base[7] = rng.uniform(-0.62, 0.62)  # abrupt mid-sweep jump!
    w_base[8] = rng.uniform(-0.52, 0.52) * spec["asym_scale"]
    w_base[9] = rng.uniform(-0.48, 0.48)  # fine speckle flicker
    w_base[10] = rng.uniform(-0.40, 0.40) * spec["asym_scale"]
    w_base[11] = rng.uniform(-0.35, 0.35)

    gs = spec["gate_bias_scale"]
    w_gate = np.zeros(12, dtype=np.float32)
    w_gate[0] = rng.uniform(-0.72, 0.72) * gs
    w_gate[1] = rng.uniform(-0.38, 0.38) * gs * spec["asym_scale"]
    w_gate[2] = rng.uniform(-0.34, 0.34) * gs
    w_gate[3] = rng.uniform(-0.30, 0.30) * gs * spec["asym_scale"]
    w_gate[4] = rng.uniform(-0.28, 0.28) * gs
    w_gate[5] = rng.uniform(-0.44, 0.44) * gs
    w_gate[6] = rng.uniform(-0.44, 0.44) * gs
    w_gate[7] = rng.uniform(-0.48, 0.48) * gs
    w_gate[8] = rng.uniform(-0.42, 0.42) * gs * spec["asym_scale"]
    w_gate[9] = rng.uniform(-0.38, 0.38) * gs
    w_gate[10] = rng.uniform(-0.34, 0.34) * gs * spec["asym_scale"]
    w_gate[11] = rng.uniform(-0.28, 0.28) * gs

    # Rotate into mixed feature coordinates
    w_true = np.concatenate([Q @ w_base, Q @ w_gate], axis=0).astype(np.float32)
    w_true = np.clip(w_true, -3.5, 3.5)

    # Indices of directional flip-asymmetric raw channels: u, u*v, f8, dI/dx
    asym_mask_raw = np.zeros(12, dtype=np.float32)
    asym_mask_raw[[1, 3, 8, 10]] = 1.0
    w_asym = np.concatenate([
        Q @ (w_base * asym_mask_raw),
        Q @ (w_gate * asym_mask_raw),
    ], axis=0).astype(np.float32)
    alpha_flip = float(rng.uniform(0.55, 1.45))

    return {
        "Q": Q,
        "w_true": w_true,
        "w_asym": w_asym,
        "alpha_flip": alpha_flip,
    }


def _generate_sweep(rng, T, spec, scanner):
    shape_traj = _sample_shape_trajectory(rng, T, spec)

    # Cumulative material coordinate maps Phi_t: image(t) -> material(0)
    Phi_x = np.empty((T, H, W), dtype=np.float32)
    Phi_y = np.empty((T, H, W), dtype=np.float32)
    true_flow = np.empty((T - 1, 2, H, W), dtype=np.float32)
    Z = np.empty((T, H, W), dtype=np.float32)

    Phi_x[0] = _XX
    Phi_y[0] = _YY
    Z[0] = _eval_material_sdf(Phi_x[0], Phi_y[0], shape_traj[0])
    mp = _sample_motion_params(rng, spec)

    for k in range(T - 1):
        fl = _generate_step_flow(rng, spec, mp, Z[k], k, T)
        true_flow[k] = fl
        sx = np.clip(_XX - fl[0], 0.0, W - 1.0)
        sy = np.clip(_YY - fl[1], 0.0, H - 1.0)
        coords = np.stack([sy, sx], axis=0)
        Phi_x[k + 1] = ndimage.map_coordinates(Phi_x[k], coords, order=1, mode="nearest")
        Phi_y[k + 1] = ndimage.map_coordinates(Phi_y[k], coords, order=1, mode="nearest")
        Z[k + 1] = _eval_material_sdf(Phi_x[k + 1], Phi_y[k + 1], shape_traj[k + 1])

    # 3D volumetric complex scattering speckle + smooth material stroma texture
    pad = 24
    Nz = int(math.ceil(T * spec["elev_step"])) + 8
    raw_re = rng.normal(size=(Nz, H + 2 * pad, W + 2 * pad)).astype(np.float32)
    raw_im = rng.normal(size=(Nz, H + 2 * pad, W + 2 * pad)).astype(np.float32)
    sig_z = 2.25
    sig_y = 0.86
    sig_x = 1.12
    f_re = ndimage.gaussian_filter(raw_re, sigma=(sig_z, sig_y, sig_x), mode="nearest")
    f_im = ndimage.gaussian_filter(raw_im, sigma=(sig_z, sig_y, sig_x), mode="nearest")
    stroma_vol = ndimage.gaussian_filter(
        rng.normal(size=(Nz, H + 2 * pad, W + 2 * pad)).astype(np.float32),
        sigma=(3.0, 5.5, 6.5),
        mode="nearest",
    )
    stroma_vol = stroma_vol / (stroma_vol.std() + 1e-6)

    # Probe-stationary near-field ring-down clutter anchored in sensor coords (x, y)
    ring_phase = rng.uniform(0.0, 2.0 * np.pi)
    ring_freq = rng.uniform(0.65, 1.05)
    near_env = np.exp(-((H - 1.0 - _YY) / rng.uniform(9.0, 14.0)) ** 2)
    ring_bands = 0.5 + 0.5 * np.cos(ring_freq * (H - 1.0 - _YY) + ring_phase + 0.08 * (_XX - 0.5 * W))
    streak_prof = ndimage.gaussian_filter1d(rng.normal(size=W).astype(np.float32), sigma=2.2)
    streak_prof = (streak_prof - streak_prof.min()) / (np.ptp(streak_prof) + 1e-6)
    clutter_static = spec["ringdown_amp"] * (
        0.72 * near_env * ring_bands
        + 0.28 * np.exp(-((H - 1.0 - _YY) / 22.0)) * streak_prof[None, :]
    ).astype(np.float32)

    # Exterior double-echo angular sector & standoff
    rev_angle = rng.uniform(-np.pi, np.pi)
    rev_width = rng.uniform(0.65, 1.15)
    rev_dist = rng.uniform(4.8, 7.2)
    rev_w = rng.uniform(1.1, 1.6)

    # Moving deep acoustic shadows (1 or 2 cones)
    n_shad = 2 if spec["shadow_depth"] > 0.55 else 1
    shadows = []
    for _ in range(n_shad):
        sx0 = rng.uniform(22.0, W - 22.0)
        svx = rng.uniform(-2.2, 2.2)
        sy0 = rng.uniform(10.0, 32.0)
        sw = rng.uniform(7.0, 12.5)
        slope = rng.uniform(-0.18, 0.18)
        shadows.append((sx0, svx, sy0, sw, slope))

    # Abrupt mid-sweep acoustic coupling / gain shift
    t_shift = int(rng.integers(3, max(4, T - 3)))
    shift_sign = 1.0 if rng.random() > 0.5 else -1.0
    gain_drift_slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.012, 0.026)
    z0_elev = 2.5

    images = np.empty((T, H, W), dtype=np.float32)
    for t in range(T):
        zt = z0_elev + t * spec["elev_step"]
        zi = int(math.floor(zt))
        zf = zt - zi
        z1 = min(zi + 1, Nz - 1)
        px = np.clip(Phi_x[t] + pad, 0.0, W + 2 * pad - 1.0)
        py = np.clip(Phi_y[t] + pad, 0.0, H + 2 * pad - 1.0)
        coords2 = np.stack([py, px], axis=0)

        re0 = ndimage.map_coordinates(f_re[zi], coords2, order=1, mode="nearest")
        re1 = ndimage.map_coordinates(f_re[z1], coords2, order=1, mode="nearest")
        im0 = ndimage.map_coordinates(f_im[zi], coords2, order=1, mode="nearest")
        im1 = ndimage.map_coordinates(f_im[z1], coords2, order=1, mode="nearest")
        st0 = ndimage.map_coordinates(stroma_vol[zi], coords2, order=1, mode="nearest")
        st1 = ndimage.map_coordinates(stroma_vol[z1], coords2, order=1, mode="nearest")

        re_t = (1.0 - zf) * re0 + zf * re1
        im_t = (1.0 - zf) * im0 + zf * im1
        st_t = (1.0 - zf) * st0 + zf * st1

        amp = np.hypot(re_t, im_t)
        amp = amp / (float(amp.mean()) + 1e-6)

        zt_img = Z[t]
        # Hypoechoic gland interior vs slightly brighter periprostatic tissue
        # (realistic log-compressed B-mode contrast around ~0.35)
        inside = expit(zt_img / 1.15).astype(np.float32)
        base_echo = (0.44 - 0.14 * inside + 0.08 * st_t).clip(0.08, 0.90)
        # Bright narrow true capsule at Z = 0
        capsule = 0.44 * np.exp(-0.5 * (zt_img / 1.05) ** 2).astype(np.float32)
        # Locally stronger parallel exterior double-echo outside gland (Z < 0)
        cx_t, cy_t = shape_traj[t][0], shape_traj[t][1]
        ang = np.arctan2(Phi_y[t] - cy_t, Phi_x[t] - cx_t)
        dang = np.arctan2(np.sin(ang - rev_angle), np.cos(ang - rev_angle))
        sec = np.exp(-0.5 * (dang / rev_width) ** 2).astype(np.float32)
        double_echo = spec["reverb_amp"] * sec * np.exp(-0.5 * ((zt_img + rev_dist) / rev_w) ** 2).astype(np.float32)

        refl = base_echo + capsule + double_echo
        speck_env = refl * (0.28 + 0.72 * amp)
        bmode = np.log1p(4.0 * np.maximum(speck_env, 0.0)) / math.log1p(4.0 * 1.65)

        # Depth attenuation + smooth gain drift + abrupt mid-sweep coupling shift
        att = np.exp(-spec["att_y"] * (_YY / float(H))).astype(np.float32)
        g_t = 1.0 + gain_drift_slope * (t - 0.5 * (T - 1))
        if t >= t_shift:
            g_t *= 1.0 + shift_sign * spec["shift_amp"]
        bmode = bmode * att * g_t
        if t >= t_shift:
            bmode = bmode + shift_sign * 0.35 * spec["shift_amp"]

        # Moving deep acoustic shadows
        shad_mult = np.ones((H, W), dtype=np.float32)
        for sx0, svx, sy0, sw, slope in shadows:
            xc = sx0 + svx * (t - 0.5 * (T - 1)) + slope * np.maximum(_YY - sy0, 0.0)
            w_eff = sw + 0.08 * np.maximum(_YY - sy0, 0.0)
            below = expit((_YY - sy0) / 3.0)
            cone = below * np.exp(-0.5 * ((_XX - xc) / w_eff) ** 2)
            shad_mult *= (1.0 - spec["shadow_depth"] * cone)
        bmode = bmode * shad_mult

        # Probe-stationary near-field ring-down clutter in sensor coordinates (x, y)
        bmode = bmode + clutter_static
        # Electronic noise & clipping
        bmode = bmode + rng.normal(0.0, 0.42 * spec["noise_elec"], size=(H, W)).astype(np.float32)
        images[t] = np.clip(bmode, 0.0, 1.0).astype(np.float32)

    # Frozen 2D output-head features (single-frame basis mixed by case-specific orthogonal Q)
    F_raw = _compute_base_features(images, rng, t_shift, shift_sign, spec)
    F_clean = np.einsum("dc,tchw->tdhw", scanner["Q"], F_raw).astype(np.float32)
    features = (F_clean + rng.normal(0.0, 0.015, size=F_clean.shape)).astype(np.float32)

    # Exact 24-channel acoustic-gated systematic error of teacher
    with torch.no_grad():
        phi_clean = expand_features(
            torch.from_numpy(images),
            torch.from_numpy(F_clean),
        ).numpy()

    sys_err = -np.einsum("tchw,c->thw", phi_clean, scanner["w_true"]).astype(np.float32)
    asym_err = -np.einsum("tchw,c->thw", phi_clean, scanner["w_asym"]).astype(np.float32)
    sym_err = sys_err - asym_err

    # Realistic spatially correlated decoder noise (keeps deployment ceilings binding with 15-24% headroom)
    eps_t = np.empty((T, H, W), dtype=np.float32)
    eps_r = np.empty((T, H, W), dtype=np.float32)
    for t in range(T):
        nt = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=2.1)
        nr = ndimage.gaussian_filter(rng.normal(size=(H, W)).astype(np.float32), sigma=2.4)
        eps_t[t] = 0.118 * (nt / (nt.std() + 1e-6))
        eps_r[t] = 0.135 * (nr / (nr.std() + 1e-6))

    teacher = (Z + sym_err + asym_err + eps_t).astype(np.float32)
    restored = (Z + sym_err - scanner["alpha_flip"] * asym_err + eps_r).astype(np.float32)
    flipped = np.flip(restored, axis=-1).copy()

    return {
        "images": np.ascontiguousarray(images, dtype=np.float32),
        "teacher": np.ascontiguousarray(teacher, dtype=np.float32),
        "flipped": np.ascontiguousarray(flipped, dtype=np.float32),
        "restored": np.ascontiguousarray(restored, dtype=np.float32),
        "features": np.ascontiguousarray(features, dtype=np.float32),
        "true_flow": np.ascontiguousarray(true_flow, dtype=np.float32),
        "Z": np.ascontiguousarray(Z, dtype=np.float32),
    }


def generate_case(regime_idx, case_idx, base_seed=20260417):
    spec = REGIME_SPECS[regime_idx]
    seed = base_seed + 1009 * regime_idx + 37 * case_idx
    rng = np.random.default_rng(seed)
    scanner = _sample_scanner_config(rng, spec)
    cal = _generate_sweep(rng, T_CAL, spec, scanner)
    dep = _generate_sweep(rng, T_DEP, spec, scanner)
    return {
        "regime_idx": regime_idx,
        "regime_name": spec["name"],
        "case_idx": case_idx,
        "cal": cal,
        "dep": dep,
    }
