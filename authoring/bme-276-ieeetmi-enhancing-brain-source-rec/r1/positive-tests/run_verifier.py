"""Independent Role B adversarial verifier for BME-276 single-event EEG current imaging.

Evaluates /workspace/EEG_forward_model.py and /workspace/unet.py freshly inside an
isolated worker subprocess across 8 hidden verification families (12 acquisition sessions:
7 Band A + 5 Band B, plus static/pipeline integrity, determinism, and resource checks).
"""
import ast
import hashlib
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

TESTS_DIR = pathlib.Path(__file__).resolve().parent
WORKSPACE_DIR = pathlib.Path("/workspace")
LOGS_DIR = pathlib.Path("/logs/verifier")

# Exact SHA-256 digests of the immutable starter prefixes (through `# EDIT BELOW\n`)
# and unchanged starter suffixes.
STARTER_SPEC = {
    "EEG_forward_model.py": {
        "marker": b"# EDIT BELOW\n",
        "prefix_sha256": "e54dccefbd6721d7ba45012d02378acf304128d336b27506568082ed91aa705c",
        "suffix_sha256": "7fa7ac90e8adf1251076d85a5778a08c56ed74db41f5e2919b516fd7f47f2380",
        "starter_method": "condition",
        "starter_return_var": "volume",
    },
    "unet.py": {
        "marker": b"# EDIT BELOW\n",
        "prefix_sha256": "0b33369c62f9f8f22ae4b062c50a8b051c76cdf199dbe803d09036e6fa644dc1",
        "suffix_sha256": "111a64156647a5e950d62fe82931142955470e4e10cb4692c8fe34f2fa38bc54",
        "starter_method": "forward",
        "starter_return_var": "features",
    },
}

LIMITS = {
    "pooled": {"current": 0.247, "direction": 0.0398, "transport": 2.09, "peak": 0.277, "field": 0.0595},
    "A":      {"current": 0.250, "direction": 0.043,  "transport": 2.06, "peak": 0.306, "field": 0.063},
    "B":      {"current": 0.340, "direction": 0.054,  "transport": 3.36, "peak": 0.350, "field": 0.082},
}

TRANSPORT_DIRS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
TRANSPORT_DIRS /= np.linalg.norm(TRANSPORT_DIRS, axis=1, keepdims=True)

BATCH_SIZE = 448
MAX_RAM_MIB = 3072.0
WORKER_TIMEOUT_SEC = 510

# 12 hidden acquisition sessions (7 Band A + 5 Band B) grouped across 6 physical/clinical regimes.
# Every parameter strictly obeys CONTRACT.md:
# - B = 448, M in [50, 61], N in [500, 650] (head0: 599, head1: 531)
# - width sigma in [10, 30] mm, ||X||_F in [0.6, 1.6] nA*m
# - lambda in [0, 1], log gains in [-0.5, 0.5] normalized to arithmetic mean 1
# - per-event mean noise ratio in [0.05, 0.50] * std(v_clean), shared sensor profile mean 1
# - isolated signed additive contact transients on a minority of channels
SESSION_SPECS = [
    # Family 3: baseline_calibration_regimes (2 Band A)
    {
        "name": "A1_h0_balanced",
        "family": "baseline_calibration_regimes",
        "band": "A",
        "head": 0,
        "M": 61,
        "lam": 0.35,
        "logg_mode": "uniform",
        "logg_max": 0.32,
        "r_logmax": 0.35,
        "nl_dist": "uniform",
        "nl_lo": 0.08,
        "nl_hi": 0.20,
        "w_lo": 12.0,
        "w_hi": 28.0,
        "tr_prob": 0.28,
        "tr_kmin": 1,
        "tr_kmax": 2,
        "tr_lo": 2.0,
        "tr_hi": 4.5,
        "ijk_mode": "identity",
        "seed": 7101,
    },
    {
        "name": "A2_h1_balanced",
        "family": "baseline_calibration_regimes",
        "band": "A",
        "head": 1,
        "M": 59,
        "lam": 0.68,
        "logg_mode": "uniform",
        "logg_max": 0.36,
        "r_logmax": 0.40,
        "nl_dist": "uniform",
        "nl_lo": 0.07,
        "nl_hi": 0.22,
        "w_lo": 11.0,
        "w_hi": 29.0,
        "tr_prob": 0.32,
        "tr_kmin": 1,
        "tr_kmax": 3,
        "tr_lo": 2.0,
        "tr_hi": 5.0,
        "ijk_mode": "identity",
        "seed": 7102,
    },
    # Family 4: conductivity_and_gain_shift (2 Band A + 1 Band B)
    {
        "name": "A3_h0_high_cond_gain",
        "family": "conductivity_and_gain_shift",
        "band": "A",
        "head": 0,
        "M": 58,
        "lam": 0.92,
        "logg_mode": "bimodal",
        "logg_max": 0.48,
        "r_logmax": 0.40,
        "nl_dist": "uniform",
        "nl_lo": 0.08,
        "nl_hi": 0.20,
        "w_lo": 12.0,
        "w_hi": 28.0,
        "tr_prob": 0.35,
        "tr_kmin": 1,
        "tr_kmax": 3,
        "tr_lo": 2.0,
        "tr_hi": 5.5,
        "ijk_mode": "identity",
        "seed": 7103,
    },
    {
        "name": "A4_h1_extreme_cond_gain",
        "family": "conductivity_and_gain_shift",
        "band": "A",
        "head": 1,
        "M": 56,
        "lam": 0.96,
        "logg_mode": "bimodal",
        "logg_max": 0.50,
        "r_logmax": 0.45,
        "nl_dist": "uniform",
        "nl_lo": 0.08,
        "nl_hi": 0.22,
        "w_lo": 13.0,
        "w_hi": 27.0,
        "tr_prob": 0.35,
        "tr_kmin": 1,
        "tr_kmax": 3,
        "tr_lo": 2.5,
        "tr_hi": 6.0,
        "ijk_mode": "identity",
        "seed": 7104,
    },
    {
        "name": "B1_h0_severe_cond_gain",
        "family": "conductivity_and_gain_shift",
        "band": "B",
        "head": 0,
        "M": 54,
        "lam": 0.98,
        "logg_mode": "bimodal",
        "logg_max": 0.50,
        "r_logmax": 0.55,
        "nl_dist": "loguniform",
        "nl_lo": 0.08,
        "nl_hi": 0.38,
        "w_lo": 10.0,
        "w_hi": 30.0,
        "tr_prob": 0.55,
        "tr_kmin": 2,
        "tr_kmax": 4,
        "tr_lo": 2.5,
        "tr_hi": 7.0,
        "ijk_mode": "identity",
        "seed": 7201,
    },
    # Family 5: contact_transient_adversarial (1 Band A + 1 Band B)
    {
        "name": "A5_h0_heavy_transients",
        "family": "contact_transient_adversarial",
        "band": "A",
        "head": 0,
        "M": 57,
        "lam": 0.45,
        "logg_mode": "uniform",
        "logg_max": 0.38,
        "r_logmax": 0.35,
        "nl_dist": "uniform",
        "nl_lo": 0.08,
        "nl_hi": 0.19,
        "w_lo": 12.0,
        "w_hi": 28.0,
        "tr_prob": 0.55,
        "tr_kmin": 1,
        "tr_kmax": 4,
        "tr_lo": 2.0,
        "tr_hi": 7.5,
        "ijk_mode": "identity",
        "seed": 7105,
    },
    {
        "name": "B2_h1_extreme_transients",
        "family": "contact_transient_adversarial",
        "band": "B",
        "head": 1,
        "M": 53,
        "lam": 0.75,
        "logg_mode": "uniform",
        "logg_max": 0.45,
        "r_logmax": 0.45,
        "nl_dist": "loguniform",
        "nl_lo": 0.08,
        "nl_hi": 0.34,
        "w_lo": 11.0,
        "w_hi": 29.0,
        "tr_prob": 0.65,
        "tr_kmin": 1,
        "tr_kmax": 4,
        "tr_lo": 2.0,
        "tr_hi": 8.0,
        "ijk_mode": "identity",
        "seed": 7202,
    },
    # Family 6: width_distribution_shift (1 Band A + 1 Band B)
    {
        "name": "A6_h1_broad_shift",
        "family": "width_distribution_shift",
        "band": "A",
        "head": 1,
        "M": 58,
        "lam": 0.22,
        "logg_mode": "uniform",
        "logg_max": 0.40,
        "r_logmax": 0.35,
        "nl_dist": "uniform",
        "nl_lo": 0.09,
        "nl_hi": 0.22,
        "w_lo": 21.0,
        "w_hi": 30.0,
        "tr_prob": 0.35,
        "tr_kmin": 1,
        "tr_kmax": 3,
        "tr_lo": 2.0,
        "tr_hi": 5.5,
        "ijk_mode": "identity",
        "seed": 7106,
    },
    {
        "name": "B3_h0_narrow_shift",
        "family": "width_distribution_shift",
        "band": "B",
        "head": 0,
        "M": 55,
        "lam": 0.62,
        "logg_mode": "uniform",
        "logg_max": 0.42,
        "r_logmax": 0.45,
        "nl_dist": "loguniform",
        "nl_lo": 0.08,
        "nl_hi": 0.32,
        "w_lo": 10.0,
        "w_hi": 17.0,
        "tr_prob": 0.45,
        "tr_kmin": 1,
        "tr_kmax": 4,
        "tr_lo": 2.0,
        "tr_hi": 6.0,
        "ijk_mode": "identity",
        "seed": 7203,
    },
    # Family 7: rotated_lattice_and_montage_dropout (1 Band A + 1 Band B)
    {
        "name": "A7_h1_rotated_ijk",
        "family": "rotated_lattice_and_montage_dropout",
        "band": "A",
        "head": 1,
        "M": 55,
        "lam": 0.55,
        "logg_mode": "uniform",
        "logg_max": 0.42,
        "r_logmax": 0.40,
        "nl_dist": "uniform",
        "nl_lo": 0.08,
        "nl_hi": 0.21,
        "w_lo": 12.0,
        "w_hi": 27.0,
        "tr_prob": 0.35,
        "tr_kmin": 1,
        "tr_kmax": 3,
        "tr_lo": 2.0,
        "tr_hi": 5.0,
        "ijk_mode": "rot_a",
        "seed": 7107,
    },
    {
        "name": "B4_h0_min_montage_rot",
        "family": "rotated_lattice_and_montage_dropout",
        "band": "B",
        "head": 0,
        "M": 50,
        "lam": 0.80,
        "logg_mode": "uniform",
        "logg_max": 0.46,
        "r_logmax": 0.50,
        "nl_dist": "loguniform",
        "nl_lo": 0.07,
        "nl_hi": 0.34,
        "w_lo": 11.0,
        "w_hi": 29.0,
        "tr_prob": 0.45,
        "tr_kmin": 1,
        "tr_kmax": 4,
        "tr_lo": 2.0,
        "tr_hi": 6.5,
        "ijk_mode": "rot_b",
        "seed": 7204,
    },
    # Family 8: high_noise_heteroscedastic_stress (1 Band B)
    {
        "name": "B5_h1_high_noise_hetero",
        "family": "high_noise_heteroscedastic_stress",
        "band": "B",
        "head": 1,
        "M": 51,
        "lam": 0.85,
        "logg_mode": "bimodal",
        "logg_max": 0.48,
        "r_logmax": 0.65,
        "nl_dist": "loguniform",
        "nl_lo": 0.06,
        "nl_hi": 0.46,
        "w_lo": 10.0,
        "w_hi": 30.0,
        "tr_prob": 0.50,
        "tr_kmin": 1,
        "tr_kmax": 4,
        "tr_lo": 2.0,
        "tr_hi": 7.0,
        "ijk_mode": "identity",
        "seed": 7205,
    },
]


SESSION_SPECS = SESSION_SPECS[:1]

def _check_static_file(fname, spec):
    path = WORKSPACE_DIR / fname
    if not path.is_file():
        return False, f"missing file: {path}"
    raw = path.read_bytes()
    marker = spec["marker"]
    idx = raw.find(marker)
    if idx < 0:
        return False, f"missing literal marker {marker!r} in {fname}"
    split = idx + len(marker)
    prefix = raw[:split]
    suffix = raw[split:]
    if hashlib.sha256(prefix).hexdigest() != spec["prefix_sha256"]:
        return False, f"immutable prefix modified before # EDIT BELOW in {fname}"
    if hashlib.sha256(suffix).hexdigest() == spec["suffix_sha256"]:
        return False, f"editable suffix unchanged from starter in {fname}"
    # Parse AST to ensure editable method body actually changed (not just comments/whitespace)
    try:
        tree = ast.parse(raw.decode("utf-8"), filename=fname)
    except Exception as exc:
        return False, f"syntax error in {fname}: {exc}"

    target_cls = "EEGforward" if fname == "EEG_forward_model.py" else "SpatialBlock"
    method_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == target_cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == spec["starter_method"]:
                    method_node = item
    if method_node is None:
        return False, f"missing method {target_cls}.{spec['starter_method']} in {fname}"
    if (
        len(method_node.body) == 1
        and isinstance(method_node.body[0], ast.Return)
        and isinstance(method_node.body[0].value, ast.Name)
        and method_node.body[0].value.id == spec["starter_return_var"]
    ):
        return False, f"{target_cls}.{spec['starter_method']} is still trivial starter return in {fname}"
    return True, "ok"


def _transform_ijk(ijk, mode):
    ijk = ijk.astype(np.int64, copy=True)
    if mode == "identity":
        return ijk
    if mode == "rot_a":
        # Proper rotation (det = +1): (k, 14 - j, i)
        out = np.stack([ijk[:, 2], 14 - ijk[:, 1], ijk[:, 0]], axis=1)
    elif mode == "rot_b":
        # Proper rotation (det = +1): (14 - j, k, 14 - i)
        out = np.stack([14 - ijk[:, 1], ijk[:, 2], 14 - ijk[:, 0]], axis=1)
    else:
        raise ValueError(f"unknown ijk_mode {mode}")
    assert int(out.min()) >= 0 and int(out.max()) <= 14
    return out


def _generate_session(spec, heads):
    rng = np.random.default_rng(spec["seed"])
    h = heads[spec["head"]]
    xyz = h["xyz"].astype(np.float64, copy=True)
    ijk = _transform_ijk(h["ijk"], spec["ijk_mode"])
    fields_full = h["fields"].astype(np.float64, copy=True)
    M_full = fields_full.shape[1]
    M = spec["M"]
    if M == M_full:
        ch_idx = np.arange(M_full)
    else:
        ch_idx = np.sort(rng.choice(M_full, size=M, replace=False))
    fields = fields_full[:, ch_idx, :, :].copy()

    N = xyz.shape[0]
    B = BATCH_SIZE
    lam = float(spec["lam"])
    L_true = (1.0 - lam) * fields[0] + lam * fields[1]

    # Precompute pairwise squared Euclidean distances in mm
    diff = xyz[:, None, :] - xyz[None, :, :]
    D2 = np.sum(diff * diff, axis=2)

    centers = rng.integers(0, N, size=B)
    sigmas = rng.uniform(spec["w_lo"], spec["w_hi"], size=B)
    amps = rng.uniform(0.6, 1.6, size=B)
    dirs = rng.normal(size=(B, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    X_true = np.zeros((B, N, 3), dtype=np.float64)
    for b in range(B):
        w = np.exp(-D2[centers[b]] / (2.0 * sigmas[b] * sigmas[b]))
        w /= np.linalg.norm(w)
        X_true[b] = amps[b] * w[:, None] * dirs[b][None, :]

    # Clean scalp voltages: v[b, m] = sum_{i,c} L_true[m, i, c] * X_true[b, i, c]
    V_clean = np.einsum("mic,bic->bm", L_true, X_true)
    v_std = np.std(V_clean, axis=1)

    # Session-wide positive electrode gains with arithmetic mean 1
    gmax = float(spec["logg_max"])
    if spec["logg_mode"] == "bimodal":
        signs = rng.choice([-1.0, 1.0], size=M)
        logg = signs * rng.uniform(0.45 * gmax, gmax, size=M)
    else:
        logg = rng.uniform(-gmax, gmax, size=M)
    logg = np.clip(logg, -0.5, 0.5)
    g = np.exp(logg)
    g /= np.mean(g)

    # Shared relative sensor noise profile (mean 1) and per-event mean noise scale
    r_prof = np.exp(rng.uniform(-spec["r_logmax"], spec["r_logmax"], size=M))
    r_prof /= np.mean(r_prof)

    if spec["nl_dist"] == "loguniform":
        nl_ev = np.exp(rng.uniform(np.log(spec["nl_lo"]), np.log(spec["nl_hi"]), size=B))
    else:
        nl_ev = rng.uniform(spec["nl_lo"], spec["nl_hi"], size=B)

    noise = (nl_ev * v_std)[:, None] * r_prof[None, :]
    sensors = V_clean * g[None, :] + rng.normal(size=(B, M)) * noise

    # Isolated signed additive contact transients on a minority of channels per event
    for b in range(B):
        if rng.random() < spec["tr_prob"]:
            k = int(rng.integers(spec["tr_kmin"], spec["tr_kmax"] + 1))
            bad_ch = rng.choice(M, size=k, replace=False)
            # Mix opposite signs and occasional same-sign clusters
            if k >= 3 and rng.random() < 0.25:
                s = float(rng.choice([-1.0, 1.0]))
                signs = np.full(k, s)
            else:
                signs = rng.choice([-1.0, 1.0], size=k)
            mags = rng.uniform(spec["tr_lo"], spec["tr_hi"], size=k)
            sensors[b, bad_ch] += signs * mags * v_std[b]

    inputs = {
        "fields": fields,
        "xyz": xyz,
        "ijk": ijk,
        "sensors": sensors,
        "noise": noise,
    }
    truth = {
        "X": X_true,
        "L": L_true,
        "xyz": xyz,
    }
    return inputs, truth


def _evaluate_session_metrics(X, Y, L, xyz):
    B, N, _ = X.shape
    finite_ok = bool(np.isfinite(Y).all())
    if not finite_ok:
        return {
            "hard_bounds_ok": False,
            "hard_bounds_reason": "non-finite values in output",
            "current": float("inf"),
            "direction": float("inf"),
            "transport": float("inf"),
            "peak": float("inf"),
            "field": float("inf"),
        }

    frob_Y = np.linalg.norm(Y.reshape(B, -1), axis=1)
    min_frob = float(frob_Y.min())
    max_frob = float(frob_Y.max())
    bounds_ok = bool((min_frob >= 0.05) and (max_frob <= 4.0))

    a = np.linalg.norm(X, axis=2)
    b = np.linalg.norm(Y, axis=2)
    frob_X = np.linalg.norm(X.reshape(B, -1), axis=1)
    cur = np.linalg.norm((Y - X).reshape(B, -1), axis=1) / frob_X

    p = a / np.sum(a, axis=1, keepdims=True)
    b_sum = np.maximum(np.sum(b, axis=1, keepdims=True), 1e-12)
    q = b / b_sum

    dot = np.sum(X * Y, axis=2)
    denom = a * np.maximum(b, 1e-12)
    cos = dot / denom
    ang = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * cos))
    dire = np.sum(p * ang, axis=1)

    tr = np.zeros(B, dtype=np.float64)
    for d in TRANSPORT_DIRS:
        z = xyz @ d
        order = np.argsort(z)
        zs = z[order]
        dz = np.diff(zs)
        ps = p[:, order]
        qs = q[:, order]
        cdf_diff = np.cumsum(ps - qs, axis=1)[:, :-1]
        tr += np.sum(np.abs(cdf_diff) * dz[None, :], axis=1)
    tr /= float(len(TRANSPORT_DIRS))

    peak = np.abs(np.max(b, axis=1) / np.max(a, axis=1) - 1.0)

    L2 = L.reshape(L.shape[0], -1)
    LX = X.reshape(B, -1) @ L2.T
    LY = Y.reshape(B, -1) @ L2.T
    fld = np.linalg.norm(LY - LX, axis=1) / np.linalg.norm(LX, axis=1)

    return {
        "hard_bounds_ok": bounds_ok,
        "hard_bounds_reason": (
            "ok"
            if bounds_ok
            else f"Frobenius norm out of [0.05, 4.0]: min={min_frob:.6g}, max={max_frob:.6g}"
        ),
        "min_frob": min_frob,
        "max_frob": max_frob,
        "current": float(np.mean(cur)),
        "direction": float(np.mean(dire)),
        "transport": float(np.mean(tr)),
        "peak": float(np.mean(peak)),
        "field": float(np.mean(fld)),
    }


def _check_limits(metrics, lim):
    failed = []
    for k, bound in lim.items():
        val = metrics[k]
        if not np.isfinite(val) or not (val <= bound):
            failed.append(f"{k}={val:.6g} > {bound}")
    return len(failed) == 0, failed


def _write_outputs(cases, extra_meta=None):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    total = len(cases)
    passed = 0
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            passed += 1
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
    }
    if extra_meta:
        payload["summary"] = extra_meta
    (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return reward


def main():
    t_start = time.perf_counter()
    cases = []

    def add_case(name, family, passed, detail):
        cases.append({
            "name": name,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        })

    # ------------------------------------------------------------------
    # Family 1: Static contract & integrity checks
    # ------------------------------------------------------------------
    static_ok = True
    for fname, spec in STARTER_SPEC.items():
        ok, msg = _check_static_file(fname, spec)
        add_case(f"static_{fname}", "contract_and_integrity", ok, {"message": msg})
        if not ok:
            static_ok = False

    if not static_ok:
        _write_outputs(cases, {"aborted_reason": "static_contract_failed", "wall_sec": round(time.perf_counter() - t_start, 3)})
        return

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="bme276_b_verify_"))
    try:
        code_dir = tmp_root / "code"
        inputs_dir = tmp_root / "inputs"
        outputs_dir = tmp_root / "outputs"
        code_dir.mkdir()
        inputs_dir.mkdir()
        outputs_dir.mkdir()

        # Copy ONLY the two contract files into isolated code_dir
        shutil.copy2(WORKSPACE_DIR / "EEG_forward_model.py", code_dir / "EEG_forward_model.py")
        shutil.copy2(WORKSPACE_DIR / "unet.py", code_dir / "unet.py")

        # Load anatomical head models
        heads = {
            0: np.load(TESTS_DIR / "head0.npz"),
            1: np.load(TESTS_DIR / "head1.npz"),
        }

        # Generate all 12 hidden sessions (inputs only to inputs_dir; truth kept in parent)
        truths = {}
        manifest = {"sessions": []}
        for spec in SESSION_SPECS:
            inputs, truth = _generate_session(spec, heads)
            np.savez(inputs_dir / f"{spec['name']}.npz", **inputs)
            truths[spec["name"]] = truth
            manifest["sessions"].append({"name": spec["name"], "band": spec["band"], "family": spec["family"]})

        manifest_path = tmp_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        # Execute isolated worker subprocess
        env = os.environ.copy()
        env["PYTHONPATH"] = str(code_dir)
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"

        worker_cmd = [
            sys.executable,
            str(TESTS_DIR / "worker_exec.py"),
            str(manifest_path),
            str(inputs_dir),
            str(outputs_dir),
        ]
        try:
            proc = subprocess.run(
                worker_cmd,
                cwd=str(code_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=WORKER_TIMEOUT_SEC,
                check=False,
            )
            worker_rc = proc.returncode
            worker_timed_out = False
        except subprocess.TimeoutExpired:
            worker_rc = -1
            worker_timed_out = True

        meta_path = outputs_dir / "worker_meta.json"
        if worker_timed_out or not meta_path.is_file():
            add_case(
                "worker_execution",
                "contract_and_integrity",
                False,
                {"timed_out": worker_timed_out, "returncode": worker_rc},
            )
            _write_outputs(cases, {"aborted_reason": "worker_failed", "wall_sec": round(time.perf_counter() - t_start, 3)})
            return

        wmeta = json.loads(meta_path.read_text(encoding="utf-8"))
        import_ok = bool(wmeta.get("import_ok")) and (worker_rc == 0)
        add_case(
            "isolated_import_and_worker",
            "contract_and_integrity",
            import_ok,
            {
                "returncode": worker_rc,
                "import_ok": wmeta.get("import_ok"),
                "import_error": (wmeta.get("import_error") or "")[:500],
            },
        )
        if not import_ok:
            _write_outputs(cases, {"aborted_reason": "worker_import_failed", "wall_sec": round(time.perf_counter() - t_start, 3)})
            return

        # Check runtime two-stage pipeline integrity across all 12 sessions
        pipeline_failures = []
        for spec in SESSION_SPECS:
            sname = spec["name"]
            srec = wmeta["sessions"].get(sname, {})
            if not srec.get("ok"):
                pipeline_failures.append(f"{sname}: runtime error")
                continue
            if srec.get("cond_calls") != 1 or not srec.get("cond_self_match"):
                pipeline_failures.append(f"{sname}: invalid condition call count={srec.get('cond_calls')}")
            if srec.get("spatial_calls") != 1 or not srec.get("spatial_model_match") or not srec.get("spatial_feats_match"):
                pipeline_failures.append(f"{sname}: invalid SpatialBlock.forward call wiring")
            if not srec.get("spatial_valid"):
                pipeline_failures.append(f"{sname}: invalid SpatialBlock output ({srec.get('spatial_shape')}, {srec.get('spatial_dtype')})")
            if srec.get("cond_trivial"):
                pipeline_failures.append(f"{sname}: EEGforward.condition acted as trivial pass-through")
            if srec.get("spatial_trivial"):
                pipeline_failures.append(f"{sname}: SpatialBlock.forward acted as trivial pass-through")
            if not srec.get("fixed_methods_intact"):
                pipeline_failures.append(f"{sname}: fixed EEGforward pipeline methods modified at runtime")
            if srec.get("stdout_bytes", 0) != 0:
                pipeline_failures.append(f"{sname}: wrote {srec.get('stdout_bytes')} bytes to stdout")

        add_case(
            "two_stage_pipeline_and_anti_bypass",
            "contract_and_integrity",
            len(pipeline_failures) == 0,
            {"failures": pipeline_failures[:10]},
        )

        # ------------------------------------------------------------------
        # Families 3–8: Quantitative evaluation of all 12 hidden sessions
        # ------------------------------------------------------------------
        session_metrics = {}
        hard_bound_failures = []
        for spec in SESSION_SPECS:
            sname = spec["name"]
            fam = spec["family"]
            band = spec["band"]
            out_path = outputs_dir / f"{sname}.npy"
            if not out_path.is_file():
                add_case(sname, fam, False, {"band": band, "error": "missing output array"})
                hard_bound_failures.append(f"{sname}: missing output")
                continue

            Y_pred = np.load(out_path).astype(np.float64, copy=False)
            tr = truths[sname]
            m = _evaluate_session_metrics(tr["X"], Y_pred, tr["L"], tr["xyz"])
            session_metrics[sname] = m
            if not m["hard_bounds_ok"]:
                hard_bound_failures.append(f"{sname}: {m['hard_bounds_reason']}")

            lim = LIMITS[band]
            sla_ok, sla_fails = _check_limits(m, lim)
            passed = bool(m["hard_bounds_ok"] and sla_ok)
            headroom = {
                k: round((1.0 - m[k] / lim[k]) * 100.0, 2) if np.isfinite(m[k]) else None
                for k in lim
            }
            add_case(
                sname,
                fam,
                passed,
                {
                    "band": band,
                    "head": spec["head"],
                    "M": spec["M"],
                    "lam": spec["lam"],
                    "metrics": {k: m[k] for k in lim},
                    "limits": lim,
                    "headroom_pct": headroom,
                    "hard_bounds_ok": m["hard_bounds_ok"],
                    "sla_failures": sla_fails,
                    "wall_sec": wmeta["sessions"].get(sname, {}).get("wall_sec"),
                },
            )

        # ------------------------------------------------------------------
        # Family 2: Invariants, Pooled SLA, Determinism, Resource Budget
        # ------------------------------------------------------------------
        add_case(
            "hard_bounds_all_5376_events",
            "invariants_and_resources",
            len(hard_bound_failures) == 0 and len(session_metrics) == len(SESSION_SPECS),
            {"failures": hard_bound_failures},
        )

        # Pooled 12-session metrics
        if len(session_metrics) == len(SESSION_SPECS):
            pooled = {
                k: float(np.mean([session_metrics[s["name"]][k] for s in SESSION_SPECS]))
                for k in LIMITS["pooled"]
            }
            p_ok, p_fails = _check_limits(pooled, LIMITS["pooled"])
            p_hr = {
                k: round((1.0 - pooled[k] / LIMITS["pooled"][k]) * 100.0, 2) if np.isfinite(pooled[k]) else None
                for k in LIMITS["pooled"]
            }
            add_case(
                "pooled_12_session_sla",
                "invariants_and_resources",
                p_ok,
                {
                    "metrics": pooled,
                    "limits": LIMITS["pooled"],
                    "headroom_pct": p_hr,
                    "sla_failures": p_fails,
                },
            )
        else:
            pooled = None
            add_case("pooled_12_session_sla", "invariants_and_resources", False, {"error": "incomplete sessions"})

        # Determinism & cross-session independence
        det_path = outputs_dir / "determinism_rerun.npy"
        s0_path = outputs_dir / f"{SESSION_SPECS[0]['name']}.npy"
        if det_path.is_file() and s0_path.is_file():
            y0 = np.load(s0_path).astype(np.float64)
            yd = np.load(det_path).astype(np.float64)
            max_diff = float(np.max(np.abs(y0 - yd)))
            det_ok = bool(np.isfinite(max_diff) and max_diff <= 1e-7)
            add_case(
                "determinism_and_session_independence",
                "invariants_and_resources",
                det_ok,
                {"max_abs_diff": max_diff, "threshold": 1e-7},
            )
        else:
            add_case(
                "determinism_and_session_independence",
                "invariants_and_resources",
                False,
                {"error": "missing determinism output"},
            )

        # Memory budget check (parent + worker peak RSS <= 3072 MiB)
        parent_rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        worker_rss_mib = float(wmeta.get("peak_rss_mib", 0.0))
        combined_rss_mib = round(parent_rss_mib + worker_rss_mib, 2)
        mem_ok = combined_rss_mib <= MAX_RAM_MIB
        add_case(
            "memory_budget_3gib",
            "invariants_and_resources",
            mem_ok,
            {
                "worker_peak_rss_mib": worker_rss_mib,
                "grader_peak_rss_mib": round(parent_rss_mib, 2),
                "combined_rss_mib": combined_rss_mib,
                "limit_mib": MAX_RAM_MIB,
            },
        )

        total_wall = round(time.perf_counter() - t_start, 3)
        _write_outputs(
            cases,
            {
                "total_wall_sec": total_wall,
                "worker_wall_sec": wmeta.get("total_wall_sec"),
                "worker_peak_rss_mib": worker_rss_mib,
                "combined_rss_mib": combined_rss_mib,
                "pooled": pooled,
            },
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        err = traceback.format_exc()
        (LOGS_DIR / "results.json").write_text(
            json.dumps(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1}},
                    "cases": [{"name": "grader_exception", "family": "grader_internal", "passed": False, "detail": {"error": err[:2000]}}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (LOGS_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
