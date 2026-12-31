"""Switched EEG acquisition challenge. Truth remains in the grader."""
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
    "reference": {'current': 0.3146, 'direction': 0.05066, 'transport': 2.668, 'peak': 0.3318, 'field': 0.07089},
    "pickup": {'current': 0.3202, 'direction': 0.05726, 'transport': 2.923, 'peak': 0.3162, 'field': 0.08467},
    "contact": {'current': 0.338, 'direction': 0.05616, 'transport': 2.77, 'peak': 0.3416, 'field': 0.08177},
    "sparse": {'current': 0.4437, 'direction': 0.07726, 'transport': 4.375, 'peak': 0.3753, 'field': 0.1155},
    "pooled": {'current': 0.344, 'direction': 0.0586, 'transport': 3.095, 'peak': 0.3315, 'field': 0.0857},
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

MASTER = 4095340758
BATCH_SIZE = 640
MAX_RAM_MIB = 3072.0
WORKER_TIMEOUT_SEC = 510

# Each challenge includes both anatomical geometries.
# montage, mix, max log gain, reference, pickup, contact rate, noise range, width range
REGIMES = {
    "reference": (60, .13, .38, 1.30, .69, .38, (.12, .29), (10., 28.)),
    "pickup": (56, .88, .36, .60, 1.26, .43, (.14, .32), (13., 30.)),
    "contact": (58, .72, .46, .86, .89, .76, (.12, .34), (10., 23.)),
    "sparse": (50, .26, .49, .95, 1.04, .52, (.17, .39), (11., 30.)),
}
SESSION_SPECS = [
    dict(name=f"s{2*i+h}", head=h, family=band, band=band, seed=[MASTER, i, h])
    for i, band in enumerate(REGIMES) for h in (0, 1)
]


def _generate_session(spec, heads):
    r = np.random.default_rng(spec["seed"])
    m, lam, gmax, ref, pickup, rate, noise_range, width = REGIMES[spec["band"]]
    h = heads[spec["head"]]
    channels = r.permutation(61)[:m]
    xyz = h["xyz"].astype(float)
    ijk = _transform_ijk(h["ijk"], r.choice(["identity", "rot_a", "rot_b"]))
    fields = h["fields"][:, channels].astype(float)
    L = (1-lam)*fields[0] + lam*fields[1]
    n = len(xyz)
    b = BATCH_SIZE
    def stratified(lo, hi):
        return lo + (hi-lo)*(r.permutation(b)+r.random(b))/b

    # Balanced coverage of the volume, shuffled within a recording.
    centers = r.permutation(np.r_[np.arange(n), r.choice(n, b-n, replace=False)])
    widths = stratified(*width)
    amplitude = stratified(.6, 1.6)
    directions = r.normal(size=(b, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    d2 = ((xyz[centers,None]-xyz[None])**2).sum(-1)
    profile = np.exp(-.5*d2 / widths[:,None]**2)
    profile /= np.linalg.norm(profile, axis=1, keepdims=True)
    X = profile[:,:,None] * (amplitude[:,None]*directions)[:,None,:]
    clean = X.reshape(b,-1) @ L.reshape(m,-1).T
    scale = clean.std(1, keepdims=True)
    channel = np.exp(r.uniform(-.44,.44,m))
    noise = scale*stratified(*noise_range)[:,None]*(channel/channel.mean())
    observed = r.normal(size=(b,m))*noise
    split = int(r.integers(8,13))*32
    for lo, hi in [(0,split),(split,b)]:
        gain = np.exp(r.uniform(-gmax,gmax,m))
        gain /= gain.mean()
        cable = r.normal(size=m)
        cable = (cable-cable.mean())/cable.std()
        # Common reference perturbation at the input, cable pickup after gain.
        u,v = r.normal(size=(2,hi-lo,1))
        observed[lo:hi] += (clean[lo:hi] + scale[lo:hi]*ref*u)*gain
        observed[lo:hi] += scale[lo:hi]*pickup*v*cable
    for i in np.flatnonzero(r.random(b)<rate):
        bad = r.choice(m, size=r.integers(1,5), replace=False)
        observed[i,bad] += scale[i]*r.choice([-1,1],len(bad))*r.uniform(1.5,6,len(bad))
    return (dict(fields=fields, xyz=xyz, ijk=ijk, sensors=observed, noise=noise),
            dict(X=X, L=L, xyz=xyz))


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

        # Generate all eight sessions (inputs only to inputs_dir; truth kept in parent)
        truths = {}
        manifest = {"sessions": []}
        for spec in SESSION_SPECS:
            inputs, truth = _generate_session(spec, heads)
            np.savez(inputs_dir / f"{spec['name']}.npz", **inputs)
            truths[spec["name"]] = truth
            manifest["sessions"].append({"name": spec["name"]})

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

        # Check runtime two-stage pipeline integrity across all eight sessions
        pipeline_failures = []
        for sname, srec in [(s["name"], wmeta["sessions"].get(s["name"], {})) for s in SESSION_SPECS] + [("repeat", wmeta.get("determinism_run") or {})]:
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
        # Acquisition regimes: Quantitative evaluation of all eight sessions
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

            add_case(sname, fam, m["hard_bounds_ok"], {
                "head": spec["head"], "metrics": {k:m[k] for k in LIMITS["pooled"]},
                "wall_sec": wmeta["sessions"].get(sname, {}).get("wall_sec"),
            })
        for band in REGIMES:
            rows = [session_metrics[s["name"]] for s in SESSION_SPECS
                    if s["band"] == band and s["name"] in session_metrics]
            if len(rows) != 2:
                add_case(band+"_limits", band, False, {"error":"incomplete pair"})
                continue
            lim = LIMITS[band]
            metrics = {k:float(np.mean([row[k] for row in rows])) for k in lim}
            ok, failures = _check_limits(metrics, lim)
            add_case(band+"_limits", band, ok, {
                "metrics":metrics, "limits":lim, "sla_failures":failures,
                "headroom_pct":{k:round(100*(1-metrics[k]/lim[k]),2) for k in lim},
            })

        # ------------------------------------------------------------------
        # Family 2: Invariants, Pooled SLA, Determinism, Resource Budget
        # ------------------------------------------------------------------
        add_case(
            "hard_bounds_all_5120_events",
            "invariants_and_resources",
            len(hard_bound_failures) == 0 and len(session_metrics) == len(SESSION_SPECS),
            {"failures": hard_bound_failures},
        )

        # Pooled eight-session metrics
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
                "pooled_eight_session_sla",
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
            add_case("pooled_eight_session_sla", "invariants_and_resources", False, {"error": "incomplete sessions"})

        # Determinism & cross-session independence
        det_path = outputs_dir / "determinism_rerun.npy"
        s0_path = outputs_dir / f"{SESSION_SPECS[0]['name']}.npy"
        if det_path.is_file() and s0_path.is_file() and wmeta.get("determinism_run", {}).get("ok"):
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

