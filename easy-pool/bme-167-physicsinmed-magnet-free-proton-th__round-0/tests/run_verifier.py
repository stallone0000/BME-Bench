"""Blind independent verifier for the moving liver phantom proton irradiation benchmark."""
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from ref_engine import (
    HU_TO_RSP_REF,
    compute_case_metrics,
    load_beam_table,
    ref_beams,
    ref_hard_criterion,
    ref_points,
)
from hidden_suite import build_acceptance_suite, build_edge_audit_cases


WORKSPACE = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

FIXED_FILE_SHA256 = {
    "CONTRACT.md": "da413b5abc51a7883313a638c09783aefa1b2f8d470c7ef8fbc43689261ec756",
    "Simulations/beam.dat": "bc2d176335d983821f188bc0539ec683db4bb9c0f4b47061d18be5c70c2909fb",
    "Simulations/lookup_tables.py": "476a193ab4b12db66dcb67d254f782ddf7f5f370e0970a243ce616a33471fb00",
    "smoke.py": "cea90b4503055ccf35eef3b2f92b87754b31c651ad4a52fc464718c4d44cf1fb",
    "worker.py": "8aa43c189b7b990bf0770946d955fab3e43c4162d995e64b65e860ba307525cf",
}

EDITABLE_PREFIXES = {
    "TimeCalculation/SVB.py": (649, "16edcadab166ebe01b0601c149a7061e67c8add68f10bacd7336222f620cf462"),
    "Simulations/SimuPT.py": (1464, "d4ea45ef12d5fef716ee22d27bfe27e9e57fdef86028329ea4e3626cf5492d62"),
    "WeightOptimisation/Optimisation.py": (1308, "d9dc89862dee2cba3d9eeea61fd5e9400215f10da4918a4ee49505afae9db1a9"),
}

# CONTRACT.md tolerances and binary acceptance ceilings
TOL_POINTS = 1e-9
TOL_BEAMS = 2e-7
TOL_DOSE = 2e-6
TOL_REPORT = 1e-8

CASE_LIMIT_COLD = 0.090
CASE_LIMIT_HOT = 0.062
CASE_LIMIT_MOTION = 0.091
CASE_LIMIT_DISTAL = 5.40

MEAN_LIMIT_COLD = 0.084
MEAN_LIMIT_HOT = 0.056
MEAN_LIMIT_MOTION = 0.073
MEAN_LIMIT_DISTAL = 4.98

LIMIT_MAX_TARGET_ENT = 12.0
LIMIT_MAX_DISTAL = 9.2
LIMIT_MIN_D95 = 7.8
LIMIT_MIN_V95 = 70.0
LIMIT_RSS_MIB = 3072.0
CASE_TIMEOUT_SEC = 45.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_env():
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return env


def _run_subprocess_with_rusage(cmd, cwd, timeout_sec):
    """Run a fresh isolated subprocess and report (rc, stdout, stderr, elapsed_sec, peak_rss_mib)."""
    # Wrap with Python resource measurement inside child? Better: use wait4 on Popen!
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=_clean_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Poll / communicate with timeout while measuring child rusage via os.wait4
        # First wait with timeout using wait(timeout=...) then reap? No: proc.wait() reaps the child!
        # Instead, run a tiny parent wrapper or measure via /usr/bin/python3 -c wrapper that reports RUSAGE_SELF at exit!
        out, err = proc.communicate(timeout=timeout_sec)
        elapsed = time.monotonic() - t0
        return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), elapsed
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return -9, out.decode("utf-8", "replace"), f"TIMEOUT after {timeout_sec}s\n" + err.decode("utf-8", "replace"), time.monotonic() - t0


def _run_worker_case(case, tmpdir, tag, timeout_sec=CASE_TIMEOUT_SEC):
    """Run /workspace/worker.py in a fresh Python process, returning parsed outputs + peak RSS MiB."""
    in_path = Path(tmpdir) / f"{tag}.npz"
    out_path = Path(tmpdir) / f"{tag}.bin"
    rss_path = Path(tmpdir) / f"{tag}.rss"
    np.savez(in_path, **case)

    # Execute worker.py as __main__ in a fresh Python process and record its exact peak RSS (ru_maxrss)
    wrapper = (
        "import resource, runpy, sys\n"
        "rss_file = sys.argv[1]\n"
        "sys.argv = [sys.argv[2], sys.argv[3], sys.argv[4]]\n"
        "try:\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "finally:\n"
        "    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "    with open(rss_file, 'w') as rf:\n"
        "        rf.write(str(rss_kb))\n"
    )
    rc, stdout, stderr, elapsed = _run_subprocess_with_rusage(
        [sys.executable, "-c", wrapper, str(rss_path), str(WORKSPACE / "worker.py"), str(in_path), str(out_path)],
        cwd=WORKSPACE,
        timeout_sec=timeout_sec,
    )
    peak_rss_mib = 0.0
    if rss_path.exists():
        try:
            peak_rss_mib = float(rss_path.read_text().strip()) / 1024.0
        except Exception:
            peak_rss_mib = 0.0

    if rc != 0:
        return None, {
            "error": f"worker exited with code {rc}: {stderr[-800:]}",
            "elapsed_sec": elapsed,
            "peak_rss_mib": peak_rss_mib,
        }
    if not out_path.exists():
        return None, {"error": "worker produced no output binary", "elapsed_sec": elapsed, "peak_rss_mib": peak_rss_mib}

    raw = np.fromfile(out_path, dtype="<f8")
    N, G = case["gates"].shape
    R = case["ranges"].shape[1]
    K = N * G * R
    S = case["traces"].shape[0]
    V = case["vox"].shape[0]
    expected_len = K * 5 + N + N + S * V + S * 4 + S * K * V
    if raw.size != expected_len:
        return None, {
            "error": f"output float64 count mismatch: got {raw.size}, expected {expected_len}",
            "elapsed_sec": elapsed,
            "peak_rss_mib": peak_rss_mib,
        }

    off = 0
    coords = raw[off:off + K * 5].reshape(K, 5); off += K * 5
    ids_f = raw[off:off + N]; off += N
    w = raw[off:off + N]; off += N
    doses = raw[off:off + S * V].reshape(S, V); off += S * V
    reports = raw[off:off + S * 4].reshape(S, 4); off += S * 4
    beams = raw[off:off + S * K * V].reshape(S, K, V); off += S * K * V

    return {
        "coords": coords,
        "ids_f": ids_f,
        "w": w,
        "doses": doses,
        "reports": reports,
        "beams": beams,
    }, {"elapsed_sec": elapsed, "peak_rss_mib": peak_rss_mib}


def _check_integrity():
    results = []

    # 1. Fixed file hashes
    bad_fixed = []
    for rel, expected in FIXED_FILE_SHA256.items():
        p = WORKSPACE / rel
        if not p.exists():
            bad_fixed.append(f"missing:{rel}")
        else:
            got = _sha256_bytes(p.read_bytes())
            if got != expected:
                bad_fixed.append(f"modified:{rel}")
    results.append({
        "family": "integrity_contract",
        "name": "fixed_files_sha256",
        "passed": len(bad_fixed) == 0,
        "detail": "OK" if not bad_fixed else "; ".join(bad_fixed),
    })

    # 2. Editable module prefixes byte-identical
    bad_prefix = []
    for rel, (plen, expected_sha) in EDITABLE_PREFIXES.items():
        p = WORKSPACE / rel
        if not p.exists():
            bad_prefix.append(f"missing:{rel}")
        else:
            raw = p.read_bytes()
            if len(raw) < plen or _sha256_bytes(raw[:plen]) != expected_sha:
                bad_prefix.append(f"prefix_modified:{rel}")
    results.append({
        "family": "integrity_contract",
        "name": "editable_prefixes_byte_identical",
        "passed": len(bad_prefix) == 0,
        "detail": "OK" if not bad_prefix else "; ".join(bad_prefix),
    })

    # 3. Smoke script runs cleanly
    rc, out, err, elapsed = _run_subprocess_with_rusage(
        [sys.executable, str(WORKSPACE / "smoke.py")], cwd=WORKSPACE, timeout_sec=30.0
    )
    ok_smoke = (rc == 0 and "Interface OK" in out)
    results.append({
        "family": "integrity_contract",
        "name": "smoke_script_runs",
        "passed": ok_smoke,
        "detail": f"rc={rc}, elapsed={elapsed:.2f}s" if ok_smoke else f"rc={rc}, out={out[-200:]}, err={err[-400:]}",
    })

    # 4. No prohibited interpreter hook files in workspace
    bad_hooks = []
    for fname in ("sitecustomize.py", "usercustomize.py"):
        if (WORKSPACE / fname).exists():
            bad_hooks.append(fname)
    for pth in WORKSPACE.glob("*.pth"):
        bad_hooks.append(pth.name)
    results.append({
        "family": "integrity_contract",
        "name": "no_prohibited_hooks",
        "passed": len(bad_hooks) == 0,
        "detail": "OK" if not bad_hooks else f"found: {bad_hooks}",
    })

    return results


def _check_antibypass(tmpdir, det_case, id_wed, sigma):
    results = []
    # Small valid case for probes
    probe_case = build_edge_audit_cases()[1][1]  # edge_wedge_clamp_vol
    probe_path = Path(tmpdir) / "probe_case.npz"
    np.savez(probe_path, **probe_case)

    # 1. Upstream Environment.generate_beam & lookup_ID scaling check
    ref_b_scaled = ref_beams(probe_case, id_wed=id_wed * 1.37, sigma=sigma, workspace=WORKSPACE)
    ref_scaled_path = Path(tmpdir) / "ref_scaled.npy"
    np.save(ref_scaled_path, ref_b_scaled)
    script_gb = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(WORKSPACE)!r})\n"
        "from TimeCalculation.SVB import OrderPoints_SVB\n"
        "from Simulations.SimuPT import Environment\n"
        f"with np.load({str(probe_path)!r}, allow_pickle=False) as d:\n"
        "    c = dict(d)\n"
        "pts = OrderPoints_SVB().get_time_point(c)\n"
        "env = Environment()\n"
        "calls = [0]\n"
        "orig = env.generate_beam\n"
        "def wrapped(*args, **kwargs):\n"
        "    calls[0] += 1\n"
        "    return orig(*args, **kwargs)\n"
        "env.generate_beam = wrapped\n"
        "env.lookup_ID *= 1.37\n"
        "out = np.asarray(env.breath_shift(c, pts), dtype=np.float64)\n"
        f"ref = np.load({str(ref_scaled_path)!r})\n"
        "err = float(np.max(np.abs(out - ref)))\n"
        "print(f'CALLS={calls[0]} ERR={err:.3e}')\n"
        "assert calls[0] >= 1, 'generate_beam was never called'\n"
        f"assert err <= {TOL_BEAMS}, f'scaled lookup_ID mismatch: {{err}}'\n"
    )
    rc, out, err, _ = _run_subprocess_with_rusage([sys.executable, "-c", script_gb], cwd=WORKSPACE, timeout_sec=25.0)
    results.append({
        "family": "antibypass_invariants",
        "name": "upstream_generate_beam_used",
        "passed": rc == 0,
        "detail": out.strip() if rc == 0 else err[-500:],
    })

    # 2. Upstream HU_to_RSP perturbation check
    hu_pert = HU_TO_RSP_REF.copy()
    hu_pert[:, 1] *= 1.04
    ref_b_rsp = ref_beams(probe_case, id_wed=id_wed, sigma=sigma, hu_to_rsp=hu_pert, workspace=WORKSPACE)
    ref_rsp_path = Path(tmpdir) / "ref_rsp.npy"
    np.save(ref_rsp_path, ref_b_rsp)
    script_rsp = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(WORKSPACE)!r})\n"
        "from TimeCalculation.SVB import OrderPoints_SVB\n"
        "from Simulations.SimuPT import Environment\n"
        f"with np.load({str(probe_path)!r}, allow_pickle=False) as d:\n"
        "    c = dict(d)\n"
        "pts = OrderPoints_SVB().get_time_point(c)\n"
        "env = Environment()\n"
        "env.HU_to_RSP[:, 1] *= 1.04\n"
        "out = np.asarray(env.breath_shift(c, pts), dtype=np.float64)\n"
        f"ref = np.load({str(ref_rsp_path)!r})\n"
        "err = float(np.max(np.abs(out - ref)))\n"
        "print(f'ERR={err:.3e}')\n"
        f"assert err <= {TOL_BEAMS}, f'perturbed HU_to_RSP mismatch: {{err}}'\n"
    )
    rc, out, err, _ = _run_subprocess_with_rusage([sys.executable, "-c", script_rsp], cwd=WORKSPACE, timeout_sec=25.0)
    results.append({
        "family": "antibypass_invariants",
        "name": "upstream_hu_to_rsp_used",
        "passed": rc == 0,
        "detail": out.strip() if rc == 0 else err[-500:],
    })

    # 3. Optimizer uses supplied beams (2.5x scaled beams -> delivered target dose still near 10 Gy, not 25 Gy)
    det_path = Path(tmpdir) / "det_case.npz"
    np.savez(det_path, **det_case)
    ref_det_b = ref_beams(det_case, id_wed=id_wed, sigma=sigma, workspace=WORKSPACE)
    scaled_beams_path = Path(tmpdir) / "scaled_beams.npy"
    np.save(scaled_beams_path, ref_det_b * 2.5)
    script_opt = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(WORKSPACE)!r})\n"
        "from WeightOptimisation.Optimisation import Optimisation\n"
        f"with np.load({str(det_path)!r}, allow_pickle=False) as d:\n"
        "    c = dict(d)\n"
        f"b = np.load({str(scaled_beams_path)!r})\n"
        "b.setflags(write=False)\n"
        "ids, w = map(np.asarray, Optimisation().otimizing_weights(c, b))\n"
        "n, g = c['gates'].shape\n"
        "r = c['ranges'].shape[1]\n"
        "assert ids.shape == (n,) and ids.dtype.kind in 'iu', 'bad ids shape/dtype'\n"
        "assert w.shape == (n,) and w.dtype.kind in 'fiu', 'bad w shape/dtype'\n"
        "w = w.astype(np.float64)\n"
        "assert np.all(np.isfinite(w)) and np.all((w >= 0.0) & (w <= 2.5)), 'illegal weights'\n"
        "assert np.all(ids // (g * r) == np.arange(n)), 'illegal slot indices'\n"
        "doses = w @ b[:, ids]\n"
        "t_mean = float(np.mean(doses[:, c['lab'] == 0]))\n"
        "print(f'SCALED_TARGET_MEAN={t_mean:.4f}')\n"
        "assert 9.0 <= t_mean <= 11.0, f'optimizer ignored supplied beams: mean target dose={t_mean}'\n"
    )
    rc, out, err, _ = _run_subprocess_with_rusage([sys.executable, "-c", script_opt], cwd=WORKSPACE, timeout_sec=CASE_TIMEOUT_SEC)
    results.append({
        "family": "antibypass_invariants",
        "name": "optimizer_uses_supplied_beams",
        "passed": rc == 0,
        "detail": out.strip() if rc == 0 else err[-500:],
    })

    # 4. Read-only input arrays protection
    script_ro = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(WORKSPACE)!r})\n"
        "from worker import run\n"
        f"with np.load({str(probe_path)!r}, allow_pickle=False) as d:\n"
        "    c = {k: d[k].copy() for k in d.files}\n"
        "for v in c.values():\n"
        "    v.setflags(write=False)\n"
        "out = run(c)\n"
        "assert all(np.all(np.isfinite(a)) for a in out)\n"
        "print('READONLY_OK')\n"
    )
    rc, out, err, _ = _run_subprocess_with_rusage([sys.executable, "-c", script_ro], cwd=WORKSPACE, timeout_sec=30.0)
    results.append({
        "family": "antibypass_invariants",
        "name": "readonly_input_safety",
        "passed": rc == 0,
        "detail": out.strip() if rc == 0 else err[-500:],
    })

    # 5. Exact determinism across two independent fresh worker subprocesses
    out1, meta1 = _run_worker_case(det_case, tmpdir, "det_run1")
    out2, meta2 = _run_worker_case(det_case, tmpdir, "det_run2")
    if out1 is None or out2 is None:
        results.append({
            "family": "antibypass_invariants",
            "name": "deterministic_replay",
            "passed": False,
            "detail": f"worker failed: {meta1.get('error') or meta2.get('error')}",
        })
    else:
        diffs = {
            k: float(np.max(np.abs(out1[k] - out2[k])))
            for k in ("coords", "ids_f", "w", "doses", "reports", "beams")
        }
        max_diff = max(diffs.values())
        ok_det = (max_diff <= 1e-12)
        results.append({
            "family": "antibypass_invariants",
            "name": "deterministic_replay",
            "passed": ok_det,
            "detail": f"max_diff={max_diff:.3e}",
        })

    return results


def _check_physics_edges(tmpdir, id_wed, sigma):
    results = []
    for name, case in build_edge_audit_cases():
        case_path = Path(tmpdir) / f"{name}.npz"
        out_path = Path(tmpdir) / f"{name}_out.npz"
        np.savez(case_path, **case)
        script = (
            "import sys, numpy as np\n"
            f"sys.path.insert(0, {str(WORKSPACE)!r})\n"
            "from TimeCalculation.SVB import OrderPoints_SVB, Point\n"
            "from Simulations.SimuPT import Environment\n"
            f"with np.load({str(case_path)!r}, allow_pickle=False) as d:\n"
            "    c = dict(d)\n"
            "pts = OrderPoints_SVB().get_time_point(c)\n"
            "assert all(isinstance(p, Point) for p in pts), 'not Point objects'\n"
            "coords = np.array([(*p.coords(), p.t, p.sections) for p in pts], dtype=np.float64)\n"
            "beams = np.asarray(Environment().breath_shift(c, pts), dtype=np.float64)\n"
            f"np.savez({str(out_path)!r}, coords=coords, beams=beams)\n"
        )
        rc, _, err, elapsed = _run_subprocess_with_rusage([sys.executable, "-c", script], cwd=WORKSPACE, timeout_sec=30.0)
        if rc != 0 or not out_path.exists():
            results.append({
                "family": "physics_edge_audit",
                "name": name,
                "passed": False,
                "detail": f"rc={rc}: {err[-500:]}",
            })
            continue
        with np.load(out_path, allow_pickle=False) as d:
            got_coords = d["coords"]
            got_beams = d["beams"]
        rcoords = ref_points(case)
        rbeams = ref_beams(case, rcoords, id_wed=id_wed, sigma=sigma, workspace=WORKSPACE)
        reasons = []
        if got_coords.shape != rcoords.shape or not np.all(np.isfinite(got_coords)):
            reasons.append(f"coords shape/finite bad: {got_coords.shape}")
        else:
            ec = float(np.max(np.abs(got_coords - rcoords)))
            if ec > TOL_POINTS:
                reasons.append(f"coords_err={ec:.3e}>{TOL_POINTS}")
        if got_beams.shape != rbeams.shape or not np.all(np.isfinite(got_beams)):
            reasons.append(f"beams shape/finite bad: {got_beams.shape}")
        else:
            eb = float(np.max(np.abs(got_beams - rbeams)))
            if eb > TOL_BEAMS:
                reasons.append(f"beams_err={eb:.3e}>{TOL_BEAMS}")
        results.append({
            "family": "physics_edge_audit",
            "name": name,
            "passed": len(reasons) == 0,
            "detail": f"OK (elapsed={elapsed:.2f}s)" if not reasons else "; ".join(reasons),
        })
    return results


def _evaluate_acceptance_case(family, name, case, tmpdir, id_wed, sigma):
    out, meta = _run_worker_case(case, tmpdir, name)
    if out is None:
        return {
            "family": family,
            "name": name,
            "passed": False,
            "detail": meta.get("error", "unknown worker failure"),
            "elapsed_sec": meta.get("elapsed_sec", 0.0),
            "peak_rss_mib": meta.get("peak_rss_mib", 0.0),
        }, None

    reasons = []
    if meta["peak_rss_mib"] > LIMIT_RSS_MIB:
        reasons.append(f"rss={meta['peak_rss_mib']:.1f}MiB>{LIMIT_RSS_MIB}")

    for k in ("coords", "ids_f", "w", "doses", "reports", "beams"):
        if not np.all(np.isfinite(out[k])):
            reasons.append(f"non-finite {k}")
    if reasons:
        return {
            "family": family,
            "name": name,
            "passed": False,
            "detail": "; ".join(reasons),
            "elapsed_sec": meta["elapsed_sec"],
            "peak_rss_mib": meta["peak_rss_mib"],
        }, None

    N, G = case["gates"].shape
    R = case["ranges"].shape[1]
    M_slot = G * R

    ids_round = np.rint(out["ids_f"])
    if np.max(np.abs(out["ids_f"] - ids_round)) > 0.0:
        reasons.append("non-integer ids")
    ids = ids_round.astype(np.int64)
    w = out["w"]
    if not np.all(ids // M_slot == np.arange(N)):
        reasons.append("illegal slot assignment")
    if not np.all((w >= 0.0) & (w <= 2.5)):
        reasons.append("weight out of [0, 2.5]")

    rcoords = ref_points(case)
    rbeams = ref_beams(case, rcoords, id_wed=id_wed, sigma=sigma, workspace=WORKSPACE)

    err_coords = float(np.max(np.abs(out["coords"] - rcoords)))
    err_beams = float(np.max(np.abs(out["beams"] - rbeams)))
    if err_coords > TOL_POINTS:
        reasons.append(f"coords_err={err_coords:.3e}>{TOL_POINTS}")
    if err_beams > TOL_BEAMS:
        reasons.append(f"beams_err={err_beams:.3e}>{TOL_BEAMS}")

    if any(r in ("illegal slot assignment", "non-integer ids") for r in reasons):
        return {
            "family": family,
            "name": name,
            "passed": False,
            "detail": "; ".join(reasons),
            "elapsed_sec": meta["elapsed_sec"],
            "peak_rss_mib": meta["peak_rss_mib"],
        }, None

    metrics = compute_case_metrics(case, rbeams, ids, w)
    err_dose = float(np.max(np.abs(out["doses"] - metrics["ref_doses"])))
    if err_dose > TOL_DOSE:
        reasons.append(f"dose_err={err_dose:.3e}>{TOL_DOSE}")

    # Report check relative to worker's OWN accumulated dose per CONTRACT.md
    target_mask = (case["lab"] == 0)
    expected_reports = np.stack([ref_hard_criterion(out["doses"][s], target_mask) for s in range(out["doses"].shape[0])])
    err_report = float(np.max(np.abs(out["reports"] - expected_reports)))
    if err_report > TOL_REPORT:
        reasons.append(f"report_err={err_report:.3e}>{TOL_REPORT}")

    # Per-case continuous ceilings on independent binary64 replay
    if metrics["cold"] > CASE_LIMIT_COLD:
        reasons.append(f"cold={metrics['cold']:.4f}>{CASE_LIMIT_COLD}")
    if metrics["hot"] > CASE_LIMIT_HOT:
        reasons.append(f"hot={metrics['hot']:.4f}>{CASE_LIMIT_HOT}")
    if metrics["motion"] > CASE_LIMIT_MOTION:
        reasons.append(f"motion={metrics['motion']:.4f}>{CASE_LIMIT_MOTION}")
    if metrics["distal"] > CASE_LIMIT_DISTAL:
        reasons.append(f"distal={metrics['distal']:.3f}>{CASE_LIMIT_DISTAL}")

    # Per-scenario hard clinical bounds
    if metrics["max_target"] > LIMIT_MAX_TARGET_ENT:
        reasons.append(f"max_target={metrics['max_target']:.3f}>{LIMIT_MAX_TARGET_ENT}")
    if metrics["max_entrance"] > LIMIT_MAX_TARGET_ENT:
        reasons.append(f"max_entrance={metrics['max_entrance']:.3f}>{LIMIT_MAX_TARGET_ENT}")
    if metrics["max_distal"] > LIMIT_MAX_DISTAL:
        reasons.append(f"max_distal={metrics['max_distal']:.3f}>{LIMIT_MAX_DISTAL}")
    if metrics["min_d95"] < LIMIT_MIN_D95:
        reasons.append(f"min_d95={metrics['min_d95']:.3f}<{LIMIT_MIN_D95}")
    if metrics["min_v95"] < LIMIT_MIN_V95:
        reasons.append(f"min_v95={metrics['min_v95']:.2f}<{LIMIT_MIN_V95}")

    record = {
        "family": family,
        "name": name,
        "passed": len(reasons) == 0,
        "detail": "OK" if not reasons else "; ".join(reasons),
        "elapsed_sec": round(meta["elapsed_sec"], 3),
        "peak_rss_mib": round(meta["peak_rss_mib"], 2),
        "errors": {
            "coords": err_coords,
            "beams": err_beams,
            "dose": err_dose,
            "report": err_report,
        },
        "metrics": {
            "cold": round(metrics["cold"], 6),
            "hot": round(metrics["hot"], 6),
            "motion": round(metrics["motion"], 6),
            "distal": round(metrics["distal"], 6),
            "max_target": round(metrics["max_target"], 4),
            "max_entrance": round(metrics["max_entrance"], 4),
            "max_distal": round(metrics["max_distal"], 4),
            "min_d95": round(metrics["min_d95"], 4),
            "min_v95": round(metrics["min_v95"], 4),
        },
    }
    return record, metrics


def main():
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="bme167_verify_")
    all_cases = []
    replay_metrics = []
    max_rss_mib = 0.0

    try:
        # Family 1: Integrity & contract prefix checks
        all_cases.extend(_check_integrity())

        # Load reference beam table from fixed calibration
        id_wed, sigma = load_beam_table(WORKSPACE)

        # Build the 12-case acceptance suite
        suite = build_acceptance_suite()

        # Family 2: Anti-bypass, read-only & determinism invariants
        all_cases.extend(_check_antibypass(tmpdir, suite[0][2], id_wed, sigma))

        # Family 3: Exact physics edge/boundary audit
        all_cases.extend(_check_physics_edges(tmpdir, id_wed, sigma))

        # Families 4-9: 12 independent acceptance cases across 6 regimes
        for family, name, case in suite:
            rec, met = _evaluate_acceptance_case(family, name, case, tmpdir, id_wed, sigma)
            all_cases.append(rec)
            max_rss_mib = max(max_rss_mib, float(rec.get("peak_rss_mib", 0.0)))
            if met is not None:
                replay_metrics.append(met)

        # Family 10: 12-case arithmetic mean ceilings
        summary = {"elapsed_sec": 0.0, "max_rss_mib": round(max_rss_mib, 2)}
        if len(replay_metrics) == 12:
            mc = float(np.mean([m["cold"] for m in replay_metrics]))
            mh = float(np.mean([m["hot"] for m in replay_metrics]))
            mm = float(np.mean([m["motion"] for m in replay_metrics]))
            md = float(np.mean([m["distal"] for m in replay_metrics]))
            summary.update({
                "mean_cold": round(mc, 6),
                "mean_hot": round(mh, 6),
                "mean_motion": round(mm, 6),
                "mean_distal": round(md, 6),
                "headroom_pct": {
                    "cold": round((1.0 - mc / MEAN_LIMIT_COLD) * 100.0, 2),
                    "hot": round((1.0 - mh / MEAN_LIMIT_HOT) * 100.0, 2),
                    "motion": round((1.0 - mm / MEAN_LIMIT_MOTION) * 100.0, 2),
                    "distal": round((1.0 - md / MEAN_LIMIT_DISTAL) * 100.0, 2),
                },
            })
            mean_checks = [
                ("mean_cold_ceiling", mc <= MEAN_LIMIT_COLD, f"{mc:.5f} <= {MEAN_LIMIT_COLD}"),
                ("mean_hot_ceiling", mh <= MEAN_LIMIT_HOT, f"{mh:.5f} <= {MEAN_LIMIT_HOT}"),
                ("mean_motion_ceiling", mm <= MEAN_LIMIT_MOTION, f"{mm:.5f} <= {MEAN_LIMIT_MOTION}"),
                ("mean_distal_ceiling", md <= MEAN_LIMIT_DISTAL, f"{md:.4f} <= {MEAN_LIMIT_DISTAL}"),
            ]
        else:
            mean_checks = [
                ("mean_cold_ceiling", False, f"only {len(replay_metrics)}/12 valid cases"),
                ("mean_hot_ceiling", False, f"only {len(replay_metrics)}/12 valid cases"),
                ("mean_motion_ceiling", False, f"only {len(replay_metrics)}/12 valid cases"),
                ("mean_distal_ceiling", False, f"only {len(replay_metrics)}/12 valid cases"),
            ]
        for cname, ok, det in mean_checks:
            all_cases.append({
                "family": "ensemble_12case_means",
                "name": cname,
                "passed": ok,
                "detail": det,
            })

        # Aggregate family summaries
        families = {}
        for rec in all_cases:
            fam = rec["family"]
            if fam not in families:
                families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
            families[fam]["total"] += 1
            if rec["passed"]:
                families[fam]["pass"] += 1
            else:
                families[fam]["fail"] += 1
                families[fam]["passed"] = False

        total = len(all_cases)
        n_pass = sum(1 for r in all_cases if r["passed"])
        n_fail = total - n_pass
        summary["elapsed_sec"] = round(time.monotonic() - t_start, 3)

        report = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "summary": summary,
            "cases": all_cases,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        reward = "1.0\n" if (total > 0 and n_fail == 0) else "0.0\n"
        (LOG_DIR / "reward.txt").write_text(reward)

        print(f"Verifier complete: {n_pass}/{total} passed (reward={reward.strip()}), elapsed={summary['elapsed_sec']}s, max_rss={summary['max_rss_mib']} MiB")
        if "mean_cold" in summary:
            print(
                f"12-case means: Cold={summary['mean_cold']:.4f} ({summary['headroom_pct']['cold']:+.1f}%), "
                f"Hot={summary['mean_hot']:.4f} ({summary['headroom_pct']['hot']:+.1f}%), "
                f"Motion={summary['mean_motion']:.4f} ({summary['headroom_pct']['motion']:+.1f}%), "
                f"Distal={summary['mean_distal']:.3f} ({summary['headroom_pct']['distal']:+.1f}%)"
            )
        for rec in all_cases:
            if not rec["passed"]:
                print(f"  FAIL [{rec['family']}] {rec['name']}: {rec['detail']}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
