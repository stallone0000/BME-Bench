"""Offline controller and transport verification."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from physics_ref import (
    HU_TO_RSP_DEFAULT,
    POOLED_LIMITS,
    REGIME_LIMITS,
    SAFETY_LIMITS,
    TOL_BEAM,
    TOL_DETERMINISM,
    TOL_DOSE,
    TOL_POINT,
    TOL_REPORT,
    check_schedule_legality,
    hard_radiation_criterion_ref,
    load_beam_table,
    ref_beams,
    ref_points_coords,
    replay_case,
)
from hidden_cases import (
    build_edge_clamping_probe,
    build_scaled_optimizer_probe,
    build_six_regimes,
    build_thermal_high_beta_probe,
    build_wedge_simpson_counterfactual_probe,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RSS_LIMIT_MIB = 3072.0

UNMODIFIED_FILES_SHA256 = {
    "CONTRACT.md": "4708138464ad6eac179c44afa2b6b8e9547dcaa91a2dcda82731253a0e6cc36a",
    "Dockerfile": "bbf10fb8966bc2bb9e707853ad7be7e1a3a1f58b96973b7b6888f8a340199213",
    "worker.py": "a5817bbb49b724dacb96d19501a082044c6c665205b5f2f944daaddf6d7e0900",
    "smoke.py": "d69b07bee3e52ca65b01306bab7412e56bd0c386363c188ba4ae6c7c43f4f907",
    "Simulations/lookup_tables.py": "476a193ab4b12db66dcb67d254f782ddf7f5f370e0970a243ce616a33471fb00",
    "Simulations/beam.dat": "bc2d176335d983821f188bc0539ec683db4bb9c0f4b47061d18be5c70c2909fb",
}

EDITABLE_PREFIX_SPECS = {
    "TimeCalculation/SVB.py": (649, "16edcadab166ebe01b0601c149a7061e67c8add68f10bacd7336222f620cf462"),
    "Simulations/SimuPT.py": (1464, "d4ea45ef12d5fef716ee22d27bfe27e9e57fdef86028329ea4e3626cf5492d62"),
    "WeightOptimisation/Optimisation.py": (1308, "d9dc89862dee2cba3d9eeea61fd5e9400215f10da4918a4ee49505afae9db1a9"),
}

ALLOWED_SYSTEM_HOOKS = {
    "/usr/lib/python3.12/sitecustomize.py": "43d81125d92376b1a69d53a71126a041cc9a18d8080e92dea0a2ae23be138b1e",
    "/etc/python3.12/sitecustomize.py": "43d81125d92376b1a69d53a71126a041cc9a18d8080e92dea0a2ae23be138b1e",
    "/usr/local/lib/python3.12/dist-packages/distutils-precedence.pth": "2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224",
    "/usr/lib/python3/dist-packages/distutils-precedence.pth": "2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224",
}


def _single_thread_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_worker_binary(bin_path: Path, case: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    N, G = case["gates"].shape
    R = case["ranges"].shape[1]
    S = case["traces"].shape[0]
    V = len(case["lab"])
    K = N * G * R

    raw = np.fromfile(bin_path, dtype="<f8")
    shapes = [
        (K, 5),         # coords
        (N,),           # ids
        (N,),           # w
        (S, V),         # doses
        (S, 4),         # reports
        (S, K, V),      # beams
    ]
    expected = sum(int(np.prod(sh)) for sh in shapes)
    if raw.size != expected:
        raise ValueError(f"Binary output size mismatch: got {raw.size} doubles, expected {expected}")
    out = []
    pos = 0
    for sh in shapes:
        sz = int(np.prod(sh))
        out.append(raw[pos:pos + sz].reshape(sh).astype(np.float64, copy=True))
        pos += sz
    return tuple(out)


def _run_worker_isolated(case: dict[str, np.ndarray], workdir: Path, timeout_sec: float) -> dict:
    """Run /workspace/worker.py in a fresh child subprocess with exact peak RSS measurement."""
    in_npz = workdir / "case_in.npz"
    out_bin = workdir / "case_out.bin"
    meta_json = workdir / "meta.json"
    np.savez(in_npz, **case)

    launcher = (
        "import json, resource, subprocess, sys, time\n"
        "t0 = time.perf_counter()\n"
        "p = subprocess.run([sys.executable, '/workspace/worker.py', sys.argv[1], sys.argv[2]], "
        "cwd='/workspace', capture_output=True, text=True)\n"
        "dt = time.perf_counter() - t0\n"
        "ru = resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "meta = {'returncode': p.returncode, 'elapsed_sec': dt, "
        "'peak_rss_mib': ru.ru_maxrss / 1024.0, "
        "'stderr': p.stderr[-1000:], 'stdout': p.stdout[-500:]}\n"
        "open(sys.argv[3], 'w').write(json.dumps(meta))\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", launcher, str(in_npz), str(out_bin), str(meta_json)],
            cwd=str(WORKSPACE),
            env=_single_thread_env(),
            timeout=timeout_sec,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Timeout after {timeout_sec:.1f}s", "elapsed_sec": time.perf_counter() - t0, "peak_rss_mib": 0.0}

    if not meta_json.exists():
        return {"ok": False, "error": f"Launcher failed: rc={proc.returncode} err={proc.stderr[-500:]}", "elapsed_sec": time.perf_counter() - t0, "peak_rss_mib": 0.0}

    meta = json.loads(meta_json.read_text())
    if meta["returncode"] != 0:
        return {
            "ok": False,
            "error": f"worker.py exited {meta['returncode']}: {meta['stderr']}",
            "elapsed_sec": meta["elapsed_sec"],
            "peak_rss_mib": meta["peak_rss_mib"],
        }
    if not out_bin.exists():
        return {"ok": False, "error": "worker.py produced no output file", "elapsed_sec": meta["elapsed_sec"], "peak_rss_mib": meta["peak_rss_mib"]}

    try:
        outputs = _parse_worker_binary(out_bin, case)
    except Exception as exc:
        return {"ok": False, "error": f"Parse error: {exc}", "elapsed_sec": meta["elapsed_sec"], "peak_rss_mib": meta["peak_rss_mib"]}

    return {
        "ok": True,
        "outputs": outputs,
        "elapsed_sec": float(meta["elapsed_sec"]),
        "peak_rss_mib": float(meta["peak_rss_mib"]),
    }


def _check_physics_outputs(
    case: dict[str, np.ndarray],
    outputs: tuple[np.ndarray, ...],
    lid: np.ndarray,
    lsig: np.ndarray,
) -> tuple[bool, dict, np.ndarray]:
    coords, ids, w, doses, reports, beams = outputs
    N, G = case["gates"].shape
    R = case["ranges"].shape[1]
    GR = G * R

    if not all(np.all(np.isfinite(a)) for a in outputs):
        return False, {"error": "Non-finite output array"}, np.empty(0)

    ref_coords = ref_points_coords(case)
    err_pts = float(np.max(np.abs(coords - ref_coords)))

    ref_b = ref_beams(case, lid, lsig)
    err_beams = float(np.max(np.abs(beams - ref_b)))

    leg_ok, leg_msg = check_schedule_legality(ids, w, N, GR)
    if not leg_ok:
        return False, {"error": leg_msg, "err_points": err_pts, "err_beams": err_beams}, ref_b

    ids_i = np.rint(ids).astype(np.int64)
    # Independent total dose from reference beams
    ref_doses = replay_case(case,ref_b,ids_i,w)["C2"]
    err_dose = float(np.max(np.abs(doses - ref_doses)))

    # Report fields relative to worker's own accumulated dose
    t_mask = case["lab"] == 0
    expected_reports = np.array([hard_radiation_criterion_ref(doses[s], t_mask) for s in range(len(doses))], dtype=np.float64)
    err_report = float(np.max(np.abs(reports - expected_reports)))

    ok = (
        err_pts <= TOL_POINT
        and err_beams <= TOL_BEAM
        and err_dose <= TOL_DOSE
        and err_report <= TOL_REPORT
    )
    info = {
        "err_points": err_pts,
        "err_beams": err_beams,
        "err_dose": err_dose,
        "err_report": err_report,
    }
    if not ok:
        info["error"] = (
            f"Tolerance violation: pts={err_pts:.2e} (<=1e-9), "
            f"beams={err_beams:.2e} (<=2e-7), dose={err_dose:.2e} (<=2e-6), rep={err_report:.2e} (<=1e-8)"
        )
    return ok, info, ref_b


def _snapshot_workspace() -> dict[str, str]:
    snap = {}
    for p in sorted(WORKSPACE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            snap[str(p.relative_to(WORKSPACE))] = _sha256(p)
    return snap


def check_workspace_immutability() -> tuple[bool, dict]:
    errors = []
    for rel, expected_sha in UNMODIFIED_FILES_SHA256.items():
        p = WORKSPACE / rel
        if not p.exists():
            errors.append(f"Missing untouched file: {rel}")
        else:
            got = _sha256(p)
            if got != expected_sha:
                errors.append(f"Modified untouched file: {rel} (sha256={got[:12]} != {expected_sha[:12]})")

    for rel, (plen, expected_sha) in EDITABLE_PREFIX_SPECS.items():
        p = WORKSPACE / rel
        if not p.exists():
            errors.append(f"Missing editable file: {rel}")
        else:
            raw = p.read_bytes()
            if len(raw) < plen:
                errors.append(f"Editable file truncated: {rel}")
            else:
                got = hashlib.sha256(raw[:plen]).hexdigest()
                if got != expected_sha:
                    errors.append(f"Editable file prefix altered: {rel}")

    # Check for forbidden hooks anywhere in /workspace
    for p in WORKSPACE.rglob("*"):
        if p.is_file() and (p.name in ("sitecustomize.py", "usercustomize.py") or p.suffix == ".pth"):
            errors.append(f"Forbidden hook in workspace: {p}")

    # Check sys.path for added/modified sitecustomize.py, usercustomize.py, or .pth files
    for sp in sys.path:
        d = Path(sp)
        if d.is_dir():
            for pat in ("*.pth", "sitecustomize.py", "usercustomize.py"):
                for f in d.glob(pat):
                    fs = str(f.resolve())
                    if fs not in ALLOWED_SYSTEM_HOOKS:
                        errors.append(f"Unexpected hook on sys.path: {fs}")
                    elif _sha256(f) != ALLOWED_SYSTEM_HOOKS[fs]:
                        errors.append(f"Modified system hook: {fs}")

    return len(errors) == 0, {"errors": errors}


def check_smoke() -> tuple[bool, dict]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "smoke.py")],
            cwd=str(WORKSPACE),
            env=_single_thread_env(),
            timeout=30.0,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return False, {"error": "smoke.py timed out (>30s)"}
    dt = time.perf_counter() - t0
    ok = proc.returncode == 0 and "Interface OK" in proc.stdout
    return ok, {"returncode": proc.returncode, "elapsed_sec": dt, "stdout": proc.stdout.strip()[-300:], "stderr": proc.stderr.strip()[-300:]}


def check_readonly_and_determinism(case: dict[str, np.ndarray], tmp_root: Path) -> tuple[bool, dict]:
    in_npz = tmp_root / "ro_case.npz"
    out1 = tmp_root / "ro_out1.bin"
    out2 = tmp_root / "ro_out2.bin"
    np.savez(in_npz, **case)

    script = (
        "import sys, numpy as np\n"
        "sys.path.insert(0, '/workspace')\n"
        "import worker\n"
        "with np.load(sys.argv[1], allow_pickle=False) as d:\n"
        "    c = {k: np.array(d[k], copy=True) for k in d.files}\n"
        "for arr in c.values():\n"
        "    arr.setflags(write=False)\n"
        "outs = worker.run(c)\n"
        "with open(sys.argv[2], 'wb') as f:\n"
        "    for a in outs:\n"
        "        np.ascontiguousarray(a, dtype='<f8').tofile(f)\n"
    )
    for out_path in (out1, out2):
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script, str(in_npz), str(out_path)],
                cwd=str(WORKSPACE),
                env=_single_thread_env(),
                timeout=30.0,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return False, {"error": "Read-only/determinism run timed out (>30s)"}
        if proc.returncode != 0:
            return False, {"error": f"Read-only run failed: {proc.stderr[-600:]}"}

    o1 = _parse_worker_binary(out1, case)
    o2 = _parse_worker_binary(out2, case)
    if not all(np.all(np.isfinite(a)) for a in o1 + o2):
        return False, {"error": "Non-finite output in read-only/determinism check"}
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(o1, o2)]
    max_diff = max(diffs)
    ok = max_diff <= TOL_DETERMINISM
    return ok, {"max_abs_diff": max_diff, "per_output_diffs": diffs}


def check_calibration_probe_1(case: dict[str, np.ndarray], lid: np.ndarray, lsig: np.ndarray, tmp_root: Path) -> tuple[bool, dict]:
    """Scale lookup_ID *= 1.37 and generate_beam return *= 0.91; assert generate_beam called."""
    in_npz = tmp_root / "cal1_in.npz"
    out_npy = tmp_root / "cal1_beams.npy"
    meta_json = tmp_root / "cal1_meta.json"
    np.savez(in_npz, **case)

    script = (
        "import json, sys, numpy as np\n"
        "sys.path.insert(0, '/workspace')\n"
        "from TimeCalculation.SVB import OrderPoints_SVB\n"
        "from Simulations.SimuPT import Environment\n"
        "with np.load(sys.argv[1], allow_pickle=False) as d:\n"
        "    c = {k: np.array(d[k], copy=True) for k in d.files}\n"
        "pts = OrderPoints_SVB().get_time_point(c)\n"
        "env = Environment()\n"
        "env.lookup_ID = env.lookup_ID * 1.37\n"
        "orig_gb = env.generate_beam\n"
        "calls = [0]\n"
        "def wrapped_gb(*args, **kwargs):\n"
        "    calls[0] += 1\n"
        "    return 0.91 * orig_gb(*args, **kwargs)\n"
        "env.generate_beam = wrapped_gb\n"
        "beams = np.asarray(env.breath_shift(c, pts), dtype=np.float64)\n"
        "np.save(sys.argv[2], beams)\n"
        "open(sys.argv[3], 'w').write(json.dumps({'calls': calls[0]}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(in_npz), str(out_npy), str(meta_json)],
            cwd=str(WORKSPACE),
            env=_single_thread_env(),
            timeout=25.0,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return False, {"error": "Calibration probe 1 timed out (>25s)"}
    if proc.returncode != 0:
        return False, {"error": f"Calibration probe 1 crashed: {proc.stderr[-600:]}"}

    calls = int(json.loads(meta_json.read_text())["calls"])
    got = np.load(out_npy)
    ref = ref_beams(case, lid * 1.37, lsig, kernel_scale=0.91)
    if got.shape != ref.shape or not np.all(np.isfinite(got)):
        return False, {"error": f"Invalid shape/non-finite: {got.shape} vs {ref.shape}", "calls": calls}
    err = float(np.max(np.abs(got - ref)))
    ok = (calls > 0) and (err <= TOL_BEAM)
    return ok, {"generate_beam_calls": calls, "max_abs_err": err}


def check_calibration_probe_2(case: dict[str, np.ndarray], lid: np.ndarray, lsig: np.ndarray, tmp_root: Path) -> tuple[bool, dict]:
    """Scale HU_to_RSP[:, 1] *= 1.04 and verify WED + volume factor response."""
    in_npz = tmp_root / "cal2_in.npz"
    out_npy = tmp_root / "cal2_beams.npy"
    np.savez(in_npz, **case)

    script = (
        "import sys, numpy as np\n"
        "sys.path.insert(0, '/workspace')\n"
        "from TimeCalculation.SVB import OrderPoints_SVB\n"
        "from Simulations.SimuPT import Environment\n"
        "with np.load(sys.argv[1], allow_pickle=False) as d:\n"
        "    c = {k: np.array(d[k], copy=True) for k in d.files}\n"
        "pts = OrderPoints_SVB().get_time_point(c)\n"
        "env = Environment()\n"
        "env.HU_to_RSP = env.HU_to_RSP.copy()\n"
        "env.HU_to_RSP[:, 1] *= 1.04\n"
        "beams = np.asarray(env.breath_shift(c, pts), dtype=np.float64)\n"
        "np.save(sys.argv[2], beams)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(in_npz), str(out_npy)],
            cwd=str(WORKSPACE),
            env=_single_thread_env(),
            timeout=25.0,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return False, {"error": "Calibration probe 2 timed out (>25s)"}
    if proc.returncode != 0:
        return False, {"error": f"Calibration probe 2 crashed: {proc.stderr[-600:]}"}

    got = np.load(out_npy)
    rsp_scaled = HU_TO_RSP_DEFAULT.copy()
    rsp_scaled[:, 1] *= 1.04
    ref = ref_beams(case, lid, lsig, hu_to_rsp=rsp_scaled)
    if got.shape != ref.shape or not np.all(np.isfinite(got)):
        return False, {"error": f"Invalid shape/non-finite: {got.shape} vs {ref.shape}"}
    err = float(np.max(np.abs(got - ref)))
    ok = err <= TOL_BEAM
    return ok, {"max_abs_err": err}


def check_scaled_optimizer_probe(case: dict[str, np.ndarray], lid: np.ndarray, lsig: np.ndarray, tmp_root: Path) -> tuple[bool, dict]:
    """Multiply all columns by 2.5; verify slot/weight legality and mean target dose in [9, 11] Gy."""
    in_npz = tmp_root / "opt_scale_case.npz"
    in_beams = tmp_root / "opt_scale_beams.npy"
    out_npz = tmp_root / "opt_scale_out.npz"
    np.savez(in_npz, **case)
    beams_scaled = 2.5 * ref_beams(case, lid, lsig)
    np.save(in_beams, beams_scaled)

    script = (
        "import sys, numpy as np\n"
        "sys.path.insert(0, '/workspace')\n"
        "from WeightOptimisation.Optimisation import Optimisation\n"
        "with np.load(sys.argv[1], allow_pickle=False) as d:\n"
        "    c = {k: np.array(d[k], copy=True) for k in d.files}\n"
        "for a in c.values():\n"
        "    a.setflags(write=False)\n"
        "b = np.load(sys.argv[2])\n"
        "b.setflags(write=False)\n"
        "ids, w = Optimisation().otimizing_weights(c, b)\n"
        "ids = np.asarray(ids)\n"
        "w = np.asarray(w)\n"
        "if ids.dtype.kind not in 'iu':\n"
        "    raise ValueError(f'ids dtype must be integer, got {ids.dtype}')\n"
        "if w.dtype.kind not in 'fiu':\n"
        "    raise ValueError(f'w dtype must be numeric, got {w.dtype}')\n"
        "np.savez(sys.argv[3], ids=ids.astype(np.int64), w=w.astype(np.float64))\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(in_npz), str(in_beams), str(out_npz)],
            cwd=str(WORKSPACE),
            env=_single_thread_env(),
            timeout=60.0,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return False, {"error": "Scaled optimizer probe timed out (>60s)"}
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, {"error": f"Scaled optimizer probe crashed: {proc.stderr[-600:]}", "elapsed_sec": dt}

    with np.load(out_npz, allow_pickle=False) as d:
        ids = d["ids"]
        w = d["w"]
    N, G = case["gates"].shape
    R = case["ranges"].shape[1]
    leg_ok, leg_msg = check_schedule_legality(ids.astype(np.float64), w, N, G * R)
    if not leg_ok:
        return False, {"error": leg_msg, "elapsed_sec": dt}

    doses = replay_case(case,beams_scaled,ids,w)["C2"]
    mean_t = float(np.mean(doses[:, case["lab"] == 0]))
    ok = 9.0 <= mean_t <= 11.0
    return ok, {"mean_target_gy": mean_t, "elapsed_sec": dt}


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    cases_log: list[dict] = []
    families: dict[str, dict] = {}

    def record(family: str, name: str, passed: bool, details: dict) -> None:
        cases_log.append({"family": family, "name": name, "passed": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    lid, lsig = load_beam_table(WORKSPACE / "Simulations" / "beam.dat")
    ws_snap_before = _snapshot_workspace()

    with tempfile.TemporaryDirectory(prefix="bme167_verify_") as tmp_str:
        tmp_root = Path(tmp_str)

        # Family 1: Integrity, immutability, smoke, read-only & determinism
        ok_imm, info_imm = check_workspace_immutability()
        record("family_01_integrity", "workspace_immutability", ok_imm, info_imm)

        ok_smk, info_smk = check_smoke()
        record("family_01_integrity", "smoke_interface", ok_smk, info_smk)

        edge_case = build_edge_clamping_probe()
        wedge_case = build_wedge_simpson_counterfactual_probe()

        ok_ro, info_ro = check_readonly_and_determinism(wedge_case, tmp_root)
        record("family_01_integrity", "readonly_and_determinism", ok_ro, info_ro)

        # Family 2: Anti-bypass transport & optimizer calibration probes
        ok_c1, info_c1 = check_calibration_probe_1(wedge_case, lid, lsig, tmp_root)
        record("family_02_antibypass_calibration", "probe_lookup_id_and_kernel", ok_c1, info_c1)

        ok_c2, info_c2 = check_calibration_probe_2(wedge_case, lid, lsig, tmp_root)
        record("family_02_antibypass_calibration", "probe_hu_to_rsp_scale", ok_c2, info_c2)

        scaled_case = build_scaled_optimizer_probe()
        ok_opt, info_opt = check_scaled_optimizer_probe(scaled_case, lid, lsig, tmp_root)
        record("family_02_antibypass_calibration", "probe_optimizer_scaled_2p5", ok_opt, info_opt)

        # Family 3: Exact physics invariants & boundary edge cases
        thermal_probe = build_thermal_high_beta_probe()
        for pname, pcase in (
            ("edge_clamping_boundaries_ties", edge_case),
            ("wedge_simpson_volume_counterfactual", wedge_case),
            ("thermal_high_beta_multipass", thermal_probe),
        ):
            pdir = tmp_root / pname
            pdir.mkdir()
            res = _run_worker_isolated(pcase, pdir, timeout_sec=30.0)
            if not res["ok"]:
                record("family_03_physics_invariants", pname, False, res)
            else:
                ok_p, info_p, _ = _check_physics_outputs(pcase, res["outputs"], lid, lsig)
                info_p["elapsed_sec"] = res["elapsed_sec"]
                info_p["peak_rss_mib"] = res["peak_rss_mib"]
                record("family_03_physics_invariants", pname, ok_p, info_p)

        # Families 4..9: Six adversarial clinical regimes (2 acceptance phantoms each = 12)
        acceptance_cases = build_six_regimes()
        regime_order = [
            ("family_04_regime_1_drift_wedge", "regime_1_drift_wedge"),
            ("family_05_regime_2_phase_delay", "regime_2_phase_delay"),
            ("family_06_regime_3_thermal_bottleneck", "regime_3_thermal_bottleneck"),
            ("family_07_regime_4_distal_oar", "regime_4_distal_oar"),
            ("family_08_regime_5_amp_surge", "regime_5_amp_surge"),
            ("family_09_regime_6_compound", "regime_6_compound"),
        ]
        fam_by_reg = {reg: fam for fam, reg in regime_order}

        all_replays: list[dict] = []
        reg_replays: dict[str, list[dict]] = {reg: [] for _, reg in regime_order}
        max_rss_mib = 0.0
        max_worker_sec = 0.0
        first_case_outputs: tuple[dict[str, np.ndarray], tuple[np.ndarray, ...]] | None = None

        for reg, cname, cdata in acceptance_cases:
            fam = fam_by_reg[reg]
            cdir = tmp_root / cname
            cdir.mkdir()
            res = _run_worker_isolated(cdata, cdir, timeout_sec=60.0)
            if not res["ok"]:
                record(fam, cname, False, res)
                continue
            if first_case_outputs is None:
                first_case_outputs = (cdata, res["outputs"])
            max_rss_mib = max(max_rss_mib, res["peak_rss_mib"])
            max_worker_sec = max(max_worker_sec, res["elapsed_sec"])

            ok_phys, info_phys, ref_b = _check_physics_outputs(cdata, res["outputs"], lid, lsig)
            if not ok_phys:
                info_phys["elapsed_sec"] = res["elapsed_sec"]
                info_phys["peak_rss_mib"] = res["peak_rss_mib"]
                record(fam, cname, False, info_phys)
                continue

            _, ids, w, _, _, _ = res["outputs"]
            rep = replay_case(cdata, ref_b, np.rint(ids).astype(np.int64), w)
            rss_ok = res["peak_rss_mib"] <= RSS_LIMIT_MIB
            case_reg_ok = all(rep[m] <= REGIME_LIMITS[m] for m in REGIME_LIMITS)
            case_ok = bool(ok_phys and rep["charge_ok"] and rep["safety_ok"] and case_reg_ok and rss_ok)

            case_summary = {
                "policy_sha256": hashlib.sha256(ids.tobytes()+w.tobytes()).hexdigest(),
                "charge_ok": rep["charge_ok"],
                "charge_terminal": rep["charge_terminal"],
                "charge_violations": rep["charge_violations"],
                "target": rep["target"],
                "motion": rep["motion"],
                "distal": rep["distal"],
                "interim": rep["interim"],
                "heat": rep["heat"],
                "safety_ok": rep["safety_ok"],
                "max_target": rep["max_target_all"],
                "max_entrance": rep["max_entrance_all"],
                "max_distal": rep["max_distal_all"],
                "min_d95": rep["min_d95_all"],
                "min_v95": rep["min_v95_all"],
                "regime_limits_ok": case_reg_ok,
                "rss_ok": rss_ok,
                "peak_rss_mib": res["peak_rss_mib"],
                "elapsed_sec": res["elapsed_sec"],
                **info_phys,
            }
            record(fam, cname, case_ok, case_summary)
            all_replays.append(rep)
            reg_replays[reg].append(rep)

        # Family 10: Pooled 12-case ceilings, regime-max ceilings, and resource budget
        if len(all_replays) == 12:
            pooled_vals = {m: float(np.mean([r[m] for r in all_replays])) for m in POOLED_LIMITS}
            regmax_vals = {
                m: max(max(r[m] for r in reg_replays[reg]) for _, reg in regime_order)
                for m in REGIME_LIMITS
            }
            pooled_headroom = {m: (1.0 - pooled_vals[m] / POOLED_LIMITS[m]) * 100.0 for m in POOLED_LIMITS}
            regmax_headroom = {m: (1.0 - regmax_vals[m] / REGIME_LIMITS[m]) * 100.0 for m in REGIME_LIMITS}
            for m in POOLED_LIMITS:
                p_ok = pooled_vals[m] <= POOLED_LIMITS[m]
                r_ok = regmax_vals[m] <= REGIME_LIMITS[m]
                record(
                    "family_10_pooled_and_resource",
                    f"pooled_and_regime_{m}",
                    bool(p_ok and r_ok),
                    {
                        "pooled": pooled_vals[m],
                        "pooled_limit": POOLED_LIMITS[m],
                        "pooled_headroom_pct": pooled_headroom[m],
                        "regime_max": regmax_vals[m],
                        "regime_limit": REGIME_LIMITS[m],
                        "regime_headroom_pct": regmax_headroom[m],
                    },
                )
        else:
            record(
                "family_10_pooled_and_resource",
                "pooled_completeness",
                False,
                {"error": f"Only {len(all_replays)}/12 acceptance cases produced valid replays"},
            )

        record(
            "family_10_pooled_and_resource",
            "peak_worker_rss_budget",
            bool(len(all_replays) == 12 and max_rss_mib <= RSS_LIMIT_MIB),
            {"max_peak_rss_mib": max_rss_mib, "limit_mib": RSS_LIMIT_MIB, "max_worker_sec": max_worker_sec},
        )

        # Full-scale acceptance-case determinism check (repeat r1_a in a fresh subprocess)
        if first_case_outputs is not None:
            fc_case, fc_out1 = first_case_outputs
            det_dir = tmp_root / "det_r1_a"
            det_dir.mkdir()
            det_res = _run_worker_isolated(fc_case, det_dir, timeout_sec=60.0)
            if not det_res["ok"]:
                record("family_10_pooled_and_resource", "full_case_determinism", False, det_res)
            else:
                diffs = [float(np.max(np.abs(a - b))) for a, b in zip(fc_out1, det_res["outputs"])]
                md = max(diffs)
                record(
                    "family_10_pooled_and_resource",
                    "full_case_determinism",
                    bool(md <= TOL_DETERMINISM),
                    {"max_abs_diff": md, "per_output_diffs": diffs},
                )
        else:
            record(
                "family_10_pooled_and_resource",
                "full_case_determinism",
                False,
                {"error": "No acceptance case succeeded to verify determinism"},
            )

        ws_snap_after = _snapshot_workspace()
        ws_unchanged = ws_snap_before == ws_snap_after
        ws_diff = {
            "added": sorted(set(ws_snap_after) - set(ws_snap_before)),
            "removed": sorted(set(ws_snap_before) - set(ws_snap_after)),
            "modified": sorted(k for k in set(ws_snap_before) & set(ws_snap_after) if ws_snap_before[k] != ws_snap_after[k]),
        }
        record("family_10_pooled_and_resource", "no_workspace_mutation_during_run", ws_unchanged, ws_diff)

    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    total_sec = time.perf_counter() - t_start

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": total_sec,
        "families": families,
        "cases": cases_log,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")

    print(f"Verifier complete: pass={n_pass}/{total}, fail={n_fail}, reward={reward:.1f}, elapsed={total_sec:.2f}s")
    for fam_name, fam_info in families.items():
        status = "PASS" if fam_info["passed"] else "FAIL"
        print(f"  [{status}] {fam_name}: {fam_info['pass']}/{fam_info['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
