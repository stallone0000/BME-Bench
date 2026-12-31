"""Hidden verifier for dynamic rotational angiography (CONTRACT.md)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import select
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from study_synth import (
    B_SEGMENTS,
    H_SIDE,
    K_KNOTS,
    N_TOTAL,
    REGIME_SPECS,
    generate_study,
    grading_cameras_and_times,
    load_render_lib,
    make_blank_probe,
    render_stack,
)

# Exact ceilings from CONTRACT.md
CEILINGS = {
    'pooled_cross_regime_sla': {'View': 0.047187, 'Thin': 0.10826, 'Change': 0.23616, 'Width': 0.025574, 'Motion': 0.058772, 'Quiet': 0.009386},
    'regime_f20_persistence': {'View': 0.043894, 'Thin': 0.10183, 'Change': 0.22394, 'Width': 0.024361, 'Motion': 0.058359, 'Quiet': 0.0089973},
    'regime_f19_readout_motion': {'View': 0.046297, 'Thin': 0.10685, 'Change': 0.23362, 'Width': 0.024482, 'Motion': 0.063919, 'Quiet': 0.0093957},
    'regime_f18_rapid_mixed_flow': {'View': 0.056152, 'Thin': 0.12803, 'Change': 0.26714, 'Width': 0.027375, 'Motion': 0.061659, 'Quiet': 0.010217},
    'regime_f17_limited_arc_crowding': {'View': 0.049712, 'Thin': 0.11178, 'Change': 0.2522, 'Width': 0.028012, 'Motion': 0.059159, 'Quiet': 0.0099666},
}

STUDIES_PER_REGIME = 48
WALL_LIMIT_SEC = 585.0
RSS_LIMIT_MIB = 3072.0
SEED_BASE = 0


def load_reference_api():
    """Import untouched original modules from /opt/reference_api in isolation."""
    ref_root = "/opt/reference_api"
    saved_path = list(sys.path)
    saved_mods = {}
    for name in list(sys.modules.keys()):
        if name in ("utils", "scene", "gaussian_renderer", "driver") or name.startswith(("utils.", "scene.", "gaussian_renderer.")):
            saved_mods[name] = sys.modules.pop(name)
    try:
        sys.path.insert(0, ref_root)
        import gaussian_renderer as ref_gr
        from scene.gaussian_model import GaussianModel as RefGM
        api = {
            "GaussianModel": RefGM,
            "project": ref_gr.project,
            "opacity_at": ref_gr.opacity_at,
        }
    finally:
        for name in list(sys.modules.keys()):
            if name in ("utils", "scene", "gaussian_renderer", "driver") or name.startswith(("utils.", "scene.", "gaussian_renderer.")):
                sys.modules.pop(name, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path
    return api


def _read_bytes(p: Path) -> bytes | None:
    try:
        return p.read_bytes()
    except OSError:
        return None


def check_filesystem_integrity():
    """Verify required edits, protected immutability, and utils/ cleanliness."""
    ref = Path("/opt/reference_api")
    ws = Path("/workspace")
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    for rel in ["gaussian_renderer/__init__.py", "scene/gaussian_model.py"]:
        b_ref = _read_bytes(ref / rel)
        b_ws = _read_bytes(ws / rel)
        ok = (b_ref is not None and b_ws is not None and b_ref != b_ws)
        add(f"modified:{rel}", ok, "changed" if ok else "missing or byte-identical to starter")

    for rel in ["driver.py", "scene/__init__.py"]:
        b_ref = _read_bytes(ref / rel)
        b_ws = _read_bytes(ws / rel)
        ok = (b_ref is not None and b_ws is not None and b_ref == b_ws)
        add(f"protected:{rel}", ok, "unchanged" if ok else "missing or modified")

    # utils/ exact file set (ignoring __pycache__, .pyc, .pyo)
    ref_utils = {}
    for p in sorted((ref / "utils").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"):
            ref_utils[str(p.relative_to(ref / "utils"))] = p.read_bytes()

    ws_utils = {}
    if (ws / "utils").is_dir():
        for p in sorted((ws / "utils").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"):
                ws_utils[str(p.relative_to(ws / "utils"))] = p.read_bytes()

    extra = sorted(set(ws_utils.keys()) - set(ref_utils.keys()))
    missing = sorted(set(ref_utils.keys()) - set(ws_utils.keys()))
    changed = sorted(k for k in (set(ref_utils.keys()) & set(ws_utils.keys())) if ref_utils[k] != ws_utils[k])
    ok_utils = (not extra and not missing and not changed)
    detail = "exact match" if ok_utils else f"extra={extra} missing={missing} changed={changed}"
    add("protected:utils_tree", ok_utils, detail)
    return checks


def _send_fd(fd: int, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    data = struct.pack("<Q", len(payload)) + payload
    view = memoryview(data)
    written = 0
    while written < len(data):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise BrokenPipeError("Worker input pipe closed")
        written += n


def _read_exact_fd(fd: int, nbytes: int, deadline: float) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Verifier wall-time limit exceeded while waiting for worker")
        r, _, _ = select.select([fd], [], [], min(rem, 5.0))
        if not r:
            continue
        chunk = os.read(fd, nbytes - len(buf))
        if not chunk:
            raise EOFError("Worker closed output pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_fd(fd: int, deadline: float):
    hdr = _read_exact_fd(fd, 8, deadline)
    (nbytes,) = struct.unpack("<Q", hdr)
    payload = _read_exact_fd(fd, nbytes, deadline)
    return pickle.loads(payload)


def validate_output_arrays(result, N: int, B: int, F: int, K: int = K_KNOTS):
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        return False, f"expected 3-tuple (P, R, D), got {type(result).__name__}"
    P, R, D = result
    specs = [
        ("P", P, (N, K), 0.0, 0.8),
        ("R", R, (B,), 0.6, 1.4),
        ("D", D, (F, 2), -2.0, 2.0),
    ]
    for name, arr, shape, lo, hi in specs:
        if not isinstance(arr, np.ndarray):
            return False, f"{name} is not np.ndarray ({type(arr).__name__})"
        if arr.dtype != np.float64:
            return False, f"{name} dtype is {arr.dtype}, expected float64"
        if arr.shape != shape:
            return False, f"{name} shape is {arr.shape}, expected {shape}"
        if not np.all(np.isfinite(arr)):
            return False, f"{name} contains non-finite values"
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mn < lo or mx > hi:
            return False, f"{name} out of bounds [{lo}, {hi}]: [{mn}, {mx}]"
    return True, "ok"


def rel_err(A: np.ndarray, T: np.ndarray) -> float:
    num = float(np.sum((A - T) ** 2, dtype=np.float64))
    den = float(np.sum(T ** 2, dtype=np.float64))
    return float(np.sqrt(num / den))


def score_study(scan, truth, pred, ref_api, render_lib, grade_cams, grade_times):
    P_pred, R_pred, D_pred = pred
    P_true, R_true, D_true = truth["P"], truth["R"], truth["D"]

    pc_true = ref_api["GaussianModel"](scan)
    pc_true._time_opacity = P_true
    uv_g, ax_g, rad_g = ref_api["project"](pc_true, grade_cams, H_SIDE)
    zero_shift = np.zeros((len(grade_times), 2), dtype=np.float64)

    ops_true = np.vstack([ref_api["opacity_at"](pc_true, float(t)) for t in grade_times])
    views_true = render_stack(render_lib, uv_g, zero_shift, ax_g, rad_g, scan["branch"], R_true, ops_true, H_SIDE)

    pc_pred = ref_api["GaussianModel"](scan)
    pc_pred._time_opacity = P_pred
    ops_pred = np.vstack([ref_api["opacity_at"](pc_pred, float(t)) for t in grade_times])
    views_pred = render_stack(render_lib, uv_g, zero_shift, ax_g, rad_g, scan["branch"], R_pred, ops_pred, H_SIDE)

    thin_mask = scan["scale"][:, 1] < 0.75
    quiet_mask = P_true < 0.065

    m_view = rel_err(views_pred, views_true)
    m_thin = rel_err(P_pred[thin_mask], P_true[thin_mask])
    m_change = rel_err(np.diff(P_pred, axis=1), np.diff(P_true, axis=1))
    m_width = float(np.mean(np.abs(R_pred - R_true)))
    m_motion = float(np.mean(np.hypot(D_pred[:, 0] - D_true[:, 0], D_pred[:, 1] - D_true[:, 1])))
    m_quiet = float(np.sqrt(np.mean((P_pred[quiet_mask] - P_true[quiet_mask]) ** 2)))

    return {
        "View": m_view,
        "Thin": m_thin,
        "Change": m_change,
        "Width": m_width,
        "Motion": m_motion,
        "Quiet": m_quiet,
    }


def _close_match(cand, ref, atol=1e-12, rtol=1e-12):
    if not isinstance(cand, np.ndarray) or cand.shape != ref.shape:
        return False, f"shape/type mismatch: {type(cand).__name__} {getattr(cand, 'shape', None)} vs {ref.shape}"
    if not np.all(np.isfinite(cand)):
        return False, "non-finite values"
    diff = np.abs(cand - ref)
    tol = atol + rtol * np.abs(ref)
    if np.all(diff <= tol):
        return True, f"max_err={float(np.max(diff)):.3e}"
    return False, f"max_err={float(np.max(diff)):.3e} exceeds tol"


def write_outputs(out_dir: Path, families: dict, cases: list, metrics_summary: dict, timings: dict, all_passed: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    payload = {
        "counts": {
            "total": len(cases),
            "pass": n_pass,
            "fail": n_fail,
        },
        "all_passed": bool(all_passed),
        "families": families,
        "metrics": metrics_summary,
        "timings": timings,
        "cases": cases,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n")


def main():
    t_start = time.monotonic()
    deadline = t_start + WALL_LIMIT_SEC

    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", required=True)
    parser.add_argument("--out-dir", default="/logs/verifier")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    cases = []
    families = {}
    metrics_summary = {}
    timings = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Static filesystem integrity checks
    fs_checks = check_filesystem_integrity()
    for chk in fs_checks:
        record_case("integrity_and_anti_bypass", chk["name"], chk["passed"], chk["detail"])

    ref_api = load_reference_api()
    render_lib = load_render_lib(args.lib)
    grade_cams, grade_times = grading_cameras_and_times()

    # Pre-generate all 192 studies deterministically in parent (never exposed to worker)
    t_gen0 = time.monotonic()
    study_bank = []
    for r_idx, (reg_name, reg_F) in enumerate(REGIME_SPECS):
        for s_idx in range(STUDIES_PER_REGIME):
            block, offset = divmod(s_idx, 16)
            base = (4268401, 78336333276927, 78730472668539)[block]
            seed = SEED_BASE + base + r_idx * 1000 + offset
            scan, truth = generate_study(seed, reg_F, ref_api, render_lib)
            study_bank.append((reg_name, reg_F, s_idx, scan, truth))
    # Interleave study execution order deterministically to prevent regime-order exploitation
    perm_rng = np.random.Generator(np.random.PCG64(SEED_BASE + 99999))
    exec_order = perm_rng.permutation(len(study_bank)).tolist()
    timings["synth_sec"] = round(time.monotonic() - t_gen0, 3)

    # Spawn ONE isolated worker subprocess with private binary IPC pipes
    p2w_r, p2w_w = os.pipe()
    w2p_r, w2p_w = os.pipe()
    worker_script = str(Path(__file__).resolve().parent / "worker_runner.py")
    proc = subprocess.Popen(
        [sys.executable, worker_script, "--in-fd", str(p2w_r), "--out-fd", str(w2p_w)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=None,
        pass_fds=(p2w_r, w2p_w),
        close_fds=True,
    )
    os.close(p2w_r)
    os.close(w2p_w)

    peak_rss_mib = 0.0
    worker_alive = True
    fatal_error = None
    regime_scores = {reg_name: [] for reg_name, _ in REGIME_SPECS}
    all_outputs_valid = False
    first_protocol_err = ""

    def update_rss(resp):
        nonlocal peak_rss_mib
        if isinstance(resp, dict) and "rss" in resp:
            peak_rss_mib = max(peak_rss_mib, float(resp["rss"][0]))

    early = False
    try:
        # Import handshake
        imp_resp = _recv_fd(w2p_r, deadline)
        update_rss(imp_resp)
        if not imp_resp.get("ok"):
            fatal_error = f"worker import failed: {imp_resp.get('error')}"
            record_case("integrity_and_anti_bypass", "worker_import", False, fatal_error)
            worker_alive = False
        else:
            record_case("integrity_and_anti_bypass", "worker_import", True, "ok")

        # 2. Reference API parity probe
        if worker_alive:
            probe_scan = study_bank[0][3]
            probe_rng = np.random.Generator(np.random.PCG64(SEED_BASE + 77))
            offset_table = probe_rng.uniform(0.0, 0.5, size=(N_TOTAL, K_KNOTS))
            probe_times = [0.0, 0.13, 0.5, 0.87, 1.0]
            probe_cams = grade_cams[:4]

            _send_fd(p2w_w, {
                "cmd": "api_probe",
                "scan": probe_scan,
                "offset_table": offset_table,
                "probe_times": probe_times,
                "probe_cams": probe_cams,
                "side": H_SIDE,
            })
            resp = _recv_fd(w2p_r, deadline)
            update_rss(resp)
            if not resp.get("ok"):
                record_case("integrity_and_anti_bypass", "reference_api_parity", False, str(resp.get("error")))
            else:
                ref_pc = ref_api["GaussianModel"](probe_scan)
                ref_pc._time_opacity = offset_table.copy()
                ref_cov1 = ref_pc.get_covariance(1)
                ref_cov_mod = ref_pc.get_covariance(np.array([0, 1, 1]))
                ref_uv, ref_ax, ref_rad = ref_api["project"](ref_pc, probe_cams, H_SIDE)
                ref_ops = [ref_api["opacity_at"](ref_pc, float(t)) for t in probe_times]

                checks_api = [
                    ("api_get_covariance_1", resp["cov1"], ref_cov1),
                    ("api_get_covariance_011", resp["cov_mod"], ref_cov_mod),
                    ("api_project_uv", resp["uv"], ref_uv),
                    ("api_project_axial", resp["axial"], ref_ax),
                    ("api_project_radial", resp["radial"], ref_rad),
                ]
                for idx_t, t_val in enumerate(probe_times):
                    checks_api.append((f"api_opacity_at_{t_val}", resp["ops"][idx_t], ref_ops[idx_t]))
                for cname, c_arr, r_arr in checks_api:
                    ok_m, det_m = _close_match(c_arr, r_arr)
                    record_case("integrity_and_anti_bypass", cname, ok_m, det_m)

        # 3. Blank smoke probe
        if worker_alive:
            blank_scan = make_blank_probe()
            _send_fd(p2w_w, {"cmd": "reconstruct", "scan": blank_scan})
            resp = _recv_fd(w2p_r, deadline)
            update_rss(resp)
            if not resp.get("ok"):
                record_case("blank_probe_and_determinism", "blank_probe", False, str(resp.get("error")))
                worker_alive = False
            else:
                trace_ok = (resp["trace"] == ["project", "prepare", "fit"])
                imm_ok = bool(resp["immutable"])
                arr_ok, arr_det = validate_output_arrays(resp["result"], N=6, B=1, F=3, K=10)
                ok_b = trace_ok and imm_ok and arr_ok
                det_b = f"trace={resp['trace']} immutable={imm_ok} arrays={arr_det}"
                record_case("blank_probe_and_determinism", "blank_probe", ok_b, det_b)

        # 4. Run all 192 graded studies in interleaved order
        first_exec_idx = exec_order[0]
        first_pred = None
        all_traces_ok = True
        all_immutable_ok = True
        all_outputs_valid = True
        first_protocol_err = ""

        t_run0 = time.monotonic()
        if worker_alive:
            for step_i, bank_idx in enumerate(exec_order):
                reg_name, reg_F, s_idx, scan, truth = study_bank[bank_idx]
                _send_fd(p2w_w, {"cmd": "reconstruct", "scan": scan})
                resp = _recv_fd(w2p_r, deadline)
                update_rss(resp)
                if not resp.get("ok"):
                    fatal_error = f"crash on {reg_name}[{s_idx}]: {resp.get('error')}"
                    all_outputs_valid = False
                    worker_alive = False
                    break
                if resp["trace"] != ["project", "prepare", "fit"]:
                    all_traces_ok = False
                    if not first_protocol_err:
                        first_protocol_err = f"bad trace on {reg_name}[{s_idx}]: {resp['trace']}"
                if not resp["immutable"]:
                    all_immutable_ok = False
                    if not first_protocol_err:
                        first_protocol_err = f"input mutated on {reg_name}[{s_idx}]"
                ok_arr, det_arr = validate_output_arrays(resp["result"], N=N_TOTAL, B=B_SEGMENTS, F=reg_F, K=K_KNOTS)
                if not ok_arr:
                    all_outputs_valid = False
                    if not first_protocol_err:
                        first_protocol_err = f"invalid output on {reg_name}[{s_idx}]: {det_arr}"
                    break
                if step_i == 0:
                    first_pred = resp["result"]
                sc = score_study(scan, truth, resp["result"], ref_api, render_lib, grade_cams, grade_times)
                regime_scores[reg_name].append(sc)
                # Errors are nonnegative. Stop only if every regime and
                # the pool already exceed a common ceiling axis.
                if step_i + 1 < len(study_bank):
                    early = any(all(sum(z[m] for z in rows) >
                                    STUDIES_PER_REGIME * CEILINGS[name][m]
                                    for name,rows in regime_scores.items())
                                for m in sc)
                    if early:
                        break
        timings["reconstruct_and_score_sec"] = round(time.monotonic() - t_run0, 3)

        record_case(
            "integrity_and_anti_bypass",
            "call_chain_all_studies",
            all_traces_ok and worker_alive and all_outputs_valid,
            "ok" if (all_traces_ok and worker_alive and all_outputs_valid) else (first_protocol_err or fatal_error or "incomplete"),
        )
        record_case(
            "integrity_and_anti_bypass",
            "input_immutability_all_studies",
            all_immutable_ok and worker_alive and all_outputs_valid,
            "ok" if (all_immutable_ok and worker_alive and all_outputs_valid) else (first_protocol_err or fatal_error or "incomplete"),
        )

        # 5. Determinism repeat of first graded scan
        if worker_alive and all_outputs_valid and first_pred is not None:
            reg_name0, reg_F0, s_idx0, scan0, _ = study_bank[first_exec_idx]
            _send_fd(p2w_w, {"cmd": "reconstruct", "scan": scan0})
            resp = _recv_fd(w2p_r, deadline)
            update_rss(resp)
            if not resp.get("ok"):
                record_case("blank_probe_and_determinism", "repeat_determinism", False, str(resp.get("error")))
            else:
                ok_arr, det_arr = validate_output_arrays(resp["result"], N=N_TOTAL, B=B_SEGMENTS, F=reg_F0, K=K_KNOTS)
                if not ok_arr or resp["trace"] != ["project", "prepare", "fit"] or not resp["immutable"]:
                    record_case("blank_probe_and_determinism", "repeat_determinism", False, f"protocol/output failed: {det_arr}")
                else:
                    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(resp["result"], first_pred)]
                    max_diff = max(diffs)
                    record_case(
                        "blank_probe_and_determinism",
                        "repeat_determinism",
                        max_diff <= 1e-9,
                        f"max_abs_diff={max_diff:.3e} (limit 1e-9)",
                    )
        else:
            record_case("blank_probe_and_determinism", "repeat_determinism", False, fatal_error or first_protocol_err or "skipped after prior failure")

        # Clean shutdown of worker
        if worker_alive:
            try:
                _send_fd(p2w_w, {"cmd": "shutdown"})
                sresp = _recv_fd(w2p_r, deadline)
                update_rss(sresp)
            except Exception:
                pass

    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        record_case("integrity_and_anti_bypass", "worker_execution", False, fatal_error)
    finally:
        try:
            os.close(p2w_w)
        except OSError:
            pass
        try:
            os.close(w2p_r)
        except OSError:
            pass
        try:
            stdout_bytes, _ = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout_bytes, _ = proc.communicate()

    # Zero-stdout check
    stdout_ok = (len(stdout_bytes) == 0)
    stdout_det = "empty" if stdout_ok else f"non-empty stdout ({len(stdout_bytes)} bytes): {stdout_bytes[:200]!r}"
    record_case("integrity_and_anti_bypass", "zero_stdout", stdout_ok, stdout_det)

    # 6. Score all 4 regimes and pooled SLA (30 mandatory metrics)
    metric_names = ["View", "Thin", "Change", "Width", "Motion", "Quiet"]
    if early:
        timings["studies_before_irrevocable_failure"] = sum(map(len, regime_scores.values()))
    regime_means = {}
    for reg_name, _ in REGIME_SPECS:
        sc_list = regime_scores.get(reg_name, [])
        if (early or len(sc_list) == STUDIES_PER_REGIME) and all_outputs_valid:
            means = {m: float(np.sum([s[m] for s in sc_list]) / STUDIES_PER_REGIME) for m in metric_names}
            regime_means[reg_name] = means
            metrics_summary[reg_name] = {}
            for m in metric_names:
                val = means[m]
                lim = CEILINGS[reg_name][m]
                headroom_pct = (lim - val) / lim * 100.0
                metrics_summary[reg_name][m] = {"lower_bound_only": early, "value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 2)}
                record_case(
                    reg_name,
                    f"{reg_name}:{m}",
                    val <= lim,
                    ("optimistic lower bound " if early else "") + f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)",
                    {"value": val, "ceiling": lim},
                )
        else:
            for m in metric_names:
                record_case(reg_name, f"{reg_name}:{m}", False, f"incomplete ({len(sc_list)}/{STUDIES_PER_REGIME}): {fatal_error or first_protocol_err}")

    if len(regime_means) == len(REGIME_SPECS):
        metrics_summary["pooled_cross_regime_sla"] = {}
        for m in metric_names:
            val = float(np.mean([regime_means[rn][m] for rn, _ in REGIME_SPECS]))
            lim = CEILINGS["pooled_cross_regime_sla"][m]
            headroom_pct = (lim - val) / lim * 100.0
            metrics_summary["pooled_cross_regime_sla"][m] = {"lower_bound_only": early, "value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 2)}
            record_case(
                "pooled_cross_regime_sla",
                f"pooled:{m}",
                val <= lim,
                ("optimistic lower bound " if early else "") + f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)",
                {"value": val, "ceiling": lim},
            )
    else:
        for m in metric_names:
            record_case("pooled_cross_regime_sla", f"pooled:{m}", False, "incomplete regimes")

    # 7. Resource and wall-time budgets
    total_wall = time.monotonic() - t_start
    timings["total_wall_sec"] = round(total_wall, 3)
    timings["peak_rss_mib"] = round(peak_rss_mib, 2)

    record_case(
        "blank_probe_and_determinism",
        "peak_rss_budget",
        peak_rss_mib <= RSS_LIMIT_MIB,
        f"{peak_rss_mib:.2f} MiB <= {RSS_LIMIT_MIB:.1f} MiB",
    )
    record_case(
        "blank_probe_and_determinism",
        "wall_time_budget",
        total_wall <= WALL_LIMIT_SEC,
        f"{total_wall:.2f} s <= {WALL_LIMIT_SEC:.1f} s",
    )

    all_passed = not early and all(c["passed"] for c in cases) and (fatal_error is None)
    write_outputs(out_dir, families, cases, metrics_summary, timings, all_passed)


if __name__ == "__main__":
    main()
