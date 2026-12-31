"""Offline reconstruction verification with independent clean rerendering."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

from phantom_gen import (
    B_FIXED,
    H_FIXED,
    K_FIXED,
    N_FIXED,
    REGIME_SPECS,
    generate_study,
    grading_cameras,
)


POOLED_LIMITS = {'view_err': 0.0528, 'thin_err': 0.152, 'diff_err': 0.253, 'width_err': 0.0482, 'shift_err': 0.0905, 'quiet_err': 0.00499}

# In descending order of the number of exposures.
CAPS = [
    {'view_err': 0.05, 'thin_err': 0.143, 'diff_err': 0.233, 'width_err': 0.0466, 'shift_err': 0.0905, 'quiet_err': 0.00473},
    {'view_err': 0.052, 'thin_err': 0.146, 'diff_err': 0.258, 'width_err': 0.049, 'shift_err': 0.0859, 'quiet_err': 0.00516},
    {'view_err': 0.0583, 'thin_err': 0.171, 'diff_err': 0.27, 'width_err': 0.0503, 'shift_err': 0.0847, 'quiet_err': 0.00543},
    {'view_err': 0.055, 'thin_err': 0.159, 'diff_err': 0.27, 'width_err': 0.0501, 'shift_err': 0.1095, 'quiet_err': 0.00516},
]
STUDIES_PER_REGIME = 28
MAX_RSS_MB = 3072.0
MAX_RUNTIME_SEC = 585.0


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _load_reference_api():
    """Load untouched original reference geometry & opacity modules from /opt/reference_api."""
    ref_root = "/opt/reference_api"
    orig_path = list(sys.path)
    # Remove /workspace if present and put /opt/reference_api first in an isolated namespace
    saved_modules = {}
    for mod_name in list(sys.modules.keys()):
        if mod_name in ("utils", "scene", "gaussian_renderer", "driver") or mod_name.startswith(
            ("utils.", "scene.", "gaussian_renderer.")
        ):
            saved_modules[mod_name] = sys.modules.pop(mod_name)
    try:
        sys.path = [ref_root] + [p for p in orig_path if p != "/workspace"]
        import scene.gaussian_model as ref_gm
        import gaussian_renderer as ref_gr
        return ref_gm.GaussianModel, ref_gr.project, ref_gr.opacity_at
    finally:
        for mod_name in list(sys.modules.keys()):
            if mod_name in ("utils", "scene", "gaussian_renderer", "driver") or mod_name.startswith(
                ("utils.", "scene.", "gaussian_renderer.")
            ):
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_modules)
        sys.path = orig_path


class FastRenderer:
    def __init__(self, lib_path: str, ref_gm_cls, ref_project, ref_opacity_at):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.render_stack.argtypes = [
            ctypes.POINTER(ctypes.c_double),  # uv
            ctypes.POINTER(ctypes.c_double),  # axial
            ctypes.POINTER(ctypes.c_double),  # radial
            ctypes.POINTER(ctypes.c_double),  # alpha
            ctypes.POINTER(ctypes.c_int64),   # branch
            ctypes.POINTER(ctypes.c_double),  # R
            ctypes.POINTER(ctypes.c_double),  # D
            ctypes.c_int32,                   # F
            ctypes.c_int32,                   # N
            ctypes.c_int32,                   # B
            ctypes.c_int32,                   # H
            ctypes.POINTER(ctypes.c_double),  # out
        ]
        self.lib.render_stack.restype = None
        self.ref_gm_cls = ref_gm_cls
        self.ref_project = ref_project
        self.ref_opacity_at = ref_opacity_at

    def render(
        self,
        scan_stub: dict,
        P: np.ndarray,
        R: np.ndarray,
        D: np.ndarray,
        cameras: np.ndarray,
        times: np.ndarray,
        H: int,
    ) -> np.ndarray:
        pc = self.ref_gm_cls(scan_stub)
        pc._time_opacity = np.ascontiguousarray(P, dtype=np.float64)
        uv, axial, radial = self.ref_project(pc, cameras, H)
        alpha = np.stack([self.ref_opacity_at(pc, float(t)) for t in times], axis=0)

        uv_c = np.ascontiguousarray(uv, dtype=np.float64)
        ax_c = np.ascontiguousarray(axial, dtype=np.float64)
        rad_c = np.ascontiguousarray(radial, dtype=np.float64)
        alpha_c = np.ascontiguousarray(alpha, dtype=np.float64)
        branch_c = np.ascontiguousarray(scan_stub["branch"], dtype=np.int64)
        R_c = np.ascontiguousarray(R, dtype=np.float64)
        D_c = np.ascontiguousarray(D, dtype=np.float64)

        F_n = int(cameras.shape[0])
        N_n = int(scan_stub["xyz"].shape[0])
        B_n = int(R_c.shape[0])
        out = np.empty((F_n, H, H), dtype=np.float64)

        self.lib.render_stack(
            uv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ax_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rad_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            alpha_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            branch_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            R_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            D_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(F_n),
            ctypes.c_int32(N_n),
            ctypes.c_int32(B_n),
            ctypes.c_int32(H),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("Worker IPC pipe closed unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_obj(fd: int, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    mv = memoryview(hdr + payload)
    sent = 0
    while sent < len(mv):
        sent += os.write(fd, mv[sent:])


def _recv_obj(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


class WorkerClient:
    def __init__(self, worker_script: str, stdout_capture_path: str):
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        os.set_inheritable(self.p2c_r, True)
        os.set_inheritable(self.c2p_w, True)
        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        self.proc = subprocess.Popen(
            [
                sys.executable,
                worker_script,
                str(self.p2c_r),
                str(self.c2p_w),
                stdout_capture_path,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=sys.stderr,
            pass_fds=(self.p2c_r, self.c2p_w),
            cwd="/workspace",
            env=env,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)

    def recv(self):
        return _recv_obj(self.c2p_r)

    def call(self, req: dict) -> dict:
        _send_obj(self.p2c_w, req)
        return _recv_obj(self.c2p_r)

    def close(self):
        try:
            _send_obj(self.p2c_w, {"op": "quit"})
            _recv_obj(self.c2p_r)
        except Exception:
            pass
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def _rel_l2(a: np.ndarray, t: np.ndarray) -> float:
    num = float(np.sum((a - t) ** 2, dtype=np.float64))
    den = float(np.sum(t ** 2, dtype=np.float64))
    return float(np.sqrt(num / den))


def _compute_study_metrics(
    renderer: FastRenderer,
    scan: dict,
    truth: dict,
    P_pred: np.ndarray,
    R_pred: np.ndarray,
    D_pred: np.ndarray,
    g_cams: np.ndarray,
    g_times: np.ndarray,
) -> dict:
    P_true = truth["P"]
    R_true = truth["R"]
    D_true = truth["D"]

    zero_D = np.zeros((14, 2), dtype=np.float64)
    I_true = renderer.render(scan, P_true, R_true, zero_D, g_cams, g_times, H_FIXED)
    I_pred = renderer.render(scan, P_pred, R_pred, zero_D, g_cams, g_times, H_FIXED)

    view_err = _rel_l2(I_pred, I_true)

    thin_mask = scan["scale"][:, 1] < 0.75
    thin_err = _rel_l2(P_pred[thin_mask], P_true[thin_mask])

    diff_pred = P_pred[:, 1:] - P_pred[:, :-1]
    diff_true = P_true[:, 1:] - P_true[:, :-1]
    diff_err = _rel_l2(diff_pred, diff_true)

    B = int(R_true.shape[0])
    width_err = float(np.sqrt(np.sum((R_pred - R_true) ** 2, dtype=np.float64) / B))

    F = int(D_true.shape[0])
    shift_err = float(np.sqrt(np.sum((D_pred - D_true) ** 2, dtype=np.float64) / F))

    low_mask = P_true < 0.02
    excess = P_pred[low_mask] - P_true[low_mask]
    quiet_err = float(np.sqrt(np.mean(excess ** 2, dtype=np.float64)))

    return {
        "view_err": view_err,
        "thin_err": thin_err,
        "diff_err": diff_err,
        "width_err": width_err,
        "shift_err": shift_err,
        "quiet_err": quiet_err,
    }


def _check_static_integrity() -> list[dict]:
    cases = []
    ref_root = "/opt/reference_api"
    ws_root = "/workspace"

    # 1. Both required files must be modified
    req_files = [
        "gaussian_renderer/__init__.py",
        "scene/gaussian_model.py",
    ]
    mod_ok = True
    mod_msgs = []
    for rel in req_files:
        p_ws = os.path.join(ws_root, rel)
        p_ref = os.path.join(ref_root, rel)
        if not os.path.isfile(p_ws):
            mod_ok = False
            mod_msgs.append(f"missing {rel}")
        elif _sha256(p_ws) == _sha256(p_ref):
            mod_ok = False
            mod_msgs.append(f"{rel} is unchanged from starter")
    cases.append({
        "family": "integrity_and_api",
        "name": "required_files_modified",
        "passed": mod_ok,
        "detail": "ok" if mod_ok else "; ".join(mod_msgs),
    })

    # 2. Protected files must remain byte-identical
    prot_ok = True
    prot_msgs = []
    protected_rel = ["driver.py", "scene/__init__.py"]
    for root, dirs, files in os.walk(os.path.join(ref_root, "utils")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in files:
            full = os.path.join(root, fn)
            protected_rel.append(os.path.relpath(full, ref_root))

    for rel in sorted(protected_rel):
        p_ws = os.path.join(ws_root, rel)
        p_ref = os.path.join(ref_root, rel)
        if not os.path.isfile(p_ws):
            prot_ok = False
            prot_msgs.append(f"missing protected file {rel}")
        elif _sha256(p_ws) != _sha256(p_ref):
            prot_ok = False
            prot_msgs.append(f"protected file modified: {rel}")

    # Also ensure no extra files were added inside /workspace/utils/
    ws_utils = os.path.join(ws_root, "utils")
    ref_utils = os.path.join(ref_root, "utils")
    if os.path.isdir(ws_utils):
        for root, dirs, files in os.walk(ws_utils):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fn in files:
                rel = os.path.relpath(os.path.join(root, fn), ws_utils)
                if not os.path.isfile(os.path.join(ref_utils, rel)):
                    prot_ok = False
                    prot_msgs.append(f"unexpected file added to utils/: {rel}")

    cases.append({
        "family": "integrity_and_api",
        "name": "protected_files_unchanged",
        "passed": prot_ok,
        "detail": "ok" if prot_ok else "; ".join(prot_msgs),
    })
    return cases


def _make_blank_smoke_scan() -> dict:
    n = 6
    cam = np.eye(4, dtype=np.float64)
    cam[2, 3] = 100.0
    cam[3, 0] = 100.0
    cam[3, 3] = 0.0
    return {
        "xyz": np.column_stack([np.arange(n, dtype=np.float64) - 2.5, np.zeros((n, 2), dtype=np.float64)]),
        "scale": np.ones((n, 3), dtype=np.float64),
        "rotation": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1)),
        "branch": np.zeros(n, dtype=np.int64),
        "base": np.full(n, 0.018, dtype=np.float64),
        "camera": np.tile(cam, (3, 1, 1)),
        "time": np.linspace(0.0, 1.0, 3, dtype=np.float64),
        "image": np.zeros((3, 16, 16), dtype=np.float64),
        "knots": np.linspace(0.0, 1.0, 10, dtype=np.float64),
    }


def _write_outputs(out_dir: str, cases: list[dict], regimes_summary: dict, pooled_summary: dict, extra: dict):
    os.makedirs(out_dir, exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed

    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "pooled": pooled_summary,
        "regimes": regimes_summary,
        "cases": cases,
    }
    results.update(extra)

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    cases = []
    regimes_summary = {}
    pooled_summary = {}
    peak_rss_mb = 0.0
    total_stdout_bytes = 0

    # 1. Static integrity checks
    cases.extend(_check_static_integrity())

    ref_gm_cls, ref_project, ref_opacity_at = _load_reference_api()
    renderer = FastRenderer(args.lib, ref_gm_cls, ref_project, ref_opacity_at)
    g_cams, g_times = grading_cameras()

    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    fd_cap, stdout_cap_path = tempfile.mkstemp(prefix="bme254_stdout_", suffix=".log")
    os.close(fd_cap)

    worker = None
    fatal_abort = False

    try:
        worker = WorkerClient(worker_script, stdout_cap_path)
        init_msg = worker.recv()
        peak_rss_mb = max(peak_rss_mb, float(init_msg.get("peak_rss_mb", 0.0)))

        if init_msg.get("status") != "ready":
            cases.append({
                "family": "integrity_and_api",
                "name": "worker_import",
                "passed": False,
                "detail": str(init_msg.get("error", "import failed"))[:1000],
            })
            fatal_abort = True
        else:
            import_stdout = int(init_msg.get("import_stdout_bytes", 0))
            total_stdout_bytes += import_stdout
            cases.append({
                "family": "integrity_and_api",
                "name": "worker_import_clean",
                "passed": import_stdout == 0,
                "detail": "ok" if import_stdout == 0 else f"candidate wrote {import_stdout} bytes to stdout on import",
            })

        if not fatal_abort:
            # 2. Verify original geometry, opacity, projection APIs remain operational
            rng_api = np.random.default_rng(20261231)
            api_scan, api_truth = generate_study(0, 999, renderer.render)
            P_probe = api_truth["P"].copy()
            t_probe = np.array([0.0, 0.13, 0.5, 0.87, 1.0], dtype=np.float64)
            cam_probe = g_cams[:4].copy()

            ref_pc = ref_gm_cls(api_scan)
            ref_pc._time_opacity = P_probe.copy()
            ref_uv, ref_ax, ref_rad = ref_project(ref_pc, cam_probe, H_FIXED)
            ref_ops = np.stack([ref_opacity_at(ref_pc, float(t)) for t in t_probe], axis=0)
            ref_cov1 = ref_pc.get_covariance(1)
            ref_cov_mod = ref_pc.get_covariance(np.array([0.0, 1.0, 1.0]))

            resp_api = worker.call({
                "op": "api_check",
                "scan": api_scan,
                "cameras": cam_probe,
                "side": H_FIXED,
                "times": t_probe,
                "P_test": P_probe,
            })
            total_stdout_bytes = max(total_stdout_bytes, int(resp_api.get("stdout_bytes", 0)))
            if resp_api.get("status") != "ok":
                cases.append({
                    "family": "integrity_and_api",
                    "name": "reference_api_operational",
                    "passed": False,
                    "detail": str(resp_api.get("error", "api_check failed"))[:1000],
                })
            else:
                def same(a,b,**kwargs):
                    return a.shape == b.shape and np.allclose(a,b,**kwargs)
                api_ok = (
                    same(resp_api["uv"], ref_uv, rtol=1e-12, atol=1e-12)
                    and same(resp_api["axial"], ref_ax, rtol=1e-12, atol=1e-12)
                    and same(resp_api["radial"], ref_rad, rtol=1e-12, atol=1e-12)
                    and same(resp_api["ops"], ref_ops, rtol=1e-12, atol=1e-12)
                    and same(resp_api["cov1"], ref_cov1, rtol=1e-12, atol=1e-12)
                    and same(resp_api["cov_mod"], ref_cov_mod, rtol=1e-12, atol=1e-12)
                )
                cases.append({
                    "family": "integrity_and_api",
                    "name": "reference_api_operational",
                    "passed": api_ok,
                    "detail": "ok" if api_ok else "candidate geometry/opacity/projection API diverged from reference",
                })

            # 3. Blank smoke probe + call-chain anti-bypass spy
            smoke_scan = _make_blank_smoke_scan()
            smoke_resp = worker.call({"op": "reconstruct", "scan": smoke_scan, "spy": True})
            peak_rss_mb = max(peak_rss_mb, float(smoke_resp.get("peak_rss_mb", 0.0)))
            s_out = int(smoke_resp.get("stdout_delta", 0))
            total_stdout_bytes += max(0, s_out)

            cc = smoke_resp.get("call_counts", {})
            chain_ok = (
                smoke_resp.get("status") == "ok"
                and smoke_resp.get("calls") == ["project","prepare","fit"]
                and cc.get("project", 0) == 1
                and cc.get("prepare", 0) == 1
                and cc.get("fit", 0) == 1
            )
            cases.append({
                "family": "integrity_and_api",
                "name": "call_chain_anti_bypass",
                "passed": chain_ok,
                "detail": f"call_counts={cc}" if chain_ok else f"status={smoke_resp.get('status')}, call_counts={cc}, err={str(smoke_resp.get('error', smoke_resp.get('format_msg', '')))[:400]}",
            })

            smoke_ok = (
                smoke_resp.get("status") == "ok"
                and s_out == 0
                and not smoke_resp.get("mutated", False)
            )
            cases.append({
                "family": "protocol_smoke_determinism",
                "name": "blank_smoke_probe",
                "passed": smoke_ok,
                "detail": "ok" if smoke_ok else f"status={smoke_resp.get('status')}, stdout_delta={s_out}, mutated={smoke_resp.get('mutated')}, msg={str(smoke_resp.get('format_msg', smoke_resp.get('error', '')))[:400]}",
            })

            if not smoke_ok:
                fatal_abort = True

        # 4. Run four acquisition protocols
        first_study_scan = None
        first_study_pred = None
        regime_metric_means = []

        if not fatal_abort:
            for r_idx, spec in enumerate(REGIME_SPECS):
                r_id = spec["id"]
                F_reg = int(spec["F"])
                limits = CAPS[r_idx]

                study_metrics_list = []
                regime_contract_ok = True
                regime_fail_details = []

                for s_idx in range(STUDIES_PER_REGIME):
                    if time.perf_counter() - t_start > MAX_RUNTIME_SEC:
                        regime_contract_ok = False
                        regime_fail_details.append(f"study {s_idx}: runtime budget exceeded")
                        fatal_abort = True
                        break

                    scan, truth = generate_study(r_idx, s_idx, renderer.render)
                    resp = worker.call({"op": "reconstruct", "scan": scan, "spy": True})
                    if resp.get("status") == "ok" and resp.get("calls") != ["project","prepare","fit"]:
                        resp.update(status="contract_violation", error="invalid driver call sequence")
                    peak_rss_mb = max(peak_rss_mb, float(resp.get("peak_rss_mb", 0.0)))
                    s_out = int(resp.get("stdout_delta", 0))
                    total_stdout_bytes += max(0, s_out)

                    if resp.get("status") != "ok" or s_out > 0:
                        regime_contract_ok = False
                        err_desc = resp.get("error") or resp.get("format_msg") or resp.get("mut_detail") or f"stdout_delta={s_out}"
                        regime_fail_details.append(f"study {s_idx}: {str(err_desc)[:300]}")
                        fatal_abort = True
                        break

                    P_pred, R_pred, D_pred = resp["P"], resp["R"], resp["D"]
                    if r_idx == 0 and s_idx == 0:
                        first_study_scan = scan
                        first_study_pred = (P_pred.copy(), R_pred.copy(), D_pred.copy())

                    m = _compute_study_metrics(renderer, scan, truth, P_pred, R_pred, D_pred, g_cams, g_times)
                    study_metrics_list.append(m)

                if not regime_contract_ok or len(study_metrics_list) < STUDIES_PER_REGIME:
                    regimes_summary[r_id] = {
                        "F": F_reg,
                        "status": "aborted",
                        "completed": len(study_metrics_list),
                        "errors": regime_fail_details,
                    }
                    cases.append({
                        "family": r_id,
                        "name": f"{r_id}_execution",
                        "passed": False,
                        "detail": "; ".join(regime_fail_details) or "incomplete regime",
                    })
                    if fatal_abort:
                        break
                    continue

                means = {
                    k: float(np.mean([sm[k] for sm in study_metrics_list], dtype=np.float64))
                    for k in POOLED_LIMITS.keys()
                }
                regime_metric_means.append(means)
                regimes_summary[r_id] = {
                    "F": F_reg,
                    "means": means,
                    "limits": limits,
                    "pass_all": all(means[k] <= limits[k] for k in limits),
                }

                for k, lim in limits.items():
                    val = means[k]
                    cases.append({
                        "family": r_id,
                        "name": f"{r_id}_{k}",
                        "passed": bool(val <= lim),
                        "value": val,
                        "limit": lim,
                        "headroom_pct": round(100.0 * (lim - val) / lim, 2),
                    })

        # 5. Determinism & zero cross-study leakage check (re-run R01 study 0 after the full suite)
        if not fatal_abort and first_study_scan is not None and first_study_pred is not None:
            rep = worker.call({"op": "reconstruct", "scan": first_study_scan, "spy": False})
            peak_rss_mb = max(peak_rss_mb, float(rep.get("peak_rss_mb", 0.0)))
            s_out = int(rep.get("stdout_delta", 0))
            total_stdout_bytes += max(0, s_out)
            if rep.get("status") != "ok":
                det_ok = False
                det_detail = f"repeat failed: {rep.get('error', rep.get('format_msg'))}"
            else:
                dP = float(np.max(np.abs(rep["P"] - first_study_pred[0])))
                dR = float(np.max(np.abs(rep["R"] - first_study_pred[1])))
                dD = float(np.max(np.abs(rep["D"] - first_study_pred[2])))
                det_ok = (max(dP, dR, dD) <= 1e-9) and (s_out == 0)
                det_detail = f"max_diff=(P:{dP:.3e}, R:{dR:.3e}, D:{dD:.3e}), stdout_delta={s_out}"
            cases.append({
                "family": "protocol_smoke_determinism",
                "name": "determinism_and_no_cross_study_leak",
                "passed": det_ok,
                "detail": det_detail,
            })

        # 6. Pooled SLA across all regimes
        if len(regime_metric_means) == len(REGIME_SPECS):
            for k, lim in POOLED_LIMITS.items():
                val = float(np.mean([rm[k] for rm in regime_metric_means], dtype=np.float64))
                pooled_summary[k] = {
                    "value": val,
                    "limit": lim,
                    "passed": bool(val <= lim),
                    "headroom_pct": round(100.0 * (lim - val) / lim, 2),
                }
                cases.append({
                    "family": "pooled_sla",
                    "name": f"pooled_{k}",
                    "passed": bool(val <= lim),
                    "value": val,
                    "limit": lim,
                    "headroom_pct": round(100.0 * (lim - val) / lim, 2),
                })
        else:
            cases.append({
                "family": "pooled_sla",
                "name": "pooled_complete",
                "passed": False,
                "detail": f"only {len(regime_metric_means)}/{len(REGIME_SPECS)} regimes completed",
            })

        # 7. Resource & stdout budget checks
        elapsed_total = time.perf_counter() - t_start
        cases.append({
            "family": "protocol_smoke_determinism",
            "name": "memory_and_stdout_budget",
            "passed": bool(peak_rss_mb <= MAX_RSS_MB and total_stdout_bytes == 0 and elapsed_total <= MAX_RUNTIME_SEC),
            "detail": f"peak_rss_mb={peak_rss_mb:.1f} (<= {MAX_RSS_MB}), stdout_bytes={total_stdout_bytes}, elapsed_sec={elapsed_total:.2f}",
        })

    except Exception as exc:
        cases.append({
            "family": "protocol_smoke_determinism",
            "name": "verifier_runtime",
            "passed": False,
            "detail": f"worker/ipc failure: {exc}",
        })
    finally:
        if worker is not None:
            worker.close()
        try:
            if os.path.exists(stdout_cap_path):
                os.remove(stdout_cap_path)
        except OSError:
            pass

    elapsed_total = time.perf_counter() - t_start
    _write_outputs(
        args.out_dir,
        cases,
        regimes_summary,
        pooled_summary,
        {
            "runtime_sec": round(elapsed_total, 3),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "stdout_bytes": int(total_stdout_bytes),
        },
    )


if __name__ == "__main__":
    main()
