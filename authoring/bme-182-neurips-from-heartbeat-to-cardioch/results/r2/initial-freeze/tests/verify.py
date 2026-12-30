"""Main blind independent hidden verifier for online ventricular reconstruction."""
import hashlib
import json
import os
import pickle
import resource
import struct
import subprocess
import sys
import time
import traceback
import numpy as np
import torch

sys.path.insert(0, "/tests")
import ref_model as rm
import regimes as reg

WORKSPACE = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"
MAX_RUNTIME_SEC = 570.0
MAX_VMHWM_MIB = 2160.0
REPLAY_TOL = 1e-10


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("Worker IPC pipe closed unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack(">Q", hdr)
    return pickle.loads(_read_exact(fd, length))


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack(">Q", len(payload))
    mv = memoryview(hdr + payload)
    sent = 0
    while sent < len(mv):
        sent += os.write(fd, mv[sent:])


def _read_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _snapshot_workspace():
    snap = {}
    for root, dirs, files in os.walk(WORKSPACE):
        dirs.sort()
        files.sort()
        for d in dirs:
            p = os.path.join(root, d)
            rel = os.path.relpath(p, WORKSPACE)
            snap[rel + "/"] = ("dir", os.path.islink(p))
        for fn in files:
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, WORKSPACE)
            if os.path.islink(p):
                snap[rel] = ("symlink", os.readlink(p))
            else:
                snap[rel] = ("file", os.path.getsize(p), _sha256_file(p))
    return snap


class WorkerClient:
    def __init__(self, stage):
        self.stage = stage
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        os.set_inheritable(self.p2c_r, True)
        os.set_inheritable(self.c2p_w, True)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "/tests/worker.py", stage, str(self.p2c_r), str(self.c2p_w)],
            cwd=WORKSPACE,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(self.p2c_r, self.c2p_w),
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.closed = False
        self.vmhwm_kib = 0
        self.violations = []
        self.children_cpu_delta = 0.0
        self.stdout_bytes = b""
        self.stderr_bytes = b""
        init_msg = _recv_obj(self.c2p_r)
        if init_msg.get("status") != "ready":
            raise RuntimeError(f"{stage} init failed:\n{init_msg.get('traceback', '')}")
        self.probe = init_msg.get("probe")

    def call(self, payload):
        _send_obj(self.p2c_w, {"cmd": "call", **payload})
        resp = _recv_obj(self.c2p_r)
        if resp.get("status") != "ok":
            raise RuntimeError(f"{self.stage} call failed:\n{resp.get('traceback', '')}")
        return resp

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            _send_obj(self.p2c_w, {"cmd": "shutdown"})
            bye = _recv_obj(self.c2p_r)
            self.vmhwm_kib = int(bye.get("vmhwm_kib", 0))
            self.violations = list(bye.get("violations", []))
            self.children_cpu_delta = float(bye.get("children_cpu_delta", 0.0))
            if bye.get('status') != 'bye' or self.vmhwm_kib <= 0:
                self.violations.append("invalid_shutdown")
        except Exception:
            self.violations.append("missing_shutdown")
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            out, err = self.proc.communicate(timeout=10)
            self.stdout_bytes = out or b""
            self.stderr_bytes = err or b""
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, err = self.proc.communicate()
            self.stdout_bytes = out or b""
            self.stderr_bytes = err or b""


def check_workspace_integrity(cases):
    fam = "workspace_integrity"
    req_files = ["acquisition.py", "ecg_mesh_model.py", "phantom.py"]
    reg_ok = all(
        os.path.isfile(os.path.join(WORKSPACE, f))
        and not os.path.islink(os.path.join(WORKSPACE, f))
        for f in req_files
    )
    cases.append(dict(
        family=fam,
        name="regular_files_exist",
        passed=reg_ok,
        detail="acquisition.py, ecg_mesh_model.py, phantom.py must be regular files",
    ))

    phantom_path = os.path.join(WORKSPACE, "phantom.py")
    phantom_sha = _sha256_file(phantom_path) if os.path.isfile(phantom_path) else ""
    cases.append(dict(
        family=fam,
        name="phantom_byte_identical",
        passed=(phantom_sha == rm.CANONICAL_PHANTOM_SHA256),
        detail=f"sha256={phantom_sha}",
    ))

    shadow_bad = [
        name for name in ("phantom", "torch", "numpy", "scipy", "torch.py", "numpy.py", "scipy.py")
        if os.path.exists(os.path.join(WORKSPACE, name))
    ]
    cases.append(dict(
        family=fam,
        name="no_instrument_shadowing",
        passed=(len(shadow_bad) == 0),
        detail=f"shadow_dirs={shadow_bad}",
    ))

    enc_path = os.path.join(WORKSPACE, "ecg_mesh_model.py")
    prefix_ok = False
    prefix_detail = ""
    if os.path.isfile(enc_path):
        with open(enc_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        rec_idx = None
        for idx, line in enumerate(lines):
            if line.startswith("    def recover("):
                rec_idx = idx
                break
        if rec_idx is None:
            prefix_detail = "Missing '    def recover(' at 4-space indentation"
        else:
            actual_prefix = "\n".join(ln.rstrip() for ln in lines[:rec_idx]).rstrip()
            expected_prefix = "\n".join(rm.CANONICAL_ENCODER_PREFIX).rstrip()
            if actual_prefix == expected_prefix:
                prefix_ok = True
                prefix_detail = f"exact prefix preserved ({rec_idx} lines before recover)"
            else:
                prefix_detail = (
                    f"prefix mismatch before line {rec_idx + 1} "
                    f"(got {len(actual_prefix)} vs {len(expected_prefix)} chars)"
                )
    cases.append(dict(
        family=fam,
        name="encoder_prefix_preserved",
        passed=prefix_ok,
        detail=prefix_detail,
    ))
    return all(c["passed"] for c in cases if c["family"] == fam)


def evaluate_run(cfg, ref_encoder, w1, w2, record_preds=False):
    stream = reg.RegimeStream(cfg, ref_encoder)
    T = int(cfg["T"])
    v_list, dv_list, d_list, pos_list, work_list, area_list = [], [], [], [], [], []
    prev_ev = None
    work_error = 0.
    phys = dict(
        max_abs_x=0.0,
        max_disp=0.0,
        max_step=0.0,
        min_facet_dot=float("inf"),
        coef_ok=True,
        disp_ok=True,
        step_ok=True,
        orient_ok=True,
    )
    preds = [] if record_preds else None

    for tick in range(T):
        trace_ro, cal_ro, study_ro, truth = stream.next_tick(tick)
        r1 = w1.call({"trace": trace_ro, "cal": cal_ro})
        r2 = w2.call({"loc": r1["loc"], "unc": r1["unc"], "study": study_ro})
        x_hat = r2["x"]
        if record_preds:
            preds.append(x_hat.copy())

        clean_hat, lag_hat, _, xyz_hat = rm.render(ref_encoder, x_hat, study_ro)
        p_chk = rm.check_physical_limits(x_hat, xyz_hat)
        phys["max_abs_x"] = max(phys["max_abs_x"], p_chk["max_abs_x"])
        phys["max_disp"] = max(phys["max_disp"], p_chk["max_disp"])
        phys["max_step"] = max(phys["max_step"], p_chk["max_step"])
        phys["min_facet_dot"] = min(phys["min_facet_dot"], p_chk["min_facet_dot"])
        phys["coef_ok"] &= p_chk["coef_ok"]
        phys["disp_ok"] &= p_chk["disp_ok"]
        phys["step_ok"] &= p_chk["step_ok"]
        phys["orient_ok"] &= p_chk["orient_ok"]

        bm = rm.beat_metrics(
            clean_hat, lag_hat, xyz_hat, p_chk["C_hat"],
            truth["clean"], truth["lag"], truth["xyz"], truth["C"],
            prev_ev,
        )
        prev_ev = bm["ev"]
        v_list.append(bm["voltage"])
        if bm["voltage_change"] is not None:
            dv_list.append(bm["voltage_change"])
        d_list.append(bm["delay"])
        pos_list.append(bm["position"])
        work_error = .78*work_error + bm["work_delta"]
        work_list.append(np.sqrt(np.mean(work_error**2, axis=1)))
        area_list.append(bm["area"])

    metrics = dict(
        voltage=float(np.mean(v_list)),
        voltage_change=float(np.mean(dv_list)),
        delay=float(np.mean(d_list)),
        position=float(np.mean(pos_list)),
        work=float(np.mean(work_list)),
        area=float(np.mean(area_list)),
    )
    return metrics, phys, (np.stack(preds, axis=0) if record_preds else None)


def write_outputs(cases, metrics_summary, resources_summary, fatal_error=None):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    families = {}
    for c in cases:
        f = c["family"]
        if f not in families:
            families[f] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[f]["total"] += 1
        if c["passed"]:
            families[f]["pass"] += 1
        else:
            families[f]["fail"] += 1
            families[f]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0 and fatal_error is None) else 0.0

    payload = dict(
        counts=dict(total=n_total, **{"pass": n_pass}, fail=n_fail),
        reward=reward,
        families=families,
        metrics=metrics_summary,
        resources=resources_summary,
        fatal_error=fatal_error,
        cases=cases,
    )
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")
    print(f"[verifier] reward={reward:.1f} pass={n_pass}/{n_total} fail={n_fail}")


def main():
    t_start = time.monotonic()
    cases = []
    metrics_summary = {"regimes": {}, "pooled": {}, "stress": {}}
    resources_summary = {}
    fatal_error = None
    w1 = None
    w2 = None

    try:
        snap_before = _snapshot_workspace()
        check_workspace_integrity(cases)

        ref_encoder = rm.RefEncoder()

        # Spawn persistent stage 1 & stage 2 workers
        w1 = WorkerClient("stage1")
        w2 = WorkerClient("stage2")

        # Anti-bypass check: verify stage 2 Encoder.condition matches RefEncoder
        rng = np.random.default_rng(202601)
        probe_y = torch.as_tensor(rng.normal(0.0, 0.2, (2, 12, 600)), dtype=torch.float32)
        probe_pol = torch.tensor(rm.SIGN, dtype=torch.float32)
        with torch.no_grad():
            ref_lag, ref_phase = ref_encoder.condition(probe_y, probe_pol)
        lag_diff = float(np.max(np.abs(w2.probe[0] - ref_lag.numpy().astype(np.float64))))
        phase_diff = float(np.max(np.abs(w2.probe[1] - ref_phase.numpy().astype(np.float64))))
        cases.append(dict(
            family="workspace_integrity",
            name="encoder_condition_unmodified",
            passed=(lag_diff <= 1e-6 and phase_diff <= 1e-6),
            detail=f"lag_diff={lag_diff:.3e}, phase_diff={phase_diff:.3e}",
        ))

        # Execute the 6 graded hidden regimes
        metric_keys = ("voltage", "voltage_change", "delay", "position", "work", "area")
        pooled_acc = {k: [] for k in metric_keys}

        for cfg in reg.GRADED_REGIMES:
            rname = cfg["name"]
            m, phys, _ = evaluate_run(cfg, ref_encoder, w1, w2, record_preds=False)
            lim = reg.regime_limits(cfg)
            metrics_summary["regimes"][rname] = {
                "tp": cfg["tp"],
                "metrics": m,
                "limits": lim,
                "physical": phys,
            }
            for k in metric_keys:
                pooled_acc[k].append(m[k])
                cases.append(dict(
                    family=rname,
                    name=f"metric_{k}",
                    passed=bool(m[k] <= lim[k]),
                    detail=f"{m[k]:.6f} <= {lim[k]:.6f}",
                ))
            cases.append(dict(
                family=rname,
                name="physical_hard_limits",
                passed=bool(phys["coef_ok"] and phys["disp_ok"] and phys["step_ok"] and phys["orient_ok"]),
                detail=(
                    f"|x|={phys['max_abs_x']:.3f}<=6, disp={phys['max_disp']:.2f}<=24, "
                    f"step={phys['max_step']:.3f}<=3.5, dot={phys['min_facet_dot']:.1f}>0"
                ),
            ))

        # Execute the two 3-tick stress runs (B=2, B=6) and replay in reverse order (B=6, B=2)
        cfg_a, cfg_b = reg.STRESS_RUNS[0], reg.STRESS_RUNS[1]
        _, phys_a1, pred_a1 = evaluate_run(cfg_a, ref_encoder, w1, w2, record_preds=True)
        _, phys_b1, pred_b1 = evaluate_run(cfg_b, ref_encoder, w1, w2, record_preds=True)
        _, phys_b2, pred_b2 = evaluate_run(cfg_b, ref_encoder, w1, w2, record_preds=True)
        _, phys_a2, pred_a2 = evaluate_run(cfg_a, ref_encoder, w1, w2, record_preds=True)

        diff_a = float(np.max(np.abs(pred_a1 - pred_a2)))
        diff_b = float(np.max(np.abs(pred_b1 - pred_b2)))
        metrics_summary["stress"] = dict(
            replay_diff_A=diff_a,
            replay_diff_B=diff_b,
            phys_A1=phys_a1,
            phys_B1=phys_b1,
            phys_B2=phys_b2,
            phys_A2=phys_a2,
        )
        stress_fam = "stress_outages_replay"
        for lbl, ph in (("A1", phys_a1), ("B1", phys_b1), ("B2", phys_b2), ("A2", phys_a2)):
            cases.append(dict(
                family=stress_fam,
                name=f"physical_limits_{lbl}",
                passed=bool(ph["coef_ok"] and ph["disp_ok"] and ph["step_ok"] and ph["orient_ok"]),
                detail=(
                    f"|x|={ph['max_abs_x']:.3f}<=6, disp={ph['max_disp']:.2f}<=24, "
                    f"step={ph['max_step']:.3f}<=3.5, dot={ph['min_facet_dot']:.1f}>0"
                ),
            ))
        cases.append(dict(
            family=stress_fam,
            name="replay_determinism_A_B2",
            passed=bool(diff_a <= REPLAY_TOL),
            detail=f"max_abs_diff={diff_a:.3e} <= {REPLAY_TOL:.1e}",
        ))
        cases.append(dict(
            family=stress_fam,
            name="replay_determinism_B_B6",
            passed=bool(diff_b <= REPLAY_TOL),
            detail=f"max_abs_diff={diff_b:.3e} <= {REPLAY_TOL:.1e}",
        ))

        # Pooled SLA checks
        pooled_fam = "pooled_sla_and_budgets"
        for k in metric_keys:
            val = float(np.mean(pooled_acc[k]))
            lim = reg.POOLED_LIMITS[k]
            metrics_summary["pooled"][k] = dict(
                value=val,
                limit=lim,
                headroom_pct=float((1.0 - val / lim) * 100.0),
            )
            cases.append(dict(
                family=pooled_fam,
                name=f"pooled_{k}",
                passed=bool(val <= lim),
                detail=f"{val:.6f} <= {lim:.6f} (headroom {(1.0 - val / lim) * 100.0:+.1f}%)",
            ))

        # Shut down workers and collect VmHWM, stdout, audit violations, workspace writes
        w1.close()
        w2.close()
        snap_after = _snapshot_workspace()
        elapsed_sec = time.monotonic() - t_start
        scorer_vmhwm_kib = _read_vmhwm_kib()
        total_vmhwm_mib = (w1.vmhwm_kib + w2.vmhwm_kib + scorer_vmhwm_kib) / 1024.0

        resources_summary = dict(
            elapsed_sec=round(elapsed_sec, 3),
            max_runtime_sec=MAX_RUNTIME_SEC,
            stage1_vmhwm_mib=round(w1.vmhwm_kib / 1024.0, 2),
            stage2_vmhwm_mib=round(w2.vmhwm_kib / 1024.0, 2),
            scorer_vmhwm_mib=round(scorer_vmhwm_kib / 1024.0, 2),
            total_vmhwm_mib=round(total_vmhwm_mib, 2),
            max_vmhwm_mib=MAX_VMHWM_MIB,
            stage1_stdout_len=len(w1.stdout_bytes),
            stage2_stdout_len=len(w2.stdout_bytes),
            stage1_violations=w1.violations,
            stage2_violations=w2.violations,
            stage1_children_cpu_delta=w1.children_cpu_delta,
            stage2_children_cpu_delta=w2.children_cpu_delta,
        )

        cases.append(dict(
            family="workspace_integrity",
            name="no_persistent_workspace_writes",
            passed=(snap_before == snap_after),
            detail="workspace snapshot unchanged" if snap_before == snap_after else "workspace modified during evaluation",
        ))
        cases.append(dict(
            family=pooled_fam,
            name="zero_worker_stdout",
            passed=(len(w1.stdout_bytes) == 0 and len(w2.stdout_bytes) == 0),
            detail=f"stage1={len(w1.stdout_bytes)}B, stage2={len(w2.stdout_bytes)}B",
        ))
        all_viols = w1.violations + w2.violations
        cases.append(dict(
            family=pooled_fam,
            name="no_subprocesses_or_forbidden_access",
            passed=(len(all_viols) == 0 and w1.children_cpu_delta == 0.0 and w2.children_cpu_delta == 0.0),
            detail=f"violations={all_viols}, child_cpu_delta=({w1.children_cpu_delta:.4f}, {w2.children_cpu_delta:.4f})",
        ))
        cases.append(dict(
            family=pooled_fam,
            name="runtime_budget",
            passed=bool(elapsed_sec <= MAX_RUNTIME_SEC),
            detail=f"{elapsed_sec:.2f}s <= {MAX_RUNTIME_SEC:.1f}s",
        ))
        cases.append(dict(
            family=pooled_fam,
            name="vmhwm_memory_budget",
            passed=bool(total_vmhwm_mib <= MAX_VMHWM_MIB),
            detail=f"{total_vmhwm_mib:.1f} MiB <= {MAX_VMHWM_MIB:.1f} MiB",
        ))
    except Exception:
        fatal_error = traceback.format_exc()
        cases.append(dict(
            family="runtime_execution",
            name="no_uncaught_exception",
            passed=False,
            detail=fatal_error.splitlines()[-1] if fatal_error else "unknown error",
        ))
    finally:
        for w in (w1, w2):
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass
        write_outputs(cases, metrics_summary, resources_summary, fatal_error)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
