"""Independent root verifier orchestrator for bme-165-miccai-dyna3dgr-4d-cardiac-motion."""
import hashlib
import json
import os
import pickle
import pwd
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from generator import REGIMES, generate_hidden_suite, generate_native_probes
from physics import (
    AXES,
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    RefKernel,
    check_continuous_jacobian_safety,
    compute_kinematics,
    compute_sequence_metrics,
    render_equilibrium_series,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_SHA256 = {
    "grid.hpp": "958b39d7921417b3e8793a8b13dc893defaa7db850d049b26e10b90f649cf32c",
    "native.py": "8818c81228bea3ec50b2bd1ef6a4d4c9dd835f1acb548f7d3a5973b8e664a23d",
}
SUBMISSION_FILES = ("grid.hpp", "native.py", "discretize_grid.cpp", "motion.py")

WORKER_BUDGET_SEC = 1140.0
MAX_RSS_KIB = 3072 * 1024  # 3072 MiB
NATIVE_TOL = 1e-8
REPEAT_TOL = 1e-12


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _send_msg(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!I", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        sent += n


def _recv_exact(fd, nbytes, deadline):
    buf = bytearray()
    while len(buf) < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Worker exceeded time budget")
        rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, min(65536, nbytes - len(buf)))
        if not chunk:
            raise EOFError("Worker closed pipe unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fd, deadline):
    hdr = _recv_exact(fd, 4, deadline)
    (length,) = struct.unpack("!I", hdr)
    payload = _recv_exact(fd, length, deadline)
    return pickle.loads(payload)


def _check_native_tol(got, ref):
    if not isinstance(got, np.ndarray) or got.shape != ref.shape or got.dtype != np.float64:
        return False, float("inf"), f"shape/dtype mismatch: {getattr(got, 'shape', None)}/{getattr(got, 'dtype', None)}"
    if not np.isfinite(got).all():
        return False, float("inf"), "non-finite entries"
    diff = np.abs(got - ref)
    limit = NATIVE_TOL * (1.0 + np.abs(ref))
    ratio = float(np.max(diff / limit)) if diff.size else 0.0
    ok = bool(np.all(diff <= limit))
    max_abs = float(np.max(diff)) if diff.size else 0.0
    return ok, max_abs, f"max_abs={max_abs:.3e}, max_ratio={ratio:.3f}"


def _validate_outputs(out, T, M, N):
    d, s, a = out["d"], out["s"], out["a"]
    for name, arr, exp_shape in (("d", d, (T, M, 3)), ("s", s, (T, M, 3)), ("a", a, (N,))):
        if not isinstance(arr, np.ndarray):
            return False, f"{name} is not an ndarray"
        if arr.dtype != np.float64:
            return False, f"{name} dtype is {arr.dtype}, expected float64"
        if arr.shape != exp_shape:
            return False, f"{name} shape is {arr.shape}, expected {exp_shape}"
        if not np.isfinite(arr).all():
            return False, f"{name} has non-finite entries"

    if not (np.all(d >= -14.0) and np.all(d <= 14.0)):
        return False, f"d out of [-14, 14]: [{d.min():.4f}, {d.max():.4f}]"
    if not np.all(d[0] == 0.0):
        return False, f"d[0] not exactly zero: max={np.max(np.abs(d[0])):.3e}"
    if not (np.all(s >= 0.55) and np.all(s <= 1.60)):
        return False, f"s out of [0.55, 1.60]: [{s.min():.4f}, {s.max():.4f}]"
    if not np.all(s[0] == 1.0):
        return False, f"s[0] not exactly one: max={np.max(np.abs(s[0] - 1.0)):.3e}"
    prod_err = float(np.max(np.abs(np.prod(s, axis=-1) - 1.0)))
    if prod_err > 1e-10:
        return False, f"shape unit-product violated: max |prod-1|={prod_err:.3e}"
    if not (np.all(a >= 0.04) and np.all(a <= 1.0)):
        return False, f"a out of [0.04, 1.0]: [{a.min():.4f}, {a.max():.4f}]"
    return True, "ok"


class ResultCollector:
    def __init__(self):
        self.cases = []
        self.families = {}

    def add(self, family, name, passed, detail=""):
        passed = bool(passed)
        self.cases.append({"family": family, "name": name, "passed": passed, "detail": detail})
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def summary(self, extra=None):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        out = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            out["summary"] = extra
        return out


def write_results(collector: ResultCollector, extra=None):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    res = collector.summary(extra=extra)
    all_pass = (res["counts"]["total"] > 0) and (res["counts"]["fail"] == 0)
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write("1.0\n" if all_pass else "0.0\n")
    return all_pass


def main():
    t_global_start = time.monotonic()
    rc = ResultCollector()
    ref_dir = None
    work_dir = None
    tmp_dir = None
    proc = None
    tests_orig_mode = None
    extra_summary = {}

    try:
        # Family 1a: Submission regular files & byte-identical immutable files
        files_ok = True
        for fname in SUBMISSION_FILES:
            p = WORKSPACE / fname
            if not p.exists() or p.is_symlink() or not p.is_file():
                rc.add("submission_and_interface", f"file_{fname}", False, "missing or not regular file")
                files_ok = False
            elif fname in EXPECTED_SHA256:
                got = _sha256_file(p)
                ok = got == EXPECTED_SHA256[fname]
                rc.add("submission_and_interface", f"immutable_{fname}", ok,
                       "sha256 ok" if ok else f"sha256 mismatch: {got}")
                if not ok:
                    files_ok = False
            else:
                rc.add("submission_and_interface", f"file_{fname}", True, f"size={p.stat().st_size}")

        if not files_ok:
            write_results(rc, {"abort": "submission_file_check_failed"})
            return

        # Compile independent root-only reference kernel & generate hidden suite
        ref_dir = Path(tempfile.mkdtemp(prefix="bme_ref_"))
        os.chmod(ref_dir, 0o700)
        ref_kernel = RefKernel(TESTS_DIR / "ref_kernel.cpp", ref_dir)
        suite = generate_hidden_suite(ref_kernel)
        probes = generate_native_probes()

        # Prepare isolated unprivileged worker directory
        nobody = pwd.getpwnam("nobody")
        work_dir = Path(tempfile.mkdtemp(prefix="bme_work_"))
        tmp_dir = Path(tempfile.mkdtemp(prefix="bme_tmp_"))
        os.chmod(work_dir, 0o700)
        os.chmod(tmp_dir, 0o700)
        os.chown(work_dir, nobody.pw_uid, nobody.pw_gid)
        os.chown(tmp_dir, nobody.pw_uid, nobody.pw_gid)

        for fname in SUBMISSION_FILES:
            dst = work_dir / fname
            shutil.copyfile(WORKSPACE / fname, dst)
            os.chown(dst, nobody.pw_uid, nobody.pw_gid)
            os.chmod(dst, 0o644)

        worker_dst = work_dir / "_bme_worker.py"
        shutil.copyfile(TESTS_DIR / "worker.py", worker_dst)
        os.chmod(worker_dst, 0o444)

        # Restrict /tests from unprivileged worker while worker runs
        tests_orig_mode = stat.S_IMODE(os.stat(TESTS_DIR).st_mode)
        os.chmod(TESTS_DIR, 0o700)

        cmd_r, cmd_w = os.pipe()
        res_r, res_w = os.pipe()
        worker_env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(work_dir),
            "TMPDIR": str(tmp_dir),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        worker_start = time.monotonic()
        deadline = worker_start + WORKER_BUDGET_SEC
        proc = subprocess.Popen(
            [
                sys.executable,
                str(worker_dst),
                "--in-fd", str(cmd_r),
                "--out-fd", str(res_w),
                "--workdir", str(work_dir),
            ],
            cwd=str(work_dir),
            env=worker_env,
            user=nobody.pw_uid,
            group=nobody.pw_gid,
            start_new_session=True,
            pass_fds=(cmd_r, res_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        os.close(cmd_r)
        os.close(res_w)

        init_reply = _recv_msg(res_r, deadline)
        if not init_reply.get("ok"):
            rc.add("submission_and_interface", "compile_and_import", False, init_reply.get("error", "init failed"))
            write_results(rc, {"abort": "compile_or_import_failed"})
            return
        rc.add("submission_and_interface", "compile_and_import", True, f"compile_sec={init_reply['compile_sec']:.3f}")

        # Family 2: Adversarial native operator probes
        for probe_name, shape, spacing, records, cotangent in probes:
            V_ref = ref_kernel.render(shape, spacing, records)
            G_ref = ref_kernel.backward(spacing, records, cotangent)
            _send_msg(cmd_w, {
                "cmd": "native_check",
                "shape": shape,
                "spacing": spacing,
                "records": records,
                "cotangent": cotangent,
            })
            rep = _recv_msg(res_r, deadline)
            if not rep.get("ok"):
                rc.add("native_operator_probes", probe_name, False, rep.get("error", "failed"))
                continue
            v_ok, _, v_det = _check_native_tol(rep["vol"], V_ref)
            g_ok, _, g_det = _check_native_tol(rep["grad"], G_ref)
            imm_ok = bool(rep["inputs_unchanged"])
            ok = v_ok and g_ok and imm_ok
            rc.add("native_operator_probes", probe_name, ok,
                   f"render({v_det}); backward({g_det}); unchanged={imm_ok}")

        # Run all 24 graded sequences
        seq_outputs = []
        seq_metrics = {}
        regime_records = {r: [] for r in REGIMES}
        all_fit_ok = True
        total_native_calls = 0
        max_rss_kib = 0

        for idx, (case, truth) in enumerate(suite):
            seq_id = truth["seq_id"]
            regime = truth["regime"]
            _send_msg(cmd_w, {"cmd": "fit", "case": case})
            rep = _recv_msg(res_r, deadline)
            if not rep.get("ok"):
                rc.add("submission_and_interface", f"fit_{seq_id}", False, rep.get("error", "fit raised"))
                all_fit_ok = False
                seq_outputs.append(None)
                continue

            max_rss_kib = max(max_rss_kib, int(rep.get("rss_kib", 0)))
            calls = int(rep["native_calls"])
            total_native_calls += calls
            imm_ok = bool(rep["inputs_unchanged"])
            stray = rep["stray_files"]
            T = len(case["time"])
            M = len(case["nodes"])
            N = len(case["center"])

            if not rep["is_tuple3"]:
                rc.add("submission_and_interface", f"fit_{seq_id}", False, f"non-tuple return: {rep['out']}")
                all_fit_ok = False
                seq_outputs.append(None)
                continue

            val_ok, val_msg = _validate_outputs(rep["out"], T, M, N)
            iface_ok = val_ok and (calls >= 1) and imm_ok and (len(stray) == 0)
            if not iface_ok:
                rc.add("submission_and_interface", f"fit_{seq_id}", False,
                       f"val={val_msg}; calls={calls}; unchanged={imm_ok}; stray={stray}")
                all_fit_ok = False
                seq_outputs.append(None)
                continue

            d_fit, s_fit, a_fit = rep["out"]["d"], rep["out"]["s"], rep["out"]["a"]
            seq_outputs.append((d_fit, s_fit, a_fit))

            # Family 3a: Continuous closed-cycle Jacobian safety
            safe_ok, j_min, j_max, worst_info = check_continuous_jacobian_safety(
                case["spatial"], d_fit, 0.40, 1.60
            )
            rc.add(
                "mechanical_safety_and_fitted_native",
                f"jacobian_safety_{seq_id}",
                safe_ok,
                f"J=[{j_min:.5f}, {j_max:.5f}]" + (f" ({worst_info})" if worst_info else ""),
            )

            # Reconstruct fitted equilibrium geometry independently
            if j_min <= 0.0:
                rc.add("mechanical_safety_and_fitted_native", f"fitted_native_{seq_id}", False,
                       f"non-positive Jacobian J_min={j_min:.5f}")
                all_fit_ok = False
                continue

            kin_fit = compute_kinematics(case, d_fit, s_fit)
            V_fit, eq_recs = render_equilibrium_series(ref_kernel, case, kin_fit, a_fit)

            # Family 3b: Native render & backward check on ALL T fitted equilibrium frames
            fn_ok = True
            fn_worst_v = 0.0
            fn_worst_g = 0.0
            fn_err_msg = ""
            D, H, W = case["cine"].shape[1:]
            for k in range(T):
                cot_k = case["cine"][k] - V_fit[k]
                G_ref_k = ref_kernel.backward(case["spacing"], eq_recs[k], cot_k)
                _send_msg(cmd_w, {
                    "cmd": "native_check",
                    "shape": (D, H, W),
                    "spacing": case["spacing"],
                    "records": eq_recs[k],
                    "cotangent": cot_k,
                })
                nrep = _recv_msg(res_r, deadline)
                if not nrep.get("ok"):
                    fn_ok = False
                    fn_err_msg = f"frame {k}: {nrep.get('error')}"
                    break
                v_ok, v_abs, v_det = _check_native_tol(nrep["vol"], V_fit[k])
                g_ok, g_abs, g_det = _check_native_tol(nrep["grad"], G_ref_k)
                fn_worst_v = max(fn_worst_v, v_abs)
                fn_worst_g = max(fn_worst_g, g_abs)
                if not (v_ok and g_ok and nrep["inputs_unchanged"]):
                    fn_ok = False
                    fn_err_msg = f"frame {k}: render({v_det}), backward({g_det}), unchanged={nrep['inputs_unchanged']}"
                    break
            rc.add(
                "mechanical_safety_and_fitted_native",
                f"fitted_native_{seq_id}",
                fn_ok,
                f"max_render_err={fn_worst_v:.2e}, max_bwd_err={fn_worst_g:.2e}" if fn_ok else fn_err_msg,
            )

            # Compute sequence accuracy metrics
            m = compute_sequence_metrics(
                case["time"],
                kin_fit["U"], kin_fit["F"], kin_fit["J"], V_fit,
                truth["U_true"], truth["F_true"], truth["J_true"], truth["V_true"],
            )
            seq_metrics[seq_id] = m
            regime_records[regime].append((truth["Q"], m))

        if all_fit_ok:
            rc.add(
                "submission_and_interface",
                "all_24_sequences_interface_and_native_use",
                True,
                f"total_native_calls={total_native_calls}",
            )

        # Determinism & no-cross-case-state repeat check (re-run sequence 0 after all 24)
        case0, truth0 = suite[0]
        _send_msg(cmd_w, {"cmd": "fit", "case": case0})
        rep0 = _recv_msg(res_r, deadline)
        if rep0.get("ok") and rep0.get("is_tuple3") and seq_outputs[0] is not None:
            d0, s0, a0 = seq_outputs[0]
            dr, sr, ar = rep0["out"]["d"], rep0["out"]["s"], rep0["out"]["a"]
            diff_d = float(np.max(np.abs(d0 - dr)))
            diff_s = float(np.max(np.abs(s0 - sr)))
            diff_a = float(np.max(np.abs(a0 - ar)))
            max_rep_diff = max(diff_d, diff_s, diff_a)
            det_ok = (max_rep_diff <= REPEAT_TOL) and (int(rep0["native_calls"]) >= 1) and bool(rep0["inputs_unchanged"])
            rc.add(
                "submission_and_interface",
                "determinism_repeat",
                det_ok,
                f"max_diff={max_rep_diff:.3e}, calls={rep0['native_calls']}, unchanged={rep0['inputs_unchanged']}",
            )
        else:
            rc.add("submission_and_interface", "determinism_repeat", False, "repeat execution failed")

        # Shutdown worker cleanly and check memory + runtime budget
        _send_msg(cmd_w, {"cmd": "shutdown"})
        srep = _recv_msg(res_r, deadline)
        worker_elapsed = time.monotonic() - worker_start
        max_rss_kib = max(max_rss_kib, int(srep.get("rss_kib", 0)))
        rss_mib = max_rss_kib / 1024.0
        rc.add("submission_and_interface", "worker_rss_budget", max_rss_kib <= MAX_RSS_KIB,
               f"peak_rss={rss_mib:.1f} MiB <= 3072 MiB")
        rc.add("submission_and_interface", "worker_time_budget", worker_elapsed <= WORKER_BUDGET_SEC,
               f"elapsed={worker_elapsed:.2f}s <= {WORKER_BUDGET_SEC:.0f}s")

        os.close(cmd_w)
        os.close(res_r)
        proc.wait(timeout=10)
        proc = None

        # Families 4-7: Regime Q-weighted RMS ceilings
        regime_summary = {}
        for regime in REGIMES:
            fam_name = f"regime_{regime.lower()}"
            recs = regime_records[regime]
            regime_summary[regime] = {}
            if len(recs) != 6:
                for ax in AXES:
                    rc.add(fam_name, ax, False, f"only {len(recs)}/6 valid sequences")
                continue
            for ax in AXES:
                q_vals = np.array([q * m[ax] for q, m in recs], dtype=np.float64)
                val = float(np.sqrt(np.mean(q_vals ** 2)))
                ceil = REGIME_CEILINGS[regime][ax]
                ratio = val / ceil
                ok = val <= ceil
                regime_summary[regime][ax] = {"value": val, "ceiling": ceil, "ratio": ratio}
                rc.add(fam_name, ax, ok, f"val={val:.6g} <= {ceil:.6g} (ratio={ratio:.4f})")

        # Family 8: Pooled unweighted arithmetic mean ceilings
        pooled_summary = {}
        if len(seq_metrics) != len(suite):
            for ax in AXES:
                rc.add("pooled_accuracy", ax, False, f"only {len(seq_metrics)}/{len(suite)} valid sequences")
        else:
            for ax in AXES:
                val = float(np.mean([m[ax] for m in seq_metrics.values()]))
                ceil = POOLED_CEILINGS[ax]
                ratio = val / ceil
                ok = val <= ceil
                pooled_summary[ax] = {"value": val, "ceiling": ceil, "ratio": ratio}
                rc.add("pooled_accuracy", ax, ok, f"val={val:.6g} <= {ceil:.6g} (ratio={ratio:.4f})")

        extra_summary = {
            "worker_elapsed_sec": round(worker_elapsed, 3),
            "total_elapsed_sec": round(time.monotonic() - t_global_start, 3),
            "peak_rss_mib": round(rss_mib, 2),
            "pooled": pooled_summary,
            "regimes": regime_summary,
        }
        write_results(rc, extra=extra_summary)

    except Exception as exc:
        rc.add("submission_and_interface", "verifier_runtime", False, f"{type(exc).__name__}: {exc}")
        write_results(rc, extra={"exception": f"{type(exc).__name__}: {exc}"})
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        if tests_orig_mode is not None:
            try:
                os.chmod(TESTS_DIR, tests_orig_mode)
            except Exception:
                pass
        for d in (ref_dir, work_dir, tmp_dir):
            if d is not None and d.exists():
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
