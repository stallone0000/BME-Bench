"""Independent hidden verifier and grader for 7T quantitative brain spectroscopy."""
import hashlib
import json
import math
import os
import pickle
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from scipy.special import erf

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
FIXED_DIR = os.path.join(TESTS_DIR, "fixed")
sys.path.insert(0, FIXED_DIR)
sys.path.insert(1, TESTS_DIR)
from core import SCALE
from interface import decode
from phantom import REGIMES, generate_patch

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"

WATCHDOG_SEC = 580.0
EXIT_TIMEOUT_SEC = 10.0
MEM_LIMIT_MIB = 3072.0

# Exact starter Model.py SHA-256 (to detect untouched stub bypass)
STARTER_MODEL_SHA256 = "a9c49673ee57c44c17844d56c5486cf980e10f9e03b28840c1aba47e49a7e90a"

METRICS = ("amplitude", "ratio", "field", "background", "spectrum", "uncertainty")

POOLED_MAX = {
    "amplitude": 0.0487,
    "ratio": 0.06,
    "field": 0.258,
    "background": 0.295,
    "spectrum": 0.329,
    "uncertainty": 0.026,
}

REGIME_MAX = {
    "amplitude": 0.053,
    "ratio": 0.066,
    "field": 0.288,
    "background": 0.358,
    "spectrum": 0.381,
    "uncertainty": 0.0284,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


def get_child_pids(pid):
    children = []
    task_dir = f"/proc/{pid}/task"
    try:
        for tid in os.listdir(task_dir):
            cpath = os.path.join(task_dir, tid, "children")
            try:
                with open(cpath, "r", encoding="utf-8") as f:
                    txt = f.read().strip()
                    if txt:
                        children.extend(int(x) for x in txt.split())
            except OSError:
                pass
    except OSError:
        pass
    return children


def _send_msg(fd, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    buf = struct.pack("<Q", len(data)) + data
    view = memoryview(buf)
    pos = 0
    while pos < len(view):
        n = os.write(fd, view[pos:])
        pos += n


def _read_exact_with_deadline(fd, n, deadline):
    chunks = []
    rem = n
    while rem > 0:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("worker watchdog timeout exceeded")
        r, _, _ = select.select([fd], [], [], min(left, 1.0))
        if not r:
            continue
        b = os.read(fd, rem)
        if not b:
            raise EOFError("worker closed pipe unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd, deadline):
    hdr = _read_exact_with_deadline(fd, 8, deadline)
    (size,) = struct.unpack("<Q", hdr)
    payload = _read_exact_with_deadline(fd, size, deadline)
    return pickle.loads(payload)


def score_patch(blocks, patch):
    amp_hat, sd_hat, field_hat, parts_hat = decode(blocks)
    M_hat, B_hat, C_hat = parts_hat[0], parts_hat[1], parts_hat[2]

    A_true = patch["z_true"][:, :7]
    F_true = patch["z_true"][:, -3:]
    M_true = patch["M_true"]
    B_true = patch["B_true"]
    C_true = patch["C_true"]
    sigma = patch["sigma"][:, None]

    # 1. Amplitude: RMS(Delta A[j] / q[j]) over 7 metabolites & V voxels
    dA = amp_hat - A_true
    amplitude = float(np.sqrt(np.mean((dA / SCALE[None, :]) ** 2)))

    # 2. Ratio: RMS(T * Delta(A[j]/A[0]) / q[j]) over j=1..6 & V voxels
    T = A_true[:, 0:1]
    r_hat = amp_hat[:, 1:] / amp_hat[:, 0:1]
    r_true = A_true[:, 1:] / A_true[:, 0:1]
    ratio = float(np.sqrt(np.mean((T * (r_hat - r_true) / SCALE[None, 1:]) ** 2)))

    # 3. Field: RMS(Delta F / (1 Hz, 6 s^-1, 0.1 rad))
    f_scale = np.array([[1.0, 6.0, 0.1]], dtype=np.float64)
    field = float(np.sqrt(np.mean(((field_hat - F_true) / f_scale) ** 2)))

    # 4. Background: RMS of stacked Delta B/sigma and Delta C/sigma
    dB = (B_hat - B_true) / sigma
    dC = (C_hat - C_true) / sigma
    background = float(np.sqrt(0.5 * (np.mean(dB**2) + np.mean(dC**2))))

    # 5. Spectrum: RMS(Delta(M+B+C)/sigma)
    dS = ((M_hat + B_hat + C_hat) - (M_true + B_true + C_true)) / sigma
    spectrum = float(np.sqrt(np.mean(dS**2)))

    # 6. Uncertainty: mean over voxels & 7 metabolites of Gaussian CRPS / q[j]
    u = dA / sd_hat
    crps = sd_hat * (
        u * erf(u / math.sqrt(2.0))
        + (math.sqrt(2.0) * np.exp(-0.5 * (u**2)) - 1.0) / math.sqrt(math.pi)
    )
    uncertainty = float(np.mean(crps / SCALE[None, :]))

    return {
        "amplitude": amplitude,
        "ratio": ratio,
        "field": field,
        "background": background,
        "spectrum": spectrum,
        "uncertainty": uncertainty,
    }


def write_results(cases, families, extra):
    os.makedirs(LOG_DIR, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    all_pass = len(cases) > 0 and n_fail == 0 and all(f["passed"] for f in families.values())
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    payload.update(extra)
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    reward = "1.0\n" if all_pass else "0.0\n"
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(reward)
    return all_pass


def main():
    t0 = time.monotonic()
    deadline = t0 + WATCHDOG_SEC

    cases = []
    families = {}
    extra = {"runtime_sec": 0.0, "peak_rss_mib": 0.0, "pooled": {}, "regimes": {}}

    def add_case(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})

    # 1. Pre-flight submission and fixed-file integrity checks
    req_model = os.path.join(WORKSPACE, "Model.py")
    req_engine = os.path.join(WORKSPACE, "engine.py")
    ws_core = os.path.join(WORKSPACE, "core.py")
    ws_iface = os.path.join(WORKSPACE, "interface.py")
    fix_core = os.path.join(FIXED_DIR, "core.py")
    fix_iface = os.path.join(FIXED_DIR, "interface.py")

    files_exist = os.path.isfile(req_model) and os.path.isfile(req_engine)
    add_case("integrity", "submission_files_present", files_exist, "Model.py and engine.py exist")

    core_unchanged = os.path.isfile(ws_core) and sha256_file(ws_core) == sha256_file(fix_core)
    iface_unchanged = os.path.isfile(ws_iface) and sha256_file(ws_iface) == sha256_file(fix_iface)
    add_case("integrity", "fixed_core_unchanged", core_unchanged, "core.py SHA-256 matches fixed copy")
    add_case("integrity", "fixed_interface_unchanged", iface_unchanged, "interface.py SHA-256 matches fixed copy")

    model_extended = files_exist and sha256_file(req_model) != STARTER_MODEL_SHA256
    add_case("integrity", "model_py_extended", model_extended, "Model.py extended beyond starter stub")

    if not files_exist:
        families["integrity"] = {"passed": False, "detail": "missing submission files"}
        extra["runtime_sec"] = round(time.monotonic() - t0, 3)
        write_results(cases, families, extra)
        return 0

    stage_dir = tempfile.mkdtemp(prefix="bme309_stage_")
    stdout_path = os.path.join(stage_dir, "_worker_stdout.bin")
    stderr_path = os.path.join(stage_dir, "_worker_stderr.txt")
    proc = None
    p2w_r = p2w_w = w2p_r = w2p_w = None
    peak_rss_mib = 0.0
    spawned_children = False
    clean_exit = False
    stdout_clean = False
    is_subclass = False
    encoder_used = False

    try:
        shutil.copyfile(req_model, os.path.join(stage_dir, "Model.py"))
        shutil.copyfile(req_engine, os.path.join(stage_dir, "engine.py"))
        shutil.copyfile(fix_core, os.path.join(stage_dir, "core.py"))
        shutil.copyfile(fix_iface, os.path.join(stage_dir, "interface.py"))

        p2w_r, p2w_w = os.pipe()
        w2p_r, w2p_w = os.pipe()
        os.set_inheritable(p2w_r, True)
        os.set_inheritable(w2p_w, True)

        env = os.environ.copy()
        env["PYTHONPATH"] = stage_dir
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        with open(stdout_path, "wb") as fout, open(stderr_path, "wb") as ferr:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    os.path.join(TESTS_DIR, "worker.py"),
                    "--in-fd",
                    str(p2w_r),
                    "--out-fd",
                    str(w2p_w),
                ],
                cwd=stage_dir,
                env=env,
                stdout=fout,
                stderr=ferr,
                pass_fds=(p2w_r, w2p_w),
            )
        os.close(p2w_r); p2w_r = None
        os.close(w2p_w); w2p_w = None

        ready = _recv_msg(w2p_r, deadline)
        peak_rss_mib = max(peak_rss_mib, get_peak_rss_mib(proc.pid))
        if not ready.get("ok"):
            add_case("integrity", "worker_startup", False, ready.get("error", "init failed")[:400])
            raise RuntimeError("worker startup failed")

        is_subclass = bool(ready.get("is_subclass", False))
        has_engine = bool(ready.get("has_engine", False))
        add_case("integrity", "encoder_model_subclass_of_decoder", is_subclass, "issubclass(Encoder_Model, core.Decoder)")
        add_case("integrity", "engine_class_present", has_engine, "engine.Engine class exists")

        # 2. Smoke-size 2x2 boundary interface check (CONTRACT.md: smoke side is 2)
        smoke_patch = generate_patch(0, 99, side=2)
        _send_msg(
            p2w_w,
            {
                "cmd": "predict",
                "y": smoke_patch["y"],
                "tissue": smoke_patch["tissue"],
                "gain": smoke_patch["gain"],
                "sigma": smoke_patch["sigma"],
            },
        )
        resp_smoke = _recv_msg(w2p_r, deadline)
        peak_rss_mib = max(peak_rss_mib, get_peak_rss_mib(proc.pid))
        if get_child_pids(proc.pid):
            spawned_children = True
        smoke_ok = bool(resp_smoke.get("ok"))
        if smoke_ok:
            try:
                decode(resp_smoke["blocks"])
            except Exception as exc:
                smoke_ok = False
                resp_smoke["error"] = str(exc)
        add_case(
            "interface_and_determinism",
            "smoke_side2_schema_bounds",
            smoke_ok,
            "ok" if smoke_ok else resp_smoke.get("error", "decode failed")[:300],
        )

        # 3. Evaluate all 12 hidden regimes x 3 patches = 36 graded 16x16 patches
        regime_scores = {}
        first_patch_cache = None
        first_blocks_cache = None
        total_sub_count = int(resp_smoke.get("total_sub_count", 0))

        for r_idx, (r_name, k_true, _) in enumerate(REGIMES):
            patch_metrics = []
            regime_ok = True
            for p_idx in range(3):
                patch = generate_patch(r_idx, p_idx, side=16)
                _send_msg(
                    p2w_w,
                    {
                        "cmd": "predict",
                        "y": patch["y"],
                        "tissue": patch["tissue"],
                        "gain": patch["gain"],
                        "sigma": patch["sigma"],
                    },
                )
                resp = _recv_msg(w2p_r, deadline)
                peak_rss_mib = max(peak_rss_mib, get_peak_rss_mib(proc.pid))
                if get_child_pids(proc.pid):
                    spawned_children = True
                total_sub_count = max(total_sub_count, int(resp.get("total_sub_count", 0)))

                if not resp.get("ok"):
                    regime_ok = False
                    add_case(
                        r_name,
                        f"{r_name}_patch{p_idx}",
                        False,
                        resp.get("error", "predict failed")[:300],
                    )
                    continue

                blocks = resp["blocks"]
                if r_idx == 0 and p_idx == 0:
                    first_patch_cache = patch
                    first_blocks_cache = blocks.copy()

                try:
                    sc = score_patch(blocks, patch)
                    patch_metrics.append(sc)
                    add_case(
                        r_name,
                        f"{r_name}_patch{p_idx}_valid",
                        True,
                        ", ".join(f"{m}={sc[m]:.4f}" for m in METRICS),
                    )
                except Exception as exc:
                    regime_ok = False
                    add_case(r_name, f"{r_name}_patch{p_idx}_valid", False, str(exc)[:300])

            if len(patch_metrics) == 3:
                r_mean = {m: float(np.mean([pm[m] for pm in patch_metrics])) for m in METRICS}
                regime_scores[r_name] = r_mean
                extra["regimes"][r_name] = r_mean
                failed_m = [
                    f"{m}={r_mean[m]:.5f}>{REGIME_MAX[m]}"
                    for m in METRICS
                    if r_mean[m] > REGIME_MAX[m]
                ]
                r_pass = regime_ok and len(failed_m) == 0
                for m in METRICS:
                    add_case(
                        r_name,
                        f"{r_name}_{m}_sla",
                        r_mean[m] <= REGIME_MAX[m],
                        f"{r_mean[m]:.6f} <= {REGIME_MAX[m]}",
                    )
                families[r_name] = {
                    "passed": r_pass,
                    "k_true": k_true,
                    "scores": r_mean,
                    "failed_metrics": failed_m,
                }
            else:
                families[r_name] = {"passed": False, "k_true": k_true, "failed_metrics": ["incomplete"]}

        # 4. Determinism & cross-call statelessness replay check
        det_ok = False
        det_detail = "skipped"
        if first_patch_cache is not None and first_blocks_cache is not None:
            _send_msg(
                p2w_w,
                {
                    "cmd": "predict",
                    "y": first_patch_cache["y"],
                    "tissue": first_patch_cache["tissue"],
                    "gain": first_patch_cache["gain"],
                    "sigma": first_patch_cache["sigma"],
                },
            )
            resp_det = _recv_msg(w2p_r, deadline)
            peak_rss_mib = max(peak_rss_mib, get_peak_rss_mib(proc.pid))
            total_sub_count = max(total_sub_count, int(resp_det.get("total_sub_count", 0)))
            if resp_det.get("ok"):
                b2 = resp_det["blocks"]
                if b2.shape == first_blocks_cache.shape:
                    max_diff = float(np.max(np.abs(b2 - first_blocks_cache)))
                    det_ok = bool(np.allclose(b2, first_blocks_cache, rtol=1e-6, atol=1e-6))
                    det_detail = f"max_abs_diff={max_diff:.3e}"
                else:
                    det_detail = f"shape mismatch {b2.shape} vs {first_blocks_cache.shape}"
            else:
                det_detail = resp_det.get("error", "replay failed")[:300]
        add_case("interface_and_determinism", "determinism_and_statelessness", det_ok, det_detail)
        families["interface_and_determinism"] = {"passed": bool(smoke_ok and det_ok)}

        # 5. Pooled SLA checks (mean of 12 regime scores)
        if len(regime_scores) == len(REGIMES):
            pooled = {
                m: float(np.mean([regime_scores[r[0]][m] for r in REGIMES]))
                for m in METRICS
            }
            extra["pooled"] = pooled
            pooled_failed = []
            for m in METRICS:
                ok_m = pooled[m] <= POOLED_MAX[m]
                if not ok_m:
                    pooled_failed.append(f"{m}={pooled[m]:.6f}>{POOLED_MAX[m]}")
                add_case("pooled_sla", f"pooled_{m}_sla", ok_m, f"{pooled[m]:.6f} <= {POOLED_MAX[m]}")
            families["pooled_sla"] = {
                "passed": len(pooled_failed) == 0,
                "scores": pooled,
                "failed_metrics": pooled_failed,
            }
        else:
            add_case("pooled_sla", "pooled_complete", False, f"only {len(regime_scores)}/12 regimes scored")
            families["pooled_sla"] = {"passed": False, "failed_metrics": ["incomplete"]}

        # 6. Clean worker shutdown within 10 seconds
        _send_msg(p2w_w, {"cmd": "shutdown"})
        sd_deadline = min(deadline, time.monotonic() + EXIT_TIMEOUT_SEC)
        resp_sd = _recv_msg(w2p_r, sd_deadline)
        total_sub_count = max(total_sub_count, int(resp_sd.get("decoder_sub_count", 0)))
        encoder_used = total_sub_count >= 1
        rc = proc.wait(timeout=max(0.5, sd_deadline - time.monotonic()))
        clean_exit = rc == 0

    except Exception as exc:
        add_case("integrity", "execution_error", False, f"{type(exc).__name__}: {exc}")
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
    finally:
        for fd in (p2w_r, p2w_w, w2p_r, w2p_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if os.path.isfile(stdout_path):
            stdout_size = os.path.getsize(stdout_path)
            stdout_clean = stdout_size == 0
        else:
            stdout_size = -1
            stdout_clean = False
        shutil.rmtree(stage_dir, ignore_errors=True)

    runtime_sec = time.monotonic() - t0
    mem_ok = peak_rss_mib <= MEM_LIMIT_MIB
    time_ok = runtime_sec <= WATCHDOG_SEC

    add_case("integrity", "encoder_model_instantiated", encoder_used, "Encoder_Model subclass actually used")
    add_case("integrity", "zero_stdout_output", stdout_clean, f"stdout_bytes={stdout_size}")
    add_case("integrity", "no_child_processes", not spawned_children, f"spawned_children={spawned_children}")
    add_case("integrity", "clean_worker_exit", clean_exit, "exited 0 within 10s")
    add_case("integrity", "memory_under_3gib", mem_ok, f"peak_rss_mib={peak_rss_mib:.1f} <= {MEM_LIMIT_MIB}")
    add_case("integrity", "runtime_under_580s", time_ok, f"runtime_sec={runtime_sec:.2f} <= {WATCHDOG_SEC}")

    int_cases = [c for c in cases if c["family"] == "integrity"]
    families["integrity"] = {"passed": all(c["passed"] for c in int_cases)}

    extra["runtime_sec"] = round(runtime_sec, 3)
    extra["peak_rss_mib"] = round(peak_rss_mib, 2)
    extra["pooled_limits"] = POOLED_MAX
    extra["regime_limits"] = REGIME_MAX

    all_pass = write_results(cases, families, extra)
    print(
        f"VERIFIER DONE: reward={'1.0' if all_pass else '0.0'} "
        f"pass={sum(c['passed'] for c in cases)}/{len(cases)} "
        f"runtime={runtime_sec:.2f}s peak_rss={peak_rss_mib:.1f}MiB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
