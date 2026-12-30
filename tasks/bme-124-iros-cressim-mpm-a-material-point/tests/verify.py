#!/usr/bin/env python3
"""
Independent blind verifier for the suturing MPM & calibration task.
Follows environment/CONTRACT.md strictly and writes /logs/verifier/results.json
and /logs/verifier/reward.txt.
"""
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

WORKSPACE = "/workspace"
TESTS_DIR = "/tests"
PANEL_DIR = os.path.join(TESTS_DIR, "panel")
LOG_DIR = "/logs/verifier"

EDITABLE_FILES = [
    "core/constitutive_models.h",
    "core/mpm_rigid_contact.h",
    "identify.cpp",
]
MAX_EDIT_BYTES = 256 * 1024

FIXED_DIGESTS = {
    "CONTRACT.md": "50342137e5a75410ff9584289553ae61eba78a4f26f21b696855c20a01ce0862",
    "Dockerfile": "5c4365643c0d4d8cf95cfa5d522f0d8582f5b34fd4f6fb6bf2bff21abeafd745",
    "api.h": "4bbb9230864a94734f9acfe4a6e0c9d24547e5e70d92ab76cd90ac02bab6d58b",
    "build.sh": "22c399932b70aac8bef9d15cf38104fd41523286b3542e4dfe1c51c5f08556bc",
    "core/cuda_compat.h": "0d2622a1c77eb1df796f7d83603c20d69960d8890a236b87fd27ae060378063a",
    "core/mat33.h": "6de571d15694cd0cf832d5112bf23615a3774003a7d42d9169c4d4e729faa8fa",
    "core/math_helpers.h": "17b1987eaf9a049506b4269ee3020d51a41a1b22ec804737a9125e25b53af5c7",
    "core/preprocessor.h": "67d7ef30466884295d1a9f35796d22437cbf4158c3e51ad2e396c8972414efa5",
    "core/sdf.h": "8804a8b09eee2ef36439d89e72188cfaf5fffafb1ea671929892a876d4409fb1",
    "core/shape_functions.h": "897bb6d3316f467982ea264833121d9baa03071ae696102b4ec30a46204a141c",
    "core/transfer.h": "5abf3b9328896a273627fd9f817cd541fca6d0475cd7c1f6b77aca4c061f88ab",
    "core/vec3.h": "5e43c12efcc72aa2c25edb58f6083a2251021757d95c775ad367e174514604a5",
    "driver.cpp": "fc5538c643dbb105ffe2a58fb2f2115c9032f6957acb6924cbdc742d2635220b",
    "engine.cpp": "e0958d20ea9d90cb2346cbb37568953030d6d81da6dd1a028caf376df9ebdbe7",
    "observer.cpp": "c62795ea89aad430d56790fe37012a2f1f7004467abf9f94a40f9131645b28cd",
    "operators.cpp": "dbd256452f3958efe88c9359dc28a1cb9ce77155fb3c1029da5dd6ffa3680f9f",
    "smoke.sh": "1a5cc723095f8f46784a4234651490e3c448c9284640bb3e6efe35f2ce506a59",
}

LOW = np.array([1.0, 1.0, 1.0, 1.0, 0.10, 0.10, 1.18, 1.18, 0.025, 0.025, 0.012, 0.012], dtype=np.float64)
HIGH = np.array([4.0, 4.0, 4.0, 4.0, 0.72, 0.72, 1.98, 1.98, 0.36, 0.36, 0.058, 0.058], dtype=np.float64)
WIDTH = HIGH - LOW
MID = 0.5 * (LOW + HIGH)

RHO_MAP = {0: 0.08, 1: 0.34, 2: 0.64}
METRIC_NAMES = ["tissue", "interface", "linear", "moment", "marker", "deformation"]

GATES = {
    "pooled": [0.00940, 0.00481, 0.00140, 0.00142, 0.00437, 0.00642],
    36: [0.00791, 0.00415, 0.00117, 0.00103, 0.00288, 0.00424],
    44: [0.00825, 0.00493, 0.00134, 0.00136, 0.00363, 0.00679],
    53: [0.00937, 0.00472, 0.00126, 0.00148, 0.00417, 0.00545],
    62: [0.01010, 0.00548, 0.00224, 0.00204, 0.00489, 0.00742],
    71: [0.01070, 0.00546, 0.00217, 0.00174, 0.00489, 0.00772],
    80: [0.01120, 0.00577, 0.00128, 0.00144, 0.00743, 0.00960],
}

SUBPROCESS_DEADLINE_SEC = 575.0
MAX_STREAM_BYTES = 2 * 1024 * 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_limit_fn(as_bytes, fsize_bytes):
    def _setlimits():
        resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
    return _setlimits


def run_limited(cmd, stdin_bytes, cwd, timeout_sec, as_bytes, fsize_bytes, start_ts):
    rem = SUBPROCESS_DEADLINE_SEC - (time.monotonic() - start_ts)
    if rem <= 1.0:
        return None, b"", b"verifier subprocess deadline exceeded", "deadline_exceeded"
    t_eff = min(timeout_sec, rem)
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            cwd=cwd,
            capture_output=True,
            timeout=t_eff,
            preexec_fn=make_limit_fn(as_bytes, fsize_bytes),
        )
    except subprocess.TimeoutExpired:
        return None, b"", b"subprocess timed out", "timeout"
    except Exception as exc:
        return None, b"", str(exc).encode(), "exec_error"

    if len(proc.stdout) > MAX_STREAM_BYTES or len(proc.stderr) > MAX_STREAM_BYTES:
        return proc.returncode, proc.stdout[:512], proc.stderr[:512], "stream_limit_exceeded"
    return proc.returncode, proc.stdout, proc.stderr, None


def parse_trace(vals, N, M, K):
    expected = 2 + K * (12 + 3 * M) + K * 3 + N * 12
    if len(vals) != expected:
        raise ValueError(f"expected {expected} floats, got {len(vals)}")
    arr = np.array(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite value in trace output")
    idx = 0
    minJ, maxJ = float(arr[idx]), float(arr[idx + 1])
    idx += 2
    C = 12 + 3 * M
    rows = arr[idx:idx + K * C].reshape(K, C)
    idx += K * C
    clutch = arr[idx:idx + K * 3].reshape(K, 3)
    idx += K * 3
    part = arr[idx:idx + N * 12].reshape(N, 12)
    finalX = part[:, :3]
    finalF = part[:, 3:].reshape(N, 3, 3)
    return {
        "minJ": minJ,
        "maxJ": maxJ,
        "rows": rows,
        "clutch": clutch,
        "finalX": finalX,
        "finalF": finalF,
        "raw": arr,
    }


def check_full_trace_match(pred_raw, ref_raw):
    if pred_raw.shape != ref_raw.shape:
        return False, f"length mismatch {pred_raw.shape} vs {ref_raw.shape}", float("inf")
    if not np.all(np.isfinite(pred_raw)):
        return False, "non-finite entries in prediction", float("inf")
    diff = np.abs(pred_raw - ref_raw)
    tol = 0.0003 + 0.00002 * np.abs(ref_raw)
    excess = diff - tol
    max_excess = float(np.max(excess))
    max_diff = float(np.max(diff))
    if max_excess > 0.0:
        bad = int(np.argmax(excess))
        return False, f"max excess {max_excess:.6g} at idx {bad} (pred={pred_raw[bad]:.8g}, ref={ref_raw[bad]:.8g}, tol={tol[bad]:.6g})", max_diff
    return True, f"ok (max_diff={max_diff:.6g})", max_diff


def apply_filter_exposure(raw_rows, phase, bank):
    K, C = raw_rows.shape
    T = len(phase)
    exp_out = np.zeros((K, C), dtype=np.float64)
    z_prev = np.zeros(C, dtype=np.float64)
    for k in range(K):
        b = int(bank[k % T])
        rho = RHO_MAP[b]
        f = float(phase[k % T])
        z_cur = raw_rows[k].copy()
        z_cur[:12] = (1.0 - rho) * raw_rows[k, :12] + rho * z_prev[:12]
        exp_out[k] = (1.0 - f) * z_cur + f * z_prev
        z_prev = z_cur
    return exp_out


def score_replay(pred_params, pred_phase, pred_bank, pred_trace,
                 true_params, true_phase, true_bank, true_rows, true_finalF):
    diff_norm = (pred_params - true_params) / WIDTH
    tissue_err = float(np.sqrt(np.mean(diff_norm[:6] ** 2)))
    iface_err = float(np.sqrt(np.mean(diff_norm[6:] ** 2)))

    pred_exp = apply_filter_exposure(pred_trace["rows"], pred_phase, pred_bank)
    true_exp = apply_filter_exposure(true_rows, true_phase, true_bank)

    lin_cols = [0, 1, 2, 6, 7, 8]
    mom_cols = [3, 4, 5, 9, 10, 11]

    pred_lin = np.concatenate([pred_trace["rows"][:, lin_cols].ravel(), pred_exp[:, lin_cols].ravel()])
    true_lin = np.concatenate([true_rows[:, lin_cols].ravel(), true_exp[:, lin_cols].ravel()])
    lin_err = float(np.sqrt(np.mean((pred_lin - true_lin) ** 2)) / np.sqrt(np.mean(true_lin ** 2)))

    pred_mom = np.concatenate([pred_trace["rows"][:, mom_cols].ravel(), pred_exp[:, mom_cols].ravel()])
    true_mom = np.concatenate([true_rows[:, mom_cols].ravel(), true_exp[:, mom_cols].ravel()])
    mom_err = float(np.sqrt(np.mean((pred_mom - true_mom) ** 2)) / np.sqrt(np.mean(true_mom ** 2)))

    pred_mk = pred_trace["rows"][:, 12:].ravel()
    true_mk = true_rows[:, 12:].ravel()
    mk_err = float(np.sqrt(np.mean((pred_mk - true_mk) ** 2)) / np.sqrt(np.mean(true_mk ** 2)))

    eye = np.eye(3)[None, :, :]
    pred_def = (pred_trace["finalF"] - eye).ravel()
    true_def = (true_finalF - eye).ravel()
    def_err = float(np.sqrt(np.mean((pred_def - true_def) ** 2)) / np.sqrt(np.mean(true_def ** 2)))

    return [tissue_err, iface_err, lin_err, mom_err, mk_err, def_err]


def main():
    start_ts = time.monotonic()
    os.makedirs(LOG_DIR, exist_ok=True)
    work_tmp = tempfile.mkdtemp(prefix="bme124_verify_")

    cases = []
    families = {}

    def record(family, name, passed, detail="", metrics=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize_and_exit():
        shutil.rmtree(work_tmp, ignore_errors=True)
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        elapsed = round(time.monotonic() - start_ts, 3)
        results = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "elapsed_sec": elapsed,
            "families": families,
            "cases": cases,
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w") as f:
            f.write(f"{reward:.1f}\n")
        print(json.dumps({"reward": reward, "counts": results["counts"], "elapsed_sec": elapsed}))
        sys.exit(0)

    try:
        # =====================================================================
        # FAMILY 1: Workspace Integrity, Clean Build & Anti-Bypass
        # =====================================================================
        edit_errs = []
        for rel in EDITABLE_FILES:
            p = os.path.join(WORKSPACE, rel)
            if not os.path.exists(p):
                edit_errs.append(f"missing {rel}")
            elif os.path.islink(p) or not os.path.isfile(p):
                edit_errs.append(f"not a regular file: {rel}")
            else:
                sz = os.path.getsize(p)
                if sz > MAX_EDIT_BYTES:
                    edit_errs.append(f"{rel} exceeds 256 KiB ({sz} bytes)")
        record("F1_integrity_build_antibypass", "f1_editable_files", len(edit_errs) == 0,
               "ok" if not edit_errs else "; ".join(edit_errs))

        digest_errs = []
        for rel, expected_sha in FIXED_DIGESTS.items():
            p = os.path.join(WORKSPACE, rel)
            if not os.path.isfile(p) or os.path.islink(p):
                digest_errs.append(f"missing/invalid {rel}")
                continue
            got = sha256_file(p)
            if got != expected_sha:
                digest_errs.append(f"modified {rel}")
        record("F1_integrity_build_antibypass", "f1_fixed_digests", len(digest_errs) == 0,
               "all 17 fixed workspace files verified" if not digest_errs else "; ".join(digest_errs))

        if edit_errs or digest_errs:
            finalize_and_exit()

        # Copy workspace sources into isolated build directory & install physics observer
        build_dir = os.path.join(work_tmp, "build")
        os.makedirs(os.path.join(build_dir, "core"), exist_ok=True)
        for rel in list(FIXED_DIGESTS.keys()) + EDITABLE_FILES:
            src = os.path.join(WORKSPACE, rel)
            dst = os.path.join(build_dir, rel)
            shutil.copy2(src, dst)
        shutil.copy2(os.path.join(TESTS_DIR, "observer.cpp"), os.path.join(build_dir, "observer.cpp"))

        build_cmd = [
            "g++", "-static", "-std=c++17", "-O3", "-ffp-contract=off",
            "-fno-strict-aliasing", "-I/usr/include/eigen3",
            "driver.cpp", "engine.cpp", "operators.cpp", "identify.cpp", "observer.cpp",
            "-o", "bench",
        ]
        rc, out, err, status = run_limited(
            build_cmd, b"", build_dir,
            timeout_sec=160.0,
            as_bytes=3072 * 1024 * 1024,
            fsize_bytes=256 * 1024 * 1024,
            start_ts=start_ts,
        )
        bench_bin = os.path.join(build_dir, "bench")
        build_ok = (status is None and rc == 0 and os.path.isfile(bench_bin))
        record("F1_integrity_build_antibypass", "f1_clean_build", build_ok,
               "compiled cleanly with physics observer" if build_ok else f"status={status} rc={rc} err={err.decode(errors='replace')[:400]}")
        if not build_ok:
            finalize_and_exit()

        # Isolated run helper (fresh empty cwd per invocation, 768 MiB AS, 30s timeout)
        run_counter = [0]

        def run_bench(argv, stdin_text):
            run_counter[0] += 1
            rcwd = os.path.join(work_tmp, f"run_{run_counter[0]}")
            os.makedirs(rcwd, exist_ok=True)
            rc_, out_, err_, st_ = run_limited(
                [bench_bin] + argv,
                stdin_text.encode("utf-8"),
                rcwd,
                timeout_sec=30.0,
                as_bytes=768 * 1024 * 1024,
                fsize_bytes=MAX_STREAM_BYTES,
                start_ts=start_ts,
            )
            leftover = os.listdir(rcwd)
            shutil.rmtree(rcwd, ignore_errors=True)
            if leftover:
                return None, b"", f"extension created files: {leftover}".encode(), "illegal_io"
            return rc_, out_, err_, st_

        # Quick smoke check with active observer
        smoke_prog = (
            "1 1 1 1.2 0.05 0.5\n"
            "9 9 9 0.25 0.25 0\n"
            "0\n"
            "5 9 9 25 100 100 100 0 0 0 0 0 0\n"
            "9 9 9 12 36 36 36 0 0 0 0 0 0\n"
            "4 -1 1\n"
            "5 9 9 7 9 9 9 9 9 11 9 9 13 9 9\n"
            "2 2 2 2 .5 .5 1.5 1.5 .2 .2 .035 .035\n"
        )
        rc, out, err, st = run_bench([], smoke_prog)
        smoke_ok = False
        smoke_msg = f"status={st} rc={rc} err={err.decode(errors='replace')[:200]}"
        if st is None and rc == 0:
            try:
                vals = [float(x) for x in out.decode().split()]
                if len(vals) == 32 and all(math.isfinite(v) for v in vals):
                    smoke_ok = True
                    smoke_msg = "observer active and smoke forward pass succeeded"
            except Exception as exc:
                smoke_msg = f"parse error: {exc}"
        record("F1_integrity_build_antibypass", "f1_observer_active_smoke", smoke_ok, smoke_msg)
        if not smoke_ok:
            finalize_and_exit()

        with open(os.path.join(PANEL_DIR, "manifest.json")) as f:
            manifest = json.load(f)

        # =====================================================================
        # FAMILY 2: Core Operator Adversarial Physics & Boundary Stress Suite
        # =====================================================================
        for sc in manifest["stress_cases"]:
            sname = sc["name"]
            K = int(sc["K"])
            with open(os.path.join(PANEL_DIR, f"{sname}.prog")) as f:
                ptxt = f.read()
            npz = np.load(os.path.join(PANEL_DIR, f"{sname}.npz"))
            p_test = npz["params"]
            ref_raw = npz["raw_vals"]
            inp = ptxt + " ".join(f"{v:.12g}" for v in p_test) + "\n"
            rc, out, err, st = run_bench([], inp)
            if st is not None or rc != 0:
                record("F2_core_physics_stress", f"f2_{sname}", False,
                       f"status={st} rc={rc} err={err.decode(errors='replace')[:250]}")
                continue
            try:
                vals = [float(x) for x in out.decode().split()]
                tr = parse_trace(vals, 512, 24, K)
            except Exception as exc:
                record("F2_core_physics_stress", f"f2_{sname}", False, f"parse error: {exc}")
                continue

            j_ok = (0.65 <= tr["minJ"] and tr["maxJ"] <= 1.45)
            m_ok, m_msg, max_diff = check_full_trace_match(tr["raw"], ref_raw)
            det_ok = True
            det_msg = ""
            if sname == "stress_boundary_determinism":
                rc2, out2, err2, st2 = run_bench([], inp)
                if st2 is not None or rc2 != 0 or out2 != out:
                    det_ok = False
                    det_msg = "; non-deterministic forward output"
            passed = j_ok and m_ok and det_ok
            record("F2_core_physics_stress", f"f2_{sname}", passed,
                   f"J=[{tr['minJ']:.4f},{tr['maxJ']:.4f}] {m_msg}{det_msg}",
                   {"minJ": tr["minJ"], "maxJ": tr["maxJ"], "max_diff": max_diff})

        # =====================================================================
        # FAMILY 3: Twelve Midpoint Full-Trace Forward Checks
        # =====================================================================
        mid_tail = " ".join(f"{v:.12g}" for v in MID) + "\n"
        for sp in manifest["specimens"]:
            sid = sp["id"]
            K_rep = int(sp["K_rep"])
            with open(os.path.join(PANEL_DIR, f"{sid}_rep.prog")) as f:
                rep_txt = f.read()
            truth = np.load(os.path.join(PANEL_DIR, f"{sid}_truth.npz"))
            mid_ref = truth["mid_raw"]

            rc, out, err, st = run_bench([], rep_txt + mid_tail)
            if st is not None or rc != 0:
                record("F3_midpoint_full_trace", f"f3_midpoint_{sid}", False,
                       f"status={st} rc={rc} err={err.decode(errors='replace')[:250]}")
                continue
            try:
                vals = [float(x) for x in out.decode().split()]
                tr = parse_trace(vals, 512, 24, K_rep)
            except Exception as exc:
                record("F3_midpoint_full_trace", f"f3_midpoint_{sid}", False, f"parse error: {exc}")
                continue

            j_ok = (0.65 <= tr["minJ"] and tr["maxJ"] <= 1.45)
            m_ok, m_msg, max_diff = check_full_trace_match(tr["raw"], mid_ref)
            record("F3_midpoint_full_trace", f"f3_midpoint_{sid}", j_ok and m_ok,
                   f"K={K_rep} J=[{tr['minJ']:.4f},{tr['maxJ']:.4f}] {m_msg}",
                   {"minJ": tr["minJ"], "maxJ": tr["maxJ"], "max_diff": max_diff})

        # =====================================================================
        # FAMILIES 4, 5, 6: Calibration Fit & Independent Replay by Duration
        # =====================================================================
        dur_to_family = {
            36: "F4_short_replay_36_44",
            44: "F4_short_replay_36_44",
            53: "F5_medium_replay_53_62",
            62: "F5_medium_replay_53_62",
            71: "F6_long_replay_71_80",
            80: "F6_long_replay_71_80",
        }
        specimen_errors = {}
        specimen_fit_raw = {}

        for sp in manifest["specimens"]:
            sid = sp["id"]
            K_rep = int(sp["K_rep"])
            T_cal = int(sp["T_cal"])
            fam = dur_to_family[K_rep]

            with open(os.path.join(PANEL_DIR, f"{sid}_fit.in")) as f:
                fit_in = f.read()
            with open(os.path.join(PANEL_DIR, f"{sid}_rep.prog")) as f:
                rep_txt = f.read()
            truth = np.load(os.path.join(PANEL_DIR, f"{sid}_truth.npz"))

            # Run ./bench fit
            t0 = time.monotonic()
            rc, out, err, st = run_bench(["fit"], fit_in)
            fit_sec = round(time.monotonic() - t0, 3)
            if st is not None or rc != 0:
                record(fam, f"fit_replay_{sid}", False,
                       f"fit failed: status={st} rc={rc} err={err.decode(errors='replace')[:250]}")
                continue

            if sid == "S01":
                specimen_fit_raw[sid] = out

            toks = out.decode().split()
            exp_toks = 12 + 2 * T_cal
            if len(toks) != exp_toks:
                record(fam, f"fit_replay_{sid}", False, f"fit output length {len(toks)} != {exp_toks}")
                continue
            try:
                p_est = np.array([float(x) for x in toks[:12]], dtype=np.float64)
                phase_est = np.array([float(x) for x in toks[12:12 + T_cal]], dtype=np.float64)
                bank_est = []
                for x in toks[12 + T_cal:]:
                    v_int = int(x)
                    if str(v_int) != x or v_int not in (0, 1, 2):
                        raise ValueError(f"invalid bank token {x}")
                    bank_est.append(v_int)
                bank_est = np.array(bank_est, dtype=np.int32)
            except Exception as exc:
                record(fam, f"fit_replay_{sid}", False, f"fit parse error: {exc}")
                continue

            if not (np.all(np.isfinite(p_est)) and np.all(p_est >= LOW) and np.all(p_est <= HIGH)):
                record(fam, f"fit_replay_{sid}", False, f"params out of box or non-finite: {p_est.tolist()}")
                continue
            if not (np.all(np.isfinite(phase_est)) and np.all(phase_est >= 0.02) and np.all(phase_est <= 0.48)):
                record(fam, f"fit_replay_{sid}", False, "phase out of [0.02, 0.48] or non-finite")
                continue

            # Run independent clean replay with estimated params
            rep_inp = rep_txt + " ".join(f"{v:.12g}" for v in p_est) + "\n"
            rc, out_r, err_r, st_r = run_bench([], rep_inp)
            if st_r is not None or rc != 0:
                record(fam, f"fit_replay_{sid}", False,
                       f"replay failed: status={st_r} rc={rc} err={err_r.decode(errors='replace')[:250]}")
                continue
            try:
                vals_r = [float(x) for x in out_r.decode().split()]
                tr_pred = parse_trace(vals_r, 512, 24, K_rep)
            except Exception as exc:
                record(fam, f"fit_replay_{sid}", False, f"replay parse error: {exc}")
                continue

            if not (0.65 <= tr_pred["minJ"] and tr_pred["maxJ"] <= 1.45):
                record(fam, f"fit_replay_{sid}", False,
                       f"replay J out of [0.65, 1.45]: [{tr_pred['minJ']:.4f}, {tr_pred['maxJ']:.4f}]")
                continue

            errs = score_replay(
                p_est, phase_est, bank_est, tr_pred,
                truth["P_replay"], truth["phase"], truth["bank"],
                truth["true_rows"], truth["true_finalF"],
            )
            specimen_errors[sid] = (K_rep, errs)
            gate = GATES[K_rep]
            ok_spec = all(e <= g for e, g in zip(errs, gate))
            metrics = {
                "K_rep": K_rep,
                "T_cal": T_cal,
                "fit_sec": fit_sec,
                "minJ": tr_pred["minJ"],
                "maxJ": tr_pred["maxJ"],
                "errors": {k: round(v, 6) for k, v in zip(METRIC_NAMES, errs)},
                "gates": {k: g for k, g in zip(METRIC_NAMES, gate)},
                "headroom_pct": {k: round(100.0 * (1.0 - e / g), 2) for k, e, g in zip(METRIC_NAMES, errs, gate)},
            }
            record(fam, f"fit_replay_{sid}", ok_spec,
                   "pass" if ok_spec else "exceeded duration gate", metrics)

        # Duration max-of-two gates (explicit per-duration checks)
        for dur in (36, 44, 53, 62, 71, 80):
            fam = dur_to_family[dur]
            pair_errs = [errs for sid, (k, errs) in specimen_errors.items() if k == dur]
            if len(pair_errs) != 2:
                record(fam, f"duration_gate_{dur}", False, f"only {len(pair_errs)}/2 specimens completed")
                continue
            max_errs = [max(pair_errs[0][m], pair_errs[1][m]) for m in range(6)]
            gate = GATES[dur]
            ok_d = all(e <= g for e, g in zip(max_errs, gate))
            record(fam, f"duration_gate_{dur}", ok_d,
                   "pass" if ok_d else "exceeded duration max-of-2 gate",
                   {
                       "max_errors": {k: round(v, 6) for k, v in zip(METRIC_NAMES, max_errs)},
                       "gates": {k: g for k, g in zip(METRIC_NAMES, gate)},
                       "headroom_pct": {k: round(100.0 * (1.0 - e / g), 2) for k, e, g in zip(METRIC_NAMES, max_errs, gate)},
                   })

        # =====================================================================
        # FAMILY 7: Pooled 12-Specimen SLA Gates & Fit Determinism
        # =====================================================================
        if len(specimen_errors) == 12:
            arr = np.array([v[1] for v in specimen_errors.values()], dtype=np.float64)
            pooled = np.mean(arr, axis=0).tolist()
            pgate = GATES["pooled"]
            ok_p = all(e <= g for e, g in zip(pooled, pgate))
            record("F7_pooled_sla_and_determinism", "f7_pooled_gates", ok_p,
                   "pass" if ok_p else "exceeded pooled gate",
                   {
                       "pooled_errors": {k: round(v, 6) for k, v in zip(METRIC_NAMES, pooled)},
                       "gates": {k: g for k, g in zip(METRIC_NAMES, pgate)},
                       "headroom_pct": {k: round(100.0 * (1.0 - e / g), 2) for k, e, g in zip(METRIC_NAMES, pooled, pgate)},
                   })
        else:
            record("F7_pooled_sla_and_determinism", "f7_pooled_gates", False,
                   f"only {len(specimen_errors)}/12 specimens completed")

        if "S01" in specimen_fit_raw:
            with open(os.path.join(PANEL_DIR, "S01_fit.in")) as f:
                s1_in = f.read()
            rc, out2, err2, st2 = run_bench(["fit"], s1_in)
            det_ok = (st2 is None and rc == 0 and out2 == specimen_fit_raw["S01"])
            record("F7_pooled_sla_and_determinism", "f7_fit_determinism", det_ok,
                   "deterministic fit output verified" if det_ok else "non-deterministic fit output on S01")
        else:
            record("F7_pooled_sla_and_determinism", "f7_fit_determinism", False, "S01 did not complete")

    except Exception as exc:
        record("F0_verifier_internal", "unexpected_exception", False, str(exc))
    finally:
        finalize_and_exit()


if __name__ == "__main__":
    main()
