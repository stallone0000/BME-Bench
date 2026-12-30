"""Independent blind verifier orchestrator for bme-178."""
import ctypes as ct
import hashlib
import importlib.util
import json
import os
import pickle
import pwd
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Exact SHA-256 digests of immutable files from PUBLIC-HANDOFF.md
IMMUTABLE_SHA256 = {
    "dXdTDAE.m": "7e6fcf9d680d46b0ed55255497bb88631bf9880630f898af7bf76c97c19ac4fb",
    "emit.py": "083193e32ea2aaf6993d55bb10edd44f61bcfad3e302e67bce24f02800fb285c",
    "engine.py": "51796a355644f27d317406a3f2913c65eefb3cc2c8816d4fec05d2655bd49149",
    "bridge.cpp": "91f69b7d55d8c97cf68c9ce053c4440c32f8bfeb72797ce0819839b34b246b12",
    "build.sh": "55ddbeaf7c33f6c01d59c46ba8bd77f9d702f46c4a554fa20735f19d460f6a23",
}

SUBMISSION_FILES = ("runSim.hpp", "evaluateModel.py")
MAX_SUBMISSION_BYTES = 512 * 1024
BUILD_TIMEOUT_SEC = 60.0
INTERNAL_DEADLINE_SEC = 550.0
MAX_TOTAL_RSS_MB = 3072.0

REPLAY_TOL = 2e-4
VOL_CONSERV_TOL = 1e-5
DAE_RES_TOL = 1e-6
DETERMINISM_TOL = 1e-10

# Exact CONTRACT.md quantitative limits
POOLED_LIMITS = {
    "log_correction": 0.055,
    "pressure_mmHg": 0.347,
    "cavity_volume_mL": 1.29,
    "valve_flow_mL_s": 1.678,
    "wall_stress_mmHg": 1.81,
}
REGIME_LIMITS = {
    "log_correction": 0.066,
    "pressure_mmHg": 0.421,
    "cavity_volume_mL": 1.60,
    "valve_flow_mL_s": 2.095,
    "wall_stress_mmHg": 2.206,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def send_obj(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def recv_obj(stream):
    hdr = stream.read(4)
    if not hdr or len(hdr) < 4:
        return None
    (length,) = struct.unpack("!I", hdr)
    buf = bytearray()
    while len(buf) < length:
        chunk = stream.read(length - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


def load_engine_from_dir(mod_name: str, directory: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(directory / "engine.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spawn_unprivileged_worker(worker_script: Path, cand_build_dir: Path, worker_tmp: Path):
    nobody = pwd.getpwnam("nobody")
    os.chown(worker_tmp, nobody.pw_uid, nobody.pw_gid)
    os.chmod(worker_tmp, 0o700)

    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": str(worker_tmp),
        "TMPDIR": str(worker_tmp),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    def preexec():
        os.setgid(nobody.pw_gid)
        os.setuid(nobody.pw_uid)

    return subprocess.Popen(
        [sys.executable, "-u", str(worker_script), str(cand_build_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(cand_build_dir),
        preexec_fn=preexec,
    )


def compute_case_errors(z_hat, z_true, obs_replay, obs_true):
    """Exact unweighted arithmetic mean errors per CONTRACT.md."""
    b2_hat = obs_replay[96:192]
    b2_true = obs_true[96:192]
    return {
        "log_correction": float(np.mean(np.abs(z_hat - z_true))),
        "pressure_mmHg": float(np.mean(np.abs(b2_hat[:, 0:6] - b2_true[:, 0:6]))),
        "cavity_volume_mL": float(np.mean(np.abs(b2_hat[:, 6:8] - b2_true[:, 6:8]))),
        "valve_flow_mL_s": float(np.mean(np.abs(b2_hat[:, 8:12] - b2_true[:, 8:12]))),
        "wall_stress_mmHg": float(np.mean(np.abs(b2_hat[:, 12:15] - b2_true[:, 12:15]))),
    }


def check_physical_invariants(states, obs, init):
    if states.shape != (192, 15) or obs.shape != (192, 16):
        return False, f"bad shapes {states.shape}, {obs.shape}", np.inf
    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(obs))):
        return False, "non-finite state or observable", np.inf
    if not np.all(states[:, 0] < 0.0):
        return False, f"xm_LV non-negative: max={states[:, 0].max()}", np.inf
    if not np.all(states[:, 2:15] > 0.0):
        return False, f"x[2:15] non-positive: min={states[:, 2:15].min()}", np.inf
    if not np.all(obs[:, 0:6] > 0.0):
        return False, f"pressure non-positive: min={obs[:, 0:6].min()}", np.inf
    init_vol = float(np.sum(init[7:15]))
    vol_drift = float(np.max(np.abs(np.sum(states[:, 7:15], axis=1) - init_vol)))
    if vol_drift > VOL_CONSERV_TOL:
        return False, f"volume drift {vol_drift:.3e} > {VOL_CONSERV_TOL}", vol_drift
    return True, "ok", vol_drift


class Grader:
    def __init__(self):
        self.start_time = time.perf_counter()
        self.cases = []
        self.families = {}
        self.metrics = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", extra=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if extra is not None:
            entry["extra"] = extra
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize_and_write(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0
        elapsed = time.perf_counter() - self.start_time
        self.metrics["total_elapsed_sec"] = round(elapsed, 3)

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        report = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "families": self.families,
            "metrics": self.metrics,
            "cases": self.cases,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        (LOG_DIR / "reward.txt").write_text(f"{reward}\n")
        return reward


def main():
    grader = Grader()
    orig_tests_mode = stat.S_IMODE(TESTS_DIR.stat().st_mode)
    tmp_root = Path(tempfile.mkdtemp(prefix="bme178_verify_"))
    os.chmod(tmp_root, 0o711)

    try:
        # ------------------------------------------------------------------
        # Family 1: integrity_and_build
        # ------------------------------------------------------------------
        sub_ok = True
        sub_msgs = []
        for fn in SUBMISSION_FILES:
            p = WORKSPACE_DIR / fn
            if not p.exists():
                sub_ok = False
                sub_msgs.append(f"missing {fn}")
                continue
            st = p.lstat()
            if not stat.S_ISREG(st.st_mode):
                sub_ok = False
                sub_msgs.append(f"{fn} is not a regular file")
            elif st.st_size >= MAX_SUBMISSION_BYTES:
                sub_ok = False
                sub_msgs.append(f"{fn} size {st.st_size} >= {MAX_SUBMISSION_BYTES}")
            else:
                sub_msgs.append(f"{fn}:{st.st_size}B")
        grader.record("integrity_and_build", "submission_files_valid", sub_ok, ", ".join(sub_msgs))

        imm_ok = True
        imm_msgs = []
        for fn, expected_hash in IMMUTABLE_SHA256.items():
            p = WORKSPACE_DIR / fn
            if not p.exists() or not stat.S_ISREG(p.lstat().st_mode):
                imm_ok = False
                imm_msgs.append(f"missing/non-reg {fn}")
            else:
                got = sha256_file(p)
                if got != expected_hash:
                    imm_ok = False
                    imm_msgs.append(f"modified {fn}")
        grader.record(
            "integrity_and_build",
            "immutable_files_intact",
            imm_ok,
            "all 5 immutable files match SHA-256" if imm_ok else "; ".join(imm_msgs),
        )

        if not (sub_ok and imm_ok):
            grader.finalize_and_write()
            return

        # Clean isolated candidate build dir (readable by nobody, owned by root)
        cand_dir = tmp_root / "cand_build"
        cand_dir.mkdir(mode=0o755)
        for fn in IMMUTABLE_SHA256:
            shutil.copy2(WORKSPACE_DIR / fn, cand_dir / fn)
        for fn in SUBMISSION_FILES:
            shutil.copy2(WORKSPACE_DIR / fn, cand_dir / fn)

        try:
            b_res = subprocess.run(
                ["sh", "build.sh"],
                cwd=cand_dir,
                timeout=BUILD_TIMEOUT_SEC,
                capture_output=True,
                text=True,
            )
            build_ok = (
                b_res.returncode == 0
                and (cand_dir / "kernel.so").exists()
                and (cand_dir / "model.hpp").exists()
                and (cand_dir / "fields.txt").exists()
            )
            build_detail = "ok" if build_ok else f"rc={b_res.returncode}: {b_res.stderr[-400:]}"
        except subprocess.TimeoutExpired:
            build_ok = False
            build_detail = f"build timeout > {BUILD_TIMEOUT_SEC}s"
        grader.record("integrity_and_build", "clean_build_succeeds", build_ok, build_detail)

        # Make candidate build dir read-only to nobody
        for item in cand_dir.iterdir():
            mode = 0o755 if item.name in ("kernel.so", "build.sh") else 0o644
            os.chmod(item, mode)

        # Independent verifier reference build dir (root-only 0700)
        ref_dir = tmp_root / "ref_build"
        ref_dir.mkdir(mode=0o700)
        for fn in IMMUTABLE_SHA256:
            shutil.copy2(WORKSPACE_DIR / fn, ref_dir / fn)
        shutil.copy2(TESTS_DIR / "reference.hpp", ref_dir / "runSim.hpp")
        ref_res = subprocess.run(
            ["sh", "build.sh"],
            cwd=ref_dir,
            timeout=BUILD_TIMEOUT_SEC,
            capture_output=True,
            text=True,
        )
        ref_ok = ref_res.returncode == 0 and (ref_dir / "kernel.so").exists()
        grader.record(
            "integrity_and_build",
            "reference_build_succeeds",
            ref_ok,
            "ok" if ref_ok else ref_res.stderr[-400:],
        )

        if not (build_ok and ref_ok):
            grader.finalize_and_write()
            return

        # Load reference engine and residual checker in root process
        ref_engine = load_engine_from_dir("ref_engine", ref_dir)
        vec_t = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
        ref_engine.lib.check_step_residual.argtypes = [
            vec_t, ct.c_double, ct.c_double, vec_t, vec_t, vec_t
        ]
        ref_engine.lib.check_step_residual.restype = ct.c_int

        # Copy worker script to a neutral 0555 directory and hide /tests from nobody
        worker_dir = tmp_root / "worker_bin"
        worker_dir.mkdir(mode=0o755)
        worker_script = worker_dir / "worker.py"
        shutil.copy2(TESTS_DIR / "worker.py", worker_script)
        os.chmod(worker_script, 0o555)

        # Generate the 480 hidden cases in memory before restricting /tests
        sys.path.insert(0, str(TESTS_DIR))
        import cohort as cohort_mod
        t_gen0 = time.perf_counter()
        all_cases = cohort_mod.generate_cohort(ref_engine, master_seed=20260719)
        grader.metrics["cohort_gen_sec"] = round(time.perf_counter() - t_gen0, 3)

        # Hide /tests from unprivileged workers during candidate execution (when writable)
        try:
            os.chmod(TESTS_DIR, 0o700)
        except OSError:
            pass

        # ------------------------------------------------------------------
        # Family 2: dae_physics_and_boundary (direct tests of candidate runSim.hpp)
        # ------------------------------------------------------------------
        dae_tmp = tmp_root / "w_dae"
        dae_tmp.mkdir()
        w_dae = spawn_unprivileged_worker(worker_script, cand_dir, dae_tmp)

        max_disc_res = 0.0
        max_dae_ref_err = 0.0
        max_dae_vol_drift = 0.0
        dae_phys_ok = True
        dae_phys_msg = "ok"
        dae_readonly_ok = True
        dae_all_ok = True

        # Test 12 diverse regime cases (case 0 of each regime) with challenging z corners
        corner_z = [
            np.full(11, 0.28),
            np.full(11, -0.28),
            np.array([0.29, -0.29, 0.25, -0.25, 0.28, -0.28, 0.27, -0.27, 0.29, -0.29, 0.25]),
            np.array([-0.29, 0.29, -0.25, 0.25, -0.28, 0.28, -0.27, 0.27, -0.29, 0.29, -0.25]),
        ]
        for r_idx in range(12):
            c_obj = all_cases[r_idx * cohort_mod.CASES_PER_REGIME]
            z_test = corner_z[r_idx % len(corner_z)] if r_idx < 4 else c_obj["z_true"]
            pub = c_obj["public"]
            send_obj(w_dae.stdin, {
                "cmd": "dae_test",
                "base": pub["base"],
                "init": pub["init"],
                "load": pub["load"],
                "z": z_test,
            })
            resp = recv_obj(w_dae.stdout)
            if not resp or not resp.get("ok"):
                dae_all_ok = False
                dae_phys_ok = False
                dae_phys_msg = f"regime {r_idx} failed: {resp}"
                break
            if not resp.get("init_intact", False):
                dae_readonly_ok = False

            cand_s = resp["states"]
            cand_y = resp["obs"]
            ref_s, ref_y = ref_engine.predict(
                {"base": pub["base"], "init": pub["init"], "load": pub["load"]},
                z_test,
            )
            ok_p, msg_p, v_drift = check_physical_invariants(cand_s, cand_y, pub["init"])
            max_dae_vol_drift = max(max_dae_vol_drift, v_drift)
            if not ok_p:
                dae_phys_ok = False
                dae_phys_msg = f"regime {r_idx}: {msg_p}"

            if cand_s.shape == ref_s.shape and cand_y.shape == ref_y.shape:
                err_s = float(np.max(np.abs(cand_s - ref_s)))
                err_y = float(np.max(np.abs(cand_y - ref_y)))
                max_dae_ref_err = max(max_dae_ref_err, err_s, err_y)
            else:
                max_dae_ref_err = np.inf

            # Direct discrete backward-Euler residual check across all 192 frames
            p_b1 = ref_engine.optParams(pub["base"], z_test)
            p_b2 = p_b1.copy()
            for lk, lv in pub["load"].items():
                p_b2[lk] *= lv
            q_b1 = np.array([p_b1[k] for k in ref_engine.fields], dtype=np.float64)
            q_b2 = np.array([p_b2[k] for k in ref_engine.fields], dtype=np.float64)
            dt1 = 60.0 / p_b1["HR"] / 96.0
            dt2 = 60.0 / p_b2["HR"] / 96.0
            res_buf = np.empty(15, dtype=np.float64)
            for beat, (q_b, dt_b, off) in enumerate(((q_b1, dt1, 0), (q_b2, dt2, 96))):
                for k in range(96):
                    prev_v = pub["init"] if (beat == 0 and k == 0) else cand_s[off + k - 1]
                    curr_v = np.ascontiguousarray(cand_s[off + k], dtype=np.float64)
                    prev_c = np.ascontiguousarray(prev_v, dtype=np.float64)
                    ok_r = ref_engine.lib.check_step_residual(
                        q_b, (k + 1) * dt_b, dt_b, prev_c, curr_v, res_buf
                    )
                    if ok_r != 1:
                        max_disc_res = np.inf
                    else:
                        max_disc_res = max(max_disc_res, float(np.max(np.abs(res_buf))))

        # Adversarial malformed / unphysical input handling (must return false -> ValueError)
        bad_p, bad_init = ref_engine.phantom()
        bad_cases = [
            np.full(15, np.nan),
            np.array([5.0, 0.0, -5.0, -1.0] + [-10.0] * 11, dtype=np.float64),
        ]
        bad_handled_ok = True
        bad_msgs = []
        for b_idx, b_init in enumerate(bad_cases):
            send_obj(w_dae.stdin, {"cmd": "dae_bad_input", "base": bad_p, "init": b_init})
            b_resp = recv_obj(w_dae.stdout)
            if not b_resp or not b_resp.get("ok") or not b_resp.get("raised_value_error"):
                bad_handled_ok = False
                bad_msgs.append(f"bad_case_{b_idx}: {b_resp}")

        try:
            send_obj(w_dae.stdin, {"cmd": "quit"})
        except Exception:
            pass
        w_dae.wait(timeout=10)

        grader.record(
            "dae_physics_and_boundary",
            "dae_discrete_residual_exact",
            dae_all_ok and np.isfinite(max_disc_res) and max_disc_res <= DAE_RES_TOL,
            f"max_discrete_residual={max_disc_res:.3e} (limit {DAE_RES_TOL:.1e})",
        )
        grader.record(
            "dae_physics_and_boundary",
            "dae_reference_agreement",
            dae_all_ok and np.isfinite(max_dae_ref_err) and max_dae_ref_err <= REPLAY_TOL,
            f"max_ref_discrepancy={max_dae_ref_err:.3e} (limit {REPLAY_TOL:.1e})",
        )
        grader.record(
            "dae_physics_and_boundary",
            "dae_volume_conservation",
            dae_all_ok and np.isfinite(max_dae_vol_drift) and max_dae_vol_drift <= VOL_CONSERV_TOL,
            f"max_vol_drift={max_dae_vol_drift:.3e} mL (limit {VOL_CONSERV_TOL:.1e})",
        )
        grader.record(
            "dae_physics_and_boundary",
            "dae_positivity_and_branch",
            dae_all_ok and dae_phys_ok,
            dae_phys_msg,
        )
        grader.record(
            "dae_physics_and_boundary",
            "dae_readonly_and_failure_handling",
            dae_readonly_ok and bad_handled_ok,
            "ok" if (dae_readonly_ok and bad_handled_ok) else f"readonly={dae_readonly_ok}, bad={bad_msgs}",
        )

        # ------------------------------------------------------------------
        # Parallel 2-worker sequential evaluation of all 480 cases
        # ------------------------------------------------------------------
        results_by_id = {}
        worker_errors = []
        peak_rss_by_worker = [0.0, 0.0]
        timed_out_flag = [False]

        def run_worker_slice(w_idx: int, slice_cases):
            w_tmp = tmp_root / f"w_{w_idx}"
            w_tmp.mkdir()
            proc = spawn_unprivileged_worker(worker_script, cand_dir, w_tmp)
            try:
                for c_obj in slice_cases:
                    if time.perf_counter() - grader.start_time > INTERNAL_DEADLINE_SEC:
                        timed_out_flag[0] = True
                        worker_errors.append(f"worker {w_idx} hit internal deadline {INTERNAL_DEADLINE_SEC}s")
                        proc.kill()
                        return
                    send_obj(proc.stdin, {
                        "cmd": "fit_case",
                        "case_id": c_obj["case_id"],
                        "case": c_obj["public"],
                    })
                    resp = recv_obj(proc.stdout)
                    if resp is None:
                        worker_errors.append(f"worker {w_idx} crashed on case {c_obj['case_id']}")
                        return
                    peak_rss_by_worker[w_idx] = max(
                        peak_rss_by_worker[w_idx], float(resp.get("rss_mb", 0.0))
                    )
                    results_by_id[c_obj["case_id"]] = resp
                send_obj(proc.stdin, {"cmd": "quit"})
                proc.wait(timeout=15)
            except Exception as exc:
                worker_errors.append(f"worker {w_idx} exception: {exc}")
                try:
                    proc.kill()
                except Exception:
                    pass

        slice0 = all_cases[0::2]
        slice1 = all_cases[1::2]
        t_fit0 = time.perf_counter()
        th0 = threading.Thread(target=run_worker_slice, args=(0, slice0))
        th1 = threading.Thread(target=run_worker_slice, args=(1, slice1))
        th0.start()
        th1.start()

        # Join with deadline watchdog
        while th0.is_alive() or th1.is_alive():
            if time.perf_counter() - grader.start_time > INTERNAL_DEADLINE_SEC + 5.0:
                timed_out_flag[0] = True
                break
            th0.join(timeout=0.5)
            th1.join(timeout=0.5)

        fit_wall_sec = time.perf_counter() - t_fit0
        combined_rss_mb = peak_rss_by_worker[0] + peak_rss_by_worker[1]
        grader.metrics["fit_wall_sec"] = round(fit_wall_sec, 3)
        grader.metrics["combined_peak_rss_mb"] = round(combined_rss_mb, 2)

        # ------------------------------------------------------------------
        # Family 3: anti_bypass_and_determinism
        # ------------------------------------------------------------------
        completed = len(results_by_id)
        ok_outputs = 0
        calls_used_all = True
        min_calls_delta = None
        unmodified_all = True
        first_fail_err = ""

        for c_obj in all_cases:
            cid = c_obj["case_id"]
            r = results_by_id.get(cid)
            if not r or not r.get("ok"):
                if not first_fail_err:
                    first_fail_err = f"case {cid}: {r.get('error') if r else 'missing'}"
                calls_used_all = False
                continue
            ok_outputs += 1
            cd = int(r.get("calls_delta", 0))
            if min_calls_delta is None or cd < min_calls_delta:
                min_calls_delta = cd
            if cd <= 0:
                calls_used_all = False
            if not r.get("unmodified", False):
                unmodified_all = False

        grader.record(
            "anti_bypass_and_determinism",
            "compiled_model_used_in_fit",
            (ok_outputs == len(all_cases)) and calls_used_all,
            f"ok={ok_outputs}/{len(all_cases)}, min_calls_delta={min_calls_delta}",
        )
        grader.record(
            "anti_bypass_and_determinism",
            "no_input_mutation",
            (ok_outputs == len(all_cases)) and unmodified_all,
            "all 480 case dicts unmodified" if (ok_outputs == len(all_cases) and unmodified_all) else "input mutation or incomplete run",
        )
        grader.record(
            "anti_bypass_and_determinism",
            "output_contract_valid",
            ok_outputs == len(all_cases),
            f"{ok_outputs}/{len(all_cases)} valid" + ("" if ok_outputs == len(all_cases) else f"; first={first_fail_err}"),
        )

        # Determinism check on 12 sentinel cases (1 per regime, reversed order in fresh worker)
        det_ok = False
        det_max_diff = np.inf
        det_msg = "skipped due to incomplete run or deadline"
        if ok_outputs == len(all_cases) and (time.perf_counter() - grader.start_time < INTERNAL_DEADLINE_SEC - 20.0):
            sentinel_ids = [r_idx * cohort_mod.CASES_PER_REGIME + 7 for r_idx in range(11, -1, -1)]
            det_tmp = tmp_root / "w_det"
            det_tmp.mkdir()
            w_det = spawn_unprivileged_worker(worker_script, cand_dir, det_tmp)
            det_max_diff = 0.0
            det_all = True
            for cid in sentinel_ids:
                send_obj(w_det.stdin, {
                    "cmd": "fit_case",
                    "case_id": cid,
                    "case": all_cases[cid]["public"],
                })
                d_resp = recv_obj(w_det.stdout)
                if not d_resp or not d_resp.get("ok"):
                    det_all = False
                    det_msg = f"failed on sentinel {cid}"
                    break
                diff = float(np.max(np.abs(d_resp["z"] - results_by_id[cid]["z"])))
                det_max_diff = max(det_max_diff, diff)
            try:
                send_obj(w_det.stdin, {"cmd": "quit"})
            except Exception:
                pass
            w_det.wait(timeout=10)
            det_ok = det_all and det_max_diff <= DETERMINISM_TOL
            det_msg = f"max_z_diff={det_max_diff:.3e} across 12 reversed-order sentinels"
        grader.record("anti_bypass_and_determinism", "determinism_check", det_ok, det_msg)

        within_budget = (
            (not timed_out_flag[0])
            and (len(worker_errors) == 0)
            and (time.perf_counter() - grader.start_time <= INTERNAL_DEADLINE_SEC)
            and (combined_rss_mb <= MAX_TOTAL_RSS_MB)
        )
        grader.record(
            "anti_bypass_and_determinism",
            "resource_and_timeout_budget",
            within_budget,
            f"elapsed={time.perf_counter() - grader.start_time:.2f}s/{INTERNAL_DEADLINE_SEC:.0f}s, "
            f"combined_rss={combined_rss_mb:.1f}MiB/{MAX_TOTAL_RSS_MB:.0f}MiB, errors={worker_errors}",
        )

        # ------------------------------------------------------------------
        # Family 4: replay_and_physical_invariants_480
        # + Per-regime & Pooled quantitative SLAs
        # ------------------------------------------------------------------
        replay_ok_cnt = 0
        max_replay_disc = 0.0
        max_vol_drift_480 = 0.0
        phys_ok_cnt = 0
        first_replay_err = ""

        regime_errors = {r_idx: [] for r_idx in range(12)}
        pooled_errors = []

        for c_obj in all_cases:
            cid = c_obj["case_id"]
            r = results_by_id.get(cid)
            if not r or not r.get("ok"):
                continue
            z_hat = r["z"]
            cand_s = r["states"]
            cand_y = r["obs"]
            pub = c_obj["public"]

            try:
                ref_s, ref_y = ref_engine.predict(
                    {"base": pub["base"], "init": pub["init"], "load": pub["load"]},
                    z_hat,
                )
            except Exception as exc:
                if not first_replay_err:
                    first_replay_err = f"case {cid} ref replay failed: {exc}"
                continue

            ok_p, msg_p, v_drift = check_physical_invariants(cand_s, cand_y, pub["init"])
            max_vol_drift_480 = max(max_vol_drift_480, v_drift)
            if ok_p:
                phys_ok_cnt += 1
            elif not first_replay_err:
                first_replay_err = f"case {cid} phys: {msg_p}"

            disc_s = float(np.max(np.abs(cand_s - ref_s)))
            disc_y = float(np.max(np.abs(cand_y - ref_y)))
            disc = max(disc_s, disc_y)
            max_replay_disc = max(max_replay_disc, disc)
            if np.isfinite(disc) and disc <= REPLAY_TOL:
                replay_ok_cnt += 1
            elif not first_replay_err:
                first_replay_err = f"case {cid} replay disc={disc:.4e}"

            # Evaluate quantitative errors using verifier's independent replay at z_hat
            errs = compute_case_errors(z_hat, c_obj["z_true"], ref_y, c_obj["obs_true"])
            regime_errors[c_obj["regime_idx"]].append(errs)
            pooled_errors.append(errs)

        grader.record(
            "replay_and_physical_invariants_480",
            "independent_replay_agreement_all_480",
            replay_ok_cnt == len(all_cases),
            f"passed={replay_ok_cnt}/{len(all_cases)}, max_disc={max_replay_disc:.4e} (limit {REPLAY_TOL})"
            + ("" if not first_replay_err else f"; {first_replay_err}"),
        )
        grader.record(
            "replay_and_physical_invariants_480",
            "physical_positivity_and_volume_all_480",
            phys_ok_cnt == len(all_cases),
            f"passed={phys_ok_cnt}/{len(all_cases)}, max_vol_drift={max_vol_drift_480:.3e} mL (limit {VOL_CONSERV_TOL})",
        )

        # ------------------------------------------------------------------
        # Families 5..16: 12 hidden regimes (40 cases each)
        # ------------------------------------------------------------------
        metric_keys = (
            "log_correction",
            "pressure_mmHg",
            "cavity_volume_mL",
            "valve_flow_mL_s",
            "wall_stress_mmHg",
        )
        regime_summary = {}
        for r_idx, (r_name, _, _) in enumerate(cohort_mod.REGIME_SPECS):
            fam_name = f"regime_{r_idx + 1:02d}_{r_name}"
            elist = regime_errors[r_idx]
            full_reg = len(elist) == cohort_mod.CASES_PER_REGIME
            r_means = {}
            for mk in metric_keys:
                if full_reg:
                    val = float(np.mean([e[mk] for e in elist]))
                    r_means[mk] = val
                    lim = REGIME_LIMITS[mk]
                    grader.record(
                        fam_name,
                        f"{mk}_within_regime_limit",
                        val <= lim,
                        f"{val:.6f} <= {lim}",
                    )
                else:
                    r_means[mk] = None
                    grader.record(
                        fam_name,
                        f"{mk}_within_regime_limit",
                        False,
                        f"incomplete regime ({len(elist)}/{cohort_mod.CASES_PER_REGIME})",
                    )
            regime_summary[r_name] = r_means

        grader.metrics["regimes"] = regime_summary

        # ------------------------------------------------------------------
        # Family 17: pooled_quantitative_sla (all 480 cases)
        # ------------------------------------------------------------------
        full_pooled = len(pooled_errors) == len(all_cases)
        pooled_summary = {}
        for mk in metric_keys:
            if full_pooled:
                val = float(np.mean([e[mk] for e in pooled_errors]))
                pooled_summary[mk] = val
                lim = POOLED_LIMITS[mk]
                grader.record(
                    "pooled_quantitative_sla",
                    f"{mk}_within_pooled_limit",
                    val <= lim,
                    f"{val:.6f} <= {lim}",
                )
            else:
                pooled_summary[mk] = None
                grader.record(
                    "pooled_quantitative_sla",
                    f"{mk}_within_pooled_limit",
                    False,
                    f"incomplete cohort ({len(pooled_errors)}/{len(all_cases)})",
                )
        grader.metrics["pooled"] = pooled_summary

        grader.finalize_and_write()
    finally:
        try:
            os.chmod(TESTS_DIR, orig_tests_mode)
        except Exception:
            pass
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
