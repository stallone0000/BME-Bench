"""Root-privileged hidden verifier for gated microvascular MRI reconstruction.

Verifies:
1. Byte-exact integrity of /workspace/syn.py up to `    # BEGIN EXTENSION`.
2. Real upstream execution of syn.pipenet / GetTrajUniformSeed / calcMicroPar / getGradPGSE.
3. Exact encode(walk, gradients, dt) accuracy (<= 1e-7) across 15x12=180 real walks + adversarial edge cases.
4. Full admissibility, physical bounds, simplex & fixed-anatomy constraints, read-only safety,
   < 3 GiB memory budget, and determinism across 12 regimes x 3 acquisitions = 36 acquisitions.
5. All 12 Pooled & Peak SLA ceilings specified in CONTRACT.md.
"""

import hashlib
import importlib.util
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

from hidden_workload import (
    ACQS_PER_REGIME,
    A_OBS,
    A_TOTAL,
    CEILINGS_PEAK,
    CEILINGS_POOLED,
    DT_SEC,
    EXPECTED_PREFIX_SHA256,
    K_KNOTS,
    L_SAMPLES,
    M_SHOTS,
    N_NETWORKS,
    PREFIX_MARKER,
    S_SPINS,
    T_PHASES,
    V_VOXELS,
    build_gradient_bank,
    build_network_geometry,
    generate_acquisition,
    reference_encode,
    regime_configs,
)

MAX_RSS_BYTES = 3 * (1024 ** 3)  # 3 GiB
SYN_PATH = "/workspace/syn.py"
LOG_DIR = "/logs/verifier"


class GraderState:
    def __init__(self):
        self.cases = []
        self.families = {}
        self.metrics = {}

    def add_case(self, family, name, passed, detail="", extra=None):
        entry = {
            "family": family,
            "name": name,
            "status": "pass" if passed else "fail",
            "detail": detail,
        }
        if extra is not None:
            entry["data"] = extra
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def write_outputs(self, elapsed_sec, peak_rss_bytes):
        os.makedirs(LOG_DIR, exist_ok=True)
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["status"] == "pass")
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mb": round(peak_rss_bytes / (1024.0 * 1024.0), 2),
            "families": self.families,
            "metrics": self.metrics,
            "cases": self.cases,
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")
        return reward


def check_prefix_integrity():
    if not os.path.isfile(SYN_PATH):
        return False, "Missing /workspace/syn.py"
    raw = open(SYN_PATH, "rb").read()
    idx = raw.find(PREFIX_MARKER)
    if idx < 0:
        return False, "Extension marker `    # BEGIN EXTENSION` not found in /workspace/syn.py"
    prefix = raw[: idx + len(PREFIX_MARKER)]
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != EXPECTED_PREFIX_SHA256:
        return False, f"Prefix SHA-256 mismatch: got {digest}, expected {EXPECTED_PREFIX_SHA256}"
    return True, f"Prefix intact ({len(prefix)} bytes, sha256={digest[:16]}...)"


def load_upstream_prefix_module(tmp_dir):
    """Load ONLY the verified prefix of /workspace/syn.py (before extension) in root
    process so root never executes untrusted candidate code."""
    raw = open(SYN_PATH, "rb").read()
    idx = raw.find(PREFIX_MARKER)
    prefix_src = raw[: idx + len(PREFIX_MARKER)].decode("utf-8") + "\n"
    mod_path = os.path.join(tmp_dir, "syn_prefix_only.py")
    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(prefix_src)
    spec = importlib.util.spec_from_file_location("syn_prefix_only", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class WorkerClient:
    def __init__(self, worker_script, ipc_dir):
        self.ipc_dir = ipc_dir
        self.req_dir = os.path.join(ipc_dir, "req")
        self.resp_dir = os.path.join(ipc_dir, "resp")
        os.makedirs(self.req_dir, exist_ok=True)
        os.makedirs(self.resp_dir, exist_ok=True)
        nobody = pwd.getpwnam("nobody")
        os.chmod(ipc_dir, 0o755)
        os.chmod(self.req_dir, 0o755)
        os.chown(self.resp_dir, nobody.pw_uid, nobody.pw_gid)
        os.chmod(self.resp_dir, 0o755)

        worker_dst = os.path.join(ipc_dir, "eval_worker.py")
        shutil.copy2(worker_script, worker_dst)
        os.chmod(worker_dst, 0o644)

        cmd_r, cmd_w = os.pipe()
        ack_r, ack_w = os.pipe()
        self.stderr_log = os.path.join(ipc_dir, "worker_io.log")
        self._log_fh = open(self.stderr_log, "w", encoding="utf-8")

        def _drop_privs():
            os.setgid(nobody.pw_gid)
            os.setuid(nobody.pw_uid)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HOME"] = "/tmp"
        env["OPENBLAS_NUM_THREADS"] = env.get("OPENBLAS_NUM_THREADS", "2")
        env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "2")
        env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "2")
        env["TORCH_NUM_THREADS"] = env.get("TORCH_NUM_THREADS", "2")

        self.proc = subprocess.Popen(
            [sys.executable, worker_dst, str(cmd_r), str(ack_w), ipc_dir],
            stdin=subprocess.DEVNULL,
            stdout=self._log_fh,
            stderr=self._log_fh,
            pass_fds=(cmd_r, ack_w),
            preexec_fn=_drop_privs,
            env=env,
        )
        os.close(cmd_r)
        os.close(ack_w)
        self.cmd_f = os.fdopen(cmd_w, "w", encoding="utf-8")
        self.ack_f = os.fdopen(ack_r, "r", encoding="utf-8")
        self.peak_rss_bytes = 0

    def read_ack(self):
        line = self.ack_f.readline()
        if not line:
            rc = self.proc.poll()
            raise RuntimeError(f"Worker exited unexpectedly (returncode={rc})")
        msg = json.loads(line)
        self.peak_rss_bytes = max(self.peak_rss_bytes, int(msg.get("peak_rss_bytes", 0)))
        return msg

    def request(self, payload):
        self.cmd_f.write(json.dumps(payload) + "\n")
        self.cmd_f.flush()
        return self.read_ack()

    def close(self):
        try:
            if self.proc.poll() is None:
                self.request({"op": "quit"})
        except Exception:
            pass
        for fh in (self.cmd_f, self.ack_f, self._log_fh):
            try:
                fh.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass


def validate_real_float_array(arr, expected_shape, name):
    if list(arr.shape) != list(expected_shape):
        return False, f"{name} shape {arr.shape} != expected {expected_shape}"
    if not np.issubdtype(arr.dtype, np.floating):
        return False, f"{name} dtype {arr.dtype} is not real floating"
    if not np.all(np.isfinite(arr)):
        return False, f"{name} contains NaN or Inf"
    return True, "ok"


def compute_acq_metrics(f_p, d_p, w_p, g_p, truth, spectra, props):
    f_t, d_t, w_t, g_t = truth["f"], truth["d"], truth["w"], truth["gain"]
    U_p = np.einsum("vtnk,nk->vt", w_p, props[:, :, 1])
    U_t = np.einsum("vtnk,nk->vt", w_t, props[:, :, 1])
    C_p = np.einsum("vtnk,nk->vt", w_p, props[:, :, 3])
    C_t = np.einsum("vtnk,nk->vt", w_t, props[:, :, 3])
    dC_p = np.roll(C_p, -1, axis=1) - C_p
    dC_t = np.roll(C_t, -1, axis=1) - C_t
    R_p = np.einsum("vtnk,nkc->vtc", w_p, spectra[:, :, A_OBS:])
    R_t = np.einsum("vtnk,nkc->vtc", w_t, spectra[:, :, A_OBS:])
    return {
        "f": float(np.mean(np.abs(f_p - f_t))),
        "d": float(np.mean(np.abs(d_p - d_t))),
        "U": float(np.mean(np.abs(U_p - U_t))),
        "dC": float(np.mean(np.abs(dC_p - dC_t))),
        "R": float(np.mean(np.abs(R_p - R_t))),
        "gain": float(np.mean(np.abs(g_p - g_t))),
    }


def main():
    t_start = time.time()
    state = GraderState()
    peak_rss = 0
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    priv_dir = tempfile.mkdtemp(prefix="bme_priv_")
    os.chmod(priv_dir, 0o700)
    ipc_dir = tempfile.mkdtemp(prefix="bme_ipc_")
    worker = None
    tests_mode_changed = False

    try:
        # 1) Prefix integrity check
        ok_pref, pref_msg = check_prefix_integrity()
        state.add_case("integration_and_integrity", "syn_prefix_integrity", ok_pref, pref_msg)
        if not ok_pref:
            state.write_outputs(time.time() - t_start, peak_rss)
            return

        # 2) Build real calibration walks using verified upstream prefix in root
        try:
            syn_pref = load_upstream_prefix_module(priv_dir)
            rng_bank = np.random.default_rng(20260401)
            gradients, b_vec = build_gradient_bank(syn_pref.getGradPGSE, DT_SEC, L_SAMPLES)

            walks = []
            props = np.empty((N_NETWORKS, K_KNOTS, 4), dtype=np.float64)
            ref_spectra = np.empty((N_NETWORKS, K_KNOTS, A_TOTAL), dtype=np.float64)

            for n in range(N_NETWORKS):
                nodes, radii, idxin, idxout, q_knots = build_network_geometry(
                    n, rng_bank, syn_pref.pipenet, u_scale=2.05
                )
                for k, qin in enumerate(q_knots):
                    net = syn_pref.pipenet(nodes, radii.copy(), float(qin), idxin, idxout)
                    walk, h = net.GetTrajUniformSeed(L_SAMPLES, S_SPINS, DT_SEC, int(10000 + n * 100 + k))
                    vm, vs = net.calcMicroPar()
                    props[n, k] = [float(qin), float(vm), float(vs), float(h)]
                    ref_spectra[n, k] = reference_encode(walk, gradients, DT_SEC)
                    walks.append((n, k, np.ascontiguousarray(walk, dtype=np.float64)))

            # Cross-check reference_encode against upstream Traj2Signal on sample walk
            mag_t2s, _, _ = syn_pref.Traj2Signal(
                walks[-1][2], gradients[0, 0], gradients[0, 1], gradients[0, 2], DT_SEC
            )
            assert abs(float(mag_t2s) - float(ref_spectra[-1, -1, 0])) < 1e-12

            state.add_case(
                "integration_and_integrity",
                "upstream_calibration_execution",
                True,
                f"Generated {len(walks)} capillary spin walks (L={L_SAMPLES}, S={S_SPINS}) via untouched syn.pipenet",
            )
        except Exception as exc:
            state.add_case(
                "integration_and_integrity",
                "upstream_calibration_execution",
                False,
                f"Upstream calibration failed: {type(exc).__name__}: {exc}",
            )
            state.write_outputs(time.time() - t_start, peak_rss)
            return

        # 3) Hide /tests from unprivileged worker while worker runs
        try:
            os.chmod(tests_dir, 0o700)
            tests_mode_changed = True
        except Exception:
            tests_mode_changed = False

        worker = WorkerClient(os.path.join(tests_dir, "eval_worker.py"), ipc_dir)
        init_ack = worker.read_ack()
        peak_rss = max(peak_rss, worker.peak_rss_bytes)
        if not init_ack.get("ok"):
            state.add_case(
                "integration_and_integrity",
                "encode_bank_accuracy",
                False,
                init_ack.get("error", "Worker import failed"),
            )
            state.write_outputs(time.time() - t_start, peak_rss)
            return

        # 4) Test encode() on all 180 real walks
        grad_rel = os.path.join("req", "gradients.npy")
        np.save(os.path.join(ipc_dir, grad_rel), gradients)
        os.chmod(os.path.join(ipc_dir, grad_rel), 0o444)
        ack = worker.request({"op": "load_common_encode", "gradients": grad_rel})
        if not ack.get("ok"):
            raise RuntimeError(ack.get("error", "load_common_encode failed"))

        cand_spectra = np.empty((N_NETWORKS, K_KNOTS, A_TOTAL), dtype=np.float64)
        max_enc_err = 0.0
        enc_ok = True
        enc_detail = ""
        walk_rel = os.path.join("req", "walk.npy")
        out_rel = os.path.join("resp", "enc.npy")
        for n, k, walk in walks:
            np.save(os.path.join(ipc_dir, walk_rel), walk)
            os.chmod(os.path.join(ipc_dir, walk_rel), 0o444)
            ack = worker.request({
                "op": "encode",
                "walk": walk_rel,
                "gradients": None,
                "dt": DT_SEC,
                "out": out_rel,
            })
            peak_rss = max(peak_rss, worker.peak_rss_bytes)
            if not ack.get("ok"):
                enc_ok = False
                enc_detail = f"encode failed at (n={n}, k={k}): {ack.get('error')}"
                break
            arr = np.load(os.path.join(ipc_dir, out_rel), allow_pickle=False)
            ok_arr, msg_arr = validate_real_float_array(arr, (A_TOTAL,), "encode_out")
            if not ok_arr:
                enc_ok = False
                enc_detail = f"Invalid output at (n={n}, k={k}): {msg_arr}"
                break
            err = float(np.max(np.abs(arr - ref_spectra[n, k])))
            max_enc_err = max(max_enc_err, err)
            cand_spectra[n, k] = arr

        if enc_ok:
            enc_ok = max_enc_err <= 1e-7
            enc_detail = f"max_abs_err={max_enc_err:.3e} across {N_NETWORKS}x{K_KNOTS}x{A_TOTAL} entries (tol 1e-7)"
        state.add_case(
            "integration_and_integrity",
            "encode_bank_accuracy",
            enc_ok,
            enc_detail,
            {"max_abs_err": max_enc_err},
        )
        state.metrics["encode_max_abs_err"] = max_enc_err

        # Free walks memory before acquisitions
        del walks

        # 5) Adversarial encode edge cases
        def run_encode_edge(case_name, walk_e, grads_e, dt_e):
            w_rel = os.path.join("req", "walk_edge.npy")
            g_rel = os.path.join("req", "grad_edge.npy")
            o_rel = os.path.join("resp", "enc_edge.npy")
            np.save(os.path.join(ipc_dir, w_rel), np.ascontiguousarray(walk_e, dtype=np.float64))
            np.save(os.path.join(ipc_dir, g_rel), np.ascontiguousarray(grads_e, dtype=np.float64))
            os.chmod(os.path.join(ipc_dir, w_rel), 0o444)
            os.chmod(os.path.join(ipc_dir, g_rel), 0o444)
            r = worker.request({"op": "encode", "walk": w_rel, "gradients": g_rel, "dt": float(dt_e), "out": o_rel})
            if not r.get("ok"):
                state.add_case("encode_adversarial_edge_cases", case_name, False, r.get("error", "failed"))
                return
            arr = np.load(os.path.join(ipc_dir, o_rel), allow_pickle=False)
            ok_a, msg_a = validate_real_float_array(arr, (grads_e.shape[0],), case_name)
            if not ok_a:
                state.add_case("encode_adversarial_edge_cases", case_name, False, msg_a)
                return
            ref = reference_encode(walk_e, grads_e, dt_e)
            err = float(np.max(np.abs(arr - ref)))
            state.add_case(
                "encode_adversarial_edge_cases",
                case_name,
                err <= 1e-7,
                f"max_abs_err={err:.3e} (tol 1e-7)",
                {"max_abs_err": err},
            )

        rng_edge = np.random.default_rng(987654)
        # Edge 1: Zero gradient -> exact magnitude 1.0
        w_zero = rng_edge.normal(0.0, 0.2, size=(3, L_SAMPLES, 32))
        g_zero = np.zeros((3, 3, L_SAMPLES), dtype=np.float64)
        run_encode_edge("encode_zero_gradient", w_zero, g_zero, DT_SEC)

        # Edge 2: Asymmetric lobes with non-zero endpoints and trailing zeros
        g_asym = np.zeros((4, 3, L_SAMPLES), dtype=np.float64)
        g_asym[0, 0, 0] = 1.8e-5; g_asym[0, 0, 1:40] = 1.2e-5; g_asym[0, 0, 60:110] = -1.0e-5
        g_asym[1, 1, 5:50] = -1.5e-5; g_asym[1, 1, 150:201] = 1.4e-5  # includes final endpoint L-1!
        g_asym[2, :, 10:80] = rng_edge.uniform(-1e-5, 1e-5, size=(3, 70))
        g_asym[3, 2, :] = np.sin(np.linspace(0, 4 * np.pi, L_SAMPLES)) * 1.1e-5
        run_encode_edge("encode_asymmetric_and_endpoints", w_zero, g_asym, DT_SEC)

        # Edge 3: Large unwrapped periodic translation (> 25 mm)
        t_axis = np.arange(L_SAMPLES, dtype=np.float64)[None, :, None] * DT_SEC
        vel_large = rng_edge.uniform(120.0, 350.0, size=(3, 1, 64))
        w_large = rng_edge.uniform(-2.0, 2.0, size=(3, 1, 64)) + vel_large * t_axis
        run_encode_edge("encode_large_periodic_translation", w_large, gradients[:6], DT_SEC)

        # Edge 4: Single-spin (S=1) exact unit modulus check
        w_single = rng_edge.normal(0.0, 0.5, size=(3, L_SAMPLES, 1))
        run_encode_edge("encode_single_spin_unit_modulus", w_single, gradients[:8], DT_SEC)

        # If encode failed, stop before reconstruct or still run reconstruct with ref_spectra?
        # CONTRACT: "The resulting bank is passed to the inverse operator as spectra"
        if not enc_ok:
            state.write_outputs(time.time() - t_start, peak_rss)
            return

        # 6) Load common calibration (candidate's verified spectra, properties, b, x) once in worker
        x_vec = np.linspace(-1.0, 1.0, V_VOXELS, dtype=np.float64)
        for fname, arr in [
            ("b.npy", b_vec),
            ("x.npy", x_vec),
            ("spectra.npy", cand_spectra),
            ("properties.npy", props),
        ]:
            p = os.path.join(ipc_dir, "req", fname)
            np.save(p, np.ascontiguousarray(arr, dtype=np.float64))
            os.chmod(p, 0o444)

        ack = worker.request({
            "op": "load_common_reconstruct",
            "b": os.path.join("req", "b.npy"),
            "x": os.path.join("req", "x.npy"),
            "spectra": os.path.join("req", "spectra.npy"),
            "properties": os.path.join("req", "properties.npy"),
        })
        if not ack.get("ok"):
            raise RuntimeError(ack.get("error", "load_common_reconstruct failed"))

        # 7) Run all 12 regimes x 3 acquisitions = 36 acquisitions
        cfgs = regime_configs()
        regime_means = []
        regime_details = {}

        shapes_ok = True; shapes_msg = "All 36 acquisitions returned valid finite real float arrays"
        bounds_ok = True; bounds_msg = "All 36 acquisitions satisfied inclusive physical bounds"
        simplex_ok = True; max_simplex_err = 0.0
        anatomy_ok = True; max_anatomy_err = 0.0
        reconstruct_failed = False
        first_acq_cache = None

        y_rel = os.path.join("req", "y.npy")
        out_prefix = os.path.join("resp", "rec")

        for r_idx, cfg in enumerate(cfgs):
            r_name = cfg[0]
            acq_metrics = []
            for a_idx in range(ACQS_PER_REGIME):
                seed = 100000 + r_idx * 100 + a_idx
                y_arr, _x_chk, sigma, truth = generate_acquisition(cfg, ref_spectra, b_vec, seed)
                np.save(os.path.join(ipc_dir, y_rel), y_arr)
                os.chmod(os.path.join(ipc_dir, y_rel), 0o444)

                ack = worker.request({
                    "op": "reconstruct",
                    "y": y_rel,
                    "sigma": sigma,
                    "out_prefix": out_prefix,
                })
                peak_rss = max(peak_rss, worker.peak_rss_bytes)
                if not ack.get("ok"):
                    reconstruct_failed = True
                    shapes_ok = False
                    shapes_msg = f"reconstruct failed at {r_name}[{a_idx}]: {ack.get('error')}"
                    break

                f_p = np.load(os.path.join(ipc_dir, out_prefix + "_f.npy"), allow_pickle=False)
                d_p = np.load(os.path.join(ipc_dir, out_prefix + "_d.npy"), allow_pickle=False)
                w_p = np.load(os.path.join(ipc_dir, out_prefix + "_w.npy"), allow_pickle=False)
                g_p = np.load(os.path.join(ipc_dir, out_prefix + "_gain.npy"), allow_pickle=False)

                if r_idx == 0 and a_idx == 0:
                    first_acq_cache = (y_arr.copy(), sigma, f_p.copy(), d_p.copy(), w_p.copy(), g_p.copy())

                # Shape / dtype / finiteness checks
                for arr_v, exp_s, nm in [
                    (f_p, (V_VOXELS,), "f"),
                    (d_p, (V_VOXELS,), "d"),
                    (w_p, (V_VOXELS, T_PHASES, N_NETWORKS, K_KNOTS), "w"),
                    (g_p, (V_VOXELS, T_PHASES, M_SHOTS), "gain"),
                ]:
                    ok_v, msg_v = validate_real_float_array(arr_v, exp_s, nm)
                    if not ok_v:
                        shapes_ok = False
                        shapes_msg = f"{r_name}[{a_idx}]: {msg_v}"
                        reconstruct_failed = True
                        break
                if reconstruct_failed:
                    break

                # Bounds checks (inclusive)
                if bounds_ok:
                    if float(f_p.min()) < 0.0 or float(f_p.max()) > 0.5:
                        bounds_ok = False
                        bounds_msg = f"{r_name}[{a_idx}]: f out of [0, 0.5] ([{f_p.min():.6g}, {f_p.max():.6g}])"
                    elif float(d_p.min()) < 0.2 or float(d_p.max()) > 3.0:
                        bounds_ok = False
                        bounds_msg = f"{r_name}[{a_idx}]: d out of [0.2, 3.0] ([{d_p.min():.6g}, {d_p.max():.6g}])"
                    elif float(w_p.min()) < 0.0 or float(w_p.max()) > 1.0:
                        bounds_ok = False
                        bounds_msg = f"{r_name}[{a_idx}]: w out of [0, 1] ([{w_p.min():.6g}, {w_p.max():.6g}])"
                    elif float(g_p.min()) < 0.45 or float(g_p.max()) > 1.55:
                        bounds_ok = False
                        bounds_msg = f"{r_name}[{a_idx}]: gain out of [0.45, 1.55] ([{g_p.min():.6g}, {g_p.max():.6g}])"

                # Simplex normalization: |sum_{n,k} w[v,t,n,k] - 1| <= 1e-6
                s_err = float(np.max(np.abs(np.sum(w_p, axis=(2, 3)) - 1.0)))
                max_simplex_err = max(max_simplex_err, s_err)
                if s_err > 1e-6:
                    simplex_ok = False

                # Fixed anatomy across phases: max_t sum_k w - min_t sum_k w <= 1e-6
                net_mass = np.sum(w_p, axis=3)  # (V, T, N)
                a_err = float(np.max(np.max(net_mass, axis=1) - np.min(net_mass, axis=1)))
                max_anatomy_err = max(max_anatomy_err, a_err)
                if a_err > 1e-6:
                    anatomy_ok = False

                acq_metrics.append(compute_acq_metrics(f_p, d_p, w_p, g_p, truth, ref_spectra, props))

            if reconstruct_failed:
                break

            rm = {k: float(np.mean([m[k] for m in acq_metrics])) for k in CEILINGS_POOLED}
            regime_means.append(rm)
            regime_details[r_name] = rm
            r_pass = all(rm[k] <= CEILINGS_PEAK[k] for k in CEILINGS_PEAK)
            state.add_case(
                f"regime_{r_name}",
                f"{r_name}_peak_ceilings",
                r_pass,
                ", ".join(f"{k}={rm[k]:.6g}" for k in ["f", "d", "U", "dC", "R", "gain"]),
                rm,
            )

        # Record admissibility checks
        state.add_case("admissibility_and_runtime_invariants", "output_shapes_dtypes_finiteness", shapes_ok, shapes_msg)
        state.add_case("admissibility_and_runtime_invariants", "parameter_physical_bounds", bounds_ok and not reconstruct_failed, bounds_msg)
        state.add_case(
            "admissibility_and_runtime_invariants",
            "simplex_normalization",
            simplex_ok and not reconstruct_failed,
            f"max |sum(w)-1| = {max_simplex_err:.3e} (tol 1e-6)",
            {"max_simplex_err": max_simplex_err},
        )
        state.add_case(
            "admissibility_and_runtime_invariants",
            "fixed_anatomy_phase_invariance",
            anatomy_ok and not reconstruct_failed,
            f"max (max_t - min_t) sum_k w = {max_anatomy_err:.3e} (tol 1e-6)",
            {"max_anatomy_err": max_anatomy_err},
        )

        # 8) Determinism & memory budget check (re-run acquisition 0 at the end)
        det_ok = False
        det_msg = "Skipped due to prior failure"
        if not reconstruct_failed and first_acq_cache is not None:
            y0, sig0, f0, d0, w0, g0 = first_acq_cache
            np.save(os.path.join(ipc_dir, y_rel), y0)
            os.chmod(os.path.join(ipc_dir, y_rel), 0o444)
            ack = worker.request({
                "op": "reconstruct",
                "y": y_rel,
                "sigma": sig0,
                "out_prefix": out_prefix,
            })
            peak_rss = max(peak_rss, worker.peak_rss_bytes)
            if ack.get("ok"):
                f0b = np.load(os.path.join(ipc_dir, out_prefix + "_f.npy"), allow_pickle=False)
                d0b = np.load(os.path.join(ipc_dir, out_prefix + "_d.npy"), allow_pickle=False)
                w0b = np.load(os.path.join(ipc_dir, out_prefix + "_w.npy"), allow_pickle=False)
                g0b = np.load(os.path.join(ipc_dir, out_prefix + "_gain.npy"), allow_pickle=False)
                max_det_diff = max(
                    float(np.max(np.abs(f0b - f0))),
                    float(np.max(np.abs(d0b - d0))),
                    float(np.max(np.abs(w0b - w0))),
                    float(np.max(np.abs(g0b - g0))),
                )
                rss_ok = peak_rss <= MAX_RSS_BYTES
                det_ok = (max_det_diff <= 1e-6) and rss_ok
                det_msg = (
                    f"determinism max_diff={max_det_diff:.3e} (tol 1e-6), "
                    f"peak_rss={peak_rss / (1024**2):.1f} MiB (limit 3072 MiB)"
                )
            else:
                det_msg = f"Determinism re-run failed: {ack.get('error')}"
        state.add_case("admissibility_and_runtime_invariants", "resource_and_determinism", det_ok, det_msg)

        # 9) Pooled and Peak SLA ceilings (the 12 binding quantitative checks in CONTRACT.md)
        if not reconstruct_failed and len(regime_means) == len(cfgs):
            pooled_vals = {}
            peak_vals = {}
            for k in ["f", "d", "U", "dC", "R", "gain"]:
                vals = [rm[k] for rm in regime_means]
                p_val = float(np.mean(vals))
                k_val = float(np.max(vals))
                pooled_vals[k] = p_val
                peak_vals[k] = k_val
                p_ceil = CEILINGS_POOLED[k]
                k_ceil = CEILINGS_PEAK[k]
                state.add_case(
                    "pooled_and_peak_sla_ceilings",
                    f"pooled_{k}",
                    p_val <= p_ceil,
                    f"{p_val:.6f} <= {p_ceil:.6f} (headroom {(1.0 - p_val / p_ceil) * 100.0:+.1f}%)",
                    {"value": p_val, "ceiling": p_ceil, "headroom_pct": (1.0 - p_val / p_ceil) * 100.0},
                )
                state.add_case(
                    "pooled_and_peak_sla_ceilings",
                    f"peak_{k}",
                    k_val <= k_ceil,
                    f"{k_val:.6f} <= {k_ceil:.6f} (headroom {(1.0 - k_val / k_ceil) * 100.0:+.1f}%)",
                    {"value": k_val, "ceiling": k_ceil, "headroom_pct": (1.0 - k_val / k_ceil) * 100.0},
                )
            state.metrics["pooled"] = pooled_vals
            state.metrics["peak"] = peak_vals
            state.metrics["regimes"] = regime_details
        else:
            for k in ["f", "d", "U", "dC", "R", "gain"]:
                state.add_case("pooled_and_peak_sla_ceilings", f"pooled_{k}", False, "Evaluation incomplete")
                state.add_case("pooled_and_peak_sla_ceilings", f"peak_{k}", False, "Evaluation incomplete")

    except Exception as exc:
        state.add_case("grader_runtime", "unexpected_error", False, f"{type(exc).__name__}: {exc}")
    finally:
        if worker is not None:
            peak_rss = max(peak_rss, worker.peak_rss_bytes)
            worker.close()
        if tests_mode_changed:
            try:
                os.chmod(tests_dir, 0o755)
            except Exception:
                pass
        shutil.rmtree(priv_dir, ignore_errors=True)
        shutil.rmtree(ipc_dir, ignore_errors=True)
        state.write_outputs(time.time() - t_start, peak_rss)


if __name__ == "__main__":
    main()
