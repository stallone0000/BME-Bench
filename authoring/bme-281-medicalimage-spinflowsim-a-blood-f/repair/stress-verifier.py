"""Independent Role B blind verifier for gated microvascular dMRI reconstruction."""
import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import pwd
import select
import struct
import subprocess
import sys
import time
import numpy as np

import workload as wl

EXPECTED_PREFIX_LEN = 13895
EXPECTED_PREFIX_SHA256 = "1dd58621d36075c54e69fdb10a04b602b449e9c7a6fcbaa100889ac263752500"
PREFIX_MARKER = b"    # BEGIN EXTENSION\n"
MAX_MEM_KIB = 3 * 1024 * 1024  # 3 GiB
TOTAL_BUDGET_SEC = 560.0  # Leave safety buffer inside 600s verifier timeout


def _send_msg(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    data = struct.pack(">Q", len(payload)) + payload
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("worker pipe write failed")
        sent += n


def _recv_exact(fd, nbytes, deadline):
    chunks = []
    rem = nbytes
    while rem > 0:
        timeout = max(0.0, deadline - time.monotonic())
        if timeout <= 0.0:
            raise TimeoutError("worker timed out")
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            raise TimeoutError("worker timed out waiting for response")
        part = os.read(fd, rem)
        if not part:
            raise EOFError("worker exited unexpectedly")
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def _recv_msg(fd, deadline):
    hdr = _recv_exact(fd, 8, deadline)
    (nbytes,) = struct.unpack(">Q", hdr)
    payload = _recv_exact(fd, nbytes, deadline)
    return pickle.loads(payload)


def load_prefix_module(syn_path):
    """Load ONLY the verified unmodified prefix of syn.py in the trusted parent process."""
    raw = open(syn_path, "rb").read()
    pos = raw.find(PREFIX_MARKER)
    if pos < 0:
        return None, "missing '# BEGIN EXTENSION' marker"
    end = pos + len(PREFIX_MARKER)
    prefix = raw[:end]
    digest = hashlib.sha256(prefix).hexdigest()
    if end != EXPECTED_PREFIX_LEN or digest != EXPECTED_PREFIX_SHA256:
        return None, f"prefix mismatch (len={end} vs {EXPECTED_PREFIX_LEN}, sha256={digest})"
    # Execute ONLY the verified prefix bytes into a fresh isolated module
    spec = importlib.util.spec_from_loader("trusted_syn_prefix", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(prefix.decode("utf-8"), "<trusted_syn_prefix>", "exec"), mod.__dict__)
    return mod, "ok"


def validate_real_float_array(arr, expected_shape, name):
    if not isinstance(arr, np.ndarray):
        return False, f"{name} must be numpy.ndarray, got {type(arr).__name__}"
    if arr.shape != expected_shape:
        return False, f"{name} shape {arr.shape} != expected {expected_shape}"
    if not np.issubdtype(arr.dtype, np.floating):
        return False, f"{name} dtype {arr.dtype} is not real floating"
    if not np.all(np.isfinite(arr)):
        return False, f"{name} contains non-finite values"
    return True, "ok"


def evaluate_acquisition_output(out, truth, spectra, props):
    if not isinstance(out, (tuple, list)) or len(out) != 4:
        return False, f"expected 4-tuple (f, d, w, gain), got {type(out).__name__}", None

    f, d, w, gain = out
    checks = [
        validate_real_float_array(f, (wl.V_VOXELS,), "f"),
        validate_real_float_array(d, (wl.V_VOXELS,), "d"),
        validate_real_float_array(w, (wl.V_VOXELS, wl.T_PHASES, wl.N_NETS, wl.K_KNOTS), "w"),
        validate_real_float_array(gain, (wl.V_VOXELS, wl.T_PHASES, wl.M_SHOTS), "gain"),
    ]
    for ok, msg in checks:
        if not ok:
            return False, msg, None

    f = np.asarray(f, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    gain = np.asarray(gain, dtype=np.float64)

    if f.min() < 0.0 or f.max() > 0.5:
        return False, f"f out of [0, 0.5]: [{f.min():.6g}, {f.max():.6g}]", None
    if d.min() < 0.2 or d.max() > 3.0:
        return False, f"d out of [0.2, 3.0]: [{d.min():.6g}, {d.max():.6g}]", None
    if w.min() < 0.0 or w.max() > 1.0:
        return False, f"w out of [0, 1]: [{w.min():.6g}, {w.max():.6g}]", None
    if gain.min() < 0.45 or gain.max() > 1.55:
        return False, f"gain out of [0.45, 1.55]: [{gain.min():.6g}, {gain.max():.6g}]", None

    # Unit simplex at every (v, t)
    sum_nk = w.sum(axis=(2, 3))
    max_simplex_err = float(np.max(np.abs(sum_nk - 1.0)))
    if max_simplex_err > 1e-6:
        return False, f"w simplex violation: max |sum(w)-1| = {max_simplex_err:.3e} > 1e-6", None

    # Phase-invariant network marginal mass at every (v, n)
    net_mass = w.sum(axis=3)  # (V, T, N)
    max_drift = float(np.max(net_mass.max(axis=1) - net_mass.min(axis=1)))
    if max_drift > 1e-6:
        return False, f"network marginal phase drift {max_drift:.3e} > 1e-6", None

    # Exact unrounded continuous metrics (without renormalizing w)
    u_bank = props[:, :, 1]
    c_bank = props[:, :, 3]
    r_bank = spectra[:, :, wl.A_OBS :]

    u_pred = np.einsum("vtnk,nk->vt", w, u_bank)
    u_true = np.einsum("vtnk,nk->vt", truth["w_true"], u_bank)
    c_pred = np.einsum("vtnk,nk->vt", w, c_bank)
    c_true = np.einsum("vtnk,nk->vt", truth["w_true"], c_bank)
    dc_pred = np.roll(c_pred, -1, axis=1) - c_pred
    dc_true = np.roll(c_true, -1, axis=1) - c_true
    r_pred = np.einsum("vtnk,nka->vta", w, r_bank)
    r_true = np.einsum("vtnk,nka->vta", truth["w_true"], r_bank)

    metrics = {
        "f": float(np.mean(np.abs(f - truth["f_true"]))),
        "d": float(np.mean(np.abs(d - truth["d_true"]))),
        "U": float(np.mean(np.abs(u_pred - u_true))),
        "dC": float(np.mean(np.abs(dc_pred - dc_true))),
        "R": float(np.mean(np.abs(r_pred - r_true))),
        "gain": float(np.mean(np.abs(gain - truth["gain_true"]))),
    }
    return True, "ok", metrics


def write_results(out_dir, cases, summary_extra=None):
    os.makedirs(out_dir, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        entry = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
        entry["total"] += 1
        if c["passed"]:
            entry["pass"] += 1
        else:
            entry["fail"] += 1
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    doc = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if summary_extra:
        doc["summary"] = summary_extra
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    deadline = t_start + TOTAL_BUDGET_SEC
    cases = []
    extra = {}

    def add_case(cid, family, passed, detail="", metrics=None):
        item = {"id": cid, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            item["metrics"] = metrics
        cases.append(item)

    syn_path = "/workspace/syn.py"
    if not os.path.isfile(syn_path):
        add_case("syn_exists", "F00_prefix_and_contract_integrity", False, "/workspace/syn.py missing")
        write_results(args.out_dir, cases, extra)
        return 0

    trusted_mod, prefix_msg = load_prefix_module(syn_path)
    add_case(
        "prefix_sha256_integrity",
        "F00_prefix_and_contract_integrity",
        trusted_mod is not None,
        prefix_msg,
    )
    if trusted_mod is None:
        write_results(args.out_dir, cases, extra)
        return 0

    # Check workspace syn.py is world-readable for unprivileged worker
    st = os.stat(syn_path)
    readable_ok = bool(st.st_mode & 0o004)
    add_case(
        "workspace_unprivileged_readable",
        "F00_prefix_and_contract_integrity",
        readable_ok,
        f"mode={oct(st.st_mode & 0o777)}",
    )
    if not readable_ok:
        write_results(args.out_dir, cases, extra)
        return 0

    # Spawn unprivileged candidate worker (single import of syn.pipenet)
    pw = pwd.getpwnam("nobody")
    c_read, p_write = os.pipe()
    p_read, c_write = os.pipe()
    proc = None
    peak_mem_kib = 0

    try:
        proc = subprocess.Popen(
            [sys.executable, args.worker, str(c_read), str(c_write)],
            cwd="/workspace",
            pass_fds=(c_read, c_write),
            user=pw.pw_uid,
            group=pw.pw_gid,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": "/tmp",
            },
        )
        os.close(c_read)
        os.close(c_write)
        c_read = c_write = -1

        init_resp = _recv_msg(p_read, deadline)
        peak_mem_kib = max(peak_mem_kib, int(init_resp.get("vm_hwm_kib", 0)))
        add_case(
            "worker_import_syn",
            "F00_prefix_and_contract_integrity",
            bool(init_resp.get("ok")),
            init_resp.get("error", "imported syn.pipenet once as nobody"),
        )
        if not init_resp.get("ok"):
            write_results(args.out_dir, cases, extra)
            return 0

        # Build independent hidden capillary network bank & gradient bank using verified prefix
        t_bank = time.monotonic()
        net_specs = wl.make_network_specs(trusted_mod.pipenet, seed=20260711)
        gradients, b_obs = wl.make_gradient_bank(trusted_mod.getGradPGSE, seed=20260722)
        edge_grads = wl.make_edge_case_gradients()

        spectra_cand = np.empty((wl.N_NETS, wl.K_KNOTS, wl.A_TOTAL), dtype=np.float64)
        spectra_ref = np.empty((wl.N_NETS, wl.K_KNOTS, wl.A_TOTAL), dtype=np.float64)
        props = np.empty((wl.N_NETS, wl.K_KNOTS, 4), dtype=np.float64)

        max_encode_err = 0.0
        max_traj_ref_diff = 0.0
        encode_ok = True
        encode_err_detail = "ok"
        sample_walk = None

        for n, (pts, radii, nin, nout, q_knots) in enumerate(net_specs):
            for k, q in enumerate(q_knots):
                net = trusted_mod.pipenet(pts, radii, float(q), nin, nout)
                walk, h_vis = net.GetTrajUniformSeed(
                    wl.L_SAMPLES, wl.S_SPINS, wl.DT_SEC, 3801750 + n * 100 + k
                )
                if sample_walk is None:
                    sample_walk = walk.copy()
                vm, vs = net.calcMicroPar()
                props[n, k] = [float(q), float(vm), float(vs), float(h_vis)]
                ref = wl.ref_encode_vectorized(walk, gradients, wl.DT_SEC)
                spectra_ref[n, k] = ref

                # Cross-check vectorized ref against unmodified syn.Traj2Signal on stratified sample
                g_chk = (n * wl.K_KNOTS + k) % wl.A_TOTAL
                mag_ts, _, _ = trusted_mod.Traj2Signal(
                    walk,
                    gradients[g_chk, 0],
                    gradients[g_chk, 1],
                    gradients[g_chk, 2],
                    wl.DT_SEC,
                )
                max_traj_ref_diff = max(max_traj_ref_diff, abs(float(mag_ts) - float(ref[g_chk])))

                _send_msg(p_write, {"cmd": "encode", "walk": walk, "gradients": gradients, "dt": wl.DT_SEC})
                resp = _recv_msg(p_read, deadline)
                peak_mem_kib = max(peak_mem_kib, int(resp.get("vm_hwm_kib", 0)))
                if not resp.get("ok"):
                    encode_ok = False
                    encode_err_detail = f"encode failed at (n={n}, k={k}): {resp.get('error')}"
                    break
                arr_ok, arr_msg = validate_real_float_array(resp["result"], (wl.A_TOTAL,), "encode_out")
                if not arr_ok:
                    encode_ok = False
                    encode_err_detail = f"encode output invalid at (n={n}, k={k}): {arr_msg}"
                    break
                cand = np.asarray(resp["result"], dtype=np.float64)
                err = float(np.max(np.abs(cand - ref)))
                max_encode_err = max(max_encode_err, err)
                spectra_cand[n, k] = cand
            if not encode_ok:
                break

        extra["bank_and_encode_sec"] = round(time.monotonic() - t_bank, 3)
        extra["max_traj2signal_ref_diff"] = max_traj_ref_diff
        extra["max_encode_abs_err"] = max_encode_err

        add_case(
            "encode_full_bank_180x84",
            "F01_encode_bank_and_invariants",
            encode_ok and (max_encode_err <= 1e-7),
            encode_err_detail if not encode_ok else f"max_abs_err={max_encode_err:.3e} <= 1e-7",
        )

        # Edge-case encode invariants (zero grad, start endpoint j=0, end endpoint j=L-1, bipolar+gaps)
        edge_ok = False
        edge_detail = "skipped due to bank encode failure"
        if encode_ok:
            # Add large continuous offset to test no box-wrapping assumption
            shifted_walk = sample_walk + np.array([[[12.5]], [[-8.3]], [[4.7]]])
            ref_edge = np.array(
                [
                    trusted_mod.Traj2Signal(
                        shifted_walk,
                        edge_grads[i, 0],
                        edge_grads[i, 1],
                        edge_grads[i, 2],
                        wl.DT_SEC,
                    )[0]
                    for i in range(edge_grads.shape[0])
                ],
                dtype=np.float64,
            )
            _send_msg(
                p_write,
                {"cmd": "encode", "walk": shifted_walk, "gradients": edge_grads, "dt": wl.DT_SEC},
            )
            resp = _recv_msg(p_read, deadline)
            peak_mem_kib = max(peak_mem_kib, int(resp.get("vm_hwm_kib", 0)))
            if not resp.get("ok"):
                edge_detail = f"edge encode error: {resp.get('error')}"
            else:
                arr_ok, arr_msg = validate_real_float_array(resp["result"], (4,), "edge_encode_out")
                if not arr_ok:
                    edge_detail = arr_msg
                else:
                    cand_edge = np.asarray(resp["result"], dtype=np.float64)
                    e_err = float(np.max(np.abs(cand_edge - ref_edge)))
                    edge_ok = e_err <= 1e-7
                    edge_detail = f"edge max_abs_err={e_err:.3e} (zero_grad={cand_edge[0]:.8f})"

        add_case("encode_edge_cases_endpoints_bipolar", "F01_encode_bank_and_invariants", edge_ok, edge_detail)

        if not (encode_ok and max_encode_err <= 1e-7 and edge_ok):
            write_results(args.out_dir, cases, extra)
            return 0

        # Send verified candidate-encoded calibration bank once to worker
        _send_msg(p_write, {"cmd": "set_bank", "spectra": spectra_cand, "properties": props})
        bank_resp = _recv_msg(p_read, deadline)
        peak_mem_kib = max(peak_mem_kib, int(bank_resp.get("vm_hwm_kib", 0)))
        if not bank_resp.get("ok"):
            add_case("set_bank", "F00_prefix_and_contract_integrity", False, bank_resp.get("error", "failed"))
            write_results(args.out_dir, cases, extra)
            return 0

        # Schedule 12 regimes x 3 acquisitions = 36 acquisitions in deterministic shuffled order
        schedule = [(r_idx, rep) for r_idx in range(len(wl.REGIME_SPECS)) for rep in range(3)]
        sched_rng = np.random.default_rng(3801748)
        sched_rng.shuffle(schedule)

        regime_metrics = {r_idx: [] for r_idx in range(len(wl.REGIME_SPECS))}
        regime_admissible = {r_idx: True for r_idx in range(len(wl.REGIME_SPECS))}
        t_recon_start = time.monotonic()

        for call_idx, (r_idx, rep) in enumerate(schedule):
            r_name, cfg = wl.REGIME_SPECS[r_idx]
            fam_name = f"F{r_idx + 2:02d}_{r_name}"
            cid = f"{r_name}_rep{rep}"
            acq_seed = 3801746 + r_idx * 1000 + rep * 37
            acq = wl.generate_acquisition(spectra_ref, props, b_obs, cfg, seed=acq_seed)

            _send_msg(
                p_write,
                {
                    "cmd": "reconstruct",
                    "y": acq["y"],
                    "b": acq["b"],
                    "x": acq["x"],
                    "sigma": acq["sigma"],
                },
            )
            resp = _recv_msg(p_read, deadline)
            peak_mem_kib = max(peak_mem_kib, int(resp.get("vm_hwm_kib", 0)))
            if not resp.get("ok"):
                regime_admissible[r_idx] = False
                add_case(cid, fam_name, False, f"reconstruct raised: {resp.get('error')}")
                continue

            ok, detail, metrics = evaluate_acquisition_output(resp["result"], acq, spectra_ref, props)
            if not ok:
                regime_admissible[r_idx] = False
                add_case(cid, fam_name, False, detail)
                continue

            regime_metrics[r_idx].append(metrics)
            add_case(cid, fam_name, True, "admissible", metrics=metrics)

        extra["reconstruct_36_sec"] = round(time.monotonic() - t_recon_start, 3)

        # Shutdown worker cleanly and record final peak memory
        _send_msg(p_write, {"cmd": "quit"})
        q_resp = _recv_msg(p_read, deadline)
        peak_mem_kib = max(peak_mem_kib, int(q_resp.get("vm_hwm_kib", 0)))

        # Compute per-regime means, pooled means, and peak maxima
        all_admissible = all(
            regime_admissible[r_idx] and len(regime_metrics[r_idx]) == 3
            for r_idx in range(len(wl.REGIME_SPECS))
        )
        metric_keys = ["f", "d", "U", "dC", "R", "gain"]
        per_regime_avg = {}
        if all_admissible:
            for r_idx, (r_name, _) in enumerate(wl.REGIME_SPECS):
                ms = regime_metrics[r_idx]
                per_regime_avg[r_name] = {
                    k: float(np.mean([m[k] for m in ms])) for k in metric_keys
                }
            pooled = {
                k: float(np.mean([per_regime_avg[r_name][k] for r_name, _ in wl.REGIME_SPECS]))
                for k in metric_keys
            }
            peak = {
                k: float(np.max([per_regime_avg[r_name][k] for r_name, _ in wl.REGIME_SPECS]))
                for k in metric_keys
            }
            extra["per_regime"] = per_regime_avg
            extra["pooled"] = pooled
            extra["peak"] = peak
            for k in metric_keys:
                c_pool = wl.POOLED_CEILINGS[k]
                c_peak = wl.PEAK_CEILINGS[k]
                add_case(
                    f"sla_pooled_{k}",
                    "F14_global_sla_ceilings_and_resources",
                    pooled[k] <= c_pool,
                    f"{pooled[k]:.6f} <= {c_pool:.6f} (headroom={(1.0 - pooled[k]/c_pool)*100:+.2f}%)",
                )
                add_case(
                    f"sla_peak_{k}",
                    "F14_global_sla_ceilings_and_resources",
                    peak[k] <= c_peak,
                    f"{peak[k]:.6f} <= {c_peak:.6f} (headroom={(1.0 - peak[k]/c_peak)*100:+.2f}%)",
                )
        else:
            for k in metric_keys:
                add_case(f"sla_pooled_{k}", "F14_global_sla_ceilings_and_resources", False, "incomplete/inadmissible acquisitions")
                add_case(f"sla_peak_{k}", "F14_global_sla_ceilings_and_resources", False, "incomplete/inadmissible acquisitions")

        mem_gib = peak_mem_kib / (1024.0 * 1024.0)
        extra["peak_mem_kib"] = peak_mem_kib
        extra["peak_mem_gib"] = round(mem_gib, 4)
        extra["total_verify_sec"] = round(time.monotonic() - t_start, 3)
        add_case(
            "memory_budget_under_3gib",
            "F14_global_sla_ceilings_and_resources",
            0 <= peak_mem_kib < MAX_MEM_KIB,
            f"VmHWM={mem_gib:.3f} GiB < 3.000 GiB",
        )

    except Exception as exc:
        add_case("verifier_runtime_exception", "F14_global_sla_ceilings_and_resources", False, f"{type(exc).__name__}: {exc}")
    finally:
        for fd in (c_read, c_write, p_read, p_write):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if proc is not None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)

    write_results(args.out_dir, cases, extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
