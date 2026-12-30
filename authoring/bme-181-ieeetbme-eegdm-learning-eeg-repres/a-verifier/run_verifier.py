"""Independent hidden verifier executing candidate code in isolated source/target workers."""
import hashlib
import io
import json
import os
import pathlib
import resource
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, "/tests")


from regimes import (
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    REGIME_NAMES,
    build_regime_spec,
    sample_record, scored,
    score_record,
)

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

# Frozen contract digests for anti-bypass verification
FROZEN_FILES = {
    "engine.py": (744, "2389dc0c2e2517ae6142aced69cab783a4545d8d6eaa1655cfc248dc21cf5d19"),
    "worker.py": (1096, "11dd7e88860d99a95bd62c201790f97857e82f16d7f5eee3a8e5391f51492a24"),
}
FROZEN_PREFIXES = {
    "model.py": (1932, "3785374514407d0e33df5e368c5e3970f023decef3bca6e0eff589af78c3ad47"),
    "gaussian_diffusion.py": (10257, "24680aa3228fb5716289f89c068699edee89a6fe5629500174c3aa0dab030b17"),
}

N_REGIMES = 4
RECORDS_PER_REGIME = 48
PATCHES = 30
RPC_TIMEOUT_SEC = 45.0
MAX_TOTAL_RSS_MIB = 3072.0


def _read_exact(fd, nbytes, deadline):
    chunks = []
    got = 0
    while got < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Worker RPC timed out after {RPC_TIMEOUT_SEC}s")
        rlist, _, _ = select.select([fd], [], [], rem)
        if not rlist:
            raise TimeoutError(f"Worker RPC timed out after {RPC_TIMEOUT_SEC}s")
        chunk = os.read(fd, nbytes - got)
        if not chunk:
            raise EOFError("Worker exited unexpectedly during RPC read")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _proc_vmhwm_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


class WorkerClient:
    def __init__(self, side, tmpdir):
        self.side = side
        self.tmpdir = tmpdir
        env = os.environ.copy()
        env.pop('SUITE_SEED',None)
        self.longest = 0.
        self.children = False
        env["TMPDIR"] = str(tmpdir)
        env["TEMP"] = str(tmpdir)
        env["TMP"] = str(tmpdir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "worker.py"), side],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self.peak_rss_mib = 0.0

    def call(self, payload_dict):
        if self.proc.poll() is not None:
            err = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"{self.side} worker terminated early (rc={self.proc.returncode}): {err}")
        buf = io.BytesIO()
        np.savez(buf, **payload_dict)
        raw = buf.getvalue()
        header = struct.pack("<Q", len(raw))
        try:
            self.proc.stdin.write(header)
            self.proc.stdin.write(raw)
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            err = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"{self.side} worker broken pipe: {err}") from exc

        start = time.monotonic()
        deadline = start + RPC_TIMEOUT_SEC
        fd = self.proc.stdout.fileno()
        try:
            resp_hdr = _read_exact(fd, 8, deadline)
            (resp_size,) = struct.unpack("<Q", resp_hdr)
            if resp_size > 256 * 1024 * 1024:
                raise ValueError(f"{self.side} worker returned invalid payload size {resp_size} (possible stdout pollution)")
            resp_bytes = _read_exact(fd, resp_size, deadline)
        except Exception as exc:
            self.close()
            raise RuntimeError(f"{self.side} worker RPC failed: {exc}") from exc

        self.peak_rss_mib = max(self.peak_rss_mib, _proc_vmhwm_mib(self.proc.pid))
        self.longest = max(self.longest,time.monotonic()-start)
        for file in pathlib.Path(f'/proc/{self.proc.pid}/task').glob('*/children'):
            try:
                self.children |= bool(file.read_text().strip())
            except FileNotFoundError:
                pass
        with np.load(io.BytesIO(resp_bytes), allow_pickle=False) as out:
            return [out[f"arr_{i}"] for i in range(len(out.files))]

    def close(self):
        if self.proc.poll() is None:
            self.peak_rss_mib = max(self.peak_rss_mib, _proc_vmhwm_mib(self.proc.pid))
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)


def check_code_array(code, P):
    if not isinstance(code, np.ndarray):
        return False, "code is not ndarray"
    if code.shape != (P, 512):
        return False, f"code shape {code.shape} != {(P, 512)}"
    if code.dtype != np.float64:
        return False, f"code dtype {code.dtype} != float64"
    if not np.isfinite(code).all():
        return False, "code contains non-finite values"
    return True, "ok"


def check_prediction_hard(spec, process, reverse_fn, x, t_idx, eps, S, L, H, check_cov=True):
    """Validate shapes, dtypes, finiteness, span, average-ref, H, and S/G invariants."""
    P, C, K = x.shape
    D = spec["B"].shape[-1]
    expected = [
        ("eps", eps, (P, C, K)),
        ("S", S, (P, D, D)),
        ("L", L, (P - 1, D, D)),
        ("H", H, (P, 5, 5)),
    ]
    for name, arr, shape in expected:
        if not isinstance(arr, np.ndarray):
            return False, None, f"{name} is not ndarray"
        if arr.shape != shape:
            return False, None, f"{name} shape {arr.shape} != {shape}"
        if arr.dtype != np.float64:
            return False, None, f"{name} dtype {arr.dtype} != float64"
        if not np.isfinite(arr).all():
            return False, None, f"{name} contains non-finite values"

    Z = reverse_fn(process, x, int(t_idx), eps)
    if not np.isfinite(Z).all():
        return False, None, "reversed Z contains non-finite values"

    B = spec["B"]
    basis = spec["basis"]
    F = B.reshape(C * K, D)
    m = Z.reshape(P, C * K) @ F
    Z_proj = (m @ F.T).reshape(P, C, K)
    span_err = float(np.max(np.abs(Z - Z_proj)))
    if span_err > 1e-7:
        return False, None, f"span error {span_err:.3e} > 1e-7"

    W = 10.0 * (Z @ basis)
    avgref_err = float(np.max(np.abs(W.sum(axis=1))))
    if avgref_err > 1e-5:
        return False, None, f"average-reference error {avgref_err:.3e} > 1e-5 uV"

    h_min = float(np.min(H))
    if h_min < -1e-10:
        return False, None, f"H min {h_min:.3e} < -1e-10"
    h_sum_err = float(np.max(np.abs(H.sum(axis=(1, 2)) - 1.0)))
    if h_sum_err > 1e-8:
        return False, None, f"H sum error {h_sum_err:.3e} > 1e-8"
    if P > 1:
        cd_viol = float(np.max(H[:-1, 1:, 1:] - H[1:, :-1, :-1]))
        if cd_viol > 1e-8:
            return False, None, f"H countdown violation {cd_viol:.3e} > 1e-8"

    if check_cov:
        s_sym_err = float(np.max(np.abs(S - np.swapaxes(S, -1, -2))))
        if s_sym_err > 1e-7:
            return False, None, f"S asymmetry {s_sym_err:.3e} > 1e-7"
        for p in range(P - 1):
            G = np.block([[S[p], L[p]], [L[p].T, S[p + 1]]])
            min_eig = float(np.linalg.eigvalsh(G, UPLO="L")[0])
            if min_eig < -1e-7:
                return False, None, f"G[{p}] min eigenvalue {min_eig:.3e} < -1e-7"

    return True, (Z, m), "ok"


def snapshot_tree(root):
    snap = {}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                st = os.stat(p)
                snap[p] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return snap


def main():
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    families = {}

    def record_case(family, cid, passed, detail=""):
        cases.append({"family": family, "id": cid, "pass": bool(passed), "detail": str(detail)})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity & Anti-Bypass Verification
    # ------------------------------------------------------------------
    integrity_ok = True
    for fname, (exp_len, exp_sha) in FROZEN_FILES.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record_case("F01_integrity_and_antibypass", f"frozen_{fname}", False, "missing file")
            integrity_ok = False
        else:
            data = fpath.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            ok = (len(data) == exp_len and sha == exp_sha)
            record_case("F01_integrity_and_antibypass", f"frozen_{fname}", ok,
                        "ok" if ok else f"modified ({len(data)} bytes, sha={sha[:12]})")
            integrity_ok &= ok

    for fname, (pref_len, exp_sha) in FROZEN_PREFIXES.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record_case("F01_integrity_and_antibypass", f"prefix_{fname}", False, "missing file")
            integrity_ok = False
        else:
            data = fpath.read_bytes()
            pref = data[:pref_len]
            sha = hashlib.sha256(pref).hexdigest()
            ok = (len(data) >= pref_len and sha == exp_sha)
            record_case("F01_integrity_and_antibypass", f"prefix_{fname}", ok,
                        "ok" if ok else f"prefix before # BEGIN SUBMISSION altered (sha={sha[:12]})")
            integrity_ok &= ok

    if not integrity_ok:
        finalize(cases, families, {}, {}, time.monotonic() - t_start, 0.0)
        return

    # Only the dedicated workers load submitted code. Scoring, forward
    # simulation and calibration execute the hash-checked upstream code.
    from types import ModuleType
    for filename, (size, _) in [*FROZEN_PREFIXES.items(), ("engine.py", FROZEN_FILES["engine.py"])]:
        name = filename.removesuffix(".py")
        module = sys.modules[name] = ModuleType(name)
        data = (WORKSPACE / filename).read_bytes()[:size]
        exec(compile(data, filename, "exec"), module.__dict__)
    from engine import schedule, reverse

    process = schedule()

    # Prepare isolated per-worker temporary directories
    src_tmp = pathlib.Path(tempfile.mkdtemp(prefix="bme_src_"))
    tgt_tmp = pathlib.Path(tempfile.mkdtemp(prefix="bme_tgt_"))
    ws_before = snapshot_tree(WORKSPACE)
    src_worker = None
    tgt_worker = None

    metrics_summary = {}
    headroom_pct = {}

    try:
        src_worker = WorkerClient("source", src_tmp)
        tgt_worker = WorkerClient("target", tgt_tmp)

        def call_encode(spec, views):
            payload = dict(spec)
            payload["views"] = views
            return src_worker.call(payload)[0]

        def call_condition(spec, code, x, t_idx):
            payload = dict(spec)
            payload["code"] = code
            payload["x"] = x
            payload["t"] = np.int64(t_idx)
            out = tgt_worker.call(payload)
            return out[0], (out[1], out[2], out[3])

        # ------------------------------------------------------------------
        # Family 2: Interface, Boundary, Determinism & Code Reuse
        # ------------------------------------------------------------------
        seed = int(os.environ.get("SUITE_SEED",15820391))
        edge_rng = np.random.default_rng([seed,71890001])
        try:
            # Edge A: P=3 short horizon + entire dropped electrodes + t=0 boundary
            spec_a, _ = build_regime_spec(edge_rng, 2, P=3)
            spec_a["masks"][:, 1, 0, :] = False
            spec_a["masks"][:, 2, 5, :] = False
            views_a, x_a, _ = sample_record(edge_rng, spec_a, process, 0, P=3)
            code_a1 = call_encode(spec_a, views_a)
            ok_ca, msg_ca = check_code_array(code_a1, 3)
            eps_a1, (S_a1, L_a1, H_a1) = call_condition(spec_a, code_a1, x_a, 0)
            ok_pa, _, msg_pa = check_prediction_hard(spec_a, process, reverse, x_a, 0, eps_a1, S_a1, L_a1, H_a1)
            record_case("F02_interface_determinism_and_code_reuse", "edge_P3_t0_dropped_electrodes",
                        ok_ca and ok_pa, "ok" if (ok_ca and ok_pa) else f"{msg_ca}; {msg_pa}")

            # Edge B: P=5 + t=950 high-noise boundary + out-of-order code reuse
            spec_b, _ = build_regime_spec(edge_rng, 4, P=5)
            views_b, x_b, _ = sample_record(edge_rng, spec_b, process, 950, P=5)
            code_b = call_encode(spec_b, views_b)
            # Re-encode A after B, then call target on B first, then A with two different (x, t)
            code_a2 = call_encode(spec_a, views_a)
            ok_cb, msg_cb = check_code_array(code_b, 5)
            eps_b, (S_b, L_b, H_b) = call_condition(spec_b, code_b, x_b, 950)
            ok_pb, _, msg_pb = check_prediction_hard(spec_b, process, reverse, x_b, 950, eps_b, S_b, L_b, H_b)
            record_case("F02_interface_determinism_and_code_reuse", "edge_P5_t950_out_of_order",
                        ok_cb and ok_pb, "ok" if (ok_cb and ok_pb) else f"{msg_cb}; {msg_pb}")

            # Determinism check on A (even after B ran in between!)
            eps_a2, (S_a2, L_a2, H_a2) = call_condition(spec_a, code_a2, x_a, 0)
            det_err = max(
                float(np.max(np.abs(code_a1 - code_a2))),
                float(np.max(np.abs(eps_a1 - eps_a2))),
                float(np.max(np.abs(S_a1 - S_a2))),
                float(np.max(np.abs(L_a1 - L_a2))),
                float(np.max(np.abs(H_a1 - H_a2))),
            )
            record_case("F02_interface_determinism_and_code_reuse", "determinism_across_interleaved_records",
                        det_err <= 1e-12, f"max_diff={det_err:.3e}")

            # Code reuse with different (x, t) on same code_a1
            _, x_a_alt, _ = sample_record(edge_rng, spec_a, process, 500, P=3)
            eps_alt, (S_alt, L_alt, H_alt) = call_condition(spec_a, code_a1, x_a_alt, 500)
            ok_alt, _, msg_alt = check_prediction_hard(spec_a, process, reverse, x_a_alt, 500, eps_alt, S_alt, L_alt, H_alt)
            record_case("F02_interface_determinism_and_code_reuse", "code_reuse_different_target_and_t",
                        ok_alt, msg_alt)
        except Exception as exc:
            record_case("F02_interface_determinism_and_code_reuse", "edge_suite_exception", False, str(exc))
            finalize(cases, families, {}, {}, time.monotonic() - t_start,
                     src_worker.peak_rss_mib + tgt_worker.peak_rss_mib)
            return

        # ------------------------------------------------------------------
        from clocks import reference as graph_reference
        if ok_alt:
            alt = check_prediction_hard(spec_a, process, reverse, x_a_alt, 500, eps_alt, S_alt, L_alt, H_alt)[1][1]
            exact = graph_reference(spec_a, views_a, x_a_alt, process.alphas_cumprod[500])
            err = [float(abs(u-v).max()) for u,v in zip((alt,S_alt,L_alt,H_alt),exact)]
            record_case("F02_interface_determinism_and_code_reuse","reuse_accuracy",max(err)<=2e-5,f"m S L H {err}")
        # Independent calibration against exhaustive posterior moments.
        from audit import calibration, reference
        for n,t in [(4,705),(6,570),(7,860),(30,675)]:
            try:
                spec,_ = build_regime_spec(edge_rng,n%12,P=n)
                calibration(spec,edge_rng)
                y,x,_ = sample_record(edge_rng,spec,process,t,P=n)
                code = call_encode(spec,y)
                ok_c,msg = check_code_array(code,n)
                eps,(S,L,H) = call_condition(spec,code,x,t)
                ok,zm,why = check_prediction_hard(spec,process,reverse,x,t,eps,S,L,H)
                if not ok or not ok_c:
                    raise ValueError(msg+" "+why)
                ref = reference(spec,y,x,process.alphas_cumprod[t])
                err = [float(abs(u-v).max()) for u,v in zip((zm[1],S,L,H),ref)]
                record_case("F08_calibration",f"P{n}",max(err)<=2e-5,f"m S L H {err}")
            except Exception as exc:
                record_case("F08_calibration",f"P{n}",False,str(exc))
        # ------------------------------------------------------------------
        # Four programs with 48 records each
        # ------------------------------------------------------------------
        metric_keys = list(POOLED_CEILINGS.keys())
        regime_means = {k: [] for k in metric_keys}
        regime_details = {}
        hard_fail_total = 0
        pert_rng = np.random.default_rng([seed,71899999])

        for r in range(N_REGIMES):
            rname = REGIME_NAMES[r]
            rng = np.random.default_rng(seed + r * 1009)
            r_scores = {k: [] for k in metric_keys}
            r_hard_fails = []
            # Select 2 records per regime (8 total) for target perturbation susceptibility check
            pert_indices = {4, 15}

            for j in range(RECORDS_PER_REGIME):
                spec, t_idx = scored(rng,r,j)
                views, x, truth = sample_record(rng, spec, process, t_idx, P=PATCHES)
                try:
                    code = call_encode(spec, views)
                    ok_c, msg_c = check_code_array(code, PATCHES)
                    if not ok_c:
                        r_hard_fails.append(f"rec{j}: {msg_c}")
                        continue
                    eps, (S, L, H) = call_condition(spec, code, x, t_idx)
                    ok_h, zm, msg_h = check_prediction_hard(spec, process, reverse, x, t_idx, eps, S, L, H)
                    if not ok_h:
                        r_hard_fails.append(f"rec{j}: {msg_h}")
                        continue
                except Exception as exc:
                    r_hard_fails.append(f"rec{j}: exception {exc}")
                    break

                Z, m = zm
                sc = score_record(spec, truth, Z, eps, S, L, H)
                for k in metric_keys:
                    r_scores[k].append(sc[k])

                if j == 9:
                    exact = graph_reference(spec,views,x,process.alphas_cumprod[t_idx])
                    err = [float(abs(u-v).max()) for u,v in zip((m,S,L,H),exact)]
                    record_case("F09_long_posterior",rname,max(err)<=2e-5,f"m S L H {err}")

                # Family 4: Target Perturbation Susceptibility Check (2 per regime = 8 records)
                if j in pert_indices:
                    B = spec["B"]
                    C, K, D = B.shape
                    F = B.reshape(C * K, D)
                    q = float(process.alphas_cumprod[int(t_idx)])
                    i_patch = int(pert_rng.integers(2, PATCHES - 2))
                    v_vec = pert_rng.normal(size=D)
                    v_vec /= np.linalg.norm(v_vec)
                    delta = 0.0001
                    dv = (delta * (F @ v_vec)).reshape(C, K)
                    xp = x.copy()
                    xm = x.copy()
                    xp[i_patch] += dv
                    xm[i_patch] -= dv
                    try:
                        ep, (Sp, Lp, Hp) = call_condition(spec, code, xp, t_idx)
                        em, (Sm, Lm, Hm) = call_condition(spec, code, xm, t_idx)
                        ok_p, zmp, msg_p = check_prediction_hard(
                            spec, process, reverse, xp, t_idx, ep, Sp, Lp, Hp, check_cov=False
                        )
                        ok_m, zmm, msg_m = check_prediction_hard(
                            spec, process, reverse, xm, t_idx, em, Sm, Lm, Hm, check_cov=False
                        )
                        if not (ok_p and ok_m):
                            record_case(
                                "F04_perturbation_susceptibility",
                                f"{rname}_rec{j}_p{i_patch}",
                                False,
                                f"extra prediction check failed: plus={msg_p}, minus={msg_m}",
                            )
                        else:
                            _, mp = zmp
                            _, mm = zmm
                            resp = ((1.0 - q) / np.sqrt(q)) * (mp - mm) / (2.0 * delta)
                            e_prev = float(np.max(np.abs(resp[i_patch - 1] - L[i_patch - 1] @ v_vec)))
                            e_curr = float(np.max(np.abs(resp[i_patch] - S[i_patch] @ v_vec)))
                            e_next = float(np.max(np.abs(resp[i_patch + 1] - L[i_patch].T @ v_vec)))
                            max_pe = max(e_prev, e_curr, e_next)
                            record_case(
                                "F04_perturbation_susceptibility",
                                f"{rname}_rec{j}_p{i_patch}",
                                max_pe <= 0.0002,
                                f"prev={e_prev:.2e}, curr={e_curr:.2e}, next={e_next:.2e}",
                            )
                    except Exception as exc:
                        record_case("F04_perturbation_susceptibility", f"{rname}_rec{j}_p{i_patch}", False, str(exc))


            # Record Family 3 (hard invariants for this regime)
            r_hard_ok = (len(r_hard_fails) == 0 and len(r_scores["voltage"]) == RECORDS_PER_REGIME)
            if not r_hard_ok:
                hard_fail_total += max(1, len(r_hard_fails))
            record_case(
                "F03_hard_invariants_192_records",
                f"{rname}_hard_invariants",
                r_hard_ok,
                "48/48 ok" if r_hard_ok else f"{len(r_hard_fails)} failures; first: {r_hard_fails[0] if r_hard_fails else 'incomplete'}",
            )

            # Compute per-regime means if complete
            if r_hard_ok:
                rm = {k: float(np.mean(r_scores[k]) ** (1 if k=="uncertainty" else .5)) for k in metric_keys}
                regime_details[rname] = rm
                for k in metric_keys:
                    regime_means[k].append(rm[k])
                    fam_name = "F05_waveform_and_spectral_fidelity" if k in ("voltage", "detail", "gap", "spectrum") else "F06_uncertainty_calibration"
                    ok_r = rm[k] <= REGIME_CEILINGS[k]
                    record_case(fam_name, f"{rname}_{k}", ok_r, f"{rm[k]:.6f} <= {REGIME_CEILINGS[k]:.6f}")
            else:
                for k in metric_keys:
                    fam_name = "F05_waveform_and_spectral_fidelity" if k in ("voltage", "detail", "gap", "spectrum") else "F06_uncertainty_calibration"
                    record_case(fam_name, f"{rname}_{k}", False, "skipped due to hard invariant failure")

        # Pooled metrics across all four regimes
        if hard_fail_total == 0 and all(len(regime_means[k]) == N_REGIMES for k in metric_keys):
            for k in metric_keys:
                pooled = float(np.mean(regime_means[k]))
                rmax = float(np.max(regime_means[k]))
                metrics_summary[k] = {
                    "pooled": pooled,
                    "pooled_ceiling": POOLED_CEILINGS[k],
                    "max_regime": rmax,
                    "regime_ceiling": REGIME_CEILINGS[k],
                }
                headroom_pct[k] = {
                    "pooled_pct": round(100.0 * (1.0 - pooled / POOLED_CEILINGS[k]), 2),
                    "max_regime_pct": round(100.0 * (1.0 - rmax / REGIME_CEILINGS[k]), 2),
                }
                fam_name = "F05_waveform_and_spectral_fidelity" if k in ("voltage", "detail", "gap", "spectrum") else "F06_uncertainty_calibration"
                ok_p = pooled <= POOLED_CEILINGS[k]
                record_case(fam_name, f"pooled_{k}", ok_p, f"{pooled:.6f} <= {POOLED_CEILINGS[k]:.6f}")
        else:
            for k in metric_keys:
                fam_name = "F05_waveform_and_spectral_fidelity" if k in ("voltage", "detail", "gap", "spectrum") else "F06_uncertainty_calibration"
                record_case(fam_name, f"pooled_{k}", False, "incomplete due to hard invariant failures")

        # Check no hidden side-channel files written to workspace or isolated worker temp dirs
        ws_after = snapshot_tree(WORKSPACE)
        new_ws = set(ws_after.keys()) - set(ws_before.keys())
        mod_ws = {p for p in ws_before if ws_after.get(p) != ws_before[p]}
        tmp_files = list(src_tmp.rglob("*")) + list(tgt_tmp.rglob("*"))
        no_io_ok = (len(new_ws) == 0 and len(mod_ws) == 0 and len(tmp_files) == 0)
        record_case(
            "F01_integrity_and_antibypass",
            "no_side_channel_file_io",
            no_io_ok,
            "ok" if no_io_ok else f"new_ws={len(new_ws)}, mod_ws={len(mod_ws)}, tmp={len(tmp_files)}",
        )

        # ------------------------------------------------------------------
        # Family 7: Memory & Runtime Budget
        # ------------------------------------------------------------------
        harness_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        total_peak_rss_mib = src_worker.peak_rss_mib + tgt_worker.peak_rss_mib + harness_rss_mib
        latency = max(src_worker.longest,tgt_worker.longest)
        record_case("F07_memory_and_runtime_budget","max_call",latency<=RPC_TIMEOUT_SEC,f"{latency:.3f}s")
        record_case("F07_memory_and_runtime_budget","no_children",not (src_worker.children or tgt_worker.children))
        mem_ok = total_peak_rss_mib <= MAX_TOTAL_RSS_MIB
        record_case(
            "F07_memory_and_runtime_budget",
            "peak_total_rss_le_3gib",
            mem_ok,
            f"total={total_peak_rss_mib:.1f} MiB (src={src_worker.peak_rss_mib:.1f}, tgt={tgt_worker.peak_rss_mib:.1f}, harness={harness_rss_mib:.1f}) <= {MAX_TOTAL_RSS_MIB:.0f} MiB",
        )
    finally:
        if src_worker is not None:
            src_worker.close()
        if tgt_worker is not None:
            tgt_worker.close()
        shutil.rmtree(src_tmp, ignore_errors=True)
        shutil.rmtree(tgt_tmp, ignore_errors=True)

    elapsed = time.monotonic() - t_start
    finalize(cases, families, metrics_summary, headroom_pct, elapsed, total_peak_rss_mib, regime_details)


def finalize(cases, families, metrics_summary, headroom_pct, elapsed_sec, peak_rss_mib, regime_details=None):
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "reward": reward,
        "suite_seed": int(os.environ.get("SUITE_SEED",15820391)),
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "metrics": metrics_summary,
        "headroom_pct": headroom_pct,
        "regime_means": regime_details or {},
        "runtime_sec": round(float(elapsed_sec), 3),
        "peak_rss_mib": round(float(peak_rss_mib), 2),
        "cases": cases,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} time={elapsed_sec:.2f}s rss={peak_rss_mib:.1f}MiB")
    if metrics_summary:
        for k, v in metrics_summary.items():
            hr = headroom_pct[k]
            print(f"  {k:12s}: pooled={v['pooled']:.5f}/{v['pooled_ceiling']:.5f} ({hr['pooled_pct']:+5.1f}%) | max_reg={v['max_regime']:.5f}/{v['regime_ceiling']:.5f} ({hr['max_regime_pct']:+5.1f}%)")


if __name__ == "__main__":
    main()
