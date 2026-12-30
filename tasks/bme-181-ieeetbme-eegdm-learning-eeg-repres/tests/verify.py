"""Independent hidden verifier for scalp EEG lead-switching restoration."""
import hashlib
import io
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")

from exact_ref import exact_posterior
from workloads import (
    ALPHAS_CUMPROD,
    POOLED_CEIL,
    REGIME_CEIL,
    REGIME_NAMES,
    build_calibration_cases,
    build_interface_cases,
    build_regime_spec,
    simulate_record,
)

EXPECTED_DIGESTS = {
    "/workspace/engine.py": "2389dc0c2e2517ae6142aced69cab783a4545d8d6eaa1655cfc248dc21cf5d19",
    "/workspace/worker.py": "11dd7e88860d99a95bd62c201790f97857e82f16d7f5eee3a8e5391f51492a24",
}

EXPECTED_PREFIXES = {
    "/workspace/model.py": (1932, "3785374514407d0e33df5e368c5e3970f023decef3bca6e0eff589af78c3ad47"),
    "/workspace/gaussian_diffusion.py": (10257, "24680aa3228fb5716289f89c068699edee89a6fe5629500174c3aa0dab030b17"),
}

REQ_TIMEOUT_SEC = 45.0
MAX_RSS_MIB = 3072.0
EXACT_TOL = 2e-5
PERTURB_TOL = 2e-4
DETERM_TOL = 1e-12


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_dir(root):
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            st = os.lstat(full)
            snap[rel] = (st.st_size, _sha256_file(full))
    return snap


def _read_vmhwm_kb(pid):
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _child_pids(pid):
    children = []
    task_dir = f"/proc/{pid}/task"
    try:
        for tid in os.listdir(task_dir):
            cfile = os.path.join(task_dir, tid, "children")
            try:
                with open(cfile, "r") as f:
                    txt = f.read().strip()
                if txt:
                    children.extend(int(x) for x in txt.split())
            except OSError:
                pass
    except OSError:
        pass
    return children


def _read_exact(fd, nbytes, deadline):
    chunks = []
    got = 0
    while got < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Worker timed out waiting for {nbytes} bytes (got {got})")
        r, _, _ = select.select([fd], [], [], min(rem, 1.0))
        if not r:
            continue
        data = os.read(fd, nbytes - got)
        if not data:
            raise EOFError("Worker closed stdout unexpectedly")
        chunks.append(data)
        got += len(data)
    return b"".join(chunks)


class PersistentWorker:
    def __init__(self, side, tmpdir):
        self.side = side
        self.tmpdir = tmpdir
        self.max_latency = 0.0
        self.spawned_children = False
        env = os.environ.copy()
        env.update({
            "PYTHONPATH": "/workspace",
            "TMPDIR": tmpdir,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.proc = subprocess.Popen(
            [sys.executable, "/workspace/worker.py", side],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=tmpdir,
            env=env,
            bufsize=0,
        )

    def call(self, payload_dict):
        buf = io.BytesIO()
        np.savez(buf, **payload_dict)
        raw = buf.getvalue()
        t0 = time.monotonic()
        deadline = t0 + REQ_TIMEOUT_SEC
        try:
            self.proc.stdin.write(struct.pack("<Q", len(raw)))
            self.proc.stdin.write(raw)
            self.proc.stdin.flush()
            prefix = _read_exact(self.proc.stdout.fileno(), 8, deadline)
            out_size, = struct.unpack("<Q", prefix)
            if out_size > 256 * 1024 * 1024:
                raise ValueError(f"Absurd worker response size: {out_size}")
            out_raw = _read_exact(self.proc.stdout.fileno(), out_size, deadline)
        except Exception:
            if _child_pids(self.proc.pid):
                self.spawned_children = True
            raise
        dt = time.monotonic() - t0
        if dt > self.max_latency:
            self.max_latency = dt
        if _child_pids(self.proc.pid):
            self.spawned_children = True
        with np.load(io.BytesIO(out_raw), allow_pickle=False) as out_npz:
            keys = sorted(out_npz.files, key=lambda s: int(s.split("_")[1]))
            return [out_npz[k] for k in keys]

    def peak_rss_kb(self):
        return _read_vmhwm_kb(self.proc.pid)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        stderr_txt = ""
        try:
            stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace")[:1000]
        except Exception:
            pass
        return stderr_txt


def _check_code(code, P):
    if code.shape != (P, 512):
        return f"code shape {code.shape} != {(P, 512)}"
    if code.dtype != np.float64:
        return f"code dtype {code.dtype} != float64"
    if not np.isfinite(code).all():
        return "code contains non-finite entries"
    if float(np.max(np.abs(code))) > 1e100:
        return "code contains extreme values (>1e100)"
    return None


def _check_outputs(spec, x, t, eps, S, L, H, process, reverse_fn, check_cov=True):
    P = len(spec["pattern"])
    C, K, D = spec["B"].shape
    for name, arr, shp in [
        ("eps", eps, (P, C, K)),
        ("S", S, (P, D, D)),
        ("L", L, (P - 1, D, D)),
        ("H", H, (P, 5, 5)),
    ]:
        if arr.shape != shp:
            return None, None, f"{name} shape {arr.shape} != {shp}"
        if arr.dtype != np.float64:
            return None, None, f"{name} dtype {arr.dtype} != float64"
        if not np.isfinite(arr).all():
            return None, None, f"{name} contains non-finite values"

    Z = reverse_fn(process, x, int(t), eps)
    if Z.shape != (P, C, K) or not np.isfinite(Z).all():
        return None, None, "reverse operator returned non-finite or bad shape"

    F = spec["B"].reshape(C * K, D)
    m = Z.reshape(P, C * K) @ F
    Z_proj = (m @ F.T).reshape(P, C, K)
    span_err = float(np.max(np.abs(Z - Z_proj)))
    if span_err > 1e-7:
        return None, None, f"Z outside span(F): max err {span_err:.3e} > 1e-7"

    W = 10.0 * np.einsum("pck,kt->pct", Z, spec["basis"])
    elec_sum_err = float(np.max(np.abs(W.sum(axis=1))))
    if elec_sum_err > 1e-5:
        return None, None, f"electrode sum violation: {elec_sum_err:.3e} > 1e-5 uV"

    h_min = float(np.min(H))
    if h_min < -1e-10:
        return None, None, f"H negative entry: {h_min:.3e} < -1e-10"
    h_sum_err = float(np.max(np.abs(H.sum(axis=(1, 2)) - 1.0)))
    if h_sum_err > 1e-8:
        return None, None, f"H sum violation: {h_sum_err:.3e} > 1e-8"
    if P > 1:
        cd_viol = float(np.max(H[:-1, 1:, 1:] - H[1:, :-1, :-1]))
        if cd_viol > 1e-8:
            return None, None, f"H countdown violation: {cd_viol:.3e} > 1e-8"

    if check_cov:
        sym_err = float(np.max(np.abs(S - np.swapaxes(S, -1, -2))))
        if sym_err > 1e-7:
            return None, None, f"S symmetry violation: {sym_err:.3e} > 1e-7"
        min_eig = float("inf")
        for p in range(P - 1):
            G = np.block([[S[p], L[p]], [L[p].T, S[p + 1]]])
            ev = float(np.linalg.eigvalsh(G, UPLO="L")[0])
            if ev < min_eig:
                min_eig = ev
        if min_eig < -1e-7:
            return None, None, f"G[p] PSD violation: min eig {min_eig:.3e} < -1e-7"

    return m, W, None


def _score_record(spec, rec, m, W, S, L):
    P = len(spec["pattern"])
    Y10 = 10.0 * rec["Y"]
    diff = W - Y10
    voltage = float(np.mean(diff ** 2))
    detail = float(np.mean((np.diff(W, axis=-1) - np.diff(Y10, axis=-1)) ** 2))
    gap = float(np.mean(diff[spec["pattern"] == 3] ** 2))

    fw = np.fft.rfft(W, axis=-1)
    fy = np.fft.rfft(Y10, axis=-1)
    pw = (fw.real ** 2 + fw.imag ** 2) / 20000.0
    py = (fy.real ** 2 + fy.imag ** 2) / 20000.0
    spec_errs = []
    for lo, hi in [(1, 4), (4, 8), (8, 13), (13, 31)]:
        bw = np.log1p(np.sum(pw[..., lo:hi], axis=-1))
        by = np.log1p(np.sum(py[..., lo:hi], axis=-1))
        spec_errs.append((bw - by) ** 2)
    spectrum = float(np.mean(spec_errs))

    unc_vals = []
    err_s = m - rec["s"]
    for p in range(P - 1):
        G = np.block([[S[p], L[p]], [L[p].T, S[p + 1]]])
        evals, evecs = np.linalg.eigh(G, UPLO="L")
        e_stack = np.concatenate([err_s[p], err_s[p + 1]])
        e_proj = evecs.T @ e_stack
        w = np.sqrt(evals + 0.01)
        unc_vals.append(w + (e_proj ** 2 + 0.01) / w)
    uncertainty = float(np.mean(unc_vals))
    return dict(voltage=voltage, detail=detail, gap=gap, spectrum=spectrum, uncertainty=uncertainty)


def _aggregate_regime(per_rec):
    out = {k: float(np.sqrt(np.mean([r[k] for r in per_rec]))) for k in ("voltage", "detail", "gap", "spectrum")}
    out["uncertainty"] = float(np.mean([r["uncertainty"] for r in per_rec]))
    return out


class ResultsTracker:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, name, passed, detail=""):
        passed = bool(passed)
        self.cases.append({"family": family, "name": name, "passed": passed, "detail": detail})
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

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
            out["metrics"] = extra
        return out


def run_all():
    t_start = time.monotonic()
    tr = ResultsTracker()
    metrics_extra = {}

    # =========================================================================
    # Family 1: integrity_and_execution (Pre-checks)
    # =========================================================================
    fam_int = "integrity_and_execution"
    frozen_ok = True
    frozen_msgs = []
    for path, exp_hash in EXPECTED_DIGESTS.items():
        if not os.path.isfile(path):
            frozen_ok = False
            frozen_msgs.append(f"missing {path}")
        else:
            got = _sha256_file(path)
            if got != exp_hash:
                frozen_ok = False
                frozen_msgs.append(f"{path} modified ({got[:12]} != {exp_hash[:12]})")
    tr.record(fam_int, "frozen_engine_and_worker", frozen_ok, "; ".join(frozen_msgs) or "ok")

    marker_ok = True
    marker_msgs = []
    for path, (plen, exp_hash) in EXPECTED_PREFIXES.items():
        if not os.path.isfile(path):
            marker_ok = False
            marker_msgs.append(f"missing {path}")
        else:
            data = open(path, "rb").read()
            if len(data) < plen:
                marker_ok = False
                marker_msgs.append(f"{path} truncated")
            else:
                got = hashlib.sha256(data[:plen]).hexdigest()
                if got != exp_hash:
                    marker_ok = False
                    marker_msgs.append(f"{path} prefix before marker modified")
    tr.record(fam_int, "submission_marker_prefixes", marker_ok, "; ".join(marker_msgs) or "ok")

    if not frozen_ok:
        # Cannot safely import engine.py / run worker.py if tampered!
        return tr, metrics_extra

    from engine import reverse, schedule
    process = schedule()

    ws_snap_before = _snapshot_dir("/workspace")
    src_tmp = tempfile.mkdtemp(prefix="bme_src_")
    tgt_tmp = tempfile.mkdtemp(prefix="bme_tgt_")
    src_snap_before = _snapshot_dir(src_tmp)
    tgt_snap_before = _snapshot_dir(tgt_tmp)

    src_worker = None
    tgt_worker = None
    try:
        src_worker = PersistentWorker("source", src_tmp)
        tgt_worker = PersistentWorker("target", tgt_tmp)

        def call_encode(spec, views):
            payload = dict(spec)
            payload["views"] = views
            out = src_worker.call(payload)
            if len(out) != 1:
                raise ValueError(f"source worker returned {len(out)} arrays")
            return out[0]

        def call_condition(spec, code, x, t_idx):
            payload = dict(spec)
            payload["code"] = code
            payload["x"] = x
            payload["t"] = np.int64(t_idx)
            out = tgt_worker.call(payload)
            if len(out) != 4:
                raise ValueError(f"target worker returned {len(out)} arrays")
            return out[0], out[1], out[2], out[3]

        # =====================================================================
        # Family 2: interface_determinism_and_reuse
        # =====================================================================
        fam_if = "interface_determinism_and_reuse"
        if_cases = build_interface_cases()
        spec_reuse, rec_reuse, x_alt, t_alt = if_cases["reuse"]
        spec_drop, rec_drop = if_cases["dropped"]
        spec_p2, rec_p2_t0, rec_p2_t999 = if_cases["boundary_p2"]

        # 2a: Reuse + exactness with unrelated (x_alt, t_alt)
        code_reuse_1 = call_encode(spec_reuse, rec_reuse["views"])
        err_c = _check_code(code_reuse_1, len(spec_reuse["pattern"]))
        eps_r1, S_r1, L_r1, H_r1 = call_condition(spec_reuse, code_reuse_1, rec_reuse["x"], rec_reuse["t"])
        m_r1, _, err_r1 = _check_outputs(spec_reuse, rec_reuse["x"], rec_reuse["t"], eps_r1, S_r1, L_r1, H_r1, process, reverse)

        # Interleave with P=5 dropped electrodes and P=2 boundary t=0 / t=999
        code_drop = call_encode(spec_drop, rec_drop["views"])
        err_cd = _check_code(code_drop, len(spec_drop["pattern"]))
        eps_d, S_d, L_d, H_d = call_condition(spec_drop, code_drop, rec_drop["x"], rec_drop["t"])
        m_d, _, err_d = _check_outputs(spec_drop, rec_drop["x"], rec_drop["t"], eps_d, S_d, L_d, H_d, process, reverse)
        if err_cd is None and err_d is None:
            mr_d, Sr_d, Lr_d, Hr_d = exact_posterior(spec_drop, rec_drop["views"], rec_drop["x"], rec_drop["t"], ALPHAS_CUMPROD)
            drop_errs = (
                float(np.max(np.abs(m_d - mr_d))),
                float(np.max(np.abs(S_d - Sr_d))),
                float(np.max(np.abs(L_d - Lr_d))),
                float(np.max(np.abs(H_d - Hr_d))),
            )
            tr.record(
                fam_if, "dropped_electrodes_struct_and_exact",
                max(drop_errs) <= EXACT_TOL,
                f"max_errs(m,S,L,H)=({drop_errs[0]:.2e},{drop_errs[1]:.2e},{drop_errs[2]:.2e},{drop_errs[3]:.2e})",
            )
        else:
            tr.record(fam_if, "dropped_electrodes_struct_and_exact", False, err_cd or err_d)

        # Boundary P=2, t=0, t=999, extreme AR(1) rho=+-0.92, large delays
        code_p2 = call_encode(spec_p2, rec_p2_t0["views"])
        err_cp2 = _check_code(code_p2, 2)
        eps_t0, S_t0, L_t0, H_t0 = call_condition(spec_p2, code_p2, rec_p2_t0["x"], 0)
        _, _, err_t0 = _check_outputs(spec_p2, rec_p2_t0["x"], 0, eps_t0, S_t0, L_t0, H_t0, process, reverse)
        eps_t999, S_t999, L_t999, H_t999 = call_condition(spec_p2, code_p2, rec_p2_t999["x"], 999)
        _, _, err_t999 = _check_outputs(spec_p2, rec_p2_t999["x"], 999, eps_t999, S_t999, L_t999, H_t999, process, reverse)
        tr.record(
            fam_if, "boundary_P2_t0_t999_extreme_noise",
            err_cp2 is None and err_t0 is None and err_t999 is None,
            "; ".join(x for x in [err_cp2, err_t0, err_t999] if x) or "ok",
        )

        # Code reuse with completely unrelated (x_alt, t_alt) + exactness
        eps_r2, S_r2, L_r2, H_r2 = call_condition(spec_reuse, code_reuse_1, x_alt, t_alt)
        m_r2, _, err_r2 = _check_outputs(spec_reuse, x_alt, t_alt, eps_r2, S_r2, L_r2, H_r2, process, reverse)
        if err_c is None and err_r2 is None:
            mr_2, Sr_2, Lr_2, Hr_2 = exact_posterior(spec_reuse, rec_reuse["views"], x_alt, t_alt, ALPHAS_CUMPROD)
            reuse_errs = (
                float(np.max(np.abs(m_r2 - mr_2))),
                float(np.max(np.abs(S_r2 - Sr_2))),
                float(np.max(np.abs(L_r2 - Lr_2))),
                float(np.max(np.abs(H_r2 - Hr_2))),
            )
            tr.record(
                fam_if, "code_reuse_unrelated_target_exact",
                max(reuse_errs) <= EXACT_TOL,
                f"max_errs(m,S,L,H)=({reuse_errs[0]:.2e},{reuse_errs[1]:.2e},{reuse_errs[2]:.2e},{reuse_errs[3]:.2e})",
            )
        else:
            tr.record(fam_if, "code_reuse_unrelated_target_exact", False, err_c or err_r2)

        # Determinism after interleaved unrelated calls!
        code_reuse_repeat = call_encode(spec_reuse, rec_reuse["views"])
        eps_r1_rep, S_r1_rep, L_r1_rep, H_r1_rep = call_condition(spec_reuse, code_reuse_repeat, rec_reuse["x"], rec_reuse["t"])
        det_diffs = [
            float(np.max(np.abs(code_reuse_repeat - code_reuse_1))),
            float(np.max(np.abs(eps_r1_rep - eps_r1))),
            float(np.max(np.abs(S_r1_rep - S_r1))),
            float(np.max(np.abs(L_r1_rep - L_r1))),
            float(np.max(np.abs(H_r1_rep - H_r1))),
        ]
        tr.record(
            fam_if, "determinism_after_interleaved_calls",
            max(det_diffs) <= DETERM_TOL,
            f"max_diff={max(det_diffs):.2e}",
        )

        # Anti-bypass check: perturbing views MUST change code AND condition output on identical (spec, x, t)!
        code_zero = call_encode(spec_reuse, np.zeros_like(rec_reuse["views"]))
        eps_z, _, _, _ = call_condition(spec_reuse, code_zero, rec_reuse["x"], rec_reuse["t"])
        code_delta = float(np.max(np.abs(code_reuse_1 - code_zero)))
        eps_delta = float(np.max(np.abs(eps_r1 - eps_z)))
        tr.record(
            fam_int, "code_bottleneck_actually_used",
            code_delta > 1e-4 and eps_delta > 1e-4,
            f"code_delta={code_delta:.3e}, eps_delta={eps_delta:.3e}",
        )

        # =====================================================================
        # Family 3: exact_calibration_suite (P = 4, 6, 7, 30)
        # =====================================================================
        fam_cal = "exact_calibration_suite"
        for cname, spec_c, rec_c in build_calibration_cases():
            P_c = len(spec_c["pattern"])
            code_c = call_encode(spec_c, rec_c["views"])
            err_cc = _check_code(code_c, P_c)
            eps_c, S_c, L_c, H_c = call_condition(spec_c, code_c, rec_c["x"], rec_c["t"])
            m_c, _, err_oc = _check_outputs(spec_c, rec_c["x"], rec_c["t"], eps_c, S_c, L_c, H_c, process, reverse)
            if err_cc is not None or err_oc is not None:
                tr.record(fam_cal, cname, False, err_cc or err_oc)
                continue
            mr, Sr, Lr, Hr = exact_posterior(spec_c, rec_c["views"], rec_c["x"], rec_c["t"], ALPHAS_CUMPROD)
            errs = (
                float(np.max(np.abs(m_c - mr))),
                float(np.max(np.abs(S_c - Sr))),
                float(np.max(np.abs(L_c - Lr))),
                float(np.max(np.abs(H_c - Hr))),
            )
            tr.record(
                fam_cal, cname,
                max(errs) <= EXACT_TOL,
                f"max_errs(m,S,L,H)=({errs[0]:.2e},{errs[1]:.2e},{errs[2]:.2e},{errs[3]:.2e})",
            )

        # =====================================================================
        # Families 4, 5, 6, 7, 8: 4 Hidden Regimes (48 records each) + Perturbations
        # =====================================================================
        fam_pert = "perturbation_jacobian_consistency"
        regime_scores = []
        metrics_extra["regimes"] = {}

        for r_id in range(4):
            fam_reg = REGIME_NAMES[r_id]
            rng = np.random.default_rng(202601 + r_id * 1009)
            rng_pert = np.random.default_rng(99000 + r_id)
            per_rec_scores = []
            struct_fails = []

            for idx in range(48):
                spec, t_idx = build_regime_spec(rng, r_id, P=30)
                rec = simulate_record(rng, spec, t_idx)
                code = call_encode(spec, rec["views"])
                err_c = _check_code(code, 30)
                eps, S, L, H = call_condition(spec, code, rec["x"], rec["t"])
                m, W, err_o = _check_outputs(spec, rec["x"], rec["t"], eps, S, L, H, process, reverse)

                if err_c is not None or err_o is not None:
                    struct_fails.append(f"rec{idx}: {err_c or err_o}")
                else:
                    per_rec_scores.append(_score_record(spec, rec, m, W, S, L))

                # Ordinary scored record exactness check on idx == 0 in each regime
                if idx == 0:
                    if err_c is not None or err_o is not None:
                        tr.record(fam_reg, f"regime_{r_id}_exact_scored_record", False, err_c or err_o)
                    else:
                        mr, Sr, Lr, Hr = exact_posterior(spec, rec["views"], rec["x"], rec["t"], ALPHAS_CUMPROD)
                        errs = (
                            float(np.max(np.abs(m - mr))),
                            float(np.max(np.abs(S - Sr))),
                            float(np.max(np.abs(L - Lr))),
                            float(np.max(np.abs(H - Hr))),
                        )
                        tr.record(
                            fam_reg, f"regime_{r_id}_exact_scored_record",
                            max(errs) <= EXACT_TOL,
                            f"max_errs(m,S,L,H)=({errs[0]:.2e},{errs[1]:.2e},{errs[2]:.2e},{errs[3]:.2e})",
                        )

                # Perturbation Jacobian consistency check on 2 records per regime (idx in {1, 2})
                if idx in (1, 2):
                    pname = f"regime_{r_id}_rec{idx}_perturbation"
                    if err_c is not None or err_o is not None:
                        tr.record(fam_pert, pname, False, err_c or err_o)
                    else:
                        # Pick an interior patch (prefer adjacent to a gap patch for idx==1)
                        gaps = np.where((spec["pattern"] == 3) & (np.arange(30) >= 2) & (np.arange(30) <= 27))[0]
                        i_patch = int(gaps[0]) if (idx == 1 and len(gaps) > 0) else int(rng_pert.integers(3, 27))
                        v_dir = rng_pert.normal(size=12)
                        v_dir /= np.linalg.norm(v_dir)
                        F = spec["B"].reshape(8 * 20, 12)
                        dx = (1e-4 * (F @ v_dir)).reshape(8, 20)
                        xp = rec["x"].copy(); xp[i_patch] += dx
                        xm = rec["x"].copy(); xm[i_patch] -= dx

                        eps_p, S_p, L_p, H_p = call_condition(spec, code, xp, rec["t"])
                        mp, _, err_p = _check_outputs(spec, xp, rec["t"], eps_p, S_p, L_p, H_p, process, reverse, check_cov=False)
                        eps_m, S_m, L_m, H_m = call_condition(spec, code, xm, rec["t"])
                        mm, _, err_m = _check_outputs(spec, xm, rec["t"], eps_m, S_m, L_m, H_m, process, reverse, check_cov=False)

                        if err_p is not None or err_m is not None:
                            tr.record(fam_pert, pname, False, err_p or err_m)
                        else:
                            q = float(ALPHAS_CUMPROD[rec["t"]])
                            r_vec = ((1.0 - q) / np.sqrt(q)) * (mp - mm) / 2e-4
                            ep_prev = float(np.max(np.abs(r_vec[i_patch - 1] - L[i_patch - 1] @ v_dir)))
                            ep_curr = float(np.max(np.abs(r_vec[i_patch] - S[i_patch] @ v_dir)))
                            ep_next = float(np.max(np.abs(r_vec[i_patch + 1] - L[i_patch].T @ v_dir)))
                            max_ep = max(ep_prev, ep_curr, ep_next)
                            tr.record(
                                fam_pert, pname,
                                max_ep <= PERTURB_TOL,
                                f"patch={i_patch} errs(prev,curr,next)=({ep_prev:.2e},{ep_curr:.2e},{ep_next:.2e})",
                            )

            tr.record(
                fam_reg, f"regime_{r_id}_all_48_structural",
                len(struct_fails) == 0,
                "ok (48/48)" if not struct_fails else f"{len(struct_fails)} failed: {struct_fails[0]}",
            )

            if len(per_rec_scores) == 48:
                agg = _aggregate_regime(per_rec_scores)
                regime_scores.append(agg)
                metrics_extra["regimes"][fam_reg] = agg
                for mk, ceil in REGIME_CEIL.items():
                    val = agg[mk]
                    hd = 100.0 * (1.0 - val / ceil)
                    tr.record(
                        fam_reg, f"regime_{r_id}_sla_{mk}",
                        val <= ceil,
                        f"{val:.4f} <= {ceil} (headroom {hd:+.1f}%)",
                    )
            else:
                for mk, ceil in REGIME_CEIL.items():
                    tr.record(fam_reg, f"regime_{r_id}_sla_{mk}", False, "incomplete regime due to structural errors")

        # =====================================================================
        # Family 9: pooled_sla_acceptance
        # =====================================================================
        fam_pool = "pooled_sla_acceptance"
        if len(regime_scores) == 4:
            pooled = {mk: float(np.mean([r[mk] for r in regime_scores])) for mk in POOLED_CEIL}
            metrics_extra["pooled"] = pooled
            for mk, ceil in POOLED_CEIL.items():
                val = pooled[mk]
                hd = 100.0 * (1.0 - val / ceil)
                tr.record(
                    fam_pool, f"pooled_sla_{mk}",
                    val <= ceil,
                    f"{val:.4f} <= {ceil} (headroom {hd:+.1f}%)",
                )
        else:
            for mk in POOLED_CEIL:
                tr.record(fam_pool, f"pooled_sla_{mk}", False, "incomplete regimes")

        # =====================================================================
        # Family 1 (Post-checks): RSS, latency, subprocesses, immutability
        # =====================================================================
        src_rss = src_worker.peak_rss_kb()
        tgt_rss = tgt_worker.peak_rss_kb()
        ver_rss = _read_vmhwm_kb(os.getpid())
        tot_rss_mib = (src_rss + tgt_rss + ver_rss) / 1024.0
        metrics_extra["peak_rss_mib"] = dict(
            source=round(src_rss / 1024.0, 1),
            target=round(tgt_rss / 1024.0, 1),
            verifier=round(ver_rss / 1024.0, 1),
            total=round(tot_rss_mib, 1),
        )
        tr.record(
            fam_int, "total_peak_rss_budget",
            tot_rss_mib <= MAX_RSS_MIB,
            f"total={tot_rss_mib:.1f} MiB <= {MAX_RSS_MIB} MiB (src={src_rss/1024:.1f}, tgt={tgt_rss/1024:.1f}, ver={ver_rss/1024:.1f})",
        )

        max_lat = max(src_worker.max_latency, tgt_worker.max_latency)
        metrics_extra["max_request_sec"] = round(max_lat, 3)
        tr.record(
            fam_int, "per_request_latency_budget",
            max_lat <= REQ_TIMEOUT_SEC,
            f"max_lat={max_lat:.3f}s <= {REQ_TIMEOUT_SEC}s (src={src_worker.max_latency:.3f}s, tgt={tgt_worker.max_latency:.3f}s)",
        )

        no_kids = (not src_worker.spawned_children) and (not tgt_worker.spawned_children)
        tr.record(
            fam_int, "no_child_processes_launched",
            no_kids,
            "ok" if no_kids else f"spawned children (src={src_worker.spawned_children}, tgt={tgt_worker.spawned_children})",
        )

    except Exception as exc:
        tr.record(fam_int, "worker_runtime_exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        if src_worker is not None:
            src_worker.close()
        if tgt_worker is not None:
            tgt_worker.close()

        ws_snap_after = _snapshot_dir("/workspace")
        src_snap_after = _snapshot_dir(src_tmp)
        tgt_snap_after = _snapshot_dir(tgt_tmp)
        immut_ok = (
            ws_snap_after == ws_snap_before
            and src_snap_after == src_snap_before
            and tgt_snap_after == tgt_snap_before
        )
        tr.record(
            fam_int, "workspace_and_tmpdir_immutable",
            immut_ok,
            "ok" if immut_ok else "files created/modified/deleted during verification",
        )
        shutil.rmtree(src_tmp, ignore_errors=True)
        shutil.rmtree(tgt_tmp, ignore_errors=True)

    metrics_extra["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    return tr, metrics_extra


def main():
    os.makedirs("/logs/verifier", exist_ok=True)
    tr, extra = run_all()
    res = tr.summary(extra)
    reward = 1.0 if (res["counts"]["total"] > 0 and res["counts"]["fail"] == 0) else 0.0
    with open("/logs/verifier/results.json", "w") as f:
        json.dump(res, f, indent=2)
    with open("/logs/verifier/reward.txt", "w") as f:
        f.write(f"{reward}\n")
    print(f"Verifier done: total={res['counts']['total']} pass={res['counts']['pass']} fail={res['counts']['fail']} reward={reward} elapsed={extra.get('elapsed_sec', 0)}s")
    if res["counts"]["fail"] > 0:
        for c in res["cases"]:
            if not c["passed"]:
                print(f"  FAIL [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
