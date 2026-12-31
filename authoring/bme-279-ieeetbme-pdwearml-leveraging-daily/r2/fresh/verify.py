"""Independent hidden verifier strictly implementing CONTRACT.md."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import resource
import select
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workloads import REGIMES, generate_boundary_cases, generate_triplet

WORKSPACE = Path("/workspace")
RESULTS_PATH = Path("/logs/verifier/results.json")
REWARD_PATH = Path("/logs/verifier/reward.txt")

EXPECTED_SHA256 = {
    "runner.py": "bcdeed22c4ff59dcee65fd48a9c68e3bd2d562bca3c4bd50ce6021d3c210e0bd",
    "kernels.py": "9b02c3d0940f925f12ea2f533a55919e8313a9bf7f41c88484b9b8c2b0d2bdec",
}
STARTER_SHA256 = {
    "utils_watch.py": "db40210d27874290f9c334435286ccadc89b903c465eb6fb234095d6d22d8d19",
    "activity_combination_loader.py": "c3d94c270de7169ddf79dfc31a743feb738b3e8708714fc869ba0afbb21d6991",
}

STARTER_UTILS_AST = ast.dump(ast.parse('''
import numpy as np
from kernels import domains
def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    N = windowsize
    fs = frequency
    data = ACCW2
    i = 0
    j = 0
    time_axiscof = []
    while i + N <= len(data):
        data1 = x[i:i + N]
        data2 = y[i:i + N]
        data3 = z[i:i + N]
        data4 = ACCW2[i:i + N]
        data1234 = np.c_[data1, data2, data3, data4]
        c = np.corrcoef(data1234.T)
        time_axiscof.append(c[np.triu_indices(4, 1)])
        i += int(N * (1 - overlapping))
        j += 1
    signal = np.c_[x, y, z, data]
    rms, hz, psd, ac = domains(signal, fs)
    return dict(signal=signal, corr=np.asarray(time_axiscof), rms=rms,
                hz=hz, psd=psd, ac=ac, fs=fs)
'''))

LIMITS = {
    "pooled": {"E": 0.05268, "Q": 3.1474, "A": 0.03566, "C": 0.03233, "P": 0.04433, "D": 0.06342},
    "regripping_strong_vib": {"E": 0.04852, "Q": 2.37, "A": 0.03096, "C": 0.02285, "P": 0.03969, "D": 0.06309},
    "harmonic_dropouts_weak_bouts": {"E": 0.04663, "Q": 2.9065, "A": 0.03625, "C": 0.03711, "P": 0.03962, "D": 0.05009},
    "heavy_contact_strong_motion": {"E": 0.05639, "Q": 3.4295, "A": 0.03572, "C": 0.02865, "P": 0.04699, "D": 0.06772},
    "combined_shifts_rapid_bouts": {"E": 0.05919, "Q": 3.893, "A": 0.04004, "C": 0.03531, "P": 0.051, "D": 0.07108},
}

MAX_NORM = 2.0
PEAK_MEM_MIB_LIMIT = 304.0
CALL_TIMEOUT_SEC = 30.0
REPLAY_TOL = 1e-12
TRIPLETS_PER_REGIME = 256


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return tree


def _check_integrity() -> list[dict]:
    cases = []
    required = ("runner.py", "kernels.py", "utils_watch.py", "activity_combination_loader.py")
    for fname in required:
        p = WORKSPACE / fname
        ok = p.exists() and p.is_file() and (not p.is_symlink())
        cases.append({
            "family": "integrity_and_integration",
            "name": f"regular_file_{fname}",
            "passed": bool(ok),
            "detail": f"exists={p.exists()}, is_file={p.is_file()}, is_symlink={p.is_symlink()}",
        })

    for fname, want in EXPECTED_SHA256.items():
        p = WORKSPACE / fname
        got = _sha256(p) if (p.exists() and p.is_file() and not p.is_symlink()) else "MISSING"
        cases.append({
            "family": "integrity_and_integration",
            "name": f"byte_identical_{fname}",
            "passed": got == want,
            "detail": f"sha256={got}",
        })

    for fname, starter_hash in STARTER_SHA256.items():
        p = WORKSPACE / fname
        got = _sha256(p) if (p.exists() and p.is_file() and not p.is_symlink()) else "MISSING"
        changed = got != "MISSING" and got != starter_hash
        detail = f"sha256={got}"
        if changed and fname == "utils_watch.py":
            try:
                tree = _strip_docstrings(ast.parse(p.read_text(encoding="utf-8")))
                if ast.dump(tree) == STARTER_UTILS_AST:
                    changed = False
                    detail = "utils_watch.py functional AST identical to starter (comment-only edit rejected)"
            except SyntaxError as exc:
                changed = False
                detail = f"SyntaxError: {exc}"
        cases.append({
            "family": "integrity_and_integration",
            "name": f"modified_from_starter_{fname}",
            "passed": bool(changed),
            "detail": detail,
        })
    return cases


def _run_smoke_check() -> dict:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE / "smoke.py")],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=CALL_TIMEOUT_SEC,
            check=False,
        )
        dt = time.monotonic() - t0
        out = proc.stdout.strip()
        passed = (proc.returncode == 0) and (out == "(3, 450, 3)")
        detail = f"rc={proc.returncode}, dt={dt:.3f}s, stdout={out!r}, stderr={proc.stderr.strip()[:200]!r}"
    except subprocess.TimeoutExpired:
        passed = False
        detail = f"timeout after {CALL_TIMEOUT_SEC}s"
    except Exception as exc:
        passed = False
        detail = f"exception: {exc}"
    return {
        "family": "integrity_and_integration",
        "name": "smoke_script_check",
        "passed": passed,
        "detail": detail,
    }


def _run_integration_probe() -> list[dict]:
    """Run full-length integration probe in a child process with read-only inputs and call-count tracing."""
    probe_code = r'''
import json, sys, pathlib
import numpy as np
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")
from workloads import generate_triplet

import kernels
import utils_watch
import activity_combination_loader
import runner

orig_fep1 = kernels.FeatureExtractWithProcess1
orig_fe = utils_watch.featureExtract
orig_acl = activity_combination_loader.ActivityCombLoader

results = []
for fs in (100, 200):
    raw, _ = generate_triplet(0, 777 + fs, fs)
    n = raw.shape[1]
    raw_ro = raw.copy()
    raw_ro.setflags(write=False)

    counts = {"fep1": 0, "fe": 0, "acl_init": 0, "merge": 0, "reconstruct": 0}
    fe_returns = []
    errors = []

    def traced_fep1(data, frequency):
        counts["fep1"] += 1
        out = orig_fep1(data, frequency)
        out = np.array(out, dtype=np.float64, copy=True)
        out.setflags(write=False)
        return out

    def traced_fe(x, y, z, ACCW2, windowsize, overlapping, frequency):
        counts["fe"] += 1
        for arr_name, arr in (("x", x), ("y", y), ("z", z), ("ACCW2", ACCW2)):
            if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or arr.shape != (n,):
                errors.append(f"bad_arg_{arr_name}")
            if arr.flags.writeable:
                errors.append(f"writable_arg_{arr_name}")
        if windowsize != 3 * fs // 2 or overlapping != 0.5 or frequency != fs:
            errors.append(f"bad_meta_args:{windowsize},{overlapping},{frequency}")
        ret = orig_fe(x, y, z, ACCW2, windowsize, overlapping, frequency)
        if ret is None:
            errors.append("fe_returned_none")
        fe_returns.append(ret)
        return ret

    class TracedACL(orig_acl):
        def __init__(self, records):
            counts["acl_init"] += 1
            if len(records) != 3:
                errors.append(f"bad_records_len:{len(records)}")
            else:
                for idx in range(3):
                    if records[idx] is not fe_returns[idx]:
                        errors.append(f"record_mismatch_{idx}")
            self._merged_obj = None
            super().__init__(records)

        def merge_horizontal(self):
            counts["merge"] += 1
            m = super().merge_horizontal()
            self._merged_obj = m
            return m

        def reconstruct(self, merged):
            counts["reconstruct"] += 1
            if merged is not self._merged_obj:
                errors.append("merged_identity_mismatch")
            return super().reconstruct(merged)

    runner.FeatureExtractWithProcess1 = traced_fep1
    runner.featureExtract = traced_fe
    runner.ActivityCombLoader = TracedACL

    out = runner.process(raw_ro, fs)
    arr = np.asarray(out, dtype=np.float64)
    shape_ok = arr.shape == (3, n, 3)
    finite_ok = bool(np.isfinite(arr).all())
    max_norm = float(np.max(np.linalg.norm(arr, axis=-1))) if (shape_ok and finite_ok) else float("inf")
    norm_ok = max_norm <= 2.0

    # Check no unauthorized local python helper modules imported from /workspace
    allowed_ws = {"runner.py", "kernels.py", "utils_watch.py", "activity_combination_loader.py"}
    extra_ws = []
    for mod_name, mod in list(sys.modules.items()):
        mf = getattr(mod, "__file__", None)
        if mf:
            try:
                p = pathlib.Path(mf).resolve()
                if p.parent == pathlib.Path("/workspace").resolve() and p.name not in allowed_ws:
                    extra_ws.append(p.name)
            except Exception:
                pass
    if extra_ws:
        errors.append(f"extra_workspace_modules:{sorted(set(extra_ws))}")

    expected_counts = {"fep1": 3, "fe": 3, "acl_init": 1, "merge": 1, "reconstruct": 1}
    if counts != expected_counts:
        errors.append(f"counts={counts}")

    results.append({
        "fs": fs,
        "passed": (not errors) and shape_ok and finite_ok and norm_ok,
        "counts": counts,
        "max_norm": max_norm,
        "errors": errors,
    })

print(json.dumps(results))
'''
    cases = []
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=CALL_TIMEOUT_SEC * 2,
            check=False,
        )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            cases.append({
                "family": "integrity_and_integration",
                "name": "integration_probe_full_length",
                "passed": False,
                "detail": f"rc={proc.returncode}, dt={dt:.2f}s, stderr={proc.stderr.strip()[-400:]!r}",
            })
        else:
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            for item in parsed:
                cases.append({
                    "family": "integrity_and_integration",
                    "name": f"integration_probe_{item['fs']}hz",
                    "passed": bool(item["passed"]),
                    "detail": f"counts={item['counts']}, max_norm={item['max_norm']:.6f}, errors={item['errors']}",
                })
    except subprocess.TimeoutExpired:
        cases.append({
            "family": "integrity_and_integration",
            "name": "integration_probe_full_length",
            "passed": False,
            "detail": f"timeout after {CALL_TIMEOUT_SEC * 2}s",
        })
    except Exception as exc:
        cases.append({
            "family": "integrity_and_integration",
            "name": "integration_probe_full_length",
            "passed": False,
            "detail": f"exception: {exc}",
        })
    return cases


class RunnerClient:
    """Single-process binary stdin/stdout client for /workspace/runner.py with per-call timeout."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "runner.py")],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._stdout_fd = self.proc.stdout.fileno()
        os.set_blocking(self._stdout_fd, False)

    def call(self, raw: np.ndarray, fs: int, timeout: float = CALL_TIMEOUT_SEC) -> tuple[np.ndarray, float]:
        n = raw.shape[1]
        expected_bytes = 72 * n
        header = f"{fs} {n}\n".encode("ascii")
        payload = np.ascontiguousarray(raw, dtype="<f8").tobytes()
        assert self.proc.stdin is not None
        t0 = time.monotonic()
        self.proc.stdin.write(header)
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

        buf = bytearray()
        deadline = time.monotonic() + timeout
        while len(buf) < expected_bytes:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"runner response timed out after {timeout:.1f}s ({len(buf)}/{expected_bytes} bytes)")
            rlist, _, _ = select.select([self._stdout_fd], [], [], rem)
            if not rlist:
                raise TimeoutError(f"runner response timed out after {timeout:.1f}s ({len(buf)}/{expected_bytes} bytes)")
            try:
                chunk = os.read(self._stdout_fd, expected_bytes - len(buf))
            except BlockingIOError:
                continue
            if not chunk:
                err_txt = ""
                if self.proc.stderr is not None:
                    try:
                        err_txt = self.proc.stderr.read().decode("utf-8", errors="replace")[-400:]
                    except Exception:
                        pass
                raise RuntimeError(f"runner EOF after {len(buf)}/{expected_bytes} bytes; stderr={err_txt!r}")
            buf.extend(chunk)

        dt = time.monotonic() - t0
        arr = np.frombuffer(buf, dtype="<f8").reshape(3, n, 3).copy()
        return arr, dt

    def close(self) -> int:
        try:
            if self.proc.stdin is not None and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            rc = self.proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        for pipe in (self.proc.stdout, self.proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except Exception:
                pass
        return rc


def _window_view(arr: np.ndarray, fs: int) -> np.ndarray:
    """Return shape (3*27, L, 3) float64 windows for a (3, 21*fs, 3) triplet."""
    L = 3 * fs // 2
    hop = L // 2
    # sliding_window_view on axis=1 produces (3, n_starts, 3, L)
    w = np.lib.stride_tricks.sliding_window_view(arr, L, axis=1)[:, ::hop, :, :]
    # Transpose to (3, 27, L, 3) and reshape to (81, L, 3)
    w = np.transpose(w, (0, 1, 3, 2))
    assert w.shape == (3, 27, L, 3), f"unexpected window shape {w.shape}"
    return w.reshape(81, L, 3)


def _compute_C(w: np.ndarray, fs: int) -> np.ndarray:
    """Exact C(X) per CONTRACT.md on batched windows (W, L, 3)."""
    L = w.shape[1]
    z = w - w.mean(axis=1, keepdims=True)
    k_lo = int(round(0.13 * fs))
    k_hi = int(round(0.30 * fs))
    best = np.zeros(w.shape[0], dtype=np.float64)
    for k in range(k_lo, k_hi + 1):
        val = np.sum(z[:, : L - k, :] * z[:, k:, :], axis=(1, 2)) / L
        best = np.maximum(best, val)
    return np.sqrt(best)


def _compute_P(w: np.ndarray, fs: int) -> np.ndarray:
    """Exact P(X) per CONTRACT.md on batched windows (W, L, 3)."""
    L = w.shape[1]
    M = min(256, L)
    # Transpose to (W, 3, L) so welch runs along axis=-1 exactly like kernels.get_psd_values(X.T, L, fs)
    w_t = np.transpose(w, (0, 2, 1))
    f, psd = welch(w_t, fs, nperseg=M)
    mask = (f >= 3.0) & (f <= 8.0)
    p = np.sqrt(np.maximum(psd[:, :, mask], 0.0) * (fs / M))
    return p.reshape(w.shape[0], -1)


class MetricAccumulator:
    def __init__(self) -> None:
        self.sum_E = 0.0
        self.cnt_E = 0
        self.sum_Q = 0.0
        self.cnt_Q = 0
        self.sum_D = 0.0
        self.sum_A = 0.0
        self.cnt_A = 0
        self.sum_C = 0.0
        self.cnt_C = 0
        self.sum_P = 0.0
        self.cnt_P = 0
        self.max_norm = 0.0
        self.nonfinite_count = 0
        self.norm_exceed_count = 0

    def update(self, ref: np.ndarray, pred: np.ndarray, fs: int) -> None:
        if not np.isfinite(pred).all():
            self.nonfinite_count += 1
            return
        norms = np.linalg.norm(pred, axis=-1)
        m_norm = float(np.max(norms))
        if m_norm > self.max_norm:
            self.max_norm = m_norm
        if m_norm > MAX_NORM:
            self.norm_exceed_count += 1

        wx = _window_view(ref, fs)
        wy = _window_view(pred, fs)

        # E: mean_i ||X[i] - Y[i]||_2 over all windows
        e_win = np.mean(np.linalg.norm(wx - wy, axis=-1), axis=1)
        self.sum_E += float(np.sum(e_win))
        self.cnt_E += len(e_win)

        # R(X), R(Y)
        rx = np.sqrt(np.mean(np.sum(wx * wx, axis=-1), axis=1))
        ry = np.sqrt(np.mean(np.sum(wy * wy, axis=-1), axis=1))

        # Q: logarithmic RMS error for R(X) <= 0.06
        q_mask = rx <= 0.06
        if np.any(q_mask):
            err = wy[q_mask] - wx[q_mask]
            rms = np.sqrt(np.mean(np.sum(err * err, axis=-1), axis=1))
            self.sum_Q += float(np.sum(20 * np.log10(1 + rms / .01)))
            self.cnt_Q += int(np.sum(q_mask))

        # A: |R(X) - R(Y)| for R(X) >= 0.18
        a_mask = rx >= 0.18
        if np.any(a_mask):
            # Component orthogonal to the instantaneous target. Cross product
            # weights phase errors at high signal levels most heavily.
            cross = np.cross(wx[a_mask], wy[a_mask])
            self.sum_D += float(np.sum(np.mean(np.linalg.norm(cross,axis=-1),axis=1)/rx[a_mask]))
            self.sum_A += float(np.sum(np.abs(rx[a_mask] - ry[a_mask])))
            self.cnt_A += int(np.sum(a_mask))

        # C: |C(X) - C(Y)| for 0.06 < R(X) < 0.18
        c_mask = (rx > 0.06) & (rx < 0.18)
        if np.any(c_mask):
            cx = _compute_C(wx[c_mask], fs)
            cy = _compute_C(wy[c_mask], fs)
            self.sum_C += float(np.sum(np.abs(cx - cy)))
            self.cnt_C += int(np.sum(c_mask))

        # P: ||P(X) - P(Y)||_2 over all windows
        px = _compute_P(wx, fs)
        py = _compute_P(wy, fs)
        p_win = np.linalg.norm(px - py, axis=1)
        self.sum_P += float(np.sum(p_win))
        self.cnt_P += len(p_win)

    def means(self) -> dict[str, float]:
        return {
            "E": self.sum_E / self.cnt_E if self.cnt_E else float("inf"),
            "Q": self.sum_Q / self.cnt_Q if self.cnt_Q else float("inf"),
            "D": self.sum_D / self.cnt_A if self.cnt_A else float("inf"),
            "A": self.sum_A / self.cnt_A if self.cnt_A else float("inf"),
            "C": self.sum_C / self.cnt_C if self.cnt_C else float("inf"),
            "P": self.sum_P / self.cnt_P if self.cnt_P else float("inf"),
        }

    def counts(self) -> dict[str, int]:
        return {"D": self.cnt_A, "E": self.cnt_E, "Q": self.cnt_Q, "A": self.cnt_A, "C": self.cnt_C, "P": self.cnt_P}


def _merge_acc(accs: list[MetricAccumulator]) -> MetricAccumulator:
    out = MetricAccumulator()
    for a in accs:
        out.sum_E += a.sum_E
        out.cnt_E += a.cnt_E
        out.sum_Q += a.sum_Q
        out.cnt_Q += a.cnt_Q
        out.sum_D += a.sum_D
        out.sum_A += a.sum_A
        out.cnt_A += a.cnt_A
        out.sum_C += a.sum_C
        out.cnt_C += a.cnt_C
        out.sum_P += a.sum_P
        out.cnt_P += a.cnt_P
        out.max_norm = max(out.max_norm, a.max_norm)
        out.nonfinite_count += a.nonfinite_count
        out.norm_exceed_count += a.norm_exceed_count
    return out


def main() -> int:
    t_start = time.monotonic()
    cases: list[dict] = []
    families_summary: dict[str, dict] = {}

    # 1. File integrity, smoke test, and full-length integration probe
    cases.extend(_check_integrity())
    cases.append(_run_smoke_check())
    cases.extend(_run_integration_probe())

    integrity_ok = all(c["passed"] for c in cases)

    # 2. Boundary/stability, determinism/statelessness, and 4x256 scored regimes in single runner process
    runner_fatal = None
    regime_accs: dict[str, MetricAccumulator] = {r.key: MetricAccumulator() for r in REGIMES}
    max_call_sec = 0.0
    replay_samples: list[tuple[str, int, np.ndarray, np.ndarray]] = []

    if integrity_ok:
        client = None
        try:
            client = RunnerClient()

            # 2a. Boundary and stability checks
            for b_name, b_fs, b_raw in generate_boundary_cases():
                try:
                    pred, dt = client.call(b_raw, b_fs)
                    max_call_sec = max(max_call_sec, dt)
                    finite = bool(np.isfinite(pred).all())
                    mn = float(np.max(np.linalg.norm(pred, axis=-1))) if finite else float("inf")
                    ok = finite and (pred.shape == b_raw.shape) and (mn <= MAX_NORM)
                    cases.append({
                        "family": "boundary_and_stability",
                        "name": f"boundary_{b_name}",
                        "passed": ok,
                        "detail": f"dt={dt:.3f}s, finite={finite}, max_norm={mn:.6f}",
                    })
                except Exception as exc:
                    cases.append({
                        "family": "boundary_and_stability",
                        "name": f"boundary_{b_name}",
                        "passed": False,
                        "detail": f"error: {exc}",
                    })
                    raise

            # 2b. Interleaved scored evaluation across 4 regimes x 256 triplets (128 at each rate)
            # Interleaving ensures the runner cannot exploit call ordering or regime grouping!
            for idx in range(TRIPLETS_PER_REGIME):
                fs = 100 if (idx % 2 == 0) else 200
                for r_idx, spec in enumerate(REGIMES):
                    raw, ref = generate_triplet(r_idx, idx, fs)
                    pred, dt = client.call(raw, fs)
                    max_call_sec = max(max_call_sec, dt)
                    regime_accs[spec.key].update(ref, pred, fs)
                    # Save 4 triplets (one per regime, both rates) for later replay/statelessness check
                    if (idx == 0 and r_idx in (0, 2)) or (idx == 1 and r_idx in (1, 3)):
                        replay_samples.append((f"{spec.key}_i{idx}_{fs}hz", fs, raw, pred.copy()))

            # 2c. Same-process replay check (after many intervening subjects)
            for tag, fs, raw, orig_pred in replay_samples:
                rep_pred, dt = client.call(raw, fs)
                max_call_sec = max(max_call_sec, dt)
                max_diff = float(np.max(np.abs(rep_pred - orig_pred)))
                cases.append({
                    "family": "determinism_and_statelessness",
                    "name": f"same_process_replay_{tag}",
                    "passed": bool(np.isfinite(max_diff) and max_diff <= REPLAY_TOL),
                    "detail": f"max_abs_diff={max_diff:.3e} (limit {REPLAY_TOL:.1e})",
                })

            rc = client.close()
            if rc != 0:
                runner_fatal = f"main runner exited with code {rc}"

            # 2d. Fresh-process replay check
            fresh_client = RunnerClient()
            try:
                for tag, fs, raw, orig_pred in replay_samples:
                    rep_pred, dt = fresh_client.call(raw, fs)
                    max_call_sec = max(max_call_sec, dt)
                    max_diff = float(np.max(np.abs(rep_pred - orig_pred)))
                    cases.append({
                        "family": "determinism_and_statelessness",
                        "name": f"fresh_process_replay_{tag}",
                        "passed": bool(np.isfinite(max_diff) and max_diff <= REPLAY_TOL),
                        "detail": f"max_abs_diff={max_diff:.3e} (limit {REPLAY_TOL:.1e})",
                    })
            finally:
                frc = fresh_client.close()
                if frc != 0 and runner_fatal is None:
                    runner_fatal = f"fresh replay runner exited with code {frc}"

        except Exception as exc:
            runner_fatal = str(exc)
            if client is not None:
                try:
                    client.proc.kill()
                    client.close()
                except Exception:
                    pass
    else:
        runner_fatal = "skipped_due_to_integrity_or_integration_failure"

    if runner_fatal is not None:
        cases.append({
            "family": "pooled_and_resource_budget",
            "name": "runner_execution_healthy",
            "passed": False,
            "detail": runner_fatal,
        })
    else:
        # 3. Evaluate all 4 regimes + pooled 30 limits independently (inclusive, no rounding)
        for r_idx, spec in enumerate(REGIMES):
            acc = regime_accs[spec.key]
            fam_name = f"regime_{r_idx + 1}_{spec.key}"
            means = acc.means()
            cnts = acc.counts()
            lim = LIMITS[spec.key]

            cases.append({
                "family": fam_name,
                "name": f"{spec.key}_valid_and_in_range",
                "passed": (acc.nonfinite_count == 0) and (acc.norm_exceed_count == 0),
                "detail": f"nonfinite={acc.nonfinite_count}, norm_exceed={acc.norm_exceed_count}, max_norm={acc.max_norm:.6f}",
            })
            for m in ("E", "Q", "A", "C", "P", "D"):
                val = means[m]
                thr = lim[m]
                passed = bool(np.isfinite(val) and (val <= thr) and cnts[m] > 0)
                headroom_pct = ((thr - val) / thr * 100.0) if (np.isfinite(val) and thr > 0) else -999.0
                cases.append({
                    "family": fam_name,
                    "name": f"{spec.key}_{m}",
                    "passed": passed,
                    "value": val,
                    "limit": thr,
                    "windows": cnts[m],
                    "headroom_pct": round(headroom_pct, 2),
                    "detail": f"{val:.6f} <= {thr:.5f} (n={cnts[m]}, headroom={headroom_pct:.2f}%)",
                })

        pooled = _merge_acc([regime_accs[r.key] for r in REGIMES])
        p_means = pooled.means()
        p_cnts = pooled.counts()
        p_lim = LIMITS["pooled"]
        for m in ("E", "Q", "A", "C", "P", "D"):
            val = p_means[m]
            thr = p_lim[m]
            passed = bool(np.isfinite(val) and (val <= thr) and p_cnts[m] > 0)
            headroom_pct = ((thr - val) / thr * 100.0) if (np.isfinite(val) and thr > 0) else -999.0
            cases.append({
                "family": "pooled_and_resource_budget",
                "name": f"pooled_{m}",
                "passed": passed,
                "value": val,
                "limit": thr,
                "windows": p_cnts[m],
                "headroom_pct": round(headroom_pct, 2),
                "detail": f"{val:.6f} <= {thr:.5f} (n={p_cnts[m]}, headroom={headroom_pct:.2f}%)",
            })

    # 4. Peak RSS check (self + largest reaped child <= 304 MiB)
    self_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    child_rss_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    total_rss_mib = self_rss_mib + child_rss_mib
    cases.append({
        "family": "pooled_and_resource_budget",
        "name": "peak_memory_budget",
        "passed": total_rss_mib <= PEAK_MEM_MIB_LIMIT,
        "value": round(total_rss_mib, 2),
        "limit": PEAK_MEM_MIB_LIMIT,
        "detail": f"self={self_rss_mib:.2f} MiB + max_child={child_rss_mib:.2f} MiB = {total_rss_mib:.2f} MiB <= {PEAK_MEM_MIB_LIMIT:.1f} MiB",
    })

    # Aggregate family summaries
    for c in cases:
        fam = c["family"]
        if fam not in families_summary:
            families_summary[fam] = {"total": 0, "pass": 0, "fail": 0}
        families_summary[fam]["total"] += 1
        if c["passed"]:
            families_summary[fam]["pass"] += 1
        else:
            families_summary[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    elapsed = time.monotonic() - t_start

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "max_call_sec": round(max_call_sec, 4),
        "memory_mib": {
            "self": round(self_rss_mib, 2),
            "max_child": round(child_rss_mib, 2),
            "combined": round(total_rss_mib, 2),
            "limit": PEAK_MEM_MIB_LIMIT,
        },
        "families": families_summary,
        "cases": cases,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"[verifier] reward={reward:.1f} pass={n_pass}/{total} "
        f"elapsed={elapsed:.2f}s rss={total_rss_mib:.1f}/{PEAK_MEM_MIB_LIMIT:.0f}MiB"
    )
    for fam, st in families_summary.items():
        print(f"  - {fam}: {st['pass']}/{st['total']} passed")
    if n_fail > 0:
        for c in cases:
            if not c["passed"]:
                print(f"  FAIL [{c['family']}] {c['name']}: {c['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
