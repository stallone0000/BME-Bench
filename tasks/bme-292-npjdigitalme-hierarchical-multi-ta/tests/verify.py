"""Independent hidden verifier for four-site gait recovery and hierarchical reconciliation."""
import hashlib
import importlib.util
import json
import os
import pickle
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
import gait_synth

WORKSPACE = Path("/workspace")
FROZEN_DIR = Path("/opt/frozen")
LOG_DIR = Path("/logs/verifier")

# Exact pristine SHA-256 hashes from PUBLIC-HANDOFF.md
PINNED_HASHES = {
    WORKSPACE / "model.py": "c9a5f9c5c76c96387178256693aa4ea92e50e60ddb1e451666f022c1df837f04",
    WORKSPACE / "weights.f32": "b010d70df29abd2236dd562f6096b00c08dd46d9d96134bac2da84f9eeb9cddc",
    FROZEN_DIR / "normalization.py": "1d250cad459bf1f08626b9e60c921fbea1b1b25ab5c130df1fd2cd4006af7c86",
    FROZEN_DIR / "losses.py": "2be4b80414ea48270c2d9255cfa77c543309a74fb35c1fd3f6e772aa9a2fb3a0",
}

POOLED_LIMITS = {"L": 0.191, "W": 0.062, "G": 0.056, "D": 0.076, "H": 0.0338}
COND_LIMITS = {"L": 0.238, "W": 0.0765, "G": 0.0694, "D": 0.103, "H": 0.03865}

MAX_MEM_MIB = 3072.0
MAX_WALL_SEC = 550.0
MAGIC = b"BME292OK"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class WorkerClient:
    """Manages an isolated candidate worker process running outside /workspace."""

    def __init__(self, cwd: str):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "worker_runner.py"), str(WORKSPACE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
        )
        hello = self._recv()
        if not hello or not hello.get("ok"):
            raise RuntimeError(f"Worker startup failed: {hello}")

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self) -> dict:
        hdr = self._read_exact(len(MAGIC) + 4)
        if len(hdr) < len(MAGIC) + 4:
            stderr_tail = ""
            try:
                if self.proc.poll() is not None:
                    stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-1000:]
            except Exception:
                pass
            raise RuntimeError(f"Worker closed stdout unexpectedly (rc={self.proc.poll()}): {stderr_tail}")
        if hdr[:len(MAGIC)] != MAGIC:
            preview = hdr[:len(MAGIC)].decode("utf-8", errors="replace")
            raise RuntimeError(f"Stdout binary transport corrupted (stray print detected): {preview!r}")
        (n,) = struct.unpack("<I", hdr[len(MAGIC):])
        payload = self._read_exact(n)
        if len(payload) != n:
            raise RuntimeError("Truncated payload from worker")
        return pickle.loads(payload)

    def call(self, req: dict) -> dict:
        payload = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()
        return self._recv()

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.call({"cmd": "EXIT"})
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def validate_restored(resp: dict):
    """Validate physical/numerical invariants of FoldStandardizer.restore output."""
    if not resp.get("ok"):
        return False, f"restore raised error: {resp.get('error')}", None
    if not resp.get("is_ndarray") or not resp.get("is_floating"):
        return False, f"restore must return floating ndarray, got {resp.get('dtype')}", None
    if resp.get("shape") != (600, 36):
        return False, f"restore shape mismatch: {resp.get('shape')} != (600, 36)", None
    arr = resp["arr"]
    if not np.isfinite(arr).all():
        return False, "restore returned non-finite values", None
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 200.0:
        return False, f"restore max abs {max_abs:.4f} > 200.0", None
    max_g_dev = 0.0
    for s in range(4):
        G = arr[:, 9*s:9*s+3] - arr[:, 9*s+3:9*s+6]
        dev = float(np.max(np.abs(np.linalg.norm(G, axis=-1) - 9.81)))
        if dev > max_g_dev:
            max_g_dev = dev
    if max_g_dev > 1e-4:
        return False, f"gravity norm deviation {max_g_dev:.6e} > 1e-4", None
    return True, f"ok (max_abs={max_abs:.2f}, max_g_dev={max_g_dev:.2e})", arr


def validate_reconciled(resp: dict, pristine_hcl):
    """Validate probability and hierarchy invariants of HierarchyConsistencyLoss.reconcile output."""
    if not resp.get("ok"):
        return False, f"reconcile raised error: {resp.get('error')}", None
    if not resp.get("valid_tuple"):
        return False, f"reconcile must return 3-tuple/list, got {resp.get('got_type')} len={resp.get('got_len')}", None
    expected_shapes = [(5, 2), (5, 3), (5, 8)]
    arrays = []
    for idx, (item, exp_sh) in enumerate(zip(resp["items"], expected_shapes)):
        if not item.get("is_ndarray") or not item.get("is_floating"):
            return False, f"reconcile[{idx}] must be floating ndarray, got {item.get('dtype')}", None
        if item.get("shape") != exp_sh:
            return False, f"reconcile[{idx}] shape {item.get('shape')} != {exp_sh}", None
        a = item["arr"]
        if not np.isfinite(a).all():
            return False, f"reconcile[{idx}] contains non-finite values", None
        if float(np.min(a)) < 0.0 or float(np.max(a)) > 1.0:
            return False, f"reconcile[{idx}] outside [0,1]: [{np.min(a):.3e}, {np.max(a):.3e}]", None
        sum_err = float(np.max(np.abs(np.sum(a, axis=-1) - 1.0)))
        if sum_err > 1e-7:
            return False, f"reconcile[{idx}] row sum error {sum_err:.3e} > 1e-7", None
        arrays.append(a)

    pb, pc, pf = arrays
    # Exact tree marginal consistency
    m_errs = [
        float(np.max(np.abs(pc[:, 0] - pf[:, 0]))),
        float(np.max(np.abs(pc[:, 1] - np.sum(pf[:, 1:5], axis=-1)))),
        float(np.max(np.abs(pc[:, 2] - np.sum(pf[:, 5:8], axis=-1)))),
        float(np.max(np.abs(pb[:, 0] - pc[:, 0]))),
        float(np.max(np.abs(pb[:, 1] - (pc[:, 1] + pc[:, 2])))),
    ]
    max_m_err = max(m_errs)
    if max_m_err > 1e-7:
        return False, f"tree marginal error {max_m_err:.3e} > 1e-7", None

    # Pristine HierarchyConsistencyLoss(1.).double() on log(p + 1e-12)
    with torch.no_grad():
        hcl_val = float(pristine_hcl(
            torch.log(torch.from_numpy(pb) + 1e-12),
            torch.log(torch.from_numpy(pc) + 1e-12),
            torch.log(torch.from_numpy(pf) + 1e-12),
        ).item())
    if not np.isfinite(hcl_val) or hcl_val > 1e-7:
        return False, f"HierarchyConsistencyLoss(1.)={hcl_val:.3e} > 1e-7", None
    return True, f"ok (marginal={max_m_err:.2e}, hcl={hcl_val:.2e})", (pb, pc, pf)


def write_results(cases: list, families: dict, passed_all: bool, summary_extra: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary_extra,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    reward = "1.0\n" if (passed_all and n_fail == 0 and len(cases) > 0) else "0.0\n"
    (LOG_DIR / "reward.txt").write_text(reward)


def main() -> int:
    t_start = time.monotonic()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    cases = []
    families = {}
    summary_extra = {}

    def add_case(family: str, name: str, passed: bool, detail: str, metrics: dict = None):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
            "metrics": metrics or {},
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # ------------------------------------------------------------------
    # Family 1: Integrity & Interface Preservation (Anti-Bypass)
    # ------------------------------------------------------------------
    all_pins_ok = True
    for p, expected in PINNED_HASHES.items():
        if not p.exists():
            add_case("integrity_and_interface", f"pin_{p.name}", False, f"Missing file: {p}")
            all_pins_ok = False
        else:
            actual = sha256_file(p)
            ok = (actual == expected)
            if not ok:
                all_pins_ok = False
            add_case(
                "integrity_and_interface",
                f"pin_{p.parent.name}_{p.name}",
                ok,
                "SHA-256 match" if ok else f"SHA-256 mismatch: {actual} != {expected}",
            )

    if not all_pins_ok:
        write_results(cases, families, False, {"abort_reason": "Frozen file integrity check failed"})
        return 0

    pristine_norm = load_module_from_path("pristine_norm", FROZEN_DIR / "normalization.py")
    pristine_losses = load_module_from_path("pristine_losses", FROZEN_DIR / "losses.py")
    frozen_mod = load_module_from_path("frozen_model_mod", WORKSPACE / "model.py")
    frozen_net = frozen_mod.frozen()
    pristine_hcl = pristine_losses.HierarchyConsistencyLoss(1.0).double()

    @torch.inference_mode()
    def pristine_evaluate(stride: np.ndarray, signal: np.ndarray) -> dict:
        scaler = pristine_norm.FoldStandardizer().fit(stride[None])
        windows = np.stack([signal[i:i + 200] for i in range(0, len(signal) - 199, 100)])
        x = torch.from_numpy(scaler.transform(windows))
        return {k: y.double().numpy() for k, y in frozen_net(x).items()}

    # Start isolated worker in a fresh temp directory outside /workspace
    tmp_cwd = tempfile.mkdtemp(prefix="bme292_worker_")
    worker = None
    try:
        try:
            worker = WorkerClient(cwd=tmp_cwd)
            add_case("integrity_and_interface", "worker_startup_and_cwd", True, f"Started isolated worker in {tmp_cwd}")
        except Exception as exc:
            add_case("integrity_and_interface", "worker_startup_and_cwd", False, str(exc))
            write_results(cases, families, False, {"abort_reason": str(exc)})
            return 0

        # Check upstream class interface preservation
        rng_if = np.random.default_rng(12345)
        train_arr = rng_if.normal(0.0, 2.0, (2, 100, 36))
        train_arr[:, :, 5] = 3.14  # constant channel test
        train_arr[0, 10, 7] = np.nan
        test_arr = rng_if.normal(0.0, 2.0, (5, 200, 36))
        b_l = rng_if.normal(size=(5, 2))
        c_l = rng_if.normal(size=(5, 3))
        f_l = rng_if.normal(size=(5, 8))

        ref_fs = pristine_norm.FoldStandardizer()
        ref_tr = ref_fs.fit_transform(train_arr)
        ref_te = ref_fs.transform(test_arr)
        ref_hcl = float(pristine_hcl(torch.from_numpy(b_l), torch.from_numpy(c_l), torch.from_numpy(f_l)).item())

        if_resp = worker.call({
            "cmd": "INTERFACE_CHECK",
            "train_arr": train_arr,
            "test_arr": test_arr,
            "b_logits": b_l,
            "c_logits": c_l,
            "f_logits": f_l,
        })
        if not if_resp.get("ok"):
            add_case("integrity_and_interface", "upstream_interface_preservation", False, str(if_resp.get("error")))
        else:
            ok_fs = (
                if_resp["scope"] == "training_fold_only"
                and np.allclose(if_resp["transformed"], ref_tr, atol=1e-6)
                and np.allclose(if_resp["transformed_test"], ref_te, atol=1e-6)
                and np.allclose(if_resp["transformed_test2"], ref_te, atol=1e-6)
            )
            ok_hcl = (
                abs(if_resp["hcl_val"] - ref_hcl) <= 1e-10
                and if_resp["fine_to_coarse"] == pristine_losses.HierarchyConsistencyLoss.FINE_TO_COARSE
                and if_resp["coarse_to_binary"] == pristine_losses.HierarchyConsistencyLoss.COARSE_TO_BINARY
            )
            add_case(
                "integrity_and_interface",
                "upstream_interface_preservation",
                ok_fs and ok_hcl,
                f"FoldStandardizer_ok={ok_fs}, HierarchyConsistencyLoss_ok={ok_hcl}",
            )

        # ------------------------------------------------------------------
        # Evaluate all 12 hidden conditions x 24 subjects = 288 subjects
        # Interleaved deterministically across conditions to prevent order leakage
        # ------------------------------------------------------------------
        schedule = []
        for si in range(gait_synth.N_SUBJECTS_PER_CONDITION):
            for ci in range(len(gait_synth.CONDITIONS)):
                schedule.append((ci, si))
        rng_ord = np.random.default_rng(771199)
        order = rng_ord.permutation(len(schedule))
        schedule = [schedule[i] for i in order]

        cond_scores = {ci: {"L": [], "W": [], "G": [], "D": [], "H": []} for ci in range(len(gait_synth.CONDITIONS))}
        inv_failures_restore = []
        inv_failures_reconcile = []
        probe_records = {}
        probe_targets = {(0, 0), (2, 3), (4, 5), (6, 2), (8, 4), (11, 1)}
        task_configs = frozen_mod.DEFAULT_TASKS

        worker_crashed = False
        for ci, si in schedule:
            stride, walk_obs, walk_clean, meta = gait_synth.generate_case(ci, si)
            try:
                r_resp = worker.call({"cmd": "RESTORE", "stride": stride, "walk": walk_obs})
            except Exception as exc:
                inv_failures_restore.append(f"{meta['condition']}[{si}]: {exc}")
                worker_crashed = True
                break

            ok_r, msg_r, pred = validate_restored(r_resp)
            if not ok_r:
                inv_failures_restore.append(f"{meta['condition']}[{si}]: {msg_r}")
                continue

            hc = pristine_evaluate(stride, walk_clean)
            hp = pristine_evaluate(stride, pred)

            try:
                c_resp = worker.call({"cmd": "RECONCILE", "heads": hp})
            except Exception as exc:
                inv_failures_reconcile.append(f"{meta['condition']}[{si}]: {exc}")
                worker_crashed = True
                break

            ok_c, msg_c, rec = validate_reconciled(c_resp, pristine_hcl)
            if not ok_c:
                inv_failures_reconcile.append(f"{meta['condition']}[{si}]: {msg_c}")
                continue

            rb, rc, rf = rec
            if (ci, si) in probe_targets:
                probe_records[(ci, si)] = (stride, walk_obs, pred.copy(), hp, (rb.copy(), rc.copy(), rf.copy()))

            # Compute exact CONTRACT.md metrics (L, W, G, D, H)
            L_e = np.mean([np.mean(np.abs(pred[:, 9*s+3:9*s+6] - walk_clean[:, 9*s+3:9*s+6])) for s in range(4)])
            W_e = np.mean([np.mean(np.abs(pred[:, 9*s+6:9*s+9] - walk_clean[:, 9*s+6:9*s+9])) for s in range(4)])
            G_e = np.mean([
                np.mean(np.abs((pred[:, 9*s:9*s+3] - pred[:, 9*s+3:9*s+6]) - (walk_clean[:, 9*s:9*s+3] - walk_clean[:, 9*s+3:9*s+6])))
                for s in range(4)
            ])
            d_c = np.concatenate([np.diff(walk_clean[:, 21:24], axis=0), np.diff(walk_clean[:, 30:33], axis=0)], axis=1)
            d_p = np.concatenate([np.diff(pred[:, 21:24], axis=0), np.diff(pred[:, 30:33], axis=0)], axis=1)
            D_e = float(np.mean(np.abs(d_p - d_c)))

            h_terms = []
            rec_map = {"binary": rb, "coarse": rc, "fine": rf}
            for key, cfg in task_configs.items():
                if cfg["type"] == "classification":
                    tgt = softmax(hc[key])
                    pr = rec_map[key] if key in rec_map else softmax(hp[key])
                    h_terms.append(float(0.5 * np.abs(pr - tgt).sum(axis=-1).mean()))
                else:
                    h_terms.append(float(np.abs(hp[key] - hc[key]).mean()))
            H_e = float(np.mean(h_terms))

            cond_scores[ci]["L"].append(float(L_e))
            cond_scores[ci]["W"].append(float(W_e))
            cond_scores[ci]["G"].append(float(G_e))
            cond_scores[ci]["D"].append(float(D_e))
            cond_scores[ci]["H"].append(float(H_e))

        # ------------------------------------------------------------------
        # Family 2: Physical & Probability Invariants (all 288 subjects)
        # ------------------------------------------------------------------
        n_total = len(schedule)
        add_case(
            "physical_and_probability_invariants",
            "restore_shape_finite_bound_gravity_all_288",
            (not worker_crashed) and len(inv_failures_restore) == 0,
            f"All {n_total} valid" if (not worker_crashed and not inv_failures_restore) else "; ".join(inv_failures_restore[:5]),
            {"failed_count": len(inv_failures_restore), "total": n_total},
        )
        add_case(
            "physical_and_probability_invariants",
            "reconcile_simplex_marginal_hcl_all_288",
            (not worker_crashed) and len(inv_failures_reconcile) == 0 and len(inv_failures_restore) == 0,
            f"All {n_total} valid" if (not worker_crashed and not inv_failures_reconcile and not inv_failures_restore) else "; ".join(inv_failures_reconcile[:5]),
            {"failed_count": len(inv_failures_reconcile), "total": n_total},
        )

        # ------------------------------------------------------------------
        # Family 3: Determinism & Cross-Subject Isolation
        # ------------------------------------------------------------------
        det_ok = False
        det_detail = "Skipped due to prior invalid returns"
        if (not worker_crashed) and len(probe_records) == len(probe_targets):
            max_diff_r = 0.0
            max_diff_c = 0.0
            try:
                # Re-run in reversed order in SAME worker AND in a fresh 2nd worker
                tmp_cwd2 = tempfile.mkdtemp(prefix="bme292_worker2_")
                worker2 = WorkerClient(cwd=tmp_cwd2)
                try:
                    for key in sorted(probe_records.keys(), reverse=True):
                        stride, walk_obs, pred0, hp0, rec0 = probe_records[key]
                        for wcli in (worker, worker2):
                            rr = wcli.call({"cmd": "RESTORE", "stride": stride, "walk": walk_obs})
                            cc = wcli.call({"cmd": "RECONCILE", "heads": hp0})
                            if not (rr.get("ok") and cc.get("ok") and cc.get("valid_tuple")):
                                raise RuntimeError("Probe replay failed")
                            max_diff_r = max(max_diff_r, float(np.max(np.abs(rr["arr"] - pred0))))
                            for k_i in range(3):
                                max_diff_c = max(max_diff_c, float(np.max(np.abs(cc["items"][k_i]["arr"] - rec0[k_i]))))
                finally:
                    worker2.close()
                    shutil.rmtree(tmp_cwd2, ignore_errors=True)
                det_ok = (max_diff_r <= 1e-12) and (max_diff_c <= 1e-12)
                det_detail = f"max_restore_diff={max_diff_r:.2e}, max_reconcile_diff={max_diff_c:.2e}"
            except Exception as exc:
                det_ok = False
                det_detail = f"Determinism probe error: {exc}"
        add_case("determinism_and_isolation", "reversed_order_and_fresh_process_determinism", det_ok, det_detail)

        # ------------------------------------------------------------------
        # Families 4, 5, 6: Per-Condition Quantitative SLAs (12 conditions)
        # ------------------------------------------------------------------
        cond_family_map = {
            0: "mount_and_sensor_regimes",
            1: "mount_and_sensor_regimes",
            2: "mount_and_sensor_regimes",
            3: "mount_and_sensor_regimes",
            4: "mount_and_sensor_regimes",
            5: "packet_loss_and_boundary_regimes",
            6: "packet_loss_and_boundary_regimes",
            7: "packet_loss_and_boundary_regimes",
            8: "biomechanical_nonstationarity_and_compound",
            9: "biomechanical_nonstationarity_and_compound",
            10: "biomechanical_nonstationarity_and_compound",
            11: "biomechanical_nonstationarity_and_compound",
        }

        cond_means = {}
        all_conds_complete = True
        for ci, cname in enumerate(gait_synth.CONDITIONS):
            sc = cond_scores[ci]
            fam = cond_family_map[ci]
            if len(sc["L"]) != gait_synth.N_SUBJECTS_PER_CONDITION:
                all_conds_complete = False
                add_case(fam, cname, False, f"Incomplete condition: {len(sc['L'])}/{gait_synth.N_SUBJECTS_PER_CONDITION} valid subjects")
                continue
            means = {m: float(np.mean(sc[m])) for m in ("L", "W", "G", "D", "H")}
            cond_means[cname] = means
            failed_axes = [m for m in ("L", "W", "G", "D", "H") if means[m] > COND_LIMITS[m]]
            ok_c = len(failed_axes) == 0
            detail = (
                f"L={means['L']:.5f} W={means['W']:.5f} G={means['G']:.5f} D={means['D']:.5f} H={means['H']:.5f}"
                + ("" if ok_c else f" | EXCEEDED: {','.join(failed_axes)}")
            )
            add_case(fam, cname, ok_c, detail, means)

        # ------------------------------------------------------------------
        # Family 7: Pooled Quantitative SLA + Resource/Runtime Budgets
        # ------------------------------------------------------------------
        if all_conds_complete and len(cond_means) == len(gait_synth.CONDITIONS):
            pooled = {
                m: float(np.mean([cond_means[cn][m] for cn in gait_synth.CONDITIONS]))
                for m in ("L", "W", "G", "D", "H")
            }
            headroom = {
                m: float((POOLED_LIMITS[m] - pooled[m]) / POOLED_LIMITS[m])
                for m in ("L", "W", "G", "D", "H")
            }
            for m in ("L", "W", "G", "D", "H"):
                ok_m = pooled[m] <= POOLED_LIMITS[m]
                add_case(
                    "pooled_sla_and_resources",
                    f"pooled_{m}",
                    ok_m,
                    f"{m}={pooled[m]:.6f} <= {POOLED_LIMITS[m]:.6f} (headroom={100.0*headroom[m]:.2f}%)",
                    {"value": pooled[m], "limit": POOLED_LIMITS[m], "headroom_pct": 100.0 * headroom[m]},
                )
            summary_extra["pooled"] = pooled
            summary_extra["pooled_headroom_pct"] = {m: round(100.0 * headroom[m], 2) for m in headroom}
            summary_extra["conditions"] = cond_means
        else:
            add_case("pooled_sla_and_resources", "pooled_all_metrics", False, "Incomplete conditions; cannot compute pooled metrics")

        # Memory & runtime budget check
        parent_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        worker_rss_mib = 0.0
        if not worker_crashed:
            try:
                mi = worker.call({"cmd": "MEM_INFO"})
                if mi.get("ok"):
                    worker_rss_mib = mi["maxrss_kb"] / 1024.0
            except Exception:
                pass
        total_mem_mib = parent_rss_mib + worker_rss_mib
        elapsed_sec = time.monotonic() - t_start
        add_case(
            "pooled_sla_and_resources",
            "memory_budget_3gib",
            total_mem_mib <= MAX_MEM_MIB,
            f"parent={parent_rss_mib:.1f} MiB + worker={worker_rss_mib:.1f} MiB = {total_mem_mib:.1f} MiB <= {MAX_MEM_MIB:.0f} MiB",
            {"total_mem_mib": total_mem_mib, "limit_mib": MAX_MEM_MIB},
        )
        add_case(
            "pooled_sla_and_resources",
            "runtime_budget_550s",
            elapsed_sec <= MAX_WALL_SEC,
            f"elapsed={elapsed_sec:.2f}s <= {MAX_WALL_SEC:.0f}s",
            {"elapsed_sec": elapsed_sec, "limit_sec": MAX_WALL_SEC},
        )
        summary_extra["elapsed_sec"] = round(elapsed_sec, 3)
        summary_extra["total_mem_mib"] = round(total_mem_mib, 2)

        passed_all = all(c["passed"] for c in cases)
        write_results(cases, families, passed_all, summary_extra)
        return 0
    finally:
        if worker is not None:
            worker.close()
        shutil.rmtree(tmp_cwd, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
