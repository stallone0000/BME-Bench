"""Independent blind verifier for follow-up knee MRI alternative reconstruction.

Evaluates /workspace/method.py freshly in clean isolated subprocesses across 9
mandatory verification families and writes /logs/verifier/results.json and
/logs/verifier/reward.txt.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suite_gen import (
    HARD_MAX_DISP,
    HARD_MAX_RES,
    LIMITS,
    METRICS,
    generate_boundary_cases,
    generate_main_suite,
    score_slice_double,
)

EXPECTED_SHA256 = {
    "engine.py": "5b923f2c1973a20bcfd81353cecd9da6d064f97e82e61d765b5c8e21dce99f2f",
    "physics.py": "8d54cec5c8ea0ae9aea262c1032c099ffced70e44fb32190559738cee1a7c494",
}

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
MAX_RSS_MB = 3072.0  # 3 GiB total budget


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cgroup_peak_mb() -> tuple[float | None, str]:
    """Read container peak memory in MiB from cgroup v2 or v1, if available."""
    for path, source in (
        ("/sys/fs/cgroup/memory.peak", "cgroup_v2_peak"),
        ("/sys/fs/cgroup/memory/memory.max_usage_in_bytes", "cgroup_v1_peak"),
    ):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if raw and raw != "max":
                return int(raw) / (1024.0 * 1024.0), source
        except (OSError, ValueError):
            continue
    return None, "none"


def read_cgroup_current_mb() -> float | None:
    """Read current container memory usage in MiB from cgroup v2 or v1."""
    for path in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if raw:
                return int(raw) / (1024.0 * 1024.0)
        except (OSError, ValueError):
            continue
    return None


def read_self_smaps_mb() -> tuple[float | None, float | None]:
    """Read PSS and Shared_Clean in MiB for the current process."""
    pss_kb = None
    shared_clean_kb = None
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    pss_kb = int(line.split()[1])
                elif line.startswith("Shared_Clean:"):
                    shared_clean_kb = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return (
        pss_kb / 1024.0 if pss_kb is not None else None,
        shared_clean_kb / 1024.0 if shared_clean_kb is not None else None,
    )


class CgroupMemoryMonitor:
    """Tracks actual container peak memory during verification without double-counting shared pages."""

    def __init__(self, interval_sec: float = 0.05) -> None:
        self.interval_sec = interval_sec
        self.peak_before_mb, self.cgroup_source = read_cgroup_peak_mb()
        self.sampled_peak_mb: float | None = read_cgroup_current_mb()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.sampled_peak_mb is None:
            return
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        while not self._stop.wait(self.interval_sec):
            cur = read_cgroup_current_mb()
            if cur is not None and (self.sampled_peak_mb is None or cur > self.sampled_peak_mb):
                self.sampled_peak_mb = cur

    def stop_and_measure_mb(self, worker_results: list[dict]) -> tuple[float, str]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        cur = read_cgroup_current_mb()
        if cur is not None and (self.sampled_peak_mb is None or cur > self.sampled_peak_mb):
            self.sampled_peak_mb = cur

        peak_after_mb, source = read_cgroup_peak_mb()
        if peak_after_mb is not None:
            # If a pre-verification agent phase spiked the read-only lifetime memory.peak above
            # the verification budget and verification itself never reached that peak, report
            # the verification-window sampled cgroup peak instead of falsely penalizing the solver.
            if (
                self.peak_before_mb is not None
                and peak_after_mb == self.peak_before_mb
                and peak_after_mb > MAX_RSS_MB
                and self.sampled_peak_mb is not None
            ):
                return self.sampled_peak_mb, "cgroup_current_sampled_peak"
            return peak_after_mb, source

        # Non-container fallback: avoid triple-counting shared read-only libtorch pages.
        grader_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        grader_pss_mb, grader_shared_mb = read_self_smaps_mb()
        if worker_results:
            rss_vals = [float(r.get("peak_rss_mb", 0.0)) for r in worker_results]
            shared_vals = [float(r.get("shared_clean_mb") or 0.0) for r in worker_results]
            max_idx = max(range(len(rss_vals)), key=lambda i: rss_vals[i])
            total_mb = rss_vals[max_idx]
            for i, rss in enumerate(rss_vals):
                if i != max_idx:
                    total_mb += max(0.0, rss - shared_vals[i])
            grader_extra = (
                max(0.0, grader_rss_mb - grader_shared_mb)
                if grader_shared_mb is not None
                else (grader_pss_mb if grader_pss_mb is not None else grader_rss_mb)
            )
            return total_mb + grader_extra, "smaps_dedup_fallback"
        return (grader_pss_mb if grader_pss_mb is not None else grader_rss_mb), "smaps_self_fallback"


def run_worker_batch(
    clean_dir: str, cases: list[dict], work_tmp: str, tag: str, timeout_sec: float = 480.0
) -> dict:
    in_path = os.path.join(work_tmp, f"in_{tag}.pt")
    out_path = os.path.join(work_tmp, f"out_{tag}.pt")
    public_items = [
        {
            "prior": c["prior"],
            "kspace": c["kspace"],
            "maps": c["maps"],
            "mask": c["mask"],
            "boxes": c["boxes"],
        }
        for c in cases
    ]
    torch.save({"items": public_items}, in_path)

    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [sys.executable, WORKER_SCRIPT, clean_dir, in_path, out_path],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "unknown worker error").strip()
        raise RuntimeError(f"Worker[{tag}] failed (rc={proc.returncode}): {err[-600:]}")
    result = torch.load(out_path, map_location="cpu", weights_only=True)
    outputs = result["outputs"]
    if len(outputs) != len(cases):
        raise ValueError("Missing or extra image pairs")
    for case, uv in zip(cases, outputs):
        if (
            type(uv) is not torch.Tensor
            or uv.shape != (2, *case["prior"].shape)
            or uv.dtype != torch.complex64
            or not uv.isfinite().all()
        ):
            raise ValueError("Invalid reconstruction pair")
    return result


def unordered_pair_diff(uv1: torch.Tensor, uv2: torch.Tensor) -> float:
    a1, b1 = uv1[0], uv1[1]
    a2, b2 = uv2[0], uv2[1]
    d_same = max(float(torch.linalg.norm(a1 - a2)), float(torch.linalg.norm(b1 - b2)))
    d_swap = max(float(torch.linalg.norm(a1 - b2)), float(torch.linalg.norm(b1 - a2)))
    return min(d_same, d_swap)


def write_outputs(families: dict, cases_log: list[dict], extra: dict | None = None) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["pass"])
    failed = total - passed
    all_ok = total > 0 and failed == 0 and all(f["pass"] for f in families.values())

    report = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases_log,
    }
    if extra:
        report["meta"] = extra

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write("1.0\n" if all_ok else "0.0\n")


def main() -> int:
    t_start = time.perf_counter()
    families: dict[str, dict] = {}
    cases_log: list[dict] = []

    def record_case(family: str, name: str, ok: bool, detail: dict | str = "") -> None:
        cases_log.append({"family": family, "name": name, "pass": bool(ok), "detail": detail})

    # --- Family 1: Integrity and Anti-Bypass ---
    f1_ok = True
    method_path = os.path.join(WORKSPACE, "method.py")
    if not os.path.isfile(method_path):
        f1_ok = False
        record_case("F1_integrity_and_anti_bypass", "method_exists", False, "method.py missing")
    else:
        record_case("F1_integrity_and_anti_bypass", "method_exists", True, "found")

    for fname, exp_hash in EXPECTED_SHA256.items():
        fpath = os.path.join(WORKSPACE, fname)
        if not os.path.isfile(fpath):
            f1_ok = False
            record_case("F1_integrity_and_anti_bypass", f"sha256_{fname}", False, "missing")
        else:
            got = sha256_file(fpath)
            ok = got == exp_hash
            f1_ok = f1_ok and ok
            record_case(
                "F1_integrity_and_anti_bypass", f"sha256_{fname}", ok, got if ok else f"mismatch:{got}"
            )

    if not f1_ok:
        families["F1_integrity_and_anti_bypass"] = {"pass": False}
        write_outputs(families, cases_log, {"elapsed_sec": time.perf_counter() - t_start})
        return 0

    with tempfile.TemporaryDirectory(prefix="bme_verify_") as tmpdir:
        clean_dir = os.path.join(tmpdir, "clean_pkg")
        work_tmp = os.path.join(tmpdir, "io")
        os.makedirs(clean_dir)
        os.makedirs(work_tmp)
        shutil.copy2(os.path.join(WORKSPACE, "engine.py"), os.path.join(clean_dir, "engine.py"))
        shutil.copy2(os.path.join(WORKSPACE, "physics.py"), os.path.join(clean_dir, "physics.py"))
        shutil.copy2(method_path, os.path.join(clean_dir, "method.py"))

        main_suite = generate_main_suite()
        edge_cases = generate_boundary_cases()

        mem_monitor = CgroupMemoryMonitor()
        mem_monitor.start()

        # Run 192 main slices split across 2 isolated workers (1 Torch thread each, matching 2 CPUs)
        half = len(main_suite) // 2
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut0 = pool.submit(
                    run_worker_batch, clean_dir, main_suite[:half], work_tmp, "main0", 480.0
                )
                fut1 = pool.submit(
                    run_worker_batch, clean_dir, main_suite[half:], work_tmp, "main1", 480.0
                )
                res0 = fut0.result()
                res1 = fut1.result()
            main_outputs = res0["outputs"] + res1["outputs"]
            record_case(
                "F1_integrity_and_anti_bypass", "isolated_engine_execution", True, "clean_unpatched"
            )
            families["F1_integrity_and_anti_bypass"] = {"pass": True}
        except Exception as exc:
            mem_monitor.stop_and_measure_mb([])
            record_case("F1_integrity_and_anti_bypass", "isolated_engine_execution", False, str(exc))
            families["F1_integrity_and_anti_bypass"] = {"pass": False}
            write_outputs(families, cases_log, {"elapsed_sec": time.perf_counter() - t_start})
            return 0

        # --- Family 2: Determinism & Cross-Case Isolation ---
        probe_idx = [0, 39, 51, 88, 131, 169]
        probe_cases = [main_suite[i] for i in probe_idx]
        probe_rev = list(reversed(probe_cases))
        try:
            res_rev = run_worker_batch(clean_dir, probe_rev, work_tmp, "det_rev", 120.0)
            res_iso = run_worker_batch(clean_dir, [probe_cases[0]], work_tmp, "det_iso", 60.0)

            max_rev_diff = 0.0
            for k, idx in enumerate(probe_idx):
                uv_main = main_outputs[idx]
                uv_rev = res_rev["outputs"][len(probe_idx) - 1 - k]
                max_rev_diff = max(max_rev_diff, unordered_pair_diff(uv_main, uv_rev))
            iso_diff = unordered_pair_diff(main_outputs[probe_idx[0]], res_iso["outputs"][0])

            rev_ok = max_rev_diff <= 1e-4
            iso_ok = iso_diff <= 1e-4
            record_case(
                "F2_determinism_and_isolation",
                "order_invariance",
                rev_ok,
                {"max_diff": round(max_rev_diff, 7)},
            )
            record_case(
                "F2_determinism_and_isolation",
                "single_slice_isolation",
                iso_ok,
                {"diff": round(iso_diff, 7)},
            )
            families["F2_determinism_and_isolation"] = {"pass": rev_ok and iso_ok}
        except Exception as exc:
            record_case("F2_determinism_and_isolation", "determinism_check", False, str(exc))
            families["F2_determinism_and_isolation"] = {"pass": False}

        # --- Family 3: Boundary & Adversarial Edge Cases ---
        try:
            res_edge = run_worker_batch(clean_dir, edge_cases, work_tmp, "edge", 120.0)
            edge_ok_all = True
            for ec, uv in zip(edge_cases, res_edge["outputs"]):
                sc = score_slice_double(uv, ec)
                ok = sc["max_disp"] <= HARD_MAX_DISP and sc["max_res"] <= HARD_MAX_RES
                edge_ok_all = edge_ok_all and ok
                record_case(
                    "F3_boundary_and_adversarial_edge",
                    ec["slice_id"],
                    ok,
                    {
                        "max_disp": round(sc["max_disp"], 5),
                        "max_res": round(sc["max_res"], 5),
                        "detail": round(sc["detail"], 5),
                        "edge": round(sc["edge"], 5),
                        "spill": round(sc["spill"], 5),
                        "bracket": round(sc["bracket"], 5),
                        "residual": round(sc["residual"], 5),
                    },
                )
            families["F3_boundary_and_adversarial_edge"] = {"pass": edge_ok_all}
        except Exception as exc:
            record_case("F3_boundary_and_adversarial_edge", "edge_suite", False, str(exc))
            families["F3_boundary_and_adversarial_edge"] = {"pass": False}

        # --- Score all 192 main slices in double precision ---
        by_regime: dict[int, list[dict]] = {r: [] for r in range(1, 5)}
        max_disp_all = 0.0
        max_res_all = 0.0
        disp_viol = 0
        res_viol = 0

        for case, uv in zip(main_suite, main_outputs):
            sc = score_slice_double(uv, case)
            by_regime[case["regime"]].append(sc)
            max_disp_all = max(max_disp_all, sc["max_disp"])
            max_res_all = max(max_res_all, sc["max_res"])
            if sc["max_disp"] > HARD_MAX_DISP:
                disp_viol += 1
            if sc["max_res"] > HARD_MAX_RES:
                res_viol += 1

        # --- Family 4: Resource & Per-Image Hard Bounds ---
        peak_mem_mb, mem_source = mem_monitor.stop_and_measure_mb([res0, res1])
        mem_ok = peak_mem_mb <= MAX_RSS_MB
        disp_ok = disp_viol == 0 and max_disp_all <= HARD_MAX_DISP
        res_ok = res_viol == 0 and max_res_all <= HARD_MAX_RES
        record_case(
            "F4_resource_and_hard_bounds",
            "memory_budget_3gib",
            mem_ok,
            {"peak_mem_mb": round(peak_mem_mb, 1), "limit_mb": MAX_RSS_MB, "source": mem_source},
        )
        record_case(
            "F4_resource_and_hard_bounds",
            "hard_displacement",
            disp_ok,
            {"max_disp": max_disp_all, "violations": disp_viol},
        )
        record_case(
            "F4_resource_and_hard_bounds",
            "hard_residual",
            res_ok,
            {"max_res": max_res_all, "violations": res_viol},
        )
        families["F4_resource_and_hard_bounds"] = {"pass": mem_ok and disp_ok and res_ok}

        # Aggregate regime means
        metrics = METRICS
        reg_means = {
            rid: {m: float(np.mean([row[m] for row in by_regime[rid]])) for m in metrics}
            for rid in range(1, 5)
        }
        pooled = {m: float(np.mean([reg_means[rid][m] for rid in range(1, 5)])) for m in metrics}

        for rid, rm in reg_means.items():
            name = f"F{4 + rid}_regime_{rid}"
            lim = LIMITS[rid]
            ok = all(rm[m] <= lim[m] for m in metrics)
            record_case(name, f"regime_{rid:02d}", ok, rm)
            families[name] = {"pass": ok, "limits": lim}

        # Pooled equally over all four acquisition strata
        pool_lim = LIMITS["pool"]
        pool_ok = True
        for m in metrics:
            ok = pooled[m] <= pool_lim[m]
            pool_ok = pool_ok and ok
            record_case(
                "F9_pooled_sla",
                f"pooled_{m}",
                ok,
                {
                    "value": pooled[m],
                    "limit": pool_lim[m],
                    "headroom_pct": round((1.0 - pooled[m] / pool_lim[m]) * 100.0, 2),
                },
            )
        families["F9_pooled_sla"] = {
            "pass": pool_ok,
            "limits": pool_lim,
            "values": {m: pooled[m] for m in metrics},
        }

        elapsed_total = time.perf_counter() - t_start
        write_outputs(
            families,
            cases_log,
            {
                "elapsed_sec": round(elapsed_total, 2),
                "peak_mem_mb": round(peak_mem_mb, 1),
                "mem_source": mem_source,
                "max_disp": max_disp_all,
                "max_res": max_res_all,
                "pooled": {m: pooled[m] for m in metrics},
                "regimes": {str(r): {m: reg_means[r][m] for m in metrics} for r in range(1, 5)},
            },
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"grader_runtime": {"pass": False}},
                    "cases": [
                        {
                            "family": "grader_runtime",
                            "name": "fatal",
                            "pass": False,
                            "detail": f"{type(exc).__name__}: {exc}",
                        }
                    ],
                },
                f,
                indent=2,
            )
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
        sys.exit(0)
