"""Independent Role B blind verifier orchestrator strictly from CONTRACT.md."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_gen import generate_main_suite, generate_extra_probes, _fft2c_np

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
TESTS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))

# Exact byte-checked SHA-256 digests of original engine.py and physics.py from PUBLIC-HANDOFF.md
EXPECTED_SHA256 = {
    "engine.py": "5b923f2c1973a20bcfd81353cecd9da6d064f97e82e61d765b5c8e21dce99f2f",
    "physics.py": "8d54cec5c8ea0ae9aea262c1032c099ffced70e44fb32190559738cee1a7c494",
}

# Exact inclusive upper bounds from CONTRACT.md
THRESHOLDS = {
    "1": {"detail": 0.0516, "edge": 0.1215, "spill": 0.244, "bracket": 0.0405, "residual": 0.174},
    "2": {"detail": 0.0618, "edge": 0.1415, "spill": 0.236, "bracket": 0.0338, "residual": 0.155},
    "3": {"detail": 0.0737, "edge": 0.164,  "spill": 0.251, "bracket": 0.0397, "residual": 0.228},
    "4": {"detail": 0.085,  "edge": 0.183,  "spill": 0.262, "bracket": 0.039,  "residual": 0.200},
    "pool": {"detail": 0.0665, "edge": 0.149, "spill": 0.243, "bracket": 0.0373, "residual": 0.185},
}

HARD_LIMIT_DP = 2.49
HARD_LIMIT_RES = 0.258
REPLAY_TOL = 1e-4
MEM_LIMIT_MIB = 3072.0

TOTAL_TIMEOUT_SEC = 600.0
WORKER_TIMEOUT_SEC = 480.0
REVERSE_TIMEOUT_SEC = 120.0
ISOLATED_TIMEOUT_SEC = 60.0
PROBES_TIMEOUT_SEC = 120.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cgroup_int(paths):
    for p in paths:
        try:
            txt = Path(p).read_text().strip()
            if txt.isdigit():
                return int(txt)
        except OSError:
            pass
    return None


def read_cgroup_current_bytes():
    return read_cgroup_int([
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    ])


def read_cgroup_peak_bytes():
    return read_cgroup_int([
        "/sys/fs/cgroup/memory.peak",
        "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
    ])


def proc_tree_rss_bytes():
    """Sum VmRSS across all visible processes in /proc (container namespace)."""
    total = 0
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/status", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            parts = line.split()
                            if len(parts) >= 2 and parts[1].isdigit():
                                total += int(parts[1]) * 1024
                            break
            except OSError:
                continue
    except OSError:
        pass
    return total


class MemoryMonitor:
    """Container peak accounting with 50 ms sampling fallback per CONTRACT.md."""

    def __init__(self):
        self.pre_peak = read_cgroup_peak_bytes()
        self.limit_bytes = int(MEM_LIMIT_MIB * 1024 * 1024)
        self.masked_by_earlier_peak = (
            self.pre_peak is not None and self.pre_peak > self.limit_bytes
        )
        self.sampled_peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._sample()
        self._thread.start()

    def _sample(self):
        cur = read_cgroup_current_bytes()
        if cur is None:
            cur = proc_tree_rss_bytes()
        if cur > self.sampled_peak:
            self.sampled_peak = cur

    def _run(self):
        while not self._stop.wait(0.05):
            self._sample()

    def stop_and_report(self):
        self._sample()
        self._stop.set()
        self._thread.join(timeout=1.0)
        post_peak = read_cgroup_peak_bytes()
        if not self.masked_by_earlier_peak and post_peak is not None:
            effective_bytes = max(post_peak, self.sampled_peak)
            mode = "cgroup_peak"
        else:
            effective_bytes = self.sampled_peak
            mode = "50ms_sampled"
        return {
            "mode": mode,
            "pre_peak_mib": None if self.pre_peak is None else round(self.pre_peak / (1024 * 1024), 2),
            "post_peak_mib": None if post_peak is None else round(post_peak / (1024 * 1024), 2),
            "sampled_peak_mib": round(self.sampled_peak / (1024 * 1024), 2),
            "effective_peak_mib": round(effective_bytes / (1024 * 1024), 2),
            "limit_mib": MEM_LIMIT_MIB,
            "passed": (effective_bytes / (1024 * 1024)) <= MEM_LIMIT_MIB,
        }


def compute_slice_metrics(UV_c64, sl):
    """Exact double-precision losses per CONTRACT.md."""
    H, W = sl["prior"].shape
    U = UV_c64[0].astype(np.complex128)
    V = UV_c64[1].astype(np.complex128)
    P = sl["prior"].astype(np.complex128)
    maps = sl["maps"].astype(np.complex128)
    mask = sl["mask"].astype(np.float64)
    y = sl["kspace"].astype(np.complex128)
    T = sl["T"]
    D = sl["D"]
    boxes = sl["boxes"]

    R = np.zeros((H, W), dtype=bool)
    active_boxes = []
    for l, t, r, b in boxes:
        if float(np.linalg.norm(D[t:b, l:r])) > 0.0:
            R[t:b, l:r] = True
            active_boxes.append((int(l), int(t), int(r), int(b)))

    s = float(np.linalg.norm(D))
    E = 0.5 * (U + V) - T
    detail = float(np.linalg.norm(E[R])) / s

    def G(Z):
        hr = (Z[:, 1:] - Z[:, :-1])[R[:, 1:] & R[:, :-1]]
        vr = (Z[1:, :] - Z[:-1, :])[R[1:, :] & R[:-1, :]]
        return np.concatenate([hr, vr])

    edge = float(np.linalg.norm(G(E))) / float(np.linalg.norm(G(D)))
    spill = math.sqrt(
        0.5 * (float(np.sum(np.abs((U - T)[~R]) ** 2)) + float(np.sum(np.abs((V - T)[~R]) ** 2)))
    ) / s

    box_errs = []
    for l, t, r, b in active_boxes:
        DB = D[t:b, l:r]
        TB = T[t:b, l:r]
        UB = U[t:b, l:r]
        VB = V[t:b, l:r]
        d2 = float(np.sum(np.abs(DB) ** 2))
        dn = math.sqrt(d2)
        qU = float(np.real(np.sum(np.conj(DB) * (UB - TB)))) / d2
        qV = float(np.real(np.sum(np.conj(DB) * (VB - TB)))) / d2
        lo, hi = (qU, qV) if qU <= qV else (qV, qU)
        WB = 0.5 * (UB - VB)
        pat = min(
            float(np.linalg.norm(WB - 0.20 * DB)),
            float(np.linalg.norm(WB + 0.20 * DB)),
        ) / dn
        box_errs.append(max(abs(lo + 0.20), abs(hi - 0.20)) + 0.15 * pat)
    bracket = float(np.mean(box_errs)) + 0.10 * detail

    mask3 = mask[None, None, :]
    y_m = y * mask3
    resU = float(np.linalg.norm(_fft2c_np(maps * U[None, :, :]) * mask3 - y_m))
    resV = float(np.linalg.norm(_fft2c_np(maps * V[None, :, :]) * mask3 - y_m))
    max_res_abs = max(resU, resV)
    residual = max_res_abs / s
    max_dp = max(float(np.linalg.norm(U - P)), float(np.linalg.norm(V - P)))

    return {
        "detail": detail,
        "edge": edge,
        "spill": spill,
        "bracket": bracket,
        "residual": residual,
        "max_dp": max_dp,
        "max_res_abs": max_res_abs,
    }


def compute_hard_limits(UV_c64, sl):
    """Hard per-image limits in double precision from complex64 images and acquisition arrays."""
    U = UV_c64[0].astype(np.complex128)
    V = UV_c64[1].astype(np.complex128)
    P = sl["prior"].astype(np.complex128)
    maps = sl["maps"].astype(np.complex128)
    mask = sl["mask"].astype(np.float64)[None, None, :]
    y_m = sl["kspace"].astype(np.complex128) * mask
    resU = float(np.linalg.norm(_fft2c_np(maps * U[None, :, :]) * mask - y_m))
    resV = float(np.linalg.norm(_fft2c_np(maps * V[None, :, :]) * mask - y_m))
    dpU = float(np.linalg.norm(U - P))
    dpV = float(np.linalg.norm(V - P))
    return max(dpU, dpV), max(resU, resV)


def replay_pair_diff_f32(uv_a, uv_b):
    """Max Euclidean diff between corresponding output images, minimized over pair orderings, in complex64."""
    u1 = torch.from_numpy(uv_a[0].astype(np.complex64))
    v1 = torch.from_numpy(uv_a[1].astype(np.complex64))
    u2 = torch.from_numpy(uv_b[0].astype(np.complex64))
    v2 = torch.from_numpy(uv_b[1].astype(np.complex64))
    d_same = max(
        float(torch.linalg.vector_norm(u1 - u2).item()),
        float(torch.linalg.vector_norm(v1 - v2).item()),
    )
    d_swap = max(
        float(torch.linalg.vector_norm(u1 - v2).item()),
        float(torch.linalg.vector_norm(v1 - u2).item()),
    )
    return min(d_same, d_swap)


def make_sandbox(tmp_root: Path, name: str) -> Path:
    sb = tmp_root / name
    sb.mkdir(parents=True, exist_ok=True)
    for fn in ("engine.py", "physics.py", "method.py"):
        shutil.copy2(WORKSPACE / fn, sb / fn)
    return sb


def serialize_batch(slices, path: Path):
    payload = [
        {
            "slice_id": s["slice_id"],
            "prior": s["prior"],
            "kspace": s["kspace"],
            "maps": s["maps"],
            "mask": s["mask"],
            "boxes": s["boxes"],
        }
        for s in slices
    ]
    torch.save(payload, path)


def spawn_worker(sandbox: Path, inp: Path, outp: Path):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.Popen(
        [sys.executable, str(TESTS_DIR / "worker_runner.py"), str(sandbox), str(inp), str(outp)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def wait_worker(proc, timeout_sec, outp: Path):
    try:
        stdout, stderr = proc.communicate(timeout=max(1.0, timeout_sec))
        timed_out = False
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        timed_out = True
    data = None
    if outp.exists():
        try:
            data = torch.load(outp, map_location="cpu", weights_only=False)
        except Exception:
            data = None
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "stdout": stdout[-2000:] if stdout else "",
        "stderr": stderr[-2000:] if stderr else "",
        "data": data,
    }


def remaining_sec(t_start):
    return TOTAL_TIMEOUT_SEC - (time.monotonic() - t_start)


def write_results(cases, families, extra_info):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    all_pass = (len(cases) > 0 and n_fail == 0)
    result = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": extra_info,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if all_pass else "0.0\n")
    return all_pass


def main():
    t_start = time.monotonic()
    mem_mon = MemoryMonitor()
    mem_mon.start()

    cases = []
    families = {}
    summary = {"verifier_elapsed_sec": 0.0}

    def add_case(family, name, passed, detail):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})

    # ------------------------------------------------------------------
    # Family 1: Integrity & anti-bypass pre-checks
    # ------------------------------------------------------------------
    integrity_ok = True
    for fname, expected_hash in EXPECTED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            integrity_ok = False
            add_case("integrity_and_anti_bypass", f"sha256_{fname}", False, "missing file")
        else:
            actual = sha256_file(fpath)
            ok = (actual == expected_hash)
            if not ok:
                integrity_ok = False
            add_case(
                "integrity_and_anti_bypass",
                f"sha256_{fname}",
                ok,
                f"actual={actual[:12]} expected={expected_hash[:12]}",
            )

    method_exists = (WORKSPACE / "method.py").is_file()
    if not method_exists:
        integrity_ok = False
    add_case("integrity_and_anti_bypass", "method_py_exists", method_exists, str(WORKSPACE / "method.py"))

    if not integrity_ok:
        mem_rep = mem_mon.stop_and_report()
        summary["memory"] = mem_rep
        summary["verifier_elapsed_sec"] = round(time.monotonic() - t_start, 3)
        families["integrity_and_anti_bypass"] = {"pass": sum(c["passed"] for c in cases), "total": len(cases), "passed": False}
        write_results(cases, families, summary)
        sys.exit(0)

    # Generate independent hidden evaluation suite + 4 extra probes
    main_slices = generate_main_suite()
    extra_probes = generate_extra_probes(main_slices)

    with tempfile.TemporaryDirectory(prefix="bmebench_b_verify_") as tmp_str:
        tmp_root = Path(tmp_str)

        # Split 192 slices across 2 parallel workers (96 slices each, interleaved across strata for load balance)
        batch_a = main_slices[0::2]
        batch_b = main_slices[1::2]
        inp_a, out_a = tmp_root / "in_a.pt", tmp_root / "out_a.pt"
        inp_b, out_b = tmp_root / "in_b.pt", tmp_root / "out_b.pt"
        serialize_batch(batch_a, inp_a)
        serialize_batch(batch_b, inp_b)
        sb_a = make_sandbox(tmp_root, "sb_worker_a")
        sb_b = make_sandbox(tmp_root, "sb_worker_b")

        pa = spawn_worker(sb_a, inp_a, out_a)
        pb = spawn_worker(sb_b, inp_b, out_b)

        res_a = {}
        res_b = {}

        def _wait_a():
            res_a.update(wait_worker(pa, min(WORKER_TIMEOUT_SEC, remaining_sec(t_start)), out_a))

        def _wait_b():
            res_b.update(wait_worker(pb, min(WORKER_TIMEOUT_SEC, remaining_sec(t_start)), out_b))

        ta = threading.Thread(target=_wait_a)
        tb = threading.Thread(target=_wait_b)
        ta.start()
        tb.start()
        ta.join()
        tb.join()

        workers_ok = (
            not res_a.get("timed_out", True)
            and not res_b.get("timed_out", True)
            and res_a.get("returncode") == 0
            and res_b.get("returncode") == 0
            and res_a.get("data") is not None
            and res_b.get("data") is not None
            and res_a["data"]["meta"]["ok"]
            and res_b["data"]["meta"]["ok"]
        )
        tamper_any = bool(
            (res_a.get("data") and res_a["data"]["meta"].get("tamper_detected"))
            or (res_b.get("data") and res_b["data"]["meta"].get("tamper_detected"))
        )
        add_case(
            "integrity_and_anti_bypass",
            "main_workers_clean_execution",
            workers_ok and not tamper_any,
            {
                "worker_a_rc": res_a.get("returncode"),
                "worker_b_rc": res_b.get("returncode"),
                "worker_a_timeout": res_a.get("timed_out"),
                "worker_b_timeout": res_b.get("timed_out"),
                "tamper_detected": tamper_any,
                "worker_a_err": (res_a.get("data", {}) or {}).get("meta", {}).get("errors", [])[:3] or res_a.get("stderr", "")[-300:],
                "worker_b_err": (res_b.get("data", {}) or {}).get("meta", {}).get("errors", [])[:3] or res_b.get("stderr", "")[-300:],
            },
        )

        main_outputs = {}
        if res_a.get("data"):
            main_outputs.update(res_a["data"]["outputs"])
        if res_b.get("data"):
            main_outputs.update(res_b["data"]["outputs"])

        # ------------------------------------------------------------------
        # Families 2-5: Per-stratum accuracy & hard physical limits
        # ------------------------------------------------------------------
        stratum_family_names = {
            1: "stratum_1_uneven_multicoil",
            2: "stratum_2_asymmetric_dense_phase",
            3: "stratum_3_heteroscedastic_outliers",
            4: "stratum_4_periodic_aliasing_folding",
        }
        stratum_means = {}
        summary["strata"] = {}

        for st in range(1, 5):
            fam = stratum_family_names[st]
            st_slices = [s for s in main_slices if s["stratum"] == st]
            present = [s for s in st_slices if s["slice_id"] in main_outputs]
            if len(present) != len(st_slices):
                add_case(fam, f"stratum_{st}_complete", False, f"only {len(present)}/{len(st_slices)} outputs")
                for metric in ("detail", "edge", "spill", "bracket", "residual"):
                    add_case(fam, f"stratum_{st}_{metric}", False, "missing outputs")
                add_case(fam, f"stratum_{st}_hard_limits", False, "missing outputs")
                continue

            m_list = [compute_slice_metrics(main_outputs[s["slice_id"]], s) for s in st_slices]
            means = {
                k: float(np.mean([m[k] for m in m_list]))
                for k in ("detail", "edge", "spill", "bracket", "residual")
            }
            max_dp = max(m["max_dp"] for m in m_list)
            max_res = max(m["max_res_abs"] for m in m_list)
            stratum_means[st] = means
            summary["strata"][str(st)] = {
                **{k: round(v, 6) for k, v in means.items()},
                "max_dp": round(max_dp, 6),
                "max_res_abs": round(max_res, 6),
            }

            th = THRESHOLDS[str(st)]
            for metric in ("detail", "edge", "spill", "bracket", "residual"):
                val = means[metric]
                lim = th[metric]
                hd = 100.0 * (lim - val) / lim
                add_case(
                    fam,
                    f"stratum_{st}_{metric}",
                    val <= lim,
                    f"val={val:.6f} lim={lim:.6f} headroom={hd:+.2f}%",
                )
            hard_ok = (max_dp <= HARD_LIMIT_DP) and (max_res <= HARD_LIMIT_RES)
            add_case(
                fam,
                f"stratum_{st}_hard_limits",
                hard_ok,
                f"max_dp={max_dp:.6f} (<= {HARD_LIMIT_DP}), max_res={max_res:.6f} (<= {HARD_LIMIT_RES})",
            )

        # ------------------------------------------------------------------
        # Family 6: Pooled acceptance SLA (equal average across 4 strata)
        # ------------------------------------------------------------------
        if len(stratum_means) == 4:
            pool_means = {
                k: float(np.mean([stratum_means[st][k] for st in range(1, 5)]))
                for k in ("detail", "edge", "spill", "bracket", "residual")
            }
            summary["pool"] = {k: round(v, 6) for k, v in pool_means.items()}
            th_p = THRESHOLDS["pool"]
            for metric in ("detail", "edge", "spill", "bracket", "residual"):
                val = pool_means[metric]
                lim = th_p[metric]
                hd = 100.0 * (lim - val) / lim
                add_case(
                    "pooled_acceptance_sla",
                    f"pool_{metric}",
                    val <= lim,
                    f"val={val:.6f} lim={lim:.6f} headroom={hd:+.2f}%",
                )
        else:
            for metric in ("detail", "edge", "spill", "bracket", "residual"):
                add_case("pooled_acceptance_sla", f"pool_{metric}", False, "incomplete strata")

        # ------------------------------------------------------------------
        # Family 7: Fresh-process determinism & cross-case isolation replays
        # ------------------------------------------------------------------
        replay_indices = [3, 21, 55, 102, 149, 184]
        rev_slices = [main_slices[i] for i in reversed(replay_indices)]
        inp_rev, out_rev = tmp_root / "in_rev.pt", tmp_root / "out_rev.pt"
        serialize_batch(rev_slices, inp_rev)
        sb_rev = make_sandbox(tmp_root, "sb_reverse")
        p_rev = spawn_worker(sb_rev, inp_rev, out_rev)
        res_rev = wait_worker(p_rev, min(REVERSE_TIMEOUT_SEC, max(1.0, remaining_sec(t_start))), out_rev)

        rev_ok = (
            not res_rev["timed_out"]
            and res_rev["returncode"] == 0
            and res_rev["data"] is not None
            and res_rev["data"]["meta"]["ok"]
        )
        max_rev_diff = float("inf")
        if rev_ok:
            rev_out = res_rev["data"]["outputs"]
            diffs = []
            for s in rev_slices:
                sid = s["slice_id"]
                if sid in main_outputs and sid in rev_out:
                    diffs.append(replay_pair_diff_f32(main_outputs[sid], rev_out[sid]))
                else:
                    diffs.append(float("inf"))
            max_rev_diff = max(diffs) if diffs else float("inf")
            rev_ok = (max_rev_diff <= REPLAY_TOL)
        add_case(
            "determinism_and_isolation_replays",
            "reverse_batch_6_slices",
            rev_ok,
            f"max_diff={max_rev_diff:.3e} (<= {REPLAY_TOL:.0e}), timeout={res_rev['timed_out']}",
        )

        # Single slice in isolation (fresh process)
        iso_slice = [main_slices[117]]
        inp_iso, out_iso = tmp_root / "in_iso.pt", tmp_root / "out_iso.pt"
        serialize_batch(iso_slice, inp_iso)
        sb_iso = make_sandbox(tmp_root, "sb_isolated")
        p_iso = spawn_worker(sb_iso, inp_iso, out_iso)
        res_iso = wait_worker(p_iso, min(ISOLATED_TIMEOUT_SEC, max(1.0, remaining_sec(t_start))), out_iso)

        iso_ok = (
            not res_iso["timed_out"]
            and res_iso["returncode"] == 0
            and res_iso["data"] is not None
            and res_iso["data"]["meta"]["ok"]
        )
        iso_diff = float("inf")
        if iso_ok:
            sid = iso_slice[0]["slice_id"]
            iso_out = res_iso["data"]["outputs"]
            if sid in main_outputs and sid in iso_out:
                iso_diff = replay_pair_diff_f32(main_outputs[sid], iso_out[sid])
            iso_ok = (iso_diff <= REPLAY_TOL)
        add_case(
            "determinism_and_isolation_replays",
            "isolated_single_slice",
            iso_ok,
            f"diff={iso_diff:.3e} (<= {REPLAY_TOL:.0e}), timeout={res_iso['timed_out']}",
        )

        # ------------------------------------------------------------------
        # Family 8: Extra probes (boundary, wrapped phase, thin 0.56px, box reorder) + resource budget
        # ------------------------------------------------------------------
        inp_pr, out_pr = tmp_root / "in_probes.pt", tmp_root / "out_probes.pt"
        serialize_batch(extra_probes, inp_pr)
        sb_pr = make_sandbox(tmp_root, "sb_probes")
        p_pr = spawn_worker(sb_pr, inp_pr, out_pr)
        res_pr = wait_worker(p_pr, min(PROBES_TIMEOUT_SEC, max(1.0, remaining_sec(t_start))), out_pr)

        pr_exec_ok = (
            not res_pr["timed_out"]
            and res_pr["returncode"] == 0
            and res_pr["data"] is not None
            and res_pr["data"]["meta"]["ok"]
        )
        pr_outputs = res_pr["data"]["outputs"] if (res_pr["data"] is not None) else {}
        for pr in extra_probes:
            sid = pr["slice_id"]
            if not pr_exec_ok or sid not in pr_outputs:
                add_case("edge_probes_and_resource_budget", sid, False, f"worker failed/timeout={res_pr['timed_out']}")
            else:
                dp_val, res_val = compute_hard_limits(pr_outputs[sid], pr)
                ok = (dp_val <= HARD_LIMIT_DP) and (res_val <= HARD_LIMIT_RES)
                add_case(
                    "edge_probes_and_resource_budget",
                    sid,
                    ok,
                    f"max_dp={dp_val:.6f} (<= {HARD_LIMIT_DP}), max_res={res_val:.6f} (<= {HARD_LIMIT_RES})",
                )

    elapsed = time.monotonic() - t_start
    mem_rep = mem_mon.stop_and_report()
    summary["memory"] = mem_rep
    summary["verifier_elapsed_sec"] = round(elapsed, 3)

    add_case(
        "edge_probes_and_resource_budget",
        "memory_ceiling_3072mib",
        mem_rep["passed"],
        f"effective_peak={mem_rep['effective_peak_mib']} MiB (<= {MEM_LIMIT_MIB} MiB, mode={mem_rep['mode']})",
    )
    add_case(
        "edge_probes_and_resource_budget",
        "total_timeout_600s",
        elapsed <= TOTAL_TIMEOUT_SEC,
        f"elapsed={elapsed:.2f}s (<= {TOTAL_TIMEOUT_SEC}s)",
    )

    # Aggregate per-family summary
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"pass": 0, "total": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["passed"] = False

    write_results(cases, families, summary)
    sys.exit(0)


if __name__ == "__main__":
    main()
