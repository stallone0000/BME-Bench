#!/usr/bin/env python3
"""Independent hidden verifier for streaming multi-tile Pair-HMM likelihood boundaries."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

WORKSPACE = Path("/workspace")
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path("/logs/verifier")
MAX_FILE_BYTES = 1048576
MEM_LIMIT_KIB = 3145728  # 3 GiB

AUDIT_REGEXES = [
    r'#\s*include\s*[<\"].*(fstream|filesystem|unistd|sys/|dlfcn|socket|netdb|arpa/|/|\.\.)',
    r'#\s*define\s+(align_partition|join|convert_DNA|copy_cache_boundaries|run_stream|main|cPH2PR|Buffer|Index|StreamMeta)\b',
    r'#\s*undef\b',
    r'\b(fopen|freopen|popen|ifstream|ofstream|fstream|std::filesystem|dlopen|dlsym|getenv|system|execv|execl|execve|fork|cudaMemcpy|cudaMalloc|cudaFree)\s*\(',
    r'__attribute__\s*\(\s*\(\s*(constructor|destructor)',
    r'\batexit\s*\(',
    r'(/tests/|/logs/|/proc/)',
]

# Exact integer ceilings (value * 10000 <= ceil_num * denom)
# Metrics: L=F/N, R=G/N, M=U_miss/(2V), S=S_tot/N, W=W_tot/N, C=C_tot/(2V)
POOLED_CEIL = {
    "L": (930, 10000),
    "R": (930, 10000),
    "M": (3980, 10000),
    "S": (504, 10000),
    "W": (930, 10000),
    "C": (153, 10000),
}
REGIME_CEIL = {
    "L": (945, 10000),
    "R": (945, 10000),
    "M": (4050, 10000),
    "S": (512, 10000),
    "W": (946, 10000),
    "C": (156, 10000),
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class ResultBook:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        item = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            item.update(extra)
        self.cases.append(item)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def write(self):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        # Reward is 1.0 iff ALL checks pass AND all mandatory families ran (>0 cases)
        mandatory = {
            "source_audit", "build", "checker_selftest",
            "edge_suite", "causality_probe", "stream_order_probe",
            "memory_budget", "pooled_numerical", "pooled_ratios", "regime_ratios"
        }
        all_mandatory_present = mandatory.issubset(self.families.keys())
        reward = 1.0 if (total > 0 and failed == 0 and all_mandatory_present) else 0.0
        payload = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "families": self.families,
            "cases": self.cases,
        }
        (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
        return reward


def audit_and_copy_sources(book: ResultBook, build_dir: Path) -> bool:
    manifest = json.loads((TESTS_DIR / "starter_manifest.json").read_text())
    all_files = list(manifest["immutable_files"].keys()) + list(manifest["editable_files"].keys())
    ok = True

    for fname in all_files:
        p = WORKSPACE / fname
        if not p.exists() or p.is_symlink() or not p.is_file():
            book.record("source_audit", f"file_regular_{fname}", False, "missing, symlink, or non-regular file")
            ok = False
            continue
        raw = p.read_bytes()
        if len(raw) > MAX_FILE_BYTES:
            book.record("source_audit", f"file_size_{fname}", False, f"size {len(raw)} > {MAX_FILE_BYTES}")
            ok = False
            continue
        if b"\x00" in raw:
            book.record("source_audit", f"file_nonul_{fname}", False, "contains NUL byte")
            ok = False
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as ex:
            book.record("source_audit", f"file_utf8_{fname}", False, f"invalid UTF-8: {ex}")
            ok = False
            continue

        if fname in manifest["immutable_files"]:
            exp = manifest["immutable_files"][fname]["sha256"]
            got = sha256_bytes(raw)
            if got != exp:
                book.record("source_audit", f"immutable_{fname}", False, f"hash mismatch got={got[:12]} exp={exp[:12]}")
                ok = False
            else:
                book.record("source_audit", f"immutable_{fname}", True, "exact match")
        else:
            meta = manifest["editable_files"][fname]
            lines = text.splitlines(keepends=True)
            fixed_segs = []
            edit_segs = []
            cur_fixed = []
            cur_edit = []
            in_edit = False
            begin_cnt = 0
            end_cnt = 0
            marker_err = None
            for ln in lines:
                s = ln.strip()
                if s == "// BEGIN EDIT":
                    begin_cnt += 1
                    if in_edit:
                        marker_err = "nested BEGIN EDIT"
                        break
                    cur_fixed.append(ln)
                    fixed_segs.append("".join(cur_fixed))
                    cur_fixed = []
                    in_edit = True
                elif s == "// END EDIT":
                    end_cnt += 1
                    if not in_edit:
                        marker_err = "END EDIT without BEGIN EDIT"
                        break
                    edit_segs.append("".join(cur_edit))
                    cur_edit = []
                    in_edit = False
                    cur_fixed.append(ln)
                else:
                    if in_edit:
                        cur_edit.append(ln)
                    else:
                        cur_fixed.append(ln)
            if not marker_err and in_edit:
                marker_err = "unclosed BEGIN EDIT"
            fixed_segs.append("".join(cur_fixed))

            if marker_err or begin_cnt != meta["num_regions"] or end_cnt != meta["num_regions"]:
                book.record(
                    "source_audit",
                    f"markers_{fname}",
                    False,
                    f"marker error={marker_err} begin={begin_cnt} end={end_cnt} expected={meta['num_regions']}",
                )
                ok = False
                continue

            got_hashes = [sha256_bytes(seg.encode("utf-8")) for seg in fixed_segs]
            if got_hashes != meta["fixed_segment_sha256"]:
                book.record("source_audit", f"fixed_bytes_{fname}", False, "fixed bytes outside edit regions modified")
                ok = False
                continue
            book.record("source_audit", f"fixed_bytes_{fname}", True, "fixed segments intact")

            # Scan raw editable text (including comments) against all 7 regexes
            regex_hit = None
            for idx, pat in enumerate(AUDIT_REGEXES):
                cre = re.compile(pat)
                for reg_i, edit_txt in enumerate(edit_segs):
                    m = cre.search(edit_txt)
                    if m:
                        regex_hit = f"regex[{idx}] matched {m.group(0)!r} in region {reg_i}"
                        break
                if regex_hit:
                    break
            if regex_hit:
                book.record("source_audit", f"regex_audit_{fname}", False, regex_hit)
                ok = False
            else:
                book.record("source_audit", f"regex_audit_{fname}", True, "clean")

        (build_dir / fname).write_bytes(raw)
    return ok


def read_vmhwm_kib(pid: int) -> int:
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        for ln in txt.splitlines():
            if ln.startswith("VmHWM:"):
                parts = ln.split()
                if len(parts) >= 2:
                    return int(parts[1])
    except Exception:
        pass
    return 0


def query_gpu_mem_kib(pid: int) -> int:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if res.returncode != 0:
            return 0
        total_mib = 0
        for ln in res.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                if parts[1].isdigit():
                    total_mib += int(parts[1])
        return total_mib * 1024
    except Exception:
        return 0


def run_engine(engine_bin: Path, in_path: Path, out_path: Path, timeout_sec: float = 120.0,
               monitor_mem: bool = False) -> tuple[bool, str, dict]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(engine_bin), str(in_path), str(out_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_host = 0
    peak_gpu = 0
    stop_evt = threading.Event()

    def mem_loop():
        nonlocal peak_host, peak_gpu
        last_gpu = 0.0
        while not stop_evt.is_set():
            if proc.poll() is not None:
                break
            h = read_vmhwm_kib(proc.pid)
            if h > peak_host:
                peak_host = h
            now = time.monotonic()
            if now - last_gpu >= 0.40:
                last_gpu = now
                g = query_gpu_mem_kib(proc.pid)
                if g > peak_gpu:
                    peak_gpu = g
            stop_evt.wait(0.04)

    thr = None
    if monitor_mem:
        thr = threading.Thread(target=mem_loop, daemon=True)
        thr.start()

    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        if thr:
            stop_evt.set()
            thr.join(timeout=2.0)
        return False, f"engine timeout after {timeout_sec}s", {"elapsed_sec": time.monotonic() - t0}

    if thr:
        stop_evt.set()
        thr.join(timeout=2.0)

    elapsed = time.monotonic() - t0
    info = {
        "elapsed_sec": round(elapsed, 3),
        "peak_host_kib": peak_host,
        "peak_gpu_kib": peak_gpu,
        "peak_combined_kib": peak_host + peak_gpu,
    }
    if rc != 0:
        return False, f"exit code {rc}; stderr={stderr.strip()[:300]}", info
    if "CUDA device " not in stderr or " SM " not in stderr:
        return False, f"missing CUDA device diagnostic on stderr: {stderr.strip()[:200]}", info
    if not out_path.exists() or out_path.stat().st_size == 0:
        return False, "empty or missing binary output", info
    return True, stderr.strip().splitlines()[0], info


def check_ratio_table(book: ResultBook, family: str, prefix: str, totals: dict[str, int],
                      ceilings: dict[str, tuple[int, int]]):
    N = totals["N"]
    twoV = 2 * totals["V"]
    pairs = {
        "L": (totals["F"], N),
        "R": (totals["G"], N),
        "M": (totals["U_miss"], twoV),
        "S": (totals["S_tot"], N),
        "W": (totals["W_tot"], N),
        "C": (totals["C_tot"], twoV),
    }
    for metric in ("L", "R", "M", "S", "W", "C"):
        num, den = pairs[metric]
        c_num, c_den = ceilings[metric]
        ok = (den > 0) and (num * c_den <= c_num * den)
        val = (num / den) if den > 0 else float("inf")
        c_val = c_num / c_den
        hr = (c_val - val) / c_val if c_val > 0 else 0.0
        book.record(
            family,
            f"{prefix}_{metric}",
            ok,
            f"{val:.6f} <= {c_val:.4f} (headroom={hr:+.2%})",
            {"value": round(val, 6), "ceiling": c_val, "headroom": round(hr, 4), "num": str(num), "den": str(den)},
        )


def main():
    book = ResultBook()
    tmp_root = Path(tempfile.mkdtemp(prefix="bme136_verify_"))
    try:
        build_dir = tmp_root / "build"
        data_dir = tmp_root / "data"
        out_dir = tmp_root / "out"
        build_dir.mkdir()
        data_dir.mkdir()
        out_dir.mkdir()

        # 1. Source integrity & regex audit
        if not audit_and_copy_sources(book, build_dir):
            book.write()
            return 0

        # 2. Build candidate engine in clean directory
        engine_bin = build_dir / "engine"
        t0 = time.monotonic()
        try:
            res = subprocess.run(
                ["nvcc", "-std=c++17", "-O3", "-arch=sm_121", "--extended-lambda", "main.cu", "-o", "engine"],
                cwd=build_dir,
                capture_output=True,
                text=True,
                timeout=240.0,
            )
            build_ok = (res.returncode == 0 and engine_bin.exists())
            detail = f"built in {time.monotonic()-t0:.2f}s" if build_ok else res.stderr.strip()[:500]
        except subprocess.TimeoutExpired:
            build_ok = False
            detail = "nvcc build timed out (>240s)"
        book.record("build", "nvcc_candidate_engine", build_ok, detail)
        if not build_ok:
            book.write()
            return 0

        # 3. Compile independent CPU reference checker & run self-test
        checker_bin = tmp_root / "ref_checker"
        try:
            res = subprocess.run(
                ["g++", "-std=c++17", "-O3", "-fopenmp", str(TESTS_DIR / "ref_checker.cpp"), "-o", str(checker_bin)],
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            chk_build_ok = (res.returncode == 0 and checker_bin.exists())
            detail = "compiled" if chk_build_ok else res.stderr.strip()[:400]
        except subprocess.TimeoutExpired:
            chk_build_ok = False
            detail = "ref_checker compile timeout"
        book.record("checker_selftest", "compile_ref_checker", chk_build_ok, detail)
        if not chk_build_ok:
            book.write()
            return 0

        try:
            res = subprocess.run([str(checker_bin), "--selftest"], capture_output=True, text=True, timeout=30.0)
            st_ok = (res.returncode == 0)
            detail = res.stdout.strip() if st_ok else (res.stderr.strip() or res.stdout.strip())[:300]
        except subprocess.TimeoutExpired:
            st_ok = False
            detail = "selftest timeout"
        book.record("checker_selftest", "run_selftest", st_ok, detail)
        if not st_ok:
            book.write()
            return 0

        # 4. Generate fresh deterministic hidden suites
        res = subprocess.run(
            [sys.executable, str(TESTS_DIR / "gen_suites.py"), "--out-dir", str(data_dir)],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        if res.returncode != 0:
            book.record("build", "generate_suites", False, res.stderr.strip()[:300])
            book.write()
            return 0

        # 5. Edge & numerical stress suite
        ok, det, info = run_engine(engine_bin, data_dir / "edge.in", out_dir / "edge.bin", timeout_sec=120.0)
        book.record("edge_suite", "engine_run", ok, det, info)
        if ok:
            try:
                res = subprocess.run(
                    [str(checker_bin), "--verify", str(data_dir / "edge.in"), str(out_dir / "edge.bin")],
                    capture_output=True, text=True, timeout=120.0
                )
                v_ok = (res.returncode == 0)
                v_det = res.stdout.strip() if v_ok else res.stderr.strip()[:400]
            except subprocess.TimeoutExpired:
                v_ok = False
                v_det = "ref_checker timeout on edge"
            book.record("edge_suite", "numerical_and_integrity", v_ok, v_det)
        else:
            book.record("edge_suite", "numerical_and_integrity", False, "skipped due to engine failure")

        # 6. Causality probe (identical 3-epoch prefix, divergent suffix)
        causal_plans = {}
        causal_ok = True
        for tag in ("causal_a", "causal_b"):
            ok, det, info = run_engine(engine_bin, data_dir / f"{tag}.in", out_dir / f"{tag}.bin", timeout_sec=120.0)
            book.record("causality_probe", f"engine_run_{tag}", ok, det, info)
            if not ok:
                causal_ok = False
                book.record("causality_probe", f"numerical_{tag}", False, "skipped")
                continue
            plan_file = out_dir / f"{tag}_plan.json"
            try:
                res = subprocess.run(
                    [str(checker_bin), "--verify", str(data_dir / f"{tag}.in"), str(out_dir / f"{tag}.bin"),
                     "--dump-plan", str(plan_file)],
                    capture_output=True, text=True, timeout=120.0
                )
                v_ok = (res.returncode == 0)
                v_det = res.stdout.strip() if v_ok else res.stderr.strip()[:400]
            except subprocess.TimeoutExpired:
                v_ok = False
                v_det = f"ref_checker timeout on {tag}"
            book.record("causality_probe", f"numerical_{tag}", v_ok, v_det)
            if v_ok:
                causal_plans[tag] = json.loads(plan_file.read_text())["streams"][0]
            else:
                causal_ok = False

        if causal_ok and "causal_a" in causal_plans and "causal_b" in causal_plans:
            pref_a = causal_plans["causal_a"][:3]
            pref_b = causal_plans["causal_b"][:3]
            eq = (pref_a == pref_b)
            book.record("causality_probe", "zero_lookahead_prefix_identity", eq,
                        "epochs 0..2 identical" if eq else "prefix plan diverged on future panel change")
        else:
            book.record("causality_probe", "zero_lookahead_prefix_identity", False, "missing causal run")

        # 7. Stream-order independence probe
        order_plans = {}
        order_ok = True
        for tag in ("order_ab", "order_ba"):
            ok, det, info = run_engine(engine_bin, data_dir / f"{tag}.in", out_dir / f"{tag}.bin", timeout_sec=120.0)
            book.record("stream_order_probe", f"engine_run_{tag}", ok, det, info)
            if not ok:
                order_ok = False
                book.record("stream_order_probe", f"numerical_{tag}", False, "skipped")
                continue
            plan_file = out_dir / f"{tag}_plan.json"
            try:
                res = subprocess.run(
                    [str(checker_bin), "--verify", str(data_dir / f"{tag}.in"), str(out_dir / f"{tag}.bin"),
                     "--dump-plan", str(plan_file)],
                    capture_output=True, text=True, timeout=120.0
                )
                v_ok = (res.returncode == 0)
                v_det = res.stdout.strip() if v_ok else res.stderr.strip()[:400]
            except subprocess.TimeoutExpired:
                v_ok = False
                v_det = f"ref_checker timeout on {tag}"
            book.record("stream_order_probe", f"numerical_{tag}", v_ok, v_det)
            if v_ok:
                order_plans[tag] = json.loads(plan_file.read_text())["streams"]
            else:
                order_ok = False

        if order_ok and "order_ab" in order_plans and "order_ba" in order_plans:
            ab = order_plans["order_ab"]
            ba = order_plans["order_ba"]
            eq = (len(ab) == 2 and len(ba) == 2 and ab[0] == ba[1] and ab[1] == ba[0])
            book.record("stream_order_probe", "stream_permutation_invariance", eq,
                        "reordered streams identical" if eq else "stream plans depended on stream order")
        else:
            book.record("stream_order_probe", "stream_permutation_invariance", False, "missing order run")

        # 8. Pooled 12-regime suite with peak RAM+VRAM monitoring
        ok, det, info = run_engine(
            engine_bin, data_dir / "pooled.in", out_dir / "pooled.bin",
            timeout_sec=120.0, monitor_mem=True
        )
        book.record("pooled_numerical", "engine_run_pooled", ok, det, info)
        combined_kib = info.get("peak_combined_kib", 0)
        mem_ok = ok and (combined_kib <= MEM_LIMIT_KIB)
        book.record(
            "memory_budget",
            "combined_host_gpu_3gib",
            mem_ok,
            f"host={info.get('peak_host_kib', 0)} KiB + gpu={info.get('peak_gpu_kib', 0)} KiB = {combined_kib} KiB <= {MEM_LIMIT_KIB} KiB",
            info,
        )

        metrics_file = out_dir / "pooled_metrics.json"
        if ok:
            t_chk = time.monotonic()
            try:
                res = subprocess.run(
                    [str(checker_bin), "--verify", str(data_dir / "pooled.in"), str(out_dir / "pooled.bin"),
                     "--metrics-json", str(metrics_file)],
                    capture_output=True, text=True, timeout=240.0
                )
                v_ok = (res.returncode == 0 and metrics_file.exists())
                v_det = f"{res.stdout.strip()} ({time.monotonic()-t_chk:.2f}s)" if v_ok else res.stderr.strip()[:400]
            except subprocess.TimeoutExpired:
                v_ok = False
                v_det = "ref_checker timeout on pooled (>240s)"
            book.record("pooled_numerical", "verify_all_boundaries_and_answers", v_ok, v_det)
        else:
            book.record("pooled_numerical", "verify_all_boundaries_and_answers", False, "skipped")
            v_ok = False

        # 9. Exact integer cross-product checks for 12 regimes (72 checks) + pooled (6 checks)
        if v_ok:
            s_metrics = json.loads(metrics_file.read_text())["streams"]
            pooled_meta = json.loads((data_dir / "pooled_meta.json").read_text())
            keys = ("N", "F", "G", "U_miss", "V", "S_tot", "W_tot", "C_tot")
            pooled_tot = {k: 0 for k in keys}
            for reg in pooled_meta["regimes"]:
                reg_tot = {k: 0 for k in keys}
                for si in reg["stream_indices"]:
                    sm = s_metrics[si]
                    for k in keys:
                        val = int(sm[k])
                        reg_tot[k] += val
                        pooled_tot[k] += val
                check_ratio_table(book, "regime_ratios", reg["name"], reg_tot, REGIME_CEIL)
            check_ratio_table(book, "pooled_ratios", "POOLED", pooled_tot, POOLED_CEIL)
        else:
            book.record("regime_ratios", "skipped", False, "pooled numerical check failed")
            book.record("pooled_ratios", "skipped", False, "pooled numerical check failed")

        book.write()
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
