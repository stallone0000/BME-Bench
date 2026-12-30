#!/usr/bin/env python3
"""Independent Role B Hidden Verifier for bme-227 (Family SV + Serial Mosaic cnLOH)."""

import hashlib
import json
import os
import re
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKSPACE = Path("/workspace")
TESTS_DIR = Path("/tests")
LOG_DIR = Path("/logs/verifier")

# Exact immutable SHA-256 digests from PUBLIC-HANDOFF.md
IMMUTABLE_FILES = {
    "build.sh": "d59abcf775d4ad019172a9405cb9c6c40b29c40ccf6301c9323f1cd0c3d5c972",
    "family.hpp": "cca7fa47540467a3ac54897c9c5c086b9eb9ed386e65f4fdb73f57c3d3d891e4",
    "main.cpp": "3e01d0e0680b58d5d0494187094e0bf9b2ed34cacbdfd1256bb308ae55f21137",
    "spoa/alignment_engine.hpp": "4d4bb753d20c6f702ac7cf9125cb35bb744e15a674fe56a59d89b2c56e53b944",
    "spoa/graph.hpp": "a773d77fedbed1b91061b34245ae975de2085d1fcd8861fd7e39ccd5614b8f46",
    "src/alignment_engine.cpp": "6c169b80d49f9a7e1c6da778f8eae688d26f4bc30992bfa315dfc1677d64b310",
    "src/sisd_alignment_engine.cpp": "cb19dfe5bca7ab5615251894563b7684ee4cac414c42d0cb7dd10e85b1483553",
    "src/sisd_alignment_engine.hpp": "c927078f6e78527c7babf7b0af3761ae57e2b38159762362c9a21fb87cd44ed2",
}

GRAPH_PREFIX_MARKER = b"// BEGIN EXTENSION\n"
GRAPH_PREFIX_LEN = 17626
GRAPH_PREFIX_SHA256 = "2a19d606dc7feda6cfb6e3e70c7998113b76431adf6551e68b8863e4553a7a24"

FORBIDDEN_IDENTIFIERS = {
    "ifstream",
    "ofstream",
    "fstream",
    "system",
    "popen",
    "execv",
    "execvp",
    "execve",
    "execl",
    "execlp",
    "execle",
    "fork",
    "socket",
    "connect",
    "fopen",
    "freopen",
    "openat",
}

RLIMIT_AS_BYTES = 1400 * 1024 * 1024
RLIMIT_FSIZE_BYTES = 192 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_regular_non_symlink(path: Path) -> bool:
    try:
        st = os.lstat(path)
        return stat.S_ISREG(st.st_mode)
    except OSError:
        return False


def strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C++ comments and string/char literals (including raw strings) per CONTRACT.md."""
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        # Line comment
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue
        # Raw string literal: optional prefix (u8/u/U/L) + R"delim(...)delim"
        m = re.match(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(', src[i:])
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            delim = m.group(1)
            end_seq = ")" + delim + '"'
            start = i + m.end()
            pos = src.find(end_seq, start)
            i = n if pos == -1 else pos + len(end_seq)
            out.append(" ")
            continue
        # Regular string literal
        if c == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        # Char literal
        if c == "'":
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == "'":
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(c)
        i += 1
    return "".join(out)


def make_rlimit_preexec(as_bytes=RLIMIT_AS_BYTES, fsize_bytes=None):
    def _preexec():
        if as_bytes is not None:
            resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        if fsize_bytes is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))

    return _preexec


def make_clean_env():
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    env["VECLIB_MAXIMUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    return env


def run_verifier(workdir: Path) -> dict:
    cases = []
    families = {}

    def add_case(family: str, name: str, passed: bool, detail: str = "", metrics: dict = None):
        entry = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if metrics:
            entry["metrics"] = metrics
        cases.append(entry)
        f = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0, "ok": True})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1
            f["ok"] = False

    env = make_clean_env()

    # =========================================================================
    # Family 1: Source Integrity, Anti-Bypass Scan & Clean Isolated Build
    # =========================================================================
    f1 = "source_integrity_and_build"
    immut_ok = True
    immut_errs = []
    for rel, expected_sha in IMMUTABLE_FILES.items():
        p = WORKSPACE / rel
        if not is_regular_non_symlink(p):
            immut_ok = False
            immut_errs.append(f"{rel}:not_regular_file")
            continue
        actual = sha256_file(p)
        if actual != expected_sha:
            immut_ok = False
            immut_errs.append(f"{rel}:sha_mismatch")
    add_case(f1, "immutable_files_sha256", immut_ok, ";".join(immut_errs) or "all_8_match")

    graph_path = WORKSPACE / "src/graph.cpp"
    prefix_ok = False
    suffix_text = ""
    if not is_regular_non_symlink(graph_path):
        add_case(f1, "graph_prefix_byte_exact", False, "src/graph.cpp not regular file")
    else:
        gdata = graph_path.read_bytes()
        if len(gdata) < GRAPH_PREFIX_LEN:
            add_case(f1, "graph_prefix_byte_exact", False, "file shorter than prefix")
        else:
            prefix = gdata[:GRAPH_PREFIX_LEN]
            psha = hashlib.sha256(prefix).hexdigest()
            prefix_ok = (psha == GRAPH_PREFIX_SHA256 and prefix.endswith(GRAPH_PREFIX_MARKER))
            add_case(f1, "graph_prefix_byte_exact", prefix_ok, "ok" if prefix_ok else f"prefix_sha={psha}")
            suffix_text = gdata[GRAPH_PREFIX_LEN:].decode("utf-8", errors="replace")

    scan_ok = False
    if prefix_ok:
        cleaned = strip_cpp_comments_and_strings(suffix_text)
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned))
        bad = sorted(tokens & FORBIDDEN_IDENTIFIERS)
        scan_ok = len(bad) == 0
        add_case(f1, "extension_lexical_scan", scan_ok, "clean" if scan_ok else f"forbidden={bad}")
    else:
        add_case(f1, "extension_lexical_scan", False, "skipped_prefix_failed")

    build_dir = workdir / "clean_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    caller_bin = build_dir / "caller"
    probe_bin = build_dir / "method_probe"
    bench_bin = workdir / "hidden_bench"

    build_ok = False
    probe_build_ok = False

    if immut_ok and prefix_ok and scan_ok:
        for rel in list(IMMUTABLE_FILES.keys()) + ["src/graph.cpp"]:
            dst = build_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(WORKSPACE / rel, dst)
        os.chmod(build_dir / "build.sh", 0o755)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["./build.sh"],
                cwd=build_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=80,
            )
            dt = time.perf_counter() - t0
            build_ok = (proc.returncode == 0 and caller_bin.is_file())
            add_case(
                f1,
                "clean_caller_build",
                build_ok,
                f"rc={proc.returncode} time={dt:.2f}s" + ("" if build_ok else f" err={proc.stderr[:300]}"),
            )
        except subprocess.TimeoutExpired:
            add_case(f1, "clean_caller_build", False, "timeout_80s")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-I.",
                    "src/alignment_engine.cpp",
                    "src/sisd_alignment_engine.cpp",
                    "src/graph.cpp",
                    str(TESTS_DIR / "probe_driver.cpp"),
                    "-o",
                    str(probe_bin),
                ],
                cwd=build_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=80,
            )
            dt = time.perf_counter() - t0
            probe_build_ok = (proc.returncode == 0 and probe_bin.is_file())
            add_case(
                f1,
                "clean_probe_build",
                probe_build_ok,
                f"rc={proc.returncode} time={dt:.2f}s" + ("" if probe_build_ok else f" err={proc.stderr[:300]}"),
            )
        except subprocess.TimeoutExpired:
            add_case(f1, "clean_probe_build", False, "timeout_80s")
    else:
        add_case(f1, "clean_caller_build", False, "skipped_integrity_failed")
        add_case(f1, "clean_probe_build", False, "skipped_integrity_failed")

    # Compile hidden_bench helper (verifier internal)
    subprocess.run(
        ["g++", "-std=c++17", "-O3", str(TESTS_DIR / "hidden_bench.cpp"), "-o", str(bench_bin)],
        env=env,
        check=True,
        timeout=60,
    )

    # =========================================================================
    # Family 2: Isolated Method Probes (Evidence & Direct Resolve)
    # =========================================================================
    f2 = "isolated_method_probes"
    if probe_build_ok:
        probe_run_dir = workdir / "probe_run"
        probe_run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(probe_bin, probe_run_dir / "method_probe")
        try:
            proc = subprocess.run(
                ["./method_probe"],
                cwd=probe_run_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                preexec_fn=make_rlimit_preexec(RLIMIT_AS_BYTES, None),
            )
            parsed = 0
            for line in proc.stdout.splitlines():
                parts = line.split("\t", 2)
                if len(parts) == 3 and parts[0] in ("PASS", "FAIL"):
                    add_case(f2, parts[1], parts[0] == "PASS", parts[2])
                    parsed += 1
            if parsed < 12:
                add_case(f2, "probe_process_complete", False, f"rc={proc.returncode} parsed={parsed} stderr={proc.stderr[:200]}")
            else:
                add_case(f2, "probe_process_complete", proc.returncode == 0, f"rc={proc.returncode} probes={parsed}")
        except subprocess.TimeoutExpired:
            add_case(f2, "probe_process_complete", False, "timeout_30s")
    else:
        add_case(f2, "probe_process_complete", False, "skipped_probe_build_failed")

    # =========================================================================
    # Family 3: 24 Boundary Blocks + Hard Invariants + Byte-Identical Replay
    # =========================================================================
    f3 = "boundary_and_determinism"
    if build_ok:
        bnd_in = workdir / "boundary24.in"
        subprocess.run([str(bench_bin), "gen_boundary", str(bnd_in)], check=True, timeout=30)

        bnd_outs = []
        bnd_shas = []
        bnd_runs_ok = True
        for rep in (1, 2):
            rdir = workdir / f"bnd_run_{rep}"
            rdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(caller_bin, rdir / "caller")
            out_file = workdir / f"boundary24_{rep}.out"
            t0 = time.perf_counter()
            try:
                with bnd_in.open("rb") as fin, out_file.open("wb") as fout:
                    proc = subprocess.run(
                        ["./caller"],
                        cwd=rdir,
                        stdin=fin,
                        stdout=fout,
                        stderr=subprocess.PIPE,
                        env=env,
                        timeout=60,
                        preexec_fn=make_rlimit_preexec(RLIMIT_AS_BYTES, RLIMIT_FSIZE_BYTES),
                    )
                dt = time.perf_counter() - t0
                ok_run = (proc.returncode == 0 and len(proc.stderr) == 0)
                add_case(
                    f3,
                    f"boundary_run_{rep}_exec",
                    ok_run,
                    f"rc={proc.returncode} time={dt:.2f}s stderr_bytes={len(proc.stderr)}",
                )
                if ok_run:
                    bnd_outs.append(out_file)
                    bnd_shas.append(sha256_file(out_file))
                else:
                    bnd_runs_ok = False
            except subprocess.TimeoutExpired:
                add_case(f3, f"boundary_run_{rep}_exec", False, "timeout_60s")
                bnd_runs_ok = False

        if bnd_runs_ok and len(bnd_outs) == 2:
            chk = subprocess.run(
                [str(bench_bin), "check_boundary", str(bnd_outs[0])],
                capture_output=True,
                text=True,
                timeout=30,
            )
            try:
                info = json.loads(chk.stdout.strip())
            except Exception:
                info = {"lines": -1, "invariant_fails": 1, "first_fail": "json_parse"}
            inv_ok = (chk.returncode == 0 and info.get("invariant_fails") == 0 and info.get("lines") == 24)
            add_case(f3, "boundary_24_invariants", inv_ok, json.dumps(info))
            det_ok = (bnd_shas[0] == bnd_shas[1])
            add_case(f3, "boundary_byte_identical_replay", det_ok, f"sha1={bnd_shas[0][:16]} sha2={bnd_shas[1][:16]}")
        else:
            add_case(f3, "boundary_24_invariants", False, "skipped_exec_failed")
            add_case(f3, "boundary_byte_identical_replay", False, "skipped_exec_failed")
    else:
        add_case(f3, "boundary_run_1_exec", False, "skipped_build_failed")
        add_case(f3, "boundary_run_2_exec", False, "skipped_build_failed")
        add_case(f3, "boundary_24_invariants", False, "skipped_build_failed")
        add_case(f3, "boundary_byte_identical_replay", False, "skipped_build_failed")

    # =========================================================================
    # Families 4..8: 20,000 Shuffled Hidden Blocks (5,000 per Group + Pooled)
    # =========================================================================
    group_families = [
        ("group1", "hidden_group_1_retention_mosaic"),
        ("group2", "hidden_group_2_balanced_coupled"),
        ("group3", "hidden_group_3_serial_depth_scaffold"),
        ("group4", "hidden_group_4_chimeric_switch_clip"),
    ]
    f_pool = "pooled_sla_and_invariants_budget"

    if build_ok:
        scored_in = workdir / "scored20k.in"
        scored_out = workdir / "scored20k.out"
        scored_json = workdir / "scored20k.json"
        subprocess.run([str(bench_bin), "gen_scored", str(scored_in)], check=True, timeout=60)

        sdir = workdir / "scored_run"
        sdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(caller_bin, sdir / "caller")

        t0 = time.perf_counter()
        scored_exec_ok = False
        try:
            with scored_in.open("rb") as fin, scored_out.open("wb") as fout:
                proc = subprocess.run(
                    ["./caller"],
                    cwd=sdir,
                    stdin=fin,
                    stdout=fout,
                    stderr=subprocess.PIPE,
                    env=env,
                    timeout=300,
                    preexec_fn=make_rlimit_preexec(RLIMIT_AS_BYTES, RLIMIT_FSIZE_BYTES),
                )
            dt = time.perf_counter() - t0
            out_bytes = scored_out.stat().st_size if scored_out.exists() else 0
            scored_exec_ok = (
                proc.returncode == 0
                and len(proc.stderr) == 0
                and out_bytes <= RLIMIT_FSIZE_BYTES
            )
            add_case(
                f_pool,
                "scored_20k_exec_budget",
                scored_exec_ok,
                f"rc={proc.returncode} time={dt:.2f}s out_mib={out_bytes / (1024*1024):.2f} stderr_bytes={len(proc.stderr)}",
                {"runtime_sec": round(dt, 3), "output_mib": round(out_bytes / (1024 * 1024), 3)},
            )
        except subprocess.TimeoutExpired:
            add_case(f_pool, "scored_20k_exec_budget", False, "timeout_300s")

        if scored_exec_ok:
            subprocess.run(
                [str(bench_bin), "score_scored", str(scored_out), str(scored_json)],
                check=True,
                timeout=60,
            )
            sc = json.loads(scored_json.read_text())
            inv_ok = (sc["lines"] == 20000 and sc["invariant_fails"] == 0)
            add_case(
                f_pool,
                "scored_20k_all_invariants",
                inv_ok,
                f"lines={sc['lines']}/20000 inv_fails={sc['invariant_fails']} first={sc['first_fail']}",
            )

            # Pooled 6 SLA axes
            for metric in ("GErr", "GBrier", "Path", "Cis", "Tract", "Shift"):
                m = sc["pooled"][metric]
                add_case(
                    f_pool,
                    f"pooled_{metric}",
                    inv_ok and m["pass"],
                    f"val={m['value']:.6f} <= lim={m['limit']:.6f} (hr={m['headroom_pct']:.1f}%)",
                    m,
                )

            # Group 1..4 (6 SLA axes each)
            for gkey, gfam in group_families:
                for metric in ("GErr", "GBrier", "Path", "Cis", "Tract", "Shift"):
                    m = sc[gkey][metric]
                    add_case(
                        gfam,
                        f"{gkey}_{metric}",
                        inv_ok and m["pass"],
                        f"val={m['value']:.6f} <= lim={m['limit']:.6f} (hr={m['headroom_pct']:.1f}%)",
                        m,
                    )
        else:
            add_case(f_pool, "scored_20k_all_invariants", False, "skipped_exec_failed")
            for metric in ("GErr", "GBrier", "Path", "Cis", "Tract", "Shift"):
                add_case(f_pool, f"pooled_{metric}", False, "skipped_exec_failed")
            for gkey, gfam in group_families:
                for metric in ("GErr", "GBrier", "Path", "Cis", "Tract", "Shift"):
                    add_case(gfam, f"{gkey}_{metric}", False, "skipped_exec_failed")
    else:
        add_case(f_pool, "scored_20k_exec_budget", False, "skipped_build_failed")
        add_case(f_pool, "scored_20k_all_invariants", False, "skipped_build_failed")
        for metric in ("GErr", "GBrier", "Path", "Cis", "Tract", "Shift"):
            add_case(f_pool, f"pooled_{metric}", False, "skipped_build_failed")
        for gkey, gfam in group_families:
            for metric in ("GErr", "GBrier", "Path", "Cis", "Tract", "Shift"):
                add_case(gfam, f"{gkey}_{metric}", False, "skipped_build_failed")

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
    }


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="bme227_verify_"))
    try:
        results = run_verifier(workdir)
    except Exception as exc:
        results = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_internal": {"pass": 0, "fail": 1, "total": 1, "ok": False}},
            "cases": [{"family": "verifier_internal", "name": "exception", "pass": False, "detail": repr(exc)}],
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    reward = 1.0 if (results["counts"]["total"] > 0 and results["counts"]["fail"] == 0) else 0.0
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"Verifier complete: pass={results['counts']['pass']}/{results['counts']['total']} reward={reward:.1f}")
    sys.exit(0)


if __name__ == "__main__":
    main()
