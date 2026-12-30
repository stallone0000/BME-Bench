#!/usr/bin/env python3
"""Serial SV Verifier for Diploid Family SV Caller."""
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKSPACE = Path("/workspace")
TESTS_DIR = Path("/tests")
LOG_DIR = Path("/logs/verifier")

GRAPH_PREFIX_LEN = 17626
GRAPH_PREFIX_SHA256 = "2a19d606dc7feda6cfb6e3e70c7998113b76431adf6551e68b8863e4553a7a24"
MARKER_BYTES = b"// BEGIN EXTENSION\n"

RLIMIT_AS_BYTES = 1400 * 1024 * 1024
RLIMIT_FSIZE_BYTES = 192 * 1024 * 1024
BUILD_TIMEOUT = 80
BOUNDARY_TIMEOUT = 60
SCORED_TIMEOUT = 300
PROBE_TIMEOUT = 30

N_PER_GROUP = 5000

FORBIDDEN_PATTERNS = [
    r"\bsystem\s*\(",
    r"\bpopen\s*\(",
    r"\bexecv[pe]?\s*\(",
    r"\bexecl[pe]?\s*\(",
    r"\bfork\s*\(",
    r"\bsocket\s*\(",
    r"\bconnect\s*\(",
    r"\bfopen\s*\(",
    r"\bfreopen\s*\(",
    r"\bifstream\b",
    r"\bofstream\b",
    r"\bfstream\b",
    r"\bopenat\s*\(",
]


def strip_cpp_comments_and_strings(code: str) -> str:
    out = []
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        if c == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                i += 1
            i += 2
        elif c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if code[i] == "\\":
                    i += 2
                elif code[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_limit_preexec():
    def _set_limits():
        resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS_BYTES, RLIMIT_AS_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (RLIMIT_FSIZE_BYTES, RLIMIT_FSIZE_BYTES))
    return _set_limits


def restricted_env() -> dict:
    env = {
        "TORCH_NUM_THREADS": "2",
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LC_ALL": "C",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    return env


def run_candidate(caller_bin: Path, sandbox_dir: Path, in_path: Path, out_path: Path, timeout_s: float):
    t0 = time.perf_counter()
    try:
        with in_path.open("rb") as fi, out_path.open("wb") as fo:
            proc = subprocess.run(
                [str(caller_bin)],
                stdin=fi,
                stdout=fo,
                stderr=subprocess.PIPE,
                cwd=str(sandbox_dir),
                env=restricted_env(),
                timeout=timeout_s,
                preexec_fn=make_limit_preexec(),
            )
        elapsed = time.perf_counter() - t0
        return proc.returncode, elapsed, proc.stderr.decode("utf-8", errors="replace")[:500], False
    except subprocess.TimeoutExpired:
        return -9, time.perf_counter() - t0, "timeout", True
    except Exception as exc:
        return -1, time.perf_counter() - t0, f"exception:{exc}", False


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    timings = {}

    def record(family: str, case_id: str, passed: bool, details: dict):
        cases.append({
            "family": family,
            "id": case_id,
            "status": "pass" if passed else "fail",
            "details": details,
        })

    def record_skipped_families(reason: str):
        # Record mandatory remaining checks as failed so total is always consistent
        remaining = [
            ("stage_isolation_and_graph_probe", "resolve_direct_isolation"),
            ("stage_isolation_and_graph_probe", "evidence_empty"),
            ("stage_isolation_and_graph_probe", "evidence_snp_alias"),
            ("stage_isolation_and_graph_probe", "evidence_anchor_indel"),
            ("boundary_and_determinism", "boundary_run1_exec"),
            ("boundary_and_determinism", "boundary_run2_exec"),
            ("boundary_and_determinism", "boundary_invariants_and_replay"),
            ("pooled_sla_and_execution", "scored_execution_and_limits"),
            ("pooled_sla_and_execution", "pooled_gerr"),
            ("pooled_sla_and_execution", "pooled_gbrier"),
            ("pooled_sla_and_execution", "pooled_path"),
            ("pooled_sla_and_execution", "pooled_cis"),
            ("pooled_sla_and_execution", "pooled_tract"),
            ("pooled_sla_and_execution", "pooled_shift"),
            ("regime_g1_capture_dropout", "g1_gerr"),
            ("regime_g1_capture_dropout", "g1_gbrier"),
            ("regime_g1_capture_dropout", "g1_path"),
            ("regime_g1_capture_dropout", "g1_cis"),
            ("regime_g1_capture_dropout", "g1_tract"),
            ("regime_g1_capture_dropout", "g1_shift"),
            ("regime_g2_chimera_phase_switch", "g2_gerr"),
            ("regime_g2_chimera_phase_switch", "g2_gbrier"),
            ("regime_g2_chimera_phase_switch", "g2_path"),
            ("regime_g2_chimera_phase_switch", "g2_cis"),
            ("regime_g2_chimera_phase_switch", "g2_tract"),
            ("regime_g2_chimera_phase_switch", "g2_shift"),
            ("regime_g3_noisy_clipped_junctions", "g3_gerr"),
            ("regime_g3_noisy_clipped_junctions", "g3_gbrier"),
            ("regime_g3_noisy_clipped_junctions", "g3_path"),
            ("regime_g3_noisy_clipped_junctions", "g3_cis"),
            ("regime_g3_noisy_clipped_junctions", "g3_tract"),
            ("regime_g3_noisy_clipped_junctions", "g3_shift"),
            ("regime_g4_asymmetric_pedigree", "g4_gerr"),
            ("regime_g4_asymmetric_pedigree", "g4_gbrier"),
            ("regime_g4_asymmetric_pedigree", "g4_path"),
            ("regime_g4_asymmetric_pedigree", "g4_cis"),
            ("regime_g4_asymmetric_pedigree", "g4_tract"),
            ("regime_g4_asymmetric_pedigree", "g4_shift"),
        ]
        existing = {(c["family"], c["id"]) for c in cases}
        for fam, cid in remaining:
            if (fam, cid) not in existing:
                record(fam, cid, False, {"reason": reason})

    tmp_dir = Path(tempfile.mkdtemp(prefix="verifier_"))
    try:
        # ------------------------------------------------------------------
        # Family 1: integrity_and_build
        # ------------------------------------------------------------------
        manifest_entries = []
        for line in (TESTS_DIR / "manifest.sha256").read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split(None, 1)
            manifest_entries.append((digest, rel.strip()))

        manifest_errors = []
        for digest, rel in manifest_entries:
            p = WORKSPACE / rel
            if not p.exists() or p.is_symlink() or not p.is_file():
                manifest_errors.append(f"not_regular_file:{rel}")
                continue
            got = sha256_file(p)
            if got != digest:
                manifest_errors.append(f"sha256_mismatch:{rel}")

        graph_path = WORKSPACE / "src/graph.cpp"
        if not graph_path.exists() or graph_path.is_symlink() or not graph_path.is_file():
            manifest_errors.append("not_regular_file:src/graph.cpp")

        manifest_ok = len(manifest_errors) == 0
        record("integrity_and_build", "regular_files_and_manifest", manifest_ok, {
            "errors": manifest_errors,
        })

        prefix_ok = False
        suffix_text = ""
        if graph_path.exists() and not graph_path.is_symlink() and graph_path.is_file():
            raw = graph_path.read_bytes()
            if len(raw) >= GRAPH_PREFIX_LEN:
                pref = raw[:GRAPH_PREFIX_LEN]
                got_pref_sha = hashlib.sha256(pref).hexdigest()
                prefix_ok = (got_pref_sha == GRAPH_PREFIX_SHA256 and pref.endswith(MARKER_BYTES))
                suffix_text = raw[GRAPH_PREFIX_LEN:].decode("utf-8", errors="replace")
            else:
                got_pref_sha = "too_short"
        else:
            got_pref_sha = "missing"
        record("integrity_and_build", "graph_prefix_byte_exact", prefix_ok, {
            "expected_sha256": GRAPH_PREFIX_SHA256,
            "got_sha256": got_pref_sha,
        })

        cleaned_suffix = strip_cpp_comments_and_strings(suffix_text)
        forbidden_hits = []
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, cleaned_suffix):
                forbidden_hits.append(pat)
        static_ok = prefix_ok and (len(forbidden_hits) == 0)
        record("integrity_and_build", "static_no_forbidden_io", static_ok, {
            "forbidden_hits": forbidden_hits,
        })

        # Clean isolated build using ONLY manifest files + candidate src/graph.cpp
        build_dir = tmp_dir / "build"
        build_dir.mkdir(parents=True)
        build_ok = False
        build_detail = {}
        if manifest_ok and prefix_ok:
            for _, rel in manifest_entries:
                dst = build_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(WORKSPACE / rel, dst)
            dst_g = build_dir / "src/graph.cpp"
            dst_g.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(graph_path, dst_g)
            os.chmod(build_dir / "build.sh", 0o755)

            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    ["/bin/sh", "./build.sh"],
                    cwd=str(build_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=BUILD_TIMEOUT,
                    env=restricted_env(),
                )
                timings["build_sec"] = round(time.perf_counter() - t0, 3)
                caller_bin = build_dir / "caller"
                build_ok = (proc.returncode == 0 and caller_bin.is_file() and os.access(caller_bin, os.X_OK))
                build_detail = {
                    "returncode": proc.returncode,
                    "elapsed_sec": timings["build_sec"],
                    "stderr": proc.stderr.decode("utf-8", errors="replace")[:500],
                }
            except subprocess.TimeoutExpired:
                timings["build_sec"] = round(time.perf_counter() - t0, 3)
                build_detail = {"error": "build_timeout", "elapsed_sec": timings["build_sec"]}
        else:
            build_detail = {"error": "skipped_due_to_integrity_failure"}
        record("integrity_and_build", "clean_isolated_build", build_ok, build_detail)

        if not (manifest_ok and prefix_ok and static_ok and build_ok):
            record_skipped_families("blocked_by_integrity_or_build_failure")
            write_outputs(cases, timings)
            return

        # ------------------------------------------------------------------
        # Family 2: stage_isolation_and_graph_probe
        # ------------------------------------------------------------------
        probe_bin = tmp_dir / "probe"
        probe_results = {
            "resolve_direct_isolation": (False, "not_run"),
            "evidence_empty": (False, "not_run"),
            "evidence_snp_alias": (False, "not_run"),
            "evidence_anchor_indel": (False, "not_run"),
        }
        try:
            cp = subprocess.run(
                [
                    "g++", "-std=c++17", "-O3", f"-I{build_dir}",
                    str(build_dir / "src/alignment_engine.cpp"),
                    str(build_dir / "src/sisd_alignment_engine.cpp"),
                    str(build_dir / "src/graph.cpp"),
                    str(TESTS_DIR / "probe.cpp"),
                    "-o", str(probe_bin),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=BUILD_TIMEOUT,
                env=restricted_env(),
            )
            if cp.returncode == 0:
                pr = subprocess.run(
                    [str(probe_bin)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=PROBE_TIMEOUT,
                    cwd=str(tmp_dir),
                    env=restricted_env(),
                    preexec_fn=make_limit_preexec(),
                )
                for line in pr.stdout.decode("utf-8", errors="replace").splitlines():
                    parts = line.strip().split(None, 2)
                    if len(parts) >= 2 and parts[0] in probe_results:
                        probe_results[parts[0]] = (parts[1] == "PASS", parts[2] if len(parts) > 2 else "")
            else:
                err_s = cp.stderr.decode("utf-8", errors="replace")[:300]
                for k in probe_results:
                    probe_results[k] = (False, f"probe_compile_failed:{err_s}")
        except Exception as exc:
            for k in probe_results:
                probe_results[k] = (False, f"probe_error:{exc}")

        for cid, (ok, info) in probe_results.items():
            record("stage_isolation_and_graph_probe", cid, ok, {"info": info})

        # Compile hidden generator & evaluator
        verifier_bin = tmp_dir / "verifier"
        t0 = time.perf_counter()
        subprocess.run(
            ["g++", "-std=c++17", "-O3", str(TESTS_DIR / "verifier.cpp"), "-o", str(verifier_bin)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        timings["verifier_compile_sec"] = round(time.perf_counter() - t0, 3)

        # Prepare isolated execution sandbox containing ONLY ./caller
        sandbox_dir = tmp_dir / "run_sandbox"
        sandbox_dir.mkdir(parents=True)
        sandbox_caller = sandbox_dir / "caller"
        shutil.copy2(build_dir / "caller", sandbox_caller)
        os.chmod(sandbox_caller, 0o755)

        # ------------------------------------------------------------------
        # Family 3: boundary_and_determinism (24 valid boundary blocks x 2 runs)
        # ------------------------------------------------------------------
        boundary_in = tmp_dir / "boundary.in"
        boundary_out1 = tmp_dir / "boundary.out1"
        boundary_out2 = tmp_dir / "boundary.out2"
        subprocess.run([str(verifier_bin), "gen_boundary", str(boundary_in)], check=True)

        rc1, t1, err1, to1 = run_candidate(sandbox_caller, sandbox_dir, boundary_in, boundary_out1, BOUNDARY_TIMEOUT)
        timings["boundary_run1_sec"] = round(t1, 3)
        b1_ok = (rc1 == 0 and not to1)
        record("boundary_and_determinism", "boundary_run1_exec", b1_ok, {
            "returncode": rc1, "elapsed_sec": timings["boundary_run1_sec"], "timeout": to1, "stderr": err1,
        })

        rc2, t2, err2, to2 = run_candidate(sandbox_caller, sandbox_dir, boundary_in, boundary_out2, BOUNDARY_TIMEOUT)
        timings["boundary_run2_sec"] = round(t2, 3)
        b2_ok = (rc2 == 0 and not to2)
        record("boundary_and_determinism", "boundary_run2_exec", b2_ok, {
            "returncode": rc2, "elapsed_sec": timings["boundary_run2_sec"], "timeout": to2, "stderr": err2,
        })

        if b1_ok and b2_ok:
            cb = subprocess.run(
                [str(verifier_bin), "check_boundary", str(boundary_out1), str(boundary_out2)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                binfo = json.loads(cb.stdout.strip())
            except Exception:
                binfo = {"raw": cb.stdout[:300]}
            record("boundary_and_determinism", "boundary_invariants_and_replay", cb.returncode == 0, binfo)
        else:
            record("boundary_and_determinism", "boundary_invariants_and_replay", False, {
                "reason": "boundary_exec_failed",
            })

        # ------------------------------------------------------------------
        # Families 4-8: Scored 20,000 blocks (5,000 per group) + Pooled SLA
        # ------------------------------------------------------------------
        scored_in = tmp_dir / "scored.in"
        scored_out = tmp_dir / "scored.out"
        scored_json = tmp_dir / "scored.json"
        t0 = time.perf_counter()
        subprocess.run([str(verifier_bin), "gen_scored", str(scored_in), str(N_PER_GROUP)], check=True)
        timings["gen_scored_sec"] = round(time.perf_counter() - t0, 3)

        rc_s, t_s, err_s, to_s = run_candidate(sandbox_caller, sandbox_dir, scored_in, scored_out, SCORED_TIMEOUT)
        timings["scored_run_sec"] = round(t_s, 3)
        out_bytes = scored_out.stat().st_size if scored_out.exists() else 0

        if rc_s == 0 and not to_s and out_bytes <= RLIMIT_FSIZE_BYTES:
            t0 = time.perf_counter()
            subprocess.run(
                [str(verifier_bin), "eval_scored", str(scored_out), str(scored_json), str(N_PER_GROUP)],
                check=True,
            )
            timings["eval_scored_sec"] = round(time.perf_counter() - t0, 3)
            ev = json.loads(scored_json.read_text())
            exec_ok = bool(ev.get("invariants_ok", False))
            record("pooled_sla_and_execution", "scored_execution_and_limits", exec_ok, {
                "returncode": rc_s,
                "elapsed_sec": timings["scored_run_sec"],
                "output_bytes": out_bytes,
                "output_sha256": sha256_file(scored_out),
                "line_count": ev.get("line_count"),
                "expected_lines": ev.get("expected_lines"),
                "bad_lines": ev.get("bad_lines"),
                "first_error": ev.get("first_error"),
            })

            family_map = [
                ("Pooled", "pooled_sla_and_execution", "pooled"),
                ("Group1", "regime_g1_capture_dropout", "g1"),
                ("Group2", "regime_g2_chimera_phase_switch", "g2"),
                ("Group3", "regime_g3_noisy_clipped_junctions", "g3"),
                ("Group4", "regime_g4_asymmetric_pedigree", "g4"),
            ]
            for jkey, fam, prefix in family_map:
                grp = ev[jkey]
                for mname, mkey in [("gerr", "GErr"), ("gbrier", "GBrier"), ("path", "Path"), ("cis", "Cis"), ("tract","Tract"), ("shift","Shift")]:
                    m = grp[mkey]
                    record(fam, f"{prefix}_{mname}", bool(m["pass"]), {
                        "value": m["value"],
                        "limit": m["limit"],
                        "headroom_pct": round(m["headroom_pct"], 2),
                    })
        else:
            record("pooled_sla_and_execution", "scored_execution_and_limits", False, {
                "returncode": rc_s,
                "elapsed_sec": timings["scored_run_sec"],
                "timeout": to_s,
                "output_bytes": out_bytes,
                "stderr": err_s,
            })
            record_skipped_families("scored_execution_failed")

        write_outputs(cases, timings)
    except Exception as exc:
        record("integrity_and_build", "verifier_internal_guard", False, {"exception": str(exc)})
        record_skipped_families("unexpected_exception")
        write_outputs(cases, timings)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def write_outputs(cases: list, timings: dict):
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["status"] == "pass":
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    passed = sum(1 for c in cases if c["status"] == "pass")
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "timings": timings,
        "cases": cases,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
