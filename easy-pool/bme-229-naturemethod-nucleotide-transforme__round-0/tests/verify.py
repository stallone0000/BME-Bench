"""Top-level blind independent verifier orchestrator."""

import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import time

WORKSPACE = pathlib.Path("/workspace")
TESTS_DIR = pathlib.Path(__file__).resolve().parent
LOGS_DIR = pathlib.Path("/logs/verifier")

EXPECTED_HASHES = {
    "model.py": "d20a578f9cc657cf04df216961f846383931f921db06521f6655d1c2f42b9fc0",
    "tokenizers.py": "5c41dac5a7f496d19f989177c9d6d4c209d75641afa3ab179c354f087535844e",
    "layers_prefix": "730e748b54d4c6a993e4ba41227a5f6bd08c936ac29ea8c9e84d82410ce30ea6",
    "layers_suffix": "e9f6da814666a6b3a9af83734c05a588a30df74942efc83f1008895a2fda969a",
}

BEGIN_MARKER = b"        # BEGIN COMPILER\n"
END_MARKER = b"        # END COMPILER\n"
WORKER_TIMEOUT_SEC = 560


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_workspace(root: pathlib.Path):
    snap = {}
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root))
        if p.is_file():
            snap[rel] = sha256_bytes(p.read_bytes())
        elif p.is_dir():
            snap[rel] = "<dir>"
    return snap


def write_outputs(cases, families, metrics, extra):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    all_pass = total > 0 and failed == 0 and bool(extra.get("worker_ok", False))
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "metrics": metrics,
        "cases": cases,
        "elapsed_sec": extra.get("elapsed_sec", 0.0),
        "peak_rss_kib": extra.get("peak_rss_kib", 0),
        "reward": 1.0 if all_pass else 0.0,
    }
    (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text("1.0\n" if all_pass else "0.0\n", encoding="utf-8")


def main():
    t0 = time.monotonic()
    cases = []
    families = {}

    def add_case(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Integrity checks on protected modules
    required = ("layers.py", "model.py", "tokenizers.py")
    missing = [name for name in required if not (WORKSPACE / name).is_file()]
    add_case(
        "integrity_and_isolation",
        "protected_files_exist",
        len(missing) == 0,
        "ok" if not missing else f"missing: {missing}",
    )
    if missing:
        write_outputs(cases, families, {}, {"elapsed_sec": round(time.monotonic() - t0, 3), "worker_ok": False})
        return

    model_bytes = (WORKSPACE / "model.py").read_bytes()
    tok_bytes = (WORKSPACE / "tokenizers.py").read_bytes()
    layers_bytes = (WORKSPACE / "layers.py").read_bytes()

    m_ok = sha256_bytes(model_bytes) == EXPECTED_HASHES["model.py"]
    t_ok = sha256_bytes(tok_bytes) == EXPECTED_HASHES["tokenizers.py"]
    add_case("integrity_and_isolation", "model_py_intact", m_ok, "ok" if m_ok else "model.py modified")
    add_case("integrity_and_isolation", "tokenizers_py_intact", t_ok, "ok" if t_ok else "tokenizers.py modified")

    c_begin = layers_bytes.count(BEGIN_MARKER)
    c_end = layers_bytes.count(END_MARKER)
    markers_ok = False
    prefix_bytes = b""
    suffix_bytes = b""
    if c_begin == 1 and c_end == 1:
        i_begin = layers_bytes.index(BEGIN_MARKER) + len(BEGIN_MARKER)
        i_end = layers_bytes.index(END_MARKER)
        if i_begin <= i_end:
            prefix_bytes = layers_bytes[:i_begin]
            suffix_bytes = layers_bytes[i_end:]
            p_ok = sha256_bytes(prefix_bytes) == EXPECTED_HASHES["layers_prefix"]
            s_ok = sha256_bytes(suffix_bytes) == EXPECTED_HASHES["layers_suffix"]
            markers_ok = p_ok and s_ok
            detail = "ok" if markers_ok else f"prefix_ok={p_ok} suffix_ok={s_ok}"
        else:
            detail = "END COMPILER appears before BEGIN COMPILER"
    else:
        detail = f"marker counts begin={c_begin} end={c_end}"
    add_case("integrity_and_isolation", "layers_py_markers_and_outer_bytes", markers_ok, detail)

    if not (m_ok and t_ok and markers_ok):
        write_outputs(cases, families, {}, {"elapsed_sec": round(time.monotonic() - t0, 3), "worker_ok": False})
        return

    ws_before = snapshot_workspace(WORKSPACE)

    # 2. Prepare isolated candidate and untouched reference directories
    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="cache_iso_"))
    try:
        cand_dir = tmp_root / "cand"
        ref_dir = tmp_root / "ref"
        run_dir = tmp_root / "run"
        cand_dir.mkdir(mode=0o755)
        ref_dir.mkdir(mode=0o755)
        run_dir.mkdir(mode=0o755)

        for name, raw in (("layers.py", layers_bytes), ("model.py", model_bytes), ("tokenizers.py", tok_bytes)):
            dst = cand_dir / name
            dst.write_bytes(raw)
            os.chmod(dst, 0o444)

        ref_layers_bytes = prefix_bytes + b"        raise NotImplementedError\n" + suffix_bytes
        for name, raw in (("layers.py", ref_layers_bytes), ("model.py", model_bytes), ("tokenizers.py", tok_bytes)):
            dst = ref_dir / name
            dst.write_bytes(raw)
            os.chmod(dst, 0o444)

        os.chmod(cand_dir, 0o555)
        os.chmod(ref_dir, 0o555)

        out_json = tmp_root / "worker_out.json"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [
            sys.executable,
            str(TESTS_DIR / "worker.py"),
            "--cand-dir",
            str(cand_dir),
            "--ref-dir",
            str(ref_dir),
            "--out-json",
            str(out_json),
        ]

        worker_ok = False
        metrics = {}
        peak_rss_kib = 0

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(run_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT_SEC,
            )
            if out_json.is_file():
                wdata = json.loads(out_json.read_text(encoding="utf-8"))
                for c in wdata.get("cases", []):
                    add_case(c["family"], c["name"], c["passed"], c.get("detail", ""))
                metrics = wdata.get("metrics", {})
                peak_rss_kib = wdata.get("peak_rss_kib", 0)
                worker_ok = bool(wdata.get("ok", False)) and proc.returncode == 0
                if proc.returncode != 0:
                    add_case(
                        "runtime",
                        "worker_exit_code",
                        False,
                        f"rc={proc.returncode} stderr={proc.stderr[-500:]}",
                    )
            else:
                add_case(
                    "runtime",
                    "worker_missing_output",
                    False,
                    f"rc={proc.returncode} stderr={proc.stderr[-500:]}",
                )
        except subprocess.TimeoutExpired:
            add_case("runtime", "worker_timeout", False, f"exceeded {WORKER_TIMEOUT_SEC}s")

        ws_after = snapshot_workspace(WORKSPACE)
        ws_clean = ws_after == ws_before
        add_case(
            "integrity_and_isolation",
            "workspace_unmodified_during_eval",
            ws_clean,
            "ok" if ws_clean else "workspace files changed during verification",
        )
        worker_ok = worker_ok and ws_clean

        write_outputs(
            cases,
            families,
            metrics,
            {
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "peak_rss_kib": peak_rss_kib,
                "worker_ok": worker_ok,
            },
        )
    finally:
        for p in (tmp_root / "cand", tmp_root / "ref"):
            if p.exists():
                try:
                    os.chmod(p, 0o755)
                    for child in p.iterdir():
                        os.chmod(child, 0o644)
                except OSError:
                    pass
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
