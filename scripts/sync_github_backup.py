#!/usr/bin/env python3
"""Atomic stage-snapshot sync for BME-Bench private GitHub backup repository.

Syncs all resumable BME-Bench project assets from /data/shared/benchmarks/bme-bench
into /data/shared/benchmarks/bme-bench-backup-repo, verifies zero secret-shaped files
and zero files >= 95 MB, and creates a clean git commit ready to push.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path("/data/shared/benchmarks/bme-bench")
DST = Path("/data/shared/benchmarks/bme-bench-backup-repo")
MASTER_PLAN = Path(
    "/home/zhousongtang/.raft/agents/da8fb2af-d022-44a7-b75b-209646cad32c/artifacts/bme-bench-plan/BME-Bench-Master-Plan.md"
)

MAX_FILE_BYTES = 95 * 1024 * 1024  # 95 MiB (strictly below GitHub 100 MB limit)
SECRET_RE = re.compile(
    r"(?:github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{30,}|(?<![A-Za-z0-9_-])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9]{24,}|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----)"
)


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check, text=True, capture_output=True)


def rsync_dir(src_sub: Path, dst_sub: Path, extra_excludes: list[str] | None = None) -> None:
    if not src_sub.exists():
        return
    dst_sub.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync",
        "-rlptD",
        "--delete",
        "--ignore-errors",
        "--exclude=.git",
        "--exclude=__pycache__/",
        "--exclude=*.pyc",
        "--exclude=*.sock",
        "--exclude=*.lock",
        "--exclude=auth.json",
        "--exclude=.env",
    ]
    for ex in extra_excludes or []:
        cmd.append(f"--exclude={ex}")
    cmd += [f"{src_sub}/", f"{dst_sub}/"]
    p = run(cmd, check=False)
    if p.returncode not in (0, 23, 24):
        raise subprocess.CalledProcessError(p.returncode, cmd, p.stdout, p.stderr)
    if p.returncode in (23, 24) and p.stderr:
        sys.stderr.write(f"[rsync warn rc={p.returncode} on {src_sub.name}]: {p.stderr[:400]}\n")


def copy_state_atomic(src_state: Path, lock_path: Path, dst_state: Path) -> dict:
    dst_state.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_SH)
        try:
            raw = src_state.read_bytes()
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)
    dst_state.write_bytes(raw)
    return json.loads(raw.decode("utf-8"))


def write_readme(st: dict) -> None:
    tasks = st.get("tasks", {})
    fin = [t for t in tasks.values() if t.get("state") == "FINALIZED"]
    ctrl_p = SRC / "synth/CONTROL.sql.json"
    ctrl = json.loads(ctrl_p.read_text()) if ctrl_p.exists() else {}
    tgt_total = int(ctrl.get("target_finalized_total", 100))
    sd_tgt = int(ctrl.get("subdomain_target", 10))
    themes = [
        "T01_BSP", "T02_BIIP_TECH", "T03_MIC", "T05_CSB", "T06_CPS",
        "T07_NRE", "T08_BSWS", "T09_BRB", "T10_TDST", "T11_BHI",
    ]
    rows = []
    for th in themes:
        n_fin = sum(1 for t in fin if t.get("subdomain") == th)
        rows.append(f"| `{th}` | {n_fin} / {sd_tgt} |")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    readme = f"""# BME-Bench Backup Snapshot

Automated stage backup of **BME-Bench** (10 official IEEE EMBC 2025 executable themes, balanced scaling, 2025-2026 paper+repo grounded, Harbor 0.28.0 + `gpt-6.2-sol medium` difficulty gate).

- **Snapshot UTC**: `{now_utc}`
- **Finalized**: `{len(fin)} / {tgt_total}`

## Theme Progress
| Theme | Finalized |
|---|---:|
{chr(10).join(rows)}

## Directory Layout
- `tasks/` — Synthesized Harbor 0.28.0 tasks (`instruction.md`, `task.toml`, `environment/`, `solution/`, `tests/`).
- `easy-pool/` — Archived Round 0/1/2 snapshots solved by `gpt-6.2-sol medium` before structural hardening.
- `authoring/` — Provenance (`PROVENANCE.md`), Role A/B/C reports & status JSONs, Harbor gate receipts, wrong-control scripts (`paper.pdf`/`upstream-repo` symlinks point to local `prefetched/` cache).
- `synth/` — Orchestrator (`bme_synth_worker.py`, `bme_harbor_gate.py`), `CONTROL*.json`, `prompts/`, atomic `STATE.json`, `BME-SEEDS-QUEUE.json`, and JSONL ledgers (`BME-FINALIZED.jsonl`, `BME-GATE-LEDGER.jsonl`, `BME-EVOLUTION-ARCHIVE.jsonl`, `BME-ROLE-AUDIT.jsonl`, `BME-SKIPPED.jsonl`, `STATUS.md`).
- `base-images/` — All 5 Docker base image recipes (`common`, `imaging-gpu`, `neuro-signal`, `physics-robotics`, `compbio-gpu`) + `compose-templates/docker-compose.gpu.yaml`.
- `scripts/` & `seeds/` — 2025-2026 BME seed harvesting & QC scripts and manifests.
- `docs/` — `BME-Bench-Master-Plan.md`.
- `PROGRESS.md` — Full chronological synthesis progress log.

## Excluded (Oversized / Ephemeral)
- `prefetched/` (~95 GB raw paper PDFs & upstream git clones; reproducible via `BME-SEEDS-QUEUE.json` URLs/commits or direct rsync).
- `synth/harbor-jobs/`, `synth/logs/`, `synth/*-verify-jobs/`, `synth/a-repair-jobs/`, `logs/`, `synth/run/`, `*.lock`, and local auth files.

## Resuming on Another Server
1. Rebuild the 5 base images under `base-images/` (or copy them via `docker save`/`load`).
2. Restore this repo into `/data/shared/benchmarks/bme-bench/` (or adjust `BME_ROOT` in `synth/bme_synth_worker.py` and `synth/bme_harbor_gate.py`).
3. Re-hydrate any needed active seed under `prefetched/` from `synth/BME-SEEDS-QUEUE.json` (finalized tasks in `tasks/` are already completely self-contained and offline-reproducible).
4. Start the OpenAI proxy socket and `bme_synth_worker.py --kind codex|harbor --shard ...`.
"""
    (DST / "README.md").write_text(readme, encoding="utf-8")


def audit_repo_before_commit() -> tuple[int, list[str], list[str]]:
    oversized: list[str] = []
    secret_hits: list[str] = []
    total_files = 0
    for root, dirs, files in os.walk(DST):
        if ".git" in dirs:
            dirs.remove(".git")
        for fn in files:
            p = Path(root) / fn
            if p.is_symlink():
                total_files += 1
                continue
            total_files += 1
            sz = p.stat().st_size
            if sz >= MAX_FILE_BYTES:
                oversized.append(f"{p.relative_to(DST)} ({sz / (1024*1024):.1f} MiB)")
            # Scan text-sized files (< 5 MiB) for secret patterns
            if sz < 5 * 1024 * 1024 and p.suffix.lower() not in (
                ".bin", ".npz", ".npy", ".pt", ".pth", ".onnx", ".png", ".jpg", ".gz", ".zip", ".pdf", ".so", ".o", ".whl"
            ):
                try:
                    data = p.read_bytes()
                    if b"\x00" in data[:4096]:
                        continue
                    txt = data.decode("utf-8", errors="ignore")
                    if SECRET_RE.search(txt):
                        secret_hits.append(str(p.relative_to(DST)))
                except Exception:
                    pass
    return total_files, oversized, secret_hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true", help="Push main to configured SSH origin after committing")
    args = ap.parse_args()

    DST.mkdir(parents=True, exist_ok=True)
    if not (DST / ".git").exists():
        run(["git", "init", "-b", "main"], cwd=DST)
        run(["git", "config", "user.name", "BME-Bench Backup"], cwd=DST)
        run(["git", "config", "user.email", "bme-bench@local"], cwd=DST)

    # 1. Core directories
    rsync_dir(SRC / "tasks", DST / "tasks")
    rsync_dir(SRC / "easy-pool", DST / "easy-pool")
    rsync_dir(SRC / "authoring", DST / "authoring", extra_excludes=["*.so", "*.o", "*.a", "logs/verifier/"])
    rsync_dir(SRC / "base-images", DST / "base-images")
    rsync_dir(SRC / "scripts", DST / "scripts")
    rsync_dir(SRC / "seeds", DST / "seeds")
    rsync_dir(SRC / "synth/prompts", DST / "synth/prompts")

    # 2. Synth core scripts, configs, ledgers (excluding ephemeral jobs/logs/sockets/bridge)
    (DST / "synth").mkdir(parents=True, exist_ok=True)
    for fn in (
        "bme_synth_worker.py",
        "bme_harbor_gate.py",
        "CONTROL.json",
        "CONTROL.sql.json",
        "run_sql_shard.sh",
        "BME-SEEDS-QUEUE.json",
        "BME-FINALIZED.jsonl",
        "BME-GATE-LEDGER.jsonl",
        "BME-EVOLUTION-ARCHIVE.jsonl",
        "BME-ROLE-AUDIT.jsonl",
        "BME-SKIPPED.jsonl",
        "STATUS.md",
    ):
        sp = SRC / "synth" / fn
        if sp.exists():
            shutil.copy2(sp, DST / "synth" / fn)

    # 3. Atomic STATE.json snapshot under STATE.lock
    st = copy_state_atomic(SRC / "synth/STATE.json", SRC / "synth/STATE.lock", DST / "synth/STATE.json")

    # 4. Top-level docs, release manifests & progress
    for top_fn in ("PROGRESS.md", "BME-BENCH-40-MANIFEST.json", "BME-BENCH-40-REPORT.md"):
        if (SRC / top_fn).exists():
            shutil.copy2(SRC / top_fn, DST / top_fn)
    if MASTER_PLAN.exists():
        (DST / "docs").mkdir(exist_ok=True)
        shutil.copy2(MASTER_PLAN, DST / "docs/BME-Bench-Master-Plan.md")

    write_readme(st)

    # 5. Remove any oversized files if ever encountered? Better: fail loudly before committing.
    total_files, oversized, secret_hits = audit_repo_before_commit()
    if oversized:
        print("ERROR: Oversized files >= 95 MiB found:", oversized, file=sys.stderr)
        return 2
    if secret_hits:
        print("ERROR: Potential secret patterns found in:", secret_hits, file=sys.stderr)
        return 3

    run(["git", "add", "-A"], cwd=DST)
    diff_chk = run(["git", "diff", "--cached", "--quiet"], cwd=DST, check=False)
    fin_cnt = sum(1 for t in st.get("tasks", {}).values() if t.get("state") == "FINALIZED")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    ctrl_p = SRC / "synth/CONTROL.sql.json"
    ctrl = json.loads(ctrl_p.read_text()) if ctrl_p.exists() else {}
    tgt_total = int(ctrl.get("target_finalized_total", 100))
    if diff_chk.returncode != 0:
        msg = f"backup: BME-Bench snapshot ({fin_cnt}/{tgt_total} finalized, {now_utc})"
        run(["git", "commit", "-m", msg], cwd=DST)
        committed = True
    else:
        committed = False

    pushed = False
    if args.push:
        run(["git", "push", "-u", "origin", "main"], cwd=DST)
        pushed = True

    du = run(["du", "-sh", str(DST)]).stdout.split()[0]
    head = run(["git", "rev-parse", "--short", "HEAD"], cwd=DST).stdout.strip()
    print(json.dumps({
        "ok": True,
        "repo": str(DST),
        "head": head,
        "committed": committed,
        "pushed": pushed,
        "finalized": fin_cnt,
        "total_files": total_files,
        "size": du,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
