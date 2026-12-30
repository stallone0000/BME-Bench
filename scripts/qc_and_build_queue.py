#!/usr/bin/env python3
"""BME-Bench-40 QC, Disk Hygiene, Integrity Re-Hydration, and Queue Builder.

Produces `/data/shared/benchmarks/bme-bench/synth/BME-SEEDS-QUEUE.json` (chmod 664).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.umask(0o002)

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

SEEDS_DIR = core.SEEDS_DIR
PREFETCH_ROOT = core.PREFETCH_ROOT
VERIFIED_JSONL = core.VERIFIED_JSONL
CLASSIFIED_JSONL = core.CLASSIFIED_JSONL
VERIFIED_LOCK = core.LOCK_FILE
CLASSIFIED_LOCK = SEEDS_DIR / ".classified.lock"

SYNTH_DIR = core.BME_ROOT / "synth"
QUEUE_PATH = SYNTH_DIR / "BME-SEEDS-QUEUE.json"
REPORT_PATH = core.LOGS_DIR / "qc_and_queue_report.json"

GPU_COMPOSE_TEMPLATE = "/data/shared/benchmarks/bme-bench/base-images/compose-templates/docker-compose.gpu.yaml"

PURGE_SLUGS = {
    "bme25-aaai-memory-efficient-low-latency-remote-446e38",  # larianog/icu-rppg false positive
}

THEMES_10 = [
    "T01_BSP", "T02_BIIP_TECH", "T03_MIC", "T05_CSB", "T06_CPS",
    "T07_NRE", "T08_BSWS", "T09_BRB", "T10_TDST", "T11_BHI",
]

STACK_BY_THEME: dict[str, tuple[str, str, str]] = {
    # theme -> (stack, stack_label, base_image)
    "T02_BIIP_TECH": (
        "imaging-gpu",
        "BME Imaging & Medical Image Computing (CUDA ARM64)",
        "bmebench-base-imaging-gpu:arm64",
    ),
    "T03_MIC": (
        "imaging-gpu",
        "BME Imaging & Medical Image Computing (CUDA ARM64)",
        "bmebench-base-imaging-gpu:arm64",
    ),
    "T01_BSP": (
        "neuro-signal",
        "BME Biosignals, Neural, Wearables & Informatics (ARM64)",
        "bmebench-base-neuro-signal:arm64",
    ),
    "T07_NRE": (
        "neuro-signal",
        "BME Biosignals, Neural, Wearables & Informatics (ARM64)",
        "bmebench-base-neuro-signal:arm64",
    ),
    "T08_BSWS": (
        "neuro-signal",
        "BME Biosignals, Neural, Wearables & Informatics (ARM64)",
        "bmebench-base-neuro-signal:arm64",
    ),
    "T11_BHI": (
        "neuro-signal",
        "BME Biosignals, Neural, Wearables & Informatics (ARM64)",
        "bmebench-base-neuro-signal:arm64",
    ),
    "T06_CPS": (
        "physics-robotics",
        "BME Cardiopulmonary Physics, Robotics & Therapeutics (ARM64)",
        "bmebench-base-physics-robotics:arm64",
    ),
    "T09_BRB": (
        "physics-robotics",
        "BME Cardiopulmonary Physics, Robotics & Therapeutics (ARM64)",
        "bmebench-base-physics-robotics:arm64",
    ),
    "T10_TDST": (
        "physics-robotics",
        "BME Cardiopulmonary Physics, Robotics & Therapeutics (ARM64)",
        "bmebench-base-physics-robotics:arm64",
    ),
    "T05_CSB": (
        "compbio-gpu",
        "BME Computational & Systems Biology (CUDA ARM64)",
        "bmebench-base-compbio-gpu:arm64",
    ),
}

# Verified clean 2025-2026 rPPG seeds and their curated cross-theme placements for BME-Bench-40
# Mapping: slug -> (assigned_theme, force_priority_tier_or_None, rppg_subrank_bonus)
RPPG_CURATED_PLACEMENTS: dict[str, tuple[str, int | None, float]] = {
    # T08_BSWS: top 2 forced priority_tier=1, PhysLLM backup
    "bme25-iccv-egoppg-heart-rate-estimation-from-ey-12511d": ("T08_BSWS", 1, 50.0),      # egoPPG (ICCV 2025)
    "bme26-icra-ms-rppg-multi-spectral-state-space-m-da91f1": ("T08_BSWS", 1, 45.0),     # MS-rPPG (ICRA 2026)
    "bme26-iclr-physllm-harnessing-large-language-mo-47113d": ("T08_BSWS", None, 35.0),  # PhysLLM (ICLR 2026)
    "bme25-acmmm-to-remember-to-adapt-to-preempt-a-st-922c20": ("T08_BSWS", None, 25.0), # PhysRAP (ACM MM 2025)
    "bme25-ieeetip-advancing-generalizable-remote-physi-1369c4": ("T08_BSWS", None, 20.0), # GREIP (IEEE TIP 2025)
    "bme26-neurips-facephys-state-of-the-heart-learning-920cc1": ("T08_BSWS", None, 10.0), # FacePhys (NeurIPS 2026)
    "bme25-acmmm-gaze-into-the-heart-a-multi-view-vid-475be1": ("T08_BSWS", None, 0.0),  # MCD-rPPG dataset (ACM MM 2025)
    # T01_BSP: top 2 assigned to T01_BSP with priority_tier=1 (+ RhythmMamba naturally 5/5 -> tier 1)
    "bme26-cvpr-phase-net-physics-grounded-harmonic-3e391c": ("T01_BSP", 1, 50.0),       # PHASE-Net (CVPR 2026 Highlight)
    "bme25-ieeejbhi-codephys-robust-video-based-remote-p-ca301b": ("T01_BSP", 1, 45.0),  # CodePhys (IEEE JBHI 2025)
    "bme25-aaai-rhythmmamba-fast-lightweight-and-acc-742b89": ("T01_BSP", 1, 40.0),      # RhythmMamba (AAAI 2025, native 5/5)
    # T02_BIIP_TECH: optical event-RGB pulse wave reconstruction -> priority_tier=1
    "bme26-miccai-fusion-e2pulse-a-multimodal-event-rg-7fc767": ("T02_BIIP_TECH", 1, 50.0), # Fusion-E2Pulse (MICCAI 2026)
    # T06_CPS: multi-task HR/HRV/RF/SpO2 cardiopulmonary -> priority_tier=1
    "bme25-ieeetpami-physmle-generalizable-and-priors-inc-447ee4": ("T06_CPS", 1, 50.0), # PhysMLE (IEEE TPAMI 2025)
}

RPPG_DETECT_RE = re.compile(
    r"\b(rppg|remote\s+photoplethysmogra|imaging\s+photoplethysmogra|ippg|"
    r"remote\s+physiological\s+(?:measurement|sensing|estimation)|"
    r"non[- ]contact\s+pulse\s+wave|eye[- ]tracking\s+cameras.*heart\s+rate)\b",
    re.I,
)

SYSTEMS_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".rs", ".go", ".jl"}
DATASET_ONLY_RE = re.compile(
    r"\b(dataset|benchmark\s+dataset|a\s+large[- ]scale\s+.*dataset|multi[- ]view\s+video\s+dataset|corpus|atlas\s+of)\b",
    re.I,
)
ENG_CORE_RE = re.compile(
    r"\b(solver|simulator|simulation|finite\s+element|\bfem\b|\bcfd\b|hemodynamic|beamforming|"
    r"reconstruction|k-space|inverse\s+problem|kinematics|controller|closed[- ]loop|\bmpc\b|"
    r"dosimetr|optimization|optimal\s+control|kalman|state[- ]space|wavelet|spectral|filtering|"
    r"deconvolution|registration|spike\s+sorting|decoder|alignment|variant\s+call|kernel|cuda|"
    r"real[- ]time|physics[- ]grounded|physics[- ]informed|harmonic|differentiable)\b",
    re.I,
)


def dir_size_bytes(p: Path) -> int:
    total = 0
    if not p.exists():
        return 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def purge_slugs_from_jsonl(path: Path, lock_path: Path, bad_slugs: set[str]) -> int:
    if not path.exists():
        return 0
    removed = 0
    with lock_path.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        try:
            lines = path.read_text(errors="ignore").splitlines()
            kept: list[str] = []
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    kept.append(ln)
                    continue
                if rec.get("slug") in bad_slugs:
                    removed += 1
                    continue
                kept.append(ln)
            tmp = path.with_name(path.name + f".qc_tmp.{os.getpid()}")
            tmp.write_text("\n".join(kept) + ("\n" if kept else ""))
            try:
                os.chmod(tmp, 0o664)
            except Exception:
                pass
            tmp.replace(path)
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)
    return removed


def load_jsonl_locked(path: Path, lock_path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with lock_path.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_SH)
        try:
            rows = []
            for ln in path.read_text(errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
            return rows
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)


def check_seed_disk(row: dict[str, Any]) -> tuple[bool, bool, bool]:
    pdf_p = Path(row.get("local_paper_pdf") or "")
    txt_p = Path(row.get("local_paper_txt") or "")
    rep_p = Path(row.get("local_repo_dir") or "")

    pdf_ok = False
    if pdf_p.is_file() and pdf_p.stat().st_size > 10_000:
        try:
            with pdf_p.open("rb") as f:
                pdf_ok = b"%PDF-" in f.read(128)
        except Exception:
            pdf_ok = False

    txt_ok = txt_p.is_file() and txt_p.stat().st_size > 5_000
    rep_ok = rep_p.is_dir() and any(x.name != ".git" for x in rep_p.iterdir())
    return pdf_ok, txt_ok, rep_ok


def try_rehydrate_seed(row: dict[str, Any]) -> tuple[bool, str]:
    slug = row["slug"]
    pdf_p = Path(row.get("local_paper_pdf") or (PREFETCH_ROOT / slug / "paper.pdf"))
    txt_p = Path(row.get("local_paper_txt") or (PREFETCH_ROOT / slug / "paper.txt"))
    rep_p = Path(row.get("local_repo_dir") or (PREFETCH_ROOT / slug / "upstream-repo"))
    pdir = pdf_p.parent
    pdir.mkdir(parents=True, exist_ok=True)

    pdf_ok, txt_ok, rep_ok = check_seed_disk(row)
    actions: list[str] = []

    if not pdf_ok:
        paper_url = str(row.get("paper_url") or "")
        if not core.download_pdf(paper_url, pdf_p, timeout=30):
            return False, f"pdf_download_failed({paper_url})"
        actions.append("re_pdf")

    if not txt_ok or "re_pdf" in actions:
        pages, txt = core.inspect_pdf(pdf_p, txt_p, min_pages=5, min_chars=14000)
        if not txt:
            return False, f"pdftotext_failed(pages={pages})"
        actions.append(f"re_txt({pages}p)")

    if not rep_ok:
        repo_url = str(row.get("repo_url") or "")
        if rep_p.exists():
            shutil.rmtree(rep_p, ignore_errors=True)
        git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
        try:
            cl = subprocess.run(
                ["git", "clone", "--depth", "1", "--single-branch", repo_url, str(rep_p)],
                env=git_env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if cl.returncode != 0:
                shutil.rmtree(rep_p, ignore_errors=True)
                return False, f"git_clone_failed({cl.stderr.strip()[:100]})"
            actions.append("re_repo")
        except Exception as e:
            shutil.rmtree(rep_p, ignore_errors=True)
            return False, f"git_clone_exc({e})"

    pdf_ok, txt_ok, rep_ok = check_seed_disk(row)
    if pdf_ok and txt_ok and rep_ok:
        return True, "+".join(actions)
    return False, f"post_check_failed(pdf={pdf_ok},txt={txt_ok},repo={rep_ok})"


def compute_suitability_score(row: dict[str, Any], is_rppg: bool, rppg_bonus: float) -> float:
    score = 0.0
    n_files = int(row.get("n_code_files") or 0)
    langs: dict[str, int] = row.get("langs") or {}
    size_kb = int(row.get("repo_size_kb") or 0)
    tier = str(row.get("venue_tier") or "")
    title = str(row.get("title") or "")
    reason = str(row.get("reason") or "")
    repo_url = str(row.get("repo_url") or "")

    # 1. Codebase size sweet spot (prefer 5 <= n_code_files <= 250)
    if 10 <= n_files <= 180:
        score += 30.0
    elif 5 <= n_files < 10 or 180 < n_files <= 250:
        score += 22.0
    elif 250 < n_files <= 400:
        score += 8.0
    elif n_files < 5:
        score -= 12.0
    else:
        score -= 18.0

    # 2. Language / systems / numerical depth
    sys_cnt = sum(int(cnt) for ext, cnt in langs.items() if ext.lower() in SYSTEMS_EXTS)
    py_cnt = int(langs.get(".py", 0))
    rm_only = (py_cnt == 0 and sys_cnt == 0 and (int(langs.get(".r", 0)) + int(langs.get(".m", 0))) > 0)
    if sys_cnt >= 3:
        score += 18.0
    elif sys_cnt >= 1:
        score += 10.0
    if py_cnt >= 4:
        score += 10.0
    elif py_cnt >= 1:
        score += 4.0
    if rm_only:
        score -= 22.0

    # 3. Repo footprint hygiene (penalize giant >100MB repos)
    if 15 <= size_kb <= 40_000:
        score += 8.0
    elif size_kb > 100_000:
        score -= 20.0
    elif size_kb > 60_000:
        score -= 8.0

    # 4. Venue tier prestige
    if tier == "Tier1-CNS":
        score += 14.0
    elif tier == "Tier2-BME":
        score += 11.0
    elif tier == "Tier1-CNS-Broad":
        score += 8.0
    elif tier == "Tier3-CCFA":
        score += 6.0

    # 5. Engineering / physics / numerical / signal / control signal vs pure dataset-only
    blob = f"{title} {reason}"
    if ENG_CORE_RE.search(blob):
        score += 10.0
    if DATASET_ONLY_RE.search(title) or "-dataset" in repo_url.lower():
        if not ENG_CORE_RE.search(title):
            score -= 20.0

    # 6. Slight preference for 2026 freshness
    if int(row.get("pub_year") or 0) == 2026:
        score += 2.0

    # 7. Curated rPPG ordering bonus inside its assigned theme & tier
    if is_rppg:
        score += rppg_bonus

    return round(score, 2)


def main() -> None:
    t0 = time.time()
    print("=== STEP 1: False-Positive Purge & Disk Hygiene ===", flush=True)
    purged_v = purge_slugs_from_jsonl(VERIFIED_JSONL, VERIFIED_LOCK, PURGE_SLUGS)
    purged_c = purge_slugs_from_jsonl(CLASSIFIED_JSONL, CLASSIFIED_LOCK, PURGE_SLUGS)

    reclaimed_fp_bytes = 0
    fp_dirs_removed = 0
    for s in PURGE_SLUGS:
        p = PREFETCH_ROOT / s
        if p.exists():
            reclaimed_fp_bytes += dir_size_bytes(p)
            shutil.rmtree(p, ignore_errors=True)
            fp_dirs_removed += 1

    # Load authoritative snapshots under shared locks AFTER purge
    v_rows = load_jsonl_locked(VERIFIED_JSONL, VERIFIED_LOCK)
    c_rows = load_jsonl_locked(CLASSIFIED_JSONL, CLASSIFIED_LOCK)
    v_by_slug = {r["slug"]: r for r in v_rows}
    c_by_slug = {r["slug"]: r for r in c_rows}

    # Delete stale .tmp-* dirs older than 10 minutes (600s) — NEVER touch active .tmp-*!
    now = time.time()
    stale_tmp_removed = 0
    stale_tmp_bytes = 0
    active_tmp_kept = 0
    for p in list(PREFETCH_ROOT.iterdir()):
        if not p.name.startswith(".tmp-"):
            continue
        try:
            age_s = now - p.stat().st_mtime
        except FileNotFoundError:
            continue
        if age_s > 600:
            stale_tmp_bytes += dir_size_bytes(p)
            shutil.rmtree(p, ignore_errors=True)
            stale_tmp_removed += 1
        else:
            active_tmp_kept += 1

    # Delete prefetched/<slug>/ ONLY for rows clearly marked REJECT_* in CLASSIFIED_SEEDS.jsonl
    valid_slugs = {s for s, r in c_by_slug.items() if r.get("theme") in core.EMBC_THEMES_10}
    reject_dirs_removed = 0
    reject_dirs_bytes = 0
    for s, r in c_by_slug.items():
        th = str(r.get("theme") or "")
        if not th.startswith("REJECT_"):
            continue
        if s in valid_slugs:
            continue
        p = PREFETCH_ROOT / s
        if p.exists() and p.is_dir():
            reject_dirs_bytes += dir_size_bytes(p)
            shutil.rmtree(p, ignore_errors=True)
            reject_dirs_removed += 1

    total_reclaimed_bytes = reclaimed_fp_bytes + stale_tmp_bytes + reject_dirs_bytes
    print(
        f"Purged FP: verified={purged_v}, classified={purged_c}, dirs={fp_dirs_removed} ({reclaimed_fp_bytes/1048576:.1f} MiB)\n"
        f"Stale .tmp-* (>10m): removed={stale_tmp_removed} ({stale_tmp_bytes/1048576:.1f} MiB), active_kept={active_tmp_kept}\n"
        f"REJECT_* prefetched dirs: removed={reject_dirs_removed} ({reject_dirs_bytes/1048576:.1f} MiB)\n"
        f"TOTAL DISK RECLAIMED: {total_reclaimed_bytes/1073741824:.2f} GiB ({total_reclaimed_bytes/1048576:.1f} MiB)",
        flush=True,
    )

    print("\n=== STEP 2: Disk Integrity Check & Re-Hydration ===", flush=True)
    rehydrated: list[dict[str, Any]] = []
    unrecoverable: list[dict[str, Any]] = []
    bad_meta_excluded: list[dict[str, Any]] = []

    valid_classified_rows: list[dict[str, Any]] = []
    for slug, crow in c_by_slug.items():
        theme = str(crow.get("theme") or "")
        if theme not in core.EMBC_THEMES_10:
            continue
        if slug in PURGE_SLUGS:
            continue
        pub_year = int(crow.get("pub_year") or 0)
        venue = str(crow.get("venue") or "")
        if pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
            bad_meta_excluded.append({"slug": slug, "pub_year": pub_year, "venue": venue})
            continue

        # Merge verified fields (repo_size_kb, abstract_snippet, etc.)
        vrow = v_by_slug.get(slug, {})
        merged = {**vrow, **crow}
        if not merged.get("repo_size_kb"):
            rep_p = Path(merged.get("local_repo_dir") or "")
            if rep_p.is_dir():
                merged["repo_size_kb"] = dir_size_bytes(rep_p) // 1024

        pdf_ok, txt_ok, rep_ok = check_seed_disk(merged)
        if not (pdf_ok and txt_ok and rep_ok):
            print(f"  Missing disk files for {slug} (pdf={pdf_ok}, txt={txt_ok}, repo={rep_ok}) — attempting re-hydration...", flush=True)
            ok, msg = try_rehydrate_seed(merged)
            if ok:
                rep_p = Path(merged.get("local_repo_dir") or "")
                merged["repo_size_kb"] = dir_size_bytes(rep_p) // 1024
                rehydrated.append({"slug": slug, "theme": theme, "actions": msg})
                print(f"    -> REHYDRATED {slug}: {msg}", flush=True)
            else:
                unrecoverable.append({"slug": slug, "theme": theme, "bme_score": crow.get("bme_score"), "eng_depth": crow.get("eng_depth"), "error": msg})
                print(f"    -> UNRECOVERABLE {slug}: {msg} (excluded from queue)", flush=True)
                continue

        valid_classified_rows.append(merged)

    print(
        f"Integrity checked: valid_disk_ok={len(valid_classified_rows)} | rehydrated={len(rehydrated)} "
        f"| unrecoverable={len(unrecoverable)} | bad_meta={len(bad_meta_excluded)}",
        flush=True,
    )

    print("\n=== STEP 3: Build Priority-Ranked 10-Theme Balanced BME-SEEDS-QUEUE.json ===", flush=True)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rppg_entries_summary: list[dict[str, Any]] = []
    skipped_low_score = 0

    for row in valid_classified_rows:
        slug = row["slug"]
        bs = int(row.get("bme_score") or 0)
        ed = int(row.get("eng_depth") or 0)

        # Strict inclusion gate: bme_score >= 4 AND eng_depth >= 4
        if bs < 4 or ed < 4:
            skipped_low_score += 1
            continue

        # Base priority tier from 6luna scores
        if bs == 5 and ed == 5:
            ptier = 1
        elif bs == 5 and ed == 4:
            ptier = 2
        else:
            ptier = 3

        # rPPG detection & curated cross-theme assignment
        is_rppg = False
        rppg_bonus = 0.0
        subdomain = str(row["theme"])

        if slug in RPPG_CURATED_PLACEMENTS:
            is_rppg = True
            assigned_sd, forced_tier, rppg_bonus = RPPG_CURATED_PLACEMENTS[slug]
            subdomain = assigned_sd
            if forced_tier is not None:
                ptier = min(ptier, forced_tier)
        elif row.get("source_channel") == "rppg_dedicated":
            is_rppg = True
        elif RPPG_DETECT_RE.search(f"{row.get('title','')} {row.get('reason','')}") and "heartian" not in slug.lower():
            is_rppg = True

        stack, stack_label, base_image = STACK_BY_THEME[subdomain]
        needs_gpu = bool(row.get("needs_gpu", False))
        compose_template = GPU_COMPOSE_TEMPLATE if needs_gpu else ""
        suit_score = compute_suitability_score(row, is_rppg=is_rppg, rppg_bonus=rppg_bonus)

        entry = {
            "slug": slug,
            "subdomain": subdomain,
            "original_classified_theme": str(row["theme"]),
            "title": str(row.get("title") or ""),
            "venue": str(row.get("venue") or ""),
            "venue_tier": str(row.get("venue_tier") or core.VENUE_TIERS[row["venue"]]),
            "pub_year": int(row["pub_year"]),
            "doi": str(row.get("doi") or ""),
            "paper_url": str(row.get("paper_url") or ""),
            "repo_url": str(row.get("repo_url") or ""),
            "head_sha": str(row.get("head_sha") or ""),
            "local_paper_pdf": str(row.get("local_paper_pdf") or ""),
            "local_paper_txt": str(row.get("local_paper_txt") or ""),
            "local_repo_dir": str(row.get("local_repo_dir") or ""),
            "pdf_pages": int(row.get("pdf_pages") or 0),
            "n_code_files": int(row.get("n_code_files") or 0),
            "langs": row.get("langs") or {},
            "repo_size_kb": int(row.get("repo_size_kb") or 0),
            "bme_score": bs,
            "eng_depth": ed,
            "needs_gpu": needs_gpu,
            "is_rppg": is_rppg,
            "priority_tier": ptier,
            "queue_rank": 0,  # filled after sorting
            "suitability_score": suit_score,
            "stack": stack,
            "stack_label": stack_label,
            "base_image": base_image,
            "compose_template": compose_template,
            "source_channel": str(row.get("source_channel") or ""),
            "reason": str(row.get("reason") or ""),
        }
        buckets[subdomain].append(entry)

    # Sort each theme strictly by (priority_tier asc, suitability_score desc, n_code_files desc, slug asc)
    for sd in THEMES_10:
        buckets[sd].sort(key=lambda e: (e["priority_tier"], -e["suitability_score"], -e["n_code_files"], e["slug"]))

    # Round-robin interleave across the 10 themes so queue_rank is balanced globally while preserving exact per-theme order!
    interleaved: list[dict[str, Any]] = []
    max_len = max((len(buckets[sd]) for sd in THEMES_10), default=0)
    for idx in range(max_len):
        for sd in THEMES_10:
            if idx < len(buckets[sd]):
                interleaved.append(buckets[sd][idx])

    for rank, e in enumerate(interleaved, 1):
        e["queue_rank"] = rank

    # Build by_theme breakdown and rppg_seeds summary list
    by_theme_summary: dict[str, dict[str, int]] = {}
    for sd in THEMES_10:
        rows_sd = buckets[sd]
        by_theme_summary[sd] = {
            "total": len(rows_sd),
            "tier1_5_5": sum(1 for x in rows_sd if x["priority_tier"] == 1),
            "tier2_5_4": sum(1 for x in rows_sd if x["priority_tier"] == 2),
            "tier3_4_4plus": sum(1 for x in rows_sd if x["priority_tier"] == 3),
            "rppg_total": sum(1 for x in rows_sd if x["is_rppg"]),
            "rppg_tier1": sum(1 for x in rows_sd if x["is_rppg"] and x["priority_tier"] == 1),
            "needs_gpu": sum(1 for x in rows_sd if x["needs_gpu"]),
        }

    rppg_seeds = [
        {
            "slug": e["slug"],
            "subdomain": e["subdomain"],
            "priority_tier": e["priority_tier"],
            "queue_rank": e["queue_rank"],
            "title": e["title"],
            "venue": e["venue"],
            "pub_year": e["pub_year"],
            "repo_url": e["repo_url"],
            "n_code_files": e["n_code_files"],
            "bme_score": e["bme_score"],
            "eng_depth": e["eng_depth"],
            "stack": e["stack"],
            "base_image": e["base_image"],
        }
        for e in interleaved
        if e["is_rppg"]
    ]

    queue_doc = {
        "generated_utc": core.utc_now(),
        "total_seeds": len(interleaved),
        "by_theme": by_theme_summary,
        "rppg_seeds": rppg_seeds,
        "seeds": interleaved,
    }

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    tmp_q = QUEUE_PATH.with_name(QUEUE_PATH.name + f".tmp.{os.getpid()}")
    tmp_q.write_text(json.dumps(queue_doc, ensure_ascii=False, indent=2) + "\n")
    os.chmod(tmp_q, 0o664)
    tmp_q.replace(QUEUE_PATH)
    os.chmod(QUEUE_PATH, 0o664)

    # Post-write strict validation
    reloaded = json.loads(QUEUE_PATH.read_text())
    assert reloaded["total_seeds"] == len(reloaded["seeds"]) > 0
    seen_slugs: set[str] = set()
    for e in reloaded["seeds"]:
        assert e["slug"] not in seen_slugs
        seen_slugs.add(e["slug"])
        assert e["slug"] not in PURGE_SLUGS
        assert e["subdomain"] in core.EMBC_THEMES_10
        assert e["pub_year"] in (2025, 2026)
        assert e["venue"] in core.VENUE_TIERS
        assert e["bme_score"] >= 4 and e["eng_depth"] >= 4
        assert e["priority_tier"] in (1, 2, 3)
        assert Path(e["local_paper_pdf"]).is_file()
        assert Path(e["local_paper_txt"]).is_file()
        assert Path(e["local_repo_dir"]).is_dir()
        if e["needs_gpu"]:
            assert e["compose_template"] == GPU_COMPOSE_TEMPLATE
        else:
            assert e["compose_template"] == ""

    mode_oct = oct(os.stat(QUEUE_PATH).st_mode & 0o777)
    disk_free_gib = shutil.disk_usage(core.BME_ROOT).free / (1024 ** 3)

    report = {
        "finished_utc": core.utc_now(),
        "elapsed_sec": round(time.time() - t0, 1),
        "queue_path": str(QUEUE_PATH),
        "queue_mode": mode_oct,
        "disk_free_gib_after": round(disk_free_gib, 1),
        "cleanup": {
            "fp_purged_verified": purged_v,
            "fp_purged_classified": purged_c,
            "fp_dirs_removed": fp_dirs_removed,
            "fp_reclaimed_mib": round(reclaimed_fp_bytes / 1048576, 2),
            "stale_tmp_removed": stale_tmp_removed,
            "stale_tmp_reclaimed_mib": round(stale_tmp_bytes / 1048576, 2),
            "active_tmp_kept": active_tmp_kept,
            "reject_dirs_removed": reject_dirs_removed,
            "reject_reclaimed_mib": round(reject_dirs_bytes / 1048576, 2),
            "total_reclaimed_mib": round(total_reclaimed_bytes / 1048576, 2),
            "total_reclaimed_gib": round(total_reclaimed_bytes / 1073741824, 3),
        },
        "integrity": {
            "valid_disk_verified": len(valid_classified_rows),
            "rehydrated_count": len(rehydrated),
            "rehydrated": rehydrated,
            "unrecoverable_count": len(unrecoverable),
            "unrecoverable": unrecoverable,
            "bad_meta_excluded": bad_meta_excluded,
            "skipped_below_4_4": skipped_low_score,
        },
        "queue_summary": {
            "total_seeds": reloaded["total_seeds"],
            "tier1_total": sum(v["tier1_5_5"] for v in by_theme_summary.values()),
            "tier2_total": sum(v["tier2_5_4"] for v in by_theme_summary.values()),
            "tier3_total": sum(v["tier3_4_4plus"] for v in by_theme_summary.values()),
            "rppg_total": len(rppg_seeds),
            "by_theme": by_theme_summary,
            "rppg_seeds": rppg_seeds,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print("\n=== STEP 4: VALIDATION PASSED 100% ===")
    print(f"Written: {QUEUE_PATH} (mode={mode_oct}, total_seeds={reloaded['total_seeds']}, disk_free={disk_free_gib:.1f} GiB)")
    print("\nPer-Theme Breakdown:")
    for sd in THEMES_10:
        s = by_theme_summary[sd]
        print(
            f"  {sd:14s} | total={s['total']:3d} | tier1(5/5)={s['tier1_5_5']:3d} | tier2(5/4)={s['tier2_5_4']:3d} "
            f"| tier3(4/4+)={s['tier3_4_4plus']:2d} | rppg={s['rppg_total']} (t1={s['rppg_tier1']}) | gpu={s['needs_gpu']:3d}"
        )
    print("\nrPPG Seeds Placed in Queue:")
    for r in rppg_seeds:
        print(
            f"  rank={r['queue_rank']:4d} | {r['subdomain']:14s} | T{r['priority_tier']} | {r['venue']:10s} {r['pub_year']} "
            f"| files={r['n_code_files']:3d} | {r['stack']:16s} | {r['slug']}"
        )
    print("\nTop 4 Priority-1 Seeds Per Theme:")
    for sd in THEMES_10:
        print(f"  [{sd}]")
        for e in buckets[sd][:4]:
            rtag = " [rPPG]" if e["is_rppg"] else ""
            print(
                f"    T{e['priority_tier']} rank={e['queue_rank']:3d} score={e['suitability_score']:5.1f}{rtag} "
                f"| {e['venue']} {e['pub_year']} | {e['bme_score']}/{e['eng_depth']} | files={e['n_code_files']:3d} | {e['title'][:65]}"
            )


if __name__ == "__main__":
    main()
