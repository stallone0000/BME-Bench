#!/usr/bin/env python3
"""Parallel batch classifier using `codex exec -m gpt-6-luna` for BME-Bench 10 Official IEEE EMBC 2025 Themes."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

CLASS_LOCK = core.SEEDS_DIR / ".classified.lock"
DASH_JSON = core.SEEDS_DIR / "SEED_POOL_DASHBOARD.json"
DASH_MD = core.SEEDS_DIR / "SEED_POOL_DASHBOARD.md"

VALID_THEMES = set(core.EMBC_THEMES_10.keys()) | {
    "REJECT_NON_BME",
    "REJECT_WETLAB",
    "REJECT_SURVEY_OR_TOY",
}

SYSTEM_RUBRIC = """You are a strict Biomedical Engineering (BME) expert classifying verified 2025-2026 research papers + official open-source codebases into EXACTLY ONE of the 10 Official IEEE EMBC 2025 Executable Themes (or a REJECT label).

Official IEEE EMBC 2025 10 Themes:
- T01_BSP: Theme 1 — Biomedical Signal Processing (ECG/fECG, EEG/MEG, EMG, PPG waveform filtering, source separation, denoising, spectral/time-frequency physiological signal processing algorithms)
- T02_BIIP_TECH: Theme 2 — Biomedical Imaging Technology (MRI k-space/CS/parallel/motion recon, CT/CBCT low-dose/sparse-view/MAR recon, PET/SPECT recon, Ultrasound beamforming, Photoacoustic/OCT/Super-resolution microscopy/Optical tomography/Photon transport MCX physics & inverse reconstruction)
- T03_MIC: Theme 3 — Medical Image Computing (3D/4D medical image registration, organ/vessel/tumor segmentation, whole-slide histopathology WSI computing, computer-aided detection/diagnosis from medical images, 2D-3D surgical image navigation/tracking)
- T05_CSB: Theme 5 — Systems, Computational and Synthetic Biology (bioinformatics algorithms, sequencing/alignment/variant/long-read kernels, single-cell/spatial transcriptomics & multi-omics pipelines, protein/RNA/antibody/molecular computational design, multiscale systems biology)
- T06_CPS: Theme 6 — Cardiopulmonary Systems and Physiology-based Engineering (cardiovascular CFD/hemodynamics, blood flow/WSS/FFR modeling, cardiac electrophysiology/mechanics PDEs, arrhythmia biophysics, respiratory mechanics & pulmonary/ventilator physiological modeling)
- T07_NRE: Theme 7 — Brain, Neural and Rehabilitation Engineering (brain-computer interfaces BCI, Neuropixels spike sorting & drift tracking, intracortical/ECoG/SEEG/EEG motor/speech neural decoding, DBS/TMS/tDCS electric field & neuromodulation modeling, neural prosthetics & neurorehabilitation)
- T08_BSWS: Theme 8 — Wearable Biomedical Sensors, Ubiquitous Computing, and Human-Machine Interfaces (wearable/mobile/contactless RF/acoustic/PPG/IMU physiological sensing systems, motion-robust edge vital-sign monitoring, cuffless BP/SpO2 wearables, sEMG/tactile/wearable HMI)
- T09_BRB: Theme 9 — Robotics, Biomechanics, Assistive and Augmentative Technologies (surgical robots, continuum/tendon/concentric-tube robot kinematics & control, needle steering, rehabilitation exoskeletons & powered prostheses, musculoskeletal inverse dynamics, soft-tissue/orthopedic/injury biomechanics & FEM)
- T10_TDST: Theme 10 — Therapeutic and Diagnostic Technologies (radiotherapy IMRT/VMAT/proton dose-volume optimization, closed-loop therapy control like artificial pancreas/insulin MPC/anesthesia/vasopressor control, HIFU/RF thermal ablation modeling, point-of-care/computational diagnostic devices & drug-delivery PK/PD engineering)
- T11_BHI: Theme 11 — Biomedical and Health Informatics and Clinical Decision Support Systems (ICU/EHR multimodal clinical risk/sepsis/early-warning systems, clinical digital twins, medical NLP/VLM clinical decision support, DICOM/HL7-FHIR interoperability, privacy-preserving/federated medical data systems)

Reject labels (use ONLY when clearly ineligible):
- REJECT_NON_BME: Not biomedical/healthcare/life-science engineering (e.g., general CV/NLP, autonomous driving, robotics unrelated to medicine/rehab, pure plant/ecology/astronomy/finance)
- REJECT_WETLAB: Pure wet-lab/materials/animal bench paper whose repo only contains plotting scripts or small statistical tables with no computational engineering algorithm/system
- REJECT_SURVEY_OR_TOY: Survey/review paper or trivial wrapper with no substantial engineering core

Classification tie-breaking rules:
- Imaging reconstruction / physics / optics / microscopy inverse problem -> T02_BIIP_TECH (NOT T03_MIC)
- Image segmentation / registration / pathology / surgical vision analysis -> T03_MIC (NOT T02_BIIP_TECH)
- Cardiovascular/respiratory physics/CFD/EP/hemodynamic modeling -> T06_CPS (even if using medical images as geometry input!)
- BCI / spike sorting / neural stimulation / neurorehab -> T07_NRE (over T01_BSP if neural interface/BCI/rehab is central)
- Wearable/mobile/contactless sensing device & edge health monitoring -> T08_BSWS (over T01_BSP if wearable/mobile sensing system is central)
- Pure offline physiological waveform signal-processing algorithm (ECG/EEG/EMG/PPG DSP) -> T01_BSP
- Surgical/rehab robotics OR musculoskeletal/tissue biomechanics -> T09_BRB
- Closed-loop clinical therapy control / radiotherapy planning / ablation / diagnostic instrumentation -> T10_TDST
- EHR/ICU/clinical decision support / medical informatics / federated health systems -> T11_BHI

Return ONLY a valid JSON array (no markdown fences, no commentary) with one object per input paper:
[{"slug":"...","theme":"T01_BSP","bme_score":5,"eng_depth":4,"needs_gpu":false,"reason":"..."}]
"""


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for ln in path.read_text(errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            pass
    return rows


def extract_json_array(raw: str) -> list[dict]:
    raw = raw.strip()
    # Strip markdown fences if present
    m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", raw, re.S)
    if m:
        raw = m.group(1)
    else:
        i = raw.find("[")
        j = raw.rfind("]")
        if i >= 0 and j > i:
            raw = raw[i : j + 1]
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Not a JSON list")
    return data


def classify_batch(batch: list[dict], worker_id: int) -> list[dict]:
    compact_items = []
    by_slug = {}
    for s in batch:
        by_slug[s["slug"]] = s
        compact_items.append({
            "slug": s["slug"],
            "title": s["title"],
            "venue": f"{s['venue']} ({s['pub_year']})",
            "langs": s.get("langs", {}),
            "n_code_files": s.get("n_code_files", 0),
            "hint_theme": s.get("hint_theme", ""),
            "abstract": (s.get("abstract_snippet") or "")[:950],
            "readme": (s.get("readme_snippet") or "")[:500],
        })

    prompt = SYSTEM_RUBRIC + "\n\nPapers to classify:\n" + json.dumps(compact_items, ensure_ascii=False)

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)

    try:
        cmd = [
            "codex", "exec",
            "-m", "gpt-6-luna",
            "-c", 'model_reasoning_effort="low"',
            "--sandbox", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-o", str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=180,
        )
        raw = out_path.read_text(errors="ignore").strip() if out_path.exists() else ""
        if not raw:
            raw = proc.stdout
        parsed = extract_json_array(raw)
        results = []
        for item in parsed:
            slug = str(item.get("slug") or "").strip()
            theme = str(item.get("theme") or "").strip()
            if slug not in by_slug or theme not in VALID_THEMES:
                continue
            src = by_slug[slug]
            results.append({
                "slug": slug,
                "title": src["title"],
                "venue": src["venue"],
                "venue_tier": src["venue_tier"],
                "pub_year": src["pub_year"],
                "doi": src.get("doi", ""),
                "paper_url": src["paper_url"],
                "repo_url": src["repo_url"],
                "head_sha": src["head_sha"],
                "pdf_pages": src["pdf_pages"],
                "txt_chars": src["txt_chars"],
                "n_code_files": src["n_code_files"],
                "langs": src.get("langs", {}),
                "local_paper_pdf": src["local_paper_pdf"],
                "local_paper_txt": src["local_paper_txt"],
                "local_repo_dir": src["local_repo_dir"],
                "source_channel": src["source_channel"],
                "verify_reason": src["verify_reason"],
                "theme": theme,
                "theme_name_en": core.EMBC_THEMES_10[theme]["name_en"] if theme in core.EMBC_THEMES_10 else theme,
                "theme_name_zh": core.EMBC_THEMES_10[theme]["name_zh"] if theme in core.EMBC_THEMES_10 else theme,
                "bme_score": int(item.get("bme_score") or 3),
                "eng_depth": int(item.get("eng_depth") or 3),
                "needs_gpu": bool(item.get("needs_gpu", False)),
                "reason": str(item.get("reason") or "")[:300],
                "classified_by": "codex:gpt-6-luna",
                "classified_utc": core.utc_now(),
            })
        print(f"[6luna w{worker_id}] batch={len(batch)} -> parsed={len(results)}", flush=True)
        return results
    except Exception as e:
        print(f"[6luna w{worker_id}] ERR: {e}", flush=True)
        return []
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass


def write_classified_and_dashboard(new_rows: list[dict]) -> dict:
    with CLASS_LOCK.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        try:
            existing = load_jsonl(core.CLASSIFIED_JSONL)
            seen = {r["slug"] for r in existing}
            added = 0
            with core.CLASSIFIED_JSONL.open("a") as out:
                for r in new_rows:
                    if r["slug"] not in seen:
                        out.write(json.dumps(r, ensure_ascii=False) + "\n")
                        existing.append(r)
                        seen.add(r["slug"])
                        added += 1
                out.flush()

            accepted = [r for r in existing if r["theme"] in core.EMBC_THEMES_10 and r["pub_year"] in (2025, 2026)]
            rejected = [r for r in existing if r["theme"] not in core.EMBC_THEMES_10]
            high_q = [r for r in accepted if r.get("bme_score", 0) >= 4 and r.get("eng_depth", 0) >= 3]

            by_theme = {k: 0 for k in core.EMBC_THEMES_10}
            by_theme_hq = {k: 0 for k in core.EMBC_THEMES_10}
            for r in accepted:
                by_theme[r["theme"]] += 1
            for r in high_q:
                by_theme_hq[r["theme"]] += 1

            summary = {
                "updated_utc": core.utc_now(),
                "total_verified_raw": len(load_jsonl(core.VERIFIED_JSONL)),
                "total_classified": len(existing),
                "total_accepted_bme_2025_2026": len(accepted),
                "total_high_quality": len(high_q),
                "total_rejected": len(rejected),
                "by_theme": by_theme,
                "by_theme_high_quality": by_theme_hq,
                "by_year": dict(Counter(str(r["pub_year"]) for r in accepted)),
                "by_tier": dict(Counter(r["venue_tier"] for r in accepted)),
                "by_venue_top25": dict(Counter(r["venue"] for r in accepted).most_common(25)),
                "by_channel": dict(Counter(r["source_channel"] for r in accepted)),
                "by_reject_reason": dict(Counter(r["theme"] for r in rejected)),
                "needs_gpu_count": sum(1 for r in accepted if r.get("needs_gpu")),
                "min_theme_count": min(by_theme.values()) if by_theme else 0,
                "max_theme_count": max(by_theme.values()) if by_theme else 0,
            }
            DASH_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

            lines = [
                "# BME-Bench 2025–2026 种子池实时统计面板（Codex `gpt-6-luna` 分类）",
                "",
                f"- 更新时间 (UTC): `{summary['updated_utc']}`",
                f"- 原始核验落盘（全文PDF+开源仓库）: **{summary['total_verified_raw']}**",
                f"- `gpt-6-luna` 已分类: **{summary['total_classified']}**",
                f"- **有效 2025–2026 BME 种子总数**: **{summary['total_accepted_bme_2025_2026']}**（其中高优 `bme>=4 & eng>=3`: **{summary['total_high_quality']}**；GPU 需求: **{summary['needs_gpu_count']}**）",
                f"- 剔除（非BME/纯湿实验/综述玩具）: **{summary['total_rejected']}** (`{summary['by_reject_reason']}`)",
                f"- 年份分布: `{summary['by_year']}` | 层级分布: `{summary['by_tier']}`",
                "",
                "## 10 个 IEEE EMBC 2025 官方主题分布",
                "",
                "| 代码 | IEEE EMBC 2025 官方主题 | 有效总数 | 高优 (`bme>=4,eng>=3`) |",
                "|---|---|---:|---:|",
            ]
            for k, meta in core.EMBC_THEMES_10.items():
                lines.append(f"| `{k}` | {meta['embc_num']}: {meta['name_en']} ({meta['name_zh']}) | **{by_theme[k]}** | {by_theme_hq[k]} |")
            lines.append("")
            lines.append("## Top Venues")
            for v, c in Counter(r["venue"] for r in accepted).most_common(30):
                lines.append(f"- {v}: {c}")
            DASH_MD.write_text("\n".join(lines) + "\n")
            return summary
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)


def run_pass(batch_size: int = 10, workers: int = 6) -> tuple[int, dict]:
    verified = load_jsonl(core.VERIFIED_JSONL)
    classified = load_jsonl(core.CLASSIFIED_JSONL)
    done_slugs = {r["slug"] for r in classified}
    pending = [r for r in verified if r["slug"] not in done_slugs]
    if not pending:
        summary = write_classified_and_dashboard([])
        return 0, summary

    batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    print(f"[6luna] Classifying {len(pending)} pending seeds in {len(batches)} batches ({workers} workers)...", flush=True)
    all_new = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(classify_batch, b, idx % workers): idx for idx, b in enumerate(batches)}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res:
                all_new.extend(res)
                if len(all_new) >= 30:
                    write_classified_and_dashboard(all_new)
                    all_new = []
    summary = write_classified_and_dashboard(all_new)
    return len(pending), summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--idle-exit-sec", type=int, default=180)
    args = ap.parse_args()

    idle_since = None
    while True:
        n_pend, summary = run_pass(batch_size=args.batch_size, workers=args.workers)
        print(
            f"[6luna dashboard] raw={summary['total_verified_raw']} classified={summary['total_classified']} "
            f"accepted={summary['total_accepted_bme_2025_2026']} min_theme={summary['min_theme_count']} "
            f"by_theme={summary['by_theme']}",
            flush=True,
        )
        if not args.watch:
            break
        if n_pend == 0:
            if idle_since is None:
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since >= args.idle_exit_sec:
                print("[6luna] Idle timeout reached, exiting cleanly.", flush=True)
                break
            time.sleep(20)
        else:
            idle_since = None
            time.sleep(5)


if __name__ == "__main__":
    main()
