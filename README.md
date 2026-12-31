# BME-Bench Backup Snapshot

Automated stage backup of **BME-Bench** (10 official IEEE EMBC 2025 executable themes, balanced scaling, 2025-2026 paper+repo grounded, Harbor 0.28.0 + `gpt-6.2-sol medium` difficulty gate).

- **Snapshot UTC**: `2026-12-31T14:00:12Z`
- **Finalized**: `96 / 100`

## Theme Progress
| Theme | Finalized |
|---|---:|
| `T01_BSP` | 9 / 10 |
| `T02_BIIP_TECH` | 10 / 10 |
| `T03_MIC` | 10 / 10 |
| `T05_CSB` | 10 / 10 |
| `T06_CPS` | 9 / 10 |
| `T07_NRE` | 9 / 10 |
| `T08_BSWS` | 10 / 10 |
| `T09_BRB` | 9 / 10 |
| `T10_TDST` | 10 / 10 |
| `T11_BHI` | 10 / 10 |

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
