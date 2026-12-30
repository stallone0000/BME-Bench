# Role B Blind Independent Verification Report — `bme-239-naturecommun-a-spatial-long-read-a`

## 1. Pre-Check & Real-BME-Systems Audit

Before inspecting `solution/`, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited independently:

- **Public Freeze Integrity**: All 12 public files match their SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or the newly built `tests/**`.
- **Container Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed genuine spatial long-read transcriptomics codebase (`anchors.py` with `KmerIndexer`, `find_polyt_start`, Biopython `Align.PairwiseAligner`, `BarcodeDetector`; `families.py` with `ReadAssignment`, `UMIFilter`; `pipeline.py` with 4-batch streaming `Stream`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous across tag/UMI format, quality distributions (`9–23` correct, `5–15` insertion, `5–16` substitution, `15` insert placeholder), outer coordinate jitter (`±4` bp), 5' shortening including exon-0 loss with unchanged surviving junctions, irrevocable 4-batch streaming, representative ranking, isolation (`RLIMIT_AS=2688 MiB`, clean read-only staged directory), and exact binary64 scoring limits.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The blind independent verifier in `tasks/bme-239-naturecommun-a-spatial-long-read-a/tests/` consists of:

- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`timeout -k 10 580s`, `trap cleanup EXIT`, thread limits pinned to 2, guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` emission).
- `tests/fixed/{anchors.py,families.py,pipeline.py}`: Canonical untouched upstream fixed modules staged alongside candidate `.py`/`.so` files so any tampering in `/workspace` is neutralized.
- `tests/worker.py`: Persistent isolated Python subprocess (`python3 -I`, read-only staged directory, `RLIMIT_AS = 2688 MiB`, `stdin=/dev/null`, dedicated binary IPC pipes) enforcing causal zero-lookahead across batches (batch `e` is only transmitted after batch `e-1` is committed and validated), strict built-in `str` checks, canonical inheritance (`issubclass(Caller, BarcodeDetector)`, `issubclass(Filter, UMIFilter)`), no override of `find_barcode_umi`/`_process_duplicates`, and no monkeypatching of fixed modules.
- `tests/sim.py`: Independent generative simulator strictly following `CONTRACT.md`, producing:
  - **8 structural & invariant probes** (`structural` family):
    1. `struct_anti_bypass` (canonical inheritance + no fixed-module tampering)
    2. `struct_single_read` (1 read, 1 tag, 1 gene, empty `short_reads={}`)
    3. `struct_close_tags` (8 tags sharing 6-bp right segment with 1-bp left differences, 2 batches)
    4. `struct_mixed_orientation` (forward + RC reads + heavily corrupted linker read)
    5. `struct_arbitrary_gene_ids` (negative `-1001, -7`, zero `0`, large `987654`, short-only and long-only genes)
    6. `struct_max_128_tags_16_genes` (full 128-tag whitelist and 16 genes)
    7. `struct_batch_gaps_and_empty_sr` (molecules spanning batches 0 and 3 with gaps in 1–2, empty fragment table)
    8. `struct_determinism_and_no_leak` (repeat stream after intervening panels in the same worker interpreter must match identically ignoring dict/family list order)
  - **6 adversarial biological/sequencing regimes × 6 independent 4-batch panels = 36 scored panels** (~70k reads total across all 36 panels, with molecule-specific latent 5'/3' insert extents plus 22–35% recurrent TSS/polyA hotspots, shared 6-bp right-segment tag groups of size 7–8 with 1-bp left neighbors, skewed spatial abundance, short-read dropout/unmatched/1-bp-error fragments, and exact `CONTRACT.md` quality distributions):
    1. `wash`: progressive left-side loss across batches 0→3 (full-left loss rising from 2% to 76%)
    2. `burst`: elevated substitutions/indels, exposed-end error concentration (`1.9×`), elevated homopolymer error (`2.3×`)
    3. `dropout`: severe short-read dropout (`30%` capture)
    4. `crowd`: concentrated expression (5 genes, 620 molecules, skewed spatial abundance, 8-tag shared right-segment groups, 22% planted 1-edit UMI neighbors, 35% coincident hotspot ends)
    5. `short`: heavy 5' shortening (`78%`) and exon-0 loss (`52%`) with surviving splice junctions preserved
    6. `reload`: abrupt clipping degradation/recovery across batches (58% → 4% → 62% → 5% full-left loss) combined with heavy unmatched short-read decoys (`3.4×`) and short-read 1-bp UMI errors (`26%`)
  - **35 SLA limit checks** (`sla_wash`, `sla_burst`, `sla_dropout`, `sla_crowd`, `sla_short`, `sla_reload`, `sla_pooled` × 5 metrics) checked with exact unrounded binary64 `value <= limit`.
- Total hidden cases: **79** (8 structural + 36 panel execution/validity checks + 35 quantitative SLA checks).

---

## 3. Discrimination Controls Matrix (`authoring/.../b-controls/r1/`)

Six wrong controls (all kept outside `tasks/`) were evaluated against the frozen `/tests/test.sh` inside Docker (`--cpus=2`, pinned thread env vars):

| Control | Description | Reward | Pass / Total | Struct Fails | SLA Fails (/35) | Pooled Spatial / Identity / Family / Phantom / LostRep | Runtime (s) |
|---|---|---:|---:|---:|---:|---|---:|
| `ctrl1_nop` | Untouched starter workspace (empty calls) | **0.0** | 51 / 79 | 0 | 28 | `1.0000 / 1.0000 / 1.0000 / 0.0000 / 1.0000` | 24.96 |
| `ctrl2_bypass` | Overrides `BarcodeDetector.find_barcode_umi` | **0.0** | 0 / 36 | 1 | 35 | Aborted (`CALLER_OVERRIDED_FIND_BARCODE_UMI`) | 0.11 |
| `ctrl3_naive` | Stateless fixed-offset unweighted Hamming | **0.0** | 44 / 79 | 0 | 35 | `0.4042 / 0.5137 / 0.4521 / 1.3474 / 0.5101` | 28.67 |
| `ctrl4_strong` | Strong competent baseline (local linker, quality-weighted ±1 shift tag scoring, SR exact/1-edit lookup, spatial prior, cross-batch memory, directional UMI clustering) | **0.0** | 44 / 79 | 0 | 35 | `0.1096 / 0.1915 / 0.1898 / 0.5089 / 0.2019` | 39.95 |
| `ctrl5_r0_winner` | Archived Round-0 winning `gpt-6.2-sol medium` strategy (72 turns, compiled C aligner + Python filter) | **0.0** | 46 / 79 | 0 | 33 | `0.1286 / 0.1667 / 0.1298 / 0.4056 / 0.2180` | 47.41 |
| `ctrl6_a_strong` | Archived C++ strong competent baseline from `a-controls` | **0.0** | 76 / 79 | 0 | 3 | Fails `dropout` on 3 axes (`spatial -9.55%`, `identity -20.13%`, `lost_rep -17.55%`) | 57.35 |

All 6 wrong controls (including both strong competent baselines and the archived Round-0 winning strategy) score **`0.0`**.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

- **`oracle`**: `reward = 1.0`, `pass = 79/79`, `fail = 0`, `exceptions = 0`, `oracle_verify_sec = 44.67s` (total Harbor job `59s`, `peak_rss = 36.84 MiB`). Timeout ratio: `600.0 / 44.67 = 13.4×` (`>= 4×` required).
- **`nop`**: `reward = 0.0`, `pass = 51/79`, `fail = 28`, `exceptions = 0`, `verify_sec = 24.34s` (total Harbor job `38s`).

### Oracle Metrics & Headroom Table (35 / 35 Limits Passing)

| Scope | Spatial (limit, headroom) | Identity (limit, headroom) | Family (limit, headroom) | Phantom (limit, headroom) | Lost Rep (limit, headroom) |
|---|---|---|---|---|---|
| `wash` | `0.02208` (`0.05046`, `+56.2%`) | `0.03035` (`0.08301`, `+63.4%`) | `0.01163` (`0.08329`, `+86.0%`) | `0.05863` (`0.22353`, `+73.8%`) | `0.05387` (`0.10617`, `+49.3%`) |
| `burst` | `0.03000` (`0.08036`, `+62.7%`) | `0.04131` (`0.12468`, `+66.9%`) | `0.02506` (`0.13567`, `+81.5%`) | `0.08148` (`0.34844`, `+76.6%`) | `0.07037` (`0.14933`, `+52.9%`) |
| `dropout` | `0.05161` (`0.06633`, **`+22.2%`**) | `0.06836` (`0.12059`, `+43.3%`) | `0.03596` (`0.12134`, `+70.4%`) | `0.16042` (`0.34519`, `+53.5%`) | `0.12143` (`0.15293`, **`+20.6%`**) |
| `crowd` | `0.04422` (`0.06300`, `+29.8%`) | `0.06006` (`0.11035`, `+45.6%`) | `0.03782` (`0.11701`, `+67.7%`) | `0.10645` (`0.29861`, `+64.4%`) | `0.10941` (`0.13407`, **`+18.4%`**) |
| `short` | `0.04193` (`0.06789`, `+38.2%`) | `0.05268` (`0.11492`, `+54.2%`) | `0.02338` (`0.12123`, `+80.7%`) | `0.11131` (`0.33040`, `+66.3%`) | `0.08899` (`0.14105`, `+36.9%`) |
| `reload` | `0.04837` (`0.07217`, `+33.0%`) | `0.05731` (`0.11228`, `+49.0%`) | `0.03263` (`0.12504`, `+73.9%`) | `0.12099` (`0.30998`, `+61.0%`) | `0.09105` (`0.13675`, `+33.4%`) |
| `pooled` | `0.03970` (`0.06661`, `+40.4%`) | `0.05168` (`0.11103`, `+53.5%`) | `0.02775` (`0.11726`, `+76.3%`) | `0.10655` (`0.30936`, `+65.6%`) | `0.08919` (`0.13628`, `+34.6%`) |

- Minimum oracle headroom across all 35 continuous limits: **`+18.39%`** (`limit_crowd_lost_rep`), with binding axes cleanly in the `18.4%–22.2%` sweet spot (`>= 15%` required).
- Temporary verification Docker image `bmebench-b-bme-239-naturecommun-a-spatial-long-read-a:verify` has been removed with zero orphaned containers.

## 5. Verdict

**`ready_for_c`** — Independent hidden verifier frozen, all 6 wrong controls (including Round-0 winning strategy and strong competent baselines) score `0.0`, native Harbor `oracle=1.0` (44.67s verify, `+18.39%` minimum binding headroom) and `nop=0.0` with 0 exceptions.
