# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-220-bioinformati-protmamba-a-homology` (Round 2)

**Verdict**: **`ready_for_luna`** | **Score**: **`96 / 100`** | **Defects**: **`0`**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication Year | `pub_year = 2025` (*Bioinformatics*, DOI `10.1093/bioinformatics/btaf348`, bioRxiv `10.1101/2024.05.24.595730`) in `seed_spec.json` | PASS |
| Full-Text PDF | `authoring/.../paper.pdf` exists (4,746,931 bytes, valid `%PDF-1.5`, **22 pages** verified via `pdfinfo`, title *"ProtMamba: a homology-aware but alignment-free protein state space model"*) | PASS |
| Full-Text Extraction | `authoring/.../paper.txt` exists (**73,327 chars** `>= 14,000` chars) | PASS |
| Upstream Repo & Exact SHA | `authoring/.../upstream-repo/` exists; `git rev-parse HEAD` = `4dfb7e199542a88babbc4f6b724b09dad8eeacbb` (exact match to `seed_spec.json` `head_sha`) | PASS |
| Provenance Section-to-Code Map | `PROVENANCE.md` maps concrete paper sections/figures (§2.1–§2.3, Fig 1, §3.1–§3.4, §4) to exact upstream files (`ProtMamba_ssm/utils.py`, `fim.py`, `modules.py`, `dataloaders.py`, `trainer.py`) and vendored line ranges (`core/utils.py`, `core/fim.py`, `core/modules.py`) | PASS |
| Critical-Path Upstream Integration | `core/utils.py` (`AA_TO_ID`, `MASK_TO_ID`, `clean_sequence`, `encode_sequence`, `tokenizer`), `core/fim.py` (`SegmentBatch`/`SpanBatch`, `apply`, `split_sequences`), and `core/modules.py` (`PositionBlock`, `calibrate`) are directly vendored and enforced on the critical execution path; Role B's `ctrl2_standalone_bypass` failed **0.0** (`0/7` on `integration_and_anti_bypass`) | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

Recursive case-insensitive scans across the entire `tasks/bme-220-bioinformati-protmamba-a-homology/` directory (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0 leaks**:
- **Paper / Author / Venue / DOI / URL Leaks**: **0** hits for `protmamba`, `sgarbossa`, `malbranke`, `bitbol`, `damiano`, `cyril`, `anne-florence`, `bioinformatics`, `10.1093`, `btaf348`, `595730`, `biorxiv`, `arxiv`, `github.com`, `gitlab.com`, `huggingface`, `mamba`, `epfl`, `doi`. (Unmodified upstream Apache 2.0 `environment/LICENSE` contains only standard Apache boilerplate and `Copyright 2022, fastai`, no task/paper/repo provenance.)
- **Host / User / Mirror Leaks**: **0** hits for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`.
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`; **no** `[verifier.environment]` table present.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic Biomedical Engineering Computation**: Grounded directly in alignment-free homologous protein Fill-In-the-Middle (FIM) sequence serialization (gap stripping, lowercase insertion promotion, multi-span relocation with row-local position restoration across up to 192 homologs / 16,384 tokens) and half-width token+position embedding calibration feeding a selective diagonal state-space activation-archive problem. Agents must solve offline progressive low-bit activation quantization under a fixed 19-byte tile-lane record format, a rolling 8-token shared-port pair refinement bandwidth cap (`<= 2` per pair), boundary-switching live replay (`U`, `V`, `W`) driving a coupled second-stage pair integrator (`Z`, `Y`), staggered dual-clock two-horizon delayed cache queries (`f=27`, `f=35`), and a strict `1.56` excursion bound. Not a stdin/stdout JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
  - Runs 100% offline deterministically on CPU (`gpus = 0`), consistent with `instruction.md` and `CONTRACT.md`.
  - Peak memory usage in Harbor oracle run: **862,976 KiB (843 MiB)** — well within the `<= 3 GiB` (`3,145,728 KiB`) limit.
  - Frozen starter SHA-256 constants in `tests/run_verifier.py` independently verified byte-for-byte against `environment/core/{__init__.py,utils.py,fim.py,modules.py}`.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **No Algorithm Recipe Leak**: `environment/CONTRACT.md` specifies interfaces, coordinate semantics, archive bit layout, bandwidth rules, replay equations, delayed cache formulas, and ceilings with zero algorithm leaks (no mention of backward Riccati recursion, beam search, meet-in-the-middle pair joins, or adaptive pricing).
- **Clean Oracle Solution**: `solution/solve.sh` and `solution/kernel.cpp` implement a general offline optimizer (Riccati backward quadratic value propagation + width-256 pair beam search + 2D meet-in-the-middle 3+3 pair join with adaptive clock pricing). Zero references to `/tests/` or hardcoded inputs.
- **Ground-Truth Spot-Check (`tests/run_verifier.py` vs `environment/CONTRACT.md`)**:
  1. **Live Switching & Relocated Target Schedule (`extract_metadata_from_ids`)**: Verified `K = chain_ends | tile_ends` (unique sorted union including partial last tile and final chain), `M` indexes the token immediately preceding each appended residue (`4 <= tok <= 28` after `<eos>=2` and before next `<cls>=0`, so appended markers `33..37` act as readout tokens for the first residue of each span), and `use_Q = is_M | ((toggles_before & 1) == 1)` toggles strictly *after* each `k in K`. Exact match.
  2. **Archive Layout, Exact-Integer Rule & Rolling 8-Token Pair Bandwidth (`decode_and_validate_archive`)**: Verified `ceil(N/32) * 12 * 19` byte check, signed 4-bit two's-complement nibbles (even=low, odd=high, unused tail zeroed), 24-bit LE refinement word (`k <= 4`, strictly increasing 5-bit offsets, zero upper padding), `floor(X) <= Q <= ceil(X)` with exact-integer non-refinement (`Q == X, ref == 0`), and `cs[t+1] - cs[max(0, t-7)] <= 2` summing `[max(0, t-7), t]` inclusive across tile/chain boundaries. Exact match.
  3. **Staggered Dual-Clock Two-Horizon Reads & Handoff Weights (`replay_and_score`)**: Verified `eval_clock(27, U)` and `eval_clock(35, V)` use `D = W[t-16]` for `i < 2` and `D = W[t-16] - 0.4 * W[t-48]` for `i >= 2` (matching `CONTRACT.md` examples `t=51 -> W[35]`, `t=67 -> W[51] - 0.4 W[19]`), `1/sqrt(12)` pooling before squaring, and `h[t]` (`+4` chain end, `+1` up to 3 preceding tokens within chain, `+0.5` once per `t in K`) weighting `G[t]` divided by `114.0`. All 6 suite/family ceilings match `CONTRACT.md` verbatim.
  4. **Integration Spy & Calibration Perturbation Probes**: Verified `patch_workspace_refs` cleanly intercepts both module-attribute and `from`-imported references; `shift_x_cal` shifts `X` by `±2.1` staying inside `[-4.8, 4.8] ⊂ [-7, 7]` while guaranteeing disjoint `[floor(X), ceil(X)]`; `perm_bc_a_cal` keeps `A` in `[0.55, 0.994] ⊂ (0, 1)`. All probes are 100% fair and contract-derived.

---

## 5. Verified Native Harbor 0.28.0 Receipts & Baseline Discrimination

Inspected Role B's actual Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps verified newer than all task files; no redundant Harbor re-run required):

| Job Artifact | Trial Directory | `reward.txt` | `exception_info` | Hidden Checks | Elapsed | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| Oracle (`-oracle`) | `bme-220-bioinformati-protmamba-a__ia6AVW6` | **`1.0`** | `null` | **56 / 56** | 79.28 s (`7.57x` margin) | 862,976 KiB (843 MiB) |
| Nop (`-nop`) | `bme-220-bioinformati-protmamba-a__eUvhzgG` | **`0.0`** | `null` | **9 / 52** | 0.86 s | 503,840 KiB (492 MiB) |

### Verified Oracle Suite Headroom (All 6 Continuous Metrics `>= 15%`)

| Metric | Oracle Suite Mean | Suite Ceiling | Suite Headroom | Oracle Max Family | Family Ceiling | Max-Family Headroom |
|---|---:|---:|---:|---:|---:|---:|
| `switch` | `0.00178893` | `0.00216` | **+17.18%** | `0.00219395` (`r10`) | `0.00239` | +8.20% |
| `preview` | `1.01682e-07` | `1.26e-07` | **+19.30%** | `1.03181e-07` (`r07`) | `1.29e-07` | +20.02% |
| `full` | `1.00898e-07` | `1.26e-07` | **+19.92%** | `1.02962e-07` (`r03`) | `1.29e-07` | +20.18% |
| `shared` | `0.0481605` | `0.0607` | **+20.66%** | `0.0519148` (`r02`) | `0.0686` | +24.32% |
| `moved` | `0.0519140` | `0.0658` | **+21.10%** | `0.0550255` (`r02`) | `0.0722` | +23.79% |
| `handoff` | `0.0367797` | `0.0460` | **+20.04%** | `0.0388110` (`r10`) | `0.0479` | +18.98% |

### Verified Wrong-Control Discrimination (`authoring/.../b-controls/out/`)

- **`nop`**: `0.0` (9/52)
- **`ctrl2_standalone_bypass`**: `0.0` (20/52; `0/7` on `integration_and_anti_bypass`)
- **`ctrl3_naive_nearest_round`**: `0.0` (22/52)
- **`ctrl4_decoupled_per_lane`**: `0.0` (22/52)
- **`ctrl5_strong_competent_baseline`**: `0.0` (25/52)
- **`ctrl6_strong_adjoint`** (compiled C 6-step receding-horizon pair beam search + 12-lane clock nulling): `0.0` (34/52; passes all 31 non-scored checks, fails `12/12` scored families across all 4 regime groups)
- **`archived_r1_winner`** (Round 1 winning `gpt-6.2-sol medium` strategy): `0.0` (23/52; fails rolling 8-token pair refinement bandwidth across all 12 scored regimes + probes)
- **`archived_strong_competent_baseline`** (near-oracle strong baseline): `0.0` (45/56; passes all 31 non-scored checks, fails `6/12` scored families across **all 4 regime groups** and `switch` suite mean `0.002386 > 0.00216`)

---

## 6. Final Decision

All hard-reject gates (full-text 2025 paper + pinned official repo integration, Day-1 anonymity, real-BME-systems authenticity, container/resource compliance, 100% contract-to-verifier fairness, valid Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts, `>= 17.18%` suite headroom, and strong baseline + Round 1 winner discrimination) pass with **0 defects**. Approved as **`ready_for_luna`** with score **96/100**.
