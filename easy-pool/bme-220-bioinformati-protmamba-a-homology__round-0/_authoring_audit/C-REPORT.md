# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-220-bioinformati-protmamba-a-homology`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline execution, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Final Verdict**: `ready_for_luna`
- **Audit Score**: **96 / 100**
- **Real Defects**: `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding Verification

| Check | Evidence | Status |
|---|---|---|
| `pub_year in (2025, 2026)` | `seed_spec.json`: `pub_year = 2025`, *Bioinformatics*, DOI `10.1093/bioinformatics/btaf348` | PASS |
| `paper.txt` (>= 14,000 chars) | Symlink to prefetched full text: **73,739 bytes**, UTF-8 full paper text | PASS |
| `paper.pdf` (valid PDF) | Symlink to prefetched PDF: valid PDF 1.5, **22 pages**, 4,746,931 bytes (`pdfinfo` verified) | PASS |
| `upstream-repo/` & `head_sha` | Valid git checkout at exact `HEAD = 4dfb7e199542a88babbc4f6b724b09dad8eeacbb` matching `seed_spec.json` and `PROVENANCE.md` | PASS |
| `PROVENANCE.md` mapping | Maps paper §§2.1–2.3, §3.1–3.4, Figs 1–4, 6–18, Table 1 to `ProtMamba_ssm/{utils.py,dataloaders.py,fim.py,modules.py,trainer.py}`, `train.py`, and `tests/proteingym/proteingym.py`, plus exact vendoring line ranges into `environment/core/` | PASS |
| Substantive source integration | Direct line-overlap check vs upstream `ProtMamba_ssm/`: `core/utils.py` (66/67 non-empty lines exact upstream), `core/fim.py` (84/92 exact upstream), `core/modules.py` (16/45 exact upstream `PositionBlock` + `calibrate`). Bypass controls (`ctrl2_standalone_bypass`, `ctrl2b_dummy_cal_bypass`) both score `0.0` | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Automated Case-Insensitive Regex Scan across all 13 files in `tasks/bme-220-bioinformati-protmamba-a-homology/`**: `NO_MATCHES` for paper title, author surnames (`sgarbossa`, `malbranke`, `bitbol`), venue (`bioinformatics`), model/repo names (`protmamba`, `mamba`), DOIs (`10.1093`, `10.1101`, `btaf348`, `595730`), preprint/code hosts (`biorxiv`, `arxiv`, `github.com`, `gitlab.com`, `huggingface`, `zenodo`), local accounts (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), shared path (`/data/shared`), or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **License Hygiene**: `environment/LICENSE` is byte-for-byte identical to upstream Apache 2.0 `LICENSE` (generic `Copyright 2022, fastai`, no author/paper/repo leak).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Verdict**: `anonymity_clean = true`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit

- **Authentic Bioinformatics / CompBio Computation**: The task directly exercises upstream alignment-free homologous protein family fill-in-the-middle (FIM) sequence serialization with restored row-local residue coordinates (`core.utils.tokenizer`, `core.fim.SegmentBatch.apply`, `core.fim.SpanBatch.split_sequences`) coupled to the positional embedding front-end (`core.modules.PositionBlock.forward`) and 3-timescale causal input-selective state-space replay (`core.modules.calibrate`). Solving it requires designing a coupled multi-horizon causal state-space quantization algorithm under a fixed 19-byte/lane-tile bit-packed archive format (`<= 4` half-step refinements per 32-token tile) subject to simultaneous fast/intermediate/slow state MSE, moved-residue readout MSE, cross-chain handoff MSE, and max excursion (`|E| <= 1.30`) constraints.
- **Not a Toy/Wrapper**: Neither an offline stdin/stdout JSONL puzzle nor a generic black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, peak RSS `674.25 MiB <= 3072 MiB` (3 GiB), total verify wall time `47.64 s <= 600.0 s`.
- **Oracle Integrity (`solution/solve.sh`)**: Self-contained, compiles C++17 `kernel.so` into `/workspace/core/`, respects `<= 2` CPU threads (`ThreadPoolExecutor(2)`), preserves frozen prefixes byte-for-byte, and never accesses `/tests/`.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut & No Recipe Leakage**: `environment/CONTRACT.md` defines all interfaces, sequence coordinate rules, fixed archive bit layout, replay equations, and error ceilings with zero leakage of the oracle's backward Riccati lookahead + hash-bucketed beam search + whole-lane dual repricing algorithm. The problem is a genuinely hard discrete combinatorial optimal-control problem (strict `k <= 4` per-tile cardinality constraint coupled across 3 decay horizons + sparse readouts/handoffs), not self-fuzzable and not a trivial convex KKT check.
- **Wrong Controls & Strong Baselines (`B-REPORT.md` + `b-controls/controls_summary.json`)**:
  - `ctrl1_nop`: `0.0` (7/39)
  - `ctrl2_standalone_bypass`: `0.0` (8/39)
  - `ctrl2b_dummy_cal_bypass`: `0.0` (21/39)
  - `ctrl3_decoupled_static`: `0.0` (12/39)
  - `ctrl4a_strong_myopic_ef` (C++ weighted 1-step error-feedback + greedy tile top-4 refinement): `0.0` (23/39, fails all 4 scored regimes / 12 families)
  - `ctrl4b_strong_lqr_riccati` (C++ exact backward 3×3 Riccati LQR + forward greedy + tile top-4 refinement): `0.0` (23/39, fails all 4 scored regimes / 12 families)
  - `ctrl4c_riccati_tuned1` & `ctrl4d_riccati_tuned2`: `0.0` (23/39, fail all 4 scored regimes / 12 families)
- **Ground-Truth Spot-Check (`tests/verify_hidden.py` vs `environment/CONTRACT.md`)**:
  1. **Bit-level Archive Decoder & Integer-X Invariant (`decode_and_validate_archive`)**: Verified byte-by-byte against `CONTRACT.md` Fixed Storage. Even/odd nibble packing, signed 4-bit two's complement (`[-8, 7]`), 24-bit LE word, `k <= 4`, strictly increasing 5-bit offsets at `3 + 5j`, zero reserved bits above `3 + 5k`, zero unused tail slots, `floor(X) <= Q <= ceil(X)`, and `X == floor(X) => Q == X` with no refinement all match 100%. Injected integer perturbation (`_mod_signal_integers`) uses integers in `[-7, 7]`, safely inside signed 4-bit range.
  2. **Replay Equations, Moved Readout & Handoff Indexing (`ref_pack` + `evaluate_replay`)**: `moved_prev_idx` (token immediately preceding each appended residue, cross-checked both by span blocks and token-stream scan) and `handoff_idx` (last serialized token of every row including final row) match `CONTRACT.md` exactly. All 5 suite ceilings (`0.0354`, `0.0356`, `0.0376`, `0.0122`, `0.00756`), all 5 family ceilings (`0.0366`, `0.0369`, `0.0390`, `0.01535`, `0.00820`), and `MAX_EXCURSION = 1.30` match `CONTRACT.md` identically.
  3. **Frozen SHA-256 Prefix Hashes & Anti-Bypass Observer**: Independently recomputed SHA-256 hashes of `core/__init__.py`, `core/utils.py`, and frozen prefixes of `core/fim.py` (4239 bytes) and `core/modules.py` (1898 bytes) — 100% exact match to `FROZEN_FULL` and `FROZEN_PREFIX` in `verify_hidden.py`. *(Minor non-blocking note: in `IntegrationObserver.wrapped_apply`, `obs.orig_apply` executes before `for t in tuples:`, so one-shot generators like `zip(...)` are already exhausted before `starts_are_cls` loops; this causes zero false rejections and zero bypass gap because `windows` key validation independently verifies exact raw `<cls>` start offsets.)*
- **Fair Oracle Headroom**: All continuous metrics lie cleanly in **`15.91% – 20.17%`** headroom (every metric `>= 15%`):
  - Suite means: fast `19.05%`, intermediate `19.47%`, slow `19.14%`, moved `15.91%`, handoff `19.57%`.
  - Worst family: fast `19.44%`, intermediate `19.09%`, slow `19.46%`, moved `17.98%`, handoff `20.17%`, max `|E|` `16.50%`.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

Inspected actual Harbor 0.28.0 job artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `19:09:42` strictly post-date all edits to `verify_hidden.py` `19:06:34`, `test.sh` `19:05:53`, `CONTRACT.md` `18:58:21`, and `solve.sh` `18:57:02`):

- **Oracle (`bme-220-bioinformati-protmamba-a-homology-oracle/bme-220-bioinformati-protmamba-a__r9xRWJd`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`39 / 39` passed** (`0` failed across all 9 families), `wall_sec = 47.64 s`, `peak_rss_mib = 674.25 MiB`.
- **Nop (`bme-220-bioinformati-protmamba-a-homology-nop/bme-220-bioinformati-protmamba-a__o6WfDQ5`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`7 / 39` passed** (`32` failed cleanly), `wall_sec = 0.931 s`.

---

## 6. Final Decision

All mandatory Role C gates (2025–2026 paper + repo grounding, zero anonymity/provenance leaks, real-BME-systems authenticity, anti-shortcut & fairness with `>= 15%` oracle headroom, strong baseline discrimination across 4 regimes, and verified Harbor 0.28.0 `oracle=1.0` / `nop=0.0` receipts) pass with **zero real defects**. Approved as **`ready_for_luna`** with score **96 / 100**.
