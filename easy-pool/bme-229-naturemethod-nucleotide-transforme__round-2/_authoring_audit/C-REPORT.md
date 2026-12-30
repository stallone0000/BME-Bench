# Role C Independent Audit Report — `bme-229-naturemethod-nucleotide-transforme` (Round 2)

**Auditor**: Role C (Independent Quality, Real-BME-Systems Authenticity & Anonymity Auditor)  
**Task ID**: `bme-229-naturemethod-nucleotide-transforme` (`T05_CSB`, stack `compbio-gpu`, CPU-only execution)  
**Verdict**: **`ready_for_luna`** | **Score**: **`97 / 100`** | **Defects**: **`0`**

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding Audit — PASS

- **Paper metadata & disk verification**:
  - `seed_spec.json`: `pub_year = 2025` (*Nature Methods* 22(2), 287–297, 2025; DOI `10.1038/s41592-024-02523-z`).
  - `authoring/.../paper.pdf`: Valid 38-page PDF (PDF 1.5, 9,982,027 bytes, unencrypted).
  - `authoring/.../paper.txt`: Exists on disk with **95,631 bytes** (2,080 lines; well above the `>= 14,000` char requirement).
- **Upstream repository verification**:
  - `authoring/.../upstream-repo/`: Valid git checkout of `https://github.com/instadeepai/nucleotide-transformer` at exact verified `HEAD` SHA `b8338effa8a07928c1565b778e0a06da431828c9`.
  - `PROVENANCE.md` provides line-level mapping from paper sections/tables/figures (Methods A.2–3, Table 1, A.1/A.1.1/A.1.2/A.1.4, A.5.1, A.5.3, Fig. 1, Fig. 3a–c/f, Discussion pp. 11–12) to upstream source files (`nucleotide_transformer/{constants,tokenizers,model,layers}.py`) and transparently distinguishes Round 1/Round 2 benchmark extensions.
  - Spot-checked upstream `_compute_k_mers`, `NucleotidesKmersTokenizer.tokenize`, `apply_attention_blocks`, and `MultiHeadAttention.attention_weights` against `tasks/.../environment/{tokenizers,model,layers}.py`: genuine substantive code adaptation executed on the critical path (confirmed by `standalone_bypass = 0.0`, failing 37/58 checks across 9/12 families).

---

## 2. Day-1 Anonymity, Provenance & Hygiene Audit — PASS

- **Zero provenance/identity leaks**: Full recursive grep across `tasks/bme-229-naturemethod-nucleotide-transforme/` confirmed **zero** occurrences of paper title, author names, journal/venue names, DOIs, arXiv/bioRxiv/PubMed IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Only the required upstream copyright/CC BY-NC-SA 4.0 license header (`# Copyright 2022 InstaDeep Ltd`) explicitly documented in `PUBLIC-HANDOFF.md` and `PROVENANCE.md` is retained in `environment/{layers,model,tokenizers}.py` and `tests/pristine/*`.
- **Configuration & checksums**:
  - `task.toml`: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.
  - All 8 public files match the SHA-256 digests in `PUBLIC-HANDOFF.md` byte-for-byte.
  - `tests/pristine/{layers,model,tokenizers}.py` match `environment/{layers,model,tokenizers}.py` byte-for-byte.
  - Zero orphaned Docker containers.

---

## 3. Real-BME-Systems Authenticity Audit — PASS

- **Runtime container**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, and stays well within the `<= 3 GiB` RAM ceiling (`1.46 GiB` peak RSS sum).
- **Authentic computational genomics / systems problem**: Executes adapted 6-mer DNA tokenization (`N`-splitting, 6-mer chunking, leftover 1-mers, `<cls>`, 4,104-token vocabulary), bidirectional multi-head self-attention blocks, and masked `LMHead` inside a 4-epoch causal 5-bank rolling KV-cache compilation protocol featuring:
  - Bank-balanced (`6` slots/bank) shared support with irreversible eviction, per-step (`<= 4`), per-scan (`<= 9`), and per-bank (`<= 1`/step) address write ports, and `>= 2` distinct masked banks per view.
  - Round 2 permanent coefficient pinning (`pinned`) and next-call bank-busy locks (`busy`) across both attention layers.
  - Mandatory per-view reuse of previously committed block-1 rows (`B`) and historical interval traces (`D`), driving a 2-block residual interval attention rollout (`Q`).
  - 60 per-epoch exact conservation equations (`<= 1e-6`: 18 intact channels + 18 masked channels + 24 block-0 direct & block-2 rollout interval masses) coupled with 6 numerical fidelity axes (`State`, `Response`, `Occupancy`, `Readout`, `Cache`, `Drift`).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Checks — PASS

- **No recipe leak & no oracle cheat**: `environment/CONTRACT.md` specifies exact coordinates, state transitions, lock rules, replay math, conservation tolerances, and SLA limits without leaking closed-form solver recipes. `solution/solve.sh` only edits inside `# BEGIN COMPILER`..`# END COMPILER`, never touches `/tests/` or external files, and uses deterministic local CPU math (`seed=615`).
- **Ground-truth spot-checks (`tests/` vs `CONTRACT.md`)**:
  1. **Coefficient locks (`pinned` / `busy`)**: `tests/replay_core.py` checks `torch.equal(bias[:, :, j], history.bias[:, :, r])` whenever a retained position has `history.pinned[r]` or `history.busy[p % 5]` true, leaves new admissions free on entry, permits eviction of pinned/busy-bank entries, and updates `next_pinned` (retained keeps flag, new gets `True`) and `next_busy` (banks admitted in current call only) — 100% faithful to `CONTRACT.md`.
  2. **2-block interval rollout `Q`, stale trace `D`, & conservation**: `tests/replay_core.py` reuses `history.trace[v, r]` iff `history.rows[v, r]` is reused (`pos in prev_map` and token unchanged), computes `Q = P_2 @ (0.5 * (F + D))`, stacks `A = (M[0], M[1], Q)` differences, and verifies all `18 + 18 + 24 = 60` per-epoch conservation means `<= 1e-6` — 100% faithful to `CONTRACT.md` (note: `B-REPORT.md` Section 1 casually wrote "58 independent per-epoch conservation equations", conflating the 58 total verifier cases with the 60 conservation scalars; the contract and verifier code are completely exact).
  3. **Fidelity metrics & limits**: All 6 axes (`State`, `Response` including `<cls>`, `Occupancy` over all 3 planes of `A`, `Readout = 0.5*(RMS(L) + Response)`, `Cache`, `Drift` excluding epoch 0 and including `<cls>`) and all 12 pooled/worst limits in `tests/driver.py` and `tests/replay_core.py` match `CONTRACT.md` identically.
  4. **Token spans & interval overlap**: `tests/regimes.py` enforces strictly positive base overlap (`min(e_i, b_c) > max(s_i, a_c)`), `<cls>` zero membership, boundary-touching (0 overlap) and 6-mer straddling (multi-interval) cases in `regime_2_n_fragmented_boundaries`, and validates all `CONTRACT.md` panel invariants across all 24 scans (96 calls).
- **Wrong-control discrimination (`b-controls/r2/controls_summary.json` independently verified)**:
  - `nop`: **0.0** (9/58, 11/12 families failed)
  - `standalone_bypass`: **0.0** (21/58, 9/12 families failed, max cons `8.11e-1`)
  - `decoupled_static`: **0.0** (47/58, 8/12 families failed, max cons `3.74e-1`)
  - `r1_winner_archived` (Round 1 winning `gpt-6.2-sol medium` submission): **0.0** (56/58, fails Round 2 locks on 58/96 calls and rollout conservation on 96/96 calls, max cons `9.17e-3`)
  - `strong_competent_baseline`: **0.0** (15/58, 8/12 families failed across all 6 hidden regimes, max cons `7.50e-2`)
  - `strong_competent_v2`: **0.0** (53/58, 3/12 families failed: conservation `5.35e-2`, `regime_6`, pooled `Readout` & `Drift`)

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Verified timestamps confirm both Harbor jobs ran strictly after the final task edit (`tests/regimes.py` mtime `21:22:09`, oracle start `21:22:16`, nop start `21:24:21`) with identical `task_checksum = 94e33e8f71f3fdaa6de9fe6bdfaa032b8c73f37161775c2c9a2199375e91174b`:

- **Oracle** (`bme-229-naturemethod-nucleotide__6zHZFYT`):
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `reward_valid = true`.
  - `verifier/results.json`: **58/58 checks passed** across all 12 families.
  - Runtime: `driver_sec = 103.148 s` (`worker_sec = 101.80 s`, `child_exit_sec = 0.48 s`, `5.82×` headroom under `600 s`).
  - Peak RSS sum: `1,533,244 KiB` (`1.46 GiB < 3.00 GiB`).
  - Max conservation error: `9.43e-9 <= 1e-6`.
  - Interleaved repeats (3/3): exact `ids` equality, `max_abs_bias_diff = 0.0 <= 1e-12`.
  - Fair oracle headroom across all 12 continuous axes: **`15.51% – 24.00%`** (Pooled: `20.47%–23.95%`; Worst: `15.51%–24.00%`).
- **Nop** (`bme-229-naturemethod-nucleotide__Ggynz4N`):
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `reward_valid = true`.
  - `verifier/results.json`: **9/58 checks passed** (49 failed, clean immediate `NotImplementedError` on smoke panel, `driver_sec = 3.45 s`).

---

## Final Decision

All mandatory authenticity, grounding, anonymity, fairness, anti-shortcut, wrong-control, and native Harbor 0.28.0 verification gates pass with **0 real defects** and a quality score of **97 / 100**. Approved as **`ready_for_luna`**.
