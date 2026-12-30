# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-130-nature-human-de-novo-mutation-rate`

**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding

| Check | Status | Verified Evidence |
|---|---|---|
| Publication Year (`2025` or `2026`) | PASS | `seed_spec.json`: `pub_year = 2025`, *Nature* 643(8071), 427–436 (Online 23 April 2025), DOI `10.1038/s41586-025-08922-2`. |
| Full-Text `paper.txt` (`>= 14,000` chars) | PASS | `163,861` bytes UTF-8 text; SHA-256 `8b24945c36ee5926836bac72c118b06606ccec40caab5d108d4c70f93ca72e79` matches `PROVENANCE.md`. |
| Valid `paper.pdf` | PASS | `14,184,392` bytes, valid `PDF document, version 1.4`; SHA-256 `de1852a2bfdf8cf2a514cc85c942fdf33cfdbfbb86fb3c00125efda89c0864ac` matches `PROVENANCE.md`. |
| `PROVENANCE.md` Section-to-Repo Mapping | PASS | Maps concrete paper sections/lines (Abstract 24–40, Recombination map 229–246, Figure 3 853–916, Methods 2177–2203, 2277–2308, 2331–2346, 2467–2651) directly to upstream files & symbols (`code/inheritance_vectors/viterbi.py`, `prepare_snps.py`, `viterbi_to_inht_vectors.py`, `pipelines/tandem-repeats/helpers/consistency.py`, `vcf.py`). |
| Official `upstream-repo/` & Exact `head_sha` | PASS | Git remote `https://github.com/platinum-pedigree-consortium/platinum-pedigree-inheritance` at exact `HEAD = e12aca6b49ee7208952467db4a2a9e2f79b98efb`. Verified upstream symbol definitions: `eval_assignment` (`pipelines/tandem-repeats/helpers/consistency.py:89`), `convert_state` / `create_transition_matrix` / `powerset` (`code/inheritance_vectors/viterbi.py:52,77,215`). |
| Substantive Critical-Path Integration | PASS | `environment/consistency.py` (`eval_assignment`, `residuals`) and `environment/inheritance.py` (`convert_state`, `create_transition_matrix`, `powerset`, `marker_table`) are invoked by `panel.run(raw)`. Hidden verifier enforces byte-for-byte prefix preservation, AST anti-shadowing, bytecode fingerprinting, and per-call execution tracking of all 8 functions. `c2_bypass` fails with reward `0.0`. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

| Check | Status | Verified Evidence |
|---|---|---|
| Agent-Visible Provenance Leak Scan | PASS | Case-insensitive regex scan across `instruction.md`, `task.toml`, and `environment/**` (no task-root `README.md`) found **zero** occurrences of paper title, authors (`Porubsky`, `Dashnow`, `Sasani`, `Eichler`), venue (`Nature`), DOI (`10.1038`, `s41586`, `08922`, `40269156`), `platinum-pedigree`, `github.com`/`gitlab.com`, `arXiv`/`bioRxiv`, or any HTTP/HTTPS URLs. `environment/LICENSE.md` is clean MIT license text without copyright holder metadata. |
| Local / Infra Leak Scan (Entire Task Dir) | PASS | Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) anywhere in `tasks/bme-130-nature-human-de-novo-mutation-rate/`. |
| `task.toml` Metadata & Hygiene | PASS | `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`. |
| `PUBLIC-HANDOFF.md` Integrity | PASS | All 9 SHA-256 digests match the task files byte-for-byte. `tests/ref/*` matches `environment/{panel,consistency,inheritance}.py` byte-for-byte. |

---

## 3. Real-BME-Systems Authenticity Check

- **Biomedical Engineering Substance**: Authentic multi-generation autosomal pedigree genomics and tandem-repeat de novo mutation inference (`T05_CSB`). Models coupled flanking sibship crossovers, short non-crossover gene conversion tracts, parental assembly phase reversals with overlapping/chained bridge parity links, diploid tandem-repeat length residuals with shared primary stutter bias, allele dropout, orthogonal assay missingness, spanning-read target support, parental germline mosaic clones, and G4 offspring transmission with recurrent step mutations. Not an offline JSONL puzzle and not a generic `model.fit()` wrapper.
- **Container & Offline Determinism**: `environment/Dockerfile` builds from authorized base `bmebench-base-compbio-gpu:arm64`, retains default `root` user, sets single-thread BLAS/OMP/MKL env vars, and runs 100% offline deterministically (verified via multi-shape replay in `tests/worker_runner.py`).
- **Resource Envelope**: Peak worker RSS `132,464 KiB` (`129.4 MiB`, **3.96×** below the `512 MiB` worker cap; container peak `~420 MiB << 3 GiB`), full Harbor verifier runtime `33.95 s` (**17.7×** below `600 s` outer timeout, **17.1×** below `580 s` internal budget).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **No Recipe Leak / Non-Triviality**: `environment/CONTRACT.md` specifies the complete observation law, 5-factor 32-combination cohort design, boundary overrides, hard constraints, and exact loss formulas/ceilings without leaking closed-form inference factorizations, checkpointing schedules, or cavity/marginalization algorithms.
- **Zero Cheating in Oracle**: Inspected `solution/solve.sh`, `solution/repeat.py`, and `solution/map.py` — clean exact coupled probabilistic inference using only installed inputs; zero access to `/tests/`, seeds, or verifier internals.
- **Fairness & Headroom**:
  - All 66 quantitative ceilings in `tests/metrics.py` (`GATES`) match `environment/CONTRACT.md` verbatim (`66/66` exact match).
  - Oracle headroom across all 66 continuous gates on Role B's independent hidden seeds ranges from **`+15.20%` to `+21.98%`** (binding gate: `Dropout:change` at `+15.20%`), meeting the `>= 15%` fair headroom requirement with zero flaky host-load microbenchmarks.
- **Wrong-Control & Prior-Round Discrimination**:
  - Verified Role B's `b-controls/*_logs/results.json` directly on disk:
    - `c1_nop`: reward `0.0` (2/3 static, aborted at `static_prefix_and_extension`).
    - `c2_bypass`: reward `0.0` (2/3 static, blocked by AST anti-shadowing).
    - `c3_naive`: reward `0.0` (13/79; fails all 66/66 quantitative gates across all 6 quantitative families).
    - `c4_strong` (bug-free 2-stage decoupled Bayesian model with exact `(H,F)` HMM, bridge chain, relay HMM, and joint row-level `orient`/`slip`/`mosaic` marginalization): reward `0.0` (24/79; fails 55/66 quantitative gates across all 6 quantitative families).
    - `c5_ultra_strong` (bug-free 2-stage decoupled Bayesian model adding exact per-side conversion-tract HMM + `trace` feedback, omitting only bidirectional repeat+offspring → inheritance/tract coupling): reward `0.0` (57/79; fails all 22 `inheritance` and `change` gates across all 6 quantitative families).
  - Verified Round 1 winning strategy (`a-controls/r1_winner`) fails `0.0` on both dev and fresh suites (`65/66` quantitative gates failed; receipts in `r3/logs/proof_winner.log` and `proof_winnerFresh.log`).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle trial** (`bme-130-nature-human-de-novo-mutation-rate-oracle/bme-130-nature-human-de-novo-mut__2p7t3a7/`):
  - `verifier/reward.txt`: `1.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `79/79` passed across all 8 families (`integration_and_anti_bypass` 9/9, `hard_constraints_and_boundaries` 4/4, `regime_conversion_density` 12/12, `regime_phase_stability` 12/12, `regime_mosaicism` 12/12, `regime_assay_dropout` 12/12, `regime_offspring_relay` 12/12, `pooled_cohort` 6/6); `total_wall_sec = 33.95`, `peak_hwm_kib = [108260, 132464, 109036]`, `max_worker_file_bytes = 14342968`, `min_headroom_pct = 15.2`, `binding_gate = "Dropout:change"`.
- **Nop trial** (`bme-130-nature-human-de-novo-mutation-rate-nop/bme-130-nature-human-de-novo-mut__JYBjETS/`):
  - `verifier/reward.txt`: `0.0`
  - Job & trial `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `2/3` passed, cleanly aborted at `static_prefix_and_extension`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Interval Weighting & 4-State Inheritance Brier Loss** (`tests/metrics.py` lines 163–187): Verified canonical bit mapping `ac = (D == 0)` (1 = A/C), focus endpoint weight `8.0` iff `focus[t-1] == j or focus[t] == j` (still 8 if both ends), broadcast across both sides (`w_den = sum(w) * 2.0`), exact `(q00, q01, q10, q11) = 0.5 * (2-a-b-d, b-a+d, a-b+d, a+b-d)` against one-hot `2*y0 + y1`, and single `sqrt(inh_num / w_den)` after pooling. Matches `CONTRACT.md` verbatim.
2. **Call Error Tie-Breaking & Double Penalty** (`tests/metrics.py` lines 201–209): Verified positive call threshold `max(event[:, 1:]) >= 0.5`, smallest maximizing nonzero class via `np.argmax`, hit requiring exact match `called_cls == et_v`, and `(C + E - 2H) / val_den` over valid pairs only. Matches `CONTRACT.md` verbatim.
3. **Per-Haplotype Rate, Family Recurrence & Two-Row Override** (`tests/metrics.py` lines 212–239; `tests/cohort_gen.py` lines 165–178): Verified motif bands `{1-2, 3-6, 7-10}`, `(P-E)^2 / (4V)` per nonempty `(chrom, child, band)` group, `(P-E)^2 / V` per row with `V > 0` valid children for `candidate[t]`, and exact two-row boundary override (`flip=0`, `decay=0`, `switch[1]=(1,0)`, `focus=c0`, `start=(1,0)`, `slip=1`, `depth[0]=9`, `dropout[0]=1`). Matches `CONTRACT.md` verbatim.
