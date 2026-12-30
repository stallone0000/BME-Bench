# Role B Blind Independent Grader Report — `bme-207-bioinformati-megapx-fast-and-space` (Round 1 — Post-C Repair)

## 0. Role C Audit Repair Summary
Both fairness/contract-compliance defects identified in Role C's Round 1 audit (`C-REPORT.md`, score 76/100) have been fixed in `tasks/bme-207-bioinformati-megapx-fast-and-space/tests/`:
1. **`tests/workloads.py` (`E8_cross64_consecutive_refresh`)**: Replaced out-of-alphabet short-fragment tokens `"A*BC*DEFG"` (containing `'B'`) and `"XY*ZW"` (containing `'X'`, `'Z'`) with strictly valid `<5`-aa tokens `"A*CD*EFGH"` and `"AC*DF"` over `ACDEFGHIKLMNPQRSTVWY`. Added `validate_token()` and `validate_query()` assertions enforced inside both `write_batch()` and `epoch()` across every source bank (`sources[0..2]`), merged collection, and query in all 10 edge streams and all 6 scored streams (verifying exact alphabet membership `ACDEFGHIKLMNPQRSTVWY`, no empty `*`-delimited segments, and all `CONTRACT.md` envelope limits).
2. **`tests/unit_antibypass.cpp` (`valid_cases`)**: Restricted all direct `Mutate::mutateSingleSequenceHashes` calls strictly to `CONTRACT.md`'s domain `L in {4, 5}` across 14 unit cases while alternating `L=4` and `L=5` on identical sequences (`"AAAAA*WW*YYYYY"` with `4 -> 5 -> 4`, plus `"IIIII*LLLLL"`, `"ACDE*FGHI*KLMN*P"`, `"MPEPTIDEK*MPEPTIDEK"`, and `"WCHPY*ASVIL"` at both `L=4` and `L=5`).
3. **Post-Repair Regression Checks**:
   - A strictly contract-validating solver (aborting on any residue outside `ACDEFGHIKLMNPQRSTVWY*` or any `loss not in {4, 5}`, using a 2-slot `std::array<..., 2>` cache indexed by `loss - 4`) passed `unit_antibypass` (`14` unit cases) and all `10/10` edge streams including `E8_cross64_consecutive_refresh`.
   - An `L`-ignoring cache in `mutate.cpp` still fails `unit_antibypass` (`rc=1`, mismatch on `AAAAA*WW*YYYYY` at `loss=5`: `got_sz=32 exp_sz=82`).
   - `ctrl2_standalone_bypass` is still caught by `unit_antibypass` filter-perturbation (`rc=1`).
   - Fresh native Harbor 0.28.0 `oracle` (`1.0`, `28/28`) and `nop` (`0.0`, `2/20`) receipts were regenerated against the repaired `tests/` (`task_checksum = bcedea1ca1149fea425d6a06835585205c98905e42560718f4641c4e0f4a9c72`).

---

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Independence**: All hidden verifier hardening (`tests/unit_antibypass.cpp`, `tests/workloads.py`, `tests/grade.py`) and all 6 independent wrong controls (`ctrl1_nop` through `ctrl6_super_strong`) were designed, written, frozen, and executed strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) prior to inspecting `solution/`.
- **Public Surface Integrity & Day-1 Anonymity**:
  - All 11 files listed in `PUBLIC-HANDOFF.md` matched their SHA-256 digests verbatim.
  - Full scan of `instruction.md`, `task.toml`, and `environment/**` confirmed zero provenance leaks (no paper title, author, venue, DOI, arXiv, GitHub URL, upstream project alias, local usernames, hostnames, `/data/shared` paths, or mirror URLs).
  - `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` and retains default `root` (`uid=0`) for Harbor Codex compatibility.
  - `tests/NOTICE` (MIT license notice) is retained outside the public image in `tasks/.../tests/NOTICE`.
- **Real-BME-Systems Authenticity**: Confirmed genuine C++20 proteomics de novo peptide screening engine built on real upstream `Mutate` / `AminoAcidsProcessing` / `HIBF` / `Filter` classes and BLOSUM62 substitution matrix (`src/scores`), upgraded into an interactive multi-source live-publication streaming protocol with exact lossless biclique cover, versioned panel quarantine retention, and five competing systems cost axes.
- **Contract Consistency**: Verified `CONTRACT.md` has zero ambiguities, contradictions, or undocumented tie-breaks; all formulas, binary framing, and exact decimal cost ceilings are unambiguous.

---

## 2. Independent Hidden Verifier Design (`tasks/.../tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the main container after the agent exits and invokes `/tests/test.sh` (with `trap cleanup EXIT`, `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).

### Verifier Components
- **`tests/grade.py`**: Isolated clean-copy build (`g++ -O3 -std=c++20 -Isrc src/main.cpp -o screen`) using canonical fixed `src/{main.cpp,engine.hpp,scores}` verified by SHA-256 against workspace files; enforces `<= 1 MiB` regular-file submission limits, unprivileged execution (`nobody`, read-only cwd, `RLIMIT_AS = 2304 MiB`, `RLIMIT_FSIZE = 0`, `100 s` per-stream wall timeout, `384 MiB` stdout limit), interactive commit-before-observation framing, duplicate-panel rejection, exact `fractions.Fraction` cost arithmetic (zero floating-point rounding), and quarantine retention accounting (`U[-1]=U[0]=0`, pinned `U[e]+U[e-1]`, non-cancellable retirement).
- **`tests/auditor.cpp`**: Independent C++20 exact reference auditor reconstructing `S[b]` across the full `3,200,000 × B` key-bin universe, asserting 100% lossless exact cover (no missing, duplicate, or spurious `(bin, key)` pairs), rebuilding every panel's `Filter` bit-for-bit, verifying every `R[q,b] + 256*A[q,b]` cell (`R >= C`), all `Q` row sums, all `B` column sums, exact EOF, and exact `E, W, F, sum_n, sum_meta, sum_hm, sum_h`.
- **`tests/unit_antibypass.cpp`**: Direct C++20 member test harness compiled against an instrumented `engine.hpp`:
  1. Direct `Mutate::mutateSingleSequenceHashes` exactness across `L in {4, 5}` (14 cases), alternating `L=4` and `L=5` on identical sequences (`4 -> 5 -> 4`) to enforce `L`-aware caching, including `<5`-aa-only tokens (empty result), `AAAAA` (key 0), `YYYYY` (key 3199999), `I`/`L` distinction, and duplicate window deduplication.
  2. Independent fresh `HIBF` object isolation (interleaved calls across two distinct `HIBF` instances) and read-only enforcement on driver-owned fields (`sources`, `refresh`, `previous`).
  3. **Filter-Perturbation Anti-Bypass**: Verifies `buildSingleIBF` is invoked on every exact panel in `multiIndexing`, AND injects synthetic collision bits into the `Filter` returned by `buildSingleIBF` for a guaranteed-absent key — proving the candidate genuinely probes the returned `Filter` (`R` increases by +1 while `A` remains exact) rather than calling `buildSingleIBF` as a dummy and running a standalone bypass.
  4. Multi-lane colliding-panel deduplication check (`rows=1, hashes=1` with split lanes covering bin 0 -> `R == y`, not `2*y`, while `A` stays exact).
- **`tests/workloads.py`**: Deterministic hidden workload generator with brand-new independent seeds (`8491337 + idx * 199`) and strict `ACDEFGHIKLMNPQRSTVWY` alphabet & contract-envelope assertions on every token and query:
  - **Family `exact_semantics_boundary` (10 streams)**: `E1_minimal_keys_IL`, `E2_threshold_integer_exact`, `E3_repeats_overlaps`, `E4_blosum_boundary_L5`, `E5_star_short_exclusion`, `E6_multi_bin_calls`, `E7_duplicate_expiry_and_reentry` (5-epoch withdrawal & re-entry), `E8_cross64_consecutive_refresh` (`B=65`, consecutive `(1,1,2,2)`, empty `-` and valid `<5`-aa dynamic tokens `"A*CD*EFGH"` / `"AC*DF"`), `E9_maxB512_maxlen32_envelope` (`B=512`, 32-aa peptides, `D=75/100`), `E10_threeway_overlap_withdrawal` (all Venn regions of `S0, S1, S2`).
  - **Determinism & Zero-Observation-Leakage**: Cold-start replay determinism AND identical-reference/alternate-observation layout byte-identity tested on both `E7` and `E8` (`B=65, T=5`).
  - **6 Independent Scored 5-Epoch Proteomics Regimes**:
    1. `clade_hierarchy` (`B=384, L=4`, refresh `(2,1,2,1)`)
    2. `ragged_length_skew` (`B=384, L=5`, refresh `(1,2,2,1)`, ragged truncation + empty `-` dynamic tokens)
    3. `mosaic_cross_clade` (`B=384, L=4`, refresh `(1,2,1,2)`, horizontal mobile domains across families)
    4. `non_aligned_drift` (`B=379` prime, `L=5`, refresh `(2,2,1,2)`, elevated `I`/`L` & evolutionary drift + empty `-` dynamic tokens)
    5. `adversarial_query_snr` (`B=384, L=5`, refresh `(2,1,1,2)`, heavy background decoys + repeated & retired-version queries)
    6. `large_scale_metaproteome` (`B=512, L=4`, refresh `(1,1,2,1)`, large-scale skewed + horizontal domains)
    Each epoch draws cross-source overlapping accessions from **both** Source 0 and the sister dynamic source (`banks[3-s]`), plus queries targeting both active and retired versions.
  - **Family `pooled` (5 checks)**: Exact rational mean ceilings across all 6 regimes.
  - **Total hidden checks**: **28** (`7` integrity/anti-bypass/determinism/causality + `10` exact-semantics/lifecycle + `6` scored regimes + `5` pooled mean limits).

---

## 3. Wrong-Control Discrimination Matrix (All Kept in `authoring/.../b-controls-r1/`)

| Control | Strategy Summary | Passed / Total | Reward | Storage (≤4.29 / ≤4.38) | Writes (≤1.12 / ≤1.15) | Reads (≤14.0 / ≤14.3) | False Disp (≤0.248 / ≤0.253) | Quarantine (≤2.03 / ≤2.08) | Primary Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Ctrl 1: `nop`** | Untouched starter workspace | 2 / 20 | **0.0** | — | — | — | — | — | Fails `mutate` expansion, exact cover on all 16 streams |
| **Ctrl 2: `standalone_bypass`** | Calls `buildSingleIBF` dummy, discards returned `Filter`, uses own filter | 19 / 28 | **0.0** | 0.151 / 0.213 | **2.000 / 2.000** | 2.004 / 2.026 | **0.970 / 0.977** | 0.303 / 0.427 | **Caught by filter-perturbation anti-bypass** + fails `build_writes` & `false_dispatches` (6/6 regimes) |
| **Ctrl 3: `decoupled_static`** | Exact 1-bin/lane size-sorted HIBF (`h=2`), no cross-bin sharing or source versioning | 20 / 28 | **0.0** | 3.979 / 4.201 | **2.000 / 2.000** | 2.004 / 2.026 | 0.153 / 0.158 | **8.022 / 8.498** | Passes all 17 correctness checks; fails `build_writes` & `quarantine_peak` on 6/6 regimes |
| **Ctrl 4: `r0_winner` (Archived Round-0 Winner)** | Full Round-0 optimal biclique retiling on combined `bins` without source-isolated versioning | 21 / 28 | **0.0** | 3.075 / 3.075 | 0.783 / 0.785 | 2.817 / 3.300 | 0.225 / 0.230 | **6.206 / 6.247** | Passes all 17 correctness checks + 4 Round-0 axes; fails `quarantine_peak` by 3× on 6/6 regimes |
| **Ctrl 5: `strong_competent`** | Source-isolated `saved[0..2]` + MinHash clustering + exact-support shared lanes (`h=3/2`) | 20 / 28 | **0.0** | 1.730 / 2.084 | 0.647 / 0.699 | **16.706 / 20.264** | **1.315 / 1.626** | 1.706 / **2.348** | Passes all 17 correctness checks; fails `read_traffic` & `false_dispatches` (6/6) + `quarantine_peak` max |
| **Ctrl 6: `super_strong_tuned`** | Source-isolated `saved[0..2]` + capped exact-support masks + analytic FPR-budgeted `(n, h)` sizing | 18 / 28 | **0.0** | **4.396 / 4.530** | **1.132 / 1.167** | 9.317 / 10.400 | **0.260 / 0.287** | **3.645 / 4.410** | Passes all 17 correctness checks + `read_traffic`; fails **4 of 5 competing axes** across all 6 regimes |

All 6 independent wrong controls — including the archived Round-0 winning strategy (`ctrl4_r0_winner`) and two progressively stronger Round-1 frontier-caliber baselines (`ctrl5_strong_competent`, `ctrl6_super_strong`) — cleanly fail with `reward = 0.0`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`, Post-Repair)

Executed natively via `harbor run -e docker` on the repaired `tests/` (`task_checksum = bcedea1ca1149fea425d6a06835585205c98905e42560718f4641c4e0f4a9c72`):
- **`oracle` (`bme-207-bioinformati-megapx-fast-and-space-oracle`, trial `bme-207-bioinformati-megapx-fast__Vf6JkSe`)**: `reward.txt = 1.0`, `28 / 28` passed, `0` Harbor exceptions, verifier elapsed **`92.738 s`** (total Harbor job `1m 53s`). `verifier.timeout_sec = 720.0 s` gives **`7.76×`** margin (`>= 4×` required).
- **`nop` (`bme-207-bioinformati-megapx-fast-and-space-nop`, trial `bme-207-bioinformati-megapx-fast__TSNBGAB`)**: `reward.txt = 0.0`, `2 / 20` passed, `0` Harbor exceptions, verifier elapsed **`11.460 s`** (total Harbor job `26s`).

### Oracle 5-Axis Quantitative Headroom Table

| Metric | Oracle Pooled Mean | Mean Ceiling | Pooled Headroom | Oracle Regime Max | Regime Ceiling | Regime Max Headroom | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Active storage (bits/inc) | 3.446820 | 4.29 | **19.65%** | 3.538875 | 4.38 | **19.20%** | PASS |
| Build writes (writes/inc) | 0.903939 | 1.12 | **19.29%** | 0.928075 | 1.15 | **19.30%** | PASS |
| Read traffic (bits/pos/bin) | 11.743191 | 14.0 | **16.12%** | 12.350000 | 14.3 | **13.64%** | PASS |
| False dispatches (`F/(WB)`) | 0.203012 | 0.248 | **18.14%** | 0.218149 | 0.253 | **13.77%** | PASS |
| Quarantine peak (bits/inc) | 1.654566 | 2.03 | **18.49%** | 1.713976 | 2.08 | **17.60%** | PASS |

All 5 pooled continuous SLAs sit squarely inside the `16.1%–19.7%` fair oracle headroom band, both Role C fairness/contract-compliance defects are verified resolved, and all temporary Docker images and `__pycache__` caches have been removed. Verdict: **`ready_for_c`**.
