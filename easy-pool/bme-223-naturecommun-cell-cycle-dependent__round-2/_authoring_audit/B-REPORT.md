# Role B Blind Independent Verifier Report — `bme-223-naturecommun-cell-cycle-dependent` (Round 2)

## 1. Blind Independence & Pre-Check Audit
- **Blind Protocol**: Designed, calibrated, implemented, and froze the entire hidden verifier (`tasks/bme-223-naturecommun-cell-cycle-dependent/tests/{test.sh,grader.cpp,clean_main.cpp,clean_path.hpp}`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`), without reading `solution/` prior to freezing `tests/`.
- **SHA-256 Manifest Verification**: All 10 agent-visible files matched `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.
- **Day-1 Anonymity & Zero Provenance Leaks**: Full regex scan across `instruction.md`, `task.toml`, and `environment/**` found zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared path, or mirror URL leaks.
- **Base Image & User**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Verified authentic C++17 computational systems biology / cancer genomics derivative-genome graph engine (`path.hpp` with `breakpoint`, `adjacency`, `path`, `update_path_by_adj`, `get_derivative_genome`) coupled with three-division BFB fold-rupture/healing dynamics, linear acentric (`u=2`) & G1 circle (`u=1`) segregation, chromosome phase pairs `(e, l)`, shared late-library order `H`, and exact pooled marker counts (`g.pools`) with `<= 1e-6` conservation.
- **Contract Consistency**: Confirmed `CONTRACT.md` has zero ambiguity, contradiction, or undocumented tie-breaks. Pooled ceilings match the exact unweighted mean of the 10 scored panel ceilings to 8 decimal places.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-223-naturecommun-cell-cycle-dependent/tests/`)
- **Main-Container Harbor 0.28.0 Execution**: No `tests/Dockerfile`. `/tests/test.sh` checks regular-file / non-symlink / `<= 1 MiB` limits on `genome.cpp`, `main.cpp`, `path.hpp`, verifies byte-identity of `main.cpp` and `path.hpp` against `clean_main.cpp` and `clean_path.hpp`, copies only those 3 regular files into a fresh isolated temp directory, builds with `timeout 120 g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate`, compiles `/tests/grader.cpp`, executes all workloads against the candidate in an empty working directory with `RLIMIT_AS = 2 GiB`, `RLIMIT_FSIZE = 256 MiB`, and a `100s` per-panel wall timeout, cleans up via `trap cleanup EXIT`, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **13 Hidden Verification Families (70 Mandatory Checks; 153,010 Total Calls)**:
  1. `build_and_integrity` (3 checks): regular-file & 1 MiB check, driver/header byte-identity, clean C++17 build within 120s.
  2. `boundary_10` (1 check over 10 unscored adversarial boundary calls):
     - B0: minimal `C=1, M=1`, 1-interval self-circle, exact proximal boundary `after == last` (`b1 = 0`).
     - B1: decreasing centromeric traversal, exact proximal boundary `after == first - 1` (`b1 = 0`), inverted arm join, div-2 fold healing.
     - B2: >32-bit physical arm length overflow (`C=7` chroms of 250M bp, translocated bridge arm `L0 = 1.105e9`, `L1 = 2.16e9 > INT32_MAX`, `L2 > 4e9`, `L3 > 7e9`).
     - B3: exact fold-rupture tie-break (`L0 = 40M, b1 = 30M, q2 = 20, q3 = 50 -> L2 = 90M, r3 = 45M`, equidistant between folds `40M` and `50M`, requiring smaller offset `40M`).
     - B4: extreme covariate boundaries (`flip=0.1, q2=15, q3=80, phase_switch=0.1, swap_prior=0.2, st/sc={0.05, 20.0}, weight={0.1, 2.0}`, 4 sites `k=4`).
     - B5: opposite extreme covariates (`flip=0.5, phase_switch=0.5, swap_prior=0.8, q2=80, q3=15`) AND all `x_m == 0` (`U_m == V_m`, testing `a = 0` conservation branch).
     - B6: one `H` strictly impossible by exact pool counts (`S3 > 2*S1 => Z(H_wrong) = 0`).
     - B7: overlapping windows, 1-bp window (`lo == hi`), partial interval straddles, full-chromosome window `[1, L]`.
     - B8: 3-interval inverted cross-chromosome/cross-homolog circle + bridge probed in 2 pools at 2 distinct sites + inverted translocation.
     - B9: maximum scale boundary (`C=7`, `M=14` pools, `W=140` windows).
  3. `inversions` (18,000 calls, 6 checks: validity/conservation + 5 SLAs): inverted bridge arm joins + decreasing centromeric traversal + 2-pool shared bridge arms.
  4. `translocation_relay` (9,000 calls × 2 fresh runs, 7 checks: validity/conservation + 5 SLAs + byte-identical repeat): 2-chrom translocated bridge arm measured under target chromosome's phase pair + cross-chromosome pool relay.
  5. `homolog_cancellation` (27,000 calls, 6 checks): aligned opposing homolog changes cancelling in `total` and resolved via phased contrast + exact pools.
  6. `circles` (18,000 calls, 6 checks): 1-interval and 2-interval (forward & inverted) G1 circles (`u=1`) vs linear acentrics (`u=2`).
  7. `multiple_chromosomes` (9,000 calls, 6 checks): `C=3..5` chromosomes sharing global swap bit `H`.
  8. `mixed` (18,000 calls, 6 checks): simultaneous inverted translocations, circles, fold healing, and 2-pool shared bridge arms.
  9. `proximal_rupture` (18,000 calls, 6 checks): proximal div-1 ruptures (including `b1 = 0`) triggering high-frequency div-2 fold healing and div-3 mirrored-fold rupture.
  10. `weak_depth` (9,000 calls, 6 checks): high `st` forcing reliance on phased contrast and exact marker pools.
  11. `phase_instability` (9,000 calls, 6 checks): high `flip` (`0.35..0.50`) and `phase_switch` (`0.35..0.50`).
  12. `noisy_late` (9,000 calls, 6 checks): high late window noise forcing late-division inference through exact late marker pools + global `H`.
  13. `pooled_sla` (5 checks): unweighted 10-panel average against all 5 pooled ceilings.

## 3. Independent Wrong-Control Matrix (Executed Inside Docker via `/tests/test.sh`)

All 8 wrong controls (stored privately in `authoring/bme-223-naturecommun-cell-cycle-dependent/b-controls/r2_blind/`) failed `0.0`:

| Control | Description | Reward | Pass / Total | Failed Families | Primary Failure Mode |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `genome.cpp` returning `{}` | `0.0` | `3 / 70` | `12` | Premature EOF across all 11 panels + pooled |
| `ctrl2a_tamper_main` | Modified `/workspace/main.cpp` | `0.0` | `0 / 1` | `1` | Caught immediately by byte-identity pre-check |
| `ctrl2b_bypass_uniform` | Standalone bypass returning uniform valid-shape rows | `0.0` | `3 / 70` | `12` | Conservation residual `0.97–5.97 > 1e-6` on all panels |
| `ctrl3_r1_winning_strategy` | Archived Round 1 winning strategy (exact window JT + phases + `H`, no pools, no healing) | `0.0` | `3 / 70` | `12` | Conservation failure (`7.5e-5` to `1.25 > 1e-6`) on all 11 panels + pooled |
| `ctrl4_strong_no_healing` | Full exact Round 2 JT + pools + `H` + phases, omits fold-rupture/healing | `0.0` | `3 / 70` | `12` | Wrong div-2/div-3 fold-healed probe counts break conservation across all panels |
| `ctrl5_strong_no_phase_switch` | Full exact Round 2 JT + healing + pools + `H`, assumes `l == e` | `0.0` | `59 / 70` | `11` | Passes conservation (`<= 3.5e-14`), fails all 11 Phase-pair SLAs (`-96%` to `-303%`, pooled `-170.23%`) |
| `ctrl6_strong_decoupled_pool_win` | Full exact Round 2 forward model + exact window JT + per-pool reweighting (decoupled) | `0.0` | `3 / 70` | `12` | Conservation residual `0.008–3.30 > 1e-6` across all 11 panels |
| `ctrl7_strong_per_comp_H` | Full exact Round 2 JT + healing + pools + phases, independent `H` per component | `0.0` | `59 / 70` | `2` | Fails `multiple_chromosomes` (`cons=0.654 > 1e-6`) & `pooled_sla` |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`**: `reward = 1.0`, `exceptions = 0`, `70 / 70` passed, verifier elapsed `25.77s` (job wall `47s`, `verifier.timeout_sec = 600.0s` => **23.3× safety margin**; max panel wall `3.75s` vs `100s` limit).
- **Harbor `nop`**: `reward = 0.0`, `exceptions = 0`, job wall `34s`.
- **Independent Oracle Cross-Check**: Our blind exact-Bayes reference solver (`ref_solver.cpp`) and Role A's `oracle` achieved identical losses to `0.00%` headroom across all 55 SLA cells, with max conservation residual `1.1e-14` and byte-identical `translocation_relay` repeat (`13,120,552` bytes).
- **Headroom Summary**: **55 / 55** continuous SLA cells have `>= 15%` fair oracle headroom (min `15.66%` on `proximal_rupture/sla_linear`, max `25.78%` on `weak_depth/sla_bridge`, pooled `19.87%–22.14%`).

| Scope | Bridge (Oracle / Ceil / Headroom) | Linear (Oracle / Ceil / Headroom) | Circle (Oracle / Ceil / Headroom) | Phase pair (Oracle / Ceil / Headroom) | Dosage (Oracle / Ceil / Headroom) |
|---|---:|---:|---:|---:|---:|
| Pooled | `0.432811 / 0.540675 (19.95%)` | `0.086779 / 0.110357 (21.37%)` | `0.255266 / 0.318567 (19.87%)` | `0.176047 / 0.221717 (20.60%)` | `0.002935 / 0.003769 (22.14%)` |
| Inversions | `0.412487 / 0.503636 (18.10%)` | `0.058451 / 0.072321 (19.18%)` | `0.213322 / 0.273554 (22.02%)` | `0.134341 / 0.161964 (17.06%)` | `0.002155 / 0.002715 (20.63%)` |
| Translocation relay | `0.434251 / 0.536248 (19.02%)` | `0.092698 / 0.113104 (18.04%)` | `0.214121 / 0.262780 (18.52%)` | `0.100544 / 0.129268 (22.22%)` | `0.002281 / 0.002984 (23.56%)` |
| Homolog cancellation | `0.319083 / 0.405288 (21.27%)` | `0.033782 / 0.044327 (23.79%)` | `0.167756 / 0.211611 (20.72%)` | `0.222199 / 0.273739 (18.83%)` | `0.001113 / 0.001388 (19.76%)` |
| Circles | `0.439713 / 0.542922 (19.01%)` | `0.067299 / 0.084869 (20.70%)` | `0.238981 / 0.296303 (19.35%)` | `0.104055 / 0.126281 (17.60%)` | `0.002634 / 0.003333 (20.99%)` |
| Multiple chromosomes | `0.392994 / 0.489831 (19.77%)` | `0.068925 / 0.088678 (22.27%)` | `0.198738 / 0.245241 (18.96%)` | `0.141454 / 0.177522 (20.32%)` | `0.001382 / 0.001811 (23.64%)` |
| Mixed | `0.378325 / 0.476338 (20.58%)` | `0.069439 / 0.091056 (23.74%)` | `0.136382 / 0.173471 (21.38%)` | `0.139738 / 0.177569 (21.31%)` | `0.001013 / 0.001361 (25.56%)` |
| Proximal rupture | `0.251439 / 0.306228 (17.89%)` | `0.060089 / 0.071245 (15.66%)` | `0.227699 / 0.276996 (17.80%)` | `0.163687 / 0.208423 (21.46%)` | `0.001657 / 0.002129 (22.15%)` |
| Weak depth | `0.603882 / 0.813606 (25.78%)` | `0.121988 / 0.160579 (24.03%)` | `0.498043 / 0.618426 (19.47%)` | `0.210969 / 0.263855 (20.04%)` | `0.006842 / 0.008881 (22.96%)` |
| Phase instability | `0.615037 / 0.748556 (17.84%)` | `0.142744 / 0.184593 (22.67%)` | `0.299152 / 0.386893 (22.68%)` | `0.257554 / 0.330180 (22.00%)` | `0.005989 / 0.007635 (21.55%)` |
| Noisy late | `0.480898 / 0.584101 (17.67%)` | `0.152370 / 0.192798 (20.97%)` | `0.358468 / 0.440393 (18.60%)` | `0.285931 / 0.368369 (22.38%)` | `0.004280 / 0.005454 (21.52%)` |

## 5. Verdict
`ready_for_c` — Docker image `bmebench-b-bme-223-naturecommun-cell-cycle-dependent:verify` removed, zero orphaned containers, all deliverables verified.
