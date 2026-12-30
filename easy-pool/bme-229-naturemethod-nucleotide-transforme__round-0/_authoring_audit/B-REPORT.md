# Role B Blind Independent Verification Report

Task ID: `bme-229-naturemethod-nucleotide-transforme` (`T05_CSB`, `compbio-gpu` base image, CPU execution)

## 1. Pre-Check & Contract Audit

1. **Day-1 Anonymity & Zero Provenance Leaks**: Passed (`0` matches across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`). All 8 public artifact SHA-256 hashes match `PUBLIC-HANDOFF.md` byte-for-byte.
2. **Base Image & Harbor Compatibility**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and defines `verifier.timeout_sec = 600.0`.
3. **Real-BME-Systems Authenticity**: Verified. The task embeds a non-trivial offline shared KV-cache compilation problem directly inside adapted upstream 6-mer DNA Transformer source modules (`KmersTokenizer`, `MultiHeadAttention`, `SelfAttentionBlock`, `LMHead`, `Encoder`), requiring coupled nonlinear optimization across two attention layers, four views, 4104-vocab masked readout, and exact view-group moment conservation (50 coupled scalar equality constraints in 174 continuous free log-offset degrees of freedom + 29 discrete key selections).
4. **Contract Completeness**: Verified unambiguous. Every schema rule, coordinate/overlap rule (`max(s, a) < min(e, b)` half-open base spans), metric formula, weighting, and pooled/worst threshold in `CONTRACT.md` is self-contained and consistent.

## 2. Independent Hidden Verifier Design (`tests/`)

The blind hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/worker.py`, `tests/regimes.py`) was designed and frozen strictly from `CONTRACT.md` before inspecting `solution/`:

- **Isolation & Anti-Bypass (`integrity_and_isolation`, 5 checks)**:
  - Verifies exact SHA-256 preservation of `model.py`, `tokenizers.py`, and every byte of `layers.py` outside `        # BEGIN COMPILER\n` .. `        # END COMPILER\n`.
  - Copies only the three verified `.py` files into a fresh read-only temporary directory (`0o555`/`0o444`), runs `worker.py` in an empty temporary working directory with `/workspace` excluded from `sys.path`, and verifies `/workspace` is untouched during evaluation.
  - Replays candidate `(ids, bias)` on an independent untouched reference `Encoder` loaded from a separate reference copy of the starter source modules, and verifies before/after every call that `panel`, model parameters, module attributes, thread count (`<= 2`), and `torch.are_deterministic_algorithms_enabled()` are never mutated.
- **Interface & Smoke Check (`contract_schema_and_smoke`, 2 checks)**:
  - Verifies `MultiHeadAttention.plan` is a `staticmethod` and validates the reduced-capacity smoke panel (`K=6`) callability, output schema, and reference replay.
- **12 Independent Adversarial Genomic Regimes (`R01`–`R12`, 5 panels each = 60 scored panels, 72 regime-axis checks)**:
  - Every panel strictly obeys `CONTRACT.md` (`480 <= len(dna) <= 560`, `80 <= N <= 125`, 12 distinct 6-mer masks per view, 4 ordered disjoint nonempty base intervals, `K = 30`, `make_panel(seed, ...)`):
    1. `R01_isochore_baseline`: Genomic GC isochore (`0.34 -> 0.66`), panel 0 at exact lower length boundary `len(dna) = 480` (`N = 81`).
    2. `R02_gc_rich_cpg`: CpG-enriched high-GC sequences with reduced 6-mer diversity.
    3. `R03_at_homopolymers`: AT-rich sequences with 8–15 bp poly-A/T homopolymer tracts requiring positional disambiguation.
    4. `R04_tandem_repeats`: Short tandem repeats (6/9/12-mer blocks with point mutations).
    5. `R05_heavy_n_fragmentation`: High `N` fragmentation driving token count to `114 <= N <= 125` (worst compression ratio `30/125`).
    6. `R06_boundary_touching`: Adjacent touching intervals (`b0 == a1`, `b2 == a3`) on mid-6-mer offsets testing exact half-open overlap and multi-interval tokens.
    7. `R07_narrow_asymmetric`: Two narrow (14–24 bp) + two broad (100–135 bp) intervals breaking mass-only selectors.
    8. `R08_edge_anchored`: Intervals anchored at `[0, w0)` and `[L - w3, L)` testing `<cls>` exclusion and terminal spans.
    9. `R09_shared_hotspot_masks`: 9/12 masked 6-mers shared across all three masked views.
    10. `R10_disjoint_interval_masks`: 36 completely disjoint masked 6-mers across the three views (`> K = 30` capacity), concentrated in intervals.
    11. `R11_long_frameshift`: Near-maximum lengths (`542..560` bp, panel 4 exact `560`) with 5–6 frame-shifting `N` insertions (`N = 106..124`).
    12. `R12_chimeric_multistress`: Four-domain chimeric locus (CpG + AT + tandem repeat + GC-biased) with `N` linkers, touching narrow/wide intervals, and overlapping masks.
- **Aggregate Pooled & Worst SLA Gate (`pooled_and_worst_sla`, 12 checks)**:
  - Unrounded float64 comparison against all 6 pooled and all 6 worst limits in `CONTRACT.md`.
- **Determinism & Resource Budget (`determinism_and_resources`, 3 checks)**:
  - Re-runs `R01[0]` and `R12[4]` at the end of the same process after 60 intervening panels (`torch.equal(ids)` and `max |dbias| <= 1e-12`).
  - Verifies peak RSS (`RUSAGE_SELF + RUSAGE_CHILDREN`) `< 3 GiB`.

Total mandatory hidden checks: **94** (`reward.txt = 1.0` iff `94/94` pass, else `0.0`).

## 3. Independent Wrong-Control Matrix (`b-controls/`)

All 6 independent wrong controls were executed inside the container (`--cpus=2`, thread caps = 2) against the frozen hidden verifier. All 6 scored **`0.0`**:

| Control | Description | Reward | Pass / Total | Time (s) | Failure Mode |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | `0.0` | `6 / 7` | 1.85 | `NotImplementedError` caught cleanly |
| `ctrl2_standalone_bypass` | Monkey-patches `MultiHeadAttention.__call__` inside compiler block | `0.0` | `7 / 82` | 2.05 | Caught by module immutability check + isolated reference replay |
| `ctrl3_decoupled_static` | Top dense attention-mass keys + static log-mass bias | `0.0` | `10 / 94` | 2.35 | Fails all 6 pooled & all 6 worst axes (`state=0.344`, `sb=0.229`) |
| `ctrl4_strong_competent` | Interval+mask+leverage key selection + 2-stage annealed strong-Wolfe L-BFGS | `0.0` | `26 / 94` | 15.23 | Fails all 6 pooled & all 6 worst axes (`state=0.184`, `rsp=0.099`, `occ=0.072`, `rd=0.126`, `sb=3.88e-3`, `ob=2.71e-3`) |
| `ctrl5_strong_gn` | `ctrl4` + post-hoc damped Gauss-Newton projection onto exact 50 bias constraints | `0.0` | `23 / 94` | 28.08 | Fails all 6 pooled & all 6 worst axes (`state=0.222`, `rsp=0.128`, `occ=0.084`, `rd=0.167`, `sb=4.07e-4`, `ob=8.24e-5`) |
| `ctrl6_omp_lbfgs_no_conserve` | Joint Gram-matrix OMP + exact LMHead Gram contraction + 4-stage penalty L-BFGS up to `1e8` (no Jacobian conservation) | `0.0` | `66 / 94` | 17.29 | Passes all 4 local fidelity axes (`state=0.112`, `rsp=0.071`, `occ=0.041`, `rd=0.079`) but fails BOTH `state_bias` (`1.41e-3`) and `occupancy_bias` (`1.30e-3`) across all 12 regimes (`28` failed checks) |

Controls `ctrl5` and `ctrl6` together confirm both halves of the problem are binding: heuristic key selection fails even with Gauss-Newton projection, and Gram-matrix OMP + continuation L-BFGS fails both conservation laws across all 12 regimes without exact Jacobian conservation projection.

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via `harbor run -e docker`:
- **Oracle**: `reward = 1.0`, `0` exceptions, `94 / 94` checks passed, verifier runtime `56.524 s` (`10.61x` below `verifier.timeout_sec = 600.0`), peak RSS `1191.3 MiB` (`< 3072 MiB`), bit-exact repeat determinism (`max_bias_diff = 0.0`).
- **NOP**: `reward = 0.0`, `0` exceptions, `6 / 7` checks passed, verifier runtime `1.998 s`.

| Axis | Scope | Oracle | Limit | Headroom | Binding Regime (Worst) |
|---|---|---:|---:|---:|---|
| State | Pooled | 0.117165 | 0.142 | 17.49% | — |
| Response | Pooled | 0.073931 | 0.094 | 21.35% | — |
| Occupancy | Pooled | 0.045947 | 0.060 | 23.42% | — |
| Readout | Pooled | 0.074957 | 0.093 | 19.40% | — |
| State bias | Pooled | 2.00086e-07 | 2.45e-07 | 18.33% | — |
| Occupancy bias | Pooled | 2.00027e-07 | 2.45e-07 | 18.36% | — |
| State | Worst | 0.132293 | 0.164 | 19.33% | `R05_heavy_n_fragmentation` |
| Response | Worst | 0.086470 | 0.105 | 17.65% | `R01_isochore_baseline` |
| Occupancy | Worst | 0.050451 | 0.069 | 26.88% | `R11_long_frameshift` |
| Readout | Worst | 0.083124 | 0.110 | 24.43% | `R01_isochore_baseline` |
| State bias | Worst | 2.00122e-07 | 2.50e-07 | 19.95% | `R09_shared_hotspot_masks` |
| Occupancy bias | Worst | 2.00042e-07 | 2.50e-07 | 19.98% | `R09_shared_hotspot_masks` |

Every single continuous SLA has `>= 17.49%` fair oracle headroom (pooled axes `17.49%–23.42%`, worst axes `17.65%–26.88%`). Temporary verification image `bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify` has been removed. Verdict: **`ready_for_c`**.
