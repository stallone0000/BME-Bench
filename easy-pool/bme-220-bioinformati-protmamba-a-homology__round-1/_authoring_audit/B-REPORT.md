# Role B Blind Independent Grader & Verification Report (Round 3)

- **Task ID**: `bme-220-bioinformati-protmamba-a-homology`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only execution, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`)
- **Verdict**: **`ready_for_c`**

---

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity

1. **Strict Blind Ordering**: Only agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected before independently designing, writing, and freezing `tasks/bme-220-bioinformati-protmamba-a-homology/tests/{test.sh,verify_b.py}`. `solution/` was not read until after `tests/` was frozen and native Harbor `oracle`/`nop` baselines were completed.
2. **Day-1 Anonymity & SHA-256 Audit**:
   - All 10 public files match their `PUBLIC-HANDOFF.md` SHA-256 hashes verbatim.
   - Case-insensitive leak scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, shared-path, or mirror URL leaks (only standard Apache 2.0 license URLs inside `environment/LICENSE`).
   - `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64` and keeps the default `root` user.
3. **Real-BME-Systems Authenticity & Contract Audit**:
   - Genuine upstream bioinformatics sequence-packing & recurrent activation compression task: integrates real upstream `core.utils.tokenizer`, `SegmentBatch.apply`, `SpanBatch.split_sequences`, and `PositionBlock.forward` / `calibrate`, coupled with a 12-lane two-precision causal recurrent state archive (`U`, `V`, coupled lane-pair `Z`, moved-residue readout `Y`, staggered 12-lane pooled delayed queries `Dp`/`Dq`, checkpoint switches `K`, chain handoffs `h[t]`, and `L_inf <= 1.56` state excursion constraints).
   - `CONTRACT.md` was verified to be self-consistent and unambiguous across sequence coordinates, fixed 19-byte lane records, exact-integer rules, recurrence definitions, and all six numerical ceilings.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented in `tasks/bme-220-bioinformati-protmamba-a-homology/tests/test.sh` and `tests/verify_b.py` (42 mandatory checks across 8 distinct families, fresh Python 3 process, `trap cleanup EXIT`, 580s internal / 588s outer guard, zero network dependencies):

| Family | Cases | What Is Verified |
|---|---:|---|
| `integrity_and_contract` | 4 | Byte-for-byte SHA-256 of frozen `core/__init__.py`, `core/utils.py`, and frozen prefixes of `core/fim.py` / `core/modules.py`; clean offline import with zero stdout; caller input non-mutation; repeatability across intervening calls. |
| `integration_anti_bypass` | 7 | Live spy wrappers installed prior to import verifying `core.utils.tokenizer` row sequence, `SpanBatch` (`add_position_ids=True`), `SegmentBatch.apply` flat raw IDs / tuples / `windows` dict, `SpanBatch.split_sequences` call count, direct passthrough of perturbed `apply` and `split_sequences` returns, `core.modules.calibrate` + `PositionBlock.forward` invocation, disjoint key sensitivity, disjoint `X` shift (`[-7, 7]`) + injected exact integers (`-7, -4, -1, 0, 2, 5, 7`), and permuted `B`/`C` + modified `A ∈ (0, 1)`. |
| `boundary_and_format_domain` | 10 | Full input domain edge cases: minimal `N=2`, full 25-letter alphabet with gaps & lowercase (`LAGVSERTIDPKQNFYMHWCXBUZO`), exact/off-by-one tile boundaries (`N=31, 32, 33, 64`), 100% relocation with 5 touching spans, zero moved residues, max row length `1024` (`key=0`), and max row count `192` (`key=2^31 - 1`). Enforces exact 19-byte record encoding, zero padding slots, exact-integer unrefined rule, and `max(|U|, |V|, |Z|) <= 1.56`. |
| `regime_group1_short_handoff` | 3 | `g1_short_homologs` (158 chains, `N=10771`, dens `0.0971`), `g1_micro_motifs` (186 chains, `N=9626`, dens `0.1062`), `g1_bimodal_fragments` (96 bimodal chains, `N=11884`, dens `0.1396`). |
| `regime_group2_long_tile_align` | 3 | `g2_long_domains` (15 long chains, `N=13023`, dens `0.1351`), `g2_max_length_sweep` (16 chains up to `L=1024`, `N=15608`, dens `0.1192`), `g2_tile_phase_locked` (44 tile/16-clock phase-locked chains, `N=10816`, dens `0.0615`). |
| `regime_group3_homology_composition` | 3 | `g3_conserved_homologs` (74 mutated ancestor homologs with gaps & insertions, `N=10729`, dens `0.1106`), `g3_low_complexity_repeats` (52 tandem-repeat chains, `N=11084`, dens `0.1320`), `g3_rare_alphabet_shift` (38 rare-IUPAC abrupt-shift chains, `N=11167`, dens `0.0902`). |
| `regime_group4_asymmetric_boundary` | 3 | `g4_clustered_full_reloc` (84 chains: 83% unmasked, 17% near-100% touching relocation, `N=9258`, dens `0.1355`), `g4_five_touching_spans` (34 chains with 5 touching spans & partial final tile, `N=12043`, dens `0.1092`), `g4_minimum_scale_dense` (62 chains, `N=7786`, dens `0.1218`). |
| `suite_aggregates_and_resources` | 9 | Arithmetic means across the 12 regimes (mean moved density `0.11316 ∈ [0.10, 0.12]`) against all 6 suite ceilings; peak RSS (`max(self, child) <= 3 GiB`); thread hygiene (`<= 2` threads); total runtime `<= 580s`. |

---

## 3. Discrimination Controls Matrix (`b-controls/r3/`)

All 11 independent wrong-control runs across 5 distinct control architectures (including the archived Round-2 winning strategy and 7 tuned variants of an adversarial C++/OpenMP 1-pass coupled-pair beam + 3+3 meet-in-the-middle join baseline) **failed with `reward = 0.0`**:

| Control | Architecture / Strategy | Reward | Pass/Total | Switch (`<=0.00363`) | Preview (`<=1.29e-13`) | Full (`<=1.30e-13`) | Shared (`<=0.0492`) | Moved (`<=0.0608`) | Handoff (`<=0.0499`) | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 5/42 | N/A | N/A | N/A | N/A | N/A | N/A | 0.13 |
| `ctrl2_standalone_bypass` | Inline pack & zero-cal bypass (0/7 integration) | **0.0** | 7/42 | N/A | N/A | N/A | N/A | N/A | N/A | 1.01 |
| `ctrl3_decoupled_static` | Upstream hooks + greedy myopic per-lane rounding | **0.0** | 11/42 | 0.3374 | 0.8935 | 0.5709 | 29.36 | 13.88 | 3.004 | 3.75 |
| `ctrl4_r2_winner_alt_beam` | **Archived Round-2 winner** (`ctrl6e`, 2-pass alt pair beam `W=384`) | **0.0** | 26/42 | **0.00810** (FAIL) | **1.30e-4** (FAIL) | **1.26e-4** (FAIL) | **0.0686** (FAIL) | 0.0568 | 0.0445 | 80.93 |
| `ctrl5_strong_pair_beam_mitm` | Strong 1-pass 8-tok pair beam (`W=256`) + 3+3 MITM (`M=20`) | **0.0** | 26/42 | **0.04240** (FAIL) | **1.05e-10** (FAIL) | 6.89e-16 | 0.0267 | **0.0718** (FAIL) | **0.0723** (FAIL) | 37.59 |
| `ctrl5b_strong_pair_beam_mitm_tuned` | Dedup-proj 1-pass pair beam (`W=320`) + 3+3 MITM (`M=22`), high `w_uv` | **0.0** | 27/42 | 5.79e-5 | 2.31e-15 | 2.36e-15 | **0.0577** (FAIL) | **0.0957** (FAIL) | **0.0604** (FAIL) | 60.81 |
| `ctrl5c_mitm_bal1` | Balanced 1-pass pair beam (`W=320`, 2-thr OMP) + 3+3 MITM (`M=22`) | **0.0** | 30/42 | **0.00517** (FAIL) | 7.83e-14 | 6.83e-14 | 0.0369 | **0.0618** (FAIL) | **0.0529** (FAIL) | 68.50 |
| `ctrl5d_mitm_bal2` | Balanced 1-pass pair beam (`W=400`, 2-thr OMP) + 3+3 MITM (`M=24`) | **0.0** | 26/42 | **0.00970** (FAIL) | **1.67e-13** (FAIL) | **1.40e-13** (FAIL) | 0.0314 | 0.0573 | **0.0546** (FAIL) | 86.76 |
| `ctrl5e_mitm_bal3` | Rebalanced 1-pass pair beam (`W=384`) + 3+3 MITM (`M=24`) | **0.0** | 28/42 | **0.00409** (FAIL) | 4.64e-14 | 3.95e-14 | 0.0458 | **0.0665** (FAIL) | **0.0529** (FAIL) | 72.75 |
| `ctrl5f_mitm_bal4` | Rebalanced 1-pass pair beam (`W=384`) + 3+3 MITM (`M=24`), tighter `w_sw` | **0.0** | 26/42 | **0.00394** (FAIL) | 3.55e-14 | 2.89e-14 | 0.0477 | **0.0697** (FAIL) | **0.0537** (FAIL) | 67.89 |
| `ctrl5g_mitm_with_ramp` | 1-pass pair beam (`W=384`) + 3+3 MITM (`M=24`) + 4-step handoff ramp | **0.0** | 27/42 | **0.00479** (FAIL) | 8.25e-14 (max-fam FAIL) | 6.51e-14 | 0.0401 | **0.0650** (FAIL) | **0.0515** (FAIL) | 93.48 |

**Why strong baselines fail**: Even with a fast C++/OpenMP 8-token coupled-pair beam (`W=384`) plus deduplicated 3+3 meet-in-the-middle join (`M=24`, 191M candidate joins per query) and heuristic handoff ramps, lacking the coupled 13×13 Riccati backward value-to-go and post-query discrete continuation lookahead creates an insurmountable Pareto wall across `Switch`, `Moved`, and `Handoff` (every variant fails all 12/12 hidden regimes and at least 3 competing suite axes).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker -p tasks/bme-220-bioinformati-protmamba-a-homology -a {oracle,nop}`:

- **Harbor `oracle`**: `reward = 1.0` (`42/42` passed, `0` exceptions, verifier elapsed `34.77s`, total Harbor job `50s`, peak RSS `700,304 KiB` = `0.67 GiB <= 3.0 GiB`, `verifier.timeout_sec = 600s` = `17.2×` verify time).
- **Harbor `nop`**: `reward = 0.0` (`5/42` passed, `0` exceptions, verifier elapsed `0.12s`, total Harbor job `16s`).

### Oracle Headroom Table on Independent Blind Hidden Suite

| Axis | Oracle Suite Mean | Suite Ceiling | Suite Headroom | Oracle Max Family | Each-Family Ceiling | Max-Family Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Switch | `0.0029104` | `0.00363` | **19.82%** | `0.0032987` | `0.00433` | **23.82%** |
| Preview | `1.0344e-13` | `1.29e-13` | **19.81%** | `1.0585e-13` | `1.33e-13` | **20.41%** |
| Full | `1.0244e-13` | `1.30e-13` | **21.20%** | `1.1051e-13` | `1.34e-13` | **17.53%** |
| Shared | `0.040034` | `0.0492` | **18.63%** | `0.046518` | `0.0547` | **14.96%** |
| Moved | `0.049248` | `0.0608` | **19.00%** | `0.051466` | `0.0635` | **18.95%** |
| Handoff | `0.041166` | `0.0499` | **17.50%** | `0.045266` | `0.0526` | **13.94%** |
| Max Excursion | `1.2487` | `1.56` | **19.96%** | `1.2487` | `1.56` | **19.96%** |

All six suite ceilings sit cleanly inside the `17.5%–21.2%` fair oracle headroom sweet spot (`>= 15%`), while cleanly rejecting `nop`, `standalone-bypass`, `decoupled-static`, the archived Round-2 winner, and six tuned strong C++ pair-beam + 3+3 MITM baselines.
