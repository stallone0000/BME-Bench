# Role B Blind Independent Verification Report — `bme-220-bioinformati-protmamba-a-homology` (Round 2)

## 1. Blind Pre-Check & Authenticity Audit

All public files were audited prior to any inspection of `solution/` or private Round A artifacts:
- **Public Manifest Integrity**: All 10 public files matched the SHA-256 digests published in `PUBLIC-HANDOFF.md`.
- **Day-1 Anonymity & Provenance Scan**: Case-insensitive scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed **0** paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets CPU thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and matches `task.toml` (`cpus=2`, `memory_mb=4096`, `storage_mb=8192`, `gpus=0`, `verifier.timeout_sec=600.0`).
- **Real-BME-Systems Authenticity**: The task integrates directly with upstream homology-aware protein FIM tokenization/span relocation (`core/utils.py`, `core/fim.py` `SegmentBatch`/`SpanBatch`) and positional calibration (`core/modules.py` `PositionBlock` + selective state-space calibration). The compression challenge couples fixed preview/full readers, switching live replay across tile/chain boundaries and relocated-residue overrides, a paired second-stage recurrent accumulator `Z`, staggered dual-clock delayed cache reads with two-horizon temporal differences, a rolling 8-token shared-port refinement bandwidth constraint across pairs/tiles/chains, and a strict `1.56` excursion ceiling.
- **Contract Consistency**: All mathematical definitions (`M`, `K`, `L`, `U/V/W/R/Z/Y`, `D/a/b/E`, `h[t]/G[t]`), binary record layout, exact-integer non-refinement rule, and family/suite bounds in `environment/CONTRACT.md` are unambiguous and mutually consistent.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-220-bioinformati-protmamba-a-homology/tests/`)

Written completely blind from `CONTRACT.md` (`test.sh` + `run_verifier.py`), executing inside the Harbor 0.28.0 main container after the agent exits with `timeout -k 5 588`, `trap cleanup EXIT`, OS-level fd 1 + Python `sys.stdout` capture, and fresh isolated evaluation against 10 test families (**56 total hidden checks**):

1. **`integrity_and_env` (6 checks)**: Exact SHA-256 verification of frozen `core/__init__.py` and `core/utils.py`; exact byte-prefix verification of `core/fim.py` (4239 bytes through `def pack(rows, spans):\n`) and `core/modules.py` (1898 bytes through `def compress(ids, positions, key):\n`); clean import with zero stdout; initial CPU thread limits (`<= 2`).
2. **`coordinate_and_boundary_packing` (9 checks)**: Full-domain validation against independent `ref_pack` (1-residue min unmasked & full-moved, full 25-letter alphabet with gaps/lowercase insertions, 5 touching spans, max cleaned row length 1024 with gaps, max 192 rows, exact `N=16384`, zero-moved multi-row, full-moved multi-row), plus C-contiguous native `int64` checks and caller input non-mutation.
3. **`integration_and_anti_bypass` (7 checks)**:
   - Upstream spy on `core.utils.tokenizer`, `SegmentBatch.apply`, `SpanBatch.split_sequences`, and `batch.windows` exact dict mapping;
   - Direct return tamper-propagation probe on `SegmentBatch.apply`;
   - Upstream spy on `core.modules.calibrate` and `PositionBlock.forward` with caller non-mutation;
   - 4 live calibration perturbation probes: exact integer injection including `{-7, -3, 0, 4, 7}`, disjoint `X` shift (`±2.1` forcing disjoint `[floor(X), ceil(X)]` intervals and verifying byte changes), key change (`key` vs `key+1` verifying byte changes), and `B`/`C` component permutation + `A` shift within `(0.55, 0.994)`.
4. **`format_bandwidth_and_excursion_stress` (8 checks)**: Full encode/decode/replay/bandwidth/excursion (`<= 1.56`) verification on `N=2` (30 unused tail nibbles zeroed), exact tile `N=32`, partial tile `N=65`, 100% relocated dense `M` runs crossing tiles, zero-moved pure `K` switching, 128 short chains (rapid `K` toggles & coincidences), and extreme keys `0` and `2^31 - 1`.
5. **`repeatability_and_statelessness` (1 check)**: Bit-for-bit identical `ids`, `positions`, and archive bytes after intervening calls on unrelated families and keys.
6. **`scored_group_1_chain_scale` (3 families)**: `r01_long_chains_low_toggles` (`N=12475`, `d=0.1132`), `r02_short_chains_rapid_toggles` (`N=11763`, `d=0.0923`, 180 chains), `r03_bimodal_chains_mixed` (`N=12111`, `d=0.1201`).
7. **`scored_group_2_span_topology` (3 families)**: `r04_dense_micro_spans` (`N=10562`, `d=0.0772`, 4–5 touching spans/row), `r05_long_contiguous_blocks` (`N=13666`, `d=0.1407`), `r06_skewed_row_coverage` (`N=9809`, `d=0.1165`, 0% vs 100% relocated rows).
8. **`scored_group_3_boundary_alignment` (3 families)**: `r07_tile_coincident_chains` (`N=10240`, `d=0.0913`, 320 exact tile-chain coincidences), `r08_clock_aligned_partial_tile` (`N=15361`, `d=0.1379`, 1-token partial last tile), `r09_heavy_msa_gaps_rare_aa` (`N=8507`, `d=0.0888`, 45% gaps & rare `XBUZO`).
9. **`scored_group_4_scale_and_composition` (3 families)**: `r10_low_complexity_repeats` (`N=11385`, `d=0.1260`), `r11_near_min_n_compact` (`N=7398`, `d=0.0704`), `r12_max_n_16384_capacity` (`N=16384`, `d=0.1356`).
   - Suite density mean: `0.10916` (strictly inside `[0.10, 0.12]`; every family inside `[0.06, 0.15]`, every `N` inside `[7000, 16384]`).
10. **`suite_aggregates_and_resources` (13 checks)**: 4 group-max checks, 6 suite arithmetic mean checks (unrounded), final thread limit (`<= 2`), runtime budget (`<= 580s`), and `max(RUSAGE_SELF, RUSAGE_CHILDREN)` peak RSS (`<= 3145728 KiB`).

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` with zero exceptions:

| Agent | Reward | Passed / Total | Exceptions | Verifier Elapsed | Timeout Margin (`600s`) | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | **56 / 56** | **0** | **79.28 s** | **7.57x** | **862,976 KiB (843 MiB)** |
| **`nop`** | **0.0** | **9 / 52** | **0** | **0.86 s** | — | **503,840 KiB (492 MiB)** |

### Oracle Continuous Metric Headroom (12 Independent Hidden Regimes)

| Metric | Oracle Suite Mean | Suite Ceiling | Suite Headroom | Oracle Max Family | Family Ceiling | Max-Family Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Switch** | `0.00178893` | `0.00216` | **+17.18%** | `0.00219395` (`r10`) | `0.00239` | **+8.20%** |
| **Preview** | `1.01682e-07` | `1.26e-07` | **+19.30%** | `1.03181e-07` (`r07`) | `1.29e-07` | **+20.02%** |
| **Full** | `1.00898e-07` | `1.26e-07` | **+19.92%** | `1.02962e-07` (`r03`) | `1.29e-07` | **+20.18%** |
| **Shared** | `0.0481605` | `0.0607` | **+20.66%** | `0.0519148` (`r02`) | `0.0686` | **+24.32%** |
| **Moved** | `0.0519140` | `0.0658` | **+21.10%** | `0.0550255` (`r02`) | `0.0722` | **+23.79%** |
| **Handoff** | `0.0367797` | `0.0460` | **+20.04%** | `0.0388110` (`r10`) | `0.0479` | **+18.98%** |

All 6 suite means sit squarely in the **17.18%–21.10%** headroom sweet spot (`>= 15%`), and every per-family excursion stayed well below `1.56` (max observed `1.348` on `r03`).

## 4. Independent Wrong-Control Discrimination Matrix (8 Controls)

All wrong-control scripts are stored privately under `authoring/bme-220-bioinformati-protmamba-a-homology/b-controls/` (none inside `tasks/`). Every control was verified inside isolated `--rm --cpus=2` containers against `/tests/test.sh`:

| # | Control | Description | Reward | Pass / Total | Primary Failure Modes |
|---|---|---|---:|---:|---|
| 1 | `nop` (Harbor) | Untouched starter workspace | **0.0** | 9 / 52 | `NotImplementedError` across packing, integration, stress, and all 12 scored families |
| 2 | `ctrl2_standalone_bypass` | Reimplements packing & calibration bypassing `tokenizer`/`SpanBatch`/`calibrate` | **0.0** | 20 / 52 | `0/7` `integration_and_anti_bypass` (caught by tokenizer/apply/tamper/calibrate probes) + excursion > 1.56 |
| 3 | `ctrl3_naive_nearest_round` | Faithful upstream hooks, nearest-integer rounding, zero refinements | **0.0** | 22 / 52 | Excursion violations (`|Z|` up to `61.1 > 1.56`) on integration, stress, and all 12 scored families |
| 4 | `ctrl4_decoupled_per_lane` | Per-lane error shaping with valid bandwidth, ignores `Z` pair coupling & clocks | **0.0** | 22 / 52 | Uncoupled `Z` accumulation violates excursion `<= 1.56` (`|Z| ~ 2.0–5.1`) across 12 scored families & probes |
| 5 | `ctrl5_strong_competent_baseline` | Myopic joint pair `(2p,2p+1)` search + 12-lane coordinate-descent clock nulling | **0.0** | 25 / 52 | Excursion violations (`|Z| ~ 1.6–2.9`) without multi-step lookahead across all 12 scored families |
| 6 | `ctrl6_strong_receding_beam` | Compiled C 6-step receding-horizon pair beam search + 12-lane 2-pair clock nulling | **0.0** | 34 / 52 | Passes all integrity/coord/integration/stress (`31/31`), fails **12/12** scored families across 5+ competing axes (`switch ~0.0135`, `preview ~5.8e-4`, `full ~3.4e-4`, `moved ~0.107`, `handoff ~0.072`) |
| 7 | `archived_r1_winner` | Archived Round 1 winning `gpt-6.2-sol medium` strategy | **0.0** | 23 / 52 | Violates rolling 8-token shared-port pair refinement bandwidth (`window_sum=3..4 > 2`) across integration, stress, and all 12 scored families |
| 8 | `archived_strong_competent_baseline` | Role A archived near-oracle strong baseline | **0.0** | 45 / 56 | Passes integration/stress/excursion (`31/31`), fails **6/12** scored families across **all 4 regime groups** and suite mean on `switch` (`0.002386 > 0.00216`, `-10.46%`; max `0.002807 > 0.00239`, `-17.46%`) |

## 5. Verdict

- **Status**: `ready_for_c`
- All independent blind checks, Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baselines, headroom checks (`17.18%–21.10%` across all 6 suite means), runtime (`79.28s` vs `600s`, `7.57x` margin), memory (`843 MiB` vs `3 GiB`), Round 1 winner regression (`0.0`), and strong-competent-baseline discrimination (`0.0` across all 4 regime groups) passed cleanly. Temporary verification image `bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify` has been removed.
