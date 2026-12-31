# Role B Blind Independent Grader & Verification Report (Round 2)

- **Task ID**: `bme-246-icml-scalable-single-cell-gene-exp`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only evaluation per `task.toml`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Final Verdict**: `ready_for_c`
- **Blind Independence**: All hidden verification code (`tests/generator.py`, `tests/run_verifier.py`, `tests/test.sh`) was designed and built strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) before inspecting `solution/` or any private authoring artifacts.

---

## 1. Section 0 Pre-Check & Authenticity Audit

| Check | Result | Evidence |
|---|---|---|
| Public file SHA-256 integrity vs `PUBLIC-HANDOFF.md` | PASS | All 10 files (`CONTRACT.md`, `Dockerfile`, `LICENSE.md`, `counts.py`, `layers.py`, `nnets.py`, `panel.py`, `smoke.py`, `instruction.md`, `task.toml`) match byte-for-byte. |
| Day-1 anonymity & zero provenance leaks | PASS | Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, hostnames, usernames, or internal paths in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. Original MIT license notice preserved intact in `environment/LICENSE.md`. |
| Authorized base image & root user | PASS | `environment/Dockerfile` uses `FROM bmebench-base-compbio-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`. |
| Real-BME-Systems authenticity | PASS | Directly builds on authentic upstream single-cell PyTorch decoder modules (`Decoder`, `CrossAttentionBlock`, `CrossAttention`, `MLP`, `NegativeBinomialTransformerLayer`, `log_nb_positive`) to solve a deeply coupled inverse measurement problem (NB single-cell expression + extracellular ambient RNA + 3-lot cartridge effects + two-buffer spectral contrasts + cartridge wiring index inversion + 2-cycle/2-lane packet routing + 3 physical tissue tracks). |
| Contract clarity & consistency | PASS | `CONTRACT.md` specifies exact equations, shapes, invariants, scoring populations, tie-handling, and ceilings without ambiguity or hidden traps. |

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-246-icml-scalable-single-cell-gene-exp/tests/`)

The verifier consists of three clean files (no separate `tests/Dockerfile`, Harbor 0.28.0 main-container execution):
- `tests/test.sh` (`chmod +x`): sets `OPENBLAS/OMP/MKL/TORCH/NUMEXPR_NUM_THREADS=2`, creates `/logs/verifier`, manages temp cleanup via `trap cleanup EXIT`, catches crashes cleanly, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written.
- `tests/generator.py`: self-contained NumPy/PyTorch forward generative simulator implementing every capture, lot, buffer, wiring, packet routing, tag Poisson, and track equation in `CONTRACT.md` across 10 varied `(B, L)` layouts (`N in [768, 960]`) and 4 distinct physical regimes (192 fields each = 768 scored fields).
- `tests/run_verifier.py`: executes **8 distinct hidden verification families (61 total checks)**:

| Family | Cases | What It Verifies |
|---|---:|---|
| `F1_integrity_and_hooks` | 10 | Exact SHA-256 of 6 immutable workspace files; exact 1825-byte prefix & `def reconstruct(self, head, latent, genes, assay):` preservation in `nnets.py`; PyTorch forward pre-hooks on `Decoder`, `CrossAttentionBlock`, and `NegativeBinomialTransformerLayer` confirming coverage of all 15 latent exemplars and all 96 gene queries; input/parameter/buffer immutability & `eval()` preservation; direct call vs `panel.run` agreement `<= 1e-6`; anti-bypass module-swap sensitivity (`max_w_diff >= 0.05`). |
| `F2_invariants_and_exchangeability` | 4 | Repeat stateless determinism across an intervening independent field (`<= 1e-6` per tensor); joint gene-column permutation invariance over `(genes, counts, band, ambient, spike)` (`<= 1e-6`); lineage block exchangeability on `[1,0,2,3,4]` and `[2,4,0,3,1]` (`err_w <= 1e-3`, `err_f <= 1e-3`, unpermuted `raw_chg >= 0.15`). |
| `F3_boundary_and_stability_probes` | 10 | Minimum length `L=2` (`N=12` and `N=32`), 1 missing column, 64 missing columns, partial & all-zero spikes, 50% zero ambient entries, all-zero measured cells (including an all-zero 4-cell packet), all-zero tags + single depth + cellular-identical ambient, and max scale `N=12288, L=128` (`B=96, C=48`) with peak RSS `<= 2048 MiB`. |
| `F4_regime_sparse_index` | 7 | 192 fields (`N in [768, 960]`), very sparse index tag coverage (`lambda ~ U(0.14, 0.38)`), all 6 `CONTRACT.md` ceilings + hook validity. |
| `F5_regime_clock_bursts` | 7 | 192 fields (`N in [768, 960]`), time-varying bursty mask bit flip episodes (`burst_prob=0.28`, `p_flip ~ U(0.35, 0.48)`), elevated buffer switching (`p_u ~ U(0.09, 0.24)`), all 6 ceilings + hook validity. |
| `F6_regime_spectral_shift` | 7 | 192 fields (`N in [768, 960]`), strong multiplicative gene distortions (`e_sd=0.54`, `m_sd=0.62`, `g_sd=0.55`), low spike exposure (`5..12`), cellular-like ambient (`0.66..0.88` mix), all 6 ceilings + hook validity. |
| `F7_regime_fragmented_tissue` | 7 | 192 fields (`N in [768, 960]`), reduced lineage/response track persistence (`0.835..0.880`) plus injected 1–2 cell short islands (`island_prob=0.02`), all 6 ceilings + hook validity. |
| `F8_pooled_and_resources` | 9 | Pooled averages across all 4 regimes checked against all 6 `CONTRACT.md` Pooled ceilings + peak RSS `<= 2048 MiB` + CUDA uninitialized + CPU thread limit (`torch_threads <= 2`, `os_threads <= 8`). |

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Both native Harbor baselines completed with **0 Harbor exceptions**:
- **`harbor run ... -a oracle`**: `reward.txt == 1.0`, **61/61 pass**, **0 fail**, verifier runtime **`55.18 s`** (total Harbor job `1m 10s`), peak RSS **`736.98 MiB`** (`<= 2048 MiB`), `torch_threads=2`, `os_threads=4`, `cuda_initialized=False`.
  - Timeout headroom: `verifier.timeout_sec = 720.0 s` is **`13.0×`** the oracle verify time (`>= 4×` required).
- **`harbor run ... -a nop`**: `reward.txt == 0.0`, **7/15 pass**, **8 fail**, verifier runtime **`0.02 s`** (total Harbor job `15s`), peak RSS **`512.78 MiB`**.

### Oracle Quantitative Metrics & Headroom Table

Every single one of the 30 continuous SLAs (24 per-regime + 6 pooled) passes with **`>= 15.2%` fair oracle headroom** (binding axes in the `15.2%–22.4%` sweet spot):

| Regime | Lineage (ceil / hr) | Active (ceil / hr) | Resting (ceil / hr) | Ambient (ceil / hr) | Discordant (ceil / hr) | Boundary (ceil / hr) |
|---|---:|---:|---:|---:|---:|---:|
| **Sparse index** | `0.0194` (`0.02406`, **+19.4%**) | `0.0175` (`0.02614`, **+33.0%**) | `0.0257` (`0.03072`, **+16.2%**) | `0.0891` (`0.11490`, **+22.4%**) | `33.04` (`42.33`, **+21.9%**) | `85.88` (`101.32`, **+15.2%**) |
| **Clock bursts** | `0.0226` (`0.02918`, **+22.4%**) | `0.0220` (`0.03232`, **+32.0%**) | `0.0290` (`0.03902`, **+25.6%**) | `0.0923` (`0.12002`, **+23.1%**) | `40.12` (`53.53`, **+25.1%**) | `95.94` (`125.03`, **+23.3%**) |
| **Spectral shift** | `0.0176` (`0.02395`, **+26.5%**) | `0.0185` (`0.02782`, **+33.7%**) | `0.0253` (`0.03107`, **+18.6%**) | `0.0908` (`0.11795`, **+23.0%**) | `32.42` (`44.22`, **+26.7%**) | `86.15` (`105.47`, **+18.3%**) |
| **Fragmented tissue** | `0.0350` (`0.04364`, **+19.8%**) | `0.0285` (`0.04405`, **+35.4%**) | `0.0396` (`0.04984`, **+20.6%**) | `0.0855` (`0.11314`, **+24.4%**) | `54.83` (`74.12`, **+26.0%**) | `96.49` (`115.73`, **+16.6%**) |
| **Pooled** | `0.0237` (`0.02972`, **+20.4%**) | `0.0216` (`0.03213`, **+32.8%**) | `0.0299` (`0.03756`, **+20.4%**) | `0.0894` (`0.11518`, **+22.4%**) | `40.10` (`52.79`, **+24.0%**) | `91.11` (`110.38`, **+17.4%**) |

---

## 4. Mandatory Discrimination Control Matrix (`6/6` Wrong Controls Failed `0.0`)

All control scripts and logs are kept privately under `authoring/bme-246-icml-scalable-single-cell-gene-exp/b-controls/r2/` (none inside `tasks/`).

| Control | Description | Reward | Checks (Pass/Total) | Runtime | Peak RSS | Key Failure Modes |
|---|---|---:|---:|---:|---:|---|
| **Control 1: `nop`** (Harbor) | Untouched starter workspace (`NotImplementedError`) | **`0.0`** | `7 / 15` (8 fail) | `0.02 s` | `512.8 MiB` | Fails F1 direct execution & all scored regimes |
| **Control 2: `standalone_bypass`** | Returns valid `[N,15]`/`[N]` float64 outputs without calling supplied `Decoder`/`CrossAttentionBlock`/`head` | **`0.0`** | `11 / 61` (50 fail) | `1.22 s` | `582.8 MiB` | Fails F1 hooks & anti-bypass sensitivity, F2 lineage exchangeability, F3 hooks, and all 30 scoring ceilings |
| **Control 3: `decoupled_naive`** | Uses real `panel.profiles`, NB likelihood, raw `spike/exposure`, greedy tag decoding (`v=0`), no buffer/lot/track coupling | **`0.0`** | `31 / 61` (30 fail) | `125.02 s` | `1044.1 MiB` | Passes all 31 F1/F2/F3/resource checks; fails **all 30/30** regime & pooled ceilings (`Pooled lin=0.4995`, `amb=0.2627`, `dis=953.6`, `bou=809.1`) |
| **Control 4: `strong_competent_baseline`** | Independent Role B classical/EM solver with NB likelihood, EB spike+total efficiency, 3-track HMMs (`paths[0..2]`) with EM persistence, cartridge wiring `w[c]`, and per-packet expression+tag routing (omits joint `(u,s)` temporal HMM & 3-lot clustering) | **`0.0`** | `30 / 61` (31 fail) | `364.96 s` | `658.8 MiB` | Fails **all 30/30** regime & pooled ceilings (`Pooled lin=0.4667`, `amb=0.2102`, `dis=924.9`, `bou=785.6`) + 1 float32 permutation tol |
| **Control 5: `r1_winner`** (Archived Round 1 winner) | Archived Round 1 winning strategy (`a-controls/r1_winner/{nnets,reconstruction}.py`) | **`0.0`** | `31 / 61` (30 fail) | `428.74 s` | `922.0 MiB` | Passes all 31 F1/F2/F3/resource checks; fails **all 30/30** regime & pooled ceilings (`Pooled lin=0.3666`, `amb=0.2066`, `dis=619.9`, `bou=629.3`) |
| **Control 6: `staged_strong_baseline`** (Near-oracle staged ablation) | Full 3-lot clustering + buffer `u`/`g` HMM + wiring posterior + temporal mask HMM + 3-track HMMs, decoupling only spatial priors from packet registration | **`0.0`** | `45 / 61` (16 fail) | `118.32 s` | `737.5 MiB` | Passes all 31 structural/probe checks & `spectral_shift`; fails **4 hidden families** (16 ceilings): `sparse_index` 5/6 (`lin=0.0332`, `dis=57.76`, `bou=141.3`), `clock_bursts` 5/6 (`lin=0.0355`, `dis=62.99`, `bou=142.4`), `fragmented_tissue` 2/6 (`lin=0.0445`, `bou=123.0`), `pooled` 4/6 (`lin=0.0335`, `res=0.0398`, `dis=57.84`, `bou=127.2`) |

---

## 5. Hygiene & Cleanliness Verification

- Temporary verification Docker image `bmebench-b-bme-246-icml-scalable-single-cell-gene-exp:verify` removed cleanly (`docker rmi -f`).
- Zero orphaned containers remaining.
- `tasks/bme-246-icml-scalable-single-cell-gene-exp/tests/` contains strictly `generator.py`, `run_verifier.py`, and `test.sh` (`chmod +x`), with zero provenance leaks and zero private controls.
