# Role B Blind Independent Verification Report — `bme-276-ieeetmi-enhancing-brain-source-rec` (Round 1)

## 1. Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Independence**: Designed and wrote the complete hidden verifier (`tests/test.sh`, `tests/b_grader.py`, `tests/b_worker.py`) exclusively from agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/EEG_forward_model.py`, `environment/unet.py`, `environment/smoke.py`, `PUBLIC-HANDOFF.md`) and the head geometry fixtures (`tests/head0.npz`, `tests/head1.npz`) before reading `solution/` or any Round 0/1 authoring archives.
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified all 7 public files match `PUBLIC-HANDOFF.md` SHA-256 digests, contain zero paper titles/authors/venues/DOIs/arXiv/GitHub URLs, zero local usernames/hostnames/internal paths/mirror URLs, and that `tests/head0.npz` and `tests/head1.npz` have fixed `1980-01-01` archive timestamps with zero extra fields while `tests/NOTICE` stays strictly outside `/workspace/`.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user (required by Harbor Codex), requests `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed authentic volumetric EEG source imaging (ESI) extending the real upstream volumetric forward/inverse engine (`EEG_forward_model.py` iterative block-weighted inverse `inverse_filter` + 3D lattice gather/scatter + `unet.py` `SpatialBlock`) across two real rotated 14 mm volumetric head models (`N = 599` and `N = 531`, `M = 50..61` electrodes, dual skull-conductivity lead fields) under switched-acquisition reconnection non-stationarity, pre-amp reference disturbance, post-amp cable pickup, sparse transient contact faults, and unknown conductivity mixing.
- **Contract Consistency**: All interface constraints, physical units, acquisition noise equations, metric formulas, hard norm bounds (`0.05 <= ||Y||_F <= 4.0 nA·m`), and acceptance ceilings in `CONTRACT.md` are unambiguous and mathematically self-consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-276-ieeetmi-enhancing-brain-source-rec/tests/`)
- **Files**: `test.sh` (executable Harbor entrypoint with `trap cleanup EXIT`, 560 s outer grader timeout, fallback JSON/reward guarantee), `b_grader.py` (static prefix/AST checker, independent dynamic session generator with fixed `MASTER_SEED = 2026041701`, subprocess manager, exact float64 metric & resource evaluator), `b_worker.py` (isolated execution subprocess running from a clean staging directory containing only `EEG_forward_model.py` and `unet.py`, targeted audit guard protecting `/tests` and `/logs` without interfering with `/proc`/`/sys`/OpenBLAS/PyTorch, strict zero-stdout enforcement, two-stage anti-bypass runtime tracing, and peak RSS / thread-limit reporting). Preserved `head0.npz`, `head1.npz`, and `NOTICE` untouched.
- **7 Distinct Hidden Verification Families (34 total mandatory checks)**:
  1. **`F1_static_and_anti_bypass` (4 cases)**: Byte-for-byte prefix integrity through `# EDIT BELOW\n` against canonical SHA-256 digests; AST verification of non-trivial edits in both `EEGforward.condition` and `SpatialBlock.forward` with no forbidden overrides; zero worker stdout; full runtime two-stage & pipeline enforcement across all 9 calls (single execution each of `pseudo_inv_specific`, `condition`, `SpatialBlock.forward`, and `volume_to_vector`; exact object propagation `features is cond_result`; rejection of unchanged `volume`/`noise` pass-throughs including cloned/dict/tuple wrappers and spatial pass-throughs; no runtime monkey-patching or array mutation).
  2. **`F2_regime_reference` (5 cases)**: `ref_head0` (`M=61, t_split=256, λ=0.18`) & `ref_head1` (`M=61, t_split=384, λ=0.82`) with high reference noise (`R=1.30, G=0.42, C=0.65, p_fault=0.35, nf∈[0.12,0.28], w∈[10.5,26.0] mm`).
  3. **`F3_regime_pickup` (5 cases)**: `pick_head0` (`M=60, t_split=288, λ=0.34`) & `pick_head1` (`M=60, t_split=352, λ=0.76`) with high cable pickup (`C=1.30, G=0.45, R=0.70, p_fault=0.45, nf∈[0.15,0.30], w∈[12.0,28.0] mm`).
  4. **`F4_regime_contact` (5 cases)**: `cont_head0` (`M=59, t_split=320, λ=0.12`) & `cont_head1` (`M=59, t_split=256, λ=0.88`) with high transient fault rate & gain spread (`p_fault=0.80, G=0.50, R=0.75, C=0.80, nf∈[0.15,0.29], w∈[10.0,27.0] mm`).
  5. **`F5_regime_sparse` (5 cases)**: `spar_head0` (`M=50, t_split=352, λ=0.42`) & `spar_head1` (`M=53, t_split=288, λ=0.68`) with reduced montage & high independent noise (`G=0.35, R=0.60, C=0.70, p_fault=0.40, nf∈[0.18,0.39], w∈[12.0,30.0] mm`).
  6. **`F6_pooled_and_physical_bounds` (6 cases)**: Hard finiteness & Frobenius norm bounds (`0.05 <= ||Y||_F <= 4.0`) on all 5,120 events + all 5 pooled ceilings averaged equally across the 8 sessions.
  7. **`F7_determinism_and_resources` (4 cases)**: Session-0 repeat after sessions 1..7 (`max_abs_diff <= 1e-7`); `torch.get_num_threads() <= 2`; worker wall time `<= 510.0 s`; combined grader + worker peak RSS `<= 3072.00 MiB`.

---

## 3. Discrimination Control Matrix (7 Independent Wrong Controls — All Failed `0.0`)
All control scripts are stored privately under `authoring/bme-276-ieeetmi-enhancing-brain-source-rec/b-controls/r1/` (never inside `tasks/`). Every control was executed freshly inside `bmebench-b-bme-276-ieeetmi-enhancing-brain-source-rec:verify` (`--cpus=2`, 2-thread caps) against `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Current (≤0.344) | Pooled Dir (≤0.0586) | Pooled Trans (≤3.095) | Pooled Peak (≤0.3315) | Pooled Field (≤0.0857) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` | Untouched starter workspace | **0.0** | 1 / 34 | 7 (`F1`–`F7`) | — | — | — | — | — |
| `c2_standalone_bypass` | Disguised dict pass-through of cloned `volume`/`noise` + standalone rescaling | **0.0** | 3 / 34 | 7 (`F1`–`F7`) | — | — | — | — | — |
| `c3_decoupled_static` | Sensor recovery + single-segment CAR + clipped static Tikhonov MNE | **0.0** | 9 / 34 | 5 (`F2`–`F6`) | 2.0425 | 0.7886 | 26.1620 | 0.8218 | 0.5802 |
| `c4_strong_competent` | Segmented 2-step (split detection + trimmed gain + MAD fault mask + top-2 SVD interference projection + full Bayesian MMSE at λ=0.5) | **0.0** | 9 / 34 | 5 (`F2`–`F6`) | 0.8074 | 0.1979 | 8.4539 | 0.8416 | 0.2811 |
| `c4b_strong_em_fixed_lambda` | Full segmented alternating EM (`g`, `k`, faults, split) + Bayesian MMSE with fixed midpoint λ=0.5 | **0.0** | 9 / 34 | 5 (`F2`–`F6`) | 0.6157 | 0.1711 | 6.3116 | 0.6912 | 0.2284 |
| `c5_strong_em_no_pickup` | Full segmented alternating EM (`g`, `λ`, faults, split) + Bayesian MMSE removing reference only (no cable pickup `k`) | **0.0** | 9 / 34 | 5 (`F2`–`F6`) | 1.0389 | 0.2606 | 10.9980 | 1.2650 | 0.3579 |
| `c6_r0_winner` | Archived Round 0 `gpt-6.2-sol medium` winning submission (static single-segment model) | **0.0** | 9 / 34 | 5 (`F2`–`F6`) | 1.2201 | 0.5903 | 17.9292 | 0.4388 | 0.7514 |

All 7 wrong controls — including 3 strong competent baselines (`c4`, `c4b`, `c5`) and the archived Round 0 winning solver (`c6_r0_winner`) — fail cleanly with `reward = 0.0` across all 5 quantitative families (`F2`–`F6`) and all 25 metric ceilings, while passing `F1` and `F7` cleanly on the genuine scientific implementations (`c3`–`c6`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
Executed via `harbor run -e docker` with zero proxy env vars:
- **`oracle`**: `reward = 1.0` (`34 / 34` pass, `0` Harbor exceptions), verifier wall time `83.53 s` (worker wall `80.225 s` vs `510.0 s` worker limit and `600.0 s` `verifier.timeout_sec` = **7.18×** headroom >= 4×), combined peak RSS `1729.16 MiB` (`grader 199.01 + worker 1530.15 <= 3072.00 MiB`), repeat determinism `max_abs_diff = 0.000e+00 <= 1e-7`, `max_torch_threads = 2 <= 2`.
- **`nop`**: `reward = 0.0` (`1 / 34` pass, `0` Harbor exceptions), verifier wall time `1.52 s`.

### Oracle vs Ceiling & Headroom Table (All 25 Continuous SLAs >= 15%)

| Scope | Current (Oracle / Ceil / Headroom) | Direction (Oracle / Ceil / Headroom) | Transport mm (Oracle / Ceil / Headroom) | Peak (Oracle / Ceil / Headroom) | Field (Oracle / Ceil / Headroom) |
|---|---:|---:|---:|---:|---:|
| **Reference** | `0.2337 / 0.3146` (**+25.73%**) | `0.0380 / 0.0489` (**+22.22%**) | `1.9144 / 2.668` (**+28.25%**) | `0.2601 / 0.3318` (**+21.60%**) | `0.0537 / 0.07089` (**+24.29%**) |
| **Pickup** | `0.2485 / 0.3202` (**+22.40%**) | `0.0425 / 0.05726` (**+25.74%**) | `2.1886 / 2.923` (**+25.13%**) | `0.2482 / 0.3162` (**+21.52%**) | `0.0620 / 0.08467` (**+26.80%**) |
| **Contact** | `0.2720 / 0.3380` (**+19.54%**) | `0.0444 / 0.05616` (**+20.93%**) | `2.2728 / 2.770` (**+17.95%**) | `0.2826 / 0.3416` (**+17.27%**) | `0.0642 / 0.08177` (**+21.55%**) |
| **Sparse** | `0.3341 / 0.4437` (**+24.70%**) | `0.0627 / 0.07726` (**+18.87%**) | `3.3722 / 4.375` (**+22.92%**) | `0.2759 / 0.3753` (**+26.48%**) | `0.0921 / 0.1155` (**+20.30%**) |
| **Pooled** | `0.2720 / 0.3440` (**+20.92%**) | `0.0469 / 0.0586` (**+19.95%**) | `2.4370 / 3.095` (**+21.26%**) | `0.2667 / 0.3315` (**+19.55%**) | `0.0680 / 0.0857` (**+20.70%**) |

- **Minimum oracle headroom across all 25 continuous SLAs**: **+17.27%** (`Contact Peak`), with all 5 pooled axes tightly centered in **+19.55% to +21.26%**.
- **Docker cleanup**: Removed temporary image `bmebench-b-bme-276-ieeetmi-enhancing-brain-source-rec:verify`; zero orphaned containers remain.

## Verdict
**`ready_for_c`** — Independent blind verifier validated with Harbor `oracle = 1.0`, `nop = 0.0`, `7/7` wrong controls (including strong baselines and archived Round 0 winner) failing `0.0`, and balanced `>= 17.27%` oracle headroom across every continuous SLA.
