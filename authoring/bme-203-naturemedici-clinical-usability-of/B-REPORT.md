# Role B Independent Blind Verification Report — `bme-203-naturemedici-clinical-usability-of` (Round 1)

## 0. Blind Pre-Check & Real-BME-Systems Audit

Before inspecting `solution/` or any Round 0/Role A internal files, all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) were audited:

- **Public SHA-256 Integrity**: All 8 public files match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Provenance**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or the newly authored `tests/**`.
- **Docker Base & User**: `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64` and retains the default root user with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: The task genuinely extends the real upstream `MultiModal_Mixed_Attention_MIL` PyTorch multimodal attention + VAE-style encoder/decoder oncology architecture (`/workspace/att_mil.py` + `MIL/model/torch_utils.py`). It requires live execution of all 4 modality encoders, 4 mean projections, 4 decoders, masked attention, and head to audit 4 clinical/statistical blocks across preview & final historical cuts, followed by irrevocable sequential matched-pair arm allocation conserving all 27 two-cut joint test-availability histories under dual-channel cumulative carry and regime-wise minimax safety constraints.
- **Contract Consistency**: `CONTRACT.md` is mathematically unambiguous, self-consistent (every joint history having an even count guarantees an Eulerian circulation satisfying $B^T s = 0$ on the 27-vertex history multigraph), and free of hidden traps.

## 1. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The complete hidden verifier was designed and frozen in:
- `tasks/bme-203-naturemedici-clinical-usability-of/tests/test.sh` (`chmod +x`, Harbor 0.28.0 main-container runner with `trap cleanup EXIT`, 2-thread env caps, 560s Python timeout, clean fallback JSON/reward on crash or timeout).
- `tasks/bme-203-naturemedici-clinical-usability-of/tests/verify.py` (fully self-contained, offline, deterministic RNG seeds, zero on-disk fixture leaks, 46 mandatory cases across 10 distinct families).

### Hidden Verification Families (46 Mandatory Checks)

| Family | Cases | Description |
| --- | ---: | --- |
| `integrity` | 3 | Exact SHA-256 verification of `att_mil.py` prefix up to and including `    # PANEL EXTENSION` (9,508 bytes), exact SHA-256 of `MIL/model/torch_utils.py`, and clean import of `MultiModal_Mixed_Attention_MIL`. |
| `correctness_probes` | 6 | `P = 16` adversarial probes: (1) exact landmark/band boundaries (`T = 6, 12, 24`, tied deaths, tied censoring at death times, empty `(24, ∞)` band, high-magnitude log-hazard stability); (2) recorded zero vectors with `mask = True` and modality-0-only patients; (3) isolated weight perturbations across `encoders`, `fc_mus`, `decoders`, `attention`, and `head` proving live weight usage; (4) identical preview/final cuts with zero carry (`E` floored at `1e-16`); (5) fresh-copy determinism with intervening dummy release and reordered/reversed pairs; (6) adversarial zero-self-loop history graph (pure 3-, 4-, and 5-cycles). Every `audit` call also checks all 14 forward hooks (`encoders[0..3]`, `fc_mus[0..3]`, `decoders[0..3]`, `attention`, `head`), exact `1e-8 + 1e-8*|ref|` tolerance, and bit-for-bit immutability of model state & input tensors. |
| `regime_R1` | 5 | Multi-center baseline heterogeneity & moderate longitudinal turnaround (12 studies × 4 releases × 256 pairs; validity + 4 safety blocks `<= [0.080, 0.081, 0.081, 0.081]`). |
| `regime_R2` | 5 | Severe turnaround lag & pathology/genomics maturation burst (strong preview→final shift; validity + 4 safety blocks `<= [0.080, 0.081, 0.081, 0.081]`). |
| `regime_R3` | 5 | Early administrative censoring & quantized tied survival risk-set shifts across bands (validity + 4 safety blocks `<= [0.080, 0.081, 0.081, 0.081]`). |
| `regime_R4` | 5 | Adversarial cross-history entanglement across all 27 histories & heavy-tailed metastatic outliers with strong release drift (validity + 4 safety blocks `<= [0.082, 0.082, 0.083, 0.082]`). |
| `regime_R5` | 5 | Center-dependent CT/slide acquisition shift & molecular/clinical discordance (validity + 4 safety blocks `<= [0.080, 0.081, 0.081, 0.081]`). |
| `regime_R6` | 5 | High-availability structured multi-center cohort with shared latent biology and tightest safety limits (validity + 4 safety blocks `<= [0.075, 0.076, 0.077, 0.076]`). |
| `pooled_sla` | 4 | Arithmetic mean of $Q_j$ over all 288 graded releases `<= [0.0685, 0.0705, 0.0740, 0.0760]`. |
| `resource_budget` | 3 | `torch.get_num_threads() <= 2`, peak RSS `< 3.0 GiB`, wall time `<= 560.0s`. |

## 2. Wrong-Control Discrimination Matrix (7 Independent Controls)

All wrong controls were stored privately in `authoring/bme-203-naturemedici-clinical-usability-of/b-controls/r1/` and evaluated against the frozen verifier inside Docker (`--cpus=2`, 2-thread caps):

| Control | Description | Reward | Pass / Fail | Pooled `[B0, B1, B2, B3]` | Binding Failure Mode |
| --- | --- | ---: | ---: | --- | --- |
| `ctrl1_nop` (Harbor `nop`) | Untouched starter workspace | **0.0** | 6 / 40 | N/A | Fails all 6 probes (hooks & audit zeros) and all 72 studies. |
| `ctrl2_standalone_bypass` | Recomputes linear/BN/ReLU/attention/head/decoder manually via `F.*` bypassing submodules + Eulerian conservation | **0.0** | 6 / 40 | N/A | Caught by all 14 module execution hooks on every probe and study. |
| `ctrl3_decoupled_myopic` | Exact `audit()` + exact 27-history conservation, optimizes Channel 0 (`final`) only via self-loops, ignoring Channel 1 & carry | **0.0** | 18 / 28 | `[2.4405, 2.2106, 2.0216, 2.6937]` | Fails all 6 regime safety families and all 4 pooled SLAs (~30×–45× over limit). |
| `ctrl4_round0_8pattern` | Archived Round 0 winning strategy (conserves only 8 single-cut `final_mask` patterns, ignoring preview cut & carry) | **0.0** | 9 / 37 | N/A | Fails 27-history conservation immediately in 3/6 probes and all 72 studies across R1–R6. |
| `ctrl5_strong_competent` | Compiled C++ (`-O3`) solver: exact `audit()`, exact 27-history Eulerian init (8 restarts), exact dual-channel + carry + `E` projection/flooring, 1-cycles, all 2-cycles, Bellman-Ford 3–5 cycles, exponential minimax reweighting | **0.0** | 18 / 28 | `[0.10220, 0.10805, 0.11208, 0.10683]` | Fails all 6 regime safety families (`0.109–0.136` vs `0.075–0.083`) and all 4 pooled SLAs (`+41%` to `+53%` over ceiling). |
| `ctrl6_audit_boundary_bug` | Subtle survival landmark bug (`T > L` instead of `T >= L` at `L = 6, 24`) | **0.0** | 8 / 38 | N/A | Caught by `probe_landmark_survival_boundaries` and all 6 regimes. |
| `ctrl7_strong_2opt` | Upgraded compiled C++ (`-O3`) strong competent solver (16 Eulerian restarts + 1-cycles + exhaustive 2-opt loop pairs + all 2-cycles + Bellman-Ford 3–5 cycles + minimax reweighting) | **0.0** | 18 / 28 | `[0.09397, 0.09972, 0.10298, 0.10116]` | Fails all 6 regime safety families (`0.0963–0.1283` vs `0.075–0.083`) and all 4 pooled SLAs (`+33%` to `+41%` over ceiling). |

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward.txt == 1.0`, `46/46` passed, `0` failed, `0` Harbor exceptions, verifier runtime `54.393s` (total Harbor job `1m 9s`; `verifier.timeout_sec = 600.0s` gives **11.0×** runtime margin), peak RSS `0.967 GiB` (`< 3.0 GiB`), `max_torch_threads = 2`.
- **`nop`**: `reward.txt == 0.0`, `6/46` passed, `40/46` failed, `0` Harbor exceptions, verifier runtime `5.355s` (total Harbor job `19s`).

### Oracle vs Strong Competent Baseline (`ctrl7_strong_2opt`) vs Contract Ceilings

| Metric Axis | Oracle | Strong Baseline (`ctrl7`) | Contract Ceiling | Oracle Headroom |
| --- | ---: | ---: | ---: | ---: |
| Pooled — Endpoint calibration | `0.04954` | `0.09397` (FAIL) | `0.0685` | **27.7%** |
| Pooled — Survival score | `0.05095` | `0.09972` (FAIL) | `0.0705` | **27.7%** |
| Pooled — Cross-modal error | `0.05131` | `0.10298` (FAIL) | `0.0740` | **30.7%** |
| Pooled — Optional test dependence | `0.05230` | `0.10116` (FAIL) | `0.0760` | **31.2%** |
| Safety R1 (max over 4 blocks) | `0.06125` | `0.12067` (FAIL) | `0.0810` | **24.4%** |
| Safety R2 (max over 4 blocks) | `0.05174` | `0.10743` (FAIL) | `0.0810` | **36.1%** |
| Safety R3 (max over 4 blocks) | `0.05936` | `0.11591` (FAIL) | `0.0810` | **26.7%** |
| Safety R4 (max over 4 blocks) | `0.05920` | `0.12828` (FAIL) | `0.0820` | **27.8%** |
| Safety R5 (max over 4 blocks) | `0.06173` | `0.11989` (FAIL) | `0.0810` | **23.8%** (min block: **23.5%** on B0 `0.06122/0.080`) |
| Safety R6 (max over 4 blocks) | `0.04711` | `0.09921` (FAIL) | `0.0760` | **38.0%** |

All continuous axes exhibit `>= 23.5%` fair oracle headroom while rejecting every tested wrong control (`7/7` failed with `0.0`), including both strong compiled C++ cycle-search baselines and the archived Round 0 winning strategy. Status: **`ready_for_c`**.
