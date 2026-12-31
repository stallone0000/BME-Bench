# Role B Blind Independent Verifier Report (Round 1)

**Task ID:** `bme-269-npjdigitalme-handling-missing-moda` (`T11_BHI`, `neuro-signal`, CPU)  
**Verdict:** `ready_for_c`  
**Blind Independence:** Complete hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/worker.py`, `tests/regimes.py`) and independent blind principled reference solver (`b-controls/r1/control0_blind_principled_ref.py`) were designed, implemented, and tested strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` without reading `solution/`.

---

## 1. Pre-Check: Anonymity, Authenticity & Contract Audit

- **Day-1 Anonymity & Zero Provenance Leaks:** All 8 public files (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/NOTICE`, `environment/backbone.py`, `environment/smoke.py`, `environment/survival.py`, `instruction.md`, `task.toml`) match the exact SHA-256 digests in `PUBLIC-HANDOFF.md`. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks exist in public files or `/tests/`.
- **Container Hygiene:** `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** Candidate code integrates directly with the frozen upstream multimodal survival architecture (`backbone.py`: `CategoricalFeatureTokenizer`, `Attention`, `MultiHeadAttention`, `Branch`, `Interaction`, `MultimodalSurvivalLearner`) and upstream `CoxLoss` (`torch.nn.Module`, `get_R_matrix`, `neg_par_log_likelihood`, `forward`), solving a genuine multimodal oncology measurement-transfer and Cox site-calibration problem under unobserved pipeline versions, cross-stream technical drift, multi-coordinate extraction bursts, referral shift, and MNAR modality loss.
- **Contract Clarity:** `CONTRACT.md` unambiguously defines all array shapes, read-only/contiguity/determinism tolerances (`1e-12`), Cox calibration math (`1e-5`), `CoxLoss` 64-row exactness (`1e-10`), 5 paired audit metrics, 6-regime × 4-center aggregation, resource limits (`<= 3072 MiB` summed RSS, `<= 550s` wall time), and unrounded pooled/per-regime SLAs.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-269-npjdigitalme-handling-missing-moda/tests/`)

- **`test.sh`**: Executable (`chmod +x`) entrypoint with `trap cleanup EXIT`, 2-CPU thread caps, `timeout -k 5 560` subprocess guard, and guaranteed fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`0.0` on any crash/timeout) with zero Harbor exceptions.
- **`verify.py`**: Parent grader process. Verifies `/workspace/backbone.py` SHA-256 (`479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59`) before and after worker execution, keeps all hidden central ground-truth arrays (`z_true`), `fault_mask`, and frozen `MultimodalSurvivalLearner` strictly in parent RAM, computes exact reference Cox calibration and all 5 paired metrics across 24 independent centers + 1 repeated determinism center, and enforces summed Linux peak RSS (`VmHWM` grader + worker `<= 3072 MiB`) and wall time (`<= 550s`).
- **`worker.py`**: Isolated subprocess importing `/workspace/survival.py`. Enforces `issubclass(CoxLoss, torch.nn.Module)`, 64-row `CoxLoss.forward` & `neg_par_log_likelihood` exactness (`atol=1e-10`), both `restore_joint` and fallback per-stream `restore` entry points, separately allocated read-only C-contiguous `float64` input immutability (verified by SHA-256 before/after call), exact NaN mask preservation, finite bounds in `[-12, 12]`, and scalar `b` / shape-`(3,)` `h` calibration invariants.
- **`regimes.py`**: Generates 6 distinct adversarial clinical/measurement regimes × 4 independent centers = 24 centers (`512` complete panel profiles, `1024` historical + `1536` evaluation patient profiles, `3` streams × `16` descriptors):
  1. `balanced_mixed_shift`: Dual-version off-diagonal mixing, moderate cross-stream shared technical variation, moderate sparse + multi-coordinate bursts, moderate referral shift.
  2. `severe_referral_shift`: Sharp referral-mix shift toward bulky stage III disease with genuine extreme disease readings (`z` reaching `[2.5, 5.5]`).
  3. `severity_coupled_versions`: Strong severity-dependent version prevalence (`P(v=1 | severity)`) with sharp panel-to-patient version prevalence flip and subtle per-stream clinical overlap requiring cross-stream pooling.
  4. `strong_shared_tech_drift`: Strong version-dependent additive technical variation (`q=2` shared latent modes) coupled across clinical, planning CT, and biopsy slide streams.
  5. `heavy_burst_and_panel_faults`: High panel extraction contamination (5.5% sparse + 6.0% burst) and frequent 4–6 coordinate coherent signed patient bursts (8.5% stream burst rate).
  6. `mnar_modality_loss`: Heavy severity- and version-dependent whole-stream CT/slide loss and coordinate missingness (clinical always represented), heavily stressing missing-modality inference and the Withdrawal SLA.

**Total mandatory hidden checks:** `47` (integrity/interface, `CoxLoss` exactness, 24 exact calibrations, 30 per-regime SLAs across 6 regimes × 5 errors, 5 pooled SLAs, 2 post-audit determinism/statelessness checks at `atol=1e-12`, and 2 resource/wall-time checks).

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

Executed via native `harbor run -e docker` (0 exceptions on both `oracle` and `nop`):

| Baseline | Reward | Checks Passed | Exceptions | Verify Wall Time | Summed Peak RSS | Timeout Ratio (`600s / t`) |
|---|---:|---:|---:|---:|---:|---:|
| Harbor `oracle` | **1.0** | **47 / 47** | 0 | **21.68 s** | **1165.64 MiB** | **27.7×** (`>= 4×`) |
| Harbor `nop` | **0.0** | **8 / 18** | 0 | 6.29 s | 1061.32 MiB | — |

### Oracle Continuous SLA Headroom Table (Every Axis `>= 16.8%`)

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Max-Regime | Regime Limit | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Preserve** | `0.05114` | `0.07060` | **+27.6%** | `0.05752` | `0.08200` | **+29.9%** |
| **Repair** | `0.08405` | `0.10100` | **+16.8%** | `0.09542` | `0.12200` | **+21.8%** |
| **Order** | `0.11392` | `0.15250` | **+25.3%** | `0.12630` | `0.16700` | **+24.4%** |
| **Survival** | `0.00939` | `0.01220` | **+23.0%** | `0.01125` | `0.01730` | **+35.0%** |
| **Withdrawal** | `0.01897` | `0.02430` | **+21.9%** | `0.02368` | `0.03580` | **+33.9%** |

### Oracle Per-Regime Breakdown

| Hidden Regime | Preserve (`<=0.0820`) | Repair (`<=0.1220`) | Order (`<=0.1670`) | Survival (`<=0.0173`) | Withdrawal (`<=0.0358`) |
|---|---:|---:|---:|---:|---:|
| `balanced_mixed_shift` | `0.04616` | `0.07128` | `0.10786` | `0.00854` | `0.01639` |
| `severe_referral_shift` | `0.04714` | `0.07367` | `0.10334` | `0.00740` | `0.01620` |
| `severity_coupled_versions` | `0.05752` | `0.08664` | `0.11344` | `0.01125` | `0.02368` |
| `strong_shared_tech_drift` | `0.05431` | `0.08703` | `0.11756` | `0.00978` | `0.01946` |
| `heavy_burst_and_panel_faults` | `0.05008` | `0.09022` | `0.11505` | `0.00946` | `0.01777` |
| `mnar_modality_loss` | `0.05166` | `0.09542` | `0.12630` | `0.00990` | `0.02030` |

---

## 4. Discrimination Controls Matrix (All Stored Privately in `authoring/.../b-controls/r1/`)

| Control | Description | Reward | Pass / Total | Pooled Preserve | Pooled Repair | Pooled Order | Pooled Survival | Pooled Withdrawal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | Reference solution (`solution/solve.sh`) | **1.0** | **47 / 47** | `0.05114` | `0.08405` | `0.11392` | `0.00939` | `0.01897` |
| **Control 0** (`c0_blind_ref`) | Independent blind joint multimodal EM + shared-tech + cavity solver built purely from `CONTRACT.md` | **1.0** | **47 / 47** | `0.05619` | `0.07923` | `0.12089` | `0.01076` | `0.02118` |
| **Control 1** (`harbor_nop`) | Untouched starter workspace (`NotImplementedError`) | **0.0** | **8 / 18** | — | — | — | — | — |
| **Control 2** (`c2_bypass`) | Standalone bypass dropping `CoxLoss(nn.Module)` & upstream partial likelihood | **0.0** | **3 / 4** | — | — | — | — | — |
| **Control 3** (`c3_naive`) | Decoupled single-version OLS + median fill/clip + exact Cox calibration | **0.0** | **12 / 47** | `0.28006` | `0.65893` | `0.29345` | `0.06165` | `0.12980` |
| **Control 4a** (`c4a_strong_perstream`) | Strong competent per-stream 2-version robust IRLS + off-diagonal $A_{v,m}$ + cavity outlier detection + exact Cox calibration (omits cross-stream coupling) | **0.0** | **31 / 47** | `0.07268` (**FAIL**) | `0.16173` (**FAIL**) | `0.14554` | `0.01542` (**FAIL**) | `0.03293` (**FAIL**) |
| **Control 4b** (`c4b_strong_joint_nost`) | Strong competent joint 48-dim 2-version solver with off-diagonal $A_{v,m}$ + cavity outlier detection + exact Cox calibration (omits shared cross-stream technical covariance & severity-version shift) | **0.0** | **19 / 47** | `0.10342` (**FAIL**) | `0.14182` (**FAIL**) | `0.17459` (**FAIL**) | `0.02158` (**FAIL**) | `0.04086` (**FAIL**) |
| **Control 5** (`c5_r0_winner`) | Archived Round-0 winning solver (`openai/gpt-6.2-sol medium`, per-stream fallback `restore`) | **0.0** | **12 / 47** | `0.10607` (**FAIL**) | `0.24353` (**FAIL**) | `0.18294` (**FAIL**) | `0.02385` (**FAIL**) | `0.05044` (**FAIL**) |

- **6/6 wrong controls fail `0.0`**, including both strong competent partial-coupling baselines (`c4a` failing 16 checks across 4/5 pooled and 5/5 max-regime axes; `c4b` failing 28 checks across all 5/5 pooled and 5/5 max-regime axes) AND the archived Round-0 winning strategy (`c5`, failing all 35/35 SLA checks).
- Temporary verification Docker image `bmebench-b-bme-269-npjdigitalme-handling-missing-moda:verify` was removed and zero stray containers remain.
