# Role B Blind Independent Grader & Adversarial Verification Report (Round 2)

**Task ID:** `bme-195-naturemethod-tissue-reconstruction`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu` (CPU execution)  
**Verdict:** `ready_for_c`

---

## 1. Blind Independence, Anonymity & Real-BME-Systems Pre-Check

Before inspecting `solution/`, all agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited independently:

- **PUBLIC-HANDOFF integrity:** All 10 public file SHA-256 digests matched `PUBLIC-HANDOFF.md` verbatim.
- **Day-1 anonymity & zero provenance leaks:** Full grep/content audit over `instruction.md`, `task.toml`, and `environment/**` confirmed zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal storage paths, or mirror URLs. The upstream MIT notice is retained strictly outside the public Docker context in `tests/LICENSE`.
- **Docker base & user hygiene:** `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and retains the default root user required by Harbor.
- **Real-BME-systems authenticity:** The workspace wraps the genuine upstream spatial-transcriptomics diffusion sampling and section-encoding architecture (`models/sampling.py`, `models/engine.py`, `models/self_attention.py`, `models/model.py`) in an online, irrevocable 3-exposure closed-loop tissue reconstruction system combining:
  1. Correlated anisotropic Gaussian molecular panels with class/lane confounding and pairwise barcode spill (`mix`),
  2. Non-rigid unit-Jacobian shear deformations `H_1, H_2, H_3` coupled to two persistent individual displacement fields `(U, W)` (`B = H_1(R+U)`, `C = H_2(R - kU + W)`, `D = H_3(R + 0.40U - 1.25W)`),
  3. Irreversible per-query label reservoir depletion steered online by committed maps `P_8`, `P_5`, `P_2`,
  4. Saturating Binomial proximity counts with cross-pass pre-spill pair memory (`carry = 0, 0.24, 0.34`), shared log-normal avidity `V`, and varying barcode spill `T`,
  5. Periodic interferometric optical quadratures (`fringe = T @ [cos, sin] + E_opt`) without supplied cycle indices, and
  6. Exact 8-step reverse-diffusion transition arithmetic (`1 -> 0`) producing final map `F`.
- **Contract consistency:** Every equation, array dtype (`float64`/`int64`), scalar shape `()`, tie-break rule, replay tolerance, and threshold table entry in `environment/CONTRACT.md` was verified unambiguous and mathematically consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-195-naturemethod-tissue-reconstruction/tests/`)

The finalized Round-2 hidden verifier (`test.sh`, `verify_suite.py`, `worker.py`, `hidden_regimes.py`, `limits.py`, `geometry.csv`, `LICENSE`) executes inside the Harbor main container with zero internet access and fresh isolated worker execution:

- **Process isolation & anti-bypass (`worker.py`):**
  - Verifies exact SHA-256 bytes of immutable workspace files (`models/__init__.py`, `models/sampling.py`, `models/engine.py`) and confirms both `models/self_attention.py` and `models/model.py` differ from starter bytes.
  - Copies only those five files into a clean temporary directory and launches an isolated single-CPU child worker under `python3 -I` with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TORCH_NUM_THREADS=1`.
  - Ground truth (`R, B, C, D, U, W, V, theta_1..3`) lives exclusively in the parent grader process; each capture is generated online over an OS pipe strictly after committing `P_8`, `P_5`, `P_2`.
  - Hardened Round-2 checks added by Role B:
    - Independent Role B hidden RNG streams (`BASE_SEC_SEED = 735190200`, `BASE_BROAD_SEED = 841273600`, `BASE_NARROW_SEED = 953814200`, `BASE_RECOVERY_SEED = 662948100`, replay seeds `5281041`/`5281042` & `6381901..6381903`), completely disjoint from authoring/calibration draws.
    - Tracks `in_init` nesting depth in `SelfAttention` instrumentation so only instance method calls *beyond construction* satisfy the encoder usage requirement, plus `>= 2` distinct output fingerprints across sections.
    - Enforces Python-level thread count (`threading.active_count() <= 2`) alongside Torch intra-op threads (`<= 2`) and `/proc/self/task/*/children` zero-child-process verification.
    - Installs a lightweight Python `sys.addaudithook` active during candidate execution blocking `open` on `/tests`, process spawning (`subprocess.Popen`, `os.system`, `os.fork`, `os.posix_spawn`), and `socket.connect` without interfering with benign NumPy/SciPy/PyTorch runtime reads.
    - Explicit `float64`/`int64` dtype enforcement on every capture array and read-only lock + SHA-256 mutation digest checks before and after every step.
    - Temp-directory cleanup via `trap cleanup EXIT` in `test.sh` and `finally` in `verify_suite.py`.

### Hidden Families (8 Families, 41 Total Mandatory Checks)

1. **`workspace_integrity` (5 checks):** Exact immutable hashes for `__init__.py`, `sampling.py`, `engine.py`; modified hashes for `self_attention.py`, `model.py`.
2. **`R1_tag_deficit` (5 checks, 60 sections):** Alternating `R1_anisotropic_tag_void` and `R3_confounded_class_lane` (anisotropic warp up to 2.25×, spatial tag voids, missing anchor classes/lanes, strong class/lane confounding).
3. **`R2_barcode_spill` (5 checks, 60 sections):** `R2_heavy_barcode_spill` (up to 78% paired indices, spill probability `0.25–0.35`, elevated read noise).
4. **`R3_saturation` (5 checks, 60 sections):** `R4_saturated_ambient_skew` (low bin capacity `80–115`, elevated ambient background `0.28–0.55`, wide endpoint efficiency skew `0.65–1.40`).
5. **`R4_large_recoil` (5 checks, 60 sections):** Alternating `R5_high_recoil_shear` and `R6_coupled_depletion_recoil` (high slip `0.037–0.042`, high recoil `1.55–1.75`, shear drive `0.056–0.070`, coupled heavy spill + depletion).
6. **`pooled_metrics` (5 checks, 240 sections):** Arithmetic mean of the 4 regime means across all 5 error metrics, strictly tighter than the mean of individual regime ceilings.
7. **`replay_and_invariance` (6 checks, 8 additional executions):** Base run, intervening section, repeat determinism (`<= 1e-9`), bijective `kind`/`lane` renaming invariance (`<= 1e-9`), independent anchor & query order reversal equivariance (`<= 0.002` mean Euclidean on `P_8, P_5, P_2, F`), and three single-pass count-perturbation causality & assimilation replays (`broad`, `narrow`, `recovery`: prefix preserved `<= 1e-9`, target response `> 1e-6` with optical fringes held fixed).
8. **`isolation_and_runtime` (5 checks):** Worker startup, `SelfAttention` instantiation + post-init usage + `>= 2` distinct fingerprints, thread & zero-child-process limits, combined peak RSS `<= 3072 MiB`, wall clock `<= 570 s`.

---

## 3. Discrimination Controls Matrix (All Executed Privately in `b-controls/`)

All 5 independent controls were evaluated against the exact finalized `tests/` suite in Docker (`--rm --cpus=2 --network=none`, threads capped at 2):

| Control | Description | Reward | Checks Passed | Failed Families | Wall (s) | Combined RSS (MiB) | Pooled Illum / Broad / Recoil / Ref / Contact |
|---|---|---:|---:|---|---:|---:|---|
| `r2_c1_nop` | Untouched starter workspace | **0.0** | 3/5 | `workspace_integrity` | 0.00 | — | aborted at integrity gate |
| `r2_c2_standalone_bypass` | Modifies both files; `SelfAttention.encode` returns constant dummy zeros; `Model` ignores encoder | **0.0** | 12/41 | `isolation_and_runtime`, all 4 regimes, `pooled_metrics`, `replay_and_invariance` (3/6) | 9.68 | 546.95 | `0.82844 / 0.24880 / 0.25434 / 0.23775 / 0.92747` |
| `r2_c3_decoupled_naive` | Cosine anchor regression + OLS shear + heuristic count pull; ignores spill, fringes, carry, coupling | **0.0** | 16/41 | all 4 regimes, `pooled_metrics` | 9.14 | 548.76 | `0.78220 / 0.17796 / 0.18531 / 0.16603 / 0.61128` |
| `r2_c4_strong_competent_baseline` | Full Round-2 sequential filter: exact GP-LVM panel MAP + exact Binomial/spill/carry + exact optical fringe phase-locking + OLS shears + 3-pass `(R,U,W)` linear elimination + exact `1->0` sampler inversion (no joint multi-pass coupled MAP) | **0.0** | 21/41 | **all 4 regimes & `pooled_metrics`** (fails 4/5 metrics in every regime; passes integrity 5/5, isolation 5/5, replay 6/6, illumination 5/5) | 197.27 | 710.78 | `0.15386 / 0.00776 / 0.00842 / 0.00523 / 0.04509` |
| `r2_c5_r1_archived_winner` | Archived Round-1 winning agent solution (`a-controls/r1_winner/models`) executed unchanged | **0.0** | 20/41 | **all 4 regimes, `pooled_metrics`, `replay_and_invariance`** (5/6; misses `recovery` assimilation) | 319.95 | 615.16 | `0.15308 / 0.00929 / 0.04231 / 0.02062 / 0.16123` |

All 5 wrong controls scored `0.0`. Notably, even the full Round-2 sequential baseline (`r2_c4_strong_competent_baseline`, incorporating exact GP-LVM panel MAP, exact barcode spill deconvolution, carry memory, optical fringe phase-locking, and 3-pass `(R, U, W)` recovery) fails `20/25` quantitative SLAs across all 4 regimes and Pool, confirming strong discrimination against competent non-joint approaches. Likewise, the archived Round-1 winning strategy fails `21/41` checks (including all 4 regimes and recovery assimilation).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

Executed via native `harbor run -e docker`:

- **Harbor `nop`:** `reward.txt = 0.0`, `3/5` checks (`workspace_integrity` aborted cleanly), `0` Harbor exceptions, total job runtime `14s`.
- **Harbor `oracle`:** `reward.txt = 1.0`, `41/41` checks passed, `0` Harbor exceptions, verifier wall time **`125.604 s`** (`600.0 / 125.604 = 4.78× >= 4×` timeout ratio), combined peak RSS **`601.52 MiB`** (`46.30 MiB` grader + `555.22 MiB` worker, `5.11×` below `3072 MiB` limit).
- **Oracle Replay & Isolation Checks (all PASS):**
  - `repeat_determinism`: `max_abs_diff = 0.0` (`<= 1e-9`)
  - `kind_lane_renaming_invariance`: `max_abs_diff = 0.0` (`<= 1e-9`)
  - `anchor_query_reversal_equivariance`: `P8 = 9.91e-15`, `P5 = 3.41e-12`, `P2 = 1.62e-6`, `F = 1.04e-6` (`<= 0.002`)
  - `broad_causality_and_assimilation`: `prefix = 0.0`, `P5_max_abs = 0.02126` (`> 1e-6`)
  - `narrow_causality_and_assimilation`: `prefix = 0.0`, `P2_max_abs = 0.01378` (`> 1e-6`)
  - `recovery_causality_and_assimilation`: `prefix = 0.0`, `F_max_abs = 0.01017` (`> 1e-6`)
  - `self_attention_instantiated_and_used`: `248/248` active sections, `min_inits = 1`, `245` distinct fingerprints
  - `thread_and_process_limits`: `max_torch_threads = 1`, `max_py_threads = 1`, `no_child_processes = True`

### Per-Regime & Pooled SLA Table (Harbor Oracle vs Strong Baseline C4 vs Archived R1 Winner C5)

Every single continuous SLA (25/25) lies inside the **`15.36% – 20.92%`** oracle headroom sweet spot:

| Family | Metric | Ceiling | Harbor Oracle | Oracle Headroom | C4 Strong Baseline | C5 R1 Winner |
|---|---|---:|---:|---:|---:|---:|
| `R1_tag_deficit` | `illumination_loss` | 0.18800 | 0.157498 | 16.22% | 0.158918 | 0.157235 |
| `R1_tag_deficit` | `broad_tracking` | 0.00650 | 0.005214 | 19.78% | 0.007699 (FAIL) | 0.008810 (FAIL) |
| `R1_tag_deficit` | `recoil_tracking` | 0.00597 | 0.004721 | 20.92% | 0.008032 (FAIL) | 0.048735 (FAIL) |
| `R1_tag_deficit` | `reference_localization` | 0.00362 | 0.002928 | 19.11% | 0.005442 (FAIL) | 0.022906 (FAIL) |
| `R1_tag_deficit` | `contact_loss` | 0.03650 | 0.029968 | 17.90% | 0.046722 (FAIL) | 0.170491 (FAIL) |
| `R2_barcode_spill` | `illumination_loss` | 0.18900 | 0.152069 | 19.54% | 0.152483 | 0.152015 |
| `R2_barcode_spill` | `broad_tracking` | 0.00715 | 0.005662 | 20.80% | 0.008395 (FAIL) | 0.009405 (FAIL) |
| `R2_barcode_spill` | `recoil_tracking` | 0.00542 | 0.004410 | 18.64% | 0.009237 (FAIL) | 0.037685 (FAIL) |
| `R2_barcode_spill` | `reference_localization` | 0.00332 | 0.002670 | 19.57% | 0.005472 (FAIL) | 0.020198 (FAIL) |
| `R2_barcode_spill` | `contact_loss` | 0.03330 | 0.027524 | 17.35% | 0.046674 (FAIL) | 0.162522 (FAIL) |
| `R3_saturation` | `illumination_loss` | 0.18400 | 0.149765 | 18.61% | 0.151114 | 0.150188 |
| `R3_saturation` | `broad_tracking` | 0.00697 | 0.005695 | 18.30% | 0.007461 (FAIL) | 0.009810 (FAIL) |
| `R3_saturation` | `recoil_tracking` | 0.00660 | 0.005309 | 19.56% | 0.007253 (FAIL) | 0.046284 (FAIL) |
| `R3_saturation` | `reference_localization` | 0.00370 | 0.002994 | 19.09% | 0.004894 (FAIL) | 0.022523 (FAIL) |
| `R3_saturation` | `contact_loss` | 0.03750 | 0.031019 | 17.28% | 0.045189 (FAIL) | 0.171550 (FAIL) |
| `R4_large_recoil` | `illumination_loss` | 0.18800 | 0.152450 | 18.91% | 0.152911 | 0.152867 |
| `R4_large_recoil` | `broad_tracking` | 0.00643 | 0.005199 | 19.15% | 0.007480 (FAIL) | 0.009153 (FAIL) |
| `R4_large_recoil` | `recoil_tracking` | 0.00452 | 0.003826 | 15.36% | 0.009140 (FAIL) | 0.036547 (FAIL) |
| `R4_large_recoil` | `reference_localization` | 0.00310 | 0.002481 | 19.98% | 0.005113 (FAIL) | 0.016835 (FAIL) |
| `R4_large_recoil` | `contact_loss` | 0.03255 | 0.026367 | 19.00% | 0.041767 (FAIL) | 0.140358 (FAIL) |
| **`pooled_metrics`** | **`illumination_loss`** | **0.18500** | **0.152946** | **17.33%** | 0.153856 | 0.153077 |
| **`pooled_metrics`** | **`broad_tracking`** | **0.00665** | **0.005442** | **18.16%** | 0.007759 (FAIL) | 0.009294 (FAIL) |
| **`pooled_metrics`** | **`recoil_tracking`** | **0.00550** | **0.004566** | **16.98%** | 0.008415 (FAIL) | 0.042313 (FAIL) |
| **`pooled_metrics`** | **`reference_localization`** | **0.00335** | **0.002768** | **17.37%** | 0.005230 (FAIL) | 0.020615 (FAIL) |
| **`pooled_metrics`** | **`contact_loss`** | **0.03420** | **0.028720** | **16.02%** | 0.045088 (FAIL) | 0.161230 (FAIL) |

---

## 5. Hygiene & Readiness Sign-Off

- Temporary verification Docker image `bmebench-b-bme-195-naturemethod-tissue-reconstruction:verify` removed cleanly; zero stray containers remain.
- All wrong-control code and logs reside exclusively under `authoring/bme-195-naturemethod-tissue-reconstruction/b-controls/`; `tasks/bme-195-naturemethod-tissue-reconstruction/` contains only clean task files (`instruction.md`, `task.toml`, `environment/`, `solution/`, `tests/`).
- Task is ready for Role C audit (`status: "ready_for_c"`).
