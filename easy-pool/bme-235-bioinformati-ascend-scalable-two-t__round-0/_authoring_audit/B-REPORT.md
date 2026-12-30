# Role B Blind Independent Grader & Verifier Report — `bme-235-bioinformati-ascend-scalable-two-t`

## 1. Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Provenance Scan**: Verified zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across `instruction.md`, `task.toml`, `environment/**`, and all newly written `tests/**` files. GPL-3 `LICENSE` intact.
- **Container & Runtime Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, preserves default `root` user, and caps CPU thread pools (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`).
- **Real-BME-Systems Authenticity**: Task integrates directly with the real GPL-3 R two-tier causal regulatory network inference engine (`/workspace/engine.R`: `topo_order`, `is_dag_custom`, `ci_pval`, `iamb`, `screen`, `infer`) where stage 1 (`arrange` in `/workspace/order.R`) determines the topological ordering that dynamically constrains `engine.R`'s refreshed IAMB parent sets (`pa`) and CI eligibility mask (`allowed`) passed into stage 2 (`estimate` in `/workspace/effects.R`).
- **Contract Consistency**: `CONTRACT.md` is unambiguous across measurement model, interface, graph invariants, and acceptance ceilings (`12` hidden regimes × `144` independent systems = `1,728` graded systems + exact inclusive limits on 5 losses pooled and per regime).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
Built strictly blind from `CONTRACT.md` (without inspecting `solution/` prior to freezing the initial verifier and running blind controls + Harbor oracle):

- `/tests/test.sh`: Main-container Harbor 0.28.0 verifier entrypoint (`chmod +x`), enforces thread caps, creates an isolated temporary directory with `trap cleanup EXIT`, invokes `/tests/run_verifier.py`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on crash/timeout.
- `/tests/gen_suite.R` & `/tests/make_inputs.R`: Deterministically generates (`RNGkind("Mersenne-Twister", "Inversion", "Rejection")`, `set.seed(20261230L)`):
  - **12 Contract-Boundary Stress Systems** (`B01`–`B12`): minimum dims (`K=3, n=24, p=6, d=4`), maximum dims (`K=5, n=96, p=48, d=14`), extreme unbalanced cohorts (`24, 24, 96, 96`), empty `B=0`, empty `A=0`, max in-degree (`2 Z + 3 X`), extreme offsets (`±1000`), exact cancelling diamond, strong Z collinearity, `p > n_c` (`p=48, n=24`), deep length-10 chain, and wide SD span (`0.18..2.60`). Graded strictly on interface and graph invariants.
  - **12 Distinct Hidden Biomedical Regimes × 144 Independent Systems = 1,728 Graded Systems**:
    1. `R01_canonical_cascade`: balanced multi-cohort regulatory cascades (`K=4, d=7..10, p=10..18`)
    2. `R02_heteroscedastic_no_z`: 85% transcripts without direct Z inputs, strong heteroscedasticity (`4.5–7.5×` SD ratio)
    3. `R03_shared_z_pleiotropy`: heavy shared upstream pleiotropy (`90%` from shared Z hub pool) creating Markov-equivalent triangles and confounded non-edges
    4. `R04_collinear_upstream_z`: dense correlated Z DAG (`r ~ 0.6–0.85`) with cohort-varying Z weights
    5. `R05_cancelling_diamonds`: opposing-sign diamond motifs where `b1*b2 + b3*b4 ≈ 0`
    6. `R06_deep_sparse_chains`: sparse deep cascades (`d=8..12`) maximizing indirect ancestry `H(B)`
    7. `R07_dense_hubs_indeg3`: multi-parent convergence hitting max 3 direct X + 2 direct Z inputs
    8. `R08_high_dim_upstream`: high-dimensional upstream screen (`p=32..48`) with sparse true Z parents
    9. `R09_large_network_d14`: larger transcript networks (`d=11..14`) stressing ordering scalability
    10. `R10_unbalanced_cohorts`: mixed small (`24..32`) and large (`60..96`) cohorts (`K=3..5`) with heteroscedastic innovations
    11. `R11_weak_z_mixed_edges`: weak Z inputs + wide dynamic range of X->X edge magnitudes (`0.20..0.56`)
    12. `R12_compact_offset_het`: compact lower-bound networks (`K=3..4, d=4..6, p=6..12`) with large arbitrary cohort offsets (`±400`) and strong heteroscedasticity
  - Writes **inputs-only** `inputs.rds` (no truth `B` or regime labels ever touch disk during worker execution).
- `/tests/worker.R`: Runs one fresh `Rscript --vanilla` process from `/workspace`, loads `/workspace/engine.R` into a separate locked environment (`new.env(parent = asNamespace("stats"))`, `lockEnvironment(..., bindings = TRUE)` so `.GlobalEnv` bindings cannot shadow engine helpers), sources `order.R` then `effects.R` once in `.GlobalEnv`, runs `eng_env$infer` on all `1,740` systems, captures `ord` and `P`, and verifies `estimate` was invoked via `infer`.
- `/tests/grade_suite.R`: Independently regenerates truth in RAM, checks panel fingerprints, independently recomputes `allowed` from `panels` + returned `ord` (2-core parallelized), enforces every interface & graph invariant (`dimnames`, finite real numeric, `|P| <= 3`, `P[!allowed] == 0`, `colSums(P != 0) <= 3`, `is_dag`), and computes all 5 exact unrounded losses pooled and per regime.
- `/tests/run_verifier.py`: Enforces `engine.R` SHA-256 byte-identity before and after worker execution (`0e1066c42952790213c968c93b7a5687294afbb2ca2d1bae05da04e63346586c`), worker timeout (`480s`), peak child RSS `<= 3072 MiB`, and emits `/logs/verifier/results.json` (72 total cases across 15 families) and `/logs/verifier/reward.txt`.

---

## 3. Native Harbor 0.28.0 Double Baseline Results

| Agent | Harbor Reward | Exceptions | Verifier Cases | Verify Wall Time | Peak Worker RSS | Timeout Ratio (`600s / t`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `oracle` | **1.0** | 0 | **72 / 72 PASS** | **20.75 s** (`gen=3.53s, worker=7.97s, grade=9.18s`; Harbor total `38s`) | **143.59 MiB** (`< 3072 MiB`) | **28.9×** (`>= 4×`) |
| `nop` | **0.0** | 0 | **20 / 72 PASS (52 FAIL)** | **22.75 s** (Harbor total `45s`) | **138.34 MiB** | — |

### Oracle Quantitative Metrics & Headroom Table

| Metric | Pooled Ceiling | Oracle Pooled | Pooled Headroom | Regime Ceiling | Oracle Worst Regime | Worst-Regime Headroom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Missed ancestry (`FN / (TP + FN)`) | `0.172` | `0.1199` | **+30.27%** | `0.256` | `0.1658` (`R12`) | **+35.22%** |
| False ancestry (`FP / max(1, TP + FP)`) | `0.231` | `0.0628` | **+72.80%** | `0.291` | `0.1174` (`R09`) | **+59.64%** |
| Direct coefficient error | `0.518` | `0.3610` | **+30.30%** | `0.640` | `0.4470` (`R12`) | **+30.15%** |
| Total response error | `0.512` | `0.3554` | **+30.58%** | `0.628` | `0.4266` (`R03`) | **+32.06%** |
| Indirect F1 loss | `0.343` | `0.1329` | **+61.26%** | `0.439` | `0.2075` (`R03`) | **+52.74%** |

### Oracle Per-Regime Breakdown (144 Systems Each)

| Regime | Missed Anc. (`<=0.256`) | False Anc. (`<=0.291`) | Direct Err (`<=0.640`) | Total Err (`<=0.628`) | Indirect F1 Loss (`<=0.439`) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `R01_canonical_cascade` | `0.1265` (+50.6%) | `0.0773` (+73.4%) | `0.3688` (+42.4%) | `0.3636` (+42.1%) | `0.1477` (+66.3%) | PASS |
| `R02_heteroscedastic_no_z` | `0.1427` (+44.3%) | `0.0742` (+74.5%) | `0.3957` (+38.2%) | `0.3852` (+38.7%) | `0.1720` (+60.8%) | PASS |
| `R03_shared_z_pleiotropy` | `0.1535` (+40.0%) | `0.1143` (+60.7%) | `0.4284` (+33.1%) | `0.4266` (+32.1%) | `0.2075` (+52.7%) | PASS |
| `R04_collinear_upstream_z` | `0.1144` (+55.3%) | `0.0776` (+73.3%) | `0.3669` (+42.7%) | `0.3646` (+42.0%) | `0.1385` (+68.4%) | PASS |
| `R05_cancelling_diamonds` | `0.1304` (+49.0%) | `0.0358` (+87.7%) | `0.3313` (+48.2%) | `0.3431` (+45.4%) | `0.1084` (+75.3%) | PASS |
| `R06_deep_sparse_chains` | `0.1289` (+49.6%) | `0.0284` (+90.2%) | `0.3239` (+49.4%) | `0.3238` (+48.4%) | `0.1027` (+76.6%) | PASS |
| `R07_dense_hubs_indeg3` | `0.0768` (+70.0%) | `0.0393` (+86.5%) | `0.3403` (+46.8%) | `0.3310` (+47.3%) | `0.1191` (+72.9%) | PASS |
| `R08_high_dim_upstream` | `0.1507` (+41.1%) | `0.0440` (+84.9%) | `0.4151` (+35.1%) | `0.4068` (+35.2%) | `0.1490` (+66.1%) | PASS |
| `R09_large_network_d14` | `0.0983` (+61.6%) | `0.1174` (+59.6%) | `0.3111` (+51.4%) | `0.3081` (+50.9%) | `0.1459` (+66.8%) | PASS |
| `R10_unbalanced_cohorts` | `0.0888` (+65.3%) | `0.0418` (+85.6%) | `0.3483` (+45.6%) | `0.3393` (+46.0%) | `0.0968` (+78.0%) | PASS |
| `R11_weak_z_mixed_edges` | `0.0852` (+66.7%) | `0.0590` (+79.7%) | `0.3146` (+50.9%) | `0.3057` (+51.3%) | `0.1263` (+71.2%) | PASS |
| `R12_compact_offset_het` | `0.1658` (+35.2%) | `0.0545` (+81.3%) | `0.4470` (+30.1%) | `0.4225` (+32.7%) | `0.1934` (+55.9%) | PASS |

---

## 4. Independent Wrong-Control Discrimination Matrix (`b-controls/`)

All 7 independent wrong controls were executed end-to-end through `/tests/test.sh` inside Docker (`--cpus=2`):

| Control | Description | Reward | Pass / Total | Failed Families | Pooled Losses `(FN, FP, Dir, Tot, IndF1)` |
| --- | --- | ---: | ---: | ---: | --- |
| `c1_nop` | Untouched starter workspace | **0.0** | 20 / 72 | 13 / 15 | `(1.000, 0.000, 1.000, 1.000, 1.000)` |
| `c2a_standalone_bypass` | External standalone script leaving `order.R`/`effects.R` stubs | **0.0** | 20 / 72 | 13 / 15 | `(1.000, 0.000, 1.000, 1.000, 1.000)` |
| `c2b_engine_tamper` | Appends comment to `/workspace/engine.R` | **0.0** | 1 / 2 | 1 / 1 | Aborted on SHA-256 mismatch before worker launch |
| `c3_decoupled_static` | Static identity ordering + pooled OLS on `allowed` (top-3) | **0.0** | 7 / 72 | 13 / 15 | `(0.659, 0.609, 1.130, 1.140, 0.795)` |
| `c4_strong_competent_baseline` | C++ pooled homoscedastic BIC ordering + joint sparse `(Z, X)` pooled OLS BIC estimation | **0.0** | 7 / 72 | 13 / 15 | `(0.590, 0.462, 0.999, 1.008, 0.662)` |
| `c5_strong_hybrid` | C++ pooled homoscedastic BIC ordering + full heteroscedastic IRLS BIC estimation | **0.0** | 9 / 72 | 13 / 15 | `(0.587, 0.348, 0.818, 0.821, 0.630)` |
| `c6_adjusted_profile` | C++ heteroscedastic NLL evaluated at pooled OLS without IRLS (greedy + swap ordering & estimation) | **0.0** | 67 / 72 | 5 / 15 (`pooled_sla`, `R01`, `R04`, `R05`, `R06`) | `(0.243, 0.048, 0.455, 0.456, 0.226)` |

**Conclusion**: All 7 independent wrong controls fail (`reward = 0.0`), including both strong pooled-homoscedastic baselines (`c4`, `c5`) and the adjusted-profile no-IRLS shortcut (`c6`). Native Harbor 0.28.0 `oracle` passes `72/72` (`reward = 1.0`, `0` exceptions, `20.75s` verify time, `>= 30%` headroom across all pooled and worst-regime metrics) and `nop` fails (`reward = 0.0`, `0` exceptions). Task is verified **`ready_for_c`**.
