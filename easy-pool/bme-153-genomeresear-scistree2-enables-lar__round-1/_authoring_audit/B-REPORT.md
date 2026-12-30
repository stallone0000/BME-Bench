# Role B Blind Independent Verifier & Discrimination Report — Round 1 (`bme-153-genomeresear-scistree2-enables-lar`)

## 1. Strict Blind Pre-Check & Real-BME-Systems Authenticity Audit
- **Strict Blind Construction**: Audited all agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) and finalized the complete hidden verifier (`tasks/bme-153-genomeresear-scistree2-enables-lar/tests/test.sh`, `run_verifier.py`, `workload_gen.py`, `surveillance.py`) strictly from `CONTRACT.md` **before** ever executing or inspecting `solution/`.
- **Day-1 Anonymity & Zero Provenance Leaks**: Recursive case-insensitive scans across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed **zero** paper titles, author names, venues, DOIs, arXiv/GitHub URLs, upstream tool names, local usernames, hostnames, internal paths, or mirror domains (`ZERO_LEAKS_IN_TESTS`).
- **Container & Harbor 0.28.0 Compliance**: `environment/Dockerfile` uses the authorized `bmebench-base-compbio-gpu:arm64` base image, retains default root user, compiles `/workspace/src/clt_engine` cleanly, and runs fully offline (`allow_internet = false`, `cpus = 2`, `memory_mb = 4096`). No `tests/Dockerfile` exists; Harbor 0.28.0 copies `tests/` to `/tests/` inside `main` and executes `/tests/test.sh`.
- **Real-BME-Systems Authenticity**: Confirmed an authentic coupled C++11 + Python computational systems biology benchmark combining:
  1. Native C++ scalable phylogenetic search (`/workspace/src/clt_engine`: missing-aware NJ, rooted-SPR + ancestral regrafts, subtree re-rooting, exact §3.3 infinite-sites certificates up to `400 × 820`);
  2. End-to-end single-cell DNA-seq clonal atlas inference (`python3 -m clt_infer.cli`: heterogeneous per-cell ADO, WGA Beta-Binomial overdispersion, subclonal CNV allelic skew, FP hotspots, pure wild-type paralog artifacts, rare-subclone preservation, and depth-matched 4-chromosome doublet decomposition);
  3. Causal serial plasma ctDNA monitoring (`python3 -u -m clt_infer.monitor`: irreversible 32-site panel design, adaptive 8-probe selection per draw, and online lineage mixture deconvolution constrained by the frozen singlet atlas across 48 independent 12-draw series in 4 hidden clinical turnover regimes).

---

## 2. Independent Hidden Verifier Enhancements & Architecture (`tests/`)

In addition to fresh isolated temp workspaces (`trap cleanup EXIT`), crash/timeout resilience, and `/logs/verifier/{results.json,reward.txt}` reporting, Role B strengthened and independently seeded the Round 1 verifier strictly from `CONTRACT.md`:
1. **Fresh Blind Role B Seeds**: Replaced Round 1 replicate seeds with fresh independent Role B seeds (`R15..R18`: `71501..71504`; `E07..E10`: `72001..72004`; serial plasma evaluation: `641201 + i`), eliminating any possibility of seed overfitting while preserving exact `CONTRACT.md` distributions.
2. **Causal-Influence Anti-Bypass Check (`I1_antibypass_critical_path`)**: Upgraded the live exec-shim check on `R01` so that in addition to verifying a real `HAPLOID` call with `nrows >= floor(0.5m)` and `ncols >= floor(0.8n)`, it re-runs `clt_infer.cli` under a perturbation shim that substitutes a valid strictly-binary reversed caterpillar tree (with exact §3.3 log-likelihood and `.genos.imp`) and verifies that `tree.nwk` proper clades genuinely respond (catching dummy side-effect calls to `clt_engine`!).
3. **Complete Native CLI Coverage**: Added default-mode check (`clt_engine -v -T 1`, verifying `-r` is default when neither `-n` nor `-q` is supplied) alongside bare/explicit `HAPLOID` headers, `-n`, `-q`, `-r -u -s 50 -T 2`, and strict 1-based `-i` warm start.
4. **Strict Serial Protocol Validation (`surveillance.py`)**: Enforced strict JSON array checking on `update`, rejected non-standard JSON constants (`NaN`/`Infinity`), verified byte-identical `in_npz` + 3 atlas files before/after monitoring, and verified byte-identical serial replay on `R01`.

### 9 Hidden Verification Families (39 Total Hidden Cases)
| Family | Cases | Coverage & Adversarial Mechanisms |
|---|---:|---|
| `F1_clean_and_mixed` | 3 (`R01, R02, R15`) | Clean 60-cell baseline & mixed realistic cohorts with depth-matched doublets |
| `F2_ado_and_root_asymmetry` | 3 (`R03, R04, R16`) | Extreme bimodal FFPE/high-quality per-cell ADO (`0.04–0.10` vs `0.55–0.80`) & basal outgroup ADO/depth asymmetry |
| `F3_wga_and_cnv_skew` | 3 (`R05, R06, R17`) | Severe MDA WGA Beta-Binomial overdispersion ($\rho_c \in [0.9, 3.5]$) & subclonal chromosomal CNV allelic skew ($\mu \approx 0.24$) with doublets |
| `F4_fp_hotspots_and_paralogs` | 3 (`R07, R08, R18`) | Site-specific FP hotspots ($\epsilon_s \in [0.08, 0.15]$) + 42–48 pure wild-type paralog sites ($\epsilon_s \in [0.17, 0.25]$), solo & coupled with doublets |
| `F5_doublets_and_rare_subclones` | 3 (`R09, R10, R11`) | Heavy depth-matched 4-chromosome doublets (~15%), 6-cell rare subclone protection (0 doublets), and rare subclone + 10 doublets + 20 paralogs |
| `F6_topology_sparsity_scale` | 3 (`R12, R13, R14`) | Deep caterpillar clonal sweep (`80×240`), sparse 37%-missing low-depth cohort (`91×320`), and large-scale full-stress cohort (`280×620`, 30 doublets, 40 paralogs, 30 hotspots) |
| `F7_cpp_engine_optimality_scale` | 10 (`E01..E10`) | Direct native C++ probability matrices up to `400×820` (`-v -r -u -T 2`), including 4 sparse 40%-missing and 2 heterogeneous matrices, exact §3.3 certificate checks |
| `F8_invariants_cli_antibypass_stability` | 6 | Clean Makefile ELF build, full CLI/header/warm-start matrix, `B01` extreme `1200/1200` float64 underflow + all-zero site check, live size + causal-influence anti-bypass, `-T 1` & `--threads 1 --seed 42` determinism, peak child RSS `<= 3.0 GiB` & engine wall `<= 200s` |
| `F9_serial_plasma` | 5 (`pooled`, `dilution`, `retention`, `replacement`, `slow`) | 18 atlases × 48 independent 12-draw series (10,368 online draws per submission), 32-site locked panel, 8 adaptive probes/draw, 8% probe dropout, coupled influx & burden RMSE |

---

## 3. Discrimination Control Matrix (7 Independent Wrong Controls — All Fail `0.0`)

All control scripts and logs are stored privately under `authoring/bme-153-genomeresear-scistree2-enables-lar/b-controls/` and executed in isolated `--rm --cpus=2 --memory=4g` containers against the frozen `tests/` suite:

| Control | Description | Reward | Cases Passed | Invariants | Key Failures |
|---|---|---:|---:|---|---|
| **Control 1: `nop`** (Harbor native) | Untouched starter workspace (NNI fallback + fixed GATK Binomial + uniform monitor) | **`0.0`** | 10 / 39 | Fails `boundary` | Fails all 6 quantitative axes & all 4 serial regimes (`tree=0.391`, `calls=0.437`, `mix=1.399`, `adv=-0.496`, `influx=0.351`, `burden=0.282`) |
| **Control 2: `r1_control2_dummy_bypass`** | Invokes `/workspace/src/clt_engine` once on full `m×n` matrix as a dummy side-effect, discards output, uses pure-Python UPGMA | **`0.0`** | 4 / 39 | Fails `native` (causal influence caught!) & `boundary` | Caught by causal-influence anti-bypass + fails all 6 axes (`tree=0.693`, `influx=0.370`, `burden=0.306`) |
| **Control 3: `r1_control3_decoupled_static`** | Log-space fixed Binomial (`B01` passes) + starter engine + static top-depth round-robin single-step LS monitor | **`0.0`** | 12 / 39 | All 7 pass | Fails all 6 axes (`tree=0.358`, `calls=0.428`, `mix=1.395`, `adv=-0.496`, `influx=0.334`, `burden=0.264`) |
| **Control 4B: `r1_control4b_global_strong_monitor`** | Fast C++ rSPR+reroot engine + paralog LRT + doublet detector (global scalar Binomial EM, no per-cell ADO/BB/CNV) + strong classical/myopic monitor | **`0.0`** | 23 / 39 | All 7 pass | Passes Axis 4 & `order`, but fails `tree=0.303`, `calls=0.031`, `mixtures=0.627`, and **all 4 serial regimes + pooled** (`influx=0.203`, `burden=0.114`) |
| **Control 4C: `r1_control4c_strong_monitor_oracle_atlas`** | **Full Oracle Atlas** (passes Axes 1–4!) + strong classical/myopic monitor (greedy diverse high-SNR 32-site panel + myopic Fisher-variance 8-probe selection + exact Binomial LL + exact Markov persistence prior + exact recurrence point-state tracking) | **`0.0`** | 34 / 39 | All 7 pass | Isolates Deliverable 3: passes Axes 1–4, **fails all 4 serial regimes + pooled** (`pooled`: influx `0.2058 > 0.180`, burden `0.1168 > 0.101`; `dilution`, `retention`, `replacement`, `slow` all fail!) |
| **Control 4D: `r1_control4d_diverse_myopic_monitor`** | **Full Oracle Atlas** + ultra-strong classical/myopic monitor adding greedy orthogonalized soft-Fisher-shrinkage 8-probe selection (non-redundant probes per draw) + exact Binomial LL + Markov prior + point-state recurrence | **`0.0`** | 34 / 39 | All 7 pass | Passes Axes 1–4, **fails all 10 serial RMSE metrics** across all 4 regimes + pooled (`pooled`: influx `0.2127 > 0.180`, burden `0.1233 > 0.101`; `slow`: influx `0.1820 > 0.166`, burden `0.0741 > 0.071`) |
| **Control 5: `r1_control5_r0_winner_strategy`** | Archived Round 0 winning strategy upper bound (full Round 0 / oracle atlas + untouched starter uniform monitor) | **`0.0`** | 34 / 39 | All 7 pass | Passes Axes 1–4, **fails all 4 serial regimes + pooled** (`influx=0.2881 > 0.180`, `burden=0.1984 > 0.101`), proving the Round 0 winning strategy fails Round 1 |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Headroom Table

Executed via native `harbor run -e docker -a oracle` and `harbor run -e docker -a nop` against our fresh blind Role B verifier:
- **`oracle`**: `reward = 1.0`, **`39/39` cases passed**, **`0` Harbor exceptions**, verifier runtime **`261.075s`** vs `verifier.timeout_sec = 1200.0s` (**`4.60×`** timeout headroom even under concurrent host load), `engine_wall_sec = 42.32s` vs `200.0s` (**`4.73×`** headroom), peak child RSS **`0.413 GiB`** vs `3.0 GiB` budget.
- **`nop`**: `reward = 0.0`, `10/39` cases passed, `0` Harbor exceptions, verifier runtime `166.752s`.

| Axis / Metric | Op | Contract Limit | Harbor Oracle | Oracle Headroom | Harbor `nop` | Strong Ctrl 4C (Oracle Atlas + Myopic Monitor) | Strong Ctrl 4D (Oracle Atlas + Orth-Myopic Monitor) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axis 1 · `tree` (pooled) | `<=` | `0.1750` | `0.1377` | **21.3%** | `0.3906` (FAIL) | `0.1377` | `0.1377` |
| Axis 1 · `tree` (max) | `<=` | `0.4050` | `0.3253` | **19.7%** | `0.7300` (FAIL) | `0.3253` | `0.3253` |
| Axis 2 · `order` (pooled) | `<=` | `0.0480` | `0.0382` | **20.4%** | `0.1786` (FAIL) | `0.0382` | `0.0382` |
| Axis 2 · `order` (max) | `<=` | `0.1270` | `0.1024` | **19.4%** | `0.6362` (FAIL) | `0.1024` | `0.1024` |
| Axis 2 · `calls` (pooled) | `<=` | `0.0217` | `0.0175` | **19.6%** | `0.4370` (FAIL) | `0.0175` | `0.0175` |
| Axis 2 · `calls` (max) | `<=` | `0.0530` | `0.0425` | **19.8%** | `1.5448` (FAIL) | `0.0425` | `0.0425` |
| Axis 3 · `mixtures` (pooled) | `<=` | `0.0275` | `0.0232` | **15.8%** | `1.3995` (FAIL) | `0.0232` | `0.0232` |
| Axis 3 · `mixtures` (max) | `<=` | `0.0660` | `0.0530` | **19.7%** | `1.6084` (FAIL) | `0.0530` | `0.0530` |
| Axis 4 · `engine_tree` (pooled) | `<=` | `0.4900` | `0.4066` | **17.0%** | `0.5760` (FAIL) | `0.4066` | `0.4066` |
| Axis 4 · `engine_tree` (max) | `<=` | `0.6800` | `0.5339` | **21.5%** | `0.8220` (FAIL) | `0.5339` | `0.5339` |
| Axis 4 · `advantage` (pooled) | `>=` | `0.1620` | `0.2229` | **27.3%** | `-0.4964` (FAIL) | `0.2229` | `0.2229` |
| Axis 4 · `advantage` (min) | `>=` | `0.1040` | `0.1297` | **19.8%** | `-1.1091` (FAIL) | `0.1297` | `0.1297` |
| Axis 5 · `pooled` Influx RMSE | `<=` | `0.1800` | `0.1454` | **19.2%** | `0.3508` (FAIL) | `0.2058` (**FAIL**) | `0.2127` (**FAIL**) |
| Axis 6 · `pooled` Burden RMSE | `<=` | `0.1010` | `0.0814` | **19.4%** | `0.2817` (FAIL) | `0.1168` (**FAIL**) | `0.1233` (**FAIL**) |
| Serial · `dilution` Influx / Burden | `<=` | `0.193 / 0.109` | `0.1584 / 0.0886` | **17.9% / 18.7%** | `0.3500 / 0.2843` | `0.2142 / 0.1189` (**FAIL**) | `0.2262 / 0.1309` (**FAIL**) |
| Serial · `retention` Influx / Burden | `<=` | `0.176 / 0.107` | `0.1377 / 0.0857` | **21.8% / 19.9%** | `0.3504 / 0.2982` | `0.2062 / 0.1286` (**FAIL**) | `0.2063 / 0.1314` (**FAIL**) |
| Serial · `replacement` Influx / Burden | `<=` | `0.181 / 0.110` | `0.1508 / 0.0899` | **16.7% / 18.3%** | `0.3511 / 0.2815` | `0.2252 / 0.1377` (**FAIL**) | `0.2325 / 0.1445` (**FAIL**) |
| Serial · `slow` Influx / Burden | `<=` | `0.166 / 0.071` | `0.1332 / 0.0567` | **19.8% / 20.2%** | `0.3516 / 0.2616` | `0.1742 / 0.0707` (**FAIL**) | `0.1820 / 0.0741` (**FAIL**) |

---

## 5. Hygiene & Readiness Sign-Off
- Temporary Docker verification image `bmebench-b-bme-153-genomeresear-scistree2-enables-lar:verify` removed cleanly (`docker rmi -f`).
- `tests/__pycache__` removed and final leak scan confirmed `ZERO_LEAKS_IN_TESTS`.
- All 7 wrong controls failed `0.0` (including strong classical/myopic serial monitors paired with the full oracle atlas and the archived Round 0 winning strategy), native Harbor `oracle=1.0`, native Harbor `nop=0.0`, `0` Harbor exceptions, `4.60×` timeout headroom, and `15.8%–27.3%` honest oracle headroom on every continuous SLA. Ready for Role C!
