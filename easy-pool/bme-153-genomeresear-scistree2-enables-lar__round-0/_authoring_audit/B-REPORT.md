# Role B Blind Independent Verifier & Discrimination Report (`bme-153-genomeresear-scistree2-enables-lar`)

## 1. Pre-Check & Authenticity Audit
- **Strict Blind Construction**: Designed and implemented the complete hidden verifier (`tests/test.sh`, `tests/run_verifier.py`, `tests/workload_gen.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/` or Role A's private reports.
- **Day-1 Anonymity & Provenance Audit**: Case-insensitive scan across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed **ZERO** paper title, author, venue, DOI, arXiv, URL, upstream tool-name, username, hostname, internal path, or mirror URL leaks.
- **Container & Harbor 0.28.0 Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, preserves default root user, compiles native ARM64 `/workspace/src/clt_engine`, and runs offline (`allow_internet = false`). No separate `tests/Dockerfile` was created.
- **Real-BME-Systems Authenticity**: Confirmed authentic C++11 + Python single-cell DNA-seq lineage tree inference and somatic genotype calling codebase requiring coupled native C++ phylogenetic local search (rSPR + ancestral SPR + subtree re-rooting + missing-aware NJ) and probabilistic single-cell genomics modeling (heterogeneous per-cell ADO, WGA Beta-Binomial overdispersion, subclonal CNV allelic skew, site-specific FP hotspots & paralog artifact sites, rare-subclone preservation, and depth-matched 4-chromosome droplet doublet decomposition).

---

## 2. Independent Hidden Verifier Design (`tasks/bme-153-genomeresear-scistree2-enables-lar/tests/`)

The verifier runs freshly on isolated temporary inputs inside `/tests/` (never reading pre-computed files from `/workspace/`), cleans all temp artifacts via `trap cleanup EXIT`, handles crashes/timeouts gracefully, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of invariants, families, and dual-lock axes pass, else `0.0`).

### 8 Hidden Verification Families (26 Total Hidden Cases)
| Family | Cases | Coverage & Adversarial Mechanisms |
|---|---|---|
| `F1_clean_and_mixed` | `R01`, `R02` | Clean 60-cell baseline (0 doublets) & 88-cell mixed realistic cohort with 8 depth-matched doublets |
| `F2_ado_and_root_asymmetry` | `R03`, `R04` | Extreme bimodal FFPE/high-quality per-cell ADO (`0.04–0.10` vs `0.55–0.80`) & misleading basal outgroup ADO/depth asymmetry |
| `F3_wga_and_cnv_skew` | `R05`, `R06` | Severe MDA WGA Beta-Binomial overdispersion ($\rho_c \in [0.9, 3.5]$, depth ~24×) & subclonal chromosomal CNV allelic skew ($\mu \approx 0.24$) with doublets |
| `F4_fp_hotspots_and_paralogs` | `R07`, `R08` | Site-specific FP hotspots ($\epsilon_s \in [0.08, 0.15]$) + 42–48 pure wild-type paralog artifact sites ($\epsilon_s \in [0.17, 0.25]$), solo and coupled with 10 doublets |
| `F5_doublets_and_rare_subclones` | `R09`, `R10`, `R11` | Heavy depth-matched 4-chromosome doublets (~15%, 16 doublets), 6-cell rare subclone protection with 0 doublets, and 6-cell rare subclone co-existing with 10 true doublets + 20 paralogs |
| `F6_topology_sparsity_scale` | `R12`, `R13`, `R14` | Deep unbalanced caterpillar clonal sweep (`80×240`), sparse 37% high-missingness low-coverage cohort (`91×320`), and large-scale full-stress cohort (`280×620`, 30 doublets, 40 paralogs, 30 hotspots) |
| `F7_cpp_engine_optimality_scale` | `E01..E06` | 6 direct native C++ engine matrices (`80×180`, `120×260` @ 40% miss, `100×220` outgroup asymmetry, `180×380` hetero ADO, `300×620`, `400×820`) executed with `-v -r -u -T 2` |
| `F8_invariants_cli_antibypass_stability` | 6 cases | Clean `Makefile` build + native ELF check (`I1`), CLI flag/header compliance (`-n, -q, -r, -u, -s, -i, -T 1/2`, bare vs explicit `HAPLOID`), `B01` extreme-depth `1200/1200` float64 underflow + all-zero boundary stability, live exec-shim anti-bypass proof (`I1`), repeated `--threads 1 --seed 42` & `-T 1` determinism (`I5`), and peak child RSS `<= 3.0 GiB` |

*(Note: After the initial completely-blind `oracle` check revealed that flat cherry-heavy mutation weighting in `R09`/`R12`/`R13` produced doublets with only 2–6 observable private alt sites — below the statistical identifiability floor for `false_dbl_rate <= 0.020` — `workload_gen.py` was calibrated purely on biophysical coalescent mutation weighting `len(c)^0.72` and `min_private >= 16` (`24` at 37% missingness), ensuring every true doublet has `>= 9` observable private alt sites per parent and every continuous SLA has `>= 15%` honest oracle headroom.)*

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All wrong-control scripts are stored privately under `authoring/bme-153-genomeresear-scistree2-enables-lar/b-controls/` and verified in clean `--cpus=2 --memory=4g` containers against the frozen `tests/` suite:

| Control | Description | Reward | Cases Passed | Invariants | Axes Passed | Key Failure Modes |
|---|---|---:|---:|---|---:|---|
| **Control 1: `nop`** (Harbor native) | Untouched starter workspace (NNI fallback + fixed GATK Binomial `ado=0.2, seqerr=0.01`) | **`0.0`** | 11 / 26 | Fails `B01` | **0 / 5** | `treeErr=0.377`, `mutErr=0.180`, `genoErr=0.161`, `artFP=1.000`, `dblErr=1.000`, `engDLL=-0.417` |
| **Control 2: `standalone-bypass`** | Pure-Python UPGMA + infinite-sites caller ignoring `/workspace/src/clt_engine` | **`0.0`** | 5 / 26 | Fails `I1_antibypass`, `B01` | **0 / 5** | Caught by exec-shim anti-bypass + fails all 5 axes (`treeErr=0.685`, `engDLL=-0.417`) |
| **Control 3: `decoupled-static-naive`** | Log-space fixed Binomial (`ado=0.2, seqerr=0.01`, passes `B01`) + starter C++ engine, no doublets/paralogs | **`0.0`** | 12 / 26 | All 7 pass | **0 / 5** | `treeErr=0.354`, `mutErr=0.171`, `genoErr=0.154`, `artFP=1.000`, `dblErr=1.000`, `engDLL=-0.417` |
| **Control 4A: `strong-competent-classical`** | Missing-data-aware C++ NJ + NNI + EM per-cell ADO + per-site $\epsilon_s$ + paralog filter + classical Binomial LLR doublet detector | **`0.0`** | 9 / 26 | All 7 pass | **0 / 5** | Achieves `artFP=0.0`, but fails all 5 axes: `treeErr=0.363` (`max=0.682`), `mutErr=0.069`, `genoErr=0.045` (`max=0.097`), `dblErr=0.244` (`maxFDbl=0.071`), `engDLL=-0.260` |
| **Control 4B: `strong-competent-global-fast-rspr`** | Full fast C++ rSPR+reroot engine + per-site paralog LRT + tree-coupled 4-chr doublet detector, using global scalar Binomial EM (no per-cell ADO / Beta-Binomial / CNV balance) | **`0.0`** | 18 / 26 | All 7 pass | **3 / 5** (passes A2, A3, A5; **fails A1 & A4**) | Fails Axis 1 (`mean_tree_err=0.303`, `max=0.640`) and Axis 4 (`mean_dbl_err=0.533`, `max=1.000`, `dbl_geno_err=0.160`) across 5 hidden families |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Headroom Table

Executed via native `harbor run -e docker -a oracle` and `harbor run -e docker -a nop`:
- **`oracle`**: `reward = 1.0`, **`26/26` cases pass**, **`0` Harbor exceptions**, verifier runtime **`65.36s`** vs `verifier.timeout_sec = 600.0` (**`9.18×`** timeout headroom), peak child RSS **`0.415 GiB`** vs `3.0 GiB` budget.
- **`nop`**: `reward = 0.0`, `11/26` cases pass, `0` Harbor exceptions, verifier runtime `37.88s`.

| Axis / Check | Op | Contract Threshold | Harbor Oracle | Oracle Headroom | Harbor `nop` | Strong Baseline 4B |
|---|---:|---:|---:|---:|---:|---:|
| `A1 mean_tree_err` | `<=` | `0.200` | `0.1410` | **29.5%** | `0.3773` | `0.3028` (FAIL) |
| `A1 max_tree_err` | `<=` | `0.390` | `0.3253` | **16.6%** | `0.7300` | `0.6395` (FAIL) |
| `A2 mean_mut_err` | `<=` | `0.068` | `0.0402` | **40.9%** | `0.1800` | `0.0416` |
| `A2 max_mut_err` | `<=` | `0.140` | `0.1024` | **26.9%** | `0.6362` | `0.0738` |
| `A3 mean_geno_err` | `<=` | `0.035` | `0.0177` | **49.5%** | `0.1608` | `0.0311` |
| `A3 max_geno_err` | `<=` | `0.066` | `0.0425` | **35.6%** | `0.5448` | `0.0572` |
| `A3 max_art_fp` | `<=` | `0.020` | `0.0000` | **100.0%** | `1.0000` | `0.0000` |
| `A4 mean_dbl_err` | `<=` | `0.035` | `0.0000` | **100.0%** | `1.0000` | `0.5327` (FAIL) |
| `A4 max_dbl_err` | `<=` | `0.080` | `0.0000` | **100.0%** | `1.0000` | `1.0000` (FAIL) |
| `A4 mean_dbl_geno_err` | `<=` | `0.048` | `0.0231` | **51.9%** | `0.4177` | `0.1601` (FAIL) |
| `A4 max_false_dbl_rate` | `<=` | `0.020` | `0.0000` | **100.0%** | `0.0000` | `0.0111` |
| `A5 mean_delta_ll` | `>=` | `+0.078` | `+0.1849` | **57.8%** | `-0.4174` | `+0.1849` |
| `A5 min_delta_ll` | `>=` | `+0.000` | `+0.1297` | safety floor | `-0.8697` | `+0.1297` |
| `A5 mean_engine_tree_err` | `<=` | `0.425` | `0.3395` | **20.1%** | `0.5048` | `0.3395` |
| `A5 total_runtime_sec` | `<=` | `60.0s` | `10.81s` | **5.55×** | `9.19s` | `10.65s` |

## 5. Docker Hygiene
- Temporary image `bmebench-b-bme-153-genomeresear-scistree2-enables-lar:verify` removed cleanly (`docker rmi -f`).
- All 5 wrong controls failed (`0.0`), native Harbor `oracle=1.0`, native Harbor `nop=0.0`, and every continuous SLA maintains `>= 16.6%` fair oracle headroom. Ready for Role C!

---

## 6. Role C Adjudication Repair (`needs_b_repair` -> `ready_for_c`)

### Defect Repaired (`tests/run_verifier.py`)
- **Root Cause**: In `run_cli_flags_and_formats_check()` (Step 2 & Step 4), `-v -n -T 1 explicit.txt` validly accepted either `1..n` or explicit cell names (`c1..c20`), but Step 4 wrote the raw `init_nwk` string directly to `init.nwk` for `-i <init_tree_file>` without converting explicit cell names back to 1-based integer indices `1..n` as required by `CONTRACT.md §3.1`.
- **Fix**:
  1. Added `format_newick(nd, label_map=None)` and updated Step 2 & Step 4 in `tests/run_verifier.py` so `init.nwk` passed to `-i` is **always** serialized as a clean strictly binary Newick tree with exact 1-based integer leaf indices `1..n` (`c_k -> str(k)` when `-n` outputs explicit names; preserved as `1..n` when `-n` already outputs indices).
  2. Hardened `parse_engine_stdout()` to split on the exact field markers (`"Initial tree from noisy genotypes:"`, `"Constructed single cell phylogeny:"`) and hardened the `run_antibypass_check()` exec-shim to prioritize the `HAPLOID`-headered input file when extracting `(nrows, ncols)`.

### Post-Repair Verification Matrix
- **Strict `-i` 1-Based Regression Test**: Wrapped `/workspace/src/clt_engine` in an isolated `--rm` container so `-n` outputs explicit cell names `c1..c20` and `-i` strictly rejects any non-integer leaf token (`rc=1`). `run_cli_flags_and_formats_check()` passed (`{'id': 'CLI_engine_flags_and_formats', 'passed': True, 'errors': []}`, `STRICT_1BASED_I_REGRESSION_PASS`).
- **Native Harbor 0.28.0 Double Baseline (post-fix)**:
  - `oracle`: **`reward = 1.0`**, **`26/26` cases pass**, **`0` exceptions**, `total_verify_sec = 158.966s` (concurrent host load; `65.363s` uncontended vs `verifier.timeout_sec = 600.0s`), `axis5` runtime `22.808s <= 60.0s`, peak child RSS `0.414 GiB <= 3.0 GiB`, all 5 quantitative axes identical to Table §4.
  - `nop`: **`reward = 0.0`**, `11/26` cases pass, `0` exceptions, `total_verify_sec = 77.262s`.
- **All 5 Wrong Controls Re-Verified Post-Fix**:
  - Control 1 (`nop`, Harbor native): `0.0` (`11/26`)
  - Control 2 (`ctrl2-bypass`): `0.0` (`5/26`, fails `I1_antibypass`, `B01`, and 5/5 axes)
  - Control 3 (`ctrl3-decoupled`): `0.0` (`12/26`, fails 5/5 axes)
  - Control 4A (`ctrl4-strong`): `0.0` (`9/26`, fails 5/5 axes)
  - Control 4B (`ctrl4b-global-rspr`): `0.0` (`18/26`, fails Axis 1 & Axis 4)
- **Anonymity & Docker Hygiene**: `tests/__pycache__` removed, recursive leak scan across `tests/` confirmed `ZERO_LEAKS_IN_TESTS`, and temporary image `bmebench-b-bme-153-genomeresear-scistree2-enables-lar:verify` removed cleanly.
