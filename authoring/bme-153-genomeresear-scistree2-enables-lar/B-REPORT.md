# Role B Independent Blind Verifier Report (Round 2)

- **Task ID**: `bme-153-genomeresear-scistree2-enables-lar`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`linux/arm64`, 2 CPUs, 4096 MiB RAM, `allow_internet = false`)
- **Status**: `ready_for_c`

---

## 1. Pre-Check & Authenticity Audit

1. **Strict Blind Independence**: Designed and implemented the complete hidden verifier (`tests/test.sh`, `tests/generators.py`, `tests/serial_harness.py`, `tests/verify_all.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without inspecting `solution/`.
2. **Day-1 Anonymity & Zero Provenance Leaks**: Automated regex scan over `instruction.md`, `task.toml`, `environment/**` (including uncompressed `.npz` contents), and `tests/**` returned **0 hits**. All 61 SHA-256 digests in `PUBLIC-HANDOFF.md` matched exactly.
3. **Dockerfile & Environment Hygiene**: `environment/Dockerfile` builds from authorized base image `bmebench-base-compbio-gpu:arm64` and retains the default root user required by Harbor.
4. **Real-BME-Systems Authenticity**: Confirmed full upstream C++ phylogenetic search engine (`src/`, 45 source/header files), Python scDNA-seq genotype/doublet reconstruction pipeline (`clt_infer/cli.py`), and causal dual-fraction serial plasma monitoring protocol (`clt_infer/monitor.py`). Contract interfaces, invariants, recurrence equations, and scoring thresholds in `CONTRACT.md` are unambiguous and mutually consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

The verifier runs inside the main Harbor container via `/tests/test.sh` (with `trap cleanup EXIT` to clean temporary directories and guarantee atomic restoration of `/workspace/src/clt_engine` after live interception) and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of 70 mandatory checks pass, else `0.0`).

### 8 Hidden Adversarial Families (`70` Total Checks)

| Family | Cases | Coverage & Invariants |
|---|---:|---|
| `F1_build_and_engine_contract` | 8 | Clean `make -C /workspace/src clean && make -C /workspace/src -j2`, native ELF magic check, both `HAPLOID` header formats, `-n` NJ-only, `-q` NNI, `-r` rSPR, `-u` subtree rerooting, `-s 2`, `-i` 1-based warm start (non-degradation vs initial tree), `-T 1` & `-T 2`, exact §3.3 likelihood & `.genos.imp` certificates. |
| `F2_anti_bypass_and_reproducibility` | 4 | Live `clt_engine` interception on clean cohort (`--threads 1 --seed 7`, verifying `HAPLOID` call $\ge \lfloor 0.5m\rfloor \times \lfloor 0.8n\rfloor$), reversed input-order caterpillar substitution proving causal dependence of final proper clades (defeats dummy invocations), direct `-T 1` reproducibility (exact clades + LL $\le 10^{-6}$), atlas `--threads 1 --seed 42` reproducibility (genotypes, clades, unordered doublet parent pairs). |
| `F3_numerical_stability_and_boundary` | 2 | Exact 8-cell, 2-clade numerical boundary cohort (`1200/1200` vs `2000/10` marker $\ge 3/4$ balanced and $0/4$ other, completely uncovered site all-zero, pure ref/alt counts up to `1500`) plus direct engine boundary clamping (`1e-5`, `1-1e-5`, `0.5`). |
| `F4_direct_native_search` | 11 | 10 direct probability matrices spanning `60×140` up to `400×820` across coalescent, outgroup, unbalanced, and rare-subclone topologies (`-v -r -u -T 2`), exact certificates, per-case and pooled `Native tree` and `Advantage` limits, aggregate wall time $\le 240\text{ s}$. |
| `F5_atlas_noise_and_topologies` | 9 | Cohorts `C01–C09` (0% doublets): clean coalescent & outgroup, rare 5–6 cell subclone (zero FP doublet trap), unbalanced + subclonal CN allelic skew, bimodal FFPE ADO ($\delta \in [0.04, 0.80]$), clade-correlated ADO & depth asymmetry, severe MDA Beta-Binomial overdispersion ($\rho \in [1.0, 4.5]$ at deep coverage), site error hotspots & pure wild-type paralog artifact sites, and sparse high-missingness (~38% zero reads). |
| `F6_atlas_doublets_and_scale` | 10 | Cohorts `C10–C18` (10%–15% depth-matched 4-chromosome doublets) combined with rare subclone, unbalanced trees, artifacts/hotspots, MDA + CN skew, bimodal FFPE + sparsity, large outgroup (`220×520`), and max scale (`280×620`), plus pooled 18-cohort SLA check across Tree, Order, Calls, and Mixtures. |
| `F7_serial_protocol_and_reproducibility` | 19 | 18 independent serial plasma sessions (`clt_infer.monitor`, 96 series × 12 draws per atlas = 20,736 draws total) verifying SHA-256 immutability of input/atlas files, UTF-8 JSON array framing ($\le 65{,}536$ B), valid 32-site design, 8-probe selection, finite nonnegative simplex weights ($|\sum w - 1| \le 10^{-7}$), clean EOF exit, and full byte-identical replay determinism. |
| `F8_serial_regime_accuracy_and_resources` | 7 | All 15 serial RMSE limits (Pooled + `Dilution`, `Retention`, `Replacement`, `Slow turnover` × Influx, Burden, Late burden draws 9–12), Linux `RUSAGE_CHILDREN` peak RSS $\le 3.0\text{ GiB}$, and total verify wall time $\le 1500\text{ s}$. |

---

## 3. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Audit

Executed native Harbor `oracle` and `nop` runs via:
- `harbor run -e docker -p tasks/bme-153-genomeresear-scistree2-enables-lar -a oracle --jobs-dir synth/b-verify-jobs --job-name bme-153-genomeresear-scistree2-enables-lar-oracle`
- `harbor run -e docker -p tasks/bme-153-genomeresear-scistree2-enables-lar -a nop --jobs-dir synth/b-verify-jobs --job-name bme-153-genomeresear-scistree2-enables-lar-nop`

### Summary
- **Harbor `oracle`**: `reward = 1.0`, `70/70` pass, `0` exceptions, `oracle_verify_sec = 146.31 s` (`verifier.timeout_sec / oracle_verify_sec = 1500 / 146.31 = 10.25×` $\ge 4\times$), direct aggregate `25.20 s` ($\le 240\text{ s}$), max serial session `2.87 s` ($\le 120\text{ s}$), peak child RSS `0.351 GiB` ($\le 3.0\text{ GiB}$).
- **Harbor `nop`**: `reward = 0.0`, `40/70` pass, `30/70` fail (fails `F3`, `F4`, `F5`, `F6`, `F8`), `0` exceptions.

### Continuous SLA Headroom Table (`oracle` vs Contract Limits)

Every single one of the **27 continuous SLAs** achieves **`>= 17.7%`** fair oracle headroom (`0` low-headroom axes):

| Axis / Scope | Metric | Oracle | Limit | Headroom |
|---|---|---:|---:|---:|
| Direct Native (`F4`) | Pooled Native tree | `0.41558` | `<= 0.505` | **17.7%** |
| Direct Native (`F4`) | Max Native tree | `0.51256` | `<= 0.665` | **22.9%** |
| Direct Native (`F4`) | Pooled Advantage | `0.21369` | `>= 0.180` | **18.7%** |
| Direct Native (`F4`) | Min Advantage | `0.12674` | `>= 0.104` | **21.9%** |
| Atlas 18 Cohorts (`F5–F6`) | Pooled Tree | `0.13052` | `<= 0.172` | **24.1%** |
| Atlas 18 Cohorts (`F5–F6`) | Max Tree | `0.32353` | `<= 0.405` | **20.1%** |
| Atlas 18 Cohorts (`F5–F6`) | Pooled Order | `0.02689` | `<= 0.048` | **44.0%** |
| Atlas 18 Cohorts (`F5–F6`) | Max Order | `0.07428` | `<= 0.127` | **41.5%** |
| Atlas 18 Cohorts (`F5–F6`) | Pooled Calls | `0.01137` | `<= 0.0217` | **47.6%** |
| Atlas 18 Cohorts (`F5–F6`) | Max Calls | `0.02645` | `<= 0.053` | **50.1%** |
| Atlas 18 Cohorts (`F5–F6`) | Pooled Mixtures | `0.01435` | `<= 0.0288` | **50.2%** |
| Atlas 18 Cohorts (`F5–F6`) | Max Mixtures | `0.03050` | `<= 0.066` | **53.8%** |
| Serial Pooled (`F8`) | Influx / Burden / Late | `0.12565 / 0.08540 / 0.09537` | `<= 0.164 / 0.112 / 0.125` | **23.4% / 23.7% / 23.7%** |
| Serial Dilution (`F8`) | Influx / Burden / Late | `0.12904 / 0.08752 / 0.09668` | `<= 0.172 / 0.117 / 0.130` | **25.0% / 25.2% / 25.6%** |
| Serial Retention (`F8`) | Influx / Burden / Late | `0.12029 / 0.09049 / 0.10068` | `<= 0.158 / 0.120 / 0.132` | **23.9% / 24.6% / 23.7%** |
| Serial Replacement (`F8`) | Influx / Burden / Late | `0.13049 / 0.09374 / 0.10166` | `<= 0.170 / 0.123 / 0.132` | **23.2% / 23.8% / 23.0%** |
| Serial Slow turnover (`F8`) | Influx / Burden / Late | `0.12247 / 0.06737 / 0.08102` | `<= 0.154 / 0.086 / 0.102` | **20.5% / 21.7% / 20.6%** |

---

## 4. Independent Wrong-Control Discrimination Matrix

All control scripts and logs are stored privately under `authoring/bme-153-genomeresear-scistree2-enables-lar/b-controls/` (zero controls inside `tasks/`). All **6 independent wrong controls** failed cleanly with `reward = 0.0`:

| Control | Description | Pass / Total | Reward | Key Failed Families / Metrics |
|---|---|---:|---:|---|
| **C1: `nop`** (Harbor) | Untouched starter workspace (NNI-only, fixed Binomial, uniform monitor) | `40 / 70` | `0.0` | Fails `F3` (boundary), `F4` (native tree `0.627`, adv `-0.336`), `F5–F6` (atlas tree `0.382`, mixtures `1.341`), `F8` (pooled serial `0.328 / 0.272 / 0.283`) |
| **C2: `r2-ctrl2-bypass`** | Compilable standalone Python UPGMA bypass that makes a dummy `clt_engine` call and ignores its output | `34 / 70` | `0.0` | Caught specifically by `F2 :: caterpillar_substitution_dependence`, plus fails `F3`, `F4`, `F5`, `F6`, `F8` |
| **C3: `r2-ctrl3-decoupled`** | Log-stabilized fixed-parameter Binomial (passes `F3` boundary), starter NNI engine, uncoupled 1-step static monitor | `43 / 70` | `0.0` | Fails `F4` (`1/11`), `F5` (artifacts & sparse), `F6` (`0/10` doublets), `F8` (pooled serial `0.345 / 0.284 / 0.289`) |
| **C4A: `r2-ctrl4a-strong-kf`** | Bug-free strong competent 2-lesion SVD Kalman filter (exact `z/u`, `a=0.56/0.24`, A-optimal 32-site diversity panel, aliquot-paced variance-reduction selection, simplex projection) on full oracle atlas | `65 / 70` | `0.0` | Passes `F1–F7` (`100%`), fails **all 15/15** serial limits across all 4 regimes + Pooled (`0.252 / 0.181 / 0.205` vs `<= 0.164 / 0.112 / 0.125`) |
| **C4B: `r2-ctrl4b-strong-pair`** | Bug-free strong competent 2-lesion discrete-founder (`n × n`) Bayesian filter (exact `a=0.56/0.24`, moderate-ridge panel, stock-paced 2-fraction selection, tempered joint likelihood) on full oracle atlas | `65 / 70` | `0.0` | Passes `F1–F7` (`100%`), fails **all 15/15** serial limits across all 4 regimes + Pooled (`0.203 / 0.131 / 0.158` vs `<= 0.164 / 0.112 / 0.125`; Slow turnover `0.189 / 0.091 / 0.115` vs `<= 0.154 / 0.086 / 0.102`) |
| **C5: `r2-ctrl5-r1-winner`** | Bug-free archived Round 1 winning strategy (single-lesion discrete-founder HMM filter tracking `(f, x, z)`, ignoring background lesion `u`, two-fraction split, and 3-aliquot depletion) on full oracle atlas | `65 / 70` | `0.0` | Passes `F1–F7` (`100%`), fails **all 15/15** serial limits across all 4 regimes + Pooled (`0.332 / 0.243 / 0.245` vs `<= 0.164 / 0.112 / 0.125`) |

---

## 5. Verdict

The Round 2 task and independent hidden verifier pass every strict BME-Bench v1.0 criterion:
- Zero anonymity or provenance leaks in public or test files.
- Genuine multi-component Real-BME-Systems task (native C++ phylogeny search + scDNA-seq read/doublet inference + closed-loop dual-fraction serial plasma monitoring).
- Native Harbor `oracle = 1.0` (`70/70`, `146.3 s` verify time, `10.25×` timeout margin, `17.7%–53.8%` oracle headroom across all 27 continuous SLAs) and `nop = 0.0` (`0` Harbor exceptions).
- All 6 independent wrong controls — including two strong bug-free two-lesion monitors (`C4A`, `C4B`) and the archived Round 1 winning single-lesion strategy (`C5`) — fail cleanly (`reward = 0.0`).
- Verification image `bmebench-b-bme-153-genomeresear-scistree2-enables-lar:verify` removed; zero orphaned containers.

Status set to **`ready_for_c`**.
