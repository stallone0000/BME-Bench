# Role B Blind Independent Grader & Verification Report (Round 2)

**Task ID:** `bme-185-iclr-controllable-sequence-editing` (`T11_BHI`, `neuro-signal`)  
**Verdict:** `ready_for_c`

---

## 0. Blind Independence & Pre-Check Audit

1. **Strict Blindness:** The complete hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/worker.py`, `tests/cohorts.py`) was independently designed and written strictly from the agent-visible contract (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) without reading `solution/` or private Role A artifacts.
2. **Manifest & Anonymity Verification:**
   - All 7 public files matched their SHA-256 checksums in `PUBLIC-HANDOFF.md`.
   - Zero provenance leaks (no paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirrors) in `instruction.md`, `task.toml`, `environment/**`, `panel.npz` zip headers, or `tests/**`.
   - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and pins `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=TORCH_NUM_THREADS=2`.
3. **Real-BME-Systems Authenticity:** Confirmed genuine upstream neural sequence-editing model (`LabModel` with `TransformerEncoder`, `DateTimeEmbedding`, `SinusoidalPositionalEmbedding`, `concept_proj`, `concept_act = nn.GELU()`, `condition_encoder`, `condition_decoder`, `inference_edit` loaded from `panel.npz`) embedded in a coupled paired clinical analyzer reconstruction and counterfactual replay problem (unobserved binary inlet valve, fluid carryover, nonlinear Langmuir surface adsorption/elution kinetics, cross-port outlet exchange, balanced discrete calibration bridges with shared bank references and cross-release coupling, and irrevocable 3-release commitments).
4. **Contract Clarity:** No ambiguities, contradictions, or undocumented tie-breaks in `CONTRACT.md`.

---

## 1. Independent Hidden Verifier Architecture (`tests/`)

- **`tests/test.sh`:** Executable Harbor 0.28.0 main-container entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread CPU env pinning, `timeout -k 5 595` around `verify.py`, clean fallback `results.json`/`reward.txt` on abnormal exit).
- **`tests/cohorts.py`:** Self-contained independent `ReferenceLabModel` (loads `panel.npz` only after exact SHA-256 verification so the parent verifier never imports candidate code), authoritative `ref_simulate`, exact paired analyzer physics `run_analyzer` asserting paired mass conservation to `1e-12` and physical bounds `R > 0`, `0 <= W <= 0.45`, probe generator, and 6-regime hidden study generator (`N=144`, `T=12`, `M=60`, `K=144`, 2 independent studies per regime = 12 studies = 1,728 patients).
- **`tests/worker.py`:** Isolated subprocess executing candidate `/workspace/model.py` over dedicated binary pipes (`stdout` redirected to `stderr`), receiving only released prefixes `(4,20,48) -> (8,40,96) -> (12,60,144)`. Enforces:
  - Frozen `LabModel` bytecode hashes (anti-shadowing / anti-monkey-patch) and bit-for-bit `state_dict` immutability;
  - CPU float64 eval mode with `requires_grad=False` across all parameters and submodules;
  - Forward hook on `net.concept_act` asserting `rows >= N * T` during every `simulate` call and hook persistence;
  - Bit-for-bit input immutability on `batch` and `edits`;
  - Exact Python/NumPy types, shapes, finiteness, and value envelopes (`[-0.55, 0.55]`, `[-1, 1]±1e-10`, `[0.20, 4.00]`).
- **`tests/verify.py`:** Parent driver orchestrating 9 check families (61 total hidden checks):
  1. `integrity_and_contract_bytes` (3 checks): exact marker occurrence counts, exact SHA-256 of frozen `model.py` prefix/suffix bytes, exact `panel.npz` SHA-256.
  2. `worker_isolation_and_probes` (7 checks): worker startup/frozen-method audit, 2-visit determinism probe (`<= 1e-10` on all 4 outputs on same instance), determinism replay check (`<= 1e-7`), extreme arbitrary replay probe (`[-0.15, 0.15]`, all-NaN history row, 48h Dec-31/Jan-2 year rollover), boundary shapes (`2x2x4` and `8x3x48`), and cross-study isolation probe (`A -> B -> A` diff `<= 1e-10`).
  3–8. **Six Distinct Adversarial Physical/Clinical Regimes** (7 checks each = 42 checks: 2 study replay+hook checks + 5 RMS SLA checks per regime):
     - `regime_0_standard_nominal` (`standard`): baseline ward dynamics, mixed channel-1 correlation sign, random withholding.
     - `regime_1_standard_abrupt_shift` (`standard`): abrupt release-boundary shifts in carryover, surface fouling, elution flush, and noise; reversed channel-1 correlation (`-1`); 24% missingness; 1–48h gaps; visit-block withholding.
     - `regime_2_standard_surface_fouling` (`standard`): heavy Langmuir surface adsorption (`uptake 0.25–0.39`) and late elution surge (`0.10–0.24 -> 0.40–0.62`), high persistence (`rho 0.68–0.76`), shifting contexts, channel-block withholding.
     - `regime_3_standard_high_noise_pooling` (`standard`): elevated analytical noise, long clock gaps (`10–48h`), lag-biased multi-visit sample pooling, late-heavy withholding.
     - `regime_4_elevated_retention` (`elevated_retention`): severe chamber carryover (`retain` up to `0.37 > 0.30`) across release boundaries, reversed channel-1 correlation.
     - `regime_5_high_exchange` (`high_exchange`): severe paired cross-port outlet exchange (`exchange` up to `0.305 > 0.23`), abrupt R1 crosstalk jump, visit-block withholding.
  9. `pooled_sla_and_resources` (8 checks): 5 pooled RMS ceilings across the 6 regimes, clean worker shutdown within 5s, peak worker RSS `<= 3072 MiB`, total runtime `<= 595s`.

---

## 2. Independent Wrong-Control Discrimination Matrix

All 6 independent wrong controls (including `strong-competent-baseline`, a surface-kinetics ablation of a full joint solver, and the archived Round 1 `gpt-6.2-sol medium` winning submission) were executed privately from `authoring/.../b-controls/r2/` inside `bmebench-b-bme-185-iclr-controllable-sequence-editing:verify` (`--cpus=2`, 2-thread BLAS/PyTorch):

| Control | Description | Reward | Pass / Fail | Elapsed | Regime 0 RMS (`diff`, `ch0-2`, `ch3-7`, `contrast`, `bridge`) / Failure Mode |
|---|---|---:|---:|---:|---|
| `c1_nop` | Untouched starter workspace | **0.0** | 5 / 2 | 4.14s | `NotImplementedError` on first probe |
| `c2_standalone_bypass` | Standalone linear surrogate bypassing `inference_edit` | **0.0** | 5 / 2 | 5.35s | Anti-bypass hook: `concept_act observed 0 rows < required N*T=8` |
| `c3_decoupled_static_naive` | Valid `simulate`; per-patient MAP ignoring valve, surface binding, exchange, and bridges (`s=0`) | **0.0** | 16 / 7 | 7.13s | `0.11742` (4.15×), `0.22572` (11.67×), `0.03201` (20.92×), `0.08558` (9.56×), `1.00000` (3.13×); early-stopped (>5×) |
| `c4_strong_competent_baseline` | Exact `simulate`, exact Langmuir kinetics + carryover + exchange, 16-state valve search, Gauss-Newton `U` with `factor` prior, Ridge + single-bridge coordinate sweeps for `S` | **0.0** | 16 / 7 | 47.01s | `0.11156` (3.94×), `0.08346` (4.31×), `0.00794` (5.19×), `0.03824` (4.27×), `0.78342` (2.46×); fails all 5 axes (>5× on `ch3-7`) |
| `c5_strong_no_surface_kinetics` | Exact `simulate`, 16-state valve search, exact joint two-bank sum-pair discrete bridge solver, Gauss-Newton `U`, omitting only Langmuir `uptake`/`elute` | **0.0** | 16 / 7 | 53.65s | `0.10184` (3.60×), `0.08146` (4.21×), `0.00862` (5.64×), `0.03749` (4.19×), `0.68906` (2.16×); fails all 5 axes (>5× on `ch3-7`) |
| `c6_r1_winner_archived` | Archived Round 1 `gpt-6.2-sol medium` winning submission (`a-controls/r1_winner/`) | **0.0** | 16 / 7 | 85.66s | `0.25504` (9.01×), `0.21392` (11.06×), `0.02442` (15.96×), `0.09488` (10.60×), `0.99989` (3.13×); fails all 5 axes |

Every wrong control (6/6) scored **`0.0`**, cleanly demonstrating that every core mechanism—frozen neural replay, unobserved inlet valve routing, nonlinear Langmuir surface adsorption/elution, cross-port outlet exchange, and joint two-bank discrete balanced bridge inference—is strictly required.

---

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` and `nop`)

- **Harbor `oracle`:** `reward = 1.0`, `61/61` checks passed, `0` Harbor exceptions, verifier elapsed **`52.93s`** (`timeout_sec = 600.0s` = **`11.3× >= 4×`**), peak worker RSS **`815.23 MiB`** (`<= 3072 MiB`).
- **Harbor `nop`:** `reward = 0.0`, `5/7` passed (`2` failed cleanly at probe 1), `0` Harbor exceptions, verifier elapsed **`1.90s`**.

### Oracle Performance & Headroom Table Across All 35 Continuous SLAs

| Regime / Aggregate | Class | `diff(v-U)` (HR%) | `log(P/Y) 0-2` (HR%) | `log(P/Y) 3-7` (HR%) | `contrast` (HR%) | `s - S` (HR%) |
|---|---|---:|---:|---:|---:|---:|
| `regime_0_standard_nominal` | `standard` | 0.01996 (29.5%) | 0.01386 (28.4%) | 0.00122 (20.0%) | 0.00658 (26.5%) | 0.22550 (29.3%) |
| `regime_1_standard_abrupt_shift` | `standard` | 0.01923 (32.1%) | 0.01343 (30.6%) | 0.00120 (21.8%) | 0.00635 (29.1%) | 0.21932 (31.2%) |
| `regime_2_standard_surface_fouling` | `standard` | 0.02063 (27.1%) | 0.01426 (26.3%) | 0.00126 (17.7%) | 0.00656 (26.7%) | 0.22547 (29.3%) |
| `regime_3_standard_high_noise_pooling` | `standard` | 0.02022 (28.6%) | 0.01394 (27.9%) | 0.00125 (18.1%) | 0.00661 (26.1%) | 0.21637 (32.2%) |
| `regime_4_elevated_retention` | `elevated_retention` | 0.02110 (29.4%) | 0.01462 (28.7%) | 0.00129 (23.1%) | 0.00680 (28.1%) | 0.21206 (34.3%) |
| `regime_5_high_exchange` | `high_exchange` | 0.02134 (30.5%) | 0.01507 (29.3%) | 0.00135 (22.3%) | 0.00702 (27.3%) | 0.20728 (35.0%) |
| **POOLED** | **`pooled`** | **0.02043 (27.3%)** | **0.01421 (26.0%)** | **0.00126 (16.3%)** | **0.00666 (24.8%)** | **0.21777 (30.0%)** |

- **Minimum headroom across all 35 continuous SLAs:** **`16.31%`** (`pooled log(P/Y) 3-7`), squarely inside the **`15%–24%`** binding-axis sweet spot, with all 6 regimes between **`17.7%`** and **`23.1%`** on the binding axis.
- Temporary verification Docker image (`bmebench-b-bme-185-iclr-controllable-sequence-editing:verify`) removed; zero orphaned containers remain.
