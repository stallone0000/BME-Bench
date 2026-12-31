# Role B Blind Independent Grader & Verification Report

- **Task ID**: `bme-246-icml-scalable-single-cell-gene-exp`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline inference; `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Round**: Round 1
- **Verdict**: **`ready_for_c`**

---

## 1. Blind Pre-Check & Authenticity Audit

All public agent-visible files (`instruction.md`, `task.toml`, `environment/*`, `PUBLIC-HANDOFF.md`) were audited prior to designing and freezing the hidden verifier (`tests/test.sh` and `tests/verify.py`), without inspecting `solution/`.

- **Public SHA-256 integrity**: All 10 files match `PUBLIC-HANDOFF.md` verbatim.
- **Day-1 anonymity & provenance**: Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, or `environment/**`. The upstream MIT copyright notice in `LICENSE.md` is retained as documented.
- **Container contract**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user (Harbor Codex compatible), pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs fully offline (`allow_internet = false`).
- **Real-BME-systems authenticity**: The task directly extends the upstream PyTorch single-cell neural expression decoder (`Decoder` + `CrossAttentionBlock` + `NegativeBinomialTransformerLayer` + `log_nb_positive`) to solve a genuinely coupled inverse single-cell genomics measurement model: two-lane split-panel readout with time-varying hidden band orientations (`s[c,t,b]`) and sparse Poisson index tags, three unknown reagent lots (`z[c]`, double-centered `log m[z,j]`), imperfectly spike-calibrated gene capture efficiencies (`e[j]`), extracellular ambient RNA mimicking active cellular programs (`f_i`), unmeasured gene reconstruction (`Q = weights @ P`), and three crossing 1D spatial/collection tracks (`paths[0..2]`).
- **Contract clarity**: Every tensor type, shape, probabilistic equation, invariance tolerance, boundary probe, and scoring ceiling in `environment/CONTRACT.md` is mathematically unambiguous and internally consistent.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container layout (no `tests/Dockerfile`):
- `tasks/bme-246-icml-scalable-single-cell-gene-exp/tests/test.sh` (executable): enforces 2-thread env vars, cleans temporary directories via `trap cleanup EXIT`, invokes `/tests/verify.py`, guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` are always written even on candidate crash.
- `tasks/bme-246-icml-scalable-single-cell-gene-exp/tests/verify.py`: executes **11 verification families** totaling **83 mandatory checks** across freshly generated deterministic hidden workloads (432 private scored fields + 16 invariance/hook/boundary probes):

| # | Family | Checks | What Is Verified |
|---|---|---:|---|
| 1 | `integrity_and_contract_surface` | 8 | SHA-256 immutability of 6 supplied files (`CONTRACT.md`, `LICENSE.md`, `counts.py`, `layers.py`, `panel.py`, `smoke.py`); exact byte-prefix preservation (`1825` bytes) of `nnets.py` before `    def reconstruct(`; clean `panel` import. |
| 2 | `execution_hooks_and_immutability` | 4 | Forward pre-hooks on `Decoder`, `Decoder.decoder_cross_attention`, and `NegativeBinomialTransformerLayer` confirming all 15 latent exemplars and all 96 gene IDs traverse the real upstream forward path; bit-for-bit immutability (`torch.equal`) of all parameters, buffers, `latent`, `genes`, and `assay`; `panel.run` equivalence (`<= 1e-6`); `torch.get_num_threads() <= 2` and no CUDA init. |
| 3 | `invariance_and_calibration_sensitivity` | 5 | Immediate repeatability (`<= 1e-6`); statelessness across an intervening independent field (`<= 1e-6`); joint column permutation invariance over `(genes, counts, band, ambient, spike)` (`<= 1e-6`); lineage-block swap (`0:3 <-> 3:6`) exchangeability (`err_w <= 1e-3`, `err_f <= 1e-3`, unswapped `max|dw| >= 0.15`); full 5-lineage permutation `[2,4,0,3,1]` exchangeability. |
| 4 | `boundary_and_stability_probes` | 10 | `L=2` (`C=3, N=12` and `C=2, N=8`); 1 missing column (`|U|=1`); 64 missing columns (`|U|=64`); partial zero spikes; all-zero spikes; zero ambient entries (48 zeros); all-zero measured cells (incl. zero lane pair & zero tags); max contract field size `N=12288, L=128` (`C=48, B=96`); post-max-field peak RSS `<= 3072 MiB`. |
| 5 | `regime_index_dropout` | 8 | 72 private fields with severe index dropout (`tag_lambda in [0.05, 0.20]`); valid format on 72/72 fields; sampled hook/immutability check; all 6 metric ceilings. |
| 6 | `regime_rapid_reversals` | 8 | 72 private fields with rapid bursty orientation reversals (`flip_base=0.21`, bursts `0.48`); format + hook + 6 ceilings. |
| 7 | `regime_lot_contrast` | 8 | 72 private fields with strong 3-lot gene multipliers (`sigma_m=0.88`, double-centered `log m`); format + hook + 6 ceilings. |
| 8 | `regime_partial_panel` | 8 | 72 private fields with heavy masking (`32–38` unmeasured genes); format + hook + 6 ceilings. |
| 9 | `regime_short_islands` | 8 | 72 private fields with short 1–2 cell lineage/response islands and sharp boundaries; format + hook + 6 ceilings. |
| 10 | `regime_depth_and_prevalence_skew` | 8 | 72 private fields with low-depth majority, skewed lineage/response prevalences, and active-mimicking ambient RNA; format + hook + 6 ceilings. |
| 11 | `pooled_regime_aggregate_and_resources` | 8 | Equal-weighted pooled averages across all 6 regimes (6 ceilings); final peak RSS `<= 3072 MiB`; final thread & CPU-only discipline. |

---

## 3. Adversarial Wrong-Control Matrix (6 Controls — All Failed `0.0`)

All controls were stored privately under `authoring/bme-246-icml-scalable-single-cell-gene-exp/b-controls/` (never inside `tasks/`) and evaluated against the exact frozen `/tests/test.sh` inside Docker with `--rm --cpus=2` and 2-thread limits:

| Control | Description | Reward | Cases Passed | Families Failed | Key Failure Modes |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter `nnets.py` (`NotImplementedError`) | **0.0** | 9 / 21 | 10 / 11 | Fails base execution and all downstream families |
| `ctrl2_standalone_bypass` | Valid uniform outputs bypassing `Decoder`/`head` | **0.0** | 23 / 83 | 10 / 11 | Caught by upstream forward hooks, lineage exchangeability (`unswapped_max_diff=0.0`), and all 42/42 scored SLAs (`-44%` to `-1101%`) |
| `ctrl3_decoupled_naive` | Calls `panel.profiles`; spike efficiency + per-cell NB + per-cell ambient MLE; ignores lane swaps, lots, and spatial tracks | **0.0** | 41 / 83 | 7 / 11 | Passes all 41 contract/hook/invariance/boundary probes; fails all 42/42 scored SLAs (`-82%` to `-1076%`) |
| `ctrl4_strong_competent_baseline` | Full, bug-free competent baseline: `panel.profiles`, spike-shrunk `e_hat`, tag-EM 2-state HMM per band, exact NB likelihood on 15-point `f` grid, coupled 3-track HMM BP with EM transition updates; omits spatial-track orientation coupling & 3-lot EM | **0.0** | 46 / 83 | 7 / 11 | Passes all 41 probes incl. `N=12288, L=128`; **fails all 6 regimes + Pooled** (37/42 SLAs failed: `Index dropout` `-63%` to `-394%`, `Rapid reversals` `-33%` to `-215%`, `Lot contrast` `-17%` to `-196%`, `Partial panel` `-8%` to `-59%`, `Short islands` `-15%` to `-74%`, `Depth/skew` `-10%` to `-28%`, `Pooled` `-19%` to `-150%`) |
| `ctrl5_strong_joint_no_lot` | Ultra-strong ablation: full 4-state joint cross-band + spatial-track orientation HMM coupling + 3-track HMM BP + joint spike+cell efficiency EM; omits ONLY 3-lot clustering | **0.0** | 78 / 83 | 1 / 11 | **Fails `Lot contrast` on 5/6 axes**: `lineage -18.2%`, `active -31.0%`, `resting -17.9%`, `split -31.9%`, `boundary -3.0%` |
| `ctrl6_r0_winner` | Archived Round 0 `gpt-6.2-sol medium` winning solution (`a-controls/r0_winner`) | **0.0** | 41 / 83 | 7 / 11 | Passes all 41 contract/hook/invariance/boundary probes; **fails all 42/42 scored SLAs** (`-42.7%` to `-929.1%`) |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, **`83/83` passed**, `0` exceptions, verifier runtime **`26.61s`** (Harbor total `49s`, **`22.5×`** timeout margin vs `verifier.timeout_sec = 600.0`), peak RSS **`819.1 MiB`** (budget `3072 MiB`).
- **`nop`**: `reward = 0.0`, **`9/21` passed**, `0` exceptions, verifier runtime `0.03s` (Harbor total `18s`).

### Oracle Performance & Fair Headroom Across All 42 Continuous SLAs

Minimum oracle headroom across all 42 continuous SLAs: **`+17.7%`** (`Depth and prevalence skew / Resting`); every SLA strictly satisfies `>= 15%` fair oracle headroom.

| Regime | Lineage (Ceil / Hdrm) | Active (Ceil / Hdrm) | Resting (Ceil / Hdrm) | Ambient (Ceil / Hdrm) | Split (Ceil / Hdrm) | Boundary (Ceil / Hdrm) |
|---|---:|---:|---:|---:|---:|---:|
| Index dropout | `0.0236` (`0.0397`, **+40.6%**) | `0.0263` (`0.0354`, **+25.6%**) | `0.0326` (`0.0403`, **+19.0%**) | `0.0969` (`0.1224`, **+20.8%**) | `44.3` (`62.8`, **+29.5%**) | `111.0` (`160.2`, **+30.7%**) |
| Rapid reversals | `0.0221` (`0.0333`, **+33.6%**) | `0.0249` (`0.0380`, **+34.3%**) | `0.0325` (`0.0430`, **+24.4%**) | `0.0982` (`0.1214`, **+19.1%**) | `40.6` (`59.9`, **+32.3%**) | `103.5` (`154.3`, **+32.9%**) |
| Lot contrast | `0.0185` (`0.0364`, **+49.2%**) | `0.0212` (`0.0334`, **+36.6%**) | `0.0270` (`0.0381`, **+29.1%**) | `0.0971` (`0.1237`, **+21.5%**) | `36.7` (`58.4`, **+37.2%**) | `100.4` (`148.6`, **+32.5%**) |
| Partial panel | `0.0185` (`0.0391`, **+52.6%**) | `0.0269` (`0.0345`, **+22.0%**) | `0.0280` (`0.0380`, **+26.2%**) | `0.0958` (`0.1238`, **+22.6%**) | `34.2` (`60.4`, **+43.4%**) | `102.6` (`165.3`, **+37.9%**) |
| Short islands | `0.0266` (`0.0433`, **+38.6%**) | `0.0292` (`0.0394`, **+26.0%**) | `0.0329` (`0.0439`, **+25.1%**) | `0.0770` (`0.1084`, **+28.9%**) | `51.4` (`64.7`, **+20.5%**) | `87.0` (`128.8`, **+32.5%**) |
| Depth and prevalence skew | `0.0214` (`0.0334`, **+36.1%**) | `0.0263` (`0.0477`, **+44.9%**) | `0.0299` (`0.0364`, **+17.7%**) | `0.0948` (`0.1223`, **+22.5%**) | `38.5` (`60.7`, **+36.6%**) | `96.9` (`148.8`, **+34.9%**) |
| **Pooled** | **`0.0218`** (`0.0366`, **+40.5%**) | **`0.0258`** (`0.0371`, **+30.4%**) | **`0.0305`** (`0.0390`, **+21.8%**) | **`0.0933`** (`0.1174`, **+20.5%**) | **`40.9`** (`59.7`, **+31.4%**) | **`100.2`** (`147.4`, **+32.0%**) |

---

## 5. Hygiene Confirmation

- Temporary Docker verification image `bmebench-b-bme-246-icml-scalable-single-cell-gene-exp:verify` removed; zero orphaned containers.
- Stale legacy verifier scripts removed from `tasks/bme-246-icml-scalable-single-cell-gene-exp/tests/`, leaving only `test.sh` and `verify.py`.
- All control scripts and logs reside strictly under `authoring/bme-246-icml-scalable-single-cell-gene-exp/b-controls/`.
