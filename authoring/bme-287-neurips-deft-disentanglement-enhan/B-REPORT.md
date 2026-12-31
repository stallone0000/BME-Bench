# Role B Blind Independent Verifier Report — `bme-287-neurips-deft-disentanglement-enhan` (Round 1)

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible task files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/model.py`, `environment/smoke.py`, `environment/LICENSE`, and `authoring/.../PUBLIC-HANDOFF.md`) were audited **before** reading `solution/` or any Round 0/1 authoring internals:

- **SHA-256 integrity**: All 7 files match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 anonymity & zero provenance leaks**: Zero paper titles, author names, venue names, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`. Verbatim MIT license copyright holder is distinct from paper authors.
- **Container hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and copies only public workspace files.
- **Real-BME-systems authenticity**: Genuine biomedical EEG observation-adapter & inverse-problem task tightly coupled to the verbatim upstream 4-layer `GaussianBranchDisentangler` (`GaussianInferenceLayer`, static $\to$ content-aware-dynamic $\to$ static $\to$ dynamic precision-weighted inference). Only decoded outputs $(\hat{C}, \hat{S})$ from the frozen deployment path are scored.
- **Contract clarity**: Zero ambiguities, contradictions, or undocumented tie-breaks in `CONTRACT.md`.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Harbor 0.28.0 main-container verifier architecture (no `tests/Dockerfile`, offline execution, `trap cleanup EXIT` for temporary workspace outside `/workspace`):

- `tests/test.sh`: Entry point creating `/logs/verifier` and private temp dir, enforcing 2-thread CPU caps, running `grader.py`, guaranteeing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/frozen_ref.py`: Verbatim copy of the frozen 11,656-byte prefix of `environment/model.py` (up to and including `    # BEGIN EDITABLE\n`, SHA-256 `1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1`). Executed inside the verifier's own isolated process so candidates cannot bypass or monkeypatch `GaussianBranchDisentangler.decode`.
- `tests/isolated_worker.py`: Persistent isolated worker subprocess with `/tests` scrubbed from `sys.path`, OS-level fd-1 stdout redirection capturing any stray submission output during both import and `prepare(...)`, strict read-only C-contiguous `float32` NumPy input enforcement, `torch.no_grad()` wrapping, strict return tuple / dtype / shape / finiteness / range checks, and `ru_maxrss` peak RSS sampling.
- `tests/hidden_phantom.py`: Independently implemented deterministic EEG phantom strictly satisfying every physical constraint in `CONTRACT.md` across 12 cohorts (`K=80` calibration + `B=320` query trials per cohort, 16 windows, 4×4 electrode grid, 200 samples/window):
  - Exact 8×8 Sylvester-Hadamard 5-coloring pilot `P` at 31, 37, 43, 49 Hz (2.25 µV RMS, phase reset per window);
  - Individual unit-peak 16×5 lead fields `maps` (broad overlapping cortical fields + frontal ocular + temporal muscle, signed negative lobes);
  - Exact integer-Hz source bands (8–12 Hz and 18–22 Hz), reference RMS $R=(8,8,8,5,5,5)\,\mu\text{V}$, exact $Z = S + \exp(0.5 S) C$, $C=0$ on windows $\{0,1,2,14,15\}$, suppressed ($C < -0.35$) and quiet ($|C|<0.05$ in $3..13$) populations in every cohort;
  - Cohort-shared 4-epoch band responses $f_b$ starting at $0, e_1 \in [3,5], e_2 \in [7,9], e_3 \in [11,13]$ with opposite nominal log-level permutations of $\{-0.16, -0.07, 0.07, 0.16\}$ and $\le 0.03$ deviation;
  - Disjoint adjacent conductive bridging $L$ ($\le 6$ pairs, $h \in [0.13, 0.36]$, trial-specific change point in $4..12$ with partial persistence);
  - Per-electrode gains $g$ ($\ln g \in [-1,1]$, offsets + smooth drift + jitter + bridge-change jump + independent common step in $3..13$);
  - Common reference pickup $q$ (5–9 µV RMS/band, zero at test freqs), isolated single-electrode bursts $U$ (4–22 µV RMS/band, zero at test freqs), cohort white noise $E$ ($\sigma \in [1.65, 2.00]\,\mu\text{V}$), and clustered/persistent replacement faults ($\le 6$ rows/window erasing `P`).
- `tests/grader.py`: Executes 12 cohorts sequentially (generating one cohort at a time to keep verifier RSS low), decodes strictly via `frozen_ref`, replays cohort 11 as the first call in a fresh worker (`max_abs_diff <= 1e-5`), enforces all timing/memory/silence/workspace-immutability rules, promotes to `float64` before hard-bound (`|C|<=4, |S|<=2, |Z|<=4`) and exact RMS evaluation, and writes 43 structured checks across **9 hidden families**:
  1. `integrity_and_antibypass` (6 checks)
  2. `determinism_and_statelessness` (1 check)
  3. `resource_and_latency_budget` (5 checks)
  4. `physical_hard_bounds` (1 check)
  5. `regime_wet` (6 worst-cohort RMS checks — heavy 4–6 pair conductive bridging & topology shifts)
  6. `regime_motion` (6 worst-cohort RMS checks — contact instability, large gain jumps/common step, strong `U` bursts, clustered/persistent replacement faults)
  7. `regime_overlap` (6 worst-cohort RMS checks — overlapping cortical/ocular/muscle lead fields, strong dual-band interference & common pickup `q`)
  8. `regime_rapid` (6 worst-cohort RMS checks — signed dipolar fields, short transient responses, low resting signal levels)
  9. `pooled_multi_regime_sla` (6 pooled RMS checks across all 12 cohorts / 3,840 query trials)

---

## 3. Discrimination Controls Matrix (6 Independent Wrong Controls)

All wrong-control scripts are stored privately in `authoring/bme-287-neurips-deft-disentanglement-enhan/b-controls/` and were executed against the frozen `tests/` verifier inside isolated 2-CPU containers:

| Control | Description | Pass / Total | Failed Families | Reward |
|---|---|---:|---|---:|
| `ctrl1_nop` | Untouched starter workspace (zero outputs) | 18 / 43 | All 5 scoring families (1/6 each) | **0.0** |
| `ctrl2_standalone_bypass` | Tampers with frozen `decode()` above `# BEGIN EDITABLE` | 17 / 43 | `integrity_and_antibypass` (5/6) + all 5 scoring families | **0.0** |
| `ctrl3_decoupled_static` | Naive CAR + `pinv(M)` ignoring `L`, `g`, faults, `U`, `f_b`, static `logp=0` | 13 / 43 | All 5 scoring families (0/6 each) | **0.0** |
| `ctrl4_strong_competent` | Full Hadamard pilot demod + fault screen + CP bridging `L` + per-window `g` + LOO burst `U` + `[diag(g)LM, 1]` GLS + noise debiasing + median `f_b` + calibrated `logp` | 21 / 43 | All 5 scoring families (`wet` 2/6, `motion` 1/6, `overlap` 0/6, `rapid` 4/6, `pooled` 1/6) | **0.0** |
| `ctrl4b_smoothed_competent` | Upgrades `ctrl4` with temporal log-gain smoothing (drift + bridge jump + common step) and 4-epoch DP `f_b` segmentation | 29 / 43 | 4 scoring families (`wet` 4/6, `motion` 1/6, `overlap` 1/6, `pooled` 4/6; fails `change`, `quiet`, `suppression`, `lateralization`, `reconstruction`) | **0.0** |
| `ctrl5_r0_winner` | Archived Round 0 `gpt-6.2-sol medium` winning strategy (`a-controls/r0_winner`) | 13 / 43 | All 5 scoring families (0/6 each) | **0.0** |

Every wrong control — including both strong competent baselines (`ctrl4`, `ctrl4b`) and the archived Round 0 winning strategy (`ctrl5_r0_winner`) — fails with `reward = 0.0` across multiple distinct families and axes.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker` with proxies unset:

| Run | Reward | Exceptions | Pass / Total | Verifier Wall Time | Timeout Budget (`task.toml`) | Combined Peak RSS | Replay Max Abs Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | **0** | **43 / 43** | **76.94 s** (12-call prepare: 13.20 s, replay: 1.35 s) | 600.0 s (**7.80×** oracle verify time) | **1551.7 MiB** (verifier 605.6 + worker 946.1 <= 3072 MiB) | **0.000e+00** (<= 1e-5) |
| **`nop`** | **0.0** | **0** | **18 / 43** | **62.92 s** | 600.0 s | within budget | 0.000e+00 |

### Oracle vs Strong Competent Baselines vs Contract Ceilings

| Scope / Metric | Ceiling | Oracle RMS | Oracle Headroom | `ctrl4b_smoothed` RMS | `ctrl4_strong` RMS |
|---|---:|---:|---:|---:|---:|
| `wet_suppression` | 0.1104 | 0.0796 | **+27.90%** | 0.0925 (PASS) | 0.1015 (PASS) |
| `wet_subject` | 0.0335 | 0.0180 | **+46.22%** | 0.0262 (PASS) | 0.0303 (PASS) |
| `wet_change` | 0.0607 | 0.0411 | **+32.21%** | **0.0658 (FAIL)** | **0.0928 (FAIL)** |
| `wet_lateralization` | 0.0916 | 0.0619 | **+32.47%** | 0.0831 (PASS) | **0.1084 (FAIL)** |
| `wet_reconstruction` | 0.0588 | 0.0357 | **+39.27%** | 0.0522 (PASS) | **0.0674 (FAIL)** |
| `wet_quiet` | 0.0493 | 0.0346 | **+29.87%** | **0.0544 (FAIL)** | **0.0725 (FAIL)** |
| `motion_suppression` | 0.1056 | 0.0834 | **+21.06%** *(binding)* | **0.1064 (FAIL)** | **0.1096 (FAIL)** |
| `motion_subject` | 0.0316 | 0.0178 | **+43.72%** | 0.0268 (PASS) | 0.0307 (PASS) |
| `motion_change` | 0.0584 | 0.0421 | **+27.88%** | **0.0728 (FAIL)** | **0.0967 (FAIL)** |
| `motion_lateralization` | 0.0847 | 0.0642 | **+24.23%** | **0.0915 (FAIL)** | **0.1134 (FAIL)** |
| `motion_reconstruction` | 0.0560 | 0.0376 | **+32.94%** | **0.0564 (FAIL)** | **0.0704 (FAIL)** |
| `motion_quiet` | 0.0471 | 0.0354 | **+24.88%** | **0.0581 (FAIL)** | **0.0768 (FAIL)** |
| `overlap_suppression` | 0.1047 | 0.0796 | **+23.94%** *(binding)* | **0.1087 (FAIL)** | **0.1547 (FAIL)** |
| `overlap_subject` | 0.0310 | 0.0177 | **+42.75%** | 0.0299 (PASS) | **0.0395 (FAIL)** |
| `overlap_change` | 0.0580 | 0.0403 | **+30.47%** | **0.0770 (FAIL)** | **0.1174 (FAIL)** |
| `overlap_lateralization` | 0.0841 | 0.0611 | **+27.32%** | **0.1001 (FAIL)** | **0.1416 (FAIL)** |
| `overlap_reconstruction` | 0.0558 | 0.0355 | **+36.47%** | **0.0600 (FAIL)** | **0.0874 (FAIL)** |
| `overlap_quiet` | 0.0469 | 0.0337 | **+28.16%** | **0.0651 (FAIL)** | **0.0933 (FAIL)** |
| `rapid_suppression` | 0.1361 | 0.1019 | **+25.12%** | 0.1003 (PASS) | 0.1019 (PASS) |
| `rapid_subject` | 0.0362 | 0.0140 | **+61.38%** | 0.0200 (PASS) | 0.0234 (PASS) |
| `rapid_change` | 0.0776 | 0.0463 | **+40.34%** | 0.0613 (PASS) | **0.0809 (FAIL)** |
| `rapid_lateralization` | 0.1051 | 0.0606 | **+42.35%** | 0.0756 (PASS) | 0.0943 (PASS) |
| `rapid_reconstruction` | 0.0660 | 0.0309 | **+53.25%** | 0.0406 (PASS) | 0.0507 (PASS) |
| `rapid_quiet` | 0.0528 | 0.0331 | **+37.33%** | 0.0487 (PASS) | **0.0630 (FAIL)** |
| `pooled_suppression` | 0.1116 | 0.0794 | **+28.86%** | 0.0979 (PASS) | **0.1144 (FAIL)** |
| `pooled_subject` | 0.0316 | 0.0162 | **+48.59%** | 0.0246 (PASS) | 0.0299 (PASS) |
| `pooled_change` | 0.0632 | 0.0412 | **+34.88%** | **0.0663 (FAIL)** | **0.0924 (FAIL)** |
| `pooled_lateralization` | 0.0898 | 0.0593 | **+33.97%** | 0.0839 (PASS) | **0.1094 (FAIL)** |
| `pooled_reconstruction` | 0.0583 | 0.0334 | **+42.78%** | 0.0503 (PASS) | **0.0660 (FAIL)** |
| `pooled_quiet` | 0.0482 | 0.0332 | **+31.16%** | **0.0537 (FAIL)** | **0.0723 (FAIL)** |

- Minimum continuous oracle headroom across all 30 ceilings: **+21.06%** (`motion_suppression`), placing the binding continuous axes (`motion_suppression` +21.06%, `overlap_suppression` +23.94%, `motion_lateralization` +24.23%) cleanly in the 15%–24% fair headroom sweet spot.
- Temporary Docker image `bmebench-b-bme-287-neurips-deft-disentanglement-enhan:verify` has been removed and zero containers remain.

## 5. Verdict

**`ready_for_c`** — Independent blind verifier, all 6 discrimination controls (including both strong competent baselines and the archived Round 0 winning strategy), and native Harbor 0.28.0 `oracle=1.0` / `nop=0.0` baselines passed with zero exceptions and clean headroom.
