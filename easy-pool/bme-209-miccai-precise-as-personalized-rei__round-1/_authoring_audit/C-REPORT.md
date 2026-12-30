# BME-Bench Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-209-miccai-precise-as-personalized-rei` (Round 1)

**Verdict**: `ready_for_luna`  
**Audit Score**: **96 / 100**  
**Defects**: `0`  
**Theme / Stack**: `T10_TDST` / `physics-robotics` (CPU offline, `linux/arm64`)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)

| Check | Evidence | Status |
|---|---|---|
| Publication Year (`2025–2026`) | `seed_spec.json`: `pub_year = 2025`, MICCAI 2025 (`arXiv:2509.02898v1`) | PASS |
| Full-Text Paper (`paper.pdf`, `paper.txt >= 14,000 chars`) | `paper.pdf`: valid `%PDF-1.5` (`830,307` bytes, 11 pages); `paper.txt`: `28,177` bytes | PASS |
| Provenance Mapping (`PROVENANCE.md`) | Concrete table mapping Paper §3 Fig. 1 / Eq. (1)–(3), §3.1–§3.3, §4.1–§4.3 Tables 1–2 & Figs. 2–3 to exact upstream files (`proto_as_net.py`, `as_tom_sim_dataset.py`, `proto_as_sim_former.py`, `as_tom_sim_env.py`, `engine.py`, `AS_Tom_DDQN_agent.py`, `DDQN_agent.py`, `utils.py`, `proto_as_sim_former.pth`) | PASS |
| Official Repo (`upstream-repo/`) & Exact `head_sha` | `git rev-parse HEAD` == `23cef2330859f0871284d0b46dd4a7b0bf69974d` (`https://github.com/armin-saadat/precise-as`) | PASS |
| Substantive Critical-Path Integration | `environment/afa/environment.py` is byte-for-byte identical to `upstream-repo/afa/environments/environment.py`; `environment/afa/reader.py` preserves the upstream 6-layer, 8-head `ProtoASSimFormer` (`StudyReader`, `PreNorm`, `FeedForward`, `Attention`, `Transformer`, `ACTION_2_VIDEO_IDX`); `environment/afa/frozen.npy` (SHA-256 `5f5d5fa7...`) contains the exact frozen float32 weights from `upstream-repo/afa/classifiers/checkpoints/proto_as_sim_former.pth` (SHA-256 `04f7de7e...`). Role B proved `c2_standalone_bypass == 0.0` (fails forward hooks `>= 625`, perturbed head bias instance, and all 12 logit checks). | PASS |

---

## 2. Day-1 Anonymity & Container Hygiene Audit (PASS)

- **Zero Provenance Leaks**: Full recursive case-insensitive grep over `tasks/bme-209-miccai-precise-as-personalized-rei/` (`instruction.md`, `environment/**`, `tests/**`, `solution/**`, `task.toml`) and `strings environment/afa/frozen.npy` returned **zero** occurrences of paper title, author names (`Saadat`, `Hashemi`, `Vaseli`, `Luong`, `Van de Panne`, `Tsang`, `Abolmaesumi`), venue (`MICCAI`), `PRECISE-AS`, DOI, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
- **Zero Local/Infra/Mirror Leaks**: Recursive grep confirmed **zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Dockerfile Hygiene**: `FROM bmebench-base-physics-robotics:arm64`, default root user, thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), `PYTHONDONTWRITEBYTECODE=1`, 100% offline deterministic (`replay_diffs <= 1e-12`), peak RSS `749.0 MiB <= 3072 MiB`.

---

## 3. Real-BME-Systems Authenticity Audit (PASS)

- Executes authentic biomedical engineering inference and sequential acquisition-control physics grounded directly in the upstream 4-view, 40-prototype echocardiography Transformer (`StudyReader` + frozen trained checkpoint weights) and active acquisition `Environment`.
- Couples frozen multi-view neural readout with:
  1. Continuous latent patient motion susceptibility $z \in [0, 1]$ with population- and grade-dependent tilted density $1 + \text{tilt}[g,y,w](2z - 1)$,
  2. Quadratic Bernstein contact-slip dynamics coupled to lumped probe and dual-site cooling-burst acoustic load (`H`, `L[1]`, `L[2]`, exponential decay `tau`),
  3. Shared-mode emission and anatomical window drift transitions across PLAX/PSAX planes,
  4. Serial feature processor queueing with concurrent scanning, partial observability (including zero-lag jobs queued behind earlier pending work), and irreversible scan termination prior to post-drain disposition,
  5. Semi-infinite worst-case-$z$ posterior diagnostic release safety bounds across all $z \in [0, 1]$ and all $g \in \{0, 1, 2\}$,
  6. Multi-population minimax optimization across 4 clinical service KPIs (released ordinal MAE, released significant-AS miss rate, referral rate, overtime-weighted turnaround).
- Not an offline stdin/stdout JSONL puzzle and not a generic black-box `model.fit()` wrapper.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **No Algorithm-Recipe Leakage**: `environment/CONTRACT.md` specifies exact dynamics, interfaces, invariants, tolerances, and service limits without leaking solution methods (does not reveal Bernstein polynomial multiplication, de Casteljau subdivision, Gauss-Legendre quadrature, Chebyshev-Lobatto root-finding, sequence-form LP, or Dinkelbach fractional minimax column generation).
- **100% Contract Fairness**: Every verifier assertion in `tests/candidate_worker.py`, `tests/ref_engine.py`, and `tests/run_verifier.py` maps 1-to-1 to explicit statements in `instruction.md` and `environment/CONTRACT.md` (all tolerances `5e-5`, `1e-13 + 1e-7*|ref|`, `1e-9`, `1e-10`, `1e-12`, exact `0.0` forbidden actions, strict positivity of $P_g(A)$ and $P_g(A, Y=2)$, unrounded caps `1.000` / `1.018`).
- **Oracle Headroom & Clean Solution**:
  - `solution/solve.sh` copies only `study.py` and `exam.py` into `/workspace/afa/`; zero cheating, zero `/tests/` access, zero hardcoded profiles.
  - Continuous headroom across all 4 aggregate columns: **19.09%–24.89%** (`0.7511–0.8091` vs `1.000`).
  - Continuous headroom across all 6 two-profile regimes: **20.44%–20.55%** (`0.8088–0.8099` vs `1.018`).
  - Runtime headroom: `9.03 s / 600 s` (**66.4×**), worker wall `3.70 s / 540 s` (**145.9×**).
- **Verified Wrong-Control Discrimination (`b-controls/logs/`, 7 / 7 Failed `0.0`)**:
  - `c1_nop`: `0.0` (`3/4`, clean `NotImplementedError`)
  - `c2_standalone_bypass`: `0.0` (`74/88`, fails 7 families: forward hooks `0 < 625`, perturbed head bias, all 12 logit checks)
  - `c3_decoupled_static`: `0.0` (`60/88`, fails 7 families)
  - `c4_strong_tuned_det_dp` (competent baseline #1: exact Reader/joint/Chebyshev $z$-safety/causal tree + 35-iter MW-tuned deterministic Bellman DP): `0.0` (`76/88`, fails **6/6 regimes** + Col 0 mean `1.161`)
  - `c5_strong_uniform_avg_lp` (competent baseline #2: exact causal randomized LP optimizing uniform avg over $g$): `0.0` (`75/88`, fails **5/6 regimes** + Col 0 `1.314`, Col 1 `1.233`)
  - `c6_strong_endpoint_z_lp` (competent baseline #3: exact causal minimax LP checking endpoints $z \in \{0, 1\}$ only): `0.0` (`86/88`, caught on Regime 3 interior-$z$ safety traps P06 & P07)
  - `c7_r0_strategy_replay` (Round 0 winning strategy replay): `0.0` (`64/88`, fails 6/6 regimes on all 12 joint audits and all 12 causal/safety checks)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

- **Oracle Trial** (`synth/b-verify-jobs/bme-209-miccai-precise-as-personalized-rei-oracle/bme-209-miccai-precise-as-person__rKH9iK6/`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `88 / 88` passed across all 8 families (`integrity_and_interface`: 12/12, 6 regimes × 12/12, `aggregate_service_limits`: 4/4); `worker_wall_sec = 3.70 s`, `total_verifier_sec = 9.03 s`, `worker_peak_rss_mib = 749.0 MiB`.
- **NOP Trial** (`synth/b-verify-jobs/bme-209-miccai-precise-as-personalized-rei-nop/bme-209-miccai-precise-as-person__y7cJ3zN/`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `3 / 4` passed, clean `NotImplementedError: ordered evidence after window drift`.

---

## 6. Independent Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **`attention_mask(mask_idx)` (`tests/candidate_worker.py` & `tests/ref_engine.py`)**: Present queries attend iff key is present (with CLS index 0 always present); absent queries enable all keys (`row_mask | ~col_mask`). Matches `CONTRACT.md` and upstream `proto_as_sim_former.py` verbatim.
2. **Serial Processor Queueing & Zero-Lag Dependency (`tests/ref_engine.py` & `tests/hidden_profiles.py`)**: `F_job = max(F_prev, t_new) + lag[j]` for `k != 4` (unchanged for `k == 4`), availability tested via `step_finish <= t_cur + 1e-9`. Correctly models zero-lag jobs (`lag = [14.2, 0.0, 14.2, 0.0]` in P03) queueing behind prior pending jobs. Matches `CONTRACT.md` verbatim.
3. **Exact Polynomial Integration & Semi-Infinite Worst-Case-$z$ Safety (`tests/ref_engine.py`)**: Degree-1 initial density × up to 4 quadratic slip factors gives polynomial degree $\le 9$ in $z$. 8-point Gauss-Legendre integration is exact for degree $\le 15$; 10-point Chebyshev-Lobatto recovers exact degree-9 coefficients; checking critical points of $c(z) = N(z) - \tau D(z)$ via `chebroots(chebder(c))` plus endpoints $z \in \{0, 1\}$ is algebraically equivalent to testing $\max_{z \in [0,1]} N(z)/D(z) > \tau$ since $D(z) > 0$. Cross-verified independently against `solution/exam.py`'s Bernstein de Casteljau subdivision (`88/88` pass, 0 discrepancies).
4. **Profile Contract Guarantees (`tests/hidden_profiles.py`)**: Confirmed all 12 profiles satisfy `seconds[d,p,j,0:3]` and `energy[j,0:3]` invariance across $k \in \{0,1,2\}$, `bank[:,4,:] == 0.5` with no usable all-0.5 rows, strictly positive normalized probability tables, `|tilt| < 1`, `strain in [0,1]`, and immutable SHA-256 hashes matching `tests/run_verifier.py`.
5. **Executable Permissions**: Confirmed `+x` on both `tests/test.sh` and `solution/solve.sh`.
