# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-351-npjdigitalme-scaling-recurrence-aw`

- **Task ID**: `bme-351-npjdigitalme-scaling-recurrence-aw` (`T11_BHI`, stack `neuro-signal`)
- **Verdict**: `needs_b_repair` (Role A artifacts are clean and verified; Role B crashed 3 times on HTTP 429 / OAuth EOF and produced zero verification artifacts)
- **Audit Score**: `58 / 100` (blocked solely on missing Role B adversarial verifier hardening, `results.json` reporting, independent wrong-control receipts, and native Harbor 0.28.0 `oracle`/`nop` receipts)

---

## 1. Strict 2025–2026 Paper & Official Repo Verification — PASS (Role A Clean)

- **Bibliographic Grounding**: `seed_spec.json` specifies `pub_year = 2026`, venue `npj Digital Medicine`, DOI `10.1038/s41746-026-03386-8`, arXiv `2603.24562v3`, title *"Scaling Recurrence-aware Foundation Models for Clinical Records via Next-Visit Prediction"*.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-351-npjdigitalme-scaling-recurrence-aw/paper.pdf`: valid PDF 1.7 (`1.8 MiB`, 43 pages, symlink to prefetched original).
  - `authoring/bme-351-npjdigitalme-scaling-recurrence-aw/paper.txt`: `151,890` characters (`>= 14,000` chars).
- **Official Upstream Repository**:
  - `authoring/bme-351-npjdigitalme-scaling-recurrence-aw/upstream-repo/`: verified `git rev-parse HEAD` = `e93ec49dd215b38eb0a2453a11b856534aa4bb93` matching `seed_spec.json`, remote `https://github.com/xgao0o/raven`.
- **Provenance Mapping (`PROVENANCE.md`) & Critical-Path Source Integration**:
  - Verified line-by-line against `upstream-repo/`:
    - `raven/dataset.py` L120–137 (`UnifiedSeqEHRDataset._compute_temporal_weights`) and L257–260 (`_create_attention_matrix`) -> verbatim in `tasks/.../environment/dataset.py`.
    - `raven/model.py` (`LayerNorm`, `CausalSelfAttention`, `MLP`, `Block`, `GPTConfig`, `GPT`) + rotary day embedding (`rotate_half`, `RotaryEmbedding`) + `data_processing/condition_helper.py` L297–312 (`aggregate_logits`) -> integrated in `tasks/.../environment/model.py` with frozen `params.txt` (6,816 finite float32 parameters).
  - Critical execution path: `environment/Dockerfile` freezes `/opt/clinical/{model.py,dataset.py,params.txt,run.py}` at build time; `tests/grade.py` executes `/opt/clinical/run.py` against `/workspace/{dataset.py,model.py}` and evaluates `repeat` via `/opt/clinical/model.py:UnifiedSeqEHRDataset._compute_temporal_weights` and `score` via `/opt/clinical/model.py:forecast` (full Transformer forward pass with day RoPE, visit-causal mask, tied head, and summed-logit sigmoid pooling).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS (Role A Clean)

- Full recursive grep across `tasks/bme-351-npjdigitalme-scaling-recurrence-aw/` confirmed:
  - **Zero** paper title, individual author names, venue, DOI, arXiv/bioRxiv ID, or GitHub/GitLab URL leaks in `instruction.md`, `environment/**`, `solution/**`, `tests/**`, or `task.toml`.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/LICENSE` retains verbatim MIT collective notice `Copyright (c) 2026 The RAVEN authors` (no individual authors, URLs, or citations; consistent with approved peer tasks).
  - `task.toml` has `author_name = "BME-Bench"` and no `[verifier.environment]`.
  - All `PUBLIC-HANDOFF.md` SHA-256 checksums match current files in `tasks/bme-351-npjdigitalme-scaling-recurrence-aw/`.

---

## 3. Real-BME-Systems Authenticity & Resource Envelope — PASS (Role A Clean)

- **Authentic BME Computation**: Longitudinal EHR chart reconciliation under multi-lot affine analyzer drift, cross-channel interference, damaged QC standards, missing channels/panels, persistent multisystem acute stress mimics, and observed-claim carry-forward, jointly evaluated on onset dating, cumulative chart fidelity, recurrence-weighted positive visit supervision, and frozen visit-causal Transformer complication forecasts at 2-year (`+730d`) and 5-year (`+1825d`) horizons. Not a JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Resources**: `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU env vars (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically (~11–12 s and ~0.77 GiB peak memory in Role A's `dev1.log`/`fresh1.log`, well within `<= 3 GiB` RAM and `600 s` timeout).

---

## 4. Fairness, Anti-Shortcut & Ground-Truth Spot-Check — PASS (Role A Clean; Verifier Hardening Needed in Role B)

- **Contract Parity**: Independent containerized spot-check inside `bmebench-base-neuro-signal:arm64` verified:
  - All 12 hidden sites from `tests/phantom.py:cohort(317091, site)` satisfy `CONTRACT.md`: `N=5120`, `T=9`, exact `int64`/`float64` dtypes, zero-dim scalars for `persist`/`copy`, finite values on all non-`lab` fields, strictly increasing `day` gaps in `[16, 60]`, valid `tier in [0,2]` and `lot in [0, L-1]`, non-empty active and inactive strata.
  - All 5 metrics (`late`, `early`, `dating`, `repeat`, `score`) and pooled/per-site ceilings in `tests/grade.py` match `environment/CONTRACT.md` exactly with inclusive `<=` comparisons and zero rounding.
  - Direct vs deduplicated `forecast()` equivalence in `tests/grade.py`: `max_diff = 4.470e-08`.
  - Manual recurrence target check (`max(0.1, 0.5^c)` on active visits, `0` on inactive visits) matched `UnifiedSeqEHRDataset._compute_temporal_weights` identically.
- **Oracle Headroom & Clean Reference Solution**:
  - `solution/solve.sh` only injects `infer.py` / `reduce.py` into the two authorized method stubs and does not read `/tests/`.
  - Role A's logs show `15.89%–20.65%` headroom on dev seed `317091` and `16.34%–21.46%` on fresh seed `741328099` across all 10 pooled and worst-site locks, and Role A's controls (`nop`, `standalone_bypass`, `decoupled_or_static`, `strong_competent_baseline`, `joint_median`) all fail `0.0`.

---

## 5. Role B Adversarial Verification & Native Harbor 0.28.0 Receipts — FAIL (Hard Blocker -> `needs_b_repair`)

Inspection of `/data/shared/benchmarks/bme-bench/synth/logs/bme-351-npjdigitalme-scaling-recurrence-aw-B-*.{stderr.log,events.jsonl}` confirmed that Role B crashed on all 3 attempts (`20261231T130925Z` HTTP 429 `RESOURCE_EXHAUSTED`, `20261231T131009Z` HTTP 429 `RESOURCE_EXHAUSTED`, `20261231T131052Z` OAuth `EOF`) with `0` completed turns. Consequently:

1. **Missing Role B Report & Status**: `authoring/bme-351-npjdigitalme-scaling-recurrence-aw/B-REPORT.md` and `B-STATUS.json` do not exist.
2. **Missing Native Harbor 0.28.0 Receipts**: `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-351-npjdigitalme-scaling-recurrence-aw-oracle` and `bme-351-npjdigitalme-scaling-recurrence-aw-nop` do not exist. Neither `oracle == 1.0` nor `nop == 0.0` (with `exception_info: null`) has been verified under Harbor 0.28.0.
3. **Missing `/logs/verifier/results.json`**: `tasks/bme-351-npjdigitalme-scaling-recurrence-aw/tests/test.sh` writes only `/logs/verifier/reward.txt` and does not emit structured `/logs/verifier/results.json` documenting full hidden-suite execution (site-level metrics, pooled metrics, invariant checks, and counts).
4. **Missing Role B Verifier Hardening & Anti-Bypass Checks**: `tests/grade.py` currently invokes all 12 sites in one subprocess (`python3 /opt/clinical/run.py panel0.npz ... panel11.npz`) without verifying:
   - deployment-boundary integrity (that `/workspace/dataset.py`, `/workspace/model.py`, `/workspace/params.txt`, and `/workspace/run.py` did not tamper with immutable visit operators, frozen weights, or the runner, and that both `UnifiedSeqEHRDataset.reconcile` and `GPT.scenarios` genuinely participate);
   - cross-site isolation / statelessness (an agent could accumulate state across sites in module globals or inspect sibling `panel*.npz` files in the shared temp directory);
   - deterministic repeatability and resource compliance (`<= 3 GiB`).
5. **Missing Independent Role B Wrong-Control Matrix**: Role B has not independently verified `nop`, `standalone_bypass`, `decoupled`, and a competent heuristic baseline against the final hardened `/tests/test.sh` across hidden regimes.

---

## Required Role B Actions

1. Harden `tests/test.sh` and `tests/grade.py` (without changing `CONTRACT.md` requirements or fair thresholds) to:
   - emit structured `/logs/verifier/results.json` alongside `/logs/verifier/reward.txt` (including fallback failure JSON on errors);
   - enforce deployment-boundary integrity (immutable operators/params/runner check and two-stage participation), cross-site isolation (e.g., per-site isolated subprocess or clean temp directory), determinism, and memory/runtime checks.
2. Independently run and record wrong-control discrimination (`nop`, `standalone_bypass`, decoupled/static, and at least one genuinely competent heuristic baseline failing `0.0` across `>= 3` hidden regimes).
3. Run native Harbor 0.28.0 verification for `oracle` (`reward == 1.0`, `exception_info: null`) and `nop` (`reward == 0.0`, `exception_info: null`) into `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-351-npjdigitalme-scaling-recurrence-aw-{oracle,nop}`.
4. Write `authoring/bme-351-npjdigitalme-scaling-recurrence-aw/B-REPORT.md` and `B-STATUS.json`.
