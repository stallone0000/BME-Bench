# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

- **Task ID**: `bme-176-iclr-autoregressive-visual-decodin` (Theme `T07_NRE`, Stack `neuro-signal`)
- **Platform**: DGX Spark (`linux/arm64`, Docker + Harbor `0.28.0`)
- **Verdict**: **`ready_for_luna`** — **Score: `96 / 100`** (0 blocking defects)

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

| Check | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026`, `venue = "ICLR"`, `paper_url = "https://arxiv.org/pdf/2602.22555v2.pdf"`. |
| `paper.pdf` exists & valid PDF | PASS | `authoring/bme-176-iclr-autoregressive-visual-decodin/paper.pdf` resolves to a valid `PDF document, version 1.7, 9 page(s)`. |
| `paper.txt` exists & `>= 14,000` chars | PASS | `authoring/bme-176-iclr-autoregressive-visual-decodin/paper.txt` is `60,232` bytes (`4.3×` minimum threshold). |
| `PROVENANCE.md` section-to-code mapping | PASS | Maps §§2.1–2.3, Eq. (1)–(8), Fig. 2, Fig. 4, §§3.1–3.6, and Appendices B–E directly to upstream repo files (`models/var_eeg.py`, `models/basic_var.py`, `models/quant.py`, `models/helpers.py`, `models/labram.py`, `loss.py`, `eeg_data/preprocess_utils.py`), with exact 1-based line extraction ranges and transparent Round-1 adaptation notes. |
| `upstream-repo/` exists & exact `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` = `3be06a90ae69932c203bf4ae45d90803d8e752ed` (exact match to `seed_spec.json` and `PROVENANCE.md`). |
| Substantive source-code integration on critical path | PASS | Four vendored upstream modules (`models/var_eeg.py`: 84.4% exact substantive line match, `models/basic_var.py`: 90.4%, `models/quant.py`: 87.6%, `models/helpers.py`: 84.2%) are actively executed on every `VAREEG.render` call, verified via PyTorch forward hooks on all `AdaLNSelfAttn` blocks, method wrappers on `VectorQuantizer2.get_next_autoregressive_input`/`embed_to_fhat`, masked forward consistency (`<= 0.0002`), and a perturbed `head.bias` sensitivity check (`max_abs_delta > 0.1`). Role B proved `ctrl2_standalone_bypass = 0.0` (`37/93`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Public task files scanned**: all 13 public files under `tasks/bme-176-iclr-autoregressive-visual-decodin/` (`task.toml`, `instruction.md`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/calibration.py`, `environment/inverse.py`, `environment/smoke.py`, `environment/instrument.npy`, and `environment/models/*.py`).
- **Provenance leak scan**: Zero matches for paper title (`Autoregressive Visual Decoding`), authors (`Sicheng`, `Hongwang`, `Shan Yu`, `Qiwei`), venue (`ICLR`, `NeurIPS`, `ICML`, `CVPR`, `OpenReview`), arXiv/bioRxiv IDs (`2602.22555`), DOI, GitHub/GitLab URLs (`ddicee`, `avde`), `LaBraM`, or `THINGS-EEG`.
- **Host/environment/mirror leak scan**: Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Binary asset check (`instrument.npy`)**: Verified clean NumPy v1.0 header `{'descr': '<f4', 'fortran_order': False, 'shape': (76049,)}` and exact byte size `304,324 = 128 + 76,049 × 4` with no embedded provenance strings.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, and no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Domain computation**: Authentic biomedical RSVP-EEG visual decoding problem grounded in the upstream multiscale autoregressive `VAREEG` transformer (`AdaLNSelfAttn`, `AdaLNBeforeHead`, `VectorQuantizer2`). Couples 200 Hz 12-lead scalp volume-conduction AR(1) background noise, 29 physiological/environmental nuisance modes (polynomial drift, DC offsets, frontal EOG blinks/saccades, theta/alpha/beta oscillations, 50/60 Hz line noise, EMG), overlapping 1-second evoked VEP & P300 attention potentials, display contrast polarity reversals, decaying flash-to-flash neural adaptation (`depth`, `decay`), rotating lead dropout (`live`), variable per-run/per-lead gains, dual recurring target+foil visual latents $(e, f)$, 30-state lumpable `pair_transition` Markov scheduling, irrevocable early (`seen=4`) and final (`seen=6`) release deadlines, and deterministic soft-token barycenter multiscale rendering.
- **Not a toy/wrapper**: Clearly NOT an offline stdin/stdout JSONL puzzle and NOT a black-box `model.fit()` wrapper.
- **Container & resource compliance**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, preserves default root user, sets single-threaded numerical env vars (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), runs 100% offline deterministically on CPU (`gpus = 0`), with Harbor oracle peak RSS `1514.29 MiB <= 3072 MiB` (`3 GiB`) and runtime `59.25 s` (`10.1×` margin under `600 s`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Discrimination

- **Anti-shortcut**: Exact inference spans $30^6 = 729{,}000{,}000$ ordered target/foil histories coupled through 16D continuous Gaussian posteriors $(e, f)$ with overlapping evoked responses, AR(1) spatiotemporal whitening, 29-mode nuisance marginalization, and neural adaptation. It is neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem. `CONTRACT.md` specifies the physical generative law, interfaces, and metrics cleanly without leaking any closed-form inference algorithm.
- **Oracle solution integrity**: `solution/solve.sh` only copies `solution/inverse.py` and appends `solution/render.py` below `# Extension point.` in `models/var_eeg.py`. Neither file reads `/tests/`, accesses hidden labels/seeds, or violates submission boundaries.
- **Wrong-control discrimination (Role B `b-controls/r1_out/summary.json`)**: All **6/6** wrong controls fail with `reward = 0.0` across `>= 7/10` hidden families (all 6 hidden regimes + pooled):
  - `ctrl1_nop`: `0.0` (`11/85`).
  - `ctrl2_standalone_bypass`: `0.0` (`37/93`, blocked by block/quantizer hooks, masked consistency, and perturbed-head check).
  - `ctrl3_decoupled_attention_hmm`: `0.0` (`63/93`, fails 5/6 pooled SLAs and all 6 regimes).
  - `ctrl4_round0_target_only_vb` (Round-0 winning strategy generalized to Round 1): `0.0` (`71/93`, fails 5/6 pooled SLAs and all 6 regimes).
  - `ctrl5_strong_att_pair_vb` (ultra-strong full-physics 30-state Pair-VB with AR(1), Woodbury nuisance, polarity, adaptation, attention, both `e` and `f`, and `tr(J Sigma)`): `0.0` (`85/93`, fails `event_log_loss` in all 6 regimes + pooled `1.1797 > 0.592`, plus `root_brier` in R5).
  - `ctrl6_strong_no_adapt_pair_vb`: `0.0` (`56/93`, fails 6/6 pooled SLAs and all 6 regimes).

---

## 5. Verification of Role B's Native Harbor 0.28.0 Receipts

Directly inspected actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle job (`bme-176-iclr-autoregressive-visual-decodin-oracle/bme-176-iclr-autoregressive-visu__3MxHmja`)**:
  - Timestamp `2026-12-30T13:59:35` – `14:00:57` (after final `tests/verify.py` mtime `13:59:22`).
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `93/93` passed across all 10 families (`submission_boundary` 9/9, `render_contract` 8/8, `interface_edge_probes` 14/14, 6 regimes × 9/9, `pooled_sla_and_resources` 8/8), `elapsed_sec = 59.249`, `peak_rss_mib = 1514.29`.
  - Pooled oracle headroom vs `CONTRACT.md` ceilings: `initial_coordinates` `23.1%` (`0.5905 <= 0.768`), `final_coordinates` `29.4%` (`0.4243 <= 0.601`), `root_brier` `26.2%` (`0.4519 <= 0.612`), `event_log_loss` `30.6%` (`0.4110 <= 0.592`), `contrast` `25.7%` (`0.2726 <= 0.367`), `localized_contrast` `16.6%` (`0.3335 <= 0.400`). All 6 continuous metrics exceed the `>= 15%` fair oracle headroom requirement.
- **Nop job (`bme-176-iclr-autoregressive-visual-decodin-nop/bme-176-iclr-autoregressive-visu__y9Tieao`)**:
  - Timestamp `2026-12-30T14:01:02` – `14:01:37`.
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `11/85` passed (`9/9` submission boundary + `2/8` hygiene/RSS, `0` on render, edge probes, and all 6 regimes), `elapsed_sec = 15.185`, `peak_rss_mib = 1405.98`.

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs `CONTRACT.md`

1. **AR(1) noise stationarity, adaptation, polarity, and lead dropout (`tests/verify.py` L563–L637 vs `CONTRACT.md` "Phantom law")**:
   - Exact match: `v[j] = polarity[r,j] * x[j]`, `d_eff[j] = v[j] - depth * b[j]`, `b[j+1] = decay * b[j] + v[j]` from `b[0]=0`, attention added only at `Z[r]` unmodulated by polarity/adaptation, `gain[r]` scales signal+attention before additive nuisance and noise, stationary AR(1) initializes `eps_0 ~ N(0, cov / (1 - rho^2))` with `rho=0` guarded, `float32` quantization precedes lead dropout zeroing.
2. **30-state `pair_transition` ordering and lumpability (`tests/verify.py` L46–L49, L495–L555 vs `CONTRACT.md`)**:
   - Exact match: lexicographic `(j, k)` with `j != k`, initial pair mass `initial[j] / 5`, strict assertion `< 1e-12` that marginalizing over new foil `k' != l` equals `transition[r, j, l]` for every `(j, k)` and `l`.
3. **Masked `forward` consistency & perturbed `head.bias` check (`tests/verify.py` L192–L266, L929–L946 vs `CONTRACT.md`)**:
   - Exact match: area interpolation of preceding submitted cumulative maps to `(pn_next, pn_next)`, concatenated in increasing level order, full softmax barycenter over `q.embedding.weight`, `q.embed_to_fhat(ms_h, all_to_max_scale=True, last_one=False)`, `<= 0.0002` max abs tolerance, and `+torch.linspace(-15, 15, V)` head bias check (`delta > 0.1`).
   - *Minor non-blocking note*: `validate_render_call` checks `B in monitor.block_batch_sizes` to defeat dummy 1-sample hook calls. Because `VAREEG.forward` and `SelfAttention.kv_caching` are natively batched over `B <= 96`, any standard PyTorch implementation satisfies this naturally; still, summing batch sizes (`sum(bs) >= B`) would be equally anti-bypass if a solver ever chose internal micro-batching.
4. **All 6 binary grading metrics & ceilings (`tests/verify.py` L51–L66, L1120–L1157 vs `CONTRACT.md` "Binary grading")**:
   - Exact match: float64 arithmetic, unrenormalized `P`, `A_t = sum_j P_t[0,j] M_t[j]`, equal deadline weighting on `t in {4, 6}` for Root Brier and Event log loss (`max(1e-12, P_t[r, Z[r]])`), `V[j]` clipped to `[-1, 1]`, pixelwise squared error for Contrast and Localized Contrast, arithmetic mean across the 6 regimes *after* square roots, and identical regime/pooled ceilings with `<=` comparison.

---

## 7. Final Decision

Zero blocking defects. All authenticity, paper/repo provenance, anonymity, fairness, anti-shortcut, Harbor `0.28.0` (`oracle=1.0`, `nop=0.0`), and wrong-control discrimination gates pass cleanly. Approved as **`ready_for_luna`** with score **`96 / 100`**.
