# Role C audit: bme-329-miccai-echotracker2-enhancing-myoc (Round 0)

**Verdict: `needs_b_repair`. Score 72/100.**

I found no defects in Role A's task. It is authentic, anonymous and fair. My own Harbor 0.28.0 runs gave oracle 1.0 and nop 0.0. The verdict is a rejection because the Role B stage never ran. There is no `B-REPORT.md`, no `B-STATUS.json` and no `synth/b-verify-jobs/bme-329-*` receipts. Every Role B session for this task failed:

| Session | Result |
|---|---|
| `B-20261231T122318Z` | Stopped by `RESOURCE_EXHAUSTED (429)` partway through calibrating its baselines. It wrote no files. |
| `B-20261231T124122Z`, `…124211Z` | Failed with 429 errors and used 0 tokens. |
| `B-20261231T124301Z` | "run ended with no output", 0 tokens. |
| `C-review-20261231T124349Z` | 429 error, 0 tokens. |

The gate ledger still moved the task to `PENDING_C` after that 9-second, empty Role B run. Item 3 of the checklist requires Role B's report to prove nop = 0, bypass = 0 and that a competent baseline fails across at least 3 regimes. Without that independent evidence the task cannot move to `ready_for_luna`.

---

## 1. Paper and repository grounding: PASS
| Check | Evidence |
|---|---|
| `pub_year` | 2026 (seed_spec.json) |
| `paper.txt` | 25,826 chars (at least 14,000 required), symlink to prefetched copy |
| `paper.pdf` | Valid PDF 1.7, 10 pages |
| `upstream-repo/` | `git log -1` gives `e6e6965a5cd52445597b51352d2addb748fb50c4`, matching `head_sha`. Working tree is clean. |
| PROVENANCE mapping | Spot-checked every function and line range it cites. All exist at those lines: `utils/utils_.py` `map_coordinates_2d` L21, `convert_grid_coordinates` L266, `sequence_loss` L350, `local_attn_mask` L12; `models/echotracker2.py` `get_query_features` L241, `estimate_trajectories` L496, `joint_refine` L626–717 (grid conversion, 9×9 ctx meshgrid, `map_coordinates_2d`, all-pairs einsum at L643–684); `models/blocks.py` `TransformerLayer` L105, `KNPTransformer` L159, `ExtraConvBlock_echo2` L180, `ResNet_echo2` L264; `demo1.py` `_compute_gls_curve` L46. |
| Upstream code on the critical path | `environment/operators.py` contains the upstream `map_coordinates_2d`, `convert_grid_coordinates` and `_compute_gls_curve` nearly verbatim, plus the 9×9 support sampling and correlation contraction from `joint_refine`. `estimate_trajectories` builds every observation the agent's code sees. The verifier computes GLS with upstream `_compute_gls_curve`. `judge.py` checks the engine's SHA-256 (`4371e090…`). A's `standalone_bypass` control scores 0.0. |

## 2. Anonymity: PASS
- I grepped the whole of `tasks/bme-329-…/` (instruction, environment, tests, solution, task.toml). It has no paper title, author names, venue, DOI, arXiv ID, GitHub/GitLab URL, upstream project names, usernames, hostname, `labdata`, `/data/shared` or mirror URLs. The only URL is the CC BY-NC 4.0 licence link in `environment/NOTICE`, which is needed for licence compliance and does not identify the source.
- There is no task-root `README.md`.
- `task.toml` has `author_name = "BME-Bench"` and no `[verifier.environment]` section.

## 3. Real biomedical computation: PASS
- **Data:** the agent tracks myocardial material points through 128×128 B-mode cines of an echocardiography phantom (`tests/phantom.py`). The phantom models a U-shaped LV wall, delayed asymmetric contraction, regional loss of shortening, complex speckle with phase turnover, acoustic shadowing, probe drift and rotation, whole-frame coupling dropouts, log compression and noise.
- **Agent's job:** write an encoder that turns 4D local correlation volumes of shape (T,N,9,9,9,9) into tokens, and a joint spatiotemporal trajectory update. This matches the paper's CMDTop and joint refinement stages.
- **Scoring:** TAP-style 256-grid L1 and 1/2/4-pixel threshold errors, velocity fidelity, regional strain, GLS function and global strain rate. It is not a stdin/stdout JSONL puzzle or a `model.fit()` wrapper.
- **Dockerfile:** `FROM bmebench-base-physics-robotics:arm64`, default root user, thread variables pinned to 2, nothing downloaded. Runs CPU-only (`gpus = 0`); no compose file is needed.
- **Resources and determinism:** peak memory is about 0.75 GiB (A's cgroup `memory.peak` ≈ 750 MB). My Harbor oracle reproduced A's dev log bit for bit (pooled vector `[0.923350066, 0.148408928, 0.099298199, 1.470916218, 0.688767457, 2.25183362]`).

## 4. Anti-shortcut and fairness: PASS on A's side
- **No recipe leak:** `CONTRACT.md` fixes the interface, conventions, physical checks and metrics only. It gives no algorithm: no diagonal scoring, no subpixel peak fitting, no robust banded least squares.
- **Not trivially solvable:** the problem is a 48-clip, 12-regime tracking task with six coupled continuous metrics. The agent cannot self-certify an exact output.
- **`solve.sh`** only copies `encoder.py` and `tracker.py` into `/workspace`. It never reads `/tests`.
- **Ground truth isolation:** the worker process receives only video, query and q-frame over stdin. Ground truth stays in the judge process.

### Spot-check of the scoring code against CONTRACT.md
| Item | CONTRACT.md | Code (`tests/score.py`, `judge.py`) | Match |
|---|---|---|---|
| Regional strain | starts i = 0…N−6, five consecutive edges, frame-0 reference | `sum(d[:,i:i+26] for i in range(5))` with N = 31, so 26 starts; `length/length[:1]` | ✅ |
| Longitudinal function | H_j on edges 0–9, 10–19, 20–29; 0.25/0.25/0.50 weights; signed minima | `gls(p[:,start:start+11])` for start in 0, 10, 20; same weights; `.min()` | ✅ |
| Tolerance loss | e ≥ r counts as a miss, r ∈ {1,2,4}, query frame excluded | `(e[...,None] >= [1,2,4]).mean()` with the q mask | ✅ |
| Strain-rate | (T−1)·RMS(Δd) | `(len(p)-1)*rms(np.diff(g-h))` | ✅ |
| Physical checks | ratio in [0.48, 1.85], projection ≥ 0.42, jump ≤ 7 | `bounds` / `safe` | ✅ |
| Joint checks | sqrt((R/3.8)²+(F/2.75)²+(V/0.22)²) ≤ 1 and sqrt(0.65(V/0.14)²+0.35(A/3.8)²) ≤ 1 | identical in `judge.py` | ✅ |
| Feature/coordinate map | (p+0.5)/2^l − 0.5, zero padding, normalize, z-score with variance + 36 | `convert_grid_coordinates(points+.5, …)` then `grid_sample(align_corners=False, zeros)` | ✅ |

### Oracle headroom against the ceilings
| Scope | Headroom |
|---|---|
| Hidden dev suite, six pooled metrics | 15.5–19.8% |
| Hidden dev suite, five worst-regime checks | 16.6–18.9% |
| A's held-out stress batches 6 and 7 | 16.4–28.7% |

Every value is at least 15%. Verify time is about 47 s against a 600 s timeout (about 12.8×), so host load will not cause flaky failures.

### A's own wrong controls (dev suite, final judge)
| Control | Reward | Notes |
|---|---:|---|
| nop | 0.0 | pooled position 13.99 |
| standalone_bypass | 0.0 | — |
| decoupled_or_static | 0.0 | physical checks fail |
| multiscale_integrator | 0.0 | pooled position 3.52 |
| strong_competent_baseline (same encoder, robust multiscale per-frame spatial smoothing) | 0.0 | fails **11 of 12 regimes**: velocity 0.143–0.182 against the 0.140 ceiling, joint rate 1.03–1.28 against 1.0. Pooled velocity 0.1585 against 0.122, position 1.173 against 1.15, tolerance 0.2165 against 0.185. |

This evidence is convincing. However, Role A wrote it. Role B has not independently reproduced it or added its own baselines.

## 5. Harbor 0.28.0 receipts
**Role B's receipts are missing.** Because of that, and as the brief allows, I ran native Harbor myself into a separate C directory so they are not mistaken for B's receipts:

| Job | `reward.txt` | `exception_info` | Runtime | Hidden suite |
|---|---:|---|---:|---|
| `synth/c-verify-jobs/bme-329-miccai-echotracker2-enhancing-myoc-C-oracle` | **1.0** | null | 1 m 11 s (verify 46.79 s) | all 12 regimes, `failed []`, all physically safe |
| `synth/c-verify-jobs/bme-329-miccai-echotracker2-enhancing-myoc-C-nop` | **0.0** | null | 1 m 01 s (verify 37.6 s) | 12/12 regimes fail checks 1–5 |

## 6. Advisories (not counted as defects)
1. **Verify-time read of `/tests`.** At verify time the agent's code runs while `/tests/judge.py` (which holds `SEED`) and `phantom.py` are on disk. A submission written in advance to look for them could regenerate the ground truth. The contract forbids this but nothing enforces it. Role B could run the worker as an unprivileged user, or `chmod 700 /tests` before starting the worker.
2. **Hidden seed reuse.** The hidden suite seed (`SEED = 317456`) equals A's development seeds, so the oracle was tuned on the hidden set. Held-out batches show the same 16–29% headroom, so the impact is small. Role B may still want a fresh hidden seed.
3. **Memory limit.** `task.toml` sets `memory_mb = 4096` while the contract promises 3 GiB. Actual peak is about 0.75 GiB. Consider setting 3072 to match the policy.

## 7. What Role B needs to do
1. Write `B-REPORT.md` and `B-STATUS.json` for this task.
2. Run native Harbor 0.28.0 oracle and nop into `synth/b-verify-jobs/bme-329-miccai-echotracker2-enhancing-myoc-{oracle,nop}`.
3. Independently design and run at least one genuinely competent heuristic baseline, other than A's, that fails with reward 0.0 across at least 3 hidden regimes. Also confirm `standalone-bypass = 0.0`.
4. Optionally address advisories 1–3.

## Score breakdown
| Area | Points |
|---|---:|
| Paper and repository grounding | 15/15 |
| Anonymity | 15/15 |
| Real-systems authenticity | 15/15 |
| Fairness and contract consistency | 13/15 |
| Anti-shortcut (A's evidence) | 9/15 |
| Role B independent verification and receipts | 0/15 |
| Determinism and resources | 5/10 |
| **Total** | **72/100** |

The independent-verification area scores zero because Role B produced nothing, and that sets the overall verdict.
