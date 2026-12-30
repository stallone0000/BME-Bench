# Role C independent audit

**ready_for_luna · 100/100 · zero defects**

Task `bme-115-ieeejbhi-dbconformer-dual-branch-c` · T07_NRE · neuro-signal

## 1. Full text and official source — pass

- The seed records 2025. The local paper links resolve. PDF metadata and full extraction confirm a readable 14-page PDF 1.4 and 71,362 characters of text. The title and authors match the seed and provenance. The September 2025 manuscript links directly to wzwvv/DBConformer at paper.txt lines 40 and 1135. The repository cites the 2026 print issue.
- The clean checkout's origin matches that link and HEAD equals the seed's `02cf63206087045c5cd0e8fa882831102e6fd01b`.
- PROVENANCE.md connects III.B equations 1–2 to utils/alg_utils.py and III.C equations 3–15 to models/DBConformer.py. Syntax-tree comparisons matched EA_online and nine model classes including both patch embeddings, the transformer encoder and classification head. The adapted stem and attention feed the actual temporal and electrode branches. The benchmark adds a phantom, calibrated weights, contact recovery and diagonal loading.
- The worker traces the covariance update and six graph calls, checks calibrated state and module identity, and the parent independently replays both inputs with tests/frozen.py. That file matches the public blocks.py byte for byte. The standalone control failed the Backbone assertion in b-controls/controls.log.

## 2. Anonymity and packaging — pass

- Scanned the whole task including calibration.bin, solution and tests for the paper identifiers, authors, venue, repository references, local names, host, group, shared path and mirror strings. No prohibited hits. The sole web link is the generic PolyForm license. There is no task-root README.
- task.toml gives BME-Bench as author and has no verifier environment override. All ten public handoff hashes and all six frozen verifier hashes matched.

## 3. Biomedical computation and execution — pass

- The 20-channel, 256 Hz phantom combines changing motor rhythms and rebound with correlated witnesses, pilot modulation, gain drift, bursts, saturation and missing samples. The oracle uses robust joint estimation, spatial and spectral projection, iterative linear solves and chronological whitening. It edits only the two workspace modules and reads no tests. Frozen inference measures temporal states, electrode weighting and decisions. The pipe transports one window at a time to a fresh worker per session.
- Docker inspection confirmed ARM64 and default root for bmebench-base-neuro-signal:arm64. The Dockerfile copies local assets and limits numerical threads. CPU inference needs no GPU or compose override. No runtime network dependency was found.
- The manifest allocates 4096 MiB. The contract and grader impose a separate 3 GiB usage limit. Native sampled parent-plus-worker RSS peaked at 1,261,793,280 bytes with zero GPU use. Sampling is approximate. Role B's offline 3 GiB repeat reproduced all 444 case records exactly. The 540 s guard sits inside 600 s, with no speed-based score.

## 4. Contract and ground truth — pass

Checked instruction.md and CONTRACT.md against sessions.py, worker.py, grade.py and test.sh. The public acquisition equation, channel order, units, shapes, types, file edits, unchanged components, call counts, output tolerances, bounds and all twelve fidelity limits agree. The contract specifies the inverse problem without supplying a recovery algorithm. Unknown gains multiply unknown signals, and hidden clean targets determine fidelity.

1. **Support and gain.** At 256 Hz for 1024 samples the admitted 4–40 Hz band is bins 16–160 inclusive. The verifier clears 16:161 before testing the inverse residual, checks the spatial complement and projects gain with the basis pseudoinverse. All three use the stated 1e-6 bound.
2. **Online state.** The grader independently uses centered sample covariance with divisor 1023, includes the current window, adds identity after averaging and applies symmetric inverse-square-root whitening to the returned field. It checks z at 1e-6 and traces the required existing EA_online routine. The helper body is preserved apart from its docstring. The internal reference comparison uses atol 1e-8 and rtol 1e-10 for the prescribed recurrence.
3. **Fidelity and decision.** Erased-field energy uses only unavailable entries in both numerator and denominator. Electrode error squares half the L1 distance before aggregation. Each session and the pool take the square root of the mean window contributions. Replayed logit 1 minus logit 0 must retain strict sign at absolute clean margin ≥3. All 55 confident cases passed.

Across all 78 continuous comparisons the smallest recomputed headroom was 16.44% of the limit, for pooled margin 0.1353612234810668 against 0.162.

## 5. Harbor receipts and discrimination — pass

Inspected both synth/b-verify-jobs task suffixes, job locks and summaries, trial result.json, verifier/reward.txt and verifier/results.json. Both Harbor 0.28.0 Docker jobs share task digest `e2875eecbaf255b5928f2b43fea2086b529148ba4f1d3e01f85d4f0e8dcdfed0`. No Harbor rerun.

| Agent | Trial suffix | Reward | Passed / attempted | exception_info | Verifier seconds |
|---|---|---:|---:|---|---:|
| oracle | W2maiTW | 1.0 | 444 / 444 | null | 23.500509 |
| nop | fSH2CwF | 0.0 | 3 / 5 | null | 1.509429 |

The oracle completed 12 sessions and 72 windows, with 72 checks per family plus six integration and six pooled checks. Nop stopped at the documented edit requirement because both starter files were unchanged. Its five checks are the expected early rejection. Full-suite execution is evidenced by the oracle and both numerical baselines.

Reviewed b-controls source, logs and result records. Standalone bypass, static, strong and nonfinite controls all earned 0.0. The strong baseline used 32 robust regression rounds, both witnesses, constrained gain updates, projected gradient steps, online alignment and calibrated inference. It passed all per-window checks but failed all six pooled limits and 27 session limits across contact (3), motion (3), burst (9), blackout (5) and combined (7). Blink passed. No prior-round winner was identified for this initial audit.
