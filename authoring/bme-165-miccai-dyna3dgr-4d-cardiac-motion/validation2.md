## Calibration and validation design

Verification ran on Linux ARM64 in the specified offline two-CPU Docker configuration. The launcher passes the four thread environment flags at two. The task's worker uses single-threaded BLAS. The public smoke is the only check in the image. The independent hidden reference is compiled outside the worker. Only non-object numerical arrays and JSON metadata return to the evaluator. Native output and input integrity are checked both in separate probes and on all 168 fitted frames. The submitted fit sees only the case arrays and monitored library. Worker isolation and monitoring are functional safeguards for normal submissions, not a security boundary against hostile native code.

The initial acquisition fit mistook shifted residuals for ghosts. Pilot logs calibration and cal2 record those failures. The solver now compares robust residual costs with and without an actual scaled roll. A first resampled suite under trial1 (root 2712649578) then scored 0.0, missing four accuracy checks on the early thresholds. The original one-pool controls under preliminary used this earlier suite. Subsequent calibration added a soft anatomical prior, separated scanner variation from reference-object variation and tested additional iterations. Under the shorter optimization the interleaving velocity statistic differed by 25.9% across the paired scanner pilots. With the final iteration budget the corresponding difference fell to 5.6%. The converged and converged2 pilots use scanner seeds 48201765 and 7854320. Their error measurements set the final 25 absolute limits. The earlier exploratory suites are retained for audit. No failed pilot counts as a final validation pass.

The deterministic graded suite uses a panel of 24 synthetic reference objects drawn from three development roots in round-robin order within each protocol. The matched scanner holdout fixes the reference objects, mechanics, pulse schedule, sampling mask and additive thermal-noise field. The new independent scanner seed redraws transmit errors, receiver drift, signed slice leakage, ghost occurrence, directions, scales and impulse contamination. The holdout tests scanner robustness conditional on these objects. No estimation state or data are shared across solves. Audit fingerprints confirm all 24 measured volumes and all three hidden scanner histories changed. A separate population test changes every random root, including anatomy, contraction, timing, mask, thermal field and scanner, to check transfer to new objects. Its outcome is reported separately below.

### Independent checks

After freezing both source and limits, the matched scanner seed was drawn from OS randomness. Development used 48201765 and validation used 3557438407. No holdout scores were used to change the limits. I also ran two extra transfer checks. Each retains the same 24-case size, both aggregations, original 25 ceilings, build and worker. Both extra suites were run twice with identical numerical results. The first changes every panel root. The second changes regional peak displacement and log shape by independent factors in [0.9,1.1] and contrast by factors in [0.94,1.06] at fixed anatomy, with a new scanner draw. The latter preserves calibration error relative to contrast before clipping.

| Additional run | Checks | Reward | Verifier s | Pooled margin range | All 25 margins |
| --- | ---: | ---: | ---: | --- | --- |
| population | 86/86 | 1.0 | 133.986 | 17.628–22.811% | 12.223–28.121% |
| population2 | 86/86 | 1.0 | 142.765 | 17.628–22.811% | 12.223–28.121% |
| transfer | 86/86 | 1.0 | 134.573 | 18.575–21.280% | 15.978–23.436% |
| transfer2 | 86/86 | 1.0 | 114.298 | 18.575–21.280% | 15.978–23.436% |

The fully resampled panel and its repeat used [2922305526, 942087574, 4131194806, 2510077720] (three object roots, scanner). The regional transfer roots were [3433265367, 1388274706] (scanner, mechanical and contrast factors). The tighter design band is verified on the two designated scanner suites. The extra checks measure sensitivity beyond them. The fully resampled panel passed, but the design band did not generalize to every protocol statistic. In particular, its leakage tracking margin exceeded 28%. I retained the frozen scores and thresholds. The following lists every additional result outside 15–24%, excluding the identical population repeat.

* population, exchange, intrinsic_shape 14.818%
* population, exchange, volume_ratio 13.785%
* population, exchange, velocity 26.079%
* population, interleaving, volume_ratio 25.314%
* population, leakage, tracking 28.121%
* population, leakage, volume_ratio 24.942%
* population, leakage, velocity 26.930%
* population, dropout, volume_ratio 12.223%

## Reproduction and limits

Run `reproduce2.sh` from this directory for the tagged ARM64 build, archived positive replay, five controls, paired oracle suites, supplementary transfer checks, physical audits and source and result comparison. The script uses the saved test copies in the supplementary directories to preserve the original random roots. Check the copy against the task before reuse. The launcher sets two CPU slots, four thread flags, 4096 MiB and no network. It uses disposable containers and explicit cleanup on interruption. Only the requested temporary image tag is removed. The per-run sources, test hashes, cgroup counters, results and rewards are in runs/r2. The public inventory is in PUBLIC-HANDOFF.md. The private inventory is in runs/r2/task.sha256.

Runtimes are wall times on this shared ARM64 host. The operator derivatives hold support indices fixed, and the fit is an approximate inverse under noise and finite truncation. No agent success rate is inferred from these controls. Any replacement generator should independently recheck calibration because a change in the cohort can affect the protocol margins.
