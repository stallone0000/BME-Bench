# Role C independent audit — Round 4

**ready_for_luna · 98/100 · zero blocking or corrective findings**

Task `bme-104-ieeetmi-landmark-free-preoperative`. Scores cover grounding (20/20), engineering (20/20), anonymity (15/15), fairness (25/25) and verification evidence (18/20). The two points reflect the limits of sampled memory measurements and in-process method checks. The independent parent reconstructs and scores the numeric output.

## Source and execution

1. The 2025 seed matches the manuscript and the official implementation README, including title, authors and arXiv 2504.15152. Both paper links resolve. pdfinfo parsed 13 pages and pdftotext reproduced paper.txt byte for byte (71,172 characters). The clean checkout has origin https://github.com/junzastar/self-p2ir and HEAD `60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079`, exactly as pinned.
2. PROVENANCE.md maps IV-C (1–2) to lib/geometry.py, IV-D.1 (7–9) to models/lepard/{matching,procrustes}.py and IV-D.2 (10–12) to models/NDP_base.py and models/rigid_body.py. I ran extract.py in a temporary directory and obtained identical operators. The public and verifier copies of the adapter, operators and package initializer match.
3. The worker lifts camera depths and computes dual-softmax confidence. The parent independently replays weighted proper rigid alignment, rotation correction and gated two-stage mesh warping from the replies. The hidden renderer and causal mechanical history evaluate partial-view registration under occlusion. The load law and phase dynamics are synthetic extensions. This is an imaging inverse problem with unknown correspondences and sequential commitments. The contract supplies the forward model and scoring rules while leaving estimation, robust fitting and phase recovery to the solver.
4. Docker inspection confirmed arm64 and an empty configured user on bmebench-base-imaging-gpu:arm64. The Dockerfile retains root. The verifier drops worker privileges. The published CPU task reserves zero GPUs, so no GPU compose file is needed despite the seed stack. Internet is disabled. The 4096 MiB allocation includes a separately checked 3 GiB working limit. Oracle peak sampled usage was 1,001,402,368 bytes with no GPU use. The 19.18 s worker and 36.03 s verifier fit the 480/600 s deadlines. Timing earns no points. The repeat produced identical errors across all frames.
5. solve.sh installs the two implementations and fit.py. The estimator uses observed frames, numerical geometry and causal state. I found no test access or stored answers.

## Anonymity

All ten public handoff hashes and eight frozen verifier hashes passed. Scans of instruction.md and the complete environment found no title, author, venue, publication identifier or repository URL. There is no task-root README. The entire task tree was clean for the listed usernames, hostname, group, shared path and mirror strings. task.toml names BME-Bench and has no verifier.environment section.

## Native receipts and discrimination

I inspected the two specified synth/b-verify-jobs directories directly. Role B's native log records Harbor 0.28.0. Both trial result.json files have null exception_info, matching task checksums and rewards consistent with reward.txt. The results.json records match the archived controls. No Harbor rerun was needed.

| Trial suffix | Reward | Cases passed | Evidence |
|---|---:|---:|---|
| oracle m8hA8zY | 1.0 | 120/120 | All ten families replayed and scored |
| nop hfFyAVf | 0.0 | 0/120 | Same 20 patient reference summaries, all 120 cases accounted for |

Nop generated the entire cohort. Matching.forward raised the starter NotImplementedError on frame zero, so no nop predictions reached replay. The verifier recorded the expected short reply and failed all cases. This is an expected submission failure.

I recomputed the six means pooled, per regime and per patient from the frame errors. All 186 oracle comparisons passed. Minimum headroom was **19.79884%** using 100 × (1 − mean/ceiling), on pooled calibrated lift of 0.066165957 mm against 0.0825 mm.

The standalone SVD replacement scored 0.0 at the fixed engine byte check. The competent three-probe solver jointly fits exposures and nonlinear compliance and uses orthogonal regression on wrapped phase differences. It scored 0.0, missing 105/186 comparisons and both material and bed in all ten regimes. In slew it passed lift at 0.071881 mm but missed bed at 0.166717 mm against 0.0865 mm. The Round 3 control directory matched the archived winner byte for byte. It scored 0.0 with 122 misses, including material, bed, strain and increment in all ten regimes.

## Contract and ground truth

I compared the execution and return rules, acquisition bounds, coordinate conventions, geometry barriers, six formulas and three rows of limits with runner.py, engine.py, cohort.py, geometry.py and verify.py. The following checks were particularly consequential.

- **Transition volumes.** Replay starts with V and then uses the prior committed object mesh. Both endpoint determinants and the two averages of single-row substitutions in opposite directions are divided by signed T(V) and bounded inclusively in [0.32, 2.1].
- **Lift.** The clean midpoint render supplies faces and perspective-correct weights. Strictly closer positive depths preserve the first face on ties. Interpolating P − (s/s*)P* on those hits implements the specified material correspondence, including covered pixels.
- **Increment.** Replay adds 0.65 times entering memory before deformation. It subtracts the previous centered object-space error from the current one, resets that error to zero per patient, and updates memory from submitted commands. Camera motion is excluded.

No undisclosed scoring threshold or required solver recipe was found. Approval covers the synthetic engineering benchmark only.
