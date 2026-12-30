# Round 0 engineering report

## Fit and scope

The pinned implementation and full text support a CPU-only task in the protein flexibility analysis workflow. The input is an ensemble of sampled Cα backbones. The deliverable is a limited archive of actual frames and one common population vector supporting all restraint conditions. Each archive must reproduce mean geometry, local mean excursion, correlated motion and strict nonlocal contact frequencies. This tests a downstream systems extension. It makes no claim to run the full sampling executable, reconstruct atoms, infer binding energy or provide time-resolved molecular dynamics. See PROVENANCE.md for exact source locations.

Each suite has 12 regimes × 24 trajectories × 4 conditions. Each trajectory has three replicas of 60 conformers. Five upstream PDB traces supply the geometry, including contiguous fragments of longer chains. The generator uses graph Laplacian modes, a spatial flexibility envelope, replica shifts and a varying collective coordinate. Local symmetric bond projections constrain deformations. Unequal sampling weights and three sets of one-sided distance penalties change the populations alongside the unbiased state. Per-frame proper rotations and translations remove any common starting frame. These are synthetic flexibility phantoms over real coordinates. The public fixture is a separate eight-site example.

## Integration and reference

The five staged Python modules are the exclusive entry path. SHA-256 checks cover the complete driver, contact and fit helpers and the fixed portions of the two classes. Every case runs the extracted weighted superposition and contact factory, then materializes a selected Trajectory through the retained indexing and header logic. Both replacement methods are necessary. The worker returns frame identity, population and numerical certificates. The separate scorer reconstructs the fits using batched SVD with the opposite product convention, recomputes contacts from pair arrays and checks all summaries against the selected original structures. No solver-supplied score is used.

The reference linearizes the effects of common population changes on the four state observables, including the moving center of the radial profile. It combines the influence matrices across conditions. Inverse downdates eliminate support points, followed by full one-replacement pricing with relaxed populations, 15 deterministic block perturbations and a positive bounded optimization with analytic derivatives of the nonlinear observables. The final populations are renormalized. This is an approximate optimization benchmark without a claim of global optimality.

## Calibration and reproducibility

Headroom is 100 × (limit − measured error) / limit. Each cell shows error and headroom. Values shown are rounded, with full precision logs in results/. Dev seed 8216 and post-freeze unseen seed 3697784315 have independent random fields, replica samples, occupancy, restraints and coordinate frames. Only the master seed differs between the two verifier directories. The same regime definitions and source backbones apply. Earlier stress seeds 416491955 and 3669561365 exposed a narrow worst-case margin. They informed the per-regime ceilings and are excluded from the blind check. Pooled limits stayed fixed. Seed 3528317305 yielded 14.82% worst covariance margin in an intermediate check. The final oracle increases covariance weight by 8% only at the continuous refinement stage. An additional calibration draw (1318511588) still left only 11.82% margin on that regime metric. The worst covariance ceiling was set to 0.0644, with all other ceilings and all pooled limits preserved. Seed 738989959 left 14.49% on worst position. Its limit moved from 0.0335 to 0.0340. The final blind draw followed that freeze.

| Axis | Limit | Dev | Unseen |
|---|---:|---:|---:|
| Pooled position | 0.0216 | 0.01761320 (18.46%) | 0.01770290 (18.04%) |
| Pooled excursion | 0.0219 | 0.01784074 (18.54%) | 0.01783455 (18.56%) |
| Pooled covariance | 0.0364 | 0.02948014 (19.01%) | 0.02950105 (18.95%) |
| Pooled contact | 0.0908 | 0.07388169 (18.63%) | 0.07299543 (19.61%) |
| Worst position | 0.0340 | 0.02628215 (22.70%) | 0.02685936 (21.00%) |
| Worst excursion | 0.0368 | 0.02830616 (23.08%) | 0.02917565 (20.72%) |
| Worst covariance | 0.0644 | 0.04949405 (23.15%) | 0.05075841 (21.18%) |
| Worst contact | 0.1500 | 0.12171606 (18.86%) | 0.12195549 (18.70%) |

All 288 archives per oracle run met the discrete validity gates. Each has exactly k distinct in-range frames, positive mass, normalization error at most 1e−9, finite arrays of the required shapes and maximum absolute certificate error at most 1e−7. Hard checks have no percentage slack. The result digest covers the complete binary output stream, including all summaries.

| Run | Reward | Verify seconds | 600 s factor | Cgroup peak MiB | SHA-256 |
|---|---:|---:|---:|---:|---|
| Dev 1 | 1.0 | 44.01 | 13.6× | 123.9 | `607973d97b0721620b9a19b0331ea7a8e41d34207e3c5da8018dd519699dbeef` |
| Dev 2 | 1.0 | 30.03 | 20.0× | 123.6 | `607973d97b0721620b9a19b0331ea7a8e41d34207e3c5da8018dd519699dbeef` |
| Unseen 1 | 1.0 | 43.22 | 13.9× | 122.8 | `33dbf3f344c61afeced347bcb1f55d0f0ba344fccddfe08748a5d136e7a40c8f` |
| Unseen 2 | 1.0 | 32.43 | 18.5× | 123.1 | `33dbf3f344c61afeced347bcb1f55d0f0ba344fccddfe08748a5d136e7a40c8f` |

## Negative controls

Metric order is position / excursion / covariance / contact. An em dash indicates failure before an archive could be scored.

| Control | Reward | Pooled | Worst | Regimes exceeding ≥2 ceilings |
|---|---:|---|---|---:|
| nop | 0.0 | — | — | — |
| standalone_bypass | 0.0 | — | — | — |
| decoupled_or_static | 0.0 | 0.0916708 / 0.1226833 / 0.1028979 / 0.1855397 | 0.1230386 / 0.1661322 / 0.1269615 / 0.2342968 | 12 |
| strong_competent_baseline | 0.0 | 0.0395465 / 0.0397146 / 0.0604328 / 0.1144581 | 0.0653635 / 0.0635953 / 0.0869489 / 0.1433209 | 5 |
| forward | 0.0 | 0.0233258 / 0.0245553 / 0.0420455 / 0.0958835 | 0.0366891 / 0.0386610 / 0.0682596 / 0.1462533 | 1 |

* The untouched workspace raises NotImplementedError. The standalone copy implements the full reference in another package and passes smoke there, leaving the graded class methods untouched. It fails at the same boundary.
* Static reduction uses farthest-first coverage and iterated population-weighted structural medoids. It supplies valid profiles and cluster masses.
* The strong solver uses the reference sensitivity model and analytic nonlinear population optimization. It tries 10 weighted starts for each of three geometries (structural, joint feature and squared joint feature), iterates weighted medoid updates, runs best-improvement PAM swaps and keeps the best polished solution across geometries. It lacks the reference's joint support and population exchange pricing.
* The additional forward control chooses frames by the relaxed quadratic gain after refitting active weights, then runs the same true nonlinear refinement. Its pooled failures provide an additional test against greedy moment fitting.

### Per-regime comparison

| Regime | Dev oracle | Unseen oracle | Strong control | Strong ceiling failures |
|---|---|---|---|---|
| R01 | 0.0146678 / 0.0141946 / 0.0221166 / 0.0495363 | 0.0147183 / 0.0140735 / 0.0220129 / 0.0470672 | 0.0286095 / 0.0293247 / 0.0473870 / 0.1048122 | — |
| R02 | 0.0159336 / 0.0158003 / 0.0235928 / 0.0787683 | 0.0158449 / 0.0153336 / 0.0231086 / 0.0758669 | 0.0340615 / 0.0348826 / 0.0532146 / 0.1187302 | Position |
| R03 | 0.0182808 / 0.0183652 / 0.0301658 / 0.0700481 | 0.0182125 / 0.0177405 / 0.0298796 / 0.0695871 | 0.0366812 / 0.0352293 / 0.0555896 / 0.1087702 | Position |
| R04 | 0.0140984 / 0.0148556 / 0.0216778 / 0.0735729 | 0.0146966 / 0.0148637 / 0.0228159 / 0.0757011 | 0.0307227 / 0.0330640 / 0.0522501 / 0.1164187 | — |
| R05 | 0.0158656 / 0.0149708 / 0.0253468 / 0.0333955 | 0.0157283 / 0.0153321 / 0.0257054 / 0.0339170 | 0.0327466 / 0.0359566 / 0.0619753 / 0.0975069 | — |
| R06 | 0.0184094 / 0.0174984 / 0.0313782 / 0.0797868 | 0.0191241 / 0.0176848 / 0.0305998 / 0.0772362 | 0.0390219 / 0.0368595 / 0.0576722 / 0.1106710 | Position, Excursion |
| R07 | 0.0171461 / 0.0175805 / 0.0276842 / 0.0627240 | 0.0175607 / 0.0166844 / 0.0274448 / 0.0599286 | 0.0360280 / 0.0350080 / 0.0532428 / 0.1068680 | Position |
| R08 | 0.0179199 / 0.0184036 / 0.0298368 / 0.0914381 | 0.0177520 / 0.0187546 / 0.0300495 / 0.0939982 | 0.0460692 / 0.0476432 / 0.0696085 / 0.1314026 | Position, Excursion, Covariance |
| R09 | 0.0171415 / 0.0177190 / 0.0294577 / 0.0730221 | 0.0169374 / 0.0177217 / 0.0290985 / 0.0696254 | 0.0391691 / 0.0406856 / 0.0622569 / 0.1209298 | Position, Excursion |
| R10 | 0.0163871 / 0.0184443 / 0.0294726 / 0.0754206 | 0.0163149 / 0.0177887 / 0.0288277 / 0.0727440 | 0.0398059 / 0.0406676 / 0.0635343 / 0.1163565 | Position, Excursion |
| R11 | 0.0161821 / 0.0133013 / 0.0230983 / 0.0302052 | 0.0153048 / 0.0137246 / 0.0224572 / 0.0289903 | 0.0330529 / 0.0318669 / 0.0510689 / 0.0871458 | — |
| R12 | 0.0262821 / 0.0283062 / 0.0494940 / 0.1217161 | 0.0268594 / 0.0291757 / 0.0507584 / 0.1219555 | 0.0653635 / 0.0635953 / 0.0869489 / 0.1433209 | Position, Excursion, Covariance |

## Execution audit

The release image uses only the authorized ARM64 base, without package installation. Docker used network none, two CPUs, a 3 GiB memory and swap ceiling and the four requested thread environment variables at 2. The verifier uses one OpenBLAS thread per process to avoid oversubscription. An earlier two-process pilot exceeded 120 seconds under host load. A pilot wrapper was also replaced during execution and failed after scoring. Neither pilot is validation evidence. Final runs used fixed scorer code and the reference methods staged at process start. The Harbor 0.28.0 configuration was parsed locally. Verification used manual disposable Docker containers, not a live frontier-agent trial. Baseline failures are evidence of discrimination, not a guarantee about any particular agent.

Rebuild from the task environment with the assigned development tag. The private verify script accepts dev1, dev2, stress1, stress2 or a control name. The blind verifier copy differs from tests only in SEED. The private audit script regenerates the public manifest. Only results logs feed the numerical tables. The timeout is a safety budget and contributes no accuracy points.
