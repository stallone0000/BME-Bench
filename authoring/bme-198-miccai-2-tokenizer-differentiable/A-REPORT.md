# Role A · Round 1 · registered CT memory

The recovered Round 0 submission passes the archive and fails all six new regimes. The upgraded baseline satisfies all conservation and autograd checks but fails on five studies in four regimes. The final oracle passes all 52 checks on every run. Its ten continuous margins across the cohorts span 16.15% to 23.98%. The slower of the two serial verifier runs took 117.306 seconds of 600 (5.11×). The slowest concurrent repeat took 157.850 seconds (3.80×). Maximum reported peak RSS was 582.37 MiB.

## System and changes

This is one offline CT tokenizer integration task in T11_BHI on the CPU neuro-signal stack. See PROVENANCE.md for the paper and source map. The source revision is `7c9c4d93727eb872e14c678c7d3fb7d043ee7283`. The source relative attention file is byte-identical. The upstream spatial and temporal layers process each phase, the adapted differentiable selector and dyadic pooling form the memory, and the original cross-attention path with log prior reads it. The complete MIT notice remains under tests. These are simulated workstation requirements. They have no patient validation.

* A registered series has four acquisitions. A rapid component and retained tissue component drive different enhancement histories in thorax, abdominal liver, cranial, vascular, thick-slice drift and low-SNR metal phantoms. The measurements use independent acquisition noise, HU clipping, four windows, patch means and contextualization. All phases are available at calibration. No claim of online causality is made.
* Each of 24 slots retains two weighted patch trajectories. The same weights serve every phase, question and channel. Twelve pair and six quartet means are formed before peak detection. Earlier enhancement is retained even when the local signal falls. Pooling tracks whose peaks occur at different times changes later keys, posteriors, readouts and Jacobians. The peak operation, sparse track budget and tracer model extend the source architecture.
* Seven hard equalities conserve the baseline spatial centroid and the four pre-enhancement mean attenuations under fine probabilities. The largest absolute residual in any final run was 3.06e-13 against 2e−8. This is a numerical equality tolerance. Relative headroom is measured on the five quality axes under both locks.
* A six-track pilot left the joint fixed-candidate control too close to the oracle (logs/condev.log and logs/strongprobe.log). The two-track hardware budget forces a discrete choice of a line segment for every slot. The fifth axis isolates contrast changes. All quality limits were fixed before drawing the first validation cohort.

A counterfactual history audit holds baseline, venous and delayed frames fixed. Replacing the arterial frame with baseline changes the delayed enhanced attenuation on every study, including 219 of 924 tracks on CTA B. Its delayed two-channel read RMS difference is 0.004685. The largest observed difference is 0.010011 on low-SNR metal A. These are diagnostics, excluded from scoring. See logs/history.log.

## Recovery and negative controls

The trial artifact manifest contained no solver file bundle. `a-controls/r0_winner/recover.py` extracts eight writing commands and ten subsequent patches from the recorded command and session logs. Commands 41 and 43 had their later timing probes stopped after writing their files. The reconstruction matched the final recorded source line numbers. The installed three files are pinned in SHA256SUMS. On the archived Round 0 image contents and tests the winner scored 38/38 and 1.0. All 48 study errors exactly match the original Harbor receipt. The same files passed all six integrity checks, all four interface/resource checks and all eight gradient tests on Round 1. All twelve conservation checks, all twelve study ceilings and all ten aggregate checks failed.

The strong control uses the coupled four-phase forward and reverse model on all five axes, density-weighted hierarchical clustering, five starts and 96 local and global candidates per slot. It optimizes selection and all mass logits with L-BFGS, prunes to two, refits, adjusts weights and enforces the seven equalities with augmented Lagrangian and minimum-norm correction. It passes 45/52. Its curve RMS averages 0.00264657 against 0.00204 and reaches 0.00365720 against 0.00290. Thorax, abdomen, coarse drift and metal fail. It passes all eight other aggregate quality checks.

The static control optimizes the prior single-volume joint objective on phase averages, then broadcasts the resulting field. The standalone control produces correct dense series reads and verifies its own derivative outside the library. The starter remains untouched for nop. Missing calibration outputs receive no quality credit. Counts are smaller when no track memory exists to check.

| Control | Passed | Reward | Regimes missing quality | Conservation passes | Seconds |
|---|---:|---:|---:|---:|---:|
| r0_winner | 18/52 | 0.0 | 6 | 0 | 227.361 |
| strong_competent_baseline | 45/52 | 0.0 | 4 | 12 | 72.512 |
| decoupled_or_static | 18/52 | 0.0 | 6 | 0 | 35.042 |
| standalone_bypass | 8/40 | 0.0 | no memory | n/a | 0.316 |
| nop | 8/40 | 0.0 | no memory | n/a | 0.243 |

### Per-regime curve maxima

All columns use the same worst-case limit of 0.00290.

| Regime | Recovered winner | Joint baseline | Dev oracle | Fresh oracle |
|---|---:|---:|---:|---:|
| regime_abdomen_multiphase | 0.02634602 | 0.00347856 | 0.00203914 | 0.00171142 |
| regime_coarse_drift | 0.01823957 | 0.00303317 | 0.00155079 | 0.00179085 |
| regime_lowsnr_artifact | 0.01302585 | 0.00365720 | 0.00235247 | 0.00242840 |
| regime_neuro_hemorrhage | 0.00450906 | 0.00218432 | 0.00114021 | 0.00129488 |
| regime_thorax_nodule | 0.00782602 | 0.00295495 | 0.00147619 | 0.00175167 |
| regime_vascular_cta | 0.02139183 | 0.00234628 | 0.00158143 | 0.00159968 |

## Oracle

The solution optimizes joint log partitions, first and mixed moments and baseline-subtracted responses. Analytic adjoints follow the peak register backward to previous phases. Candidate supports contract progressively with new directional proposals, followed by partial support exchanges. It smooths the peak during search and restores the exact update. Whitened linear diagnostics, an augmented Lagrangian and a final small least-squares correction enforce conservation. The readout uses the fixed head and differentiable posterior covariance.

The initial oracle passed validation seed 455390174 but had only 11.26% worst attenuation headroom there. Its two runs remain in logs/fresh1 and logs/fresh2, with the initial solution in pilot/first.py. We added a high-order norm refinement for studies approaching a worst ceiling. It retains a feasible improvement in maximum relative error. The public limits, study generator and scoring logic stayed fixed. A private verifier header was anonymized. See logs/freeze.sha256 and logs/final.freeze.sha256.

The second draw (283618911) passed all checks but the worst localization headroom was 12.10%. Its repeat receipts are logs/fresh-final1 and logs/fresh-final2. We added a single pass of nearby endpoint substitutions when an error exceeds 84% of its ceiling. We refit continuous variables after each candidate substitution and compare the coupled objective. The pilot solution snapshots are pilot/first.py and pilot/second.py.

We drew the final holdout after freezing the updated solution. The primary receipts are dev-proof1, dev-proof2, holdout1 and holdout2. The additional pilot-proof and fresh-proof receipts rerun both earlier draws with the same final solution. The only change for fresh cases is the cohort seed, applied by a private read-only generator mount. This changes registered offsets, lesions where stochastic, bolus gain, phase noise and query and gate perturbations. The same protocol families and panel centres are used. Both repetitions have identical study errors on their respective cohorts. All earlier raw receipts remain available.

| Docker receipt | Cohort seed | Passed | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev-proof1 | 72503 | 52/52 | 1.0 | 139.382 | 4.30× | 581.94 |
| dev-proof2 | 72503 | 52/52 | 1.0 | 157.85 | 3.80× | 580.33 |
| holdout1 | 382027126 | 52/52 | 1.0 | 144.807 | 4.14× | 582.05 |
| holdout2 | 382027126 | 52/52 | 1.0 | 142.374 | 4.21× | 581.81 |
| pilot-proof | 455390174 | 52/52 | 1.0 | 145.866 | 4.11× | 581.79 |
| fresh-proof | 283618911 | 52/52 | 1.0 | 134.795 | 4.45× | 582.26 |
| dev-serial | 72503 | 52/52 | 1.0 | 117.306 | 5.11× | 581.93 |
| holdout-serial | 382027126 | 52/52 | 1.0 | 102.694 | 5.84× | 582.37 |

The runtime benchmark runs development and holdout one at a time with no other Role A containers for this task. The earlier six receipts came from three concurrent runs on the shared host. One development repeat (157.850 s) fell below 4× headroom under that load. Each container had two CPUs and the same thread limits. The serial reruns use the identical image, seeds, solution, 600-second budget and verifier. Scores are identical across both schedules. The runtime margin depends on contention.

## Quality evidence

Each value is a mean of twelve study RMS errors or the largest of the six within-regime maxima. Each study must also pass the common ceiling. Margins use 100 × (1 − error / limit), rounded only for display.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin | Pilot 1 | Margin | Pilot 2 | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled | log_evidence | 0.00855 | 0.00660982 | 22.69% | 0.00665717 | 22.14% | 0.00661508 | 22.63% | 0.00657993 | 23.04% |
| pooled | location | 0.00990 | 0.00773557 | 21.86% | 0.00786872 | 20.52% | 0.00774337 | 21.78% | 0.00779734 | 21.24% |
| pooled | attenuation_windows | 0.00565 | 0.00436422 | 22.76% | 0.00452182 | 19.97% | 0.00443030 | 21.59% | 0.00443078 | 21.58% |
| pooled | query_sensitivity | 0.00924 | 0.00722634 | 21.79% | 0.00741978 | 19.70% | 0.00725975 | 21.43% | 0.00729686 | 21.03% |
| pooled | enhancement_curve | 0.00204 | 0.00157369 | 22.86% | 0.00163795 | 19.71% | 0.00157728 | 22.68% | 0.00159803 | 21.67% |
| worst | log_evidence | 0.01150 | 0.00913069 | 20.60% | 0.00953104 | 17.12% | 0.00917229 | 20.24% | 0.00912544 | 20.65% |
| worst | location | 0.01355 | 0.01096949 | 19.04% | 0.01136129 | 16.15% | 0.01093082 | 19.33% | 0.01095766 | 19.13% |
| worst | attenuation_windows | 0.00736 | 0.00570639 | 22.47% | 0.00612373 | 16.80% | 0.00601975 | 18.21% | 0.00582611 | 20.84% |
| worst | query_sensitivity | 0.01140 | 0.00915386 | 19.70% | 0.00949754 | 16.69% | 0.00904905 | 20.62% | 0.00866679 | 23.98% |
| worst | enhancement_curve | 0.00290 | 0.00235247 | 18.88% | 0.00242840 | 16.26% | 0.00235804 | 18.69% | 0.00231129 | 20.30% |

## Audit and reproduction

Run on linux/arm64 using the neuro-signal base. Build from the task's environment directory with the tag below. From this private authoring directory the following commands reproduce the checks. The wrapper sets all four thread caps to two, limits the container to two CPUs and 3 GiB, disables networking, times out at 600 seconds and removes the container on exit. Each receipt is under logs/<mode>/ with console output in logs/<mode>.log. For the archive replay use the archived environment for the build and the same tag before rebuilding Round 1. The archived replay receipt is retained in logs/archive.

```bash
id=${PWD##*/}
docker build -t "bmebench-a-$id:r1" "../../easy-pool/${id}__round-0/environment"
./run.sh archive bash -ec 'cp /controls/r0_winner/codec/*.py codec/ && /tests/test.sh'
docker build -t "bmebench-a-$id:r1" "../../tasks/$id/environment"
./verify.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
./verify.sh dev-proof1 dev-proof2 holdout1 holdout2 pilot-proof fresh-proof
./verify.sh dev-serial holdout-serial
./run.sh audit-final bash -ec '/solution/solve.sh && python3 smoke.py && python3 /controls/audit.py'
./run.sh history python3 /controls/memory_audit.py
python3 -B check.py
docker rmi -f "bmebench-a-$id:r1" || true
```

The public smoke contains a shape check on identical phases. In logs/audit-final.log the independent packer and public implementation agree to 6.67e−16 in values and 1.78e−15 in reverse derivatives across twelve studies. The optimizer's metric implementation agrees with the verifier to 2.23e−16. The objective passed 72 directional derivative comparisons with maximum scaled discrepancy 1.22e−7. The binary verifier independently checks forward and reverse readout accuracy, ties, extreme logits, unnormalized gates, input preservation, interleaved repeatability and resource use. The solver-view checksums and anonymity audit are in PUBLIC-HANDOFF.md. Earlier Role B and C reports describe Round 0 only. The temporary image and all task containers were removed (logs/cleanup.log).
