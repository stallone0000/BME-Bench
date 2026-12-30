# Role A repair and validation

## Scope and evidence

The benchmark starts with synthetic, preannotated heterozygous variants in an autosomal gene. Its outputs support repeated research review of recessive pairs. PROVENANCE.md maps the supplied preprint, journal citation and pinned code. The sequencing, phasing and sibling model extends the paper's decision rules. No participant records, online annotation services, learned weights or GPU are needed.

The driver calls the extracted rarity, transcript and category functions on each snapshot. It invokes find_comp_hets and the parental check before collecting pair-specific review events. The oracle retains evidence bits and star maxima independently for each endpoint over prior qualifying rounds. The sorted union of reviewed pairs determines which joint scores to return, while all sites inform family inference. The driver and both protected prefixes retain their original hashes.

compare.py matched eleven function bodies against the pinned checkout after docstring removal and one anonymized field rename. The ten-block Docker profile in repair/regression.log observed all eleven, including 849 transcript reductions, 10 partner enumerations and 3,595 parental checks. The contract now explicitly describes direct partner exclusions, reviewed benign classifications, observation consistency, and the existing absolute tolerance on elementary probabilities. No algorithm, seed or numerical stress fixture enters the single public smoke example.

## Numerical repair

* Mother, father and sibling read counts contribute log likelihood ratios against an all-reference observation. A max-shifted mixture gives both site evidence and conditional sibling carriage without dividing tiny products. One offset per site preserves sharing-state weights.
* Direct M/F confirmation fixes the origin and assigns all prior weight to inheritance. A relative phase link can fix another site's origin without excluding a new mutation there.
* The compiled kernel marginalizes the shared molecular template and junk event for each fragment. It accumulates fragment factors and backward likelihoods in log space across a six-bit boundary for each of four sharing states. It excludes unreachable transitions, skips nonfinite scales and roots, and checks that a finite state exists before blending. A best state contributes exactly one to the denominator. Contradictory zero-probability observations yield an explicit error.
* Smoothed transitions propagate earlier endpoint indicators. Their joint origin distributions, together with conditional sibling carriage, give the trans and concordance probabilities. The final mixture uses each sharing state's full block evidence.

The first Docker run used the original frozen verifier and public environment, passing 82/82 in 28.61 s. Maximum absolute difference across all 50 cohort losses against Role B's independently recorded exact reference was 4.16e-17. This comparison applies to the original 8,800 families. Private regression tests include both confirmations at dn=0.2, zero depth, depths 160 through 10,000, conflicting observations across sharing states, opposing hard phase, 1,200 overlapping fragments and zero-error reads. Direct enumeration over all origins, mutations and sibling transmissions in ten seven-site subblocks gave maximum absolute error 5.40e-14.

## Calibration and independent repeatability

The original ceilings gave up to 31.7% worst-cohort slack. At 880 blocks the first recalibration gave a 10.5% worst-origin margin on the additional stream starting at 20261230. Both trials passed but the two worst-origin losses (0.04173 and 0.04741) could not both fit the target interval using one ceiling. The original results and pilot logs remain in repair/frozen.json and repair/pilot880/.

We doubled each cohort to 1,760 blocks, retaining the original 880 as a prefix, all ten distributions and all 82 checks. The verifier changes are limited to batch size, corresponding descriptions and tighter loss ceilings. The development streams start at 91042101 through 91042110. The second calibration stream starts at 20261230 with stride 104729. On that calibration stream the final limits give 15.95% to 23.72% headroom. The final independent stress suite uses 20261231 with the same stride, changing only the seeds in a temporary copy. No thresholds were fitted to the final stress results. All ten ceilings are at most their original values. Role B should verify the enlarged cohorts independently against the refreshed public hash manifest. Metrics use hidden outcomes and unchanged denominators.

Each final run used a clean offline ARM64 Docker container with two CPUs, two threads per library and a 3 GiB cgroup limit. Peak memory covers the full container lifetime. Elapsed time covers the verifier. Each repeated suite reproduced the full precision cohort and pooled means, denominators, maximum output size and reward. Native Harbor 0.28.0 also returned 1.0 for oracle (82/82 in 57.32 verifier seconds, 10.47× timeout margin) and 0.0 for nop without exceptions. See repair/harbor.json and repair/*.json.

| Run | Checks | Reward | Seconds | 600 s / elapsed | Peak MiB | Sites | Distinct pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 82/82 | 1.0 | 54.82 | 10.95× | 722.00 | 475449 | 182567 |
| dev2 | 82/82 | 1.0 | 58.13 | 10.32× | 721.60 | 475449 | 182567 |
| fresh1 | 82/82 | 1.0 | 57.47 | 10.44× | 662.77 | 477148 | 183048 |
| fresh2 | 82/82 | 1.0 | 58.12 | 10.32× | 662.54 | 477148 | 183048 |

All integrity, causality, exact event, probability consistency and resource checks are mandatory. Margin is 100 × (1 − loss / ceiling) using unrounded means. Worst denotes the largest cohort mean on each axis.

| Scope | Metric | Ceiling | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | origin | 0.0375 | 0.02979084 | 20.56% | 0.03029026 | 19.23% |
| Pooled | spurious_trans | 0.062 | 0.04970279 | 19.83% | 0.05199936 | 16.13% |
| Pooled | missed_trans | 0.061 | 0.04906723 | 19.56% | 0.05043737 | 17.32% |
| Pooled | segregation | 0.048 | 0.03865185 | 19.48% | 0.03990449 | 16.87% |
| Pooled | review_cost | 0.161 | 0.12862127 | 20.11% | 0.13208011 | 17.96% |
| Worst | origin | 0.0545 | 0.04226203 | 22.45% | 0.04459423 | 18.18% |
| Worst | spurious_trans | 0.084 | 0.06720365 | 20.00% | 0.06969954 | 17.02% |
| Worst | missed_trans | 0.083 | 0.06517566 | 21.48% | 0.06930024 | 16.51% |
| Worst | segregation | 0.0865 | 0.07076325 | 18.19% | 0.06805458 | 21.32% |
| Worst | review_cost | 0.289 | 0.23503913 | 18.67% | 0.22418798 | 22.43% |

## Controls

The untouched starter raises at the missing extensions. The standalone pipeline independently implements history, eligibility and pairing and uses the exact numerical engine. It matches all cohort means and fails both integration checks. The static and strong controls use the complete history and repaired local emission model. They pass every non-loss check. The static model omits molecule links. The strong model pools error- and junk-adjusted log odds from all fragment contrasts, preserves hard phase links and builds a maximum reliability spanning forest. It runs exact conditional tree inference with endpoint covariances and mixes over all four sibling sharing states. It discards cycles and higher-order molecule dependence.

| Control | Checks passed | Reward | Origin | Spurious | Missed | Segregation | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 4/31 | 0.0 | — | — | — | — | — |
| standalone_bypass | 80/82 | 0.0 | 0.02979084 | 0.04970279 | 0.04906723 | 0.03865185 | 0.12862127 |
| decoupled_or_static | 29/82 | 0.0 | 0.14463637 | 0.20028794 | 0.19411068 | 0.11652660 | 0.42248051 |
| strong_competent_baseline | 46/82 | 0.0 | 0.06446403 | 0.10240230 | 0.10010405 | 0.06586412 | 0.21633702 |

The strong control exceeds every pooled limit and at least two cohort limits in 10 regimes. Full precision results for all controls are retained in repair/.

| Cohort | Origin | Spurious | Missed | Segregation | Cost | Failed axes |
|---|---:|---:|---:|---:|---:|---|
| C0_sparse_parent_bridge | 0.07000009 | 0.09478954 | 0.09471042 | 0.05960745 | 0.19246746 | origin, spurious_trans, missed_trans |
| C1_high_noise_fragments | 0.08330728 | 0.12204012 | 0.12039059 | 0.08153179 | 0.28224716 | origin, spurious_trans, missed_trans |
| C2_sibling_marker_coupling | 0.04963354 | 0.10065323 | 0.09840499 | 0.05259243 | 0.17769179 | spurious_trans, missed_trans |
| C3_elevated_denovo_unaffected | 0.06663163 | 0.10429424 | 0.09928171 | 0.10661250 | 0.34481788 | origin, spurious_trans, missed_trans, segregation, review_cost |
| C4_affected_sib_segregation | 0.05542003 | 0.09218478 | 0.08912610 | 0.03941289 | 0.13128220 | origin, spurious_trans, missed_trans |
| C5_long_block_distant_pairs | 0.06316438 | 0.10273138 | 0.10134652 | 0.06040366 | 0.19524051 | origin, spurious_trans, missed_trans |
| C6_allelic_bias_high_error | 0.06882234 | 0.10195961 | 0.09861802 | 0.06329100 | 0.20457797 | origin, spurious_trans, missed_trans |
| C7_phase_set_confirmation | 0.06956605 | 0.10007031 | 0.09899862 | 0.05768568 | 0.18812037 | origin, spurious_trans, missed_trans |
| C8_longitudinal_reanalysis | 0.06555874 | 0.09498876 | 0.09185360 | 0.06163174 | 0.20254271 | origin, spurious_trans, missed_trans |
| C9_coupled_multi_mechanism | 0.06566902 | 0.11295120 | 0.11074794 | 0.07120903 | 0.23128743 | origin, spurious_trans, missed_trans |

## Reproduction

From the private authoring directory, use the following commands on the benchmark host. The native preflight stores its own Harbor job receipts. The development image is disposable.

```bash
docker build --network=none -t bmebench-a-bme-225-naturemedici-automated-reanalysis:dev ../../tasks/bme-225-naturemedici-automated-reanalysis/environment
python3 compare.py
python3 audit.py
bash regression.sh
bash check.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline
python3 -B harbor_check.py
python3 report.py
docker rmi -f bmebench-a-bme-225-naturemedici-automated-reanalysis:dev
```

The results establish deterministic performance on the tested seed streams. No frontier-agent or clinical validation was performed in this repair.
