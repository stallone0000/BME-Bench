# Round 2 independent verification

The independent suite uses 216 synthetic chromosomes per cohort and seed components (391720, cohort index, chromosome index). Each cohort cycles through eight regimes 27 times. They cover chromosome and probability boundaries, dense conversion windows, flanking contrasts, long phase bridges, reversal bursts, allele collisions with shared clones, dropout with stutter, and offspring recurrence. Boundary cases include missing assays, tied alleles, deterministic switches, depth exclusion, 2 to 144 rows and 2 to 5 siblings. The CPU contract applies even though the base image includes GPU support. All nine handoff digests matched. Public files contained no identified provenance leaks. The image inherits root. After the blind freeze I located the upstream operators in the tandem-repeat consistency and inheritance-vector Viterbi modules. The supplied repeat operator is a vectorized adaptation.

The public driver and preserved prefixes are checked by SHA-256. A fresh unprivileged, single-threaded worker runs the submitted modules from a temporary directory. Local Python monitoring checks operator entry and code identity. Only fixed-size float64 predictions cross back to the grader. Reference labels stay in the parent. The grader independently checks the probability constraints and aggregates the six raw numerators with interval or valid-pair denominators. Only nominated intervals receive weight eight. Input corruption has no specified response, so the verifier tests malformed submissions and invalid predictions without inventing malformed chromosome semantics. Monitoring provides execution evidence and does not prove semantic use of every argument.

The first blind sizing pilot included frequent large sibships. I stopped the pilot oracle after 152 seconds with only 5,038,256 prediction bytes written, already outside the 150-second target. That interrupted run and partial diagnostics do not count as acceptance evidence. The final generator changes only sibling counts. It keeps 26 two-child, 175 three-child, 14 four-child and one five-child panel per cohort. All final controls and both native runs use the revised freeze in b-controls/frozen.sha256. The pilot is preserved under b-controls/pilot. No threshold was changed.

## Execution and controls

Each run has 864 panel checks, 30 numerical gates, one staging check and one worker check. Unreached checks count as failures. Manual seconds include generation and worker execution through exit. Native times use Harbor verifier timestamps. Both native jobs used Harbor 0.28.0 with the Docker backend and zero trial exceptions.

| Run | Passed | Failed | Reward | Seconds | Worker peak KiB |
|---|---:|---:|---:|---:|---:|
| nop | 1 | 895 | 0.0 | 1.9592264746315777 | 76736 |
| standalone-bypass | 0 | 896 | 0.0 | — | — |
| static | 866 | 30 | 0.0 | 5.2571919141337276 | 76604 |
| strong | 886 | 10 | 0.0 | 20.269725820049644 | 76772 |
| round1 | 896 | 0 | 1.0 | 43.785771414171904 | 254868 |
| Harbor oracle | 896 | 0 | 1.0 | 93.370822 | 111532 |
| Harbor nop | 1 | 895 | 0.0 | 4.864182 | 76736 |

The outer timeout is 600 seconds, or 6.426 times native oracle verification time. The worker deadline is 580 seconds and the peak RSS ceiling is 524288 KiB.

The starter raises NotImplementedError. The standalone marker estimator replaces the driver and fails staging. Static reports half membership, no changes and no mutations. Strong uses sibling subset forward-backward smoothing with bridge memory, shared reversal, noisy comparisons, marginal tract boundary hazards and smoothed offspring linkage. It integrates diploid assignment, assay bias, dropout, mosaic priors, spanning support and recurrent offspring length evidence, approximating shared repeat variables separately for each child. The archived Round 1 modules match both SHA-256 values in r2/controls.sha256.

## Losses

Room is 100 times one minus oracle loss divided by the ceiling. Raw unrounded values determine acceptance.

| Scope | Metric | Oracle | Strong | Round 1 | Ceiling | Room |
|---|---|---:|---:|---:|---:|---:|
 | Tracts | Inheritance | 0.054431049867995275 | 0.1992688141975389 | 0.11039629309011242 | 0.1585 | 65.6586% | 
 | Tracts | Change | 0.03683075193143018 | 0.12573932630103027 | 0.0740860178654813 | 0.1014 | 63.6778% | 
 | Tracts | Event | 0.03375728634341068 | 0.055484737557164494 | 0.044691639076492845 | 0.1043 | 67.6344% | 
 | Tracts | Call error | 0.02549731607199242 | 0.04265340490474687 | 0.036285654141669295 | 0.07298 | 65.0626% | 
 | Tracts | Rate | 0.01348814391636466 | 0.016963355100875734 | 0.015301513896347589 | 0.02376 | 43.2317% | 
 | Tracts | Recurrence | 0.039689106789154355 | 0.05697060776016177 | 0.06304065939881984 | 0.114 | 65.1850% | 
 | Phase | Inheritance | 0.04447473797493485 | 0.18986971438672967 | 0.10514367119041362 | 0.1793 | 75.1953% | 
 | Phase | Change | 0.030967615780822823 | 0.11826363808667095 | 0.06881151975685752 | 0.1074 | 71.1661% | 
 | Phase | Event | 0.03254834784146939 | 0.055434030523407056 | 0.044114188221529446 | 0.09999 | 67.4484% | 
 | Phase | Call error | 0.02456341851784176 | 0.04288809418152392 | 0.03510924325876426 | 0.07075 | 65.2814% | 
 | Phase | Rate | 0.013237830778314192 | 0.016559478985699684 | 0.015137112961898413 | 0.02356 | 43.8123% | 
 | Phase | Recurrence | 0.03805237787576624 | 0.057369307895040716 | 0.06468874431778204 | 0.1129 | 66.2955% | 
 | Recurrence | Inheritance | 0.06398862004792112 | 0.20733411249346287 | 0.11281008877066492 | 0.188 | 65.9635% | 
 | Recurrence | Change | 0.043973214907819 | 0.12930564638322775 | 0.07560802055117678 | 0.1227 | 64.1620% | 
 | Recurrence | Event | 0.03553422827087556 | 0.05825798806742588 | 0.05370107001188063 | 0.1144 | 68.9386% | 
 | Recurrence | Call error | 0.026197584658005865 | 0.044621964011942225 | 0.0426584900078001 | 0.0817 | 67.9344% | 
 | Recurrence | Rate | 0.013716723284874164 | 0.016933792246170556 | 0.017157097455323317 | 0.02495 | 45.0232% | 
 | Recurrence | Recurrence | 0.042886929647222446 | 0.061371082594716235 | 0.08130028822855884 | 0.125 | 65.6905% | 
 | Validation | Inheritance | 0.06224983737717594 | 0.19594890555202057 | 0.11769782390582241 | 0.1877 | 66.8355% | 
 | Validation | Change | 0.040484321793835994 | 0.12092064585187248 | 0.07656750911151543 | 0.1195 | 66.1219% | 
 | Validation | Event | 0.048924905397140665 | 0.07149358442851188 | 0.0626756781551657 | 0.1267 | 61.3852% | 
 | Validation | Call error | 0.0357957862336146 | 0.05288436023987688 | 0.047020113570026 | 0.08898 | 59.7710% | 
 | Validation | Rate | 0.015940840134449963 | 0.01889256376586311 | 0.018550224933208674 | 0.02624 | 39.2498% | 
 | Validation | Recurrence | 0.05090195838863073 | 0.06742315636817253 | 0.07691390253957615 | 0.1288 | 60.4798% | 
 | Pooled | Inheritance | 0.05664913879028338 | 0.19820809451015217 | 0.11152121321104913 | 0.1783 | 68.2282% | 
 | Pooled | Change | 0.038262153014937586 | 0.12369876180994833 | 0.07381854961745313 | 0.1128 | 66.0797% | 
 | Pooled | Event | 0.037668957290964006 | 0.06014463217250794 | 0.05124409091910787 | 0.1114 | 66.1859% | 
 | Pooled | Call error | 0.028000105835505166 | 0.04574739710804482 | 0.04023072140126209 | 0.0786 | 64.3765% | 
 | Pooled | Rate | 0.014133555082965153 | 0.017358625193172626 | 0.016585992981021355 | 0.02465 | 42.6631% | 
 | Pooled | Recurrence | 0.043140926384096966 | 0.06090481616025791 | 0.07183072677636224 | 0.1204 | 64.1687% | 

Minimum loss headroom is 39.2498%.

## Decision and counterexample

**Needs A repair.** The archived winner receives 1.0 on all 896 checks. It models sibling configurations, phase bridges and repeat assignments but does not read focus, contrast, mosaic, trace or recur. Both the large pilot and the final sizing give that result. The four other controls all receive 0.0. The independent strong baseline fails inheritance and change across all five scopes.

The public conditional observation law leaves the cohort covariates unspecified. Here the marker errors range from 0.007 to 0.058, the independent risk is 0.055 to 0.18, and the orthogonal assay is available with probability 0.39 or 0.60. These legitimate settings allow the old strategy to pass. This finding applies to this independent distribution. It does not invalidate results on other distributions. The public and handoff documents should specify cohort stress ranges or a reproducible covariate sampling recipe without revealing hidden seeds. In particular specify marker outages around tract edges, clone and dropout frequencies and the mix of sibship sizes. Recheck fresh draws and the prior winner before fixing loss ceilings.

The following single-suite intervals would preserve 15% oracle room while rejecting the old strategy. Lower endpoints are inclusive and upper endpoints exclusive. Validate any new ceiling on independent draws.

| Scope | Axis | Oracle divided by 0.85 | Archived winner |
|---|---|---:|---:|
 | Tracts | Inheritance | 0.06403652925646502 | 0.11039629309011242 | 
 | Tracts | Change | 0.04333029638991786 | 0.0740860178654813 | 
 | Phase | Inheritance | 0.05232322114698217 | 0.10514367119041362 | 
 | Phase | Change | 0.0364324891539092 | 0.06881151975685752 | 
 | Recurrence | Inheritance | 0.0752807294681425 | 0.11281008877066492 | 
 | Recurrence | Change | 0.05173319400919882 | 0.07560802055117678 | 
 | Validation | Inheritance | 0.07323510279667758 | 0.11769782390582241 | 
 | Validation | Change | 0.04762861387510117 | 0.07656750911151543 | 
 | Pooled | Inheritance | 0.06664604563562751 | 0.11152121321104913 | 
 | Pooled | Change | 0.045014297664632455 | 0.07381854961745313 | 

## Reproduction

Run from the repository root on the specified ARM64 host. The native script replaces only the two task-specific verification job directories. The check script confirmed zero losses for perfect predictions across all 864 panels, rejection of six malformed prediction variants, class tie order and the double penalty for a wrong signed event. The binary prediction stream totals 22,442,176 bytes.

```bash
id=bme-130-nature-human-de-novo-mutation-rate
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for control in round1 strong static standalone-bypass nop
do
    bash "$b/run.sh" "$control"
done
docker run --rm --network none -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b/check.py:/check.py:ro" -e PYTHONPATH=/tests bmebench-b-$id:verify python3 /check.py
docker rmi -f bmebench-b-$id:verify
source /data/shared/envs/harbor-bench/bin/activate
bash "$b/native.sh"
python3 "$b/report.py"
```

