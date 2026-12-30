# Independent fMRI recovery review

## Scope and freeze

All nine public SHA-256 values matched PUBLIC-HANDOFF.md. I found no paper, repository or machine identifiers in those files. The authorized neuro-signal ARM64 base inherits root. This CPU inverse problem uses the vendored component partition, roll, rotary and patch convolution operators, nonlinear temporal and spatial scans, and scanner normalization. No clinical outcome is inferred.

I moved the existing tests aside unread and wrote the generator, worker and scoring program before inspecting the solution. The first launch exposed a component/sample axis error in my direct Pearson calculation. The sole correction after the initial freeze transposes those axes before flattening. See b-freeze-v2.sha256 for the evaluated files. The erroneous launch is excluded. The limits, seeds and workloads were unchanged.

## Method

Each run samples Gaussian traces with the calibrated time kernel, changing shared coupling and component loadings. Direct sample Pearson matrices supply both truths. A private frozen encoder computes the corrupted oriented archive and the noiseless canonical targets. The twelve rows in regimes.py cover the two motion boundaries, varying leakage, acquisition gaps, rapid oscillations, background covariance, sparse fine readings, regular row loss, a two-window dip, high noise, a 36-sample archive and sign-changing coupling. Each has equal weight.

Each record goes to a fresh CPU interpreter with one numerical thread. The verifier authenticates locked files and prefixes, checks both entry points, unchanged inputs, tensor representation and finiteness, then reads fixed-size numerical output. Independent scatter pooling, spectral tests, diagonal, symmetry, magnitude and power checks gate each run. The six errors use the public definitions including unscaled pooling. All 91 checks are mandatory. A 570 s guard defaults to zero on failure. Memory is sampled at 50 ms intervals. Manual controls also use a 3 GiB cgroup. The public contract allows custom inverse methods. The private encoder runs in acquisition and scoring regardless of the candidate's implementation. Shared root and sampled memory checks cannot guarantee containment of malicious code or detection of brief peaks. Malformed outputs and source tampering are tested separately. The contract specifies only valid records and permits future samples.

## Native Harbor 0.28.0

| Agent | Reward | Verification seconds | Exceptions | Peak sampled bytes | Trial |
|---|---:|---:|---:|---:|---|
| oracle | 1.0 | 181.720723 | 0 | 841588736 | bme-129-recomb-hierarchical-spat__sJUkMEL |
| nop | 0.0 | 67.856046 | 0 | 620027904 | bme-129-recomb-hierarchical-spat__kufeoN5 |

The configured 600 seconds gives 3.302× the observed oracle duration. Four times that duration is 726.882892 seconds. The host was shared with concurrent jobs.

## Discrimination

| Method | Reward | Passed | Failed | Physical passes | Failed quantitative families |
|---|---:|---:|---:|---:|---|
| oracle | 1.0 | 91 | 0 | 12 | none |
| nop | 0.0 | 1 | 90 | 0 | Archive, Change, Missing, Motion, Short, System |
| standalone | 0.0 | 13 | 78 | 12 | Archive, Change, Missing, Motion, Short, System |
| static | 0.0 | 13 | 78 | 12 | Archive, Change, Missing, Motion, Short, System |
| strong | 1.0 | 91 | 0 | 12 | none |
| round-1 | 0.0 | 31 | 60 | 12 | Archive, Change, Missing, Motion, Short, System |
| round-0 | 0.0 | 13 | 78 | 12 | Archive, Change, Missing, Motion, Short, System |
| nonfinite | 0.0 | 1 | 90 | 0 | Archive, Change, Missing, Motion, Short, System |
| tamper | 0.0 | 0 | 1 | 0 | none |

The private controls were retained from the earlier independent review. Standalone computes local NumPy correlations without the instrument. Static uses pilot offsets and constant power. Strong conditions a Gaussian process on means and pilots, searches 128 orientations at six powers through both stages, corrects interference and flips signs, then fits QR contrasts and power in two bounded L-BFGS-B stages of 200 and 350 iterations. Round-1 uses the archived half-power initialization. Round-0 omits polarity recovery. Nop leaves the starter untouched. Nonfinite injects NaNs. Tamper changes rotary.py and fails before any workloads. Unavailable scores count as failures.

## Numerical evidence

Margin is 100 × (1 − oracle / ceiling). A margin under 15% misses the requested calibration. Errors and ceilings use round-trip float precision.

| Run | Axis | Oracle | Strong | Ceiling | Margin % |
|---|---|---:|---:|---:|---:|
| early_motion | Short | 0.01323978100770782 | 0.013362044763469201 | 0.036 | 63.222831 |
| early_motion | Archive | 0.005152566372120282 | 0.00526834564586742 | 0.0101 | 48.984491 |
| early_motion | Change | 0.01693821970143462 | 0.01706494295391762 | 0.045 | 62.359512 |
| early_motion | System | 0.006378638295256404 | 0.006112088927429458 | 0.015 | 57.475745 |
| early_motion | Missing | 0.006974934127781263 | 0.007341440311274912 | 0.0171 | 59.210912 |
| early_motion | Motion | 0.0010174814116369025 | 0.0009871490908372035 | 0.00412 | 75.303849 |
| late_motion | Short | 0.016820799556828924 | 0.01844521250960859 | 0.036 | 53.275557 |
| late_motion | Archive | 0.005338175201161937 | 0.005720670170630725 | 0.0101 | 47.146780 |
| late_motion | Change | 0.019791754464445418 | 0.021890417814773584 | 0.045 | 56.018323 |
| late_motion | System | 0.007130045286835897 | 0.007774585341586084 | 0.015 | 52.466365 |
| late_motion | Missing | 0.0072904297823421695 | 0.007755246858631854 | 0.0171 | 57.365908 |
| late_motion | Motion | 0.001947324172293004 | 0.0019018200504722549 | 0.00412 | 52.734850 |
| drift | Short | 0.015417694575791988 | 0.017408891967481514 | 0.036 | 57.173071 |
| drift | Archive | 0.005513891711579728 | 0.005913145076069662 | 0.0101 | 45.407013 |
| drift | Change | 0.018250184489516416 | 0.020911255037147636 | 0.045 | 59.444034 |
| drift | System | 0.005707713135089486 | 0.00654672730824031 | 0.015 | 61.948579 |
| drift | Missing | 0.0068135869628368866 | 0.007286710869330779 | 0.0171 | 60.154462 |
| drift | Motion | 0.00159321362941573 | 0.0016509168326711563 | 0.00412 | 61.329766 |
| gaps | Short | 0.011060537279367488 | 0.01213799934209866 | 0.036 | 69.276285 |
| gaps | Archive | 0.004524358204718501 | 0.0047083855094205845 | 0.0101 | 55.204374 |
| gaps | Change | 0.014498037141078467 | 0.016075490663293363 | 0.045 | 67.782140 |
| gaps | System | 0.00561966663288968 | 0.006011523368153796 | 0.015 | 62.535556 |
| gaps | Missing | 0.007176924135693736 | 0.007440650328424437 | 0.0171 | 58.029683 |
| gaps | Motion | 0.0010381288982801533 | 0.0010372840614758505 | 0.00412 | 74.802697 |
| short_period | Short | 0.016955679244616405 | 0.019804476299247163 | 0.036 | 52.900891 |
| short_period | Archive | 0.005391397138874134 | 0.005842296714896787 | 0.0101 | 46.619830 |
| short_period | Change | 0.019753880294012472 | 0.024365646456580722 | 0.045 | 56.102488 |
| short_period | System | 0.006144786112855824 | 0.007701689343145315 | 0.015 | 59.034759 |
| short_period | Missing | 0.00816359284369434 | 0.008900428361028116 | 0.0171 | 52.259691 |
| short_period | Motion | 0.001557146881029681 | 0.0016898723342181293 | 0.00412 | 62.205173 |
| background | Short | 0.01562812142348099 | 0.019909196276890424 | 0.036 | 56.588552 |
| background | Archive | 0.005644720687142075 | 0.0060781267811733635 | 0.0101 | 44.111676 |
| background | Change | 0.01977015135949871 | 0.026056402712848602 | 0.045 | 56.066330 |
| background | System | 0.0070527136872910665 | 0.009307774595826917 | 0.015 | 52.981909 |
| background | Missing | 0.007912377485497177 | 0.008555950024788105 | 0.0171 | 53.728787 |
| background | Motion | 0.0018445577279237045 | 0.0019172949305394948 | 0.00412 | 55.229181 |
| sparse | Short | 0.012081368269358262 | 0.013647887900002799 | 0.036 | 66.440644 |
| sparse | Archive | 0.004817459121809358 | 0.005034869700637459 | 0.0101 | 52.302385 |
| sparse | Change | 0.014803144949146247 | 0.016731812612772345 | 0.045 | 67.104122 |
| sparse | System | 0.00537127609549676 | 0.0065522041295577186 | 0.015 | 64.191493 |
| sparse | Missing | 0.007765088436817386 | 0.00807046662560035 | 0.0171 | 54.590126 |
| sparse | Motion | 0.0015857960057985975 | 0.0017213473298207113 | 0.00412 | 61.509806 |
| row_loss | Short | 0.01508899183302584 | 0.017420783121684463 | 0.036 | 58.086134 |
| row_loss | Archive | 0.004175388885118724 | 0.004552638906575939 | 0.0101 | 58.659516 |
| row_loss | Change | 0.017476886869344753 | 0.02018131374379348 | 0.045 | 61.162474 |
| row_loss | System | 0.008103375784992086 | 0.009801005593205707 | 0.015 | 45.977495 |
| row_loss | Missing | 0.00862511125810311 | 0.009140766052953218 | 0.0171 | 49.560753 |
| row_loss | Motion | 0.0019077280683372853 | 0.0018207830116298283 | 0.00412 | 53.695921 |
| dropout | Short | 0.013310104379077804 | 0.014091319198096497 | 0.036 | 63.027488 |
| dropout | Archive | 0.0056429102696679626 | 0.00587797005933376 | 0.0101 | 44.129601 |
| dropout | Change | 0.01604221537404488 | 0.01724535498957364 | 0.045 | 64.350633 |
| dropout | System | 0.0056021450997793066 | 0.006205309022874546 | 0.015 | 62.652366 |
| dropout | Missing | 0.007602280314263244 | 0.007911130137870509 | 0.0171 | 55.542220 |
| dropout | Motion | 0.001257393731626387 | 0.0012919403356894395 | 0.00412 | 69.480735 |
| noisy | Short | 0.015337050405958326 | 0.01614144416687419 | 0.036 | 57.397082 |
| noisy | Archive | 0.005664336792761344 | 0.00582873779017801 | 0.0101 | 43.917457 |
| noisy | Change | 0.019719280593586953 | 0.021299884620616705 | 0.045 | 56.179376 |
| noisy | System | 0.005638069534819067 | 0.0070069968869327925 | 0.015 | 62.412870 |
| noisy | Missing | 0.009319412341504732 | 0.00930803108293831 | 0.0171 | 45.500513 |
| noisy | Motion | 0.002473610223015547 | 0.002483262393280472 | 0.00412 | 39.960917 |
| long | Short | 0.018840956726094805 | 0.023386206954174944 | 0.045 | 58.131207 |
| long | Archive | 0.004500054297600487 | 0.004849075220005614 | 0.0101 | 55.445007 |
| long | Change | 0.02252926249211998 | 0.02963891704736494 | 0.056249999999999994 | 59.947978 |
| long | System | 0.007570566798621844 | 0.010238690658602232 | 0.01875 | 59.623644 |
| long | Missing | 0.007813872949450844 | 0.008007908888334152 | 0.0171 | 54.304837 |
| long | Motion | 0.0016999521692546802 | 0.0015673617598009593 | 0.00412 | 58.739025 |
| switch | Short | 0.017992645105565898 | 0.01963047778339065 | 0.036 | 50.020430 |
| switch | Archive | 0.0038100677426531736 | 0.004023504473385139 | 0.0101 | 62.276557 |
| switch | Change | 0.021238864661853214 | 0.023730455784652344 | 0.045 | 52.802523 |
| switch | System | 0.00875700034934132 | 0.009515315065815608 | 0.015 | 41.619998 |
| switch | Missing | 0.007048197196410555 | 0.0073285934433142 | 0.0171 | 58.782473 |
| switch | Motion | 0.0020269867860223433 | 0.0019241153477641498 | 0.00412 | 50.801292 |
| pooled | Short | 0.01531541484763089 | 0.017413822070354197 | 0.0271 | 43.485554 |
| pooled | Archive | 0.005051270018887464 | 0.0053462996300565665 | 0.0081 | 37.638642 |
| pooled | Change | 0.018557092612072952 | 0.02163841447863726 | 0.03205 | 42.099555 |
| pooled | System | 0.006676251954346742 | 0.007877803780508624 | 0.012 | 44.364567 |
| pooled | Missing | 0.007740866632371447 | 0.008117205404941673 | 0.0115 | 32.688116 |
| pooled | Motion | 0.00171082230348204 | 0.0017126341287839587 | 0.00262 | 34.701439 |

## Findings and replay

- Harbor oracle verification took 181.720723 s. The 600 s timeout falls short of 4× (726.882892 s).
- The strong control scored 1.0 on all 91 checks, including all 78 numerical limits.

The smallest oracle margin is 32.688116% on pooled Missing.

The full strong replay is the counterexample. It preserves all physical constraints and meets every ceiling. The following lower bounds on ceilings retain 15% margin on this draw alone. The local calculation divides by F where applicable before taking maxima.

| Axis | Local minimum ceiling | Strong local maximum after scaling | Pooled minimum ceiling | Strong pooled |
|---|---:|---:|---:|---:|
| Short | 0.021167817771253997 | 0.019909196276890424 | 0.018018135114859873 | 0.017413822070354197 |
| Archive | 0.006663925638542758 | 0.0060781267811733635 | 0.00594267061045584 | 0.0053462996300565665 |
| Change | 0.024986899602180253 | 0.026056402712848602 | 0.021831873661262297 | 0.02163841447863726 |
| System | 0.01030235335216626 | 0.009801005593205707 | 0.007854414063937344 | 0.007877803780508624 |
| Missing | 0.010964014519417331 | 0.00930803108293831 | 0.009106901920436996 | 0.008117205404941673 |
| Motion | 0.0029101296741359376 | 0.002483262393280472 | 0.0020127321217435763 | 0.0017126341287839587 |

For repair, test higher leakage combined with larger gaps and sparse observations across multiple independent draws. Improve the inverse where the baseline and oracle overlap before setting common limits. Preserve the public envelope and verify both methods again on fresh seeds. The current suite has substantial headroom even with the simpler solver.

Repeat the timing on an idle host to quantify contention. If the duration persists, reduce verification overhead or align the public timeout, guard and task configuration with the measured fourfold budget.

From the repository root, replay all twelve seeds in tests/regimes.py with the commands below. The table identifies every individual and pooled counterexample. Retain all twelve runs for pooled comparisons.

```bash
id=bme-129-recomb-hierarchical-spatio-tempora
bash authoring/$id/b-controls/native-v2.sh oracle nop
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/replay.sh standalone static strong round-1 round-0 nonfinite tamper
docker rmi -f bmebench-b-$id:verify || true
```
