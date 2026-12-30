# Role A engineering report · Round 1

## Scope

This single CPU task extends the upstream reconstruction experiment. The unchanged gene-query decoder projects the supplied latent tokens and runs its terminal cross-attention block. The negative-binomial transformer head supplies full-panel expression probabilities and gene-specific inverse dispersions. The simulator, reference and independently calculated held-out losses all depend on this calibration. The local source revision and file mapping are recorded in PROVENANCE.md.

The spatial layout, two-lane instrument, capture chemistry and losses are synthetic benchmark extensions. This is an in silico inverse problem with no clinical claims. There is no diffusion training, learned checkpoint download, fitted predictor dataset or GPU requirement. The build uses the ARM64 compbio-gpu base. The single public fixture only exercises the interface.

## Why the previous solution loses

I read the full previous B report and recovered all three workspace-writing commands from the successful Harbor rollout. The original commands and resulting final files are preserved in `a-controls/r0_winner/`. Running that submission against the archived task scored 1.0 on 32/32 checks. All 12 recorded regime metric dictionaries and six pooled metric dictionaries matched the original job exactly. See `r1/replayed.json` and the hashes in the control README.

That implementation uses an empirical spike prior, iterated negative-binomial calibration, two adaptive tissue chains and a continuous-load grid with jitter and resets. It assumes that a count row describes one cell and a gene has one efficiency throughout the field. The same API now presents two separately registered readouts. A slot can contain the correct cell, its mate, or parts of both. Even a perfectly registered row can exhibit a lot-specific spectral bias. The unchanged winner still returns valid outputs and passes the invariance tests. Its failure measures the cost of those assumptions.

## Experimental design

Each suite has 432 scored fields of 2,048 physical cells, or 884,736 reconstructions before checks. Each field uses its own calibration. Three independently ordered biological and collection channels intersect paired lanes on two-lane cartridges. The hidden orientation evolves separately for each readout, with switching rates that can change mid-run. Sparse index reads can be wrong or absent. Cartridges share three unlabeled lot signatures, with spikes reporting only the common field response. Masking is stratified across families of gene queries. The six regimes stress weak indexing, faster orientation changes, stronger chemistry differences, reduced coverage, short biological domains and heterogeneous depth with skewed prevalence.

The clean targets precede both technical effects. Probability mass placed on activation can lower active loss while raising resting loss. Tissue smoothing can improve lineage assignment and simultaneously degrade boundary reconstruction. Explaining a signal as ambient changes both estimated contamination and state evidence. The split loss isolates withheld-gene reconstruction when the recorded halves originate from different cells. Boundary membership uses physical tissue edges. The two populations can overlap.

The oracle uses paired totals to estimate recurring capture spectra without committing to a lane assignment. For each possible pair of orientations it evaluates both halves using the gene-specific count likelihood. The temporal orientation model combines tag counts and evidence from both candidate cells. Removing local evidence before returning a message prevents double counting. The three physical track estimates feed back into registration. The code updates dispersion-weighted capture estimates using paired expectations. This is approximate inference with discretized fractions, a stationary approximation for switching and estimated transition rates. It has no access to the true switches, lot IDs, states, regimes or seeds.

The 12,288-cell probe exercises bounded memory. A table of all pairs of 135 state and fraction hypotheses at every cycle and four orientations would alone require over 3 GiB in float64. Factorization allows exact summation over paired local assignments conditional on the incoming distributions. Inference is offline as stated in the contract.

## Verification and limitations

The grader checks immutable files and the decoder prefix, observes both forward methods on a probe, checks sensitivity to relabeled latent states, and checks immutability, repeatability, permutation invariance, numerical limits and resource use. Forward observation and causal perturbation discriminate the tested alternatives. They do not establish malicious-code isolation in a shared interpreter. The independent `r1/audit.py` examines the generator before masking, verifies both orientation assignments and exact per-gene pair conservation, and verifies zero losses at the true labels. Reversing a complete readout and its tags on alternate cartridges changed oracle outputs by less than 1.5 × 10⁻¹⁴ across the six audit fields. This last diagnostic adds no scoring rule.

The strong control fits all three lots and uses the paired negative-binomial model and both index chains. It computes soft registration using a population prior at each capture update, then performs spatial estimation. It omits feedback from spatial context into the orientation posterior. The static control retains full registration feedback with one field-wide gain curve. The standalone control recomputes the decoder and head algebra through their submodules. It keeps the entire statistical estimator. The nop leaves the starter untouched.

Development uses seed base 163117. A second calibration batch used 995132. The preliminary logs cal1 and cal2 were collected against the old cutoffs to estimate scale. Those provisional rewards have no role in the final verdict. Per-regime limits are the two-batch average divided by 0.805, pooled limits by 0.825, rounded for publication. The private fresh seed base 638928929 was drawn after the limits were frozen. It changes every scored panel and biology seed while preserving the probe checks. Independent validation is evidence for these tested samples and does not guarantee a particular margin under a different simulator.

## Reproduction

Run from this authoring directory. The wrapper builds the required r1 tag and starts two-CPU, two-thread, network-isolated, automatically removed containers with a 3 GiB cgroup limit. The trap removes the named container on interruption. The default trial calls the shipped test script. The fresh branch copies the same verifier and changes only its base seed. Complete measured logs and JSON results are in `r1/`. Earlier authoring notes in `round0/` and the previous B and C reports concern the archived version.

```bash
./run build
./run bash -ec 'bash /solution/solve.sh; python3 smoke.py; python3 /evidence/audit.py'
for repeat in 1 2; do
    ./trial oracle "dev$repeat"
    ./trial oracle "validation$repeat" "$(cat r1/fresh_seed)"
done
for arm in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
    ./trial "$arm" "$arm"
done
python3 r1/replay_check.py
python3 r1/preflight.py
python3 r1/summary.py
docker rmi -f bmebench-a-bme-246-icml-scalable-single-cell-gene-exp:r1 || true
```

## Deterministic oracle checks

| Oracle run | Passed | Reward | Seconds | 600 s / elapsed | Peak MiB | Score SHA-256 prefix |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | 26/26 | 1.0 | 86.478 | 6.94× | 831.06 | d112e7e77a9dc4cf |
| dev2 | 26/26 | 1.0 | 66.269 | 9.05× | 851.91 | d112e7e77a9dc4cf |
| validation1 | 26/26 | 1.0 | 64.218 | 9.34× | 831.04 | 7232e5cf696fc4ce |
| validation2 | 26/26 | 1.0 | 65.146 | 9.21× | 851.91 | 7232e5cf696fc4ce |

The two pairs agree exactly on the full-precision regime and pooled arrays. The slowest evaluator run used 86.478 s, giving 6.94× runtime headroom. Peak oracle process RSS was 851.91 MiB. Times come from the verifier's internal wall clock and exclude container startup, solution installation and interpreter imports. The runtime cap is external to the scoring arithmetic.

## Discrimination on the published task

| Control | Passed | Reward | Regimes failed | Pooled losses above cap |
| --- | --- | --- | --- | --- |
| r0_winner | 14/26 | 0.0 | 6 | lineage, active, resting, ambient, split, boundary |
| strong_competent_baseline | 16/26 | 0.0 | 6 | lineage, active, split, boundary |
| decoupled_or_static | 15/26 | 0.0 | 6 | lineage, active, resting, split, boundary |
| standalone_bypass | 25/26 | 0.0 | 0 | None |
| nop | 2/26 | 0.0 | Skipped | Skipped |

| Control | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 0.376401 | 0.332512 | 0.273529 | 0.176154 | 567.846530 | 614.476976 |
| strong_competent_baseline | 0.038919 | 0.041254 | 0.036376 | 0.099181 | 63.042201 | 150.617914 |
| decoupled_or_static | 0.054648 | 0.048709 | 0.057073 | 0.112638 | 85.562676 | 165.019968 |
| standalone_bypass | 0.030132 | 0.030521 | 0.032347 | 0.096939 | 48.729697 | 120.604660 |
| Pooled ceiling | 0.0366 | 0.0371 | 0.039 | 0.1174 | 59.7 | 147.4 |

The unchanged winner exceeds all 36 regime ceilings and all six pooled ceilings. The first three controls pass every API, integrity, invariance, scale and resource probe. Their failures are numerical. The bypass has exactly the oracle score array and loses only the forward execution gate. The starter raises its original exception on the API probe. The verifier reports subsequent skips as failed checks.

## All losses and margins

Headroom is 100 × (1 − loss / ceiling). For each axis the binding regime is the one with the least relative headroom. Each pooled cap is stricter than the average of the corresponding six regime caps. Hence winning all regime checks alone does not imply a pooled pass.

The twelve binding margins per suite span 15.55% through 19.09% across the two seed sets. Two nonbinding checks on the independent validation set exceed 24% slightly, active on the partial panel and split reconstruction on short islands. The largest margin is 24.31%. The thresholds were frozen before that run and were kept unchanged.

### Development

| Loss | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Index dropout | 0.031108 | 0.028144 | 0.033438 | 0.098116 | 50.022059 | 127.896647 |
| Rapid reversals | 0.027377 | 0.029512 | 0.034191 | 0.097668 | 48.683328 | 126.260854 |
| Lot contrast | 0.030173 | 0.027150 | 0.030124 | 0.099900 | 45.066355 | 114.717981 |
| Partial panel | 0.030909 | 0.026961 | 0.030078 | 0.099554 | 47.737604 | 131.375991 |
| Short islands | 0.034446 | 0.031514 | 0.035508 | 0.087442 | 51.906114 | 103.601598 |
| Depth and prevalence skew | 0.026777 | 0.039842 | 0.030740 | 0.098956 | 48.962725 | 119.774888 |
| Pooled | 0.030132 | 0.030521 | 0.032347 | 0.096939 | 48.729697 | 120.604660 |

| Headroom | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Index dropout | 21.64% | 20.50% | 17.03% | 19.84% | 20.35% | 20.16% |
| Rapid reversals | 17.79% | 22.34% | 20.49% | 19.55% | 18.73% | 18.17% |
| Lot contrast | 17.11% | 18.71% | 20.93% | 19.24% | 22.83% | 22.80% |
| Partial panel | 20.95% | 21.85% | 20.85% | 19.58% | 20.96% | 20.52% |
| Short islands | 20.45% | 20.01% | 19.12% | 19.33% | 19.77% | 19.56% |
| Depth and prevalence skew | 19.83% | 16.47% | 15.55% | 19.09% | 19.34% | 19.51% |
| Pooled | 17.67% | 17.73% | 17.06% | 17.43% | 18.38% | 18.18% |

### Fresh validation

| Loss | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Index dropout | 0.032213 | 0.028806 | 0.033931 | 0.099152 | 50.821494 | 128.783555 |
| Rapid reversals | 0.026198 | 0.030466 | 0.035644 | 0.098357 | 46.976532 | 123.942525 |
| Lot contrast | 0.030663 | 0.026521 | 0.028988 | 0.100503 | 47.323603 | 118.839286 |
| Partial panel | 0.032658 | 0.026185 | 0.030099 | 0.100443 | 49.530965 | 137.330776 |
| Short islands | 0.034840 | 0.031268 | 0.034804 | 0.086481 | 48.971715 | 99.109842 |
| Depth and prevalence skew | 0.025920 | 0.039709 | 0.030485 | 0.097363 | 48.868632 | 120.062048 |
| Pooled | 0.030415 | 0.030492 | 0.032325 | 0.097050 | 48.748824 | 121.344672 |

| Headroom | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Index dropout | 18.86% | 18.63% | 15.80% | 18.99% | 19.07% | 19.61% |
| Rapid reversals | 21.33% | 19.83% | 17.11% | 18.98% | 21.58% | 19.67% |
| Lot contrast | 15.76% | 20.60% | 23.92% | 18.75% | 18.97% | 20.03% |
| Partial panel | 16.48% | 24.10% | 20.79% | 18.87% | 18.00% | 16.92% |
| Short islands | 19.54% | 20.64% | 20.72% | 20.22% | 24.31% | 23.05% |
| Depth and prevalence skew | 22.40% | 16.75% | 16.25% | 20.39% | 19.49% | 19.31% |
| Pooled | 16.90% | 17.81% | 17.11% | 17.33% | 18.34% | 17.68% |

### Regime losses of the two main challengers

| r0_winner | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Index dropout | 0.373941 | 0.313154 | 0.284273 | 0.173530 | 575.390814 | 627.176212 |
| Rapid reversals | 0.364174 | 0.316008 | 0.275385 | 0.173929 | 572.574419 | 622.794011 |
| Lot contrast | 0.410411 | 0.350161 | 0.317535 | 0.180797 | 595.983431 | 631.188648 |
| Partial panel | 0.366511 | 0.317743 | 0.281851 | 0.173997 | 562.168243 | 616.250024 |
| Short islands | 0.375448 | 0.335434 | 0.259865 | 0.176000 | 555.248791 | 601.344914 |
| Depth and prevalence skew | 0.367920 | 0.362576 | 0.222268 | 0.178668 | 545.713485 | 588.108049 |
| Pooled | 0.376401 | 0.332512 | 0.273529 | 0.176154 | 567.846530 | 614.476976 |

| strong_competent_baseline | Lineage | Active | Resting | Ambient | Split | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| Index dropout | 0.041424 | 0.037632 | 0.039603 | 0.101012 | 66.221122 | 163.566946 |
| Rapid reversals | 0.036790 | 0.041014 | 0.039905 | 0.100180 | 65.810009 | 162.339861 |
| Lot contrast | 0.037528 | 0.034149 | 0.035545 | 0.102248 | 56.935858 | 139.307618 |
| Partial panel | 0.039728 | 0.035265 | 0.035399 | 0.102225 | 61.228360 | 161.975732 |
| Short islands | 0.042174 | 0.041029 | 0.037794 | 0.088880 | 64.215932 | 125.355076 |
| Depth and prevalence skew | 0.035867 | 0.058435 | 0.030012 | 0.100539 | 63.841923 | 151.162251 |
| Pooled | 0.038919 | 0.041254 | 0.036376 | 0.099181 | 63.042201 | 150.617914 |
