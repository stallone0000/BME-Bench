# Role A engineering report · Round 2

## Scope and grounding

This is a single offline inverse problem in T05_CSB on the ARM64 compbio-gpu base. The unchanged upstream decoder processes all 15 latent exemplars through cross-attention with 96 gene queries. The count head supplies the full-panel clean means and gene-specific inverse dispersions. The reference uses the state-dependent negative-binomial log likelihood, including measured zeros. Held-out genes retain their full-panel probability mass. The simulator and scorer obtain the calibration independently of the candidate's output. See PROVENANCE.md for the pinned source mapping. The packet electronics, synthetic buffer contrast and scoring regimes are benchmark extensions. No clinical validation or reproduction of the original training experiment is claimed.

The previous Role B report was reviewed in full. The initial Round 2 grader extends that implementation for self-testing. Role B should perform an independent blind review using the public manifest. Round 1 reports and archived evidence refer to a different contract.

## What changed

Each scored suite contains four regimes of 192 fields each and 658,944 physical cells before probes. A single call still returns joint cell probabilities and ambient fractions. Two cycles now share a four-address packet. Separate lane and cycle reversals yield 16 possible joint readout configurations. The index stream encodes the two address bits in separate positions. The chemistry switches between two unlabeled, reciprocal gene spectra in addition to the three unknown lots. Switching buffers also reverses the index convention. Each cartridge has its own fixed unknown wiring polarity.

A global complement of both address masks within a cartridge can be offset by flipping its wiring bit. Within-packet sums, tag evidence and the mask transition law alone cannot distinguish those explanations. Their consequences differ on the three physical tracks. A candidate must preserve tissue boundaries while using continuity to identify cells. Calling more active cells trades resting error against active error. A change attributed to capture or extracellular RNA instead of response alters imputation and ambient error. Discordant loss measures held-out expression where both registration and index convention are adverse. Boundary loss penalizes lost tissue detail. Both are scored on the original physical cells.

The RSS cap is 2048 MiB including the grader. At the largest probe, a dense table over four cells with 120 local hypotheses each and 16 registrations would require over 70 TiB in float64. The reference reuses a table of 16 possible pairs of recorded addresses per packet. It estimates the changing buffer spectrum from within-cartridge variation in packet totals, groups adjusted spectra by lot and refines capture using dispersion-weighted expected counts. Two temporal passes conditioned on cartridge polarity retain their evidence normalizers. Marginalization and three spatial message updates alternate. This is approximate inference with a finite ambient grid, estimated chemistry, a stationary switching approximation and no regime labels.

## Exact replay

The Harbor rollout in trial `bme-246-icml-scalable-single-cel__CCCzFuZ` yielded six successful file edits. The final two files, edit script and digests are in `a-controls/r1_winner/`. The archived grader passed 83/83 checks with reward 1.0. All 42 original metric records matched exactly under replay. See `r2/replay.json` and `r2/replay_check.log`. The Round 2 control copies the same two files directly. Its pairwise orientation model assumes one lane swap per cycle per band and stable cartridge chemistry. The tags now measure two different bits under a variable convention, and a count can originate in the adjacent cycle.

## Calibration and validation

The development seed bases were 43127193 and 917262843. Pilot runs in `r2/exploration/` used provisional limits. One pilot caught a tag tensor reshape error before calibration. Reducing updates alone had little effect. A hard assignment pilot also exhibited tie sensitivity to relabeling, so the selected strong control retains soft assignments. In the first design, abundant tags made fragmented-tissue registration less demanding. The final spectral and fragmented regimes both use reduced index coverage. `calibrate.json` and `calibrate2.json` measure losses with the final generators and provisional ceilings. Their provisional rewards are excluded.

The initial two-batch limits gave reward 1.0 on seed 1730045481, with four margins outside the target band (minimum 12.3%). After incorporating this draw in calibration, seed 2923238677 also passed every check, with resting margins of 14.32% and 13.72% for clock bursts and spectral shift. Both batches are now calibration data. The original thresholds, hashes, and results remain available under `r2/v1/` and `r2/v2/`.

The four-batch calibration in `r2/lock.py` uses the midpoint of the lowest and highest observed loss across those four batches. Divide by 0.805 per regime or 0.814 pooled, then round to five decimals for marginal and ambient losses and two decimals for expression losses. The pooled ceilings are stricter than the averages of the individual ceilings. Headroom is 100 × (1 − loss / ceiling). All comparisons use unrounded measured losses. Each freeze recorded hashes of the public files, tests and solution before drawing the next seed. The 720-second budget covers 768 fields, the maximum-size probe, calibration and invariance calls. The longer budget accounts for the increase from 432 scored fields and varying load on the shared host.

On the next draw (3366381369), 29 of 30 margins met the target. Sparse-index lineage had 14.40% headroom. The entire sparse-index sample from that draw joined the calibration data for that axis only. The remaining three samples retained their held-out role. The midpoint rule on the five sparse lineage measurements gave 0.02341, replacing 0.02316. No other ceiling changed, including the pooled ceiling. See `r2/v3/` and `r2/sparse.py`. The next sparse-index draw (4116707708) had 12.86% lineage and 14.56% active headroom. It passed all 67 checks on both runs. The two losses divided by 0.848, rounded up to five decimals, gave the final ceilings of 0.02406 and 0.02614. See `r2/v4/` and `r2/bounds.py`. The earlier sparse-index batches are calibration data. At these limits the second exploratory calibration batch has 25.73% lineage headroom, illustrating the sampling variation. The scored development suite is the one using 43127193.

After this last change a new seed was drawn for all 192 sparse-index fields. Both complete validation runs used that new sample and recomputed all pooled scores. The other three regimes and the pooled ceiling stayed frozen throughout sparse-index recalibration. Each final regime was held out from its own calibration. This is a stratified holdout, with several rounds of development calibration. It does not guarantee the same margin on every possible seed.

All five controls ran inside Docker on the identical scored fields before the last ceiling calibration. The original Docker logs and JSON files preserve their then-current ceilings. `r2/rescore.py` ran in the final Docker image, compared the full grader syntax trees excluding the ceiling table and contract digest, verified unchanged executable files and applied the final ceilings directly to every original unrounded measurement. See `r2/control-recheck.json` for final values and source hashes. Every verdict and failed metric count remained the same. The unchanged winner completed the suite in under the timeout, passed all 37 non-accuracy checks and failed all 30 losses. The strong and static controls passed those 37 checks and missed five losses in each regime and in the pool. The standalone bypass matched all reference losses and failed 15 execution checks.

The final sparse-index seed is 5372545677. The other validation regimes and probes use seed base 3366381369. Each validation draw was generated after its applicable ceilings were frozen. The development draw reproduced its calibration values exactly. Both fresh passes reproduced all 30 metric values exactly. The runtime ratio uses the slowest final verifier time. It was 8.84× with peak RSS at most 752.0 MiB.

| Docker run | Reward | Checks passed | Seconds | Peak MiB | Accuracy ceilings missed |
|---|---:|---:|---:|---:|---:|
| dev-locked | 1.0 | 67/67 | 81.46 | 752.0 | 0 |
| unseen1 | 1.0 | 67/67 | 81.07 | 752.0 | 0 |
| unseen2 | 1.0 | 67/67 | 80.56 | 751.6 | 0 |
| r1_winner | 0.0 | 37/67 | 469.52 | 917.9 | 30 |
| strong_competent_baseline | 0.0 | 42/67 | 137.68 | 752.2 | 25 |
| decoupled_or_static | 0.0 | 42/67 | 160.85 | 741.7 | 25 |
| standalone_bypass | 0.0 | 52/67 | 152.83 | 742.0 | 0 |
| nop | 0.0 | 9/19 | 0.04 | 512.2 | aborted |

Headroom percentages below give development / fresh, using the same ceilings.

| Regime | Lineage | Active | Resting | Ambient | Discordant | Boundary |
|---|---:|---:|---:|---:|---:|---:|
| Sparse index | 22.58 / 20.01 | 20.22 / 21.60 | 22.68 / 18.40 | 19.85 / 19.52 | 23.28 / 17.19 | 21.48 / 17.27 |
| Clock bursts | 20.26 / 17.15 | 22.88 / 21.26 | 17.70 / 17.15 | 19.82 / 19.38 | 21.85 / 18.19 | 21.48 / 17.46 |
| Spectral shift | 21.88 / 15.84 | 20.99 / 17.70 | 20.79 / 17.48 | 19.60 / 18.64 | 21.59 / 16.39 | 21.70 / 15.18 |
| Fragmented tissue | 18.54 / 19.43 | 18.40 / 21.17 | 21.63 / 19.04 | 19.58 / 19.22 | 19.52 / 20.80 | 18.56 / 19.81 |
| Pooled | 19.12 / 16.94 | 19.31 / 19.42 | 20.44 / 17.87 | 18.79 / 18.26 | 20.14 / 17.35 | 19.69 / 16.36 |

Control losses below are ratios to the final ceilings. A value above one fails.

| Control | Regime | Lineage | Active | Resting | Ambient | Discordant | Boundary |
|---|---|---:|---:|---:|---:|---:|---:|
| r1_winner | Sparse index | 16.219 | 13.141 | 9.056 | 1.671 | 14.717 | 6.275 |
| r1_winner | Clock bursts | 15.109 | 12.099 | 8.341 | 1.665 | 13.608 | 5.657 |
| r1_winner | Spectral shift | 20.375 | 15.563 | 11.307 | 1.873 | 18.086 | 7.464 |
| r1_winner | Fragmented tissue | 10.200 | 9.313 | 6.090 | 1.787 | 10.265 | 6.291 |
| r1_winner | Pooled | 14.840 | 12.277 | 8.377 | 1.769 | 13.791 | 6.474 |
| strong_competent_baseline | Sparse index | 1.187 | 1.201 | 1.079 | 0.830 | 1.179 | 1.158 |
| strong_competent_baseline | Clock bursts | 1.374 | 1.276 | 1.245 | 0.854 | 1.328 | 1.214 |
| strong_competent_baseline | Spectral shift | 1.197 | 1.150 | 1.131 | 0.834 | 1.182 | 1.141 |
| strong_competent_baseline | Fragmented tissue | 1.242 | 1.184 | 1.106 | 0.839 | 1.226 | 1.220 |
| strong_competent_baseline | Pooled | 1.274 | 1.220 | 1.145 | 0.849 | 1.251 | 1.202 |
| decoupled_or_static | Sparse index | 1.507 | 1.271 | 1.346 | 0.896 | 1.378 | 1.121 |
| decoupled_or_static | Clock bursts | 1.454 | 1.294 | 1.364 | 0.895 | 1.374 | 1.096 |
| decoupled_or_static | Spectral shift | 2.535 | 2.100 | 2.167 | 0.990 | 2.265 | 1.506 |
| decoupled_or_static | Fragmented tissue | 1.430 | 1.201 | 1.284 | 0.908 | 1.379 | 1.199 |
| decoupled_or_static | Pooled | 1.697 | 1.450 | 1.503 | 0.933 | 1.583 | 1.242 |

## Controls

* The strong control retains full buffer and lot estimation, soft temporal registration over all 16 joint masks and spatial estimation of the wiring posterior. It conditions packet registration on that wiring posterior and field-level population frequencies. It passes soft evidence to the three tracks and refits after chemistry updates. This separates local spatial evidence from packet assignment.
* The static control estimates buffer-dependent index polarity but fits one capture spectrum per lot. Registration and spatial feedback remain active.
* The standalone control evaluates the decoder and count-head algebra through their component layers. It runs the same statistical estimator while omitting the required module calls.
* The untouched starter exercises panel calibration and raises the supplied unimplemented-method exception on reconstruction.

## Independent checks and limits

The private audit checks packet depth, simulated routing, per-gene conservation, tag mapping, zero loss at truth and all six nontrivial scores against a second calculation. Complementing tag bins on alternating cartridges changed reference outputs by less than 1.4 × 10⁻¹⁴. On a two-packet cartridge the factorized observation calculation matched enumeration of all 512 joint mask and polarity histories at relative tolerance 1e−12. These are authoring diagnostics only. The public smoke test checks one twelve-cell fixture. See `r2/audit-final.log` and `r2/preflight.log`.

Execution hooks, input snapshots and relabeling probes detect the tested bypasses. A preliminary repeat wrapper was edited while running and reported a shell parsing error after saving its complete Docker result. The final script passed bash syntax checks and the final trials ran in separate clean containers. The shared Python interpreter provides limited isolation, and these checks cannot prove the absence of arbitrary malicious behavior. Margins on the measured fields do not guarantee identical margins for a different simulator.

## Reproduction

From this authoring directory, the wrapper builds the required image, runs short-lived network-isolated containers with the requested two-CPU and thread limits, and removes its named container on interruption. Evidence is in `r2/`. Use fresh run labels to preserve the original records.

```bash
./run2 build
./run2 bash -ec 'bash /solution/solve.sh; python3 smoke.py; python3 /evidence/audit.py'
./trial2 oracle repeat-dev
./trial2 oracle repeat-validation "$(cat r2/fresh_seed)" 0 "$(cat r2/sparse_seed)"
for arm in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
    ./trial2 "$arm" "repeat-$arm"
done
docker rmi -f bmebench-a-bme-246-icml-scalable-single-cell-gene-exp:r2 || true
```
