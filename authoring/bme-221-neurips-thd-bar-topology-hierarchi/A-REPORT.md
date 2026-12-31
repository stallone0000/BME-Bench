# Role A · Round 2 · bme-221-neurips-thd-bar-topology-hierarchi

**Ready for independent verification.** This is a CPU inverse problem on a synthetic acquisition system. It uses the upstream scalp partition, grouping, expansion, residual refinement and unshifted causal context described in PROVENANCE.md. I verified the prefetched commit a7d86eb307b7f8f1df1884a31910b27e68effdfb. The ten upstream definitions in r2/source.log match the public abstract syntax trees exactly. Both public model files and the smoke input are identical to the Round 1 archive. The acquisition faults and the performance limits are benchmark constructs. No patient data or clinical validation is claimed.

## Why the old method fails

The Round 1 winner conditions on one shared pickup and a five-token path per electrode. It treats the reported sample order and scale as reliable and tracks independent contact gains. For the new recorder, 30 pairs of leads separated by 45 canonical positions share a hidden circular read offset and range setting. Their pairing crosses anatomical subtrees. Settings survive missing packets. A hidden episode raises both the reconfiguration rate and the reset probability for leakage from the three monitors. Broadband monitor evidence nearly disappears in blocks. A change of phase and range can then resemble a new local token, pickup state or contact. The same sample can support competing explanations. The 30 synchronous electrodes can also be lost.

An initial nine-lane pilot left enough redundancy for Gaussian spatial prediction to match the categorical predictor. Trials with smaller lanes, different monitor support and signal scales are retained separately. The final task uses small local signals against a stronger common background. Accuracy on retuned leads is explicitly scored. The oracle makes a first posterior from synchronized channels, evaluates joint offset and range evidence including reset uncertainty, revisits ambiguous pairs using confident leads, and updates token probabilities, gain moments and joint amplitude expectations on the aligned packet. It approximates the hidden rates, truncates pickup/root hypotheses and commits to a lane correction with uncertainty inflation. It receives exactly the public API. It neither trains on hidden data nor reads seeds.

The two Brier losses expose the tradeoff between forcing the common parent pattern and overcalling exceptions. W includes outages on the full cap. L measures contrast error power during actual reconfiguration, where smoothing away all local activity costs fidelity. A is subject to both physical bounds and penalizes simply taking the magnitude of mean coefficients. All five pooled ceilings are stricter than the corresponding averages of regime ceilings. No slack is transferred between axes. The scoring check in r2/check.py independently enumerates missing paths including the full-loss root distribution and uses the public decoder and regional operator. See r2/check.log.

## Final Docker runs

The immutable task manifest is in r2/frozen.sha256. Development uses seed base 33481701. I sampled the held-out base 483707619 after freezing, changing only the seed base in the private test copy. Each suite contains 80 recordings of 24 one-second packets and separate probes. The parent keeps truth and sends only one packet at a time over IPC. All runs used the prescribed temporary ARM64 image, no network, two CPUs, four explicit thread caps of two, a 3 GiB memory limit and automatic removal. Time below is wall time for test.sh including startup and shutdown. The slowest oracle has 7.14× time margin against 600 s. Maximum oracle RSS sum is 1057.75 MiB. Both oracle reruns match all floating-point metrics exactly.

| Run | Reward | Passed | Wall s | Regimes missed |
|---|---:|---:|---:|---:|
| oracle-dev | 1.0 | 47/47 | 68.745 | 0 |
| oracle-483707619 | 1.0 | 47/47 | 69.121 | 0 |
| oracle_repeat-dev | 1.0 | 47/47 | 81.062 | 0 |
| oracle_repeat-483707619 | 1.0 | 47/47 | 84.055 | 0 |
| r1_winner-dev | 0.0 | 22/47 | 141.935 | 4 |
| strong_competent_baseline-dev | 0.0 | 39/47 | 77.695 | 4 |
| decoupled_or_static-dev | 0.0 | 22/47 | 81.837 | 4 |
| standalone_bypass-dev | 0.0 | 22/47 | 37.436 | 4 |
| nop-dev | 0.0 | 6/23 | 3.930 | skipped |

The archived winner and both simpler implemented controls pass the 22 functional, physical and resource checks and fail all 25 continuous gates. The strong baseline passes 39 of 47. It exceeds L in each regime, F in reseating and combined disruption, and L and F pooled. Its closest local miss is impulses at 0.94713 against 0.9451. These are development-suite controls. The oracle validation results support this particular held-out suite, with no claim that all possible random suites have the same margins.

The archived winner is recovered from the successful execution log with r2/recover.py, including the final removal of compilation. See a-controls/r1_winner/README.md. The strong control uses a multiscale Gaussian covariance predictor from synchronous observations, a two-component contact model, matched broadband or in-band lane evidence with temporal carry, and the categorical tree with joint gain updates. The decoupled control separately tracks gains using out-of-band observations and scores the full tree. The standalone control runs a complete robust projection and greedy multiscale adapter through the class. The untouched nop raises the starter exception. Raw checks, scores, reward files and logs are in each r2 run directory. The machine summary is r2/verified.json. The r2/development folders use provisional checks and do not count as final gate results. Run logs include in-container hashes. The audit in r2/proof.py matches these against the task and control bytes, allowing only the seed substitution for validation.

## Continuous losses

Headroom is 100 × (ceiling − loss) / ceiling. Range over both suites is 16.067% to 21.810%. Controls use the development suite.

| Regime | Axis | Limit | Dev | Fresh | Dev margin | Fresh margin | R1 winner | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled | W | 4.5325 | 3.716679 | 3.722855 | 18.00% | 17.86% | 15.79655 | 3.73878 |
| Pooled | L | 1.1097 | 0.909988 | 0.901465 | 18.00% | 18.76% | 14.06467 | 1.21156 |
| Pooled | A | 2.6905 | 2.206215 | 2.247557 | 18.00% | 16.46% | 9.65282 | 2.22582 |
| Pooled | I | 0.2839 | 0.232771 | 0.231722 | 18.01% | 18.38% | 1.36956 | 0.25183 |
| Pooled | F | 0.0773 | 0.063426 | 0.064256 | 17.95% | 16.88% | 1.26792 | 0.07818 |
| Drift | W | 4.2969 | 3.459009 | 3.495411 | 19.50% | 18.65% | 15.59434 | 3.47535 |
| Drift | L | 1.1317 | 0.911000 | 0.923686 | 19.50% | 18.38% | 14.05629 | 1.16339 |
| Drift | A | 2.6356 | 2.121650 | 2.149235 | 19.50% | 18.45% | 9.50173 | 2.13537 |
| Drift | I | 0.2862 | 0.230392 | 0.238170 | 19.50% | 16.78% | 1.36518 | 0.24306 |
| Drift | F | 0.0821 | 0.066055 | 0.068909 | 19.54% | 16.07% | 1.27726 | 0.07642 |
| Reseating | W | 4.3293 | 3.485120 | 3.485555 | 19.50% | 19.49% | 15.70014 | 3.51539 |
| Reseating | L | 1.1133 | 0.896208 | 0.878407 | 19.50% | 21.10% | 14.23721 | 1.27201 |
| Reseating | A | 2.6362 | 2.122123 | 2.175110 | 19.50% | 17.49% | 9.64904 | 2.14899 |
| Reseating | I | 0.2894 | 0.232935 | 0.226512 | 19.51% | 21.73% | 1.37602 | 0.25717 |
| Reseating | F | 0.0741 | 0.059641 | 0.059363 | 19.51% | 19.89% | 1.27036 | 0.07920 |
| Impulses | W | 4.4405 | 3.574639 | 3.600637 | 19.50% | 18.91% | 15.49166 | 3.58959 |
| Impulses | L | 0.9451 | 0.760779 | 0.762587 | 19.50% | 19.31% | 13.93902 | 0.94713 |
| Impulses | A | 2.5461 | 2.049634 | 2.110800 | 19.50% | 17.10% | 9.48706 | 2.06395 |
| Impulses | I | 0.26 | 0.209310 | 0.204500 | 19.50% | 21.35% | 1.35318 | 0.22302 |
| Impulses | F | 0.0671 | 0.054021 | 0.054383 | 19.49% | 18.95% | 1.24478 | 0.06309 |
| Combined | W | 5.4012 | 4.347947 | 4.309819 | 19.50% | 20.21% | 16.40007 | 4.37479 |
| Combined | L | 1.3316 | 1.071965 | 1.041181 | 19.50% | 21.81% | 14.02615 | 1.46371 |
| Combined | A | 3.1447 | 2.531454 | 2.555081 | 19.50% | 18.75% | 9.97345 | 2.55497 |
| Combined | I | 0.321 | 0.258445 | 0.257705 | 19.49% | 19.72% | 1.38387 | 0.28406 |
| Combined | F | 0.0919 | 0.073986 | 0.074367 | 19.49% | 19.08% | 1.27926 | 0.09404 |

## Reproduction

From this authoring directory build the image with bash r2/final-build.sh. Use ./run.sh oracle dev and ./run.sh oracle 483707619 and the corresponding oracle_repeat labels. Each control takes its directory name and dev as arguments. Run bash r2/check.sh for independent risk checks. Run python3 r2/report.py after all nine runs. Remove the temporary tag after use. The public digest list is PUBLIC-HANDOFF.md. The previous B and C documents refer to Round 1 only.
