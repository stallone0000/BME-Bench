# Role A verification report

## System and scope

This CPU benchmark reconstructs signed single-event 3D EEG currents from actual free-orientation BEM lead fields. Each suite includes 5,376 instantaneous source maps. The two heads have 599 and 531 in-mask locations. With at most 61 observations per event and three moment components per location, matching observed scalp voltage alone leaves an underdetermined source problem. Session-wide amplifier and conductivity errors interact with unknown event widths and directions. Spatially concentrated estimates risk peak bias, large spreads cost transport, and matching contact transients incurs clean field error.

The upstream 0.05-loaded inverse, pseudo-source lift, padded mask, spatial processing and vector gather run on the scored path. The oracle uses the inverse volume as its only observation of the noisy field. It takes the full-column-rank transform back to observation coordinates for likelihood evaluation. It builds masked multiscale spatial responses, estimates sparse channel innovations and alternates robust conditional dipole estimates with shared gain, field-mixture and extent-prior updates. If the spread of relative gain updates exceeds 0.008 after four updates, the fit continues for up to four additional iterations. The original attention kernel combines candidate 3D maps. This replaces the cost of training a convolutional encoder/decoder with a deterministic session-learned prior. No pretrained, external or clinical data is fetched. See PROVENANCE.md for the departures from training and full transport.

The private check-path.py comparison against the pinned checkout produced identical lift, gather and forward tensors on both geometries. Relative filter differences were 4.33e−14 and 4.24e−14 on 40-site slices using the same global convergence rule. The attention class matches the original source. The verifier checks both fixed source prefixes, rejects untouched suffixes and copies only the two editable modules into the worker directory. A separate worker receives observations and returns fixed-size binary arrays. The parent scores against undisclosed truth. These checks enforce normal benchmark integration, without claiming isolation against a privileged hostile container user.

## Reproduction

The run helper builds the specified ARM64 dev tag. It uses automatic container removal, offline networking, two CPUs, two threads for each requested library, and a 3 GiB cgroup cap including swap. The base contains the CPU scientific stack. The Harbor task parser accepted the configuration. Docker runs used the task's actual solution and grader. No Harbor agent trial was run.

Development seed 276303. The preliminary stress seeds 2049665592, 202074993 and 1029768689 informed the two-band calibration. A separate stress test on seed 1887457144 exposed slow convergence. The revised oracle retained the same limits. See CALIBRATION.md and regression.log. The final holdout seed 2421778231 was drawn independently after this repair. The holdout wrapper changes just the seed in grade.py in memory and reads its exit code. The same solution runs from a clean image each time. Every regime metric matched across consecutive runs to all 12 logged decimal places.

```sh
./run build
./run python3 smoke.py
./run bash /controls/measure oracle
./run bash /controls/measure oracle "$(cat final-seed)"
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline
do
    ./run bash /controls/measure "$c"
done
```

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 52.99 | 11.32× | 1294.78 |
| dev2 | 1.0 | 30.75 | 19.51× | 1293.39 |
| validation1 | 1.0 | 50.44 | 11.90× | 1285.34 |
| validation2 | 1.0 | 35.46 | 16.92× | 1291.20 |
| decoupled_or_static | 0.0 | 8.98 | 66.82× | 575.64 |
| strong_competent_baseline | 0.0 | 32.31 | 18.57× | 968.49 |

## Continuous and hard gates

Headroom is 100 × (1 − error / ceiling). The second lock uses the maximum ratio over all sessions to each session’s applicable ceiling. Every individual comparison is required. The worst column reports the most demanding session on each axis. The binding margin per metric is the smaller of its pooled and worst-session margins. Transport is in mm. Other errors are dimensionless.

| Axis | Pooled limit | Dev mean | Dev margin | Holdout mean | Holdout margin | Dev worst margin | Holdout worst margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 0.247 | 0.2016156 | 18.37% | 0.2031769 | 17.74% | 19.52% | 19.51% |
| Direction | 0.0398 | 0.0323725 | 18.66% | 0.0307922 | 22.63% | 20.25% | 24.88% |
| Transport | 2.09 | 1.6992229 | 18.70% | 1.6996217 | 18.68% | 21.43% | 19.16% |
| Peak | 0.277 | 0.2204246 | 20.42% | 0.2270223 | 18.04% | 22.94% | 22.73% |
| Field | 0.0595 | 0.0483839 | 18.68% | 0.0477053 | 19.82% | 21.28% | 20.20% |

The five binding margins span 17.74% to 22.63% across both suites. All pooled margins and four of five worst-session margins fall within 15–24% on both suites. The holdout direction ceiling has 24.88% worst-session headroom. Its pooled check binds at 22.63%. Neither the oracle nor the ceilings were changed after this draw. The separate slow-convergence regression passed in 49.32 s, with current error in session 10 dropping from 0.326636 to 0.190895.

Hard gates have no percentage margin. Each repeat passed both file checks, 12/12 session interfaces, 5,376/5,376 finite maps with Frobenius norm in [0.05,4], 60/60 local comparisons and 5/5 pooled comparisons. All verification runs used zero GPU slots.

## Wrong controls

The unchanged starter and the separate minimum-norm script failed the integration check. The static control applies a fixed 3D smoothness scale to the inverse and normalizes its strength. The competent comparator performs a global 11-scale, free-orientation subspace search, keeps 48 candidates, performs six robust Cauchy reweightings per candidate, uses the known amplitude support, repairs contact outliers, and updates session gains and material interpolation over five global iterations. Both numerical controls produced valid maps in all sessions.

| Control | Reward | Pooled errors in axis order | Failed pooled axes | Failed sessions | Sessions failing at least two axes |
|---|---:|---|---|---:|---:|
| nop | 0.0 | integration rejection | n/a | n/a | n/a |
| standalone_bypass | 0.0 | integration rejection | n/a | n/a | n/a |
| decoupled_or_static | 0.0 | 1.052417 / 0.444226 / 20.348007 / 0.652314 / 0.716873 | Current, Direction, Transport, Peak, Field | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.275906 / 0.035825 / 2.211423 / 0.340248 / 0.057054 | Current, Transport, Peak | 9 | 5 |

## Session evidence

Tuples in the second column give head, channels, field fraction, gain log spread, minimum and maximum width in mm, SNR bounds in dB, minimum and maximum number of contact faults and relative noise spread. The five scores are current, direction, transport, peak and field. All indices start at zero.

| Session | Parameters | Band | Dev oracle | Holdout oracle | Competent baseline | Competent failures |
|---:|---|---|---|---|---|---|
| 0 | (0, 61, 0.12, 0.18, 10, 22, 11, 19, 1, 4, 0.4) | B | 0.234071 / 0.034321 / 1.799961 / 0.252703 / 0.049080 | 0.241763 / 0.030138 / 1.842775 / 0.269941 / 0.047402 | 0.322531 / 0.037662 / 2.654150 / 0.359724 / 0.058078 | Peak |
| 1 | (1, 56, 0.86, 0.24, 14, 29, 12, 20, 2, 6, 0.5) | A | 0.163391 / 0.030289 / 1.398910 / 0.181880 / 0.045651 | 0.175157 / 0.030534 / 1.497366 / 0.201233 / 0.047892 | 0.258807 / 0.034066 / 1.973214 / 0.347776 / 0.059704 | Current, Peak |
| 2 | (1, 60, 0.36, 0.14, 10, 30, 12, 20, 1, 3, 0.2) | A | 0.175987 / 0.028706 / 1.351006 / 0.220095 / 0.041081 | 0.194953 / 0.028513 / 1.563077 / 0.224915 / 0.044303 | 0.183304 / 0.030707 / 1.448384 / 0.231092 / 0.044085 | none |
| 3 | (0, 52, 0.72, 0.26, 10, 26, 14, 22, 3, 6, 0.3) | A | 0.201197 / 0.028760 / 1.618494 / 0.233690 / 0.043817 | 0.192302 / 0.026908 / 1.512468 / 0.224392 / 0.040176 | 0.263652 / 0.031129 / 1.957133 / 0.358633 / 0.047415 | Current, Peak |
| 4 | (0, 58, 0.45, 0.24, 17, 30, 9, 17, 2, 4, 0.6) | B | 0.226234 / 0.042357 / 2.301400 / 0.185737 / 0.063672 | 0.238927 / 0.038932 / 2.412219 / 0.215521 / 0.062590 | 0.321233 / 0.047350 / 3.002953 / 0.351399 / 0.075137 | Peak |
| 5 | (1, 50, 0.18, 0.21, 10, 20, 10, 18, 0, 3, 0.5) | B | 0.250950 / 0.040232 / 1.904738 / 0.269705 / 0.059934 | 0.242518 / 0.037692 / 1.905083 / 0.250158 / 0.058393 | 0.334762 / 0.043429 / 2.562342 / 0.390379 / 0.064263 | Peak |
| 6 | (1, 54, 0.96, 0.27, 11, 27, 13, 21, 3, 5, 0.25) | A | 0.156548 / 0.028850 / 1.159765 / 0.193019 / 0.041408 | 0.156371 / 0.028023 / 1.188624 / 0.199688 / 0.040794 | 0.262338 / 0.033265 / 1.819510 / 0.358879 / 0.057238 | Current, Peak |
| 7 | (0, 55, 0.07, 0.15, 13, 28, 10, 18, 3, 6, 0.55) | B | 0.263986 / 0.041139 / 2.582835 / 0.262113 / 0.064548 | 0.245114 / 0.037541 / 2.304002 / 0.244715 / 0.059145 | 0.332106 / 0.045256 / 3.061977 / 0.370639 / 0.070464 | Peak |
| 8 | (1, 58, 0.61, 0.2, 16, 30, 11, 19, 1, 5, 0.4) | A | 0.168224 / 0.034293 / 1.520338 / 0.171811 / 0.049204 | 0.176705 / 0.032302 / 1.567170 / 0.192814 / 0.050277 | 0.255586 / 0.038241 / 2.105240 / 0.328864 / 0.060870 | Current, Transport, Peak |
| 9 | (0, 50, 0.93, 0.22, 10, 24, 15, 23, 2, 5, 0.35) | A | 0.167550 / 0.023417 / 1.269469 / 0.208754 / 0.034404 | 0.177416 / 0.025201 / 1.328830 / 0.222188 / 0.036888 | 0.319448 / 0.028183 / 2.165048 / 0.431110 / 0.055277 | Current, Transport, Peak |
| 10 | (0, 59, 0.29, 0.27, 10, 30, 12, 20, 0, 2, 0.55) | B | 0.221544 / 0.027787 / 1.948124 / 0.246588 / 0.044533 | 0.195659 / 0.025571 / 1.608494 / 0.242259 / 0.038490 | 0.258167 / 0.031261 / 2.255922 / 0.299058 / 0.049478 | none |
| 11 | (1, 52, 0.51, 0.18, 10, 28, 13, 21, 2, 5, 0.6) | A | 0.189705 / 0.028321 / 1.535634 / 0.219000 / 0.043273 | 0.201237 / 0.028152 / 1.665355 / 0.236445 / 0.046115 | 0.198934 / 0.029354 / 1.531202 / 0.255421 / 0.042638 | none |
