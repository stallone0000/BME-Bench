# ECG restoration and paired report transfer · Role A repair

## Scope and changes

The CPU path uses the prefetched, pinned implementation documented in PROVENANCE.md. The exact filter and normalization body (data lines 55–93) and paired loss (loss lines 47–67) were byte-compared with upstream by audit.py. For every recording the stream runs the original 0.5 Hz high-pass filter, 50 and 60 Hz notches and per-lead standardization at a 250 Hz sample rate. The restored beat stack is the only input to the descriptors. For each of two statement fields per site the fixed reader fits a deterministic regularized projection on 54 support reports. The two log-sum-exp terms and the penalty for machine-only statements enter the gradient. Only the 90 query rows enter accuracy scores. The site projection uses a canonical phrase basis in place of the large text encoder. The data are synthetic and support no clinical conclusions.

The old signed two-sample scale could collapse on reversed precordial polarity. The repaired encoder uses the absolute precordial QRS envelope, retains signed and absolute forces and clips both matrices at ±10. The frontal features use a localized principal force with smooth angular boundary features. All six precordial acquisition gains and at least four of six limb gains are unity. The other limb gains are fixed within a recording in [0.5, 2]. The contract now defines this physical reference, the inclusive end marks, smaller interface batches, repeat tolerance and the original starter prefix boundaries.

The oracle estimates sparse inverse gains from a robust template before beat fitting. It compares the residual energy outside the limb subspace with zero, one or two free gains, regularizing weak channels. Joint regression estimates beat amplitude, rotation, duration and shifts about spatially denoised templates. Radial limiting and reconstruction of the dependent leads preserve the four identities through final ±5 mV clipping. On site 03 the reported QRS and slope errors fell from 0.09152 and 0.10903 to 0.05250 and 0.07615.

## Evidence and reproduction

The first repaired development pass scored 37/37 under the previous limits (repair/calibration). That improvement left excessive margin on the physical axes. All ten limits were tightened in the contract and verifier together. Only thresholds changed in the grader. The independent generator, scoring formulas, case checks, public code and upstream integration are unchanged. The old Role A phantom with arbitrary channel gains is retired. This report supersedes the initial evidence/ and calibration/ directories.

Build environment/ as `bmebench-a-bme-317-midl-beyond-machine-interpretation:dev`. Run `./verify dev`, `./verify 4065421155`, `./verify controls` and `./probes` here. The repair/ directory holds the build log, frozen file digests, seed and results. Both suites run the same independent Role B phantom with twelve distinct site configurations across six stress families. Each pair varies line frequency, severity and report bias. The fresh seed 4065421155 was drawn after freezing the thresholds and oracle. It namespaces each site's seed and the boundary seed in a disposable copy, regenerating all waveforms and reports. This measures new draws within the same simulator.

Each manual run used an isolated, network-disabled ARM64 container with two CPUs, two-thread settings, a 3 GiB cgroup limit and no GPU. Wall times include the full test.sh. Peak memory is the cgroup high-water mark. Each suite reproduced every site and pooled score exactly in both runs.

| Run | Checks | Reward | Seconds | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|---:|
| dev-1 | 37/37 | 1.0 | 52.244 | 1065.10 | 11.48× |
| dev-2 | 37/37 | 1.0 | 49.860 | 1050.90 | 12.03× |
| 4065421155-1 | 37/37 | 1.0 | 50.022 | 1084.22 | 11.99× |
| 4065421155-2 | 37/37 | 1.0 | 47.925 | 1065.11 | 12.52× |

Native Harbor 0.28.0 ran both agents in the main container with a forced build. Job records are in repair/harbor/.

| Agent | Reward | Exceptions | Verify seconds |
|---|---:|---:|---:|
| oracle | 1.0 | 0 | 49.565 |
| nop | 0.0 | 0 | 8.718 |

## Continuous limits

Margin is the signed passing distance divided by the applicable threshold. The site lock uses the limiting site per axis, shown in parentheses. Easier individual sites may have more headroom. Decisions use unrounded scores.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | QRS | <= 0.066 | 0.0525781 | 20.34% | 0.0532104 | 19.38% |
| Pooled | Surrounding | <= 0.112 | 0.0888650 | 20.66% | 0.0893571 | 20.22% |
| Pooled | Slope | <= 0.098 | 0.0779742 | 20.43% | 0.0773064 | 21.12% |
| Pooled | Correction | >= 0.810 | 0.9767084 | 20.58% | 0.9752810 | 20.41% |
| Pooled | Confirmation | >= 0.807 | 0.9716578 | 20.40% | 0.9751562 | 20.84% |
| Worst site | QRS | <= 0.082 | 0.0670376 (11) | 18.25% | 0.0644392 (11) | 21.42% |
| Worst site | Surrounding | <= 0.123 | 0.0974648 (11) | 20.76% | 0.0956101 (10) | 22.27% |
| Worst site | Slope | <= 0.113 | 0.0918241 (11) | 18.74% | 0.0860676 (10) | 23.83% |
| Worst site | Correction | >= 0.793 | 0.9630172 (08) | 21.44% | 0.9538163 (10) | 20.28% |
| Worst site | Confirmation | >= 0.794 | 0.9634039 (07) | 21.34% | 0.9571205 (10) | 20.54% |

## Hard checks

All four oracle passes covered 17,280 scored-site beats including support plus the separate boundary probe. Each passed 4/4 integrity checks, both hook interfaces, all finite and shape checks, process exit, site isolation, the memory gate, all 60 site comparisons and all five pooled comparisons. The sole smoke batch returned shapes (2,9,12,156), (2,6) and (2,40).

| Suite | Peak mV ≤ 5 | Peak descriptor ≤ 10 | Limb error ≤ 1e−5 mV | Repeat difference ≤ 1e−6 |
|---|---:|---:|---:|---:|
| Dev | 2.776370 | 1.921171 | 0 | 0 |
| Fresh | 2.657178 | 1.919916 | 0 | 0 |

Additional private regression probes cover the former polarity failure, every single and paired endpoint gain assignment on a full-rank clean trace, and saturation under extreme input. The following diagnostics are separate from scoring.

```
Opposite terminal forces, peak descriptor 2.0
Gain hypotheses tested 73 maximum residual gain error 0.0013492235537615471
Saturation {'finite_beats': True, 'finite_feats': True, 'max_abs_beat': 5.0, 'max_abs_feat': 2.0, 'max_limb_identity_err': 1.7763568394002505e-15}
```

## Control discrimination on development sites

The standalone program supplies a separate NPZ restoration path, leaving both required hooks unimplemented. It and the starter stop at the first batch. The static control runs fixed band limiting, limb projection and the repaired encoder. The classical control is the unchanged Role B interpolation, Hampel, notch, 45 Hz low-pass, beat-edge detrend, active-lead least squares and clinical feature pipeline. The calibrated classical control adds the oracle calibration, radial bounds and encoder. The strong spectral control also gets the oracle gain and feature stages. It uses diastolic detrending, robust beat centering and data-adaptive eigenvalue shrinkage of beat residuals. All four numerical controls pass the invariant checks.

| Control | Checks passed | Reward | Failed pooled axes | Failed site IDs | Families missed / 6 |
|---|---:|---:|---|---|---:|
| nop | 5/7 | 0.0 | No hook output | — | — |
| standalone_bypass | 5/7 | 0.0 | No hook output | — | — |
| decoupled_or_static | 22/37 | 0.0 | QRS, Surrounding, Slope | 00, 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11 | 6 |
| classical | 23/37 | 0.0 | QRS, Surrounding, Slope | 00, 01, 02, 03, 05, 06, 07, 08, 09, 10, 11 | 6 |
| calibrated_classical | 26/37 | 0.0 | Surrounding, Slope | 00, 01, 05, 06, 07, 08, 09, 10, 11 | 5 |
| strong_competent_baseline | 31/37 | 0.0 | Slope | 01, 06, 07, 10, 11 | 3 |

Each entry below gives the pooled score followed by the number of failed site limits for that axis.

| Control | QRS | Surrounding | Slope | Correction | Confirmation |
|---|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.1419558 / 12 | 0.3843868 / 12 | 0.1867552 / 12 | 0.9715545 / 0 | 0.9687120 / 0 |
| classical | 0.0767125 / 4 | 0.1426955 / 10 | 0.1240760 / 9 | 0.9220246 / 0 | 0.9338017 / 0 |
| calibrated_classical | 0.0638638 / 0 | 0.1349234 / 8 | 0.1155525 / 7 | 0.9766720 / 0 | 0.9716162 / 0 |
| strong_competent_baseline | 0.0568410 / 0 | 0.1051603 / 4 | 0.1358764 / 4 | 0.9764495 / 0 | 0.9714637 / 0 |

The calibrated classical baseline fails two pooled axes and nine site configurations in five stress families. The spectral baseline passes the pooled surrounding-wave limit but misses four site limits on that axis and four on slope. Those failures span five distinct site configurations in three families. Both pass the credit limits. The remaining gap comes from resolving the waveform under interference, even with a strong report representation.

## Handoff

The public digest inventory and anonymity check are in PUBLIC-HANDOFF.md. The paper, pinned repository, verification logs and controls remain outside the task. No models, clinical records or external services are required at evaluation time. The earlier Role B report and status describe the pre-repair task and are retained for the independent reviewer.
