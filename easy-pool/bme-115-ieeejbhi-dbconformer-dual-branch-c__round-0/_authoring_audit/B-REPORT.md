# Independent verification of the wearable EEG monitor

## Decision

Ready for Role C. Both native Harbor 0.28.0 Docker trials completed without exceptions. The final frozen verifier rejected the four mandatory wrong controls. A separate malformed-output probe also failed as intended.

| Native agent | Trial suffix | Reward | Pass | Fail | Verifier seconds | Exceptions |
|---|---|---:|---:|---:|---:|---:|
| oracle | W2maiTW | 1.0 | 444 | 0 | 23.500509 | 0 |
| nop | fSH2CwF | 0.0 | 3 | 2 | 1.509429 | 0 |

The 600 s budget is 25.53 times the oracle verification interval. The internal timeout is 540 s. Native results and timestamps are under synth/b-verify-jobs in the task's -oracle and -nop job directories. An offline Docker repeat with two CPUs and a 3 GiB container limit reproduced all 444 oracle case records exactly. Native peak sampled combined resident memory was 1,261,793,280 bytes. Sampling sums the grader and worker every 50 ms and may double-count shared pages or miss brief peaks. The grader assumes compliance with the prohibition on process manipulation. It does not provide a separate security boundary against root.

## Independence and integration

All ten public handoff hashes matched. No paper identifiers, personal or host paths, repository links or mirror references were found in the public build context, manifest or instructions. The license link is generic. The approved neuro-signal ARM64 image inherits root. The task is CPU-only. The public graph and covariance routine were sufficient to design the verifier. The original test directory was moved aside unread before implementation. The complete first verifier was hashed before oracle access. After the first run showed at least 41% slack, I increased sensor noise, reduced pilot amplitude, added saturation and spatially grouped erasures, strengthened graph checks and allowed EA docstring changes. No published thresholds changed. I froze the revision in b-controls/freeze.sha256 and reran both native agents and all controls.

The upstream model and alignment utility confirm the two convolutional embedding paths, temporal and spatial encoders, electrode pooling, fused classification and online covariance calculation. The grader checks starter changes and immutable file digests, retains the existing EA routine, counts one update and six module calls per window, checks model state and independently evaluates the checkpoint on both clean and submitted inputs. Each session starts in a fresh interpreter. Only the current packet crosses the input pipe. The parent reads fixed-size numerical results before sending another packet. No saved candidate outputs are used.

## Workloads and checks

The seeded generator uses 12 distinct spatial fields with six four-second trials each. Every regime carries the same 12-window weight. Colored activity, lateralized suppression, rebound, varying gain knots, correlated witnesses, noise, bursts and censoring coexist. Contact stresses prolonged losses and extreme gain transitions. Blink increases eye pickup. Motion increases broadband witness bursts. Burst doubles unmarked transient frequency. Blackout increases simultaneous loss across the cap. Combined applies all four interference and loss stresses with extreme gain transitions.

Each window has five checks covering scalp bounds and support, gain bounds and basis, chronological whitening, dual-branch replay and confident decisions. All 55 confident clean decisions retained their sign. Six RMS limits apply in every session and across all windows. Together with six integration and memory checks this yields 444 mandatory checks. Early structural failures report only attempted checks. Invalid input packets are outside the contract. The malformed probe instead injects a nonfinite returned decoder input. The shell prewrites a failing result for crashes and timeouts.

## Discrimination

| Control | Pass | Fail | Reward | Finding |
|---|---:|---:|---:|---|
| Untouched starter | 3 | 2 | 0.0 | Both editable files unchanged |
| Standalone bypass | 5 | 1 | 0.0 | Standalone tensor producer failed the Backbone check |
| Static | 364 | 80 | 0.0 | Clipped pilot subtraction, projection and constant gain |
| Strong competent baseline | 411 | 33 | 0.0 | Six pooled and 27 session limits missed |
| Additional NaN probe | 5 | 1 | 0.0 | Nonfinite response rejected |

The strong solver alternates 32 rounds of robust weighted knot regression, constrained gain updates and four projected gradient steps per round on the spatial and spectral subspace. It uses both witnesses, a decreasing residual scale with a sensor-noise floor, full online whitening and the calibrated graph. All window checks passed. Of 72 checks per regime it failed 3 contact, 0 blink, 3 motion, 9 burst, 5 blackout and 7 combined. Private implementations and results are in b-controls. The untouched starter ran through Harbor. No prior-round winning strategy was supplied.

## Fidelity limits

Session values are each solver's worst of twelve. Headroom is 100 times the difference between limit and oracle divided by limit. Only the pooled margin binds within the preferred 15–24% range. All other limits have greater slack. Comparisons use unrounded values.

| Axis | Scope | Limit | Oracle | Headroom | Strong |
|---|---|---:|---:|---:|---:|
| Field | pooled | 0.092 | 0.0518127627 | 43.68% | 0.134596816 |
| Field | session | 0.12 | 0.0658152159 | 45.15% | 0.213533421 |
| Erased | pooled | 0.15 | 0.0644678343 | 57.02% | 0.167259152 |
| Erased | session | 0.195 | 0.07841059 | 59.79% | 0.246896873 |
| Gain | pooled | 0.0196 | 0.0142419107 | 27.34% | 0.027645031 |
| Gain | session | 0.037 | 0.0153436133 | 58.53% | 0.0401840948 |
| Temporal | pooled | 0.083 | 0.0601123201 | 27.58% | 0.172833728 |
| Temporal | session | 0.131 | 0.0926092549 | 29.31% | 0.400229546 |
| Weights | pooled | 3.2e-05 | 1.75286281e-05 | 45.22% | 4.91174176e-05 |
| Weights | session | 3.9e-05 | 2.08540941e-05 | 46.53% | 6.9862699e-05 |
| Margin | pooled | 0.162 | 0.135361223 | 16.44% | 0.387266932 |
| Margin | session | 0.308 | 0.185243517 | 39.86% | 0.857745701 |
