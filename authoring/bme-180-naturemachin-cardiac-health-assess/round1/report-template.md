# Round 1 engineering report

## Decision

The recovered Round 0 solution passes its original 95 checks and scores **0.0** on the streaming task. It completed every beat and passed the interface checks. Its failure is numerical. The coupled reference passes all 73 checks on each recorded run. The six controls and all measurements below were run in Docker on linux/arm64.

## What changed

The archived solver used simultaneous access to an entire subject's collection of unordered beats. It corrected receiver distortion, searched both calibrated conduction surfaces, profiled channel gains across beats and interpolated twelve clean voltages. The Round 0 B grader accepted it at 6.0162 µV waveform error. The previous B report also showed 32.6–61.3% pooled oracle margins. This round changes the acquisition, physiology and observation protocol while preserving the same four-argument method and receiver bytes.

The 250 Hz receiver still uses genuine ECG and PPG patch embeddings, channel and position parameters, masked self-attention and the channel-indexed linear map. The projection class matches the upstream source after newline normalization. The two clinical engineering conditions correspond to the reduced-lead and pulse-to-electrical dense reconstruction settings of Table 3. PROVENANCE.md distinguishes the underlying source from the separately trained 56,149-parameter receiver and the benchmark extensions. The system uses synthetic dipole projections and optical pulses. It has no clinical validation.

- Each recording has one fresh head and 32 committed beat windows. A trusted process encodes windows independently along the batch axis. A separate worker sees calibration, IDs and only the current encoded beat and its mask. The parent reads a complete output before writing the next beat. This enforces zero future beats of lookahead. The full current window is available. The shared container filesystem is not a hostile-code sandbox.
- Activation and pulse morphology follow current effort. The late electrical waveform depends on a lagged response carried across beats. A piecewise clock independently moves depolarization, QRS width, repolarization and pulse arrival. Conduction can change on electrical reception.
- Two unannounced refittings change the common acquisition gain and the orientation of the electrical pair. Channel-specific variation, baseline wander, line interference and contact transients are superimposed. Four two-beat electrical outages per subject leave the optical signal available. Continuity across the gap matters even when gain changes during it.
- The factorial evaluation uses 576 independently generated recordings and 18,432 beats. The 36 combinations contribute to ten overlapping marginal groups, four lead pairs, three contact conditions and three activity schedules. There are 4,608 outage beats and 44,236,800 scored voltages per run. Each of six error axes has a pooled and ten group-specific ceilings. The binary result also requires finite bounded samples and all four limb identities at every time point.

## Reference implementation

The solver receives only the fixed readout, IDs, mask and calibration. It evaluates the two conduction hypotheses when electrical evidence is present. A masked, lag-dependent two-axis fit initializes orientation and common gain. Robust iterative registration uses the calibration slopes and clock derivatives to couple the electrical and optical signals with per-channel wander. The optimizer separates common gain from differential gain and optical mismatch. A history-dependent prior accounts for contact changes and longer gaps. A pulse-only update carries forward the conduction state on outages. Dense synthesis uses common physiological parameters for all twelve leads. The code has no access to generator state, seed, test labels or group index.

## Reproduction and controls

The archived trial kept its code-writing commands in the rollout. The editing fragments, replay instructions, recovered Python and checksums are in `a-controls/r0_winner/`. Replaying against a clean archived starter reproduced the hashes. A separate Docker invocation with the archived tests reproduced all 60 regime and five pooled errors exactly at full JSON precision. See `round1/replay-hashes.log`, `round1/r0-match.log` and `round1/r0-reproduction.log`. No compatibility shim or retraining was used.

CONTROL_TABLE

Errors are in µV except for slope in µV/sample. The failed-group count excludes the pool. Every row with numerical predictions completed the full acquisition stream.

- The strong control shares the exact interpolation, recovery law and electrical registration primitives. It estimates gain from the pair, uses robust optical lag and effort fitting, then alternates optical and electrical refinements. It tracks gain, angle, conduction, timing and recovery across beats. ST and T fail in all ten groups and in the pool.
- The static model fits a subject-specific multivariate ridge map and uses one common amplitude guard. The extra instantaneous control runs the full reference fit independently on each beat. It isolates the value of retaining history.
- The standalone control has its own token decoder, independently loads the same numerical parameters and uses the full temporal estimator. It matches the normal accuracy scores, then fails the zero-readout intervention. The untouched starter raises NotImplementedError. Neither failure depends on an unavailable library.

## Calibration and independent validation

Development seed 817324106 and calibration seed 329071897 informed the initial limits. The earlier stable-optical-gain design allowed the alternating fit to approach the reference. The final acquisition applies the shared front-end gain to both modalities. Both the reference and the alternating control account for that coupling. The early runs with provisional limits are retained separately.

Two pilot checks prompted small ST ceiling reductions. The Loss row changed from 6.86 to 6.75 µV after a 24.14% margin on seed 2899363856. The I + V2 row changed from 6.64 to 6.60 µV after a 24.18% margin on seed 666033719. These pilots are part of calibration. A four-population calibration panel then used development plus seeds 4143095457, 3578638337 and 766507932. The first additional population exposed three local margins above 24%. We committed to both further populations together in `round1/panel.txt`. On the final one, I + V2 had only 12.46% T and 13.75% outage headroom. The panel therefore became calibration data.

We retained every population and adjusted only the six local limits outside the 15–24% band. For each, the revised limit is the midpoint of the largest and smallest observed errors divided by 0.805, rounded to two decimals. This increased the two tight I + V2 limits and decreased four loose ST or T limits. The pooled ceilings, generator, oracle and controls stayed fixed. The four calibration populations now span 15.31–23.87% over all 264 comparisons. The original reports remain in `round1/panel/`. See `round1/panel-calibration.log` and `round1/panel-metrics.csv` for the changes and the full recalculation.

The final task hashes were recorded in `round1/locked.sha256` before drawing a new confirmation seed, 3714049370. Only the SEED assignment differs between the development and confirmation verifiers. No thresholds, fixtures or model parameters changed after this draw. Both final populations were run twice in fresh containers. Each row below shows both timings and one copy of the six identical pooled scores.

RUN_TABLE

Each pair produced identical unrounded values for all 66 checks. Headroom is 100 × (1 − error / ceiling). For each axis the binding group is the one with the largest fraction of its own limit consumed. The following table gives pooled and binding-group margins for each population separately. Each cell lists pooled margin followed by binding-group margin, in percent.

MARGIN_TABLE

MARGIN_DETAIL

## Verification record

The image was built from the supplied ARM64 base under `bmebench-a-bme-180-naturemachin-cardiac-health-assess:r1`. Its final image ID is `075b3f62c4b3d76bdd476f17101042f079ad7d4ef551f595396e021c2443a395`. The private runner sets two CPUs, the four requested thread variables to two, networking off, 4 GiB container memory, read-only candidate and test mounts, automatic removal and signal cleanup. The grader sets numerical threads to one. The internal 1170 s deadline leaves 30 seconds inside the 1200 s verifier allowance. RSS is the sum of the peak resident sets of the two grading processes. These are resource guards.

BUDGET

The separate `round1/audit.sh` run checked the installed public smoke, all 66 limits against the contract, analytic impulse errors at 16 boundaries and rejection of nonfinite, out-of-range and inconsistent limb outputs. It checked all group sizes, lost-packet zeros, burst lengths, optical availability, retained QRS packets, target self-scores and limb identities across the development and fresh confirmation populations. The maximum target amplitude there was 2.183 mV and the largest limb discrepancy 1.12 × 10⁻¹⁵ mV or less. A hundred off-grid forward comparisons agreed within 10⁻¹² mV. A changed future suffix preserved the prefix exactly. A channel permutation and fresh-instance replay preserved the full output. See `round1/audit.log`.

The private `run` launcher accepts `oracle` or a control directory name and an optional absolute tests directory. The frozen input snapshot, digest files, raw Docker logs, per-axis values, validation copies and comparison script are under `round1/`. The public inventory is in PUBLIC-HANDOFF.md. These are direct Role A Docker trials. Native Harbor validation and independent grader review remain with Role B. No new frontier solver trial or clinical efficacy claim is implied.
