from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('The other supplied Python files','CONTRACT.md and the other supplied Python files')
s=s.replace('The needle center also oscillates relative to that tissue','The unloaded needle center also oscillates relative to that tissue')
s=s[:s.index('Calibration recordings')] + """### Fixture and load

Each movie comes with a new bench setup, a set of 24 separate calibration strokes in a frontoparallel jig, and one drive in a tilted plane. They share a needle, command clock, fixture response and sensor mounting. Each stroke has a different preload. Its effect can be much larger than the variation between repeats at the same preload. There is no matching demonstration index or global load calibration.

Jig coordinates are camera-equivalent pixels. The first axis points along the initial radius to the tip. The second points in the initial direction of positive rotation. The two axes appear as right and down in the jig. Each calibration stroke supplies two synchronous tracks.

* The radius vector runs from the instantaneous center to the tip. It starts at (R,0) with R between 24 and 30 pixels. Localization noise has standard deviation 0.15 pixel per component.
* The center displacement is the additional translation due to contact, relative to the unloaded center, resolved in those **fixed** jig axes. Its measurement noise has standard deviation 0.09 pixel per component. Neither calibration track includes the test camera's tissue translation or sinusoidal motion.

In the drive view the same unknown linear projection A maps both jig axes to image space. Its singular values are 1 and the minor-to-major ratio above. With C the unloaded center, d the drive's own contact displacement and θ its angular progress, the true image tip is C + A(d + R(cos θ, sin θ)). Shank points have the same center with angle θ−α for 0≤α≤π. Only the calibration repetitions have measured d and radius vectors.

Nominal travel is 2–3 radians with smooth changes of rate. Engagement and release can cause transient slowing, persistent lag, extra advance, lateral yield and partial or reversing recoil. Their timing and relative strengths vary across fixtures. The response to preload is smooth over much of the working range, with nonlinear interactions, saturation and repetition noise. Onset and release can jitter. The load contribution can reach about 0.6 radian and 14 pixels per jig axis. On top of that, individual angular gains can differ from unity by up to 7 percent with smooth residuals up to 0.05 radian. There is no discontinuity tied to the cut.

Immediately before **each** stroke a standardized indentation pulse is recorded by three strain bridges. Samples 0–6 are at rest, 7–13 under indentation and 14–20 back at rest. Readings are in signed instrument units. Mounting, gain and cross-axis mixing are common within this setup. Offsets and approximately linear baseline drift vary independently by stroke and channel. The load-induced change is typically of order one unit, with noise of order 0.04 and occasional large impulsive errors. No bridge data from the drive itself or post-cut observations are available.

""" + s[s.index('The tissue is textured'):]
s=s.replace('Each hidden batch contains eight movies. The smoke batch has one.', 'Scored batches contain eight movies. The smoke test and independence checks also use singletons.')
s=s.replace('The evaluator constructs one `Navigator()`','The evaluator constructs one `Navigator()` (a torch.nn.Module)')
s=s.replace('* `generate_test_guidance', '''* If defined, `Navigator.condition_on_probe(z_ctx, probe, displacement)` runs immediately after encoding. Return the context that both remaining calls will receive. Float32 probe [B,25,21,3] contains the 24 pre-drive calibration pulses in demonstration order followed by the test pulse at index 24. Float32 displacement [B,24,M,2] contains the jig center displacements in pixels, in the same order and on the same clock as the calibration radius vectors. Omitting the hook leaves context unchanged and discards these inputs.
* `generate_test_guidance''').replace('**unnormalized** calibration tracks','**unnormalized** calibration radius vectors')
s=s.replace('## Scoring','''## Integration checks

The smoke process must print `Interface OK` and exit successfully within 60 seconds. A separate batch of probes must complete in 120 seconds. The torch intra-op thread count must be at most two. The memory check sums the peak resident sizes (Linux VmHWM) of the streaming worker and verifier, with a 3072 MiB ceiling. The overall 600 second limit includes initialization and all checks.

Inputs must remain unchanged. For active outputs the largest absolute component difference on repeated calls or fresh instances must be at most 0.0001, measured in pixels for positions and in returned units for guidance and traces. Permuting rows or running a singleton must leave positions and action traces unchanged within 0.001 in those units. Trace means the nine raw logits followed by magnitude.

Guidance must depend on the recorded jig paths and the policy must steer in response to guidance. Two sensitivity checks use a mixed batch. Rotating the calibration radius vectors toward increasing angle by 0.40 t/(M−1) radians at frame t must change at least one active normalized goal component by more than 0.0001 in absolute value. Adding (0.025,−0.025) to the first goal and clipping to [0,1] must change at least one normalized step component by more than 0.0001 before position clipping, with the same starting state.

## Scoring''')
s=s.replace('* Velocity error','''* At each future keyframe compute longitudinal error eᵢ = (pᵢ−qᵢ)·wᵢ/max(‖wᵢ‖,10⁻⁶), using the incoming single-frame vector in pixels. Positive values indicate advance along the true image motion.
* Advance cost is FD + max(0, maxᵢ eᵢ) over those keyframes. Landing cost is FDE + 2 max(0,−e_H). These penalize excessive advance during traversal and shortfall at completion separately.
* Velocity error''')
s=s[:s.index('Each movie has equal weight.')] + """Each movie has equal weight. There are four hidden fixture regimes with 384 movies each, each spanning the visual conditions above. Each regime contains equal numbers of both cuts at both spacings. Compute arithmetic means of the six costs per regime and separately across all movies. Every ceiling is inclusive. Values are compared without rounding. Reward is 1 only when all interface, integration, motion, pooled and per-regime checks pass, and 0 otherwise.

"""
p.write_text(s)
p=Path('instruction.md')
p.write_text(p.read_text().replace('and a set of recorded calibration strokes. No future images or robot telemetry are available.', 'and a set of recorded calibration strokes. Each stroke includes a pre-drive strain measurement. The fixture can yield and recoil under load. No drive telemetry or future images are available.'))
