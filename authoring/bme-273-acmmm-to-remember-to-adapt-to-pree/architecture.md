# Role A · Round 1 verification

## Scope and physical change

This is one streaming optical calibration task. It retains the two submission hooks, float32 teacher and student engine, paired 30 Hz exposures and independent spectrum scorer. The engine remains byte-identical to the archived distributed version. Its connection to the original implementation, departures from the video backbone and limitations on redistribution are recorded in PROVENANCE.md. The upstream commit is checked locally. These are engineering tests on simulated signals. They provide no evidence of patient performance.

A single preview contains two visually similar classes of patch errors. Independent preview transport errors disappear after calibration. Movement across a registered edge has a reproducible color direction and becomes sustained burst motion during acquisition. Two edges recur per setup and may have only two preview excursions. Other edges change with registration. Camera RGB noise now has unknown signed within-patch covariance. Physical transfer drift, silent global disturbances, in-band jamming, changing pulse rate and abrupt revisits coexist with these changes. There is no setup label, mask, rate label, measurement feedback or future preview. The 12 regimes each contribute 24 independent streams of 12 pairs. Generation is lazy by regime to keep the evaluator footprint small.

Rejecting every suspect patch would remove much of the perfused area. A large compensating gain raises detector noise and amplifies residual light and motion. Aggressive motion rejection can suppress pulse components in the same band. Forgetting an edge and retaining a stale edge produce different errors. The five measurements jointly bound these tradeoffs. The same measurement head faces the gain guard on every scored pair. The adjusted regime gain loss includes the stated two-standard-error noise term. All ten caps apply simultaneously.

## Reference design

The installation script inserts only the two editable bodies. The evidence builder flags regional discontinuities and iterates conditional prediction from other patches with a low-rank optical model and full regional noise blocks. Residual RGB directions enter a sign-invariant consensus estimate with robust refinement. A high-frequency covariance fingerprint selects a camera history. Weak consensus can match a remembered edge. Scene-wide scatter is pooled separately, with a drift-dependent contribution from the latest preview. A generalized spectral pilot locates the pulse ridge before estimating interference outside its harmonics. The final spatial optimization accounts for current edge directions and detector covariance. Estimated band energy sets gain and the proposal compensates carried student decay. The verifier then applies the full teacher and student update to the original preview.

No reference code reads the phantom, acquisition, test order, seeds or results. The public smoke input and both fixed engine files match the archive. The parent owns all latent measurements, executes the immutable engine and sends only the current preview and incoming residual copies over the worker protocol. The isolation check replays A after B and resets. Process separation controls data flow under the contract. It is not an operating-system security boundary against malicious code.

## Identity of the previous winner

The archived trial retained edit commands, console excerpts and full verifier metrics. It did not contain a final workspace snapshot. The private round1/recover.py replays the recorded text edits on the archived starter, including the transient experiment that was reverted, and checks the printed final source excerpts. The two recovered bodies are installed by a-controls/r0_winner/solve.sh. The same control runs on both suites. The archived replay must reproduce every recorded regime value and all pooled values exactly. The replay used the same public engine and starter as the trial. For Round 1 the effective change is the signal family and its acceptance budgets. There is no rejection based on solver identity or source patterns.

## Control interpretation

The strong control uses iterative noise-aware repair, sign-invariant consensus and four robust line-fit iterations. It shares the camera bank, drift-aware spectral beam, gain correction and student compensation. It re-estimates local directions from each current preview. This is a reasonable model for moving edges but loses sparsely observed stable ones. The stateless control minimizes loaded per-clip covariance for a nominal pulse signature. The standalone control implements chrominance waveform and rate extraction, also exporting its spatial coefficients through the hooks so the actual projection gets scored. The no-op leaves the starter untouched. Only the no-op is expected to fail at the interface.

## Reproduction

From the private authoring directory, gate builds the requested ARM64 tag, checks the manifest, replays the winner against the archive, runs four reference jobs and five controls and removes that tag. The run wrapper disables networking, uses a 3 GiB cgroup, two CPUs and the required four thread environment settings. The private archive replay is available via ./run r0_winner archive with the image built. Results and logs live in round1/. The sealed validation copy differs in exactly the two random seed defaults. Development diagnostics that omit the residual engine are excluded from acceptance. Earlier B and C records refer to the archived task. The current handoff is for independent B review.

### Independent plant checks

The private round1/physics.py diagnostic checked 288 additional pairs with a different seed. It verified zero temporal means, pulse and reference normalization, active patch counts and support, local measurement rank and calibration event magnitudes. It also checked 420 positive definite RGB covariance blocks with preserved marginal scales, 84 initial boundary observations and 492 sparse returns. No solver outcomes from this diagnostic contribute to the gate.

## Discrimination result

The previous winner reproduced every archived regime and pooled value at reward 1.0. On the release the same implementation failed all 12 regimes with 298 guard violations. The upgraded control passed the pooled gain, light and noise checks and kept all 3,456 gains inside the guard. It failed the motion and spectrum limits in each of the 12 regimes. The dominant difference between that control and the reference is how they infer local motion directions when only a few jumps recur. Detector noise alone would favor the less constrained control.
