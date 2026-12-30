# Role B blind pre-check

**Decision — needs_a_repair.** The public model admits indistinguishable records with conflicting optical targets. I stopped at the contract check and did not inspect the solution, write hidden tests or run controls or Harbor trials.

## Evidence

All nine public SHA-256 values match the handoff. I found no attribution or infrastructure leaks. The Dockerfile inherits the default root user of the installed `bmebench-base-physics-robotics:arm64` image. The frozen camera calls the gated low-rank projection and then the two required estimation stages. This is a signal reconstruction task with a real forward path. The blocking issue is the calibration ambiguity.

## Counterexample

In `environment/CONTRACT.md` lines 15–20 the only constraint on sensitivity is positivity. The illumination can be spatially constant in each color, and local shading may have exactly equal color coupling. Neither nuisance is required to be independent of the pulse.

Take anchors (1.4, 0.6) and constant saturation 90%. Write v = (1, 2, 1), so the reference RGB signal is p(t)v. For region i from 0 through 24 choose dᵢ = 0.3 cos(2.3i) and sensitivity (1+dᵢ, 1+dᵢ/2, 1+dᵢ). All three gains vary spatially and are positive. After multiplying by sensitivity the pulsatile contribution is p(t)v + dᵢp(t)(1,1,1).

Now multiply the reference by 1.5. Subtract 0.5p(t)v from the illumination and 0.5dᵢp(t) from local shading. The observations are identical by cancellation. Both worlds can have the same read noise, tracking failures, grid permutation, raw references and camera state. The optional gain fluctuation can be zero. The same observation can therefore be passed through the same camera packet in both worlds.

I checked the cancellation offline in the specified base image over 1,800 frames using t in seconds and

    φ = 2π·1.25t + 0.21 sin(2π·0.23t) + 0.4 sin(2π·0.04t)
    p = 0.003 (1 + 0.12 sin(2π·0.23t) + 0.04 sin(2π·0.04t))
        × (cos φ + 0.2 cos 2φ + 0.08 cos 3φ)

The maximum floating-point discrepancy was 3.47e−18 and the larger reference peaked at 0.013277, well within 0.08. Even after projecting each gain column off the affine spatial basis, the residual norms were 1.06114, 0.53057 and 1.06114. Requiring nonconstant gains alone would leave the ambiguity intact.

## Impact and repair

For any common estimate, the triangle inequality on trimmed RGB gives e₁ + 1.5e₂ ≥ 0.5 for the two relative optical errors. Thus at least one error is ≥ 0.20. Applying the construction to five different pulses in paired regimes gives the same inequality for regime means, exceeding the 0.192 limit in at least one. A suite of 30 such pairs would also force pooled error ≥ 1/6, above 0.1265. This is an admissible counterexample, not a claim about any existing hidden recordings.

Specify a quantitative lower bound on the pulse response remaining after removing affine illumination and achromatic local shading over admissible red-to-blue ratios and usable regions. Also bound residual shading leakage, noise and simultaneous tracking corruption relative to that response, or publish an equivalent identifiable phantom sampling model. This would let an independent grader choose defensible stress levels without silently imposing an extra separation assumption.
