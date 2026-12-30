# Blind pre-check

**Needs Role A repair.** CONTRACT.md lines 43–47 and 67 specify the averaging window but omit how frame-indexed heart rates advance pulse phase. Assigning the same phase increment to its starting or ending frame gives identical sampled RGB with target tracks separated by 0.132477231 bpm MAE in the example in B-REPORT.md, exceeding twice both the 0.042 pooled and 0.057 regime limits. Specify the cardiac and respiratory phase recurrences, including frame alignment with the scored rates.

## Reproduction

Let h[n] = 80 + 12 cos(2π(n−210)/120) + 2 sin(2π(n−300)/600) bpm. This combines breathing at 0.25 Hz with a slower 20-second variation. Use the same initial phase, envelope, harmonics, saturation, gains and disturbances in both constructions.

* Assign the rate to the ending frame. Set H[n] = h[n] and advance phase in cycles by φ[n] − φ[n−1] = H[n]/1800.
* Assign the rate to the starting frame. Set H′[n] = h[n+1] and advance phase by φ[n+1] − φ[n] = H′[n]/1800.

Every sampled phase is identical. The two arithmetic means over the specified half-open window differ by (h[c+90] − h[c−90])/180 bpm. Averaging the absolute differences at all 21 centers gives 0.132477231 bpm. By the triangle inequality, even with perfect optical data a common estimate incurs at least 0.066238615 bpm MAE under one convention. The same construction can be used across five independent sensor draws. This demonstrates a scoring ambiguity without making any claim about the private oracle.

Publish the phase update actually used for each clock and identify which per-frame values enter the target windows. If using continuous phase, define its integration and sampling convention.

## Scope

All nine public hashes matched the handoff. No attribution or local infrastructure leaks were found. The approved arm64 physics-robotics base keeps the default root user. The camera executes the frozen projection and three gated experts on the optical path. This is a coupled optical reconstruction and physiological estimation task.

Stopped at the required contract gate. The solution remained unopened. No hidden verifier, controls or Harbor runs were performed.
