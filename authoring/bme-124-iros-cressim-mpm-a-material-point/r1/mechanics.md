### Shared take-up clutch

The needle eye is the start point of the arc. Two elastic limbs connect it to vertices 0 and 4 of the driven span, in that order. They interact with the grid through the two bodies only. The directions and point arms are frozen for each step. The tracked poses set geometry, while the extensions are incremental state variables. Do not reset the extensions from the distances between tracked points.

The input `tools[0].clutch` gives each unit direction n from eye to endpoint and `arm[l][j]` from center of body j to its attachment for limb l. Fill its mutable `tension` array with two tensile **impulses** Q, initially zero. The other body's clutch field is unused. The needle receives +Q n at the eye and the span receives −Q n at the endpoint. These impulses and their moments add to the negatives of the tissue impulses and their moments. All reactions in the output use these totals.

For clarity, let pᵢⱼ be the tissue impulse at site i from tool j and rᵢⱼ its site arm. For each tool, Pⱼ is the sum of attachment impulses minus Σᵢ pᵢⱼ. Lⱼ is the sum of attachment arm cross attachment impulse minus Σᵢ rᵢⱼ × pᵢⱼ. Use the following simultaneous equations with the embedded contact law above.

* The final nodal velocity is uᵢ = Site.v + (pᵢ₀ + pᵢ₁)/Site.mass. Final tool velocities are vⱼ = free.v + Pⱼ/mass and ωⱼ = free.w + Lⱼ/inertia, dividing componentwise. At arm r use Uⱼ(r) = vⱼ + ωⱼ × r.
* Each limb starts a Program with signed extension e = 0.012 mm. Cumulative payout a starts at zero. At each frame the host supplies `paid` = a and `trial[l]` = bₗ = eₗ + 0.085 dt in mm. The 0.085 mm/ms take-up is external.
* Let [x]₊ = max(0,x). The common release for this step is δ = [((Q₀ + Q₁)/dt − 85)/120 − a]₊. The initial yield force is 85 mg mm/ms² and the hardening stiffness is 120 mg/ms². Payout advances to a + δ and cannot reverse.
* The next signed extension is Eₗ = bₗ + dt nₗ · (U₁(arm[l][1]) − U₀(arm[l][0])) − δ. The limb spring stiffness is 3200 mg/ms². The tensile law is Qₗ = 3200 dt [Eₗ]₊. Negative extensions persist as slack. The host advances e to E after the call, using its float reaction accumulators. The release acts on both limbs, even a slack one. The laws apply even with no active grid contacts.
* Each Q must be finite in [0,10000) with absolute tensile law residual at most 0.0002 mg mm/ms. The observer evaluates these equations and the nodal residuals from the submitted impulses in double precision on every call. It also checks dissipation during the contact step. Let K sum ½ m |velocity|² over active nodes and both tool centers plus ½ Σ Iᵢ ωᵢ² over tool rotation components. Use pre-contact nodes and free tools before, and final velocities after. The following increase, in mg mm²/ms², must be at most 0.0002.

```
K_after − K_before
+ 1600 Σ_l ([E_l]₊² − [b_l]₊²)
+ 85 δ + 60 ((a + δ)² − a²)
```

