# Round 1 independent verification of arterial perfusion

**Decision — needs_a_repair.** The native oracle completed every physical history, passed 18 of 22 mandatory cases, and met 20 of 30 accuracy ceilings. Ten ceilings were exceeded and another ten had less than 15% margin. The timeout and sampled memory were adequate. No thresholds or specimen selections changed after observing the oracle.

## Evidence and reproduction

Use the task root and run Harbor 0.28.0 with the Docker environment and the oracle or nop agent. The native jobs are in synth/b-verify-jobs under the task ID with suffixes -oracle and -nop. Raw controls and copied native results are under b-controls/independent. The public handoff hashes matched. No identifying paths, citations, private hosts or repository links were found in the public files. The authorized physics-robotics ARM64 base retains root. The task operates on the actual arterial residual assembly, permeability, constitutive laws and moving mesh. The scoring and command order were sufficiently specified.

I moved the pre-existing tests unopened to b-controls/prior.mrXUyt. I wrote the replacement suite from the public materials, then froze its SHA-256 checksums in b-controls/freeze before inspecting the solution or prior control implementations. The fixture solver in b-controls/solver.cpp uses centered differences of the full assembled residual, damped Newton updates and eight pressure increments. Independent Python quadrature checks calibration and both reference histories. Each specimen has its own deterministic seed. The provided cases.json contains observations, restricted fine targets and coarse error scales. No submitted file supplies a reference.

To reproduce from the repository root, set the shell variables below. The generator rebuilds in a disposable container and compares the fixture bytes. The controls use the same verifier as Harbor.

```bash
id=bme-121-biomechanics-a-biphasic-modeling-f
d=authoring/$id/b-controls/independent
sha256sum -c "$d/../freeze"
python3 "$d/check.py" "tasks/$id/tests/cases.json"
docker build -t "bmebench-b-$id:verify" "tasks/$id/environment"
bash "$d/regenerate.sh"
bash "$d/replay.sh" strong prior static bypass malformed latent uncorrected perfect_strong
docker rmi -f "bmebench-b-$id:verify"
```

## Counterexample and repair scope

Start with rapid fixation index 10, seed 811401. Its geometry, flux, uptake and pressure scores are 1.0354973274174242, 0.8104085437857367, 0.9204099438052703 and 1.546831139840768 against 0.970, 0.755, 0.870 and 1.490. The exact-input control bypasses estimation and calls the same oracle transfer on the known vector. All four failures persist. Also replay outer capture index 6 for hoop stress and slow washout index 12 for the same four axes as index 10. Pooled geometry fails independently. Exact-input pooled geometry is 0.700227912624112 against 0.670. The separate uncorrected control feeds the latent vector directly through the submitted oracle solver and scores between 0.9999998106775293 and 1.0000002212625563 over 96 comparisons.

Revisit transfer across diverse wall and command combinations. Check actual nonlinear trajectories against both per-regime ceilings and pooled means. The evidence isolates a transfer problem even with perfect identification. It does not prove global infeasibility. If the tradeoffs require changing ceilings, recalibrate all thirty on independent walls and schedules and replay the strong and archived controls. Preserve the counterexamples for regression testing.

## Hidden workloads and checks

There are four specimens each for luminal capture, outer capture, rapid fixation and slow washout. Within each family the following combinations deliberately vary mesh, sensor corruption and conditioning.

| Index modulo 4 | Elements | Acquisition and registration errors | Validation command |
|---|---:|---|---|
| 0 | 16 | Ascending, bottom four loads | Two long pulse and washout cycles |
| 1 | 18 | Descending, top four loads | Alternating blank and bolus |
| 2 | 20 | Shuffled, dispersed corruption | Eight high holds then eight blanks |
| 3 | 24 | Interleaved reversal, consecutive corruption | Graded pulses with resets |

Both pre-stretch modes, clock directions, assay delays, five missing cells, two detector outliers, pressure extrema, repeated 22 kPa holds at 60 and 18 seconds and later low pressure are exercised. Six error families each have four maximum checks and one pooled mean check. A specimen case requires physical completion and all six regime bounds. Six additional cases check pooled axes. Missing histories fail the corresponding aggregates.

Only the two regular submissions and verified build dependencies enter a clean build. Isolated unprivileged workers identify once and solve separately. The bridge reassembles every load. The parent independently integrates final states, checks finite values, orientation, porosity, positive drops, pressure closure, endpoints, solid area, nodal forces, pore volumes, binding capacity and prefix mass balance, then advances the next material. Neither output files nor predicted trajectories are accepted. The wrapper defaults to zero reward on failure. The monitor enforces process address space, file limits, the aggregate 3 GiB RSS ceiling and an overall deadline. Sampled memory is not an instantaneous peak guarantee.

## Controls and native receipts

The archived independent Role B control sources were reused after freezing. Strong uses an element tangent Newton solver, robust bounded fits in both modes, harmonic clock refinement, lag selection, trimmed detector fitting, coupled transport and a full ten-variable linearized mesh correction with robust loss. Prior is the recovered Round 0 winner from trial gCkGbCf, unchanged. Static solves mechanics with a fixed nominal vector. Bypass uses standalone thin-wall and flow approximations. Malformed returns eleven zeros. Latent and uncorrected are diagnostic runs using privileged parameter knowledge, excluded from the discrimination count.

Perfect_strong applies the strong control’s mesh correction to the true parameters. The two exact-input experiments separate mesh transfer from errors in fitting the clock, latent loads and detector. Fresh regeneration reproduced cases.json byte for byte.

| Harbor 0.28.0 agent | Trial | Reward file | Exceptions | Verification seconds | 600 s / verification |
|---|---|---:|---:|---:|---:|
| Oracle | ujHDSu9 | 0.0 | 0 | 116.530995 | 5.149× |
| Nop | 8CSMWfW | 0.0 | 0 | 16.904166 | 35.494× |

