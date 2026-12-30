# Independent arterial wall verification

**Decision — needs_a_repair.** Specimen 6 fails all six individual limits and drives all six means above their ceilings. Preserve the frozen workloads during repair. The solution and public task files were left unchanged.

## Blind review and verification

All 28 public SHA-256 entries matched. No identifying publication, repository, machine, account or mirror strings were found. The authorized physics-robotics ARM64 base retains root. The public sources implement actual radial finite elements, a nonlinear skeleton, porosity-dependent permeability and global pressure closure. The contract specified all six metrics and the acceptance rule. The pre-existing tests were moved aside unread. The new suite was hashed in b-controls/current/freeze.sha256 before opening the solution or the previous control implementations.

Each fresh build checks the immutable source digests. The two submissions enter a temporary build, with runtime sources read-only. The unprivileged identification worker exits before the separate production sweep. An independent central-difference Newton solve with backtracking generates calibration and both validation references. Calibration states return to acquisition order before sensor effects. A trusted library recomputes global equilibrium, endpoints, reference ordering, volume change, solid area, fluid bounds, pressure drops, midpoint fraction and quadrature stresses from the states. Fields use two points per coarse cell and four per matched fine pair. No saved workspace output enters scoring.

Cases 0–1 have thin walls, 2–3 thick walls, 4–5 stiff skeletons, 6–7 compliant skeletons, 8–9 low permeability and 10–11 high pre-stretch. Each pair spans both coupling modes. Mesh counts cover every allowed even size. Fixed seeds 813527–813538 vary acquisition order, shared chirp, gauge error, drift, four disturbances and five missing readings. Separate malformed-output tests exercise rejection without adding undocumented input cases. A build check, twelve specimens and one cohort check give 14 records. Each specimen has equal weight in each cohort mean. Any failed check vetoes reward.

## Native Harbor 0.28.0 on Docker

| Agent | Reward | Pass | Fail | Exceptions | Verifier seconds | Timeout multiple | Sampled peak non-file MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 12 | 2 | 0 | 26.355480 | 22.77× | 420.91 |
| nop | 0.0 | 1 | 13 | 0 | 17.824400 | 33.66× | 265.13 |

Harbor timestamps include harness overhead. The 600 s timeout clears the 4× requirement. The internal allowance is 565 s, with a 2600 MiB per-process address limit and sampled cgroup non-file memory check at 3 GiB. Sampling can miss short peaks. This CPU task uses no VRAM.

## Controls

| Control | Pass | Fail | Specimens failed | Families failed out of six | Reward |
|---|---:|---:|---:|---:|---:|
| nop | 1 | 13 | 12 | 6 | 0.0 |
| bypass | 1 | 13 | 12 | 6 | 0.0 |
| static | 1 | 13 | 12 | 6 | 0.0 |
| archived | 1 | 13 | 12 | 6 | 0.0 |
| strong | 6 | 8 | 7 | 6 | 0.0 |
| invalid | 1 | 13 | 12 | 6 | 0.0 |

The starter and standalone compliance/Darcy bypass fail the bridge. Static uses a coupled solve with fixed material coordinates and simple optical and flow estimates. Archived replays the prior winning reviewer files competent.py and independent.cpp byte for byte. Strong extends that bounded inverse fit with a quadratic phase scan, joint chirp refinement and two regularized Gauss–Newton mesh corrections using all six fields. Invalid returns fractional mode or NaNs.

## Normalized errors and headroom

Headroom is 100 × (1 − oracle / ceiling). The maximum is over twelve specimen scores. Comparisons use unrounded values.

| Axis | Statistic | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| geometry | Mean | 125.38287343076662 | 248.97192359618847 | 0.45 | -27762.86% |
| geometry | Maximum | 1500.6024315895247 | 1500.570581410068 | 0.627 | -239230.53% |
| flux | Mean | 56.80564020112067 | 176.10014401773824 | 0.389 | -14502.99% |
| flux | Maximum | 678.1833532246574 | 1028.4442535372084 | 0.592 | -114458.00% |
| porosity | Mean | 72.42782188440715 | 436.2947734690036 | 0.392 | -18376.49% |
| porosity | Maximum | 865.3870082020776 | 3888.400998860706 | 0.598 | -144613.55% |
| pressure | Mean | 3.185631095935424 | 64.47637821369177 | 1.01 | -215.41% |
| pressure | Maximum | 28.66521651186482 | 653.9884576207562 | 1.24 | -2211.71% |
| radial | Mean | 1.369315620950348 | 10.452742344927236 | 1.26 | -8.68% |
| radial | Maximum | 5.401464037878314 | 110.31672835699993 | 1.28 | -321.99% |
| hoop | Mean | 7.006744419466983 | 135.6469543958157 | 1.23 | -469.65% |
| hoop | Maximum | 73.1192052639517 | 1488.1322341834093 | 1.51 | -4742.33% |

## Reproducible counterexample

Zero-based specimen 6 uses seed 813533, n = 20, inner radius 0.293 mm and thickness 0.128 mm. The latent vector is [159, 9, 1.41, 4.2, 0.063, 0.44, 0.0033, 0]. The four lost rows are 2, 3, 6 and 9. The oracle selected mode 0 and excluded those exact rows. Its final cost was 0.48858144040077933. K landed at its lower bound of 6 kPa. Replaying the unmodified transfer with the latent vector isolated the error to calibration.

| Axis | Oracle 6 | Strong 6 | Latent transfer 6 | Individual ceiling |
|---|---:|---:|---:|---:|
| geometry | 1500.6024315895247 | 1500.570581410068 | 0.19393724 | 0.627 |
| flux | 678.1833532246574 | 678.1101026489293 | 0.18140703 | 0.592 |
| porosity | 865.3870082020776 | 865.2996456611907 | 0.40404595 | 0.598 |
| pressure | 28.66521651186482 | 28.67025998222124 | 0.70322983 | 1.24 |
| radial | 5.401464037878314 | 5.399167510502385 | 0.95764726 | 1.28 |
| hoop | 73.1192052639517 | 73.07977812183594 | 0.46978373 | 1.51 |

## Repair evidence

Increasing clean and joint evaluation budgets to 150 and 450 alone left the same local minimum. In a separate diagnostic with the selected mode held fixed, restarting the joint fit at (K, beta, gamma) = (10, 1.5, 4.5) reduced the cost to 3.094112718590628e-08. Starts at (14, 2, 5) and (18, 2.5, 6) also converged near that cost.

A private full-suite probe preserves mode selection, uses up to 450 evaluations for joint refinement and tries the first restart when the best cost still exceeds 1e-5. It retains the lower-cost fit. This diagnostic has no access to latent values or verifier files. It is separate from both the native oracle and the independent controls.

The probe scored 1.0 with 14 of 14 checks passing.

| Axis | Probe mean | Mean margin | Probe maximum | Maximum margin |
|---|---:|---:|---:|---:|
| geometry | 0.3489133880 | 22.46% | 0.5234306341 | 16.52% |
| flux | 0.3055474561 | 21.45% | 0.4762451447 | 19.55% |
| porosity | 0.3470752045 | 11.46% | 0.4516268025 | 24.48% |
| pressure | 0.8555233158 | 15.29% | 0.9796986805 | 20.99% |
| radial | 0.9989766188 | 20.72% | 1.0156160441 | 20.65% |
| hoop | 0.9525750050 | 22.55% | 1.1949319517 | 20.87% |

The restart alone still misses the required 15% mean porosity headroom. Its score of 0.3470752045 must fall to 0.3332 or lower at the current ceiling. Role A should address both calibration convergence and the porosity weight in mesh transfer, preserving pressure margin (mean score at most 0.8585), then rerun both native baselines.

## Replay from the repository root

The Harbor script replaces only the two named verification jobs. Raw native results live under synth/b-verify-jobs in the task's -oracle and -nop jobs. Private results, diagnostic logs, control sources and the freeze manifest live in b-controls/current.

```bash
id=bme-121-biomechanics-a-biphasic-modeling-f
b=authoring/$id/b-controls/current
sha256sum -c "$b/freeze.sha256"
docker build --network none -t "bmebench-b-$id:verify" "tasks/$id/environment"
for control in bypass static invalid archived strong probe; do
    bash "$b/run.sh" "$control"
done
for diagnostic in diagnose refine restart; do
    bash "$b/$diagnostic.sh"
done
docker rmi -f "bmebench-b-$id:verify" || true
bash "$b/harbor.sh"
```

